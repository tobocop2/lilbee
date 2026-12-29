"""User-authored manual placement spec for the multi-GPU fleet."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from lilbee.core.client_text import ClientFacing, joined
from lilbee.providers.roles import ROLE_REGISTRY, RoleTarget, WorkerRole

_KEY_DEVICES = "devices"
_KEY_TENSOR_SPLIT = "tensor_split"
_KEY_REPLICAS = "replicas"
_KEY_TARGET = "target"


class PlacementError(ClientFacing, ValueError):
    """A placement spec is malformed or does not fit the hardware."""


class TargetRefusedError(PlacementError):
    """Roles a spec that names a device target refuses alone, each with its reason."""

    def __init__(self, reasons: Mapping[WorkerRole, str]) -> None:
        super().__init__(joined(*reasons.values(), separator=" "))
        self.reasons = dict(reasons)


@dataclass(frozen=True)
class RolePlacement:
    """One role's manual placement: device pins, optional split, replica count, target.

    ``target`` is None for a spec that has no target key, so it keeps its plan.
    """

    devices: tuple[int, ...]
    tensor_split: tuple[int, ...] | None = None
    replicas: int = 1
    target: RoleTarget | None = None

    @property
    def device_target(self) -> RoleTarget:
        """The target the role runs on: the named one, else the GPU."""
        return RoleTarget.GPU if self.target is None else self.target


@dataclass(frozen=True)
class PlacementSpec:
    """A manual placement for every active role, keyed by role."""

    roles: Mapping[WorkerRole, RolePlacement] = field(default_factory=dict)

    @property
    def all_on_cards(self) -> bool:
        """Whether every role runs on a card, so the automatic plan can replace this spec."""
        return all(entry.device_target is RoleTarget.GPU for entry in self.roles.values())

    @property
    def names_a_target(self) -> bool:
        """Whether an entry names a device to run on; an auto entry names none."""
        return any(entry.target not in (None, RoleTarget.AUTO) for entry in self.roles.values())

    def to_json(self) -> str:
        """Serialize to a compact JSON string keyed by role value."""
        out: dict[str, dict[str, object]] = {}
        for role, rp in self.roles.items():
            entry: dict[str, object] = {}
            if rp.target is not None:
                entry[_KEY_TARGET] = rp.target.value
            if rp.device_target is RoleTarget.GPU:
                entry[_KEY_DEVICES] = list(rp.devices)
            if rp.tensor_split is not None:
                entry[_KEY_TENSOR_SPLIT] = list(rp.tensor_split)
            if rp.replicas != 1:
                entry[_KEY_REPLICAS] = rp.replicas
            out[role.value] = entry
        return json.dumps(out, sort_keys=True)

    def __str__(self) -> str:
        return self.to_json()

    @classmethod
    def from_json(cls, raw: str) -> PlacementSpec:
        """Parse a JSON string produced by ``to_json`` into a ``PlacementSpec``."""
        try:
            data = json.loads(raw)
        except (ValueError, TypeError) as exc:
            raise PlacementError(f"placement is not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise PlacementError("placement must be a JSON object keyed by role")
        roles: dict[WorkerRole, RolePlacement] = {}
        for key, entry in data.items():
            role = _role_for(key)
            roles[role] = _role_placement(role, entry)
        return cls(roles=roles)


_ALLOWED_KEYS = frozenset({_KEY_DEVICES, _KEY_TENSOR_SPLIT, _KEY_REPLICAS, _KEY_TARGET})

# The keys each target other than gpu refuses.
_REFUSED_KEYS = {
    RoleTarget.CPU: frozenset({_KEY_DEVICES, _KEY_TENSOR_SPLIT}),
    RoleTarget.NPU: frozenset({_KEY_DEVICES, _KEY_TENSOR_SPLIT, _KEY_REPLICAS}),
    RoleTarget.AUTO: frozenset({_KEY_DEVICES, _KEY_TENSOR_SPLIT, _KEY_REPLICAS}),
}


def _role_for(key: str) -> WorkerRole:
    try:
        return WorkerRole(key)
    except ValueError as exc:
        roles = ", ".join(sorted(WorkerRole))
        raise PlacementError(
            f"unknown role {key!r} in placement. Use one of these roles: {roles}."
        ) from exc


def _coerce_int(role: WorkerRole, field: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise PlacementError(f"{role.value}: {field} must be integers, got {value!r}")
    if isinstance(value, float) and not value.is_integer():
        raise PlacementError(f"{role.value}: {field} must be integers, got {value!r}")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise PlacementError(f"{role.value}: {field} must be integers, got {value!r}") from exc


def _int_list(role: WorkerRole, field: str, value: object) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)):
        raise PlacementError(f"{role.value}: {field} must be a list, got {type(value).__name__}")
    return tuple(_coerce_int(role, field, item) for item in value)


def _role_placement(role: WorkerRole, entry: object) -> RolePlacement:
    if not isinstance(entry, dict):
        raise PlacementError(f"{role.value}: placement entry must be an object")
    unknown = set(entry) - _ALLOWED_KEYS
    if unknown:
        allowed = ", ".join(sorted(_ALLOWED_KEYS))
        raise PlacementError(
            f"{role.value}: unknown placement key(s) {sorted(unknown)}; allowed: {allowed}"
        )
    target = _role_target(role, entry[_KEY_TARGET]) if _KEY_TARGET in entry else None
    if target is not None and target is not RoleTarget.GPU:
        return _deviceless_placement(role, target, entry)
    devices = _int_list(role, _KEY_DEVICES, entry.get(_KEY_DEVICES, []))
    if not devices:
        raise PlacementError(f"{role.value}: at least one device is required")
    if any(d < 0 for d in devices):
        raise PlacementError(f"{role.value}: device indices must be >= 0, got {list(devices)}")
    if len(set(devices)) != len(devices):
        raise PlacementError(f"{role.value}: duplicate device indices in {list(devices)}")
    raw_split = entry.get(_KEY_TENSOR_SPLIT)
    tensor_split: tuple[int, ...] | None = None
    if raw_split is not None:
        tensor_split = _int_list(role, _KEY_TENSOR_SPLIT, raw_split)
        if len(tensor_split) != len(devices):
            raise PlacementError(
                f"{role.value}: tensor_split has {len(tensor_split)} weights "
                f"for {len(devices)} devices"
            )
        if any(w <= 0 for w in tensor_split):
            raise PlacementError(
                f"{role.value}: tensor_split weights must be > 0, got {list(tensor_split)}"
            )
    replicas = _replica_count(role, entry)
    _refuse_stacked_servers(role, replicas, devices)
    return RolePlacement(
        devices=devices, tensor_split=tensor_split, replicas=replicas, target=target
    )


def _refuse_stacked_servers(role: WorkerRole, replicas: int, devices: tuple[int, ...]) -> None:
    """Refuse *replicas* above one for a one-server-per-card role: each would share its cards."""
    if ROLE_REGISTRY[role].one_server_per_card and replicas > 1:
        raise PlacementError(
            f"{role.value}: replicas {replicas} would put {replicas} servers on card(s) "
            f"{list(devices)}; it runs one server per card. Use replicas 1, or leave "
            f"{role.value}_replicas to the automatic plan."
        )


def _role_target(role: WorkerRole, value: object) -> RoleTarget:
    try:
        return RoleTarget(str(value))
    except ValueError as exc:
        choices = ", ".join(sorted(RoleTarget))
        raise PlacementError(f"{role.value}: unknown target {value!r}; choose {choices}") from exc


def _deviceless_placement(
    role: WorkerRole, target: RoleTarget, entry: Mapping[str, object]
) -> RolePlacement:
    refused = sorted(_REFUSED_KEYS[target] & set(entry))
    if refused:
        raise PlacementError(
            f"{role.value}: the {target.value} target takes no {' or '.join(refused)}. "
            f"Remove {', '.join(refused)}, or set the devices with no target."
        )
    return RolePlacement(devices=(), replicas=_replica_count(role, entry), target=target)


def _replica_count(role: WorkerRole, entry: Mapping[str, object]) -> int:
    replicas = _coerce_int(role, _KEY_REPLICAS, entry.get(_KEY_REPLICAS, 1))
    if replicas < 1:
        raise PlacementError(f"{role.value}: replicas must be >= 1")
    return replicas


def normalize_placement(value: Any) -> str | None:
    """Blank/None -> None; validate a JSON string or PlacementSpec; return JSON."""
    if value is None:
        return None
    if isinstance(value, PlacementSpec):
        json_str = value.to_json()
        PlacementSpec.from_json(json_str)  # re-validate a directly-built spec
        return json_str
    if isinstance(value, str):
        if value.strip() == "":
            return None
        PlacementSpec.from_json(value)
        return value
    raise PlacementError("placement must be a JSON string or PlacementSpec")
