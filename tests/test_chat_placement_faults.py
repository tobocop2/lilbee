"""The plan, the launch and the view of one chat model give one answer on its cards."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

import pytest

from lilbee.core.config import cfg
from lilbee.providers.fleet import planning
from lilbee.providers.fleet.devices import FleetDevice
from lilbee.providers.fleet.engines.base import MemoryEstimate
from lilbee.providers.roles import WorkerRole
from tests._fleet_engines import CardEngine, Role, prepare_host

GIB = 1 << 30
# The cache of one token: 3 GiB at the target window of 24576 tokens.
_TOKEN_BYTES = 128 * 1024
_TARGET = 24576


class _WindowEngine(CardEngine):
    """A card engine whose footprint grows with the window, as a real cache does."""

    fits = False
    # A window below this is sized at half the weights, which no load can be.
    undersized_below = 0

    def estimate_memory(self, request) -> MemoryEstimate:
        size = self._sizes[request.model_path.name] + request.ctx * request.slots * _TOKEN_BYTES
        if request.ctx < self.undersized_below:
            size = self._sizes[request.model_path.name] // 2
        ratio = request.tensor_split or (1,)
        shares = tuple(size * part // sum(ratio) for part in ratio)
        return MemoryEstimate(
            kind=self.memory_kind,
            device_bytes=size,
            host_bytes=0,
            shared_bytes=size,
            per_device=shares,
            per_device_shared=shares,
        )

    def model_meta(self, path: Path):
        return {"architecture": "fakearch", "context_length": "32768"}

    def supports_fit_target(self, binary: Path) -> bool:
        return self.fits


@pytest.fixture(autouse=True)
def _no_plan_snapshot() -> Iterator[None]:
    planning.clear_plan_probe()
    yield
    planning.clear_plan_probe()


def _card(total_gib: float, free_gib: float | None = None, index: int = 0) -> FleetDevice:
    free = total_gib if free_gib is None else free_gib
    return FleetDevice("CUDA", index, f"gpu{index}", int(total_gib * GIB), int(free * GIB))


def _engine(
    monkeypatch, tmp_path: Path, chat_gib: float, *cards: FleetDevice, fits: bool = False
) -> _WindowEngine:
    roles = (Role(WorkerRole.CHAT, chat_gib),)
    prepare_host(monkeypatch, tmp_path, roles, 128 * GIB)
    monkeypatch.setattr(cfg, "gpu_memory_fraction", 0.75)
    monkeypatch.setattr(cfg, "chat_n_ctx_target", _TARGET)
    engine = _WindowEngine("window", tmp_path / "server", roles, list(cards), spans=True)
    engine.fits = fits
    return engine


def _plan(engine: _WindowEngine) -> planning.FleetPlan:
    return planning.plan_all_launches(engines=dict.fromkeys(WorkerRole, engine))


def _view(engine: _WindowEngine) -> planning.ResolvedPlacement:
    return planning.resolve_placement_plan(
        None, engines=dict.fromkeys(WorkerRole, engine), fall_back_to_auto=True
    )


def _chat(plan: planning.FleetPlan):
    return next(launch for launch in plan.launches if launch.role is WorkerRole.CHAT)


def _tight_lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if "Memory is tight" in r.getMessage()]


def test_a_refused_chat_is_not_also_said_to_load(monkeypatch, tmp_path, caplog) -> None:
    engine = _engine(monkeypatch, tmp_path, 23.5, _card(24))
    with caplog.at_level(logging.WARNING):
        plan = _plan(engine)
    assert "will not be served" in plan.refused_roles[WorkerRole.CHAT]
    assert _tight_lines(caplog) == []


@pytest.mark.parametrize("sizes", [(24, 12), (24, 24), (24,)])
def test_no_card_is_charged_more_than_it_holds(monkeypatch, tmp_path, sizes) -> None:
    cards = [_card(size, index=index) for index, size in enumerate(sizes)]
    engine = _engine(monkeypatch, tmp_path, 46, *cards)
    monkeypatch.setattr(cfg, "num_ctx", 4096)
    charges = _chat(_plan(engine)).est_vram_by_device
    assert len(charges) == len(sizes)
    for card in cards:
        assert 0 < charges[f"CUDA{card.index}"] <= card.total_bytes


def test_two_cards_of_different_size_are_charged_by_size(monkeypatch, tmp_path) -> None:
    engine = _engine(monkeypatch, tmp_path, 34, _card(24), _card(12, index=1))
    monkeypatch.setattr(cfg, "num_ctx", 4096)
    plan = _plan(engine)
    charges = _chat(plan).est_vram_by_device
    assert charges["CUDA0"] == pytest.approx(2 * charges["CUDA1"], abs=2)


def test_an_estimate_below_the_weights_at_the_launch_window_charges_the_weights(
    monkeypatch, tmp_path
) -> None:
    engine = _engine(monkeypatch, tmp_path, 21, _card(24), fits=True)
    engine.undersized_below = _TARGET
    monkeypatch.setattr(planning, "_role_weights_bytes", lambda *_: 21 * GIB)
    launch = _chat(_plan(engine))
    assert launch.ctx < _TARGET
    assert launch.est_vram_bytes == 21 * GIB


def test_a_chat_that_the_launch_fits_at_a_smaller_window_is_not_tight(
    monkeypatch, tmp_path, caplog
) -> None:
    # 21 GiB of weights and the target window need 24 GiB. The launch starts the
    # smallest usable window, which fits the card.
    engine = _engine(monkeypatch, tmp_path, 21, _card(24), fits=True)
    with caplog.at_level(logging.WARNING):
        plan = _plan(engine)
    launch = _chat(plan)
    assert launch.ctx < _TARGET
    assert launch.est_vram_bytes == 21 * GIB + launch.ctx * launch.slots * _TOKEN_BYTES
    assert launch.est_vram_by_device == {"CUDA0": launch.est_vram_bytes}
    assert _tight_lines(caplog) == []
    view = _view(engine)
    assert view.tight_roles == {}
    assert view.charged_bytes[WorkerRole.CHAT] == launch.est_vram_bytes


def test_a_chat_too_big_at_its_launch_window_says_what_that_window_lacks(
    monkeypatch, tmp_path
) -> None:
    engine = _engine(monkeypatch, tmp_path, 26, _card(24), fits=True)
    view = _view(engine)
    launch = _chat(_plan(engine))
    at_launch = 26 * GIB + launch.ctx * launch.slots * _TOKEN_BYTES
    assert launch.est_vram_bytes == at_launch
    # The engine keeps 1 GiB of the card free.
    assert view.tight_roles[WorkerRole.CHAT] == pytest.approx(at_launch - 23 * GIB, abs=2)
