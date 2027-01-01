"""Below the default usable share, the view judges a running chat as its launch did."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from lilbee.core.config import cfg
from lilbee.providers.fleet import planning, swap_manager
from lilbee.providers.fleet.devices import FleetDevice
from lilbee.providers.fleet.launch import InstanceLaunch
from lilbee.providers.roles import WorkerRole
from lilbee.runtime.engine_lock import machine_engine_dir, private_engine_dir
from tests._fleet_engines import (
    GIB,
    CardEngine,
    Role,
    cards_of,
    engines_for_all_roles,
    prepare_host,
)

MIB = 1 << 20
EMBED_MIB = 892


class FitTargetEngine(CardEngine):
    """A card engine whose own fit keeps a target free on each card."""

    def supports_fit_target(self, binary: Path) -> bool:
        return True


@pytest.fixture(autouse=True)
def _clean_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("LILBEE_ENGINE_DIR", str(tmp_path / "slot"))
    planning.clear_plan_probe()
    yield
    planning.clear_plan_probe()


def _loaded_host(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    total_gib: int,
    price_mib: int,
    need_mib: int,
    embed: bool,
    usable: float,
) -> tuple[dict, FitTargetEngine]:
    """One card whose chat placement prices at *price_mib* and launches at *need_mib*."""
    roles = (Role(WorkerRole.CHAT, price_mib * MIB / GIB),)
    if embed:
        roles += (Role(WorkerRole.EMBED, EMBED_MIB * MIB / GIB),)
    prepare_host(monkeypatch, tmp_path, roles, 128 * GIB)
    monkeypatch.setattr(cfg, "usable_vram_fraction", usable)
    monkeypatch.setattr(cfg, "n_gpu_layers", None)
    monkeypatch.setattr(cfg, "num_ctx", 4096)
    estimate = SimpleNamespace(device_bytes=need_mib * MIB, host_bytes=0)
    monkeypatch.setattr(planning, "_chat_estimate", lambda *_a, **_k: estimate)
    engine = FitTargetEngine("llama", tmp_path / "server", roles, cards_of((total_gib,)))
    return engines_for_all_roles(engine), engine


def _leave_free(engine: CardEngine, free_mib: int) -> None:
    """Restate the engine's one card with *free_mib* free, as a later read sees it."""
    card: FleetDevice = engine._devices[0]
    engine._devices = [replace(card, free_bytes=free_mib * MIB)]
    planning.clear_read_device_cache()


# (card GiB, embed, launch window need, placement shortfall, free once loaded), MiB.
LOADED = {
    "gemma-12b-q6 on 12": (12, False, 10172, 459, 1727),
    "qwen-14b-q4 on 12 with embed": (12, True, 9024, 1335, 1983),
    "qwen-14b-q4 on 12": (12, False, 9024, 443, 2875),
    "qwen-14b-q5 on 12": (12, False, 10251, 1800, 1648),
    "gemma-27b-q5 on 24 with embed": (24, True, 19554, 160, 3414),
    "mistral-24b-q6 on 24 with embed": (24, True, 18842, 154, 4126),
    "qwen-30b-moe-q5 on 24": (24, False, 21064, 744, 2796),
    "qwen-32b-q4 on 24 with embed": (24, True, 19492, 1914, 3476),
    "qwen-32b-q4 on 24": (24, False, 19492, 1022, 4368),
    "llama-70b-q4 on 48 with embed": (48, True, 41112, 2463, 6295),
    "llama-70b-q4 on 48": (48, False, 41112, 1571, 7187),
    "a chat that fits by 8 MiB on 24": (24, False, 21228, 1022, 2796),
}


def _price(total_gib: int, embed: bool, shortfall: int, usable: float) -> int:
    return int(total_gib * 1024 * usable) + shortfall - (EMBED_MIB if embed else 0)


def _launch_chat(engines: dict) -> InstanceLaunch:
    """The chat launch that a start on the unloaded card plans."""
    planning.capture_plan_probe(engines)
    launches = planning.plan_all_launches(engines=engines).launches
    return next(launch for launch in launches if launch.role is WorkerRole.CHAT)


def _record(
    engine_dir: Path, launch: InstanceLaunch, *, pid: int = 4242, created_at: float = 1.0
) -> None:
    """Write the state record that the engine of *launch* keeps in *engine_dir*."""
    engine_dir.mkdir(parents=True, exist_ok=True)
    state = {"pid": pid, "created_at": created_at, "launches": [launch.to_state()]}
    path = engine_dir / f"llama-swap.state.chat.{pid}.json"
    path.write_text(json.dumps(state), encoding="utf-8")


def _another_process(monkeypatch: pytest.MonkeyPatch, *, running: bool = True) -> None:
    """Forget this process's card reading, as a process that did not start the engine."""
    planning.clear_plan_probe()
    monkeypatch.setattr(swap_manager, "_is_live_llama_swap", lambda _state: running)


def _tight_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, need_mib: int = 19492
) -> tuple[dict, FitTargetEngine]:
    """The Qwen 32B row: tight as placement prices it, not at a window needing 19492 MiB."""
    return _loaded_host(
        tmp_path,
        monkeypatch,
        total_gib=24,
        price_mib=_price(24, False, 1022, 0.89),
        need_mib=need_mib,
        embed=False,
        usable=0.89,
    )


@pytest.mark.parametrize("case", LOADED.values(), ids=LOADED.keys())
def test_another_process_does_not_count_a_running_chat_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: tuple[int, bool, int, int, int]
) -> None:
    total_gib, embed, need, shortfall, free_after = case
    engines, engine = _loaded_host(
        tmp_path,
        monkeypatch,
        total_gib=total_gib,
        price_mib=_price(total_gib, embed, shortfall, 0.89),
        need_mib=need,
        embed=embed,
        usable=0.89,
    )
    _record(machine_engine_dir(), _launch_chat(engines))
    _another_process(monkeypatch)
    _leave_free(engine, free_after)

    view = planning.resolve_placement_plan(None, engines=engines)

    assert view.tight_roles == {}
    assert view.share_bound_roles == frozenset()
    assert WorkerRole.CHAT in {inst.role for inst in view.instances}


def test_a_record_in_the_private_engine_dir_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engines, engine = _tight_host(tmp_path, monkeypatch)
    _record(private_engine_dir(cfg.data_root), _launch_chat(engines))
    _another_process(monkeypatch)
    _leave_free(engine, 4368)

    assert planning.resolve_placement_plan(None, engines=engines).tight_roles == {}


def test_the_newest_record_of_a_card_wins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    engines, engine = _tight_host(tmp_path, monkeypatch)
    newer = _launch_chat(engines)
    older = InstanceLaunch.from_state(newer.to_state())
    older.card_free_bytes = 4368 * MIB
    _record(machine_engine_dir(), older, pid=1, created_at=1.0)
    _record(machine_engine_dir(), newer, pid=2, created_at=2.0)
    _another_process(monkeypatch)
    _leave_free(engine, 4368)

    assert planning.resolve_placement_plan(None, engines=engines).tight_roles == {}


@pytest.mark.parametrize(
    ("running", "model"),
    [(False, None), (True, "org/repo/another-chat.gguf")],
    ids=["a stopped engine", "another chat model"],
)
def test_a_record_that_is_not_this_running_chat_is_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, running: bool, model: str | None
) -> None:
    engines, engine = _tight_host(tmp_path, monkeypatch)
    launch = _launch_chat(engines)
    launch.model = model or launch.model
    _record(machine_engine_dir(), launch)
    _another_process(monkeypatch, running=running)
    _leave_free(engine, 4368)

    view = planning.resolve_placement_plan(None, engines=engines)

    assert list(view.tight_roles) == [WorkerRole.CHAT]


def test_the_process_that_launched_judges_the_reading_of_its_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engines, engine = _tight_host(tmp_path, monkeypatch)
    planning.capture_plan_probe(engines)
    _leave_free(engine, 4368)

    assert planning.resolve_placement_plan(None, engines=engines).tight_roles == {}


def test_the_view_without_a_launch_reading_judges_the_memory_free_now(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engines, engine = _tight_host(tmp_path, monkeypatch)
    _leave_free(engine, 4368)

    view = planning.resolve_placement_plan(None, engines=engines)

    assert list(view.tight_roles) == [WorkerRole.CHAT]


def test_the_view_keeps_the_notice_for_a_chat_the_launch_finds_tight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    engines, engine = _tight_host(tmp_path, monkeypatch, need_mib=22000)
    launch = _launch_chat(engines)
    logged = [m for m in caplog.messages if m.startswith("Memory is tight")]
    _record(machine_engine_dir(), launch)
    _another_process(monkeypatch)
    _leave_free(engine, 2576)

    view = planning.resolve_placement_plan(None, engines=engines)

    assert len(logged) == 1
    assert list(view.tight_roles) == [WorkerRole.CHAT]
    assert view.share_bound_roles == {WorkerRole.CHAT}


def test_the_view_at_the_default_share_reads_no_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engines, _engine = _tight_host(tmp_path, monkeypatch)
    monkeypatch.setattr(cfg, "usable_vram_fraction", 0.9)
    read = []
    monkeypatch.setattr(swap_manager, "live_records", lambda dirs: read.append(dirs) or [])

    planning.resolve_placement_plan(None, engines=engines)

    assert read == []
