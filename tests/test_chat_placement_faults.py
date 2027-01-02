"""The plan, the launch and the view of one chat model give one answer on its cards."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

import pytest

from lilbee.core.config import cfg
from lilbee.providers.fleet import planning
from lilbee.providers.fleet.devices import FleetDevice
from lilbee.providers.fleet.engines.base import MemoryEstimate, MemoryKind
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


def _running_view(engine: _WindowEngine) -> planning.ResolvedPlacement:
    """The view of a process that read the cards before it started its models."""
    planning.capture_plan_probe(dict.fromkeys(WorkerRole, engine))
    return _view(engine)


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
    view = _running_view(engine)
    assert view.tight_roles == {}
    assert view.charged_bytes[WorkerRole.CHAT] == launch.est_vram_bytes


def test_a_chat_too_big_at_its_launch_window_says_what_that_window_lacks(
    monkeypatch, tmp_path
) -> None:
    engine = _engine(monkeypatch, tmp_path, 26, _card(24), fits=True)
    view = _running_view(engine)
    launch = _chat(_plan(engine))
    at_launch = 26 * GIB + launch.ctx * launch.slots * _TOKEN_BYTES
    assert launch.est_vram_bytes == at_launch
    # The engine keeps 1 GiB of the card free.
    assert view.tight_roles[WorkerRole.CHAT] == pytest.approx(at_launch - 23 * GIB, abs=2)


def test_a_view_with_no_reading_of_the_cards_keeps_the_warning(monkeypatch, tmp_path) -> None:
    engine = _engine(monkeypatch, tmp_path, 21, _card(24), fits=True)
    # 21 GiB of weights and the target window on a card that gives 23 GiB.
    shortfall = _view(engine).tight_roles[WorkerRole.CHAT]
    assert shortfall == pytest.approx(1 * GIB, abs=2)


def test_a_tight_notice_names_no_engine_when_there_is_one(monkeypatch, tmp_path, caplog) -> None:
    engine = _engine(monkeypatch, tmp_path, 26, _card(24), fits=True)
    engine.name = "quartz"
    with caplog.at_level(logging.WARNING):
        _plan(engine)
    (line,) = _tight_lines(caplog)
    assert line.startswith("Memory is tight for the chat model ")
    assert "quartz" not in line


def test_a_chat_that_is_not_tight_is_charged_at_the_window_it_was_placed_with(
    monkeypatch, tmp_path
) -> None:
    # 16 GiB of weights and the target window need 19 GiB of the 23 GiB.
    engine = _engine(monkeypatch, tmp_path, 16, _card(24), fits=True)
    plan = _plan(engine)
    launch = _chat(plan)
    assert launch.ctx < _TARGET
    assert launch.est_vram_bytes == 19 * GIB


def test_the_launch_window_is_priced_for_every_slot_it_serves(monkeypatch, tmp_path) -> None:
    engine = _engine(monkeypatch, tmp_path, 21, _card(24), fits=True)
    monkeypatch.setattr(planning, "_resolve_chat_slots", lambda *_, **__: 2)
    launch = _chat(_plan(engine))
    assert launch.slots == 2
    assert launch.est_vram_bytes == 21 * GIB + launch.ctx * 2 * _TOKEN_BYTES


def test_a_request_keeps_the_warning_while_the_models_run(monkeypatch, tmp_path) -> None:
    engine = _engine(monkeypatch, tmp_path, 21, _card(24), fits=True)
    assert _running_view(engine).tight_roles == {}
    request = planning.resolve_placement_plan(None, engines=dict.fromkeys(WorkerRole, engine))
    assert request.tight_roles[WorkerRole.CHAT] == pytest.approx(1 * GIB, abs=2)


def test_the_view_and_the_launch_agree_when_another_program_holds_the_card(
    monkeypatch, tmp_path, caplog
) -> None:
    engine = _engine(monkeypatch, tmp_path, 13, _card(24, 15))
    engines = dict.fromkeys(WorkerRole, engine)
    reading = planning.capture_plan_probe(engines)
    with caplog.at_level(logging.WARNING):
        planning.plan_all_launches(engines=engines, reading=reading)
    warned = _tight_lines(caplog)
    assert len(warned) == 1
    # The engine now runs, so the card reads nearly full.
    engine._devices = [_card(24, 1)]
    planning.clear_read_device_cache()
    view = _view(engine)
    assert list(view.tight_roles) == [WorkerRole.CHAT]
    assert (
        planning.tight_memory_text(
            f"the chat model {view.model_refs[WorkerRole.CHAT]}", view.tight_roles[WorkerRole.CHAT]
        )
        == warned[0]
    )
    assert view.devices[0].free_bytes == 1 * GIB


def _held_card_refusal(monkeypatch, tmp_path, chat_gib: float, kind: MemoryKind) -> str:
    """The reason the launch and the view both give for a chat on a card held to 6 GiB free."""
    engine = _engine(monkeypatch, tmp_path, chat_gib, _card(24, 6))
    engine.memory_kind = kind
    engines = dict.fromkeys(WorkerRole, engine)
    reading = planning.capture_plan_probe(engines)
    plan = planning.plan_all_launches(engines=engines, reading=reading)
    refusal = plan.refused_roles[WorkerRole.CHAT]
    assert _view(engine).unlaunched_roles[WorkerRole.CHAT] == refusal
    return refusal


def test_the_view_names_the_other_program_when_the_window_is_too_small(
    monkeypatch, tmp_path
) -> None:
    refusal = _held_card_refusal(monkeypatch, tmp_path, 23.5, MemoryKind.SIZED)
    assert "Other processes hold 18.0 GiB" in refusal


def test_the_view_counts_the_held_memory_against_a_fixed_footprint(monkeypatch, tmp_path) -> None:
    refusal = _held_card_refusal(monkeypatch, tmp_path, 13, MemoryKind.FIXED_RESERVE)
    assert "Another process (18.0 GiB) holds the rest" in refusal
