"""A chat request that names another installed chat model switches the fleet's chat role to it."""

from __future__ import annotations

import contextvars
import logging
import re
import threading
import time
from collections.abc import Generator
from unittest.mock import MagicMock

import pytest

from lilbee.core.client_text import for_client
from lilbee.core.config import active_config, cfg, config_scope
from lilbee.core.config.context import request_config_scope
from lilbee.core.config.model import Config, published_config
from lilbee.providers.base import ChatResult, FinishReason, ProviderError, ProviderErrorKind
from lilbee.providers.fleet import planning
from lilbee.providers.fleet.provider import FleetProvider, _ChatTrial
from lilbee.providers.roles import WorkerRole, chat_switch_refused_message
from lilbee.runtime.cancellation import TaskCancelledError
from tests._async_wait import poll_until
from tests.test_fleet_provider import _counting_client, _fake_launch, _provider_with_clients

A = "org/repo/a.gguf"
B = "org/repo/b.gguf"
TOO_BIG = "org/repo/too-big.gguf"
BROKEN = "org/repo/broken.gguf"
FAILING = "org/repo/failing.gguf"
MESSAGES = [{"role": "user", "content": "hi"}]
_JOIN_S = 10.0


def _answer(model: str) -> ChatResult:
    return ChatResult(text=model, tool_calls=(), finish_reason=FinishReason.STOP)


def _client_for(model: str) -> MagicMock:
    """A counting client that answers with its model's name and drains like the real one."""
    client = _counting_client()
    client.chat_result.return_value = _answer(model)
    client.wait_idle.side_effect = lambda timeout: poll_until(
        lambda: client.in_flight == 0, timeout=timeout
    )
    return client


class _Fleet:
    """A provider whose reload pass plans the chat model of the Config the fleet work reads.

    The fleet work is the real one. The plan refuses ``TOO_BIG`` as not fitting memory,
    ``BROKEN`` fails its load, and ``FAILING`` makes the pass itself fail. The pass drains
    the old chat client through the provider's own drain before it starts the new one.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(cfg, "chat_model", A)
        self.p = _provider_with_clients({WorkerRole.CHAT: [_client_for(A)]})
        self.group = self.p._role_group[WorkerRole.CHAT]
        self.clients = {A: self.p._clients[WorkerRole.CHAT][0]}
        self.reloads: list[str] = []
        self.reload_pass = self._reload_pass
        monkeypatch.setattr(self.p, "_reload_pass", self._run_pass)
        self._plan(A)

    def _plan(self, model: str) -> None:
        p = self.p
        with p._lock:
            p._refused_roles.pop(WorkerRole.CHAT, None)
            p._warm_errors.pop(WorkerRole.CHAT, None)
            if model == TOO_BIG:
                p._clients.pop(WorkerRole.CHAT, None)
                p._launches.pop(self.group, None)
                p._refused_roles[WorkerRole.CHAT] = (
                    f"chat model {model} does not fit available memory and will not be "
                    "served; free up memory or use a smaller model."
                )
                return
            client = self.clients.setdefault(model, _client_for(model))
            client.healthy = model != BROKEN
            if model == BROKEN:
                p._warm_errors[WorkerRole.CHAT] = for_client(
                    ProviderError("unknown model architecture: 'nope'")
                )
            p._clients[WorkerRole.CHAT] = [client]
            p._launches[self.group] = (_fake_launch(WorkerRole.CHAT, model=model),)

    def _run_pass(self, *, force: frozenset[WorkerRole] = frozenset()) -> None:
        self.reload_pass()

    def _reload_pass(self) -> None:
        model = str(active_config().chat_model)
        self.reloads.append(model)
        if model == FAILING:
            raise RuntimeError("the engine reload failed")
        with self.p._lock:
            old = list(self.p._clients.get(WorkerRole.CHAT, ()))
        self.p._drain_clients(old, time.monotonic() + _JOIN_S)
        self._plan(model)

    def served(self) -> str:
        return self.p._role_launches(WorkerRole.CHAT)[0].model

    def write(self, model: str) -> None:
        """A chat model write from another request, applied before this returns."""
        cfg.chat_model = model
        self.p.reload_role(WorkerRole.CHAT, wait=True)


def test_a_chat_model_write_in_a_request_reaches_the_fleet_work(monkeypatch) -> None:
    """The fleet work started by a request plans with the model the request wrote."""
    monkeypatch.setattr(cfg, "chat_model", A)
    p = FleetProvider()
    planned: list[str | None] = []
    monkeypatch.setattr(
        p, "_run_fleet_work", lambda: planned.append(planning._local_model_ref(WorkerRole.CHAT))
    )
    with request_config_scope():
        cfg.chat_model = B
        with p._lock:
            work = p._start_fleet_work()
        work.result()
    assert planned == [B]


def test_chat_for_another_model_reloads_the_chat_role_once(monkeypatch) -> None:
    fleet = _Fleet(monkeypatch)
    assert fleet.p.chat(MESSAGES, model=B).text == B
    assert fleet.p.chat(MESSAGES, model=B).text == B
    assert fleet.reloads == [B]
    assert fleet.served() == B
    assert str(cfg.chat_model) == B
    fleet.clients[A].chat_result.assert_not_called()


def test_a_request_that_names_no_model_gets_the_served_model(monkeypatch) -> None:
    fleet = _Fleet(monkeypatch)
    fleet.p.chat(MESSAGES, model=B)
    assert fleet.p.chat(MESSAGES).text == B
    assert fleet.reloads == [B]


@pytest.mark.parametrize(
    "invoke",
    [
        lambda p: p.chat(MESSAGES, model=B, stream=True),
        lambda p: p.chat_with_tools(MESSAGES, tools=[], model=B),
    ],
    ids=["stream", "chat_with_tools"],
)
def test_every_chat_call_switches_to_the_named_model(monkeypatch, invoke) -> None:
    fleet = _Fleet(monkeypatch)
    invoke(fleet.p)
    assert fleet.reloads == [B]
    assert fleet.served() == B


def test_a_token_count_for_another_model_is_refused_and_never_switches(monkeypatch) -> None:
    fleet = _Fleet(monkeypatch)
    with pytest.raises(ProviderError, match=r"serves the configured chat model \(org/repo/a"):
        fleet.p.count_chat_prompt_tokens(MESSAGES, model=B)
    assert fleet.reloads == []
    assert fleet.served() == A
    fleet.clients[A].count_chat_prompt_tokens.return_value = 7
    assert fleet.p.count_chat_prompt_tokens(MESSAGES, model=A) == 7
    assert fleet.p.count_chat_prompt_tokens(MESSAGES) == 7


def test_the_qualified_spelling_of_the_served_model_does_not_reload(monkeypatch) -> None:
    fleet = _Fleet(monkeypatch)
    fleet.p.chat(MESSAGES, model=f"{A}#gguf")
    assert fleet.reloads == []


def test_a_refused_switch_restores_the_previous_model(monkeypatch) -> None:
    fleet = _Fleet(monkeypatch)
    with pytest.raises(ProviderError, match="does not fit available memory") as excinfo:
        fleet.p.chat(MESSAGES, model=TOO_BIG)
    assert excinfo.value.kind is ProviderErrorKind.BAD_REQUEST
    assert TOO_BIG in str(excinfo.value)
    assert f"The chat model stays '{A}'" in str(excinfo.value)
    assert fleet.reloads == [TOO_BIG, A]
    assert fleet.served() == A
    assert str(cfg.chat_model) == A
    assert fleet.p.chat(MESSAGES).text == A


def test_a_model_that_fails_to_load_restores_the_previous_model(monkeypatch) -> None:
    fleet = _Fleet(monkeypatch)
    with pytest.raises(ProviderError, match="unknown model architecture") as excinfo:
        fleet.p.chat(MESSAGES, model=BROKEN)
    assert excinfo.value.kind is ProviderErrorKind.BAD_REQUEST
    assert BROKEN in str(excinfo.value)
    assert fleet.reloads == [BROKEN, A]
    assert fleet.served() == A


def test_a_failed_reload_restores_the_previous_model_and_raises_its_error(monkeypatch) -> None:
    fleet = _Fleet(monkeypatch)
    with pytest.raises(RuntimeError, match="the engine reload failed"):
        fleet.p.chat(MESSAGES, model=FAILING)
    assert fleet.reloads == [FAILING, A]
    assert str(cfg.chat_model) == A


def test_a_switch_that_leaves_another_model_running_is_refused(monkeypatch) -> None:
    """A reload that ran an older plan leaves the old model: the switch fails, not the answer."""
    fleet = _Fleet(monkeypatch)
    monkeypatch.setattr(fleet, "_plan", lambda _model: None)
    with pytest.raises(ProviderError, match="another chat model started in its place") as excinfo:
        fleet.p.chat(MESSAGES, model=B)
    assert B in str(excinfo.value)
    assert excinfo.value.kind is ProviderErrorKind.STARTING
    fleet.clients[A].chat_result.assert_not_called()


def test_a_switch_waits_for_the_load_of_the_new_model(monkeypatch) -> None:
    fleet = _Fleet(monkeypatch)
    loaded = threading.Event()

    def _warm() -> None:
        time.sleep(0.2)
        loaded.set()

    warm = threading.Thread(target=_warm)
    fleet.p._warm_thread = warm
    warm.start()
    fleet.p.chat(MESSAGES, model=B)
    assert loaded.is_set()


def test_a_switch_logs_old_new_and_seconds(monkeypatch, caplog) -> None:
    fleet = _Fleet(monkeypatch)
    with caplog.at_level(logging.INFO, logger="lilbee.providers.fleet.provider"):
        fleet.p.chat(MESSAGES, model=B)
    lines = [r.getMessage() for r in caplog.records if "switched" in r.getMessage()]
    assert len(lines) == 1
    assert re.fullmatch(rf"Chat model switched from {A} to {B} in \d+\.\d s", lines[0])


def test_the_logged_switch_time_is_the_time_the_switch_took(monkeypatch, caplog) -> None:
    fleet = _Fleet(monkeypatch)
    reload_pass = fleet.reload_pass

    def _slow_pass() -> None:
        time.sleep(0.3)
        reload_pass()

    monkeypatch.setattr(fleet, "reload_pass", _slow_pass)
    with caplog.at_level(logging.INFO, logger="lilbee.providers.fleet.provider"):
        fleet.p.chat(MESSAGES, model=B)
    lines = [r.getMessage() for r in caplog.records if "switched" in r.getMessage()]
    match = re.fullmatch(r".* in (\d+\.\d) s", lines[0])
    assert match is not None
    assert 0.3 <= float(match.group(1)) < _JOIN_S


def test_a_request_for_the_served_model_that_config_does_not_name_writes_it(monkeypatch) -> None:
    """Config naming A while B is served: a request for B makes B the chat model of the run."""
    fleet = _Fleet(monkeypatch)
    fleet._plan(B)
    assert fleet.p.chat(MESSAGES, model=B).text == B
    assert str(cfg.chat_model) == B
    assert fleet.reloads == [B]


def test_the_refused_switch_message_names_both_models_and_the_reason_once() -> None:
    assert chat_switch_refused_message(
        "org/repo/b.gguf", "org/repo/a.gguf", "it does not fit."
    ) == (
        "The chat model 'org/repo/b.gguf' could not start (it does not fit). "
        "The chat model stays 'org/repo/a.gguf'."
    )


def test_a_switch_reload_is_marked_as_a_switch_until_it_ends(monkeypatch) -> None:
    """A request that the switch's reload cuts names the switch; later reloads do not."""
    fleet = _Fleet(monkeypatch)
    reload_pass = fleet.reload_pass
    seen: list[bool] = []

    def _watched_pass() -> None:
        seen.append(fleet.p._chat_switching)
        reload_pass()

    monkeypatch.setattr(fleet, "reload_pass", _watched_pass)
    fleet.p.chat(MESSAGES, model=B)
    assert not fleet.p._chat_switching
    with pytest.raises(ProviderError, match="does not fit"):
        fleet.p.chat(MESSAGES, model=TOO_BIG)
    assert seen == [True, True, True]
    assert not fleet.p._chat_switching


def test_the_wait_for_the_lock_and_the_running_requests_share_one_limit(monkeypatch) -> None:
    fleet = _Fleet(monkeypatch)
    monkeypatch.setattr("lilbee.providers.fleet.provider._RELOAD_GAP_WAIT_S", 5.0)
    untils: list[float] = []
    drain = fleet.p._drain_clients

    def _recorded_drain(clients: list[object], until: float, cancel: object = None) -> None:
        untils.append(until)
        drain(clients, until, cancel)

    monkeypatch.setattr(fleet.p, "_drain_clients", _recorded_drain)
    watched = _WatchedLock()
    monkeypatch.setattr(fleet.p, "_chat_switch", watched)
    watched.acquire()
    asked = threading.Thread(target=lambda: fleet.p.chat(MESSAGES, model=B), name="ask-b")
    asked.start()
    assert poll_until(lambda: "ask-b" in watched.asked, timeout=_JOIN_S)
    time.sleep(0.1)
    released_at = time.monotonic()
    watched.release()
    asked.join(_JOIN_S)
    assert fleet.served() == B
    # The idle wait ends where the lock wait would have, not a whole limit after the lock.
    assert untils[0] < released_at + 5.0


def test_a_request_gives_up_on_a_switch_that_does_not_end(monkeypatch) -> None:
    fleet = _Fleet(monkeypatch)
    monkeypatch.setattr("lilbee.providers.fleet.provider._RELOAD_GAP_WAIT_S", 0.05)
    taken = threading.Event()
    done = threading.Event()

    def _hold() -> None:
        with fleet.p._chat_switch:
            taken.set()
            done.wait(_JOIN_S)

    holder = threading.Thread(target=_hold)
    holder.start()
    try:
        assert taken.wait(_JOIN_S)
        with pytest.raises(ProviderError, match="still switching") as excinfo:
            fleet.p.chat(MESSAGES, model=B)
        assert excinfo.value.kind is ProviderErrorKind.STARTING
        assert str(excinfo.value) == (
            f"The chat model is still switching, so '{B}' could not start yet. "
            "Wait for the switch to finish, then try again."
        )
    finally:
        done.set()
        holder.join(_JOIN_S)
    assert fleet.reloads == []


class _WatchedLock:
    """The chat switch lock, noting each thread that asks for it."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.asked: set[str] = set()

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        self.asked.add(threading.current_thread().name)
        return self._lock.acquire(blocking, timeout)

    def release(self) -> None:
        self._lock.release()

    def __enter__(self) -> None:
        self.acquire()

    def __exit__(self, *exc: object) -> None:
        self.release()


def test_two_requests_for_two_models_never_interleave_switch_and_reservation(monkeypatch) -> None:
    """A switch for model A waits until the request that switched to B has reserved B."""
    fleet = _Fleet(monkeypatch)
    watched = _WatchedLock()
    fleet.p._chat_switch = watched
    switched = threading.Event()
    go_on = threading.Event()
    fit = fleet.p._fit_chat_context

    def _fit_then_wait(*args: object) -> object:
        # Between its switch to B and its reservation, the first request waits here.
        if threading.current_thread().name == "ask-b":
            switched.set()
            go_on.wait(_JOIN_S)
        return fit(*args)

    monkeypatch.setattr(fleet.p, "_fit_chat_context", _fit_then_wait)
    answers: dict[str, str] = {}

    def _ask(model: str) -> None:
        answers[model] = fleet.p.chat(MESSAGES, model=model).text

    ask_b = threading.Thread(target=_ask, args=(B,), name="ask-b")
    ask_a = threading.Thread(target=_ask, args=(A,), name="ask-a")
    ask_b.start()
    assert switched.wait(_JOIN_S)
    ask_a.start()
    assert poll_until(lambda: "ask-a" in watched.asked, timeout=_JOIN_S)
    # The switch back to A cannot start while the B request still holds the lock.
    assert not poll_until(lambda: len(fleet.reloads) > 1, timeout=0.3)
    go_on.set()
    ask_b.join(_JOIN_S)
    ask_a.join(_JOIN_S)
    assert answers == {B: B, A: A}
    assert fleet.reloads == [B, A]


def test_a_request_that_finds_another_model_served_switches_back_before_it_reserves(
    monkeypatch,
) -> None:
    """A retry pick that finds another model served switches back, never runs on it."""
    fleet = _Fleet(monkeypatch)
    fleet.p.chat(MESSAGES, model=B)
    hold = fleet.p._hold_chat_model(B)
    hold.release()
    fleet.write(A)
    pool = fleet.p._chat_pool(hold)
    client = pool.pick(lambda clients: clients[0])
    assert client is fleet.clients[B]
    assert fleet.reloads == [B, A, B]


def test_a_pick_that_finds_another_model_after_its_wait_switches_back(monkeypatch) -> None:
    """A switch that lands between a pick's wait and its read never hands out the other model."""
    fleet = _Fleet(monkeypatch)
    fleet.p.chat(MESSAGES, model=B)
    hold = fleet.p._hold_chat_model(B)
    hold.release()
    require = fleet.p._require_clients
    waits: list[WorkerRole] = []

    def _switch_lands_during_the_wait(role: WorkerRole) -> None:
        # Another request switches to A after this pick's own switch check let go.
        waits.append(role)
        if len(waits) == 1:
            fleet.write(A)
        require(role)

    monkeypatch.setattr(fleet.p, "_require_clients", _switch_lands_during_the_wait)
    pool = fleet.p._chat_pool(hold)
    client = pool.pick(lambda clients: clients[0])
    assert client is fleet.clients[B]
    assert fleet.reloads == [B, A, B]


def test_a_switch_waits_for_an_in_flight_stream(monkeypatch) -> None:
    fleet = _Fleet(monkeypatch)
    resume = threading.Event()

    def _frames(*_args: object, **_kwargs: object) -> Generator[str]:
        yield "one"
        resume.wait(_JOIN_S)
        yield "two"

    fleet.clients[A].chat_stream_items.side_effect = _frames
    stream = fleet.p.chat(MESSAGES, model=A, stream=True)
    asked = threading.Thread(target=lambda: fleet.p.chat(MESSAGES, model=B))
    asked.start()
    # The switch waits for the stream: no reload starts while the A stream runs.
    assert not poll_until(lambda: bool(fleet.reloads), timeout=0.3)
    resume.set()
    assert list(stream) == ["one", "two"]
    asked.join(_JOIN_S)
    assert fleet.served() == B
    assert fleet.clients[A].in_flight == 0


def _stopped_switch(fleet: _Fleet, stop: threading.Event) -> tuple[threading.Thread, list[str]]:
    """A request for the B model on its own thread, and how it ended."""
    ended: list[str] = []

    def ask() -> None:
        try:
            ended.append(fleet.p.chat(MESSAGES, model=B, cancel=stop).text)
        except TaskCancelledError:
            ended.append("stopped")

    asker = threading.Thread(target=ask)
    asker.start()
    return asker, ended


def test_a_stop_during_the_wait_for_a_running_stream_switches_nothing(monkeypatch) -> None:
    fleet = _Fleet(monkeypatch)
    resume, waits, stop = threading.Event(), threading.Event(), threading.Event()

    def _frames(*_args: object, **_kwargs: object) -> Generator[str]:
        yield "one"
        resume.wait(_JOIN_S)
        yield "two"

    fleet.clients[A].chat_stream_items.side_effect = _frames
    drain = fleet.p._drain_clients

    def _noted_drain(*args: object, **kwargs: object) -> None:
        waits.set()
        drain(*args, **kwargs)

    monkeypatch.setattr(fleet.p, "_drain_clients", _noted_drain)
    stream = fleet.p.chat(MESSAGES, model=A, stream=True)
    asker, ended = _stopped_switch(fleet, stop)
    assert waits.wait(_JOIN_S)
    stop.set()
    asker.join(_JOIN_S)
    assert ended == ["stopped"]
    # The stopped switch gives its lock back while the other stream still runs.
    assert poll_until(lambda: fleet.p._chat_switch.acquire(blocking=False), timeout=_JOIN_S)
    fleet.p._chat_switch.release()
    resume.set()
    assert list(stream) == ["one", "two"]
    assert fleet.reloads == []
    assert fleet.served() == A


def test_a_stop_during_the_load_ends_the_request_and_the_model_still_loads(monkeypatch) -> None:
    fleet = _Fleet(monkeypatch)
    loads, go_on, stop = threading.Event(), threading.Event(), threading.Event()
    real_pass = fleet.reload_pass

    def _slow_pass() -> None:
        loads.set()
        assert go_on.wait(_JOIN_S)
        real_pass()

    fleet.reload_pass = _slow_pass
    asker, ended = _stopped_switch(fleet, stop)
    assert loads.wait(_JOIN_S)
    stop.set()
    asker.join(_JOIN_S)
    assert ended == ["stopped"]
    go_on.set()
    assert poll_until(lambda: fleet.served() == B, timeout=_JOIN_S)
    assert fleet.reloads == [B]
    assert fleet.p.chat(MESSAGES, model=B).text == B
    assert fleet.clients[B].chat_result.call_count == 1


def test_a_request_that_names_no_model_waits_while_a_switch_waits(monkeypatch) -> None:
    """No chat request starts on the old model while a switch waits for a running one."""
    fleet = _Fleet(monkeypatch)
    resume = threading.Event()

    def _frames(*_args: object, **_kwargs: object) -> Generator[str]:
        yield "one"
        resume.wait(_JOIN_S)
        yield "two"

    fleet.clients[A].chat_stream_items.side_effect = _frames
    stream = fleet.p.chat(MESSAGES, model=A, stream=True)
    asked = threading.Thread(target=lambda: fleet.p.chat(MESSAGES, model=B))
    asked.start()
    assert poll_until(lambda: fleet.clients[A].wait_idle.called, timeout=_JOIN_S)
    answers: list[str] = []
    unnamed = threading.Thread(target=lambda: answers.append(fleet.p.chat(MESSAGES).text))
    unnamed.start()
    assert not poll_until(lambda: bool(answers), timeout=0.3)
    resume.set()
    assert list(stream) == ["one", "two"]
    asked.join(_JOIN_S)
    unnamed.join(_JOIN_S)
    assert answers == [B]
    fleet.clients[A].chat_result.assert_not_called()


def test_a_launch_that_loads_a_folder_serves_the_reference_it_names(monkeypatch) -> None:
    """A launch that loads a folder names its reference; a request for it reloads nothing."""
    fleet = _Fleet(monkeypatch)
    launch = fleet.p._launches[fleet.group][0]
    launch.argv = ["mlx-lm-server", "--model", "/models/a-folder"]
    assert launch.model == A
    assert fleet.p.chat(MESSAGES, model=A).text == A
    assert fleet.reloads == []


def test_a_request_for_a_newly_configured_model_reloads_the_running_launch(monkeypatch) -> None:
    """A config that names another model does not make the running launch serve it."""
    fleet = _Fleet(monkeypatch)
    monkeypatch.setattr(cfg, "chat_model", B)
    assert fleet.p.chat(MESSAGES, model=B).text == B
    assert fleet.reloads == [B]


class _SettingsWrite:
    """A chat model write from another request, through the settings write the server runs.

    The write runs on its own thread, so it holds no request pin, and it reaches the
    provider's reload as the server's write does.
    """

    MODEL = "org/repo/settings.gguf"

    def __init__(self, fleet: _Fleet, monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
        monkeypatch.setattr(cfg, "data_root", tmp_path)
        services = MagicMock()
        services.reload_role.side_effect = self._reload_from_the_write
        monkeypatch.setattr("lilbee.app.services.peek_services", lambda: services)
        self.fleet = fleet
        self.reloads: list[tuple[WorkerRole, bool]] = []

    def _reload_from_the_write(self, role: WorkerRole, *, wait: bool = False) -> None:
        self.reloads.append((role, wait))
        self.fleet.p.reload_role(role, wait=wait)

    def land(self) -> None:
        from lilbee.app.settings import apply_settings_update
        from lilbee.core.config.enums import SettingCaller

        writer = threading.Thread(
            target=apply_settings_update,
            args=({"chat_model": self.MODEL},),
            kwargs={"caller": SettingCaller.HOST},
        )
        writer.start()
        writer.join(_JOIN_S)


def test_a_settings_write_during_the_load_gives_the_retryable_error(monkeypatch, tmp_path) -> None:
    """A write from another request that replaces the model being loaded is not a failed load."""
    fleet = _Fleet(monkeypatch)
    write = _SettingsWrite(fleet, monkeypatch, tmp_path)
    reload_pass = fleet.reload_pass

    def _write_lands_while_the_model_loads() -> None:
        reload_pass()
        if not write.reloads:
            write.land()

    monkeypatch.setattr(fleet, "reload_pass", _write_lands_while_the_model_loads)
    with (
        request_config_scope(),
        pytest.raises(ProviderError, match="another chat model started in its place") as excinfo,
    ):
        fleet.p.chat(MESSAGES, model=B)
    assert excinfo.value.kind is ProviderErrorKind.STARTING
    assert write.reloads == [(WorkerRole.CHAT, False)]
    assert str(cfg.chat_model) == write.MODEL
    assert fleet.reloads == [B, write.MODEL]
    assert fleet.served() == write.MODEL


def test_a_pick_for_another_role_does_not_wait_for_a_chat_switch(monkeypatch) -> None:
    """An embed pick goes on while another thread holds the chat switch lock."""
    monkeypatch.setattr(cfg, "chat_model", A)
    embed = _counting_client()
    p = _provider_with_clients({WorkerRole.CHAT: [_client_for(A)], WorkerRole.EMBED: [embed]})
    held = threading.Event()
    done = threading.Event()

    def _switch_in_progress() -> None:
        with p._chat_switch:
            held.set()
            done.wait(_JOIN_S)

    switch = threading.Thread(target=_switch_in_progress)
    switch.start()
    assert held.wait(_JOIN_S)
    picked: list[MagicMock] = []
    pick = threading.Thread(
        target=lambda: picked.append(p._live_pool(WorkerRole.EMBED).pick(lambda cs: cs[0]))
    )
    pick.start()
    try:
        assert poll_until(lambda: bool(picked), timeout=2.0)
    finally:
        done.set()
        switch.join(_JOIN_S)
        pick.join(_JOIN_S)
    assert picked == [embed]


def test_a_switch_with_no_chat_clients_reloads_the_model(monkeypatch) -> None:
    """A fleet whose chat role has no client yet still switches to the named model."""
    fleet = _Fleet(monkeypatch)
    with fleet.p._lock:
        fleet.p._clients.pop(WorkerRole.CHAT)
    assert fleet.p.chat(MESSAGES, model=B).text == B
    assert fleet.reloads == [B]


def _planned_chat_model() -> str:
    return str(planning._local_model_ref(WorkerRole.CHAT))


def _write_in_a_request(p: FleetProvider, model: str) -> None:
    """Write *model* as the chat model from a request of its own, as a settings route does."""

    def write() -> None:
        with request_config_scope():
            cfg.chat_model = model
            p.reload_role(WorkerRole.CHAT)

    writer = threading.Thread(target=write)
    writer.start()
    writer.join(_JOIN_S)


def test_a_settings_write_from_another_request_is_the_one_planned(monkeypatch) -> None:
    """A pass that starts after a second request wrote plans that write, not the starter's."""
    monkeypatch.setattr(cfg, "chat_model", A)
    p = _provider_with_clients({WorkerRole.CHAT: [_client_for(A)]})
    planned: list[str] = []
    in_first_pass = threading.Event()
    go_on = threading.Event()

    def _held_pass(force: frozenset[WorkerRole] = frozenset()) -> None:
        planned.append(_planned_chat_model())
        in_first_pass.set()
        go_on.wait(_JOIN_S)

    monkeypatch.setattr(p, "_reload_pass", _held_pass)
    _write_in_a_request(p, B)
    assert in_first_pass.wait(_JOIN_S)
    _write_in_a_request(p, TOO_BIG)
    go_on.set()
    assert poll_until(lambda: p._fleet_work is None, timeout=_JOIN_S)
    assert planned == [B, TOO_BIG]


def test_a_library_config_plans_its_own_chat_model(monkeypatch) -> None:
    """Fleet work that a library call starts plans the call's Config, not the published one."""
    monkeypatch.setattr(cfg, "chat_model", A)
    p = _provider_with_clients({WorkerRole.CHAT: [_client_for(A)]})
    planned: list[str] = []
    monkeypatch.setattr(
        p, "_reload_pass", lambda force=frozenset(): planned.append(_planned_chat_model())
    )
    own = published_config().model_copy()
    own.chat_model = B
    with config_scope(own):
        p.reload_role(WorkerRole.CHAT, wait=True)
    assert planned == [B]
    assert str(cfg.chat_model) == A


def test_a_thread_of_a_trial_step_plans_the_published_config_in_later_work(monkeypatch) -> None:
    """A warm thread copies the context of its step; fleet work it starts later reads no trial."""
    monkeypatch.setattr(cfg, "chat_model", A)
    p = _provider_with_clients({WorkerRole.CHAT: [_client_for(A)]})
    planned: list[str] = []
    of_the_trial_step: list[contextvars.Context] = []

    def _pass(force: frozenset[WorkerRole] = frozenset()) -> None:
        planned.append(_planned_chat_model())
        if not of_the_trial_step:
            of_the_trial_step.append(contextvars.copy_context())

    monkeypatch.setattr(p, "_reload_pass", _pass)
    with p._lock:
        p._chat_trial = _ChatTrial(B)
        work = p._want_pass()
    assert work is not None
    work.result()
    with p._lock:
        p._chat_trial = None
    of_the_trial_step[0].run(lambda: p.reload_role(WorkerRole.CHAT, wait=True))
    assert planned == [B, A]


def _library_config(chat_model: str) -> Config:
    """The Config of a library call: a copy of the published one that names *chat_model*."""
    own = published_config().model_copy()
    own.chat_model = chat_model
    return own


def test_a_refused_switch_in_a_library_call_leaves_the_model_of_its_config(monkeypatch) -> None:
    """The model that stays is the chat model of the call's Config, not the published one."""
    fleet = _Fleet(monkeypatch)
    own = _library_config(B)
    with config_scope(own), pytest.raises(ProviderError, match="does not fit") as excinfo:
        fleet.p.chat(MESSAGES, model=TOO_BIG)
    assert f"The chat model stays '{B}'" in str(excinfo.value)
    assert fleet.reloads == [TOO_BIG, B]
    assert fleet.served() == B
    assert str(own.chat_model) == B
    assert str(published_config().chat_model) == A


def test_a_library_call_for_the_model_of_its_config_starts_no_switch(monkeypatch) -> None:
    """A request for the served model that the call's Config names reloads nothing."""
    fleet = _Fleet(monkeypatch)
    with config_scope(_library_config(B)):
        fleet.p.reload_role(WorkerRole.CHAT, wait=True)
        assert fleet.p.chat(MESSAGES, model=B).text == B
    assert fleet.reloads == [B]
    assert fleet.served() == B
    assert str(published_config().chat_model) == A


def test_a_library_write_that_does_not_load_keeps_the_model_from_before(monkeypatch) -> None:
    """The switch end reads the written model from the call's Config, not the published one."""
    fleet = _Fleet(monkeypatch)
    own = _library_config(A)
    reload_pass = fleet.reload_pass

    def write_after_the_plan_of_the_trial() -> None:
        reload_pass()
        if fleet.reloads == [B]:
            own.chat_model = TOO_BIG
            fleet.p.reload_role(WorkerRole.CHAT)

    monkeypatch.setattr(fleet, "reload_pass", write_after_the_plan_of_the_trial)
    with (
        config_scope(own),
        pytest.raises(ProviderError, match="another chat model started in its place") as excinfo,
    ):
        fleet.p.chat(MESSAGES, model=B)
    assert excinfo.value.kind is ProviderErrorKind.STARTING
    assert fleet.reloads == [B, TOO_BIG, A]
    assert fleet.served() == A
    notice = fleet.p.chat_write_refusal()
    assert notice is not None
    assert f"The chat model '{TOO_BIG}' is saved in the settings and could not start" in notice
    assert f"The chat model '{A}' keeps running" in notice
    assert str(own.chat_model) == TOO_BIG
    assert str(published_config().chat_model) == A


@pytest.mark.parametrize("model", [TOO_BIG, BROKEN])
def test_a_refused_switch_tells_a_client_both_models(monkeypatch, model: str) -> None:
    fleet = _Fleet(monkeypatch)
    with pytest.raises(ProviderError) as caught:
        fleet.p.chat(MESSAGES, model=model)

    assert caught.value.client_message == str(caught.value)
    assert model in caught.value.client_message and A in caught.value.client_message


def test_a_switch_that_a_newer_choice_replaced_tells_a_client_so(monkeypatch) -> None:
    fleet = _Fleet(monkeypatch)

    def _replaced(*_args: object) -> None:
        fleet.p._chat_trial = None
        raise ProviderError("the load of the other model failed", public_message="the load failed")

    monkeypatch.setattr(fleet.p, "_load_chat_trial", _replaced)
    with pytest.raises(ProviderError) as caught:
        fleet.p.chat(MESSAGES, model=B)

    assert caught.value.client_message == chat_switch_refused_message(
        B, A, "another chat model started in its place; try again"
    )
