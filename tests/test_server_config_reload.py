"""A running server takes the config.toml another process wrote before it answers."""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Iterator
from typing import Any

import pytest
from litestar.testing import TestClient

from lilbee.app import config_follow
from lilbee.app import services as svc_mod
from lilbee.app import settings as app_settings
from lilbee.app.services import set_services
from lilbee.app.settings import OCR_OFF_VISION_NOTICE
from lilbee.core import settings as persistent_settings
from lilbee.core.config import CONFIG_FILE_NAME, cfg
from lilbee.core.config.enums import LlmProvider, OcrMode, SettingCaller
from lilbee.core.toml_read import load_toml
from lilbee.providers import engine_params
from tests.conftest import make_mock_services


@pytest.fixture(autouse=True)
def isolated_env(tmp_path):
    snapshot = cfg.model_copy()
    cfg.data_root = tmp_path / "project"
    cfg.data_dir = cfg.data_root / "data"
    cfg.documents_dir = cfg.data_root / "documents"
    cfg.lancedb_dir = cfg.data_dir / "lancedb"
    cfg.data_root.mkdir(parents=True)
    set_services(make_mock_services())
    yield tmp_path
    set_services(None)
    for name in type(cfg).model_fields:
        setattr(cfg, name, getattr(snapshot, name))


@pytest.fixture()
def client() -> Iterator[TestClient]:
    import lilbee.server.auth as auth_mod
    from lilbee.server.app import create_app

    auth_mod.session_manager.disable()
    yield TestClient(create_app())
    auth_mod.session_manager.cleanup()


_MTIME_NS = 1_700_000_000_000_000_000


def _write_from_another_process(key: str, value: Any, tick: int = 1) -> None:
    """Write config.toml the way the CLI does, with an mtime no earlier write had."""
    persistent_settings.update_values(cfg.data_root, {key: value})
    stamp = _MTIME_NS + tick * 1_000_000_000
    os.utime(cfg.data_root / CONFIG_FILE_NAME, ns=(stamp, stamp))


def _count_calls(monkeypatch: pytest.MonkeyPatch, owner: object, name: str) -> list[Any]:
    """Record each call of *owner.name* and still run it."""
    calls: list[Any] = []
    real = getattr(owner, name)

    def spy(*args: Any, **kwargs: Any) -> Any:
        calls.append(args[0] if args else None)
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, name, spy)
    return calls


def test_the_next_settings_read_shows_a_value_another_process_wrote(client):
    assert client.get("/api/config").json()["top_k"] == cfg.top_k
    _write_from_another_process("top_k", 17)
    assert client.get("/api/config").json()["top_k"] == 17
    assert cfg.top_k == 17


def test_an_unchanged_file_is_not_read_again(client, monkeypatch):
    _write_from_another_process("top_k", 17)
    assert client.get("/api/config").json()["top_k"] == 17
    reads = _count_calls(monkeypatch, persistent_settings, "read_persisted")
    assert client.get("/api/config").json()["top_k"] == 17
    assert client.get("/api/config").json()["top_k"] == 17
    assert reads == []


def test_a_write_through_the_settings_api_is_not_settled_again(client, monkeypatch):
    assert client.patch("/api/config", json={"top_k": 9}).status_code == 200
    settles = _count_calls(monkeypatch, app_settings, "_settle")
    assert client.get("/api/config").json()["top_k"] == 9
    assert settles == []
    _write_from_another_process("temperature", 0.25)
    assert client.get("/api/config").json()["temperature"] == 0.25
    assert settles == [{"temperature"}]


def test_a_rebuild_setting_applies_and_says_a_rebuild_is_needed(client, caplog):
    new_size = cfg.chunk_size + 64
    _write_from_another_process("chunk_size", new_size)
    with caplog.at_level(logging.WARNING, logger="lilbee.server.app"):
        assert client.get("/api/config").json()["chunk_size"] == new_size
    assert [r.getMessage() for r in caplog.records if "rebuild" in r.getMessage()] == [
        "config.toml changed a setting the library was built with; run lilbee rebuild."
    ]


def test_a_vision_model_ocr_leaves_unused_is_logged_as_the_settings_api_warns(client, caplog):
    cfg.ocr = OcrMode.OFF
    vision = "org/Test-Vision-GGUF/test-vision-Q4_K_M.gguf"
    _write_from_another_process("vision_model", vision)
    with caplog.at_level(logging.WARNING, logger="lilbee.server.app"):
        assert client.get("/api/config").json()["vision_model"] == vision
    assert [r.getMessage() for r in caplog.records] == [OCR_OFF_VISION_NOTICE.format(model=vision)]


def test_a_server_on_a_missing_data_root_creates_nothing_by_reading(tmp_path):
    import lilbee.server.auth as auth_mod
    from lilbee.server.app import create_app

    cfg.data_root = tmp_path / "missing"
    auth_mod.session_manager.disable()
    try:
        assert TestClient(create_app()).get("/api/config").status_code == 200
    finally:
        auth_mod.session_manager.cleanup()
    assert not cfg.data_root.exists()


def test_a_reload_that_fails_serves_the_settings_in_memory_and_logs_once(
    client, monkeypatch, caplog
):
    def broken(root: object) -> object:
        raise OSError("disk went away")

    before = cfg.top_k
    _write_from_another_process("top_k", before + 5)
    with monkeypatch.context() as broken_read:
        broken_read.setattr(persistent_settings, "read_persisted", broken)
        with caplog.at_level(logging.ERROR, logger="lilbee.server.app"):
            assert client.get("/api/health").status_code == 200
            assert client.get("/api/config").json()["top_k"] == before
        assert [r.getMessage() for r in caplog.records] == [
            "Could not take the changes in config.toml; the server keeps its current settings."
        ]
        _write_from_another_process("top_k", before + 6, tick=2)
        with caplog.at_level(logging.ERROR, logger="lilbee.server.app"):
            assert client.get("/api/health").status_code == 200
        assert len(caplog.records) == 2
    assert client.get("/api/config").json()["top_k"] == before + 6


_FIRST = {"top_k": 7, "temperature": 0.3, "chunk_size": 448, "lilbee_name": "a" * 120}
_SECOND = {"top_k": 9, "temperature": 0.6, "chunk_size": 512, "lilbee_name": "b" * 120}


def _seen(client: TestClient) -> dict[str, Any]:
    body = client.get("/api/config").json()
    return {key: body[key] for key in _FIRST}


def _toml_of(values: dict[str, Any]) -> bytes:
    import tomli_w

    return tomli_w.dumps(values).encode()


def _rewrite_in_place(data: bytes, tick: int) -> None:
    """Truncate config.toml and write *data* into it, as an editor that saves in place."""
    path = cfg.data_root / CONFIG_FILE_NAME
    with path.open("r+b") as f:
        f.truncate(0)
        f.write(data)
    stamp = _MTIME_NS + tick * 1_000_000_000
    os.utime(path, ns=(stamp, stamp))


@pytest.fixture()
def first_file_taken(client: TestClient) -> TestClient:
    persistent_settings.update_values(cfg.data_root, _FIRST)
    os.utime(cfg.data_root / CONFIG_FILE_NAME, ns=(_MTIME_NS, _MTIME_NS))
    assert _seen(client) == _FIRST
    return client


def test_half_of_a_file_written_in_place_leaves_every_value_as_it_was(first_file_taken):
    second = _toml_of(_SECOND)
    _rewrite_in_place(second[: len(second) // 2], tick=1)
    assert _seen(first_file_taken) == _FIRST
    _rewrite_in_place(second, tick=2)
    assert _seen(first_file_taken) == _SECOND


def test_a_reading_the_file_changed_under_is_not_taken_and_the_next_request_takes_it(
    first_file_taken, monkeypatch
):
    real = persistent_settings.persisted_values
    rewrites: list[int] = []

    def read_while_an_editor_saves(root: Any) -> Any:
        if rewrites:
            return real(root)
        rewrites.append(1)
        values = real(root)
        _rewrite_in_place(_toml_of(_SECOND), tick=2)
        return values

    monkeypatch.setattr(persistent_settings, "persisted_values", read_while_an_editor_saves)
    _rewrite_in_place(b"", tick=1)
    assert _seen(first_file_taken) == _FIRST
    assert rewrites == [1]
    assert _seen(first_file_taken) == _SECOND


def test_a_settings_write_over_a_file_changed_under_its_read_keeps_the_file(
    first_file_taken, monkeypatch
):
    import tomllib

    path = cfg.data_root / CONFIG_FILE_NAME
    second = _toml_of(_SECOND)
    rewrites: list[int] = []

    def load_while_an_editor_saves(f: Any) -> dict[str, Any]:
        if rewrites:
            return load_toml(f)
        rewrites.append(1)
        _rewrite_in_place(b"", tick=1)
        values = load_toml(f)
        _rewrite_in_place(second, tick=2)
        return values

    monkeypatch.setattr(persistent_settings, "load_toml", load_while_an_editor_saves)
    response = first_file_taken.patch("/api/config", json={"top_k": 21})
    assert response.status_code == 503
    assert response.json()["detail"] == "The config file changed while lilbee read it. Try again."
    # The refused write puts nothing on disk: the file holds exactly the editor's bytes.
    assert path.read_bytes() == second
    assert tomllib.loads(path.read_bytes().decode()) == _SECOND
    assert cfg.top_k == _FIRST["top_k"]
    assert rewrites == [1]
    assert first_file_taken.patch("/api/config", json={"top_k": 21}).status_code == 200
    assert _seen(first_file_taken) == {**_SECOND, "top_k": 21}


def test_a_provider_switch_waits_for_a_restart_as_the_settings_api_refuses_it(client, caplog):
    before = cfg.llm_provider
    other = LlmProvider.REMOTE if before != LlmProvider.REMOTE else LlmProvider.AUTO
    patch = client.patch("/api/config", json={"llm_provider": other.value})
    assert patch.status_code == 400
    _write_from_another_process("llm_provider", other.value)
    with caplog.at_level(logging.WARNING, logger="lilbee.app.settings"):
        assert client.get("/api/config").json()["llm_provider"] == before
        assert client.get("/api/config").json()["llm_provider"] == before
    assert cfg.llm_provider == before
    notes = [r.getMessage() for r in caplog.records if "llm_provider" in r.getMessage()]
    assert notes == ["config.toml now sets llm_provider; restart this process to use it."]


class _LockThatSeesWaiters:
    """The follower's lock, with an event set when a second taker starts to wait for it."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._attempts = 0
        self.second_waits = threading.Event()

    def __enter__(self) -> None:
        self._attempts += 1
        if self._attempts == 2:
            self.second_waits.set()
        self._inner.acquire()

    def __exit__(self, *_exc: object) -> None:
        self._inner.release()


def test_the_engine_retry_take_and_a_request_take_settle_one_write_once(
    client, monkeypatch, caplog
):
    follower = svc_mod._state.follower
    assert follower is not None
    lock = _LockThatSeesWaiters(follower._lock)
    monkeypatch.setattr(follower, "_lock", lock)
    real_adopt = config_follow.adopt_external_changes
    inside: list[int] = []
    most_inside: list[int] = []
    # The engine's retry take, which runs the follower's refresh_now.
    retry = threading.Thread(target=svc_mod._take_through_the_process_follower)

    def adopt_while_the_retry_waits(reading: Any, **kwargs: Any) -> Any:
        inside.append(1)
        most_inside.append(len(inside))
        if not retry.is_alive() and not lock.second_waits.is_set():
            retry.start()
            assert lock.second_waits.wait(timeout=10)
        try:
            return real_adopt(reading, **kwargs)
        finally:
            inside.pop()

    monkeypatch.setattr(config_follow, "adopt_external_changes", adopt_while_the_retry_waits)
    settles = _count_calls(monkeypatch, app_settings, "_settle")
    _write_from_another_process("top_k", 17)
    with caplog.at_level(logging.INFO, logger="lilbee.app.config_follow"):
        assert client.get("/api/config").json()["top_k"] == 17
        retry.join(timeout=10)
    assert not retry.is_alive()
    assert max(most_inside) == 1
    assert len(most_inside) == 2  # the request and the retry each checked the file
    assert settles == [{"top_k"}]
    assert [r.getMessage() for r in caplog.records if r.getMessage().startswith("Took")] == [
        "Took top_k from config.toml."
    ]


def test_the_engine_retry_in_serve_takes_a_key_the_library_was_built_with(client):
    """serve runs until it is stopped, so its engine retry takes chunk_size as a request does."""
    start = cfg.chunk_size
    _write_from_another_process("chunk_size", start * 2)
    follower = svc_mod._state.follower
    assert follower is not None
    follower.take_now()
    assert cfg.chunk_size == start * 2


def _start_with_chunk_size_in_the_file(written: bool) -> app_settings.ConfigReading:
    """A running process's reading of a config.toml that does or does not set the default size."""
    if written:
        _write_from_another_process("chunk_size", 512)
    persistent_settings.overlay_persisted_settings(cfg.data_root)
    return app_settings.start_config_reading()


def _change_chunk_size_from_another_process(written: bool) -> None:
    """Add the default chunk_size to config.toml, or remove it."""
    if written:
        _write_from_another_process("chunk_size", 512, tick=2)
        return
    persistent_settings.delete_values(cfg.data_root, ["chunk_size"])
    stamp = _MTIME_NS + 2_000_000_000
    os.utime(cfg.data_root / CONFIG_FILE_NAME, ns=(stamp, stamp))


@pytest.mark.parametrize(("written", "size"), [(True, 512), (False, 384)])
def test_a_default_chunk_size_another_process_writes_or_removes_is_followed(written, size):
    start = _start_with_chunk_size_in_the_file(not written)
    _change_chunk_size_from_another_process(written)
    app_settings.adopt_external_changes(start)
    assert engine_params.chunk_size_for(512, cfg) == size


def test_a_default_chunk_size_this_process_saved_is_not_taken_again():
    start = _start_with_chunk_size_in_the_file(False)
    app_settings.apply_settings_update({"chunk_size": 512}, caller=SettingCaller.HOST)
    _, result = app_settings.adopt_external_changes(start)
    assert result is None


@pytest.mark.parametrize("written", [True, False])
@pytest.mark.parametrize(("window", "rebuild"), [(512, True), (8192, False)])
def test_a_follow_asks_for_a_rebuild_only_when_the_size_in_use_moves(
    monkeypatch, written, window, rebuild
):
    svc_mod.get_services().provider.embed_train_window.return_value = window
    monkeypatch.setattr(app_settings, "index_has_chunks", lambda: True)
    start = _start_with_chunk_size_in_the_file(not written)
    _change_chunk_size_from_another_process(written)
    _, result = app_settings.adopt_external_changes(start)
    assert result is not None
    assert result.reindex_required is rebuild
