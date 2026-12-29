"""Settings write boundary to model cache eviction wiring."""

from __future__ import annotations

from unittest import mock

import pytest

from lilbee.app.settings import adopt_external_changes, apply_settings_update, read_config_state
from lilbee.cli.tui.app import LilbeeApp
from lilbee.cli.tui.screens.chat import ChatScreen
from lilbee.core import settings as persistent_settings
from lilbee.core.config import cfg
from lilbee.core.config.enums import OcrMode, SettingCaller
from lilbee.providers.base import LLMProvider
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import LilbeeAppHost, await_chat


class _RecordingProvider:
    """Stand-in provider recording the lifecycle calls the boundary makes.

    ``reloaded_roles`` and ``replanned`` capture the off-thread reload that a
    load-affecting change routes to, named by role or not.
    """

    def __init__(self) -> None:
        self.reloaded_roles: list[object] = []
        self.replanned = 0

    def reload_role(self, role: object, *, wait: bool = False) -> None:
        self.reloaded_roles.append(role)

    def replan_fleet(self, *, wait: bool = False) -> None:
        self.replanned += 1

    def chat_write_refusal(self) -> str | None:
        return None

    def embed_train_window(self) -> int | None:
        return None

    def vision_ocr(
        self, image_bytes: bytes, model: str, prompt: str = "", *, timeout: float | None = None
    ) -> str:
        return ""

    def role_ready(self, role: object) -> bool:
        # The bottom TaskBar polls chat readiness on every screen; report ready so
        # this settings-eviction host isn't treated as mid-warm.
        return True

    def warm_progress(self) -> None:
        return None

    def warm_pending(self) -> bool:
        return False


@pytest.fixture(autouse=True)
def _isolated_cfg(tmp_path):
    snapshot = cfg.model_copy()
    cfg.data_root = tmp_path
    cfg.data_dir = tmp_path / "data"
    cfg.documents_dir = tmp_path / "documents"
    cfg.models_dir = tmp_path / "models"
    cfg.lancedb_dir = tmp_path / "data" / "lancedb"
    cfg.chat_model = "ollama/test-chat-model:v1"
    cfg.embedding_model = "ollama/test-embed-model:v1"
    cfg.wiki = False
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    cfg.documents_dir.mkdir(parents=True, exist_ok=True)
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    cfg.lancedb_dir.mkdir(parents=True, exist_ok=True)
    yield
    for name in type(snapshot).model_fields:
        setattr(cfg, name, getattr(snapshot, name))


def _install_recording_provider() -> _RecordingProvider:
    """Replace the services container with one whose provider records lifecycle calls."""
    from lilbee.app.services import set_services

    provider = _RecordingProvider()
    services = mock.MagicMock()
    services.provider = provider
    # Mirror the real Services.reload_role pass-through so the boundary's
    # per-role reload reaches the recording provider.
    services.reload_role = provider.reload_role
    set_services(services)
    return provider


def _restore_services() -> None:
    from lilbee.app.services import set_services

    set_services(None)


def test_role_agnostic_load_key_replans_the_fleet():
    """num_ctx has no single owning role, so the re-plan finds the roles it moves."""
    provider = _install_recording_provider()
    try:
        apply_settings_update({"num_ctx": 4096}, caller=SettingCaller.HOST)
        assert provider.replanned == 1
        assert provider.reloaded_roles == []
    finally:
        _restore_services()


def test_num_ctx_max_change_replans_the_fleet():
    """num_ctx_max feeds the chat ctx picker but is role-agnostic at this layer,
    so it routes to the fleet re-plan, not a per-role reload."""
    provider = _install_recording_provider()
    try:
        apply_settings_update({"num_ctx_max": 131072}, caller=SettingCaller.HOST)
        assert provider.replanned == 1
        assert provider.reloaded_roles == []
    finally:
        _restore_services()


def test_kv_cache_type_change_replans_the_fleet():
    """kv_cache_type is a load-time launch flag; a change re-plans the fleet so the
    role it moves respawns under the new value."""
    from lilbee.core.config.enums import KvCacheType

    provider = _install_recording_provider()
    try:
        apply_settings_update({"kv_cache_type": KvCacheType.Q8_0}, caller=SettingCaller.HOST)
        assert provider.replanned == 1
        assert provider.reloaded_roles == []
    finally:
        _restore_services()


def test_chunk_size_change_replans_the_fleet():
    """chunk_size sizes the embed window and owns no role, so it takes the fleet re-plan."""
    provider = _install_recording_provider()
    try:
        apply_settings_update({"chunk_size": 1024}, caller=SettingCaller.HOST)
        assert provider.replanned == 1
        assert provider.reloaded_roles == []
    finally:
        _restore_services()


_ROLE_AGNOSTIC_LOAD_WRITES: dict[str, object] = {
    "num_ctx": 4096,
    "num_ctx_max": 131072,
    "chat_n_ctx_target": 16384,
    "kv_cache_type": "q8_0",
    "n_gpu_layers": 12,
    "cpu_moe": True,
    "n_cpu_moe": 4,
    "flash_attention": True,
    "ngram_speculation": True,
    "mtp_speculation": False,
    "reranker_type": "llm",
    "chunk_size": 1024,
    "gpu_memory_fraction": 0.5,
    "usable_vram_fraction": 0.7,
    "system_memory_reserve_gb": 2.0,
}


def test_every_role_agnostic_load_key_has_a_drop_case():
    """A key added to LOAD_AFFECTING_KEYS must name its write here, or this fails."""
    from lilbee.core.config.keys import LOAD_AFFECTING_KEYS
    from lilbee.providers.roles import MODEL_ROLE_FIELDS

    assert set(_ROLE_AGNOSTIC_LOAD_WRITES) == LOAD_AFFECTING_KEYS - MODEL_ROLE_FIELDS


@pytest.mark.parametrize("key", sorted(_ROLE_AGNOSTIC_LOAD_WRITES))
def test_each_role_agnostic_load_key_replans_the_fleet(key):
    """Each launch-argument key re-plans the fleet once and reloads no single role."""
    provider = _install_recording_provider()
    try:
        apply_settings_update({key: _ROLE_AGNOSTIC_LOAD_WRITES[key]}, caller=SettingCaller.HOST)
        assert provider.replanned == 1
        assert provider.reloaded_roles == []
    finally:
        _restore_services()


def test_gpu_memory_fraction_taken_from_the_file_replans_the_fleet():
    """A change another process wrote re-plans the fleet when this process adopts it."""
    provider = _install_recording_provider()
    try:
        reading = read_config_state()
        persistent_settings.update_values(cfg.data_root, {"gpu_memory_fraction": 0.5})
        _after, result = adopt_external_changes(reading)
        assert result is not None
        assert result.updated == ["gpu_memory_fraction"]
        assert provider.replanned == 1
    finally:
        _restore_services()


def test_embed_and_rerank_model_change_reloads_only_those_roles():
    """Switching embedding_model / reranker_model reloads just that role's server
    off-thread; no second re-plan runs (other roles keep serving)."""
    from lilbee.providers.roles import WorkerRole

    provider = _install_recording_provider()
    try:
        apply_settings_update(
            {"embedding_model": "nomic-ai/nomic-embed-text-v1.5-GGUF"}, caller=SettingCaller.HOST
        )
        apply_settings_update(
            {"reranker_model": "ggml-org/bge-reranker-v2-m3-Q8_0-GGUF"}, caller=SettingCaller.HOST
        )
        assert provider.reloaded_roles == [WorkerRole.EMBED, WorkerRole.RERANK]
        assert provider.replanned == 0
    finally:
        _restore_services()


def test_embedding_model_change_derives_embedding_dim(monkeypatch):
    """Switching embedding_model re-derives the model's output width from its GGUF header."""
    from lilbee.app import settings as settings_mod

    _install_recording_provider()
    try:
        monkeypatch.setattr(settings_mod, "_embedder_dim", lambda _ref, *_, **_kw: 4096)
        apply_settings_update(
            {"embedding_model": "Qwen/Qwen3-Embedding-8B-GGUF/x.gguf"}, caller=SettingCaller.HOST
        )
        assert cfg.embedding_dim == 4096
    finally:
        _restore_services()


def test_embedding_model_change_leaves_dim_when_unreadable(monkeypatch):
    """An unresolvable/headerless embedder leaves embedding_dim untouched (no crash)."""
    from lilbee.app import settings as settings_mod

    _install_recording_provider()
    cfg.embedding_dim = 768
    try:
        monkeypatch.setattr(settings_mod, "_embedder_dim", lambda _ref, *_, **_kw: None)
        apply_settings_update(
            {"embedding_model": "some/unreadable.gguf"}, caller=SettingCaller.HOST
        )
        assert cfg.embedding_dim == 768
    finally:
        _restore_services()


def test_embedder_dim_reads_embedding_length(monkeypatch):
    from pathlib import Path

    from lilbee.app.settings import _embedder_dim

    monkeypatch.setattr(
        "lilbee.providers.engine_params.resolve_model_path",
        lambda _ref, _registry=None: Path("/x.gguf"),
    )
    monkeypatch.setattr(
        "lilbee.providers.gguf_meta.read_gguf_metadata",
        lambda _p, **_kw: {"architecture": "bert", "embedding_length": "384"},
    )
    assert _embedder_dim("ref") == 384


def test_embedder_dim_handles_unresolvable_and_missing(monkeypatch):
    from pathlib import Path

    from lilbee.app.settings import _embedder_dim

    def boom(_ref, _registry=None):
        raise OSError("not installed")

    monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", boom)
    assert _embedder_dim("ref") is None

    monkeypatch.setattr(
        "lilbee.providers.engine_params.resolve_model_path",
        lambda _ref, _registry=None: Path("/x.gguf"),
    )
    monkeypatch.setattr(
        "lilbee.providers.gguf_meta.read_gguf_metadata", lambda _p, **_kw: {"architecture": "bert"}
    )
    assert _embedder_dim("ref") is None

    # Non-integer or non-positive embedding_length is junk -> leave dim untouched.
    monkeypatch.setattr(
        "lilbee.providers.gguf_meta.read_gguf_metadata",
        lambda _p, **_kw: {"embedding_length": "notanint"},
    )
    assert _embedder_dim("ref") is None
    monkeypatch.setattr(
        "lilbee.providers.gguf_meta.read_gguf_metadata", lambda _p, **_kw: {"embedding_length": "0"}
    )
    assert _embedder_dim("ref") is None


def test_resolve_model_path_with_registry_skips_get_services(monkeypatch):
    """A passed registry resolves WITHOUT reaching for get_services -- the re-entrancy
    break that lets reconcile_embedding_dim run inside get_services' own construction."""
    from pathlib import Path

    from lilbee.providers import engine_params

    def explode():
        raise AssertionError("get_services must not be called when a registry is passed")

    monkeypatch.setattr("lilbee.app.services.get_services", explode)
    fake_registry = mock.MagicMock()
    fake_registry.resolve.return_value = Path("/m/embed.gguf")
    assert engine_params.resolve_model_path("ref", fake_registry) == Path("/m/embed.gguf")
    fake_registry.resolve.assert_called_once_with("ref")


def test_embedder_dim_forwards_registry(monkeypatch):
    """_embedder_dim forwards the registry to resolve_model_path so the
    config-load reconcile never re-enters get_services."""
    from pathlib import Path

    from lilbee.app.settings import _embedder_dim

    seen: dict[str, object] = {}

    def fake_resolve(_ref, registry=None):
        seen["registry"] = registry
        return Path("/x.gguf")

    monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", fake_resolve)
    monkeypatch.setattr(
        "lilbee.providers.gguf_meta.read_gguf_metadata",
        lambda _p, **_kw: {"embedding_length": "1024"},
    )
    sentinel = mock.MagicMock()
    assert _embedder_dim("ref", sentinel) == 1024
    assert seen["registry"] is sentinel


def test_reconcile_embedding_dim_pins_native_width(monkeypatch):
    """A config-loaded embedding_model with no embedding_dim gets the store width pinned
    from the embedder GGUF, where the 768 default would build the index at the wrong width."""
    from lilbee.app import settings as settings_mod

    cfg.embedding_model = "Qwen/Qwen3-Embedding-8B-GGUF/x.gguf"
    cfg.embedding_dim = 768
    monkeypatch.setattr(settings_mod, "_embedder_dim", lambda _ref, *_, **_kw: 4096)
    settings_mod.reconcile_embedding_dim()
    assert cfg.embedding_dim == 4096


def test_reconcile_embedding_dim_leaves_dim_when_unreadable_or_matching(monkeypatch):
    """A non-native embedder (no GGUF width) or an already-correct dim is left as-is."""
    from lilbee.app import settings as settings_mod

    cfg.embedding_model = "ollama/test-embed-model:v1"
    cfg.embedding_dim = 768
    monkeypatch.setattr(settings_mod, "_embedder_dim", lambda _ref, *_, **_kw: None)
    settings_mod.reconcile_embedding_dim()
    assert cfg.embedding_dim == 768  # unreadable -> untouched

    monkeypatch.setattr(settings_mod, "_embedder_dim", lambda _ref, *_, **_kw: 768)
    settings_mod.reconcile_embedding_dim()
    assert cfg.embedding_dim == 768  # already matches -> untouched


def test_chat_and_vision_model_change_reloads_those_roles(monkeypatch):
    """A chat_model / vision_model swap reloads that role's server so the next
    request uses the new model. The fleet serves the configured model per role
    and rejects per-call overrides, so the reload is required (not optional)."""
    from lilbee.providers.roles import WorkerRole

    # The vision-model reload also (un)registers the OCR backend; keep that global
    # xberg state out of this unit test.
    monkeypatch.setattr("xberg.list_ocr_backends", list)
    monkeypatch.setattr("xberg.register_ocr_backend", lambda backend: None)
    monkeypatch.setattr("xberg.unregister_ocr_backend", lambda name: None)

    provider = _install_recording_provider()
    try:
        apply_settings_update({"chat_model": "Qwen/Qwen3-0.6B-GGUF"}, caller=SettingCaller.HOST)
        apply_settings_update(
            {"vision_model": "lightonai/LightOnOCR-2.1B-GGUF"}, caller=SettingCaller.HOST
        )
        assert provider.reloaded_roles == [WorkerRole.CHAT, WorkerRole.VISION]
        assert provider.replanned == 0
    finally:
        _restore_services()


def test_ocr_change_reloads_the_vision_role():
    """Turning OCR on or off re-plans the vision role without dropping the fleet."""
    from lilbee.providers.roles import WorkerRole

    provider = _install_recording_provider()
    try:
        apply_settings_update({"ocr": "off"}, caller=SettingCaller.HOST)
        apply_settings_update({"ocr": "auto"}, caller=SettingCaller.HOST)
        assert provider.reloaded_roles == [WorkerRole.VISION, WorkerRole.VISION]
        assert provider.replanned == 0
    finally:
        _restore_services()


def test_sampling_param_change_does_not_touch_fleet():
    """Temperature, top_p, etc. are read per-call; no reload or drop is needed."""
    provider = _install_recording_provider()
    try:
        apply_settings_update({"temperature": 0.7}, caller=SettingCaller.HOST)
        apply_settings_update({"top_p": 0.9}, caller=SettingCaller.HOST)
        apply_settings_update({"top_k_sampling": 40}, caller=SettingCaller.HOST)
        apply_settings_update({"repeat_penalty": 1.2}, caller=SettingCaller.HOST)
        apply_settings_update({"seed": 42}, caller=SettingCaller.HOST)
        apply_settings_update({"max_tokens": 1024}, caller=SettingCaller.HOST)
        apply_settings_update({"rag_system_prompt": "You are helpful"}, caller=SettingCaller.HOST)
        assert provider.reloaded_roles == []
        assert provider.replanned == 0
    finally:
        _restore_services()


def test_reset_of_an_unset_load_key_does_not_drop_the_fleet():
    """num_ctx has no saved override and already sits at its built-in default,
    so resetting it changes nothing and must not force a fleet reload."""
    from lilbee.app.settings import reset_settings

    provider = _install_recording_provider()
    try:
        reset_settings(["num_ctx"], caller=SettingCaller.HOST)
        assert provider.reloaded_roles == []
        assert provider.replanned == 0
    finally:
        _restore_services()


def test_unknown_key_does_not_touch_fleet():
    """An unrelated setting change is a no-op for the fleet."""
    provider = _install_recording_provider()
    try:
        apply_settings_update({"theme": "dracula"}, caller=SettingCaller.HOST)
        apply_settings_update({"wiki": True}, caller=SettingCaller.HOST)
        assert provider.reloaded_roles == []
        assert provider.replanned == 0
    finally:
        _restore_services()


def test_protocol_defaults_for_drop_and_role_ready():
    """A backend without managed servers gets the Protocol's safe defaults:
    every role reports ready (the SDK side is always reachable)."""
    from lilbee.providers.roles import WorkerRole

    class _BackendWithNoOverride(LLMProvider):  # type: ignore[misc]
        """Concrete subclass relying entirely on Protocol defaults."""

    backend = _BackendWithNoOverride()
    assert backend.role_ready(WorkerRole.CHAT) is True
    assert backend.role_ready(WorkerRole.EMBED) is True


@pytest.fixture()
def _patch_chat_setup():
    with (
        mock.patch(
            "lilbee.cli.tui.app.chat_ready",
            return_value=True,
        ),
        mock.patch(
            "lilbee.cli.tui.app.embedding_ready",
            return_value=True,
        ),
        mock.patch(
            "lilbee.cli.tui.screens.chat.ChatScreen._embedding_ready",
            return_value=True,
        ),
    ):
        yield


async def test_app_set_setting_evicts_via_boundary(_patch_chat_setup):
    """End-to-end: LilbeeApp.set_setting routes through the write boundary."""
    provider = _install_recording_provider()
    try:
        app = LilbeeApp()
        async with app.run_test(size=(120, 40)) as pilot:
            await await_chat(app, pilot)
            await pilot.pause()
            assert isinstance(app.screen, ChatScreen)

            app.set_setting("num_ctx", 16384)
            await pilot.pause()
            assert provider.replanned == 1

            # Sampling param does not touch the fleet.
            app.set_setting("temperature", 0.5)
            await pilot.pause()
            assert provider.replanned == 1
    finally:
        _restore_services()


@pytest.mark.parametrize(("ocr", "notified"), [(OcrMode.OFF, True), (OcrMode.AUTO, False)])
async def test_picking_a_vision_model_while_ocr_is_off_toasts_the_notice(
    _patch_chat_setup, ocr, notified
):
    """The model-bar pick keeps ocr off and says the pages stay skipped."""
    _install_recording_provider()
    ref = "org/Test-Vision-GGUF/test-vision-Q4_K_M.gguf"
    try:
        cfg.ocr = ocr
        cfg.vision_model = ""
        app = LilbeeApp()
        async with app.run_test(size=(120, 40)) as pilot:
            await await_chat(app, pilot)
            toasts: list[tuple[object, object]] = []
            app.notify = lambda message, *a, **kw: toasts.append(  # type: ignore[method-assign]
                (message, kw.get("severity"))
            )
            app.set_active_model("vision_model", ref)
            await pilot.pause()
            assert cfg.vision_model == ref
            assert cfg.ocr is ocr
            warnings = [message for message, severity in toasts if severity == "warning"]
            expected = (
                "Scanned pages stay skipped because ocr is off. "
                f"Set ocr to auto to read them with {ref}."
            )
            assert warnings == ([expected] if notified else [])
    finally:
        _restore_services()


@pytest.mark.parametrize(("ocr", "notified"), [(OcrMode.OFF, True), (OcrMode.AUTO, False)])
async def test_slash_set_of_a_vision_model_while_ocr_is_off_toasts_the_notice(
    _patch_chat_setup, ocr, notified
):
    """/set vision_model keeps ocr off and says the pages stay skipped."""
    _install_recording_provider()
    ref = "org/Test-Vision-GGUF/test-vision-Q4_K_M.gguf"
    try:
        cfg.ocr = ocr
        cfg.vision_model = ""
        app = LilbeeApp()
        async with app.run_test(size=(120, 40)) as pilot:
            await await_chat(app, pilot)
            toasts: list[tuple[object, object]] = []
            app.notify = lambda message, *a, **kw: toasts.append(  # type: ignore[method-assign]
                (message, kw.get("severity"))
            )
            app.screen._cmd_set(f"vision_model {ref}")
            await pilot.pause()
            assert cfg.vision_model == ref
            assert cfg.ocr is ocr
            assert any("vision_model" in str(message) for message, _ in toasts)  # /set ran
            warnings = [message for message, severity in toasts if severity == "warning"]
            expected = (
                "Scanned pages stay skipped because ocr is off. "
                f"Set ocr to auto to read them with {ref}."
            )
            assert warnings == ([expected] if notified else [])
    finally:
        _restore_services()


async def test_provider_availability_signal_fires_for_api_keys(_patch_chat_setup):
    """Adding an API key republishes on provider_availability_changed_signal."""
    # Light host: the fan-out is wired on the app itself, so observing it needs
    # no startup gate (whose wait wedged loaded Windows runners).
    app = LilbeeAppHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        received: list[tuple[str, object]] = []
        app.provider_availability_changed_signal.subscribe(app, received.append)

        app.settings_changed_signal.publish(("gemini_api_key", "sk-test"))
        assert await wait_until(pilot, lambda: bool(received))
        assert received == [("gemini_api_key", "sk-test")]

        app.settings_changed_signal.publish(("temperature", 0.5))
        await pilot.pause()
        assert received == [("gemini_api_key", "sk-test")]


async def test_provider_availability_signal_fires_for_each_provider_key(_patch_chat_setup):
    """The whitelist covers every provider key declared on the Config."""
    from lilbee.core.config.keys import PROVIDER_API_KEYS

    # Light host for the same reason as the sibling above.
    app = LilbeeAppHost()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        received: list[tuple[str, object]] = []
        app.provider_availability_changed_signal.subscribe(app, received.append)

        for key in sorted(PROVIDER_API_KEYS):
            app.settings_changed_signal.publish((key, "value"))

        assert await wait_until(pilot, lambda: len(received) == len(PROVIDER_API_KEYS))
        assert {payload[0] for payload in received} == set(PROVIDER_API_KEYS)


def test_llm_provider_write_resets_services():
    """Writing llm_provider through the boundary tears down the services singleton."""
    with mock.patch("lilbee.app.services.reset_services") as mock_reset:
        apply_settings_update({"llm_provider": "remote"}, caller=SettingCaller.HOST)
    mock_reset.assert_called_once()


def test_unrelated_write_does_not_reset_services():
    """A write that isn't in PROVIDER_SWITCHING_KEYS leaves services alone."""
    with mock.patch("lilbee.app.services.reset_services") as mock_reset:
        apply_settings_update({"top_k": 12}, caller=SettingCaller.HOST)
    mock_reset.assert_not_called()
