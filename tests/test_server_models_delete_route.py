"""DELETE /api/models/{model} takes a model ref that holds slashes."""

from unittest import mock

import pytest
from litestar.testing import TestClient

from lilbee.app.models import RemoveResult
from lilbee.core.config import cfg

SLASH_REF = "bartowski/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf"


@pytest.fixture(autouse=True)
def isolated_env(tmp_path):
    """Redirect config paths so the app never reads the real data folder."""
    snapshot = cfg.model_copy()
    cfg.documents_dir = tmp_path / "documents"
    cfg.documents_dir.mkdir(exist_ok=True)
    cfg.data_dir = tmp_path / "data"
    cfg.data_root = tmp_path
    cfg.lancedb_dir = tmp_path / "data" / "lancedb"
    yield tmp_path
    for name in type(cfg).model_fields:
        setattr(cfg, name, getattr(snapshot, name))


@pytest.fixture()
def client():
    import lilbee.server.auth as auth_mod
    from lilbee.server.app import create_app

    auth_mod.session_manager.disable()
    yield TestClient(create_app())
    auth_mod.session_manager.cleanup()


@pytest.fixture()
def installed_model():
    """An installed model double: the shared remove path reports the ref it was given."""

    def remove(ref, source=None):
        return RemoveResult(model=ref, deleted=True, freed_gb=4.5)

    with mock.patch("lilbee.app.models.remove_model_data", side_effect=remove) as patched:
        yield patched


class TestDeleteWithSlashRef:
    def test_a_ref_with_slashes_reaches_the_remove_path(self, client, installed_model):
        resp = client.delete(f"/api/models/{SLASH_REF}")
        assert resp.status_code == 200
        assert resp.json() == {
            "deleted": True,
            "model": SLASH_REF,
            "freed_gb": 4.5,
            "kept_files": [],
        }
        assert installed_model.call_args.args[0] == SLASH_REF

    def test_the_kept_files_reach_the_caller(self, client, installed_model):
        installed_model.side_effect = None
        installed_model.return_value = RemoveResult(
            model=SLASH_REF, deleted=True, freed_gb=4.5, kept_files=["mmproj.gguf"]
        )
        resp = client.delete(f"/api/models/{SLASH_REF}")
        assert resp.json()["kept_files"] == ["mmproj.gguf"]

    def test_the_ref_arrives_without_a_leading_slash(self, client, installed_model):
        client.delete(f"/api/models/{SLASH_REF}")
        assert not installed_model.call_args.args[0].startswith("/")

    def test_a_percent_encoded_ref_arrives_decoded(self, client, installed_model):
        resp = client.delete("/api/models/bartowski%2FQwen3-8B-GGUF%2FQwen3-8B-Q4_K_M.gguf")
        assert resp.status_code == 200
        assert installed_model.call_args.args[0] == SLASH_REF

    def test_a_ref_with_a_tag_arrives_whole(self, client, installed_model):
        resp = client.delete("/api/models/ollama/llama3:latest?source=ollama")
        assert resp.status_code == 200
        assert installed_model.call_args.args[0] == "ollama/llama3:latest"
        assert installed_model.call_args.args[1].value == "ollama"

    def test_only_the_leading_slash_is_dropped_from_the_ref(self, client, installed_model):
        client.delete("/api/models/XX/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf")
        assert installed_model.call_args.args[0] == "XX/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf"

    def test_a_ref_with_one_segment_still_matches(self, client, installed_model):
        resp = client.delete("/api/models/test")
        assert resp.status_code == 200
        assert installed_model.call_args.args[0] == "test"


class TestDeleteWithUnknownSource:
    def test_an_unknown_source_gives_422_with_the_reason(self, client, installed_model):
        resp = client.delete(f"/api/models/{SLASH_REF}?source=bogus")
        assert resp.status_code == 422
        assert resp.json()["detail"] == "'bogus' is not a valid ModelSource"
        assert installed_model.call_count == 0


class TestDeleteSchema:
    def test_the_schema_tells_a_client_the_ref_can_span_segments(self, client):
        paths = client.get("/schema/openapi.json").json()["paths"]
        params = paths["/api/models/{model}"]["delete"]["parameters"]
        model = next(p for p in params if p["name"] == "model")
        assert model["schema"]["format"] == "path"


class TestFixedModelPathsStayReachable:
    """The wider delete match must not capture the fixed sub-paths of /api/models/."""

    @pytest.mark.parametrize(
        "path", ["catalog", "installed", "external", "show", "pull", "chat", "reranker"]
    )
    def test_a_fixed_sub_path_still_answers_its_own_method(self, client, installed_model, path):
        resp = client.delete(f"/api/models/{path}")
        assert resp.status_code == 405
        assert installed_model.call_count == 0

    def test_get_installed_still_reaches_its_route(self, client):
        resp = client.get("/api/models/installed")
        assert resp.status_code == 200
        assert "models" in resp.json()
