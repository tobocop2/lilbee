"""A config that names an mlx model loads in a fresh interpreter.

Each case runs in a subprocess: an in-process import is already cached and hides an import
cycle between the config and the mlx role rule.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from conftest import clean_env

MLX_CHAT = "mlx-community/Qwen3-4B-4bit#mlx"
MLX_EMBED_OK = "mlx-community/Qwen3-Embedding-0.6B-8bit#mlx"
MLX_EMBED_BAD = "mlx-community/all-MiniLM-L6-v2-4bit#mlx"

LOAD_CONFIG = (
    "import lilbee.core.config as c; "
    "print('|'.join([c.cfg.chat_model, c.cfg.embedding_model, str(len(c.load_warnings))]))"
)
LOADED_MODULES = (
    "import sys; "
    "import lilbee.providers.mlx_roles; "
    "print('lilbee.core.config' in sys.modules, "
    "'lilbee.providers.fleet.engines' in sys.modules)"
)


def _run(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *args],
        env={**env, "PYTHONIOENCODING": "utf-8"},
        capture_output=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )


class TestConfigWithMlxRef:
    def test_a_chat_ref_in_config_toml_loads(self, tmp_path: Path) -> None:
        (tmp_path / "config.toml").write_text(f'chat_model = "{MLX_CHAT}"\n', encoding="utf-8")
        done = _run(["-c", LOAD_CONFIG], clean_env(tmp_path))
        assert done.returncode == 0, done.stderr
        chat, _embed, warnings = done.stdout.strip().split("|")
        assert chat == MLX_CHAT
        assert warnings == "0"

    def test_a_chat_ref_in_the_environment_loads(self, tmp_path: Path) -> None:
        env = {**clean_env(tmp_path), "LILBEE_CHAT_MODEL": MLX_CHAT}
        done = _run(["-c", LOAD_CONFIG], env)
        assert done.returncode == 0, done.stderr
        assert done.stdout.strip().split("|")[0] == MLX_CHAT

    def test_an_embed_ref_in_config_toml_loads(self, tmp_path: Path) -> None:
        (tmp_path / "config.toml").write_text(
            f'embedding_model = "{MLX_EMBED_OK}"\n', encoding="utf-8"
        )
        done = _run(["-c", LOAD_CONFIG], clean_env(tmp_path))
        assert done.returncode == 0, done.stderr
        assert done.stdout.strip().split("|")[1] == MLX_EMBED_OK

    def test_a_refused_embed_ref_in_config_toml_is_reported_not_a_crash(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "config.toml").write_text(
            f'embedding_model = "{MLX_EMBED_BAD}"\n', encoding="utf-8"
        )
        done = _run(["-c", LOAD_CONFIG], clean_env(tmp_path))
        assert done.returncode == 0, done.stderr
        assert done.stdout.strip().split("|")[1] != MLX_EMBED_BAD
        assert done.stdout.strip().split("|")[2] != "0"

    def test_engine_roles_runs_with_an_mlx_chat_ref(self, tmp_path: Path) -> None:
        (tmp_path / "config.toml").write_text(f'chat_model = "{MLX_CHAT}"\n', encoding="utf-8")
        done = _run(["-m", "lilbee", "engine", "roles"], clean_env(tmp_path))
        assert done.returncode == 0, done.stderr
        assert "chat:" in done.stdout


class TestMlxRoleRuleIsALeaf:
    def test_importing_the_rule_loads_neither_the_config_nor_the_engines(self) -> None:
        done = _run(["-c", LOADED_MODULES], clean_env())
        assert done.returncode == 0, done.stderr
        assert done.stdout.split() == ["False", "False"]
