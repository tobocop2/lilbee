"""The newer-release notice: channel, version rule, request limits and both surfaces."""

from __future__ import annotations

import asyncio
import os
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest
import yaml
from typer.testing import CliRunner

from lilbee.app import release_check
from lilbee.app.release_check import (
    CACHE_NAME,
    CACHE_TTL_S,
    NPM_SENTINEL,
    HostFacts,
    InstallChannel,
    detect_channel,
    host_facts,
    newer_release,
    pending_release_line,
    release_line,
    reset_release_check,
    upgrade_command,
)
from lilbee.app.settings_map import SETTINGS_MAP
from lilbee.cli import app
from lilbee.core import cached_fetch
from lilbee.core.config import Config, cfg
from lilbee.core.config.model import RELEASE_CHECK_URL
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import LilbeeAppHost

runner = CliRunner()

URL = "https://example.test/releases/latest"
CURRENT = "0.6.90b693"
NEWEST = "0.6.99b1"
NOTICE = "lilbee 9.9 is out. To upgrade: pip install --upgrade lilbee"


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path) -> Iterator[None]:
    snapshot = cfg.model_copy()
    cfg.models_dir = tmp_path / "models"
    cfg.release_check_url = URL
    yield
    for name in Config.model_fields:
        setattr(cfg, name, getattr(snapshot, name))


@pytest.fixture
def reply(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """The HTTP reply to the release request, through the real fetch helper."""
    monkeypatch.setattr(release_check, "fetch_json", cached_fetch.fetch_json)
    response = MagicMock()
    response.json.return_value = {"tag_name": f"v{NEWEST}", "prerelease": False, "draft": False}
    get = MagicMock(return_value=response)
    monkeypatch.setattr(cached_fetch.httpx, "get", get)
    return get


def _facts(**changes: object) -> HostFacts:
    base = HostFacts(
        frozen=False,
        installer="pip",
        editable=False,
        prefix="/home/u/.venv",
        exe="/home/u/.venv/bin/lilbee",
        env=(),
        existing=frozenset(),
        pacman_package=None,
    )
    return replace(base, **changes)  # type: ignore[arg-type]


def _frozen(**changes: object) -> HostFacts:
    return _facts(frozen=True, installer=None, exe="/home/u/bin/lilbee", **changes)


NPM = (("LILBEE_LAUNCHER_ACTIVE", "1"),)
FLATPAK = (("FLATPAK_ID", "io.github.tobocop2.lilbee.cuda"),)


@pytest.mark.parametrize(
    ("facts", "channel"),
    [
        (_facts(), InstallChannel.PIP),
        (_facts(installer="uv"), InstallChannel.PIP),
        (_facts(prefix="/home/u/.local/pipx/venvs/lilbee"), InstallChannel.PIPX),
        (_facts(prefix="C:\\Users\\u\\pipx\\venvs\\lilbee"), InstallChannel.PIPX),
        (_facts(prefix="/home/u/.local/share/uv/tools/lilbee"), InstallChannel.UV_TOOL),
        (_facts(editable=True), InstallChannel.UNKNOWN),
        (_facts(installer="conda"), InstallChannel.UNKNOWN),
        (_facts(installer=None), InstallChannel.UNKNOWN),
        (_facts(env=NPM), InstallChannel.NPM),
        (_frozen(env=NPM, existing=frozenset({"/.dockerenv"})), InstallChannel.NPM),
        (_frozen(env=(("LILBEE_LAUNCHER_ACTIVE", "0"),)), InstallChannel.EXECUTABLE),
        (_frozen(existing=frozenset({"/.dockerenv"}), pacman_package="x"), InstallChannel.AUR),
        (_frozen(existing=frozenset({"/.dockerenv"})), InstallChannel.DOCKER),
        (_frozen(env=FLATPAK), InstallChannel.FLATPAK),
        (_frozen(env=(("FLATPAK_ID", "com.visualstudio.code"),)), InstallChannel.EXECUTABLE),
        (_frozen(env=(("SNAP_NAME", "lilbee"),)), InstallChannel.EXECUTABLE),
        (replace(_frozen(), exe="/opt/homebrew/Cellar/other/1/bin/x"), InstallChannel.EXECUTABLE),
        (_frozen(existing=frozenset({"/run/.containerenv"})), InstallChannel.DOCKER),
        (_frozen(pacman_package="lilbee-cuda"), InstallChannel.AUR),
        (replace(_frozen(), exe="/opt/homebrew/Cellar/lilbee/1/bin/x"), InstallChannel.HOMEBREW),
        (replace(_frozen(), exe="C:\\s\\scoop\\apps\\lilbee\\x.exe"), InstallChannel.SCOOP),
        (_frozen(), InstallChannel.EXECUTABLE),
    ],
)
def test_the_channel_comes_from_the_run_time_facts(
    facts: HostFacts, channel: InstallChannel
) -> None:
    assert detect_channel(facts) is channel


@pytest.mark.parametrize(
    ("channel", "name", "command"),
    [
        (InstallChannel.PIP, None, "pip install --upgrade lilbee"),
        (InstallChannel.PIPX, None, "pipx upgrade lilbee"),
        (InstallChannel.UV_TOOL, None, "uv tool upgrade lilbee"),
        (InstallChannel.NPM, None, "npm install -g lilbee@latest"),
        (InstallChannel.AUR, "lilbee-rocm", "update the AUR package lilbee-rocm"),
        (InstallChannel.AUR, None, "update the AUR package lilbee"),
        (InstallChannel.DOCKER, "cuda", "docker pull ghcr.io/tobocop2/lilbee:cuda"),
        (InstallChannel.DOCKER, None, "docker pull ghcr.io/tobocop2/lilbee:latest"),
        (InstallChannel.HOMEBREW, None, "brew upgrade lilbee"),
        (InstallChannel.SCOOP, None, "scoop update lilbee"),
        (InstallChannel.EXECUTABLE, None, "https://github.com/tobocop2/lilbee/releases/latest"),
        (InstallChannel.HOMEBREW, "lilbee-cuda", "brew upgrade lilbee-cuda"),
        (InstallChannel.SCOOP, "lilbee-compat", "scoop update lilbee-compat"),
        (InstallChannel.FLATPAK, None, "flatpak update io.github.tobocop2.lilbee"),
        (InstallChannel.UNKNOWN, None, None),
    ],
)
def test_each_channel_has_its_command(
    channel: InstallChannel, name: str | None, command: str | None
) -> None:
    assert upgrade_command(channel, name) == command


@pytest.mark.parametrize(
    ("facts", "command"),
    [
        (
            replace(_frozen(), exe="/opt/homebrew/Cellar/lilbee-compat-cuda/1/bin/lilbee"),
            "brew upgrade lilbee-compat-cuda",
        ),
        (
            replace(_frozen(), exe="C:\\u\\scoop\\apps\\lilbee-cuda\\current\\lilbee.exe"),
            "scoop update lilbee-cuda",
        ),
        (_frozen(env=FLATPAK), "flatpak update io.github.tobocop2.lilbee.cuda"),
        (_facts(), "pip install --upgrade --pre lilbee"),
        (
            _facts(prefix="/home/u/.local/pipx/venvs/lilbee"),
            "pipx upgrade --pip-args=--pre lilbee",
        ),
        (
            _facts(prefix="/home/u/.local/share/uv/tools/lilbee"),
            "uv tool upgrade --prerelease=allow lilbee",
        ),
    ],
)
def test_the_notice_names_the_installed_package(
    tmp_path: Path, reply: MagicMock, facts: HostFacts, command: str
) -> None:
    line = _line(tmp_path / CACHE_NAME, facts)
    assert line == f"lilbee {NEWEST} is out. To upgrade: {command}"


@pytest.mark.parametrize(
    ("tag", "env", "command"),
    [
        ("v0.6.900rc1", ((NPM_SENTINEL, "1"),), "npm install -g lilbee@rc"),
        ("v0.6.99b1", ((NPM_SENTINEL, "1"),), "npm install -g lilbee@latest"),
        ("v0.6.900rc1", (), "pip install --upgrade --pre lilbee"),
    ],
)
def test_a_release_candidate_is_asked_for_by_name_on_npm(
    tmp_path: Path, reply: MagicMock, tag: str, env: tuple[tuple[str, str], ...], command: str
) -> None:
    reply.return_value.json.return_value = {"tag_name": tag}
    line = _line(tmp_path / CACHE_NAME, _facts(env=env))
    assert line == f"lilbee {tag.removeprefix('v')} is out. To upgrade: {command}"


def test_a_final_release_needs_no_pre_release_option(tmp_path: Path, reply: MagicMock) -> None:
    reply.return_value.json.return_value = {"tag_name": "v1.0"}
    line = _line(tmp_path / CACHE_NAME)
    assert line == "lilbee 1.0 is out. To upgrade: pip install --upgrade lilbee"


def test_a_new_process_has_not_checked_yet() -> None:
    check = release_check._ReleaseCheck()
    assert check.claim() is True
    assert check.claim() is False


@pytest.mark.parametrize(
    ("current", "tag", "prerelease", "draft", "expected"),
    [
        (CURRENT, "v0.6.99b1", False, False, "0.6.99b1"),
        ("0.6.90rc1", "v0.6.90", False, False, "0.6.90"),
        ("0.6.90b694", "v0.6.900rc1", False, False, "0.6.900rc1"),
        ("0.6.900rc1", "v0.6.900", False, False, "0.6.900"),
        ("0.6.900", "v0.6.900rc1", False, False, None),
        ("0.6.900rc1", "v0.6.90b694", False, False, None),
        (CURRENT, f"v{CURRENT}", False, False, None),
        (CURRENT, "v0.6.1", False, False, None),
        (CURRENT, "v0.6.99b1", True, False, None),
        (CURRENT, "v0.6.99b1", False, True, None),
        (CURRENT, "latest", False, False, None),
        (CURRENT, "", False, False, None),
        ("junk", "v1.0", False, False, None),
        ("", "v1.0", False, False, None),
        ("0.0.0", "v1.0", False, False, None),
    ],
)
def test_only_a_higher_published_release_counts(
    current: str, tag: str, prerelease: bool, draft: bool, expected: str | None
) -> None:
    assert newer_release(current, tag, prerelease, draft) == expected


def _line(
    cache: Path, facts: HostFacts | None = None, url: str = URL, at: float = 0.0
) -> str | None:
    reset_release_check()
    return release_line(url, cache, facts or _facts(), CURRENT, at or time.time())


def test_a_newer_release_names_the_version_and_command(tmp_path: Path, reply: MagicMock) -> None:
    line = _line(tmp_path / CACHE_NAME)
    assert line == f"lilbee {NEWEST} is out. To upgrade: pip install --upgrade --pre lilbee"
    reply.assert_called_once_with(URL, timeout=3.0, follow_redirects=True)


def test_the_docker_command_keeps_the_image_tag(tmp_path: Path, reply: MagicMock) -> None:
    facts = _frozen(existing=frozenset({"/.dockerenv"}), env=(("LILBEE_IMAGE_TAG", "rocm"),))
    line = _line(tmp_path / CACHE_NAME, facts)
    assert line is not None and line.endswith("docker pull ghcr.io/tobocop2/lilbee:rocm")


def test_the_aur_line_names_the_package(tmp_path: Path, reply: MagicMock) -> None:
    line = _line(tmp_path / CACHE_NAME, _frozen(pacman_package="lilbee-compat"))
    assert line is not None and line.endswith("update the AUR package lilbee-compat")


def test_one_request_a_day_and_one_line_with_it(tmp_path: Path, reply: MagicMock) -> None:
    cache = tmp_path / CACHE_NAME
    assert _line(cache) is not None
    written = cache.stat().st_mtime
    assert _line(cache, at=written + CACHE_TTL_S - 60) is None
    assert reply.call_count == 1
    assert _line(cache, at=written + CACHE_TTL_S + 60) is not None
    assert reply.call_count == 2


def test_one_process_checks_once(tmp_path: Path, reply: MagicMock) -> None:
    cache = tmp_path / CACHE_NAME
    now = time.time()
    assert release_line(URL, cache, _facts(), CURRENT, now) is not None
    os.utime(cache, (now - 2 * CACHE_TTL_S, now - 2 * CACHE_TTL_S))
    assert release_line(URL, cache, _facts(), CURRENT, now) is None
    assert reply.call_count == 1


def test_no_network_after_a_day_shows_nothing(tmp_path: Path, reply: MagicMock) -> None:
    cache = tmp_path / CACHE_NAME
    assert _line(cache) is not None
    reply.side_effect = httpx.ConnectError("down")
    assert _line(cache, at=cache.stat().st_mtime + CACHE_TTL_S + 60) is None


@pytest.mark.parametrize(
    ("url", "facts"),
    [("", _facts()), (URL, _facts(editable=True)), (URL, _facts(installer=None))],
)
def test_off_or_an_unknown_channel_makes_no_request(
    tmp_path: Path, reply: MagicMock, url: str, facts: HostFacts
) -> None:
    assert _line(tmp_path / CACHE_NAME, facts, url=url) is None
    reply.assert_not_called()


@pytest.mark.parametrize(
    "body",
    [
        [{"tag_name": f"v{NEWEST}"}],
        {"prerelease": False},
        {"tag_name": 7},
        {"tag_name": f"v{NEWEST}", "prerelease": "no"},
        {"tag_name": f"v{NEWEST}", "draft": 0},
        {"tag_name": f"v{CURRENT}"},
        {"tag_name": f"v{NEWEST}", "prerelease": True},
        {"tag_name": f"v{NEWEST}", "draft": True},
    ],
)
def test_a_reply_that_names_no_newer_release_shows_nothing(
    tmp_path: Path, reply: MagicMock, body: object
) -> None:
    reply.return_value.json.return_value = body
    assert _line(tmp_path / CACHE_NAME) is None
    reply.assert_called_once()


def test_an_error_status_shows_nothing(tmp_path: Path, reply: MagicMock) -> None:
    reply.return_value.raise_for_status.side_effect = httpx.HTTPStatusError(
        "403", request=MagicMock(), response=MagicMock()
    )
    assert _line(tmp_path / CACHE_NAME) is None


def test_a_cache_that_cannot_be_written_shows_nothing(tmp_path: Path, reply: MagicMock) -> None:
    with patch.object(Path, "replace", side_effect=OSError("read only")):
        assert _line(tmp_path / CACHE_NAME) is None
    reply.assert_not_called()


@pytest.mark.parametrize(
    "failure",
    [
        httpx.ConnectError("down"),
        httpx.ReadTimeout("silent"),
        ValueError("not JSON"),
        ImportError("socksio"),
    ],
)
def test_a_failed_request_is_not_repeated_for_a_day(
    tmp_path: Path, reply: MagicMock, failure: Exception
) -> None:
    cache = tmp_path / CACHE_NAME
    reply.side_effect = failure
    assert _line(cache) is None
    assert _line(cache, at=cache.stat().st_mtime + CACHE_TTL_S - 60) is None
    assert reply.call_count == 1
    reply.side_effect = None
    assert _line(cache, at=cache.stat().st_mtime + CACHE_TTL_S + 60) is not None


def test_the_setting_off_reads_no_host_facts() -> None:
    cfg.release_check_url = ""
    with patch.object(release_check, "host_facts") as facts:
        assert pending_release_line() is None
    facts.assert_not_called()


def test_the_cache_sits_beside_the_models_folder(tmp_path: Path, reply: MagicMock) -> None:
    with (
        patch.object(release_check, "host_facts", return_value=_facts()),
        patch.object(release_check, "get_version", return_value=CURRENT),
    ):
        assert pending_release_line() is not None
    assert (tmp_path / CACHE_NAME).is_file()


def test_the_setting_defaults_to_github_and_blank_turns_it_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert Config.model_fields["release_check_url"].default == RELEASE_CHECK_URL
    assert RELEASE_CHECK_URL == "https://api.github.com/repos/tobocop2/lilbee/releases/latest"
    monkeypatch.setenv("LILBEE_RELEASE_CHECK_URL", "")
    assert Config().release_check_url == ""
    assert SETTINGS_MAP["release_check_url"].writable


def _distribution(installer: str | None, direct_url: str | None) -> MagicMock:
    found = MagicMock()
    found.files = []
    for name, text in (("INSTALLER", installer), ("direct_url.json", direct_url)):
        if text is None:
            continue
        record = MagicMock()
        record.name = name
        record.parent.name = "lilbee-1.0.dist-info"
        record.read_text.return_value = text
        found.files.append(record)
    return found


def test_the_real_metadata_of_this_checkout_reads_as_an_editable_install() -> None:
    facts = host_facts()
    assert facts.installer in {"pip", "uv"}
    assert facts.editable is True
    assert detect_channel(facts) is InstallChannel.UNKNOWN


@pytest.mark.parametrize(
    ("installer", "direct_url", "expected_installer", "editable"),
    [
        ("pip\n", None, "pip", False),
        (None, None, None, False),
        ("uv", '{"dir_info": {"editable": true}}', "uv", True),
        ("pip", '{"url": "file:///x", "dir_info": {}}', "pip", False),
        ("pip", "{not json", "pip", True),
        ("pip", '{"url": "https://example.test/a.whl", "archive_info": {}}', "pip", False),
    ],
)
def test_the_package_metadata_gives_installer_and_editability(
    installer: str | None, direct_url: str | None, expected_installer: str | None, editable: bool
) -> None:
    with (
        patch.object(release_check, "is_frozen", return_value=False),
        patch.object(
            release_check, "distribution", return_value=_distribution(installer, direct_url)
        ),
    ):
        facts = host_facts()
    assert (facts.installer, facts.editable, facts.frozen) == (expected_installer, editable, False)
    assert facts.pacman_package is None


def test_a_frozen_build_reads_the_launched_program_and_its_pacman_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    program = tmp_path / "usr" / "bin" / "lilbee"
    program.parent.mkdir(parents=True)
    program.write_text("", encoding="utf-8")
    database = tmp_path / "local"
    packages = {"lilbee-compat-0.6.1-1": "usr/bin/other", "lilbee-cuda-0.6.1-1": None}
    for package, listed in packages.items():
        (database / package).mkdir(parents=True)
        entry = listed or os.path.realpath(program).lstrip("/")
        (database / package / "files").write_text(f"%FILES%\n{entry}\n", encoding="utf-8")
    (database / "lilbee-broken-1-1" / "files").mkdir(parents=True)
    monkeypatch.setattr(release_check, "PACMAN_DB", database)
    monkeypatch.setattr(sys, "argv", [str(program)])
    monkeypatch.setenv("LILBEE_LAUNCHER_ACTIVE", "1")
    monkeypatch.delenv("LILBEE_IMAGE_TAG", raising=False)
    with patch.object(release_check, "is_frozen", return_value=True):
        facts = host_facts()
    assert facts.exe == os.path.realpath(program)
    assert facts.pacman_package == "lilbee-cuda"
    assert facts.env == NPM
    assert (facts.frozen, facts.installer, facts.editable) == (True, None, False)


@pytest.mark.parametrize("package", [None, "lilbee-compat-0.6.1-1"])
def test_a_program_pacman_does_not_own_has_no_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, package: str | None
) -> None:
    database = tmp_path / "local"
    if package:
        (database / package).mkdir(parents=True)
        (database / package / "files").write_text("%FILES%\nusr/bin/other\n", encoding="utf-8")
    monkeypatch.setattr(release_check, "PACMAN_DB", database)
    with patch.object(release_check, "is_frozen", return_value=True):
        assert host_facts().pacman_package is None


def _status(tmp_path: Path, *flags: str, terminal: bool = True) -> tuple[object, MagicMock]:
    with (
        patch("lilbee.cli.app.is_stderr_terminal", return_value=terminal),
        patch.object(release_check, "pending_release_line", return_value=NOTICE) as pending,
    ):
        result = runner.invoke(app, [*flags, "status", "--data-dir", str(tmp_path)])
    return result, pending


def test_a_command_on_a_terminal_ends_with_the_notice_on_stderr(tmp_path: Path) -> None:
    result, _pending = _status(tmp_path)
    assert result.exit_code == 0
    assert result.stderr.splitlines()[-1] == NOTICE
    assert NOTICE not in result.stdout


@pytest.mark.parametrize(("flags", "terminal"), [(("--json",), True), ((), False)])
def test_json_output_or_a_piped_stderr_makes_no_check(
    tmp_path: Path, flags: tuple[str, ...], terminal: bool
) -> None:
    result, pending = _status(tmp_path, *flags, terminal=terminal)
    assert result.exit_code == 0
    assert NOTICE not in result.output
    pending.assert_not_called()


def test_no_notice_adds_no_line(tmp_path: Path) -> None:
    with (
        patch("lilbee.cli.app.is_stderr_terminal", return_value=True),
        patch.object(release_check, "pending_release_line", return_value=None) as pending,
    ):
        result = runner.invoke(app, ["status", "--data-dir", str(tmp_path)])
    assert result.exit_code == 0
    assert "None" not in result.stderr
    pending.assert_called_once()


@pytest.mark.parametrize(
    ("command", "server"), [("mcp", "lilbee.mcp_server.main"), ("acp", "lilbee.acp_server.main")]
)
def test_a_protocol_server_makes_no_check(tmp_path: Path, command: str, server: str) -> None:
    with (
        patch(server) as main,
        patch("lilbee.cli.app.is_stderr_terminal", return_value=True),
        patch.object(release_check, "pending_release_line") as pending,
    ):
        result = runner.invoke(app, [command, "--data-dir", str(tmp_path)])
    main.assert_called_once()
    assert result.exit_code == 0
    pending.assert_not_called()


@pytest.mark.parametrize(("closed", "expected"), [(False, True), (True, False)])
def test_a_closed_stderr_is_not_a_terminal(closed: bool, expected: bool) -> None:
    from lilbee.cli.helpers import is_stderr_terminal

    stream = MagicMock()
    stream.isatty.side_effect = ValueError("closed") if closed else None
    stream.isatty.return_value = True
    with patch.object(sys, "stderr", stream):
        assert is_stderr_terminal() is expected


@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
async def test_the_tui_shows_one_toast_on_start(size: tuple[int, int]) -> None:
    with patch("lilbee.cli.tui.app.pending_release_line", return_value=NOTICE):
        host = LilbeeAppHost()
        async with host.run_test(size=size, notifications=True) as pilot:
            await wait_until(pilot, lambda: any(n.message == NOTICE for n in host._notifications))
            assert [n.message for n in host._notifications].count(NOTICE) == 1


async def test_the_tui_shows_nothing_without_a_newer_release() -> None:
    with patch("lilbee.cli.tui.app.pending_release_line", return_value=None) as pending:
        host = LilbeeAppHost()
        async with host.run_test() as pilot:
            await wait_until(pilot, lambda: pending.called)
            await pilot.pause()
            assert [n.message for n in host._notifications] == []
    pending.assert_called_once()


def test_quitting_the_tui_does_not_wait_for_the_check() -> None:
    release = threading.Event()
    started = threading.Event()
    finished = threading.Event()

    def slow_check() -> None:
        started.set()
        release.wait(30)
        finished.set()

    async def session() -> None:
        async with LilbeeAppHost().run_test() as pilot:
            await wait_until(pilot, started.is_set)

    with patch("lilbee.cli.tui.app.pending_release_line", side_effect=slow_check):
        try:
            # asyncio.run joins the executor that Textual thread workers run on.
            asyncio.run(session())
            assert not finished.is_set()
        finally:
            release.set()


_REPO = Path(__file__).resolve().parent.parent


def test_each_published_image_records_one_of_its_own_tags() -> None:
    workflow = yaml.safe_load(
        (_REPO / ".github/workflows/publish-docker.yml").read_text(encoding="utf-8")
    )
    builds = [
        step["with"]
        for step in workflow["jobs"]["docker"]["steps"]
        if step.get("uses", "").startswith("docker/build-push-action")
    ]
    assert len(builds) >= 4
    for build in builds:
        dockerfile = (_REPO / build["file"]).read_text(encoding="utf-8")
        assert "\nENV LILBEE_IMAGE_TAG=${IMAGE_TAG}\n" in dockerfile
        args = dict(line.split("=", 1) for line in build["build-args"].splitlines())
        default = dockerfile.split("\nARG IMAGE_TAG=", 1)[1].split("\n", 1)[0]
        tag = args.get("IMAGE_TAG", default)
        assert any(pushed.endswith(f"/lilbee:{tag}") for pushed in build["tags"].split("\n"))
