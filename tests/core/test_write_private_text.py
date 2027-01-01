"""Secret files must be owner-only from the moment they exist, not chmod'd afterwards."""

from __future__ import annotations

import errno
import json
import os
import sys
import threading
from pathlib import Path

import pytest
from tests._private_mode import file_mode, posix_only

from lilbee.core.security import write_private_text

# posix_only is scoped per test, not module-wide: a blanket skip also hid the
# token-corruption and path-anchoring tests, which assert no mode bits, from
# Windows -- where a clobbered server.json is most likely.


@pytest.fixture()
def fresh_manager():
    """Yield a new SessionManager with no server.json on either side of the test."""
    from lilbee.server.auth import SessionManager, server_json_path

    path = server_json_path()
    path.unlink(missing_ok=True)
    yield SessionManager()
    path.unlink(missing_ok=True)


class TestWritePrivateText:
    @posix_only
    def test_creates_file_owner_only_under_permissive_umask(self, tmp_path, permissive_umask):
        target = tmp_path / "secret.txt"
        write_private_text(target, "s3cret")
        assert target.read_text(encoding="utf-8") == "s3cret"
        assert file_mode(target) == 0o600

    def test_creates_missing_parents(self, tmp_path):
        target = tmp_path / "nested" / "deeper" / "secret.txt"
        write_private_text(target, "s3cret")
        assert target.read_text(encoding="utf-8") == "s3cret"

    @posix_only
    def test_replaces_existing_file_and_narrows_its_mode(self, tmp_path, permissive_umask):
        target = tmp_path / "secret.txt"
        target.write_text("old", encoding="utf-8")
        target.chmod(0o644)
        write_private_text(target, "new")
        assert target.read_text(encoding="utf-8") == "new"
        assert file_mode(target) == 0o600

    def test_syncs_the_data_before_the_rename(self, tmp_path, monkeypatch):
        """A crash after the rename must not leave the target empty."""
        target = tmp_path / "secret.txt"
        events: list[str] = []
        real_fsync, real_replace = os.fsync, os.replace
        monkeypatch.setattr(os, "fsync", lambda fd: (events.append("fsync"), real_fsync(fd)))
        monkeypatch.setattr(os, "replace", lambda *a: (events.append("replace"), real_replace(*a)))
        write_private_text(target, "s3cret")
        assert events == ["fsync", "replace"]

    def test_leaves_no_temp_file_behind_when_the_write_fails(self, tmp_path, monkeypatch):
        def boom(*_args, **_kwargs):
            raise RuntimeError("boom")

        target = tmp_path / "secret.txt"
        monkeypatch.setattr(os, "replace", boom)
        with pytest.raises(RuntimeError):
            write_private_text(target, "s3cret")
        assert list(tmp_path.iterdir()) == []

    def test_a_failed_cleanup_does_not_replace_the_write_error(self, tmp_path, monkeypatch):
        def refuse_replace(*_args, **_kwargs):
            raise OSError(28, "No space left on device")

        def refuse_unlink(*_args, **_kwargs):
            raise PermissionError(13, "denied")

        target = tmp_path / "secret.txt"
        monkeypatch.setattr(os, "replace", refuse_replace)
        monkeypatch.setattr(Path, "unlink", refuse_unlink)
        with pytest.raises(OSError) as raised:
            write_private_text(target, "s3cret")
        assert raised.value.errno == 28
        assert raised.value.filename == str(target)


@posix_only
class TestFileLockOrWarnMode:
    """The sibling ``.lock`` file must be owner-only, not follow the umask."""

    def test_lock_file_is_created_owner_only_under_permissive_umask(
        self, tmp_path, permissive_umask
    ):
        from pathlib import Path

        from lilbee.core.security import file_lock_or_warn

        target = tmp_path / "guarded.txt"
        with file_lock_or_warn(target, timeout_s=1.0):
            pass
        assert file_mode(Path(f"{target}.lock")) == 0o600

    @posix_only
    def test_lock_file_is_owner_only_before_the_lock_is_taken(
        self, tmp_path, monkeypatch, permissive_umask
    ):
        from lilbee.core import security

        target = tmp_path / "guarded.txt"
        modes = []
        monkeypatch.setattr(
            security.FileLock,
            "acquire",
            lambda lock, *_a, **_k: modes.append(file_mode(Path(lock.lock_file))),
        )
        monkeypatch.setattr(security.FileLock, "release", lambda _lock: None)

        with security.file_lock(target, timeout_s=1.0):
            pass

        assert modes == [0o600]


class TestFileLockOrWarnDegradesOnAcquireError:
    """Not ``@posix_only``: the branch must be covered on every OS CI runs.

    A refused ``mode=`` application (e.g. the ``ENOTSUP`` some NFS/FUSE/SMB
    mounts return from ``fchmod``, which filelock's own suppression does not
    cover) surfaces as an ``OSError`` from ``FileLock.acquire``, not as
    ``FileLockTimeout``. Patching ``os.fchmod`` to reach that branch only
    works on POSIX, so this drives it at the platform-neutral seam
    ``file_lock_or_warn`` itself calls through.
    """

    @pytest.mark.parametrize("platform", ["linux", "darwin", "win32"])
    def test_an_os_error_from_acquire_warns_instead_of_crashing(
        self, tmp_path, monkeypatch, caplog, platform
    ):
        import filelock

        from lilbee.core import security
        from lilbee.core.security import file_lock_or_warn

        def refuse(self, *_args, **_kwargs):
            raise OSError("Operation not supported")

        # file_lock_or_warn has no platform branch of its own; forcing win32
        # here proves that, rather than only asserting it by not testing it.
        monkeypatch.setattr(security.sys, "platform", platform)
        monkeypatch.setattr(filelock.FileLock, "acquire", refuse)
        target = tmp_path / "guarded.txt"
        with caplog.at_level("WARNING"), file_lock_or_warn(target, timeout_s=1.0):
            pass
        assert "proceeding without it" in caplog.text


@posix_only
class TestSessionTokenPermissions:
    """server.json holds the bearer token: it must never be readable by other users."""

    def test_generated_token_file_is_never_world_readable(
        self, fresh_manager, permissive_umask, monkeypatch
    ):
        """With the after-the-fact chmod neutered, the file must still be 0600.

        Pins that the descriptor is created restricted rather than widened by
        the umask and narrowed a moment later, which is the TOCTOU window.
        """
        from lilbee.core import security
        from lilbee.server import auth

        monkeypatch.setattr(security.Path, "chmod", lambda *_a, **_k: None)
        token = fresh_manager.load_or_generate()
        path = auth.server_json_path()
        assert json.loads(path.read_text(encoding="utf-8"))["token"] == token
        assert file_mode(path) == 0o600

    def test_unchmoddable_token_file_warns_instead_of_failing_startup(
        self, fresh_manager, monkeypatch, caplog
    ):
        """A server.json owned by another user must not take the server down."""
        from lilbee.core import security
        from lilbee.server import auth

        first = fresh_manager.load_or_generate()
        # Widen it first: hardening skips the chmod when the mode is already
        # right, so without this the refusal below is never reached and the
        # test passes without exercising anything.
        auth.server_json_path().chmod(0o644)

        def refuse(*_args, **_kwargs):
            raise PermissionError("not owner")

        monkeypatch.setattr(security.Path, "chmod", refuse)
        fresh_manager.token = None
        with caplog.at_level("WARNING"):
            assert fresh_manager.load_or_generate() == first
        assert "Could not restrict permissions" in caplog.text

    def test_reused_token_file_is_hardened_on_load(self, fresh_manager):
        """A server.json that arrived world-readable gets narrowed, not left as-is."""
        from lilbee.server.auth import server_json_path

        first = fresh_manager.load_or_generate()
        path = server_json_path()
        path.chmod(0o644)

        fresh_manager.token = None
        second = fresh_manager.load_or_generate()

        assert second == first
        assert file_mode(path) == 0o600

    def test_boot_lock_file_is_owner_only(self, fresh_manager, permissive_umask):
        """The lock coordinating first-boot token creation is a secret sibling too."""
        from pathlib import Path

        from lilbee.server.auth import server_json_path

        fresh_manager.load_or_generate()
        assert file_mode(Path(f"{server_json_path()}.lock")) == 0o600


@posix_only
class TestPersistedSettingsPermissions:
    """config.toml can hold provider API keys and gets the same treatment."""

    def test_saved_config_is_never_world_readable(self, tmp_path, permissive_umask, monkeypatch):
        from lilbee.core import security, settings

        monkeypatch.setattr(security.Path, "chmod", lambda *_a, **_k: None)
        settings.save(tmp_path, {"api_key": "sk-secret"})
        path = tmp_path / "config.toml"
        assert file_mode(path) == 0o600

    def test_the_overlay_narrows_a_config_toml_that_arrived_wider(self, tmp_path, monkeypatch):
        from lilbee.core import settings
        from lilbee.core.config import cfg

        monkeypatch.delenv("LILBEE_SKIP_TOML_CONFIG", raising=False)
        monkeypatch.delenv("LILBEE_TOP_K", raising=False)
        monkeypatch.setattr(cfg, "top_k", 4)
        path = tmp_path / "config.toml"
        path.write_text("top_k = 9\n", encoding="utf-8")
        path.chmod(0o644)
        settings.overlay_persisted_settings(tmp_path)
        assert cfg.top_k == 9
        assert file_mode(path) == 0o600

    def test_config_lock_file_is_owner_only(self, tmp_path, permissive_umask):
        """The lock coordinating a config read-modify-write is a secret sibling too."""
        from pathlib import Path

        from lilbee.core import settings

        settings.update_values(tmp_path, {"api_key": "sk-secret"})
        assert file_mode(Path(f"{tmp_path / 'config.toml'}.lock")) == 0o600


class TestPersistedTokenIsTotal:
    """Every corruption mode must mint a fresh token, never take the server down."""

    def test_non_utf8_server_json_regenerates_instead_of_crashing(self, fresh_manager):
        """UnicodeDecodeError subclasses ValueError, not OSError, so it escaped
        both except clauses and killed the app lifespan on a truncated write."""
        from lilbee.server.auth import server_json_path

        path = server_json_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'{"token": "\xff\xfe not utf-8"}')

        token = fresh_manager.load_or_generate()

        assert isinstance(token, str)
        assert json.loads(path.read_text(encoding="utf-8"))["token"] == token

    def test_a_token_shorter_than_the_generator_mints_is_rejected(self, fresh_manager):
        """The length floor is a character count, so it must match the encoded
        length, not the raw entropy byte count it used to be compared against."""
        from lilbee.server.auth import server_json_path

        path = server_json_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        # 32 chars: passed the old byte-count floor, but well short of the ~43
        # characters secrets.token_urlsafe(32) actually produces.
        path.write_text(json.dumps({"token": "a" * 32}), encoding="utf-8")

        token = fresh_manager.load_or_generate()

        assert token != "a" * 32
        assert len(token) > 32


class TestValidatePathWithinAnchorsToRoot:
    """A relative path resolved against the process CWD, not the root it is
    being checked into, so a bare name was judged against wherever the process
    happened to be started."""

    def test_a_relative_path_resolves_under_root(self, tmp_path):
        from lilbee.core.security import validate_path_within

        assert validate_path_within("notes.txt", tmp_path) == (tmp_path / "notes.txt").resolve()

    def test_a_relative_traversal_is_still_blocked(self, tmp_path):
        from lilbee.core.security import PathTraversalError, validate_path_within

        with pytest.raises(PathTraversalError):
            validate_path_within("../escape.txt", tmp_path)

    def test_an_absolute_path_is_unchanged(self, tmp_path):
        from lilbee.core.security import validate_path_within

        target = tmp_path / "a.txt"
        assert validate_path_within(str(target), tmp_path) == target.resolve()


@posix_only
class TestPersistedSettingsAreHardenedOnLoad:
    """config.toml holds provider API keys and is read indefinitely without
    ever being rewritten, so a file that arrived world-readable must be
    narrowed on load, not only when something happens to save it."""

    @posix_only
    def test_a_read_only_config_stays_read_only_on_read(self, tmp_path):
        from lilbee.core import settings

        settings.update_values(tmp_path, {"api_key": "sk-secret"})
        path = tmp_path / "config.toml"
        path.chmod(0o444)

        assert settings.load(tmp_path) == {"api_key": "sk-secret"}
        assert file_mode(path) == 0o400

    def test_a_world_readable_config_is_narrowed_on_read(self, tmp_path):
        from lilbee.core import settings

        settings.update_values(tmp_path, {"api_key": "sk-secret"})
        path = tmp_path / "config.toml"
        path.chmod(0o644)

        assert settings.load(tmp_path) == {"api_key": "sk-secret"}
        assert file_mode(path) == 0o600

    def test_an_unchmoddable_config_warns_instead_of_failing_the_read(
        self, tmp_path, monkeypatch, caplog
    ):
        from lilbee.core import security, settings

        settings.update_values(tmp_path, {"api_key": "sk-secret"})
        (tmp_path / "config.toml").chmod(0o644)

        def refuse(*_args, **_kwargs):
            raise PermissionError("not owner")

        monkeypatch.setattr(security.Path, "chmod", refuse)
        with caplog.at_level("WARNING"):
            assert settings.load(tmp_path) == {"api_key": "sk-secret"}
        assert "Could not restrict permissions" in caplog.text


class TestHardeningOnWindows:
    """Drives both platform branches everywhere by patching ``sys.platform``,
    as ``tests/test_system.py`` does, so the POSIX body is covered on Windows
    too."""

    def test_the_windows_branch_leaves_the_file_alone(self, tmp_path, monkeypatch):
        """Windows has no POSIX mode bits; the file rides the inherited DACL."""
        from lilbee.core import security

        target = tmp_path / "secret.txt"
        target.write_text("s", encoding="utf-8")
        monkeypatch.setattr(security.sys, "platform", "win32")

        def _fail(*_args, **_kwargs):
            raise AssertionError("chmod attempted on Windows")

        monkeypatch.setattr(security.Path, "chmod", _fail)
        security.harden_private_file(target)

    def test_a_refused_chmod_warns_instead_of_raising(self, tmp_path, monkeypatch, caplog):
        """A file owned by another user must not stop the caller from reading it."""
        from lilbee.core import security

        target = tmp_path / "secret.txt"
        target.write_text("s", encoding="utf-8")
        monkeypatch.setattr(security.sys, "platform", "linux")
        # Report a mode that needs narrowing, so the chmod is actually reached
        # on a platform whose real mode bits may already satisfy the check.
        monkeypatch.setattr(security.stat, "S_IMODE", lambda _mode: 0o644)

        def refuse(*_args, **_kwargs):
            raise PermissionError("not owner")

        monkeypatch.setattr(security.Path, "chmod", refuse)
        with caplog.at_level("WARNING"):
            security.harden_private_file(target)
        assert "Could not restrict permissions" in caplog.text

    def test_an_already_narrow_file_is_not_chmodded_again(self, tmp_path, monkeypatch):
        from lilbee.core import security

        target = tmp_path / "secret.txt"
        target.write_text("s", encoding="utf-8")
        monkeypatch.setattr(security.sys, "platform", "linux")
        monkeypatch.setattr(security.stat, "S_IMODE", lambda _mode: 0o600)

        def _fail(*_args, **_kwargs):
            raise AssertionError("chmod on an already-owner-only file")

        monkeypatch.setattr(security.Path, "chmod", _fail)
        security.harden_private_file(target)


class TestPrivateDirAndOpener:
    @posix_only
    def test_a_missing_dir_is_created_owner_only(self, tmp_path, permissive_umask, monkeypatch):
        from lilbee.core import security

        target = tmp_path / "nested" / "sessions"
        # No chmod afterwards, so only the creation mode can make it owner-only.
        monkeypatch.setattr(security.Path, "chmod", lambda *_a, **_k: None)
        security.ensure_private_dir(target)
        assert file_mode(target) == 0o700

    @posix_only
    def test_an_existing_wide_dir_is_narrowed(self, tmp_path):
        from lilbee.core.security import ensure_private_dir

        target = tmp_path / "sessions"
        target.mkdir()
        target.chmod(0o755)
        ensure_private_dir(target)
        assert file_mode(target) == 0o700

    def test_a_refused_dir_chmod_warns_instead_of_raising(self, tmp_path, monkeypatch, caplog):
        from lilbee.core import security

        target = tmp_path / "sessions"
        target.mkdir()
        monkeypatch.setattr(security.sys, "platform", "linux")
        monkeypatch.setattr(security.stat, "S_IMODE", lambda _mode: 0o755)

        def refuse(*_args, **_kwargs):
            raise PermissionError("not owner")

        monkeypatch.setattr(security.Path, "chmod", refuse)
        with caplog.at_level("WARNING"):
            security.ensure_private_dir(target)
        assert "Could not restrict permissions" in caplog.text

    @posix_only
    def test_the_opener_creates_a_missing_file_owner_only(self, tmp_path, permissive_umask):
        from lilbee.core.security import private_opener

        target = tmp_path / "log.jsonl"
        with open(target, "a", encoding="utf-8", opener=private_opener) as handle:
            handle.write("x\n")
        assert target.read_text(encoding="utf-8") == "x\n"
        assert file_mode(target) == 0o600


def test_a_failed_write_names_the_target_not_the_hidden_temp_file(tmp_path, monkeypatch):
    def refuse(src, dst):
        raise PermissionError(13, "Permission denied", str(src), None, str(dst))

    monkeypatch.setattr(os, "replace", refuse)
    target = tmp_path / "mine.toml"
    with pytest.raises(PermissionError) as caught:
        write_private_text(target, "x = 1\n")
    assert str(caught.value) == f"[Errno 13] Permission denied: {str(target)!r}"
    assert list(tmp_path.iterdir()) == []


def test_a_failed_write_keeps_the_os_error_as_its_cause(tmp_path, monkeypatch):
    refused = PermissionError(13, "Access is denied")
    refused.winerror = 32

    def refuse(_src, _dst):
        raise refused

    monkeypatch.setattr(os, "replace", refuse)
    with pytest.raises(PermissionError, match="Access is denied") as caught:
        write_private_text(tmp_path / "mine.toml", "x = 1\n")
    assert caught.value.__cause__ is refused
    assert caught.value.__cause__.winerror == 32


def test_a_write_that_fails_for_another_reason_keeps_its_error(tmp_path):
    with pytest.raises(UnicodeEncodeError):
        write_private_text(tmp_path / "mine.toml", "\ud800")
    assert list(tmp_path.iterdir()) == []


class TestFileLock:
    """``file_lock`` refuses instead of proceeding, and says so with one named error."""

    def test_a_held_lock_raises_and_the_block_does_not_run(self, tmp_path):
        from filelock import FileLock

        from lilbee.core.security import FileLockUnavailableError, file_lock

        target = tmp_path / "guarded.txt"
        ran = []
        held = FileLock(f"{target}.lock")
        held.acquire()
        try:
            with (
                pytest.raises(FileLockUnavailableError, match=r"held the lock on guarded\.txt"),
                file_lock(target, timeout_s=0.01),
            ):
                ran.append(True)
        finally:
            held.release()
        assert ran == []

    def test_a_free_lock_runs_the_block_and_lets_go_after(self, tmp_path):
        from filelock import FileLock
        from filelock import Timeout as FileLockTimeout

        from lilbee.core.security import file_lock

        target = tmp_path / "guarded.txt"
        with file_lock(target, timeout_s=1.0):
            inside = FileLock(f"{target}.lock")
            with pytest.raises(FileLockTimeout, match="could not be acquired"):
                inside.acquire(timeout=0.01)
        again = FileLock(f"{target}.lock")
        again.acquire(timeout=0.01)
        again.release()

    def test_a_lock_directory_that_cannot_be_made_raises_the_named_error(self, tmp_path):
        from lilbee.core.security import FileLockUnavailableError, file_lock

        blocker = tmp_path / "file"
        blocker.write_text("x", encoding="utf-8")
        with (
            pytest.raises(FileLockUnavailableError, match="cannot be taken"),
            file_lock(blocker / "guarded.txt", timeout_s=0.01),
        ):
            pass


def test_the_failure_message_for_a_lock_that_cannot_be_taken_says_nothing_changed():
    from lilbee.app.settings import config_write_failure_message
    from lilbee.core.security import FileLockUnavailableError

    text = config_write_failure_message(FileLockUnavailableError("the lock is busy"))

    assert text == (
        "Could not write config.toml: the lock is busy. Nothing was changed. "
        "Close any other lilbee process and try again."
    )


class TestFileLockWhileTheLockFileIsRemoved:
    """A release removes the lock file on Windows, and Windows refuses an open of it meanwhile."""

    def test_the_wait_for_the_lock_covers_the_refused_open(self, tmp_path, monkeypatch):
        from lilbee.core import security

        target = tmp_path / "config.toml"
        real_open = os.open
        removing = [True]

        def open_during_removal(path, flags, *args, **kwargs):
            if removing and str(path) == f"{target}.lock":
                raise PermissionError(errno.EACCES, "Permission denied", str(path))
            return real_open(path, flags, *args, **kwargs)

        # Stands in for the library's wait, which ends when the removal does.
        def wait_out_the_removal(_lock, *_args, **_kwargs):
            removing.clear()

        monkeypatch.setattr(security.sys, "platform", "win32")
        monkeypatch.setattr(security.os, "open", open_during_removal)
        monkeypatch.setattr(security.FileLock, "acquire", wait_out_the_removal)
        monkeypatch.setattr(security.FileLock, "release", lambda _lock: None)
        ran = []

        with security.file_lock(target, timeout_s=1.0):
            ran.append(True)

        assert ran == [True]

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows file sharing")
    def test_a_lock_file_open_for_removal_is_waited_for(self, tmp_path):
        from lilbee.core.security import file_lock

        target = tmp_path / "config.toml"
        removal = _open_for_removal(Path(f"{target}.lock"))
        ends = threading.Timer(0.3, _close_handle, [removal])
        ends.start()
        ran = []

        with file_lock(target, timeout_s=10.0):
            ran.append(True)

        ends.join()
        assert ran == [True]

    def test_a_refusal_that_stays_reads_as_permission_denied(self, tmp_path, monkeypatch):
        from lilbee.core import security

        def refuse(_lock, *_args, **_kwargs):
            # Windows words the same errno "Access is denied."
            raise PermissionError(errno.EACCES, "Access is denied.")

        monkeypatch.setattr(security.FileLock, "acquire", refuse)

        with (
            pytest.raises(
                security.FileLockUnavailableError,
                match=r"config\.toml cannot be taken \(Permission denied\)$",
            ),
            security.file_lock(tmp_path / "config.toml", timeout_s=1.0),
        ):
            pass


def _open_for_removal(path: Path) -> int:
    """Open *path* as a release that removes it does: delete access, delete on close."""
    import ctypes
    from ctypes import wintypes

    create = ctypes.windll.kernel32.CreateFileW
    create.restype = wintypes.HANDLE
    delete_access, share_all, open_always, delete_on_close = 0x00010000, 0x7, 4, 0x04000000
    handle = create(str(path), delete_access, share_all, None, open_always, delete_on_close, None)
    assert handle != wintypes.HANDLE(-1).value
    return handle


def _close_handle(handle: int) -> None:
    import ctypes
    from ctypes import wintypes

    ctypes.windll.kernel32.CloseHandle(wintypes.HANDLE(handle))
