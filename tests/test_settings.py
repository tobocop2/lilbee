"""Tests for persistent settings (config.toml)."""

import os
import re
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import fields as dataclass_fields
from unittest import mock

import pytest

from lilbee.app.settings_map import SETTINGS_MAP, SettingGroup
from lilbee.config_meta import WRITABLE_CONFIG_FIELDS
from lilbee.core import settings
from lilbee.core.config.enums import SettingCaller, SettingSource
from lilbee.core.config.keys import PROVIDER_API_KEYS
from lilbee.core.config.model import toml_value as _toml_value
from lilbee.core.config.model import toml_values as _toml_values
from lilbee.core.config.resolve import (
    builtin_value,
    read_config_table,
    read_layers,
    read_profile_table,
    resolve,
)
from lilbee.core.project_state import ProjectState
from tests._private_mode import posix_only

# The analyze settings that are genuine Config; every other analyze or profile name is state.
ANALYZE_SETTINGS = {"analyze_max_files"}


class TestChunkSizeOverlapInvariant:
    def test_lowering_chunk_size_below_existing_overlap_is_rejected(self, monkeypatch):
        from lilbee.app import settings as appset

        monkeypatch.setattr(appset.cfg, "chunk_size", 512)
        monkeypatch.setattr(appset.cfg, "chunk_overlap", 100)
        with pytest.raises(ValueError, match="chunk_overlap"):
            appset._validate({"chunk_size": 64})

    def test_lowering_chunk_size_above_existing_overlap_is_allowed(self, monkeypatch):
        from lilbee.app import settings as appset

        monkeypatch.setattr(appset.cfg, "chunk_size", 512)
        monkeypatch.setattr(appset.cfg, "chunk_overlap", 50)
        appset._validate({"chunk_size": 256})  # 50 < 256, no raise


class TestUpdateUnderTheSkipSwitch:
    def test_an_update_reaches_cfg_when_the_file_is_not_read(self, tmp_path, monkeypatch):
        from lilbee.app import settings as appset

        monkeypatch.setenv("LILBEE_SKIP_TOML_CONFIG", "1")
        monkeypatch.delenv("LILBEE_TOP_K", raising=False)
        monkeypatch.setattr(appset.cfg, "data_root", tmp_path)
        monkeypatch.setattr(appset.cfg, "top_k", 12)
        appset.apply_settings_update({"top_k": 3}, caller=SettingCaller.HOST)
        assert appset.cfg.top_k == 3
        assert settings.load(tmp_path)["top_k"] == 3

    def test_a_variable_still_beats_the_update(self, tmp_path, monkeypatch):
        from lilbee.app import settings as appset

        monkeypatch.setenv("LILBEE_SKIP_TOML_CONFIG", "1")
        monkeypatch.setenv("LILBEE_TOP_K", "9")
        monkeypatch.setattr(appset.cfg, "data_root", tmp_path)
        monkeypatch.setattr(appset.cfg, "top_k", 9)
        appset.apply_settings_update({"top_k": 3}, caller=SettingCaller.HOST)
        assert appset.cfg.top_k == 9


class TestRestoreSettingsKeepsNewerWrites:
    """A rollback puts back only the keys that still hold what the failed update set."""

    @pytest.fixture(autouse=True)
    def _root(self, tmp_path, monkeypatch):
        from lilbee.app import settings as appset

        monkeypatch.setattr(appset.cfg, "data_root", tmp_path)
        monkeypatch.setattr(appset, "_invalidate_caches", lambda keys: None)
        monkeypatch.setattr(appset, "index_has_chunks", lambda: False)
        monkeypatch.setattr(appset.cfg, "top_k", 5)
        monkeypatch.setattr(appset.cfg, "chunk_size", 1024)
        monkeypatch.setattr(appset.cfg, "chunk_overlap", 128)
        settings.update_values(tmp_path, {"top_k": 5})

    @pytest.fixture
    def _skip_switch(self, monkeypatch):
        monkeypatch.setenv("LILBEE_SKIP_TOML_CONFIG", "1")
        monkeypatch.delenv("LILBEE_TOP_K", raising=False)
        monkeypatch.delenv("LILBEE_CHUNK_SIZE", raising=False)

    def _refuse_settle(self, appset, monkeypatch):
        def _boom(*_a, **_k):
            raise RuntimeError("store down")

        monkeypatch.setattr(appset, "_settle", _boom)

    def test_a_key_a_later_writer_changed_keeps_its_value(self, tmp_path):
        from lilbee.app import settings as appset

        receipt = appset.apply_settings_update({"top_k": 7}, caller=SettingCaller.HOST).receipt
        appset.apply_settings_update({"top_k": 9}, caller=SettingCaller.HOST)
        appset.restore_settings(receipt)
        assert appset.cfg.top_k == 9
        assert settings.load(tmp_path)["top_k"] == 9

    def test_a_key_nobody_changed_goes_back(self, tmp_path):
        from lilbee.app import settings as appset

        receipt = appset.apply_settings_update({"top_k": 7}, caller=SettingCaller.HOST).receipt
        appset.restore_settings(receipt)
        assert appset.cfg.top_k == 5
        assert settings.load(tmp_path)["top_k"] == 5

    def test_only_the_changed_key_of_a_batch_keeps_its_new_value(self, tmp_path):
        from lilbee.app import settings as appset

        receipt = appset.apply_settings_update(
            {"top_k": 7, "chunk_size": 512}, caller=SettingCaller.HOST
        ).receipt
        appset.apply_settings_update({"top_k": 9}, caller=SettingCaller.HOST)
        appset.restore_settings(receipt)
        assert (appset.cfg.top_k, appset.cfg.chunk_size) == (9, 1024)
        assert settings.load(tmp_path)["top_k"] == 9
        assert "chunk_size" not in settings.load(tmp_path)

    def test_a_key_the_update_wrote_is_removed_when_nobody_changed_it(self, tmp_path):
        from lilbee.app import settings as appset

        receipt = appset.apply_settings_update(
            {"chunk_size": 512}, caller=SettingCaller.HOST
        ).receipt
        appset.restore_settings(receipt)
        assert appset.cfg.chunk_size == 1024
        assert "chunk_size" not in settings.load(tmp_path)

    def test_a_key_the_update_wrote_and_a_later_writer_changed_stays(self, tmp_path):
        from lilbee.app import settings as appset

        receipt = appset.apply_settings_update(
            {"chunk_size": 512}, caller=SettingCaller.HOST
        ).receipt
        appset.apply_settings_update({"chunk_size": 256}, caller=SettingCaller.HOST)
        appset.restore_settings(receipt)
        assert appset.cfg.chunk_size == 256
        assert settings.load(tmp_path)["chunk_size"] == 256

    def test_a_file_edit_by_another_writer_stays_while_cfg_goes_back(self, tmp_path):
        from lilbee.app import settings as appset

        receipt = appset.apply_settings_update({"top_k": 7}, caller=SettingCaller.HOST).receipt
        settings.update_values(tmp_path, {"top_k": 11})
        appset.restore_settings(receipt)
        assert appset.cfg.top_k == 5
        assert settings.load(tmp_path)["top_k"] == 11

    def test_a_later_embedder_keeps_its_dimension(self, monkeypatch):
        from lilbee.app import settings as appset

        monkeypatch.setattr(appset.cfg, "embedding_model", "old/Embed-GGUF")
        monkeypatch.setattr(appset.cfg, "embedding_dim", 768)
        monkeypatch.setattr(appset, "_pin_legacy_store_meta", lambda: None)
        monkeypatch.setattr(appset, "_coerce_value", lambda key, value: value)
        monkeypatch.setattr(appset, "_embedder_dim", lambda ref, *_, **_kw: 1024)
        monkeypatch.setattr(appset, "_run_deferred_provider_reset", lambda *a, **k: None)
        receipt = appset.apply_settings_update(
            {"embedding_model": "new/Embed-GGUF"}, caller=SettingCaller.HOST
        ).receipt
        monkeypatch.setattr(appset, "_embedder_dim", lambda ref, *_, **_kw: 1536)
        appset.apply_settings_update(
            {"embedding_model": "later/Embed-GGUF"}, caller=SettingCaller.HOST
        )
        appset.restore_settings(receipt)
        assert (appset.cfg.embedding_model, appset.cfg.embedding_dim) == ("later/Embed-GGUF", 1536)

    def test_a_later_embedder_with_the_same_dimension_keeps_it(self, monkeypatch):
        from lilbee.app import settings as appset

        monkeypatch.setattr(appset.cfg, "embedding_model", "old/Embed-GGUF")
        monkeypatch.setattr(appset.cfg, "embedding_dim", 768)
        monkeypatch.setattr(appset, "_pin_legacy_store_meta", lambda: None)
        monkeypatch.setattr(appset, "_coerce_value", lambda key, value: value)
        monkeypatch.setattr(appset, "_embedder_dim", lambda ref, *_, **_kw: 1024)
        monkeypatch.setattr(appset, "_run_deferred_provider_reset", lambda *a, **k: None)
        receipt = appset.apply_settings_update(
            {"embedding_model": "new/Embed-GGUF"}, caller=SettingCaller.HOST
        ).receipt
        appset.apply_settings_update(
            {"embedding_model": "later/Embed-GGUF"}, caller=SettingCaller.HOST
        )
        appset.restore_settings(receipt)
        assert (appset.cfg.embedding_model, appset.cfg.embedding_dim) == ("later/Embed-GGUF", 1024)

    def test_a_failed_batch_that_sets_and_deletes_puts_both_back(self, tmp_path, monkeypatch):
        from lilbee.app import settings as appset

        monkeypatch.setattr(appset.cfg, "seed", 42)
        settings.update_values(tmp_path, {"seed": 42})
        self._refuse_settle(appset, monkeypatch)
        with pytest.raises(RuntimeError, match="store down"):
            appset.apply_settings_update({"top_k": 7, "seed": None}, caller=SettingCaller.HOST)
        assert (appset.cfg.top_k, appset.cfg.seed) == (5, 42)
        assert settings.load(tmp_path) == {"top_k": 5, "seed": 42}

    def test_an_embedder_and_its_dimension_reach_cfg_together(self, monkeypatch):
        from lilbee.app import settings as appset

        monkeypatch.setattr(appset.cfg, "embedding_model", "old/Embed-GGUF")
        monkeypatch.setattr(appset.cfg, "embedding_dim", 768)
        monkeypatch.setattr(appset, "_pin_legacy_store_meta", lambda: None)
        monkeypatch.setattr(appset, "_coerce_value", lambda key, value: value)
        monkeypatch.setattr(
            appset,
            "_embedder_dim",
            lambda ref, *_, **_kw: 1024 if "new" in ref else 768,
        )
        monkeypatch.setattr(appset, "_run_deferred_provider_reset", lambda *a, **k: None)
        seen: list[tuple[str, int]] = []

        def _settle_sees_cfg(keys, **_k):
            seen.append((appset.cfg.embedding_model, appset.cfg.embedding_dim))
            return appset.SettingsUpdateResult(updated=sorted(keys), reindex_required=False)

        monkeypatch.setattr(appset, "_settle", _settle_sees_cfg)
        appset.apply_settings_update(
            {"embedding_model": "new/Embed-GGUF"}, caller=SettingCaller.HOST
        )
        assert seen == [("new/Embed-GGUF", 1024)]

    def test_a_restored_embedder_takes_its_dimension_back(self, monkeypatch):
        from lilbee.app import settings as appset

        monkeypatch.setattr(appset.cfg, "embedding_model", "old/Embed-GGUF")
        monkeypatch.setattr(appset.cfg, "embedding_dim", 768)
        monkeypatch.setattr(appset, "_pin_legacy_store_meta", lambda: None)
        monkeypatch.setattr(appset, "_coerce_value", lambda key, value: value)
        monkeypatch.setattr(appset, "_embedder_dim", lambda ref, *_, **_kw: 1024)
        monkeypatch.setattr(appset, "_run_deferred_provider_reset", lambda *a, **k: None)
        receipt = appset.apply_settings_update(
            {"embedding_model": "new/Embed-GGUF"}, caller=SettingCaller.HOST
        ).receipt
        appset.restore_settings(receipt)
        assert (appset.cfg.embedding_model, appset.cfg.embedding_dim) == ("old/Embed-GGUF", 768)

    @pytest.mark.usefixtures("_skip_switch")
    def test_a_failed_update_puts_a_saved_key_back_in_the_file_under_the_skip_switch(
        self, tmp_path, monkeypatch
    ):
        from lilbee.app import settings as appset

        self._refuse_settle(appset, monkeypatch)
        with pytest.raises(RuntimeError, match="store down"):
            appset.apply_settings_update({"top_k": 7}, caller=SettingCaller.HOST)
        assert appset.cfg.top_k == 5
        assert settings.load(tmp_path)["top_k"] == 5

    @pytest.mark.usefixtures("_skip_switch")
    def test_a_failed_update_removes_an_unsaved_key_from_the_file_under_the_skip_switch(
        self, tmp_path, monkeypatch
    ):
        from lilbee.app import settings as appset

        self._refuse_settle(appset, monkeypatch)
        with pytest.raises(RuntimeError, match="store down"):
            appset.apply_settings_update({"chunk_size": 512}, caller=SettingCaller.HOST)
        assert appset.cfg.chunk_size == 1024
        assert settings.load(tmp_path) == {"top_k": 5}

    @pytest.mark.usefixtures("_skip_switch")
    def test_a_rollback_puts_the_file_back_under_the_skip_switch(self, tmp_path):
        from lilbee.app import settings as appset

        receipt = appset.apply_settings_update({"top_k": 7}, caller=SettingCaller.HOST).receipt
        appset.restore_settings(receipt)
        assert appset.cfg.top_k == 5
        assert settings.load(tmp_path)["top_k"] == 5

    @pytest.mark.parametrize("skip", ["0", "1"], ids=["switch_off", "switch_on"])
    def test_an_editor_save_during_the_read_refuses_the_update(self, tmp_path, monkeypatch, skip):
        from lilbee.app import settings as appset
        from tests._config_editor import editor_saves_during_first_read

        monkeypatch.setenv("LILBEE_SKIP_TOML_CONFIG", skip)
        monkeypatch.delenv("LILBEE_TOP_K", raising=False)
        editor = b"top_k = 9\n"
        editor_saves_during_first_read(monkeypatch, tmp_path / "config.toml", editor)
        with pytest.raises(settings.ConfigChangedWhileReadError, match="changed while it was read"):
            appset.apply_settings_update({"top_k": 21}, caller=SettingCaller.HOST)
        assert (tmp_path / "config.toml").read_bytes() == editor
        assert appset.cfg.top_k == 5


class TestAnUndoDropsTheCachesOfItsKeys:
    """A put-back drops the caches of the keys it restores; a failed write never reached them."""

    @pytest.fixture(autouse=True)
    def _root(self, tmp_path, monkeypatch):
        from lilbee.app import settings as appset

        monkeypatch.setattr(appset.cfg, "data_root", tmp_path)
        monkeypatch.setattr(appset.cfg, "include_uncensored", False)

    @pytest.fixture
    def picks_resets(self, monkeypatch) -> list[bool]:
        from lilbee.catalog import picks

        resets: list[bool] = []
        monkeypatch.setattr(picks, "reset_picks", lambda: resets.append(True))
        return resets

    def test_a_rollback_drops_the_caches_of_the_keys_it_restores(self, picks_resets):
        from lilbee.app import settings as appset

        receipt = appset.apply_settings_update(
            {"include_uncensored": True}, caller=SettingCaller.HOST
        ).receipt
        picks_resets.clear()
        appset.restore_settings(receipt)
        assert appset.cfg.include_uncensored is False
        assert picks_resets == [True]

    def test_a_failed_settle_drops_the_caches_after_the_undo(self, picks_resets, monkeypatch):
        from lilbee.app import settings as appset

        def _boom(*_a, **_k):
            raise RuntimeError("store down")

        monkeypatch.setattr(appset, "_settle", _boom)
        with pytest.raises(RuntimeError, match="store down"):
            appset.apply_settings_update({"include_uncensored": True}, caller=SettingCaller.HOST)
        assert appset.cfg.include_uncensored is False
        assert picks_resets == [True]

    def test_a_failed_write_drops_no_cache(self, picks_resets, monkeypatch):
        from lilbee.app import settings as appset

        def _disk_full(*_a, **_k):
            raise OSError("disk full")

        monkeypatch.setattr(appset.persistent_settings, "update_values", _disk_full)
        with pytest.raises(OSError, match="disk full"):
            appset.apply_settings_update({"include_uncensored": True}, caller=SettingCaller.HOST)
        assert appset.cfg.include_uncensored is False
        assert picks_resets == []


class TestRestoreRunsTheProviderReset:
    """A rollback of a provider switch tears the services down once; any other key does not."""

    @pytest.fixture(autouse=True)
    def _root(self, tmp_path, monkeypatch):
        from lilbee.app import settings as appset

        monkeypatch.setattr(appset.cfg, "data_root", tmp_path)
        monkeypatch.setattr(appset, "_invalidate_caches", lambda keys: None)

    @pytest.fixture
    def resets(self, monkeypatch) -> list[bool]:
        calls: list[bool] = []
        monkeypatch.setattr("lilbee.app.services.reset_services", lambda: calls.append(True))
        return calls

    def test_restoring_a_provider_switch_resets_the_provider(self, resets):
        from lilbee.app import settings as appset
        from lilbee.core.config.enums import LlmProvider

        before = appset.cfg.llm_provider
        assert before != LlmProvider.REMOTE
        receipt = appset.apply_settings_update(
            {"llm_provider": LlmProvider.REMOTE.value}, caller=SettingCaller.HOST
        ).receipt
        assert resets == [True]
        resets.clear()
        appset.restore_settings(receipt)
        assert appset.cfg.llm_provider == before
        assert resets == [True]

    def test_restoring_another_key_resets_nothing(self, resets):
        from lilbee.app import settings as appset

        receipt = appset.apply_settings_update(
            {"top_k": appset.cfg.top_k + 1}, caller=SettingCaller.HOST
        ).receipt
        appset.restore_settings(receipt)
        assert resets == []


class TestRevertValues:
    def test_a_key_that_still_holds_the_written_entry_goes_back(self, tmp_path):
        settings.update_values(tmp_path, {"a": 1, "b": 2})
        receipt = settings.update_values(tmp_path, {"a": 2})
        settings.revert_values(tmp_path, receipt)
        assert settings.load(tmp_path) == {"a": 1, "b": 2}

    def test_a_key_another_writer_changed_stays(self, tmp_path):
        settings.update_values(tmp_path, {"a": 1})
        receipt = settings.update_values(tmp_path, {"a": 2})
        settings.update_values(tmp_path, {"a": 3})
        settings.revert_values(tmp_path, receipt)
        assert settings.load(tmp_path) == {"a": 3}

    def test_a_key_the_write_added_is_removed(self, tmp_path):
        receipt = settings.update_values(tmp_path, {"a": 2})
        settings.revert_values(tmp_path, receipt)
        assert settings.load(tmp_path) == {}

    def test_a_key_the_write_added_and_another_writer_changed_stays(self, tmp_path):
        receipt = settings.update_values(tmp_path, {"a": 2})
        settings.update_values(tmp_path, {"a": 3})
        settings.revert_values(tmp_path, receipt)
        assert settings.load(tmp_path) == {"a": 3}

    def test_a_key_the_write_deleted_comes_back(self, tmp_path):
        settings.update_values(tmp_path, {"a": 1, "b": 2})
        receipt = settings.delete_values(tmp_path, ["a"])
        settings.revert_values(tmp_path, receipt)
        assert settings.load(tmp_path) == {"a": 1, "b": 2}

    def test_a_key_the_write_deleted_and_another_writer_set_stays(self, tmp_path):
        settings.update_values(tmp_path, {"a": 1})
        receipt = settings.delete_values(tmp_path, ["a"])
        settings.update_values(tmp_path, {"a": 3})
        settings.revert_values(tmp_path, receipt)
        assert settings.load(tmp_path) == {"a": 3}

    def test_a_path_entry_is_compared_as_the_text_it_was_saved_as(self, tmp_path):
        receipt = settings.update_values(tmp_path, {"d": tmp_path / "docs"})
        settings.revert_values(tmp_path, receipt)
        assert settings.load(tmp_path) == {}

    def test_a_write_that_changed_nothing_reverts_without_reading(self, tmp_path):
        (tmp_path / "config.toml").write_bytes(b"top_k = [\n")
        settings.revert_values(tmp_path, settings.WriteReceipt())
        assert (tmp_path / "config.toml").read_bytes() == b"top_k = [\n"

    def test_a_deleted_key_that_was_never_saved_gives_an_empty_receipt(self, tmp_path):
        settings.update_values(tmp_path, {"b": 1})
        assert settings.delete_values(tmp_path, ["a"]) == settings.WriteReceipt()

    def test_a_key_that_was_never_saved_creates_no_file(self, tmp_path):
        receipt = settings.WriteReceipt(frozenset({"a"}))
        settings.revert_values(tmp_path, receipt)
        assert not (tmp_path / "config.toml").exists()

    def test_receipts_of_two_writes_join(self, tmp_path):
        settings.update_values(tmp_path, {"a": 1, "b": 2})
        first = settings.update_values(tmp_path, {"a": 5})
        second = settings.delete_values(tmp_path, ["b"])
        settings.revert_values(tmp_path, first.merged(second))
        assert settings.load(tmp_path) == {"a": 1, "b": 2}


class TestApplySettingsRollback:
    def test_parse_error_during_persist_restores_snapshot(self, monkeypatch):
        """A non-OSError (e.g. corrupt-toml parse) during persist must roll the
        in-memory snapshot back, not leave cfg holding unpersisted values."""
        from lilbee.app import settings as appset

        original = appset.cfg.chunk_size

        def _boom(*_a, **_k):
            raise ValueError("corrupt config.toml")

        monkeypatch.setattr(appset.persistent_settings, "update_values", _boom)
        with pytest.raises(ValueError):
            appset.apply_settings_update({"chunk_size": original + 64}, caller=SettingCaller.HOST)
        assert appset.cfg.chunk_size == original

    def test_a_failing_writer_cannot_clobber_a_concurrent_success(self, monkeypatch):
        """Two threads update the same key; one fails at persist and rolls back.

        The failing writer's snapshot is taken before its own mutation, so its
        rollback must not run while a second writer's fully-committed value is
        live in cfg. Forced interleave: writer A mutates cfg, then (unlocked)
        writer B is free to run to completion before A's rollback fires,
        restoring cfg to the value from before EITHER writer ran and silently
        erasing B's persisted, settled state.
        """
        from lilbee.app import settings as appset

        original = appset.cfg.top_k
        value_a = original + 1
        value_b = original + 2
        real_update_values = appset.persistent_settings.update_values

        a_mutated = threading.Event()
        b_finished = threading.Event()

        def fake_update_values(data_root, updates, *, check=None):
            if updates.get("top_k") == value_a:
                a_mutated.set()
                # Give a concurrent writer a bounded window to run to completion
                # before this one's persist failure triggers its rollback.
                b_finished.wait(timeout=2.0)
                raise OSError("simulated write failure")
            return real_update_values(data_root, updates)

        monkeypatch.setattr(appset.persistent_settings, "update_values", fake_update_values)

        errors: list[Exception] = []

        def run_a():
            try:
                appset.apply_settings_update({"top_k": value_a}, caller=SettingCaller.HOST)
            except OSError:
                pass
            except Exception as exc:  # pragma: no cover - failure diagnostics
                errors.append(exc)

        def run_b():
            assert a_mutated.wait(timeout=2.0), "writer A never reached persist"
            try:
                appset.apply_settings_update({"top_k": value_b}, caller=SettingCaller.HOST)
            finally:
                b_finished.set()

        thread_a = threading.Thread(target=run_a)
        thread_b = threading.Thread(target=run_b)
        thread_a.start()
        thread_b.start()
        thread_a.join(timeout=5.0)
        thread_b.join(timeout=5.0)

        assert not thread_a.is_alive()
        assert not thread_b.is_alive()
        assert not errors
        assert appset.cfg.top_k == value_b


def _blocked_call(monkeypatch, obj, attr):
    """Patch ``obj.attr`` so every call signals it arrived, then blocks until
    the test releases it. Returns (arrived, release); the real function still
    runs once released. A deterministic seam for proving mutual exclusion,
    not a sleep: under correct locking, a second caller cannot even reach
    this seam while the first holds it open, however long the test waits.
    """
    arrived = threading.Event()
    release = threading.Event()
    real = getattr(obj, attr)

    def gated(*args, **kwargs):
        arrived.set()
        assert release.wait(timeout=2.0), f"{attr} was never released by the test"
        return real(*args, **kwargs)

    monkeypatch.setattr(obj, attr, gated)
    return arrived, release


class TestSettingsWriteLockSpansEveryEntryPoint:
    """``_settings_write_lock`` must serialize apply_settings_update against
    reset_settings and apply_profile_layer too, not just against itself: all
    three mutate cfg and settle from the same resolved layers. Each test
    holds writer A open on an Event while checking that writer B cannot
    reach its own persist call in a bounded window; the wait is a check for
    an event that is structurally impossible under correct locking, not a
    sleep used to manufacture a race.
    """

    def test_apply_and_reset_never_persist_concurrently(self, monkeypatch):
        from lilbee.app import settings as appset

        a_arrived, a_release = _blocked_call(
            monkeypatch, appset.persistent_settings, "update_values"
        )

        b_reached = threading.Event()
        real_delete_values = appset.persistent_settings.delete_values

        def fake_delete_values(data_root, keys):
            b_reached.set()
            return real_delete_values(data_root, keys)

        monkeypatch.setattr(appset.persistent_settings, "delete_values", fake_delete_values)

        thread_apply = threading.Thread(
            target=lambda: appset.apply_settings_update(
                {"top_k": appset.cfg.top_k + 1}, caller=SettingCaller.HOST
            )
        )
        thread_apply.start()
        assert a_arrived.wait(timeout=2.0), "writer A never reached persist"

        thread_reset = threading.Thread(
            target=lambda: appset.reset_settings(["chunk_overlap"], caller=SettingCaller.HOST)
        )
        thread_reset.start()

        # B has a bounded window to try reaching its own persist call while A
        # is held open. Under the lock this can never fire, whatever the
        # bound; it is not a race to make wider, just a wait for an event.
        b_got_in_while_a_held = b_reached.wait(timeout=0.3)
        a_release.set()

        thread_apply.join(timeout=5.0)
        thread_reset.join(timeout=5.0)

        assert not thread_apply.is_alive()
        assert not thread_reset.is_alive()
        assert not b_got_in_while_a_held
        assert b_reached.is_set()  # B did eventually run, just not concurrently

    def test_apply_and_apply_profile_layer_never_persist_concurrently(self, monkeypatch):
        from lilbee.app import settings as appset

        a_arrived, a_release = _blocked_call(
            monkeypatch, appset.persistent_settings, "update_values"
        )

        b_reached = threading.Event()
        real_write_profile_table = appset.persistent_settings.write_profile_table

        def fake_write_profile_table(data_root, name, values, drop=()):
            b_reached.set()
            return real_write_profile_table(data_root, name, values, drop=drop)

        monkeypatch.setattr(
            appset.persistent_settings, "write_profile_table", fake_write_profile_table
        )

        thread_apply = threading.Thread(
            target=lambda: appset.apply_settings_update(
                {"top_k": appset.cfg.top_k + 1}, caller=SettingCaller.HOST
            )
        )
        thread_apply.start()
        assert a_arrived.wait(timeout=2.0), "writer A never reached persist"

        thread_profile = threading.Thread(
            target=lambda: appset.apply_profile_layer("scratch-profile", {})
        )
        thread_profile.start()

        b_got_in_while_a_held = b_reached.wait(timeout=0.3)
        a_release.set()

        thread_apply.join(timeout=5.0)
        thread_profile.join(timeout=5.0)

        assert not thread_apply.is_alive()
        assert not thread_profile.is_alive()
        assert not b_got_in_while_a_held
        assert b_reached.is_set()  # B did eventually run, just not concurrently


class TestSyncFromResolverRefusedValue:
    def test_a_refused_profile_value_warns_once_in_one_line_and_cfg_keeps_its_value(
        self, tmp_path, monkeypatch, caplog
    ):
        from lilbee.core.config import cfg

        (tmp_path / "config.toml").write_text(
            '[profile.values]\nchunk_size = "many"\n', encoding="utf-8"
        )
        monkeypatch.setattr(cfg, "data_root", tmp_path)
        monkeypatch.setattr(cfg, "chunk_size", 700)
        with caplog.at_level("WARNING"):
            settings.sync_from_resolver(cfg, ["chunk_size"])
            settings.sync_from_resolver(cfg, ["chunk_size"])
        assert cfg.chunk_size == 700
        lines = [r.getMessage() for r in caplog.records if "chunk_size" in r.getMessage()]
        assert len(lines) == 1
        assert "profile value in" in lines[0] and "chunk_size = 'many' is not " in lines[0]
        assert "validation error" not in lines[0]

    def test_a_value_the_field_rejects_late_warns_in_one_line(self, tmp_path, monkeypatch, caplog):
        from lilbee.core.config import cfg
        from lilbee.core.config.enums import SettingSource
        from lilbee.core.config.resolve import Resolved

        monkeypatch.setattr(cfg, "data_root", tmp_path)
        monkeypatch.setattr(cfg, "top_k", 7)
        late = {"top_k": Resolved("many", SettingSource.PROFILE)}
        with caplog.at_level("WARNING"):
            settings._assign_resolved(cfg, late, ["top_k"], tmp_path)
        assert cfg.top_k == 7
        assert "top_k = 'many' is not " in caplog.text
        assert "validation error" not in caplog.text

    def test_a_refused_user_value_is_not_the_source(self, tmp_path):
        from lilbee.core.config.enums import SettingSource
        from lilbee.core.config.resolve import read_layers, resolve

        (tmp_path / "config.toml").write_text("top_k = -5\nchunk_size = 900\n", encoding="utf-8")
        layers = read_layers(tmp_path)
        assert layers.refused_user == {"top_k"} and "top_k" not in layers.user
        assert resolve("top_k", layers).source is SettingSource.BUILT_IN
        assert resolve("chunk_size", layers).source is SettingSource.USER

    def test_a_variable_stays_quiet_for_the_entry_point_to_refuse(
        self, tmp_path, monkeypatch, caplog
    ):
        from lilbee.core.config import cfg

        monkeypatch.setenv("LILBEE_CHUNK_SIZE", "many")
        monkeypatch.setattr(cfg, "data_root", tmp_path)
        monkeypatch.setattr(cfg, "chunk_size", 700)
        with caplog.at_level("WARNING"):
            settings.sync_from_resolver(cfg, ["chunk_size"])
        assert cfg.chunk_size == 700
        assert caplog.records == []


class TestApplyProfileLayerSoftFieldWarning:
    def test_names_the_profile_not_the_env_var(self, caplog):
        """A profile apply that hits an unparseable soft field names the profile.

        sync_from_resolver re-reads config.toml after apply_profile_layer writes
        the ``[profile]`` table, so this exercises the resolver's warning at the
        same call site a live ``lilbee profile apply`` uses, not just Config()
        construction.
        """
        from lilbee.app import settings as appset

        with caplog.at_level("WARNING"):
            appset.apply_profile_layer("my-profile", {"semantic_chunking": "maybe"})
        assert appset.cfg.semantic_chunking is False
        assert "my-profile" in caplog.text
        assert "LILBEE_SEMANTIC_CHUNKING" not in caplog.text


class TestApplySettingsUpdateRefusesUnreadableText:
    @pytest.mark.parametrize(
        ("field", "bad_value"),
        [
            ("n_gpu_layers", "not-a-number"),
            ("flash_attention", "maybe?"),
            ("gpu_devices", "rtx-4060"),
        ],
    )
    def test_refuses_with_the_field_and_the_value(self, field, bad_value) -> None:
        """apply_settings_update is the CLI/TUI/HTTP/MCP entry point for a live setting edit."""
        from lilbee.app import settings as appset

        with pytest.raises(ValueError, match=re.escape(f"{field} = {bad_value!r} ")):
            appset.apply_settings_update({field: bad_value}, caller=SettingCaller.HOST)
        assert getattr(appset.cfg, field) is None


class TestProviderResetRunsOutsideTheLock:
    """A provider switch's fleet teardown must not hold _settings_write_lock:
    it can block for the whole fleet's stop, and every other settings write
    funnels through the same lock.
    """

    def test_slow_provider_reset_does_not_hold_the_lock(self, monkeypatch):
        from lilbee.app import settings as appset
        from lilbee.core.config.enums import LlmProvider

        reset_arrived = threading.Event()
        reset_release = threading.Event()

        def fake_reset_services():
            reset_arrived.set()
            assert reset_release.wait(timeout=2.0), "reset_services was never released"

        monkeypatch.setattr("lilbee.app.services.reset_services", fake_reset_services)

        other_done = threading.Event()

        thread_switch = threading.Thread(
            target=lambda: appset.apply_settings_update(
                {"llm_provider": LlmProvider.REMOTE.value}, caller=SettingCaller.HOST
            )
        )

        def run_other_writer():
            assert reset_arrived.wait(timeout=2.0), "provider switch never reached reset_services"
            appset.apply_settings_update({"top_k": appset.cfg.top_k + 1}, caller=SettingCaller.HOST)
            other_done.set()

        thread_other = threading.Thread(target=run_other_writer)

        thread_switch.start()
        thread_other.start()

        # The second writer must complete while reset_services is still
        # blocked: proof the lock was released before the slow reset ran.
        assert other_done.wait(timeout=2.0), "the second writer waited behind the blocked reset"
        reset_release.set()

        thread_switch.join(timeout=5.0)
        thread_other.join(timeout=5.0)
        assert not thread_switch.is_alive()
        assert not thread_other.is_alive()

    def test_reset_still_dispatched_when_a_later_settle_step_raises(self, monkeypatch):
        """A batch that also changes mcp_tool_threads, whose own cache
        invalidation raises, puts cfg and config.toml back and still tears the
        provider singleton down: the earlier settle steps already ran against the
        new provider, so a missed reset would leave the running provider stale.
        The exception itself must still reach the caller.
        """
        from lilbee.app import settings as appset
        from lilbee.core import settings as persistent_settings
        from lilbee.core.config.enums import LlmProvider

        before = appset.cfg.llm_provider
        assert before != LlmProvider.REMOTE
        reset_calls: list[bool] = []
        monkeypatch.setattr("lilbee.app.services.reset_services", lambda: reset_calls.append(True))

        def _boom():
            raise RuntimeError("boom")

        monkeypatch.setattr("lilbee.server.app.reapply_thread_pool_ceiling", _boom)

        with pytest.raises(RuntimeError, match="boom"):
            appset.apply_settings_update(
                {"llm_provider": LlmProvider.REMOTE.value, "mcp_tool_threads": 4},
                caller=SettingCaller.HOST,
            )

        assert appset.cfg.llm_provider == before
        assert "llm_provider" not in persistent_settings.load(appset.cfg.data_root)
        assert reset_calls == [True]

    def test_double_failure_logs_the_reset_and_raises_the_original(self, caplog, monkeypatch):
        """Both the settle step and the deferred reset fail in the same call.

        The caller must see the settle step's exception, not the reset's:
        a bare ``finally`` would let the reset's failure replace it. The
        reset's own failure is logged instead of being silently discarded.
        """
        from lilbee.app import settings as appset
        from lilbee.core.config.enums import LlmProvider

        def _reset_boom():
            raise ValueError("reset failed")

        monkeypatch.setattr("lilbee.app.services.reset_services", _reset_boom)

        def _settle_boom():
            raise RuntimeError("settle failed")

        monkeypatch.setattr("lilbee.server.app.reapply_thread_pool_ceiling", _settle_boom)

        with (
            caplog.at_level("ERROR", logger="lilbee.app.settings"),
            pytest.raises(RuntimeError, match="settle failed"),
        ):
            appset.apply_settings_update(
                {"llm_provider": LlmProvider.REMOTE.value, "mcp_tool_threads": 4},
                caller=SettingCaller.HOST,
            )

        assert "Provider reset failed" in caplog.text


class TestLoad:
    def test_load_missing_file_returns_empty(self, tmp_path):
        assert settings.load(tmp_path) == {}

    def test_load_existing_file(self, tmp_path):
        (tmp_path / "config.toml").write_text('chat_model = "llama3"\n')
        assert settings.load(tmp_path) == {"chat_model": "llama3"}


class TestSave:
    def test_save_creates_file(self, tmp_path):
        settings.save(tmp_path, {"chat_model": "llama3"})
        assert (tmp_path / "config.toml").exists()
        assert 'chat_model = "llama3"' in (tmp_path / "config.toml").read_text()

    def test_scalars_keep_their_toml_types(self, tmp_path):
        """bb-s9xc: booleans and numbers must not be written as quoted strings."""
        settings.save(tmp_path, {"chat_compaction": True, "chat_n_ctx_target": 2560})

        written = (tmp_path / "config.toml").read_text()
        assert "chat_compaction = true" in written
        assert "chat_n_ctx_target = 2560" in written
        assert '"True"' not in written
        assert '"2560"' not in written

    def test_a_load_save_round_trip_does_not_stringify(self, tmp_path):
        """The drift path: load then save used to quote every value it had read."""
        (tmp_path / "config.toml").write_text("chat_compaction = true\nchat_n_ctx_target = 2560\n")

        settings.save(tmp_path, settings.load(tmp_path))

        assert settings.load(tmp_path) == {"chat_compaction": True, "chat_n_ctx_target": 2560}

    def test_save_creates_parent_dirs(self, tmp_path):
        nested = tmp_path / "nested" / "dir"
        settings.save(nested, {"key": "value"})
        assert (nested / "config.toml").exists()

    def test_save_load_roundtrip(self, tmp_path):
        settings.save(tmp_path, {"chat_model": "phi3", "top_k": "20"})
        result = settings.load(tmp_path)
        assert result == {"chat_model": "phi3", "top_k": "20"}


class TestSaveRefusesAReadOnlyFile:
    def test_a_read_only_config_toml_is_refused_and_left_as_it_was(self, tmp_path):
        path = tmp_path / "config.toml"
        path.write_text("top_k = 3\n", encoding="utf-8")
        path.chmod(0o444)
        try:
            with pytest.raises(OSError, match="is read-only") as caught:
                settings.save(tmp_path, {"top_k": 2})
        finally:
            path.chmod(0o644)

        assert str(path) in str(caught.value)
        assert path.read_text(encoding="utf-8") == "top_k = 3\n"
        assert [p.name for p in tmp_path.iterdir()] == ["config.toml"]


class TestUpdateValues:
    def test_update_values_creates_file(self, tmp_path):
        settings.update_values(tmp_path, {"chat_model": "mistral"})
        assert settings.load(tmp_path).get("chat_model") == "mistral"

    def test_update_values_preserves_existing(self, tmp_path):
        (tmp_path / "config.toml").write_text('existing = "keep"\n')
        settings.update_values(tmp_path, {"chat_model": "phi3"})
        result = settings.load(tmp_path)
        assert result == {"existing": "keep", "chat_model": "phi3"}

    def test_update_values_overwrites_key(self, tmp_path):
        settings.update_values(tmp_path, {"chat_model": "llama3"})
        settings.update_values(tmp_path, {"chat_model": "mistral"})
        assert settings.load(tmp_path).get("chat_model") == "mistral"


class TestMutateValue:
    def test_reads_persisted_value_inside_the_lock(self, tmp_path):
        settings.update_values(tmp_path, {"linked_roots": {"a": "/x"}})

        seen = {}

        def _fn(current):
            seen["current"] = current
            return {**(current or {}), "b": "/y"}, "done"

        result = settings.mutate_value(tmp_path, "linked_roots", _fn)
        assert seen["current"] == {"a": "/x"}  # the persisted value, not None
        assert result == "done"
        assert settings.load(tmp_path)["linked_roots"] == {"a": "/x", "b": "/y"}

    def test_passes_none_when_key_absent(self, tmp_path):
        captured = {}

        def _fn(current):
            captured["current"] = current
            return {"only": "/z"}, None

        settings.mutate_value(tmp_path, "linked_roots", _fn)
        assert captured["current"] is None
        assert settings.load(tmp_path)["linked_roots"] == {"only": "/z"}

    def test_preserves_sibling_keys(self, tmp_path):
        settings.update_values(tmp_path, {"chat_model": "keep-me"})
        settings.mutate_value(tmp_path, "linked_roots", lambda cur: ({"a": "/x"}, None))
        loaded = settings.load(tmp_path)
        assert loaded["chat_model"] == "keep-me"
        assert loaded["linked_roots"] == {"a": "/x"}

    def test_an_unchanged_value_can_be_left_unwritten(self, tmp_path):
        settings.update_values(tmp_path, {"linked_roots": {"a": "/x"}})
        (tmp_path / "config.toml").chmod(0o400)

        def _keep(current):
            return current, "kept"

        kept = settings.mutate_value(tmp_path, "linked_roots", _keep, skip_unchanged=True)
        assert kept == "kept"
        with pytest.raises(settings.ReadOnlyConfigError):
            settings.mutate_value(tmp_path, "linked_roots", _keep)


class TestDeleteValue:
    def test_delete_existing_key(self, tmp_path):
        settings.update_values(tmp_path, {"temperature": "0.5"})
        settings.delete_value(tmp_path, "temperature")
        assert settings.load(tmp_path).get("temperature") is None

    def test_delete_preserves_other_keys(self, tmp_path):
        settings.update_values(tmp_path, {"chat_model": "llama3"})
        settings.update_values(tmp_path, {"temperature": "0.5"})
        settings.delete_value(tmp_path, "temperature")
        assert settings.load(tmp_path).get("chat_model") == "llama3"

    def test_delete_missing_key_is_noop(self, tmp_path):
        settings.update_values(tmp_path, {"chat_model": "llama3"})
        settings.delete_value(tmp_path, "nonexistent")
        assert settings.load(tmp_path).get("chat_model") == "llama3"

    def test_delete_from_empty_file(self, tmp_path):
        settings.delete_value(tmp_path, "anything")
        assert settings.load(tmp_path) == {}


class TestTomlEscaping:
    def test_escape_double_quotes(self, tmp_path):
        settings.update_values(tmp_path, {"prompt": 'say "hello"'})
        assert settings.load(tmp_path).get("prompt") == 'say "hello"'

    def test_escape_backslashes(self, tmp_path):
        settings.update_values(tmp_path, {"path": r"C:\Users\test"})
        assert settings.load(tmp_path).get("path") == r"C:\Users\test"

    def test_escape_newlines(self, tmp_path):
        settings.update_values(tmp_path, {"msg": "line1\nline2"})
        assert settings.load(tmp_path).get("msg") == "line1\nline2"

    def test_escape_tab(self, tmp_path):
        settings.update_values(tmp_path, {"msg": "col1\tcol2"})
        assert settings.load(tmp_path).get("msg") == "col1\tcol2"

    def test_escape_mixed(self, tmp_path):
        val = 'He said "hello" at C:\\home\n'
        settings.update_values(tmp_path, {"mixed": val})
        assert settings.load(tmp_path).get("mixed") == val

    def test_escape_preserves_normal_values(self, tmp_path):
        settings.update_values(tmp_path, {"model": "qwen3:8b"})
        assert settings.load(tmp_path).get("model") == "qwen3:8b"

    def test_escape_empty_string(self, tmp_path):
        settings.update_values(tmp_path, {"key": ""})
        assert settings.load(tmp_path).get("key") == ""

    @pytest.mark.parametrize(
        ("label", "value"),
        [
            ("escape", "before\x1bafter"),
            ("nul", "before\x00after"),
            ("vertical_tab", "before\x0bafter"),
            ("bell", "before\x07after"),
            ("delete", "before\x7fafter"),
            ("every_c0", "".join(chr(c) for c in range(0x20))),
        ],
    )
    def test_control_characters_round_trip(self, tmp_path, label, value):
        """TOML forbids raw control characters; writing one used to break the whole file."""
        settings.update_values(tmp_path, {label: value})
        assert settings.load(tmp_path).get(label) == value

    def test_one_control_character_does_not_discard_the_rest_of_the_config(self, tmp_path):
        """A parse failure makes the reader drop every setting, not just the bad key."""
        settings.update_values(tmp_path, {"model": "qwen3:8b"})
        settings.update_values(tmp_path, {"reranker_prompt": "rank\x1bthese"})
        assert settings.load(tmp_path) == {"model": "qwen3:8b", "reranker_prompt": "rank\x1bthese"}

    @pytest.mark.parametrize(
        "value",
        ['say "hi"', r"C:\path", "a\nb", "a\tb", "normal", "", "a\x1bb", "a\x00b", "a\x7fb"],
    )
    def test_a_value_survives_the_round_trip_verbatim(self, tmp_path, value):
        """Escaping is only correct if the reader gives the string back unchanged."""
        settings.update_values(tmp_path, {"reranker_prompt": value})
        assert settings.load(tmp_path)["reranker_prompt"] == value

    def test_a_list_value_round_trips_as_a_list(self, tmp_path):
        """The hand-rolled emitter stringified anything non-scalar, so a list
        was persisted as the quoted repr "['a', 'b']" and read back as text."""
        settings.update_values(tmp_path, {"exclude": ["a", "b"]})
        assert settings.load(tmp_path)["exclude"] == ["a", "b"]

    def test_a_none_value_is_dropped_rather_than_written_as_text(self, tmp_path):
        """It used to land as the string "None", which then read back as a
        truthy setting rather than an absent one."""
        settings.update_values(tmp_path, {"model": "qwen3:8b"})
        settings.update_values(tmp_path, {"reranker_prompt": None})
        assert settings.load(tmp_path) == {"model": "qwen3:8b"}


class TestRerankerConfig:
    """Reranker mode + prompt config fields."""

    def test_reranker_type_defaults_auto(self):
        from lilbee.core.config import Config
        from lilbee.core.config.enums import RerankerType

        assert Config().reranker_type == RerankerType.AUTO

    def test_reranker_type_rejects_junk(self):
        import pydantic
        import pytest

        from lilbee.core.config import Config

        with pytest.raises(pydantic.ValidationError):
            Config(reranker_type="bogus")

    def test_reranker_prompt_defaults_empty(self):
        from lilbee.core.config import Config

        assert Config().reranker_prompt == ""

    def test_reranker_type_is_load_affecting(self):
        from lilbee.core.config.keys import LOAD_AFFECTING_KEYS

        assert "reranker_type" in LOAD_AFFECTING_KEYS

    def test_flash_attention_is_load_affecting(self):
        # flash_attention bakes into the llama-server argv, so it must reload the
        # engine and gate cross-process sharing (it feeds the engine pin signature).
        from lilbee.core.config.keys import LOAD_AFFECTING_KEYS

        assert "flash_attention" in LOAD_AFFECTING_KEYS

    def test_every_enum_typed_setting_carries_its_enums_values(self):
        """An enum-typed field cannot reach a client without its value set."""
        import enum
        from typing import get_args

        from lilbee.core.config import Config

        checked = 0
        for key, definition in SETTINGS_MAP.items():
            annotation = Config.model_fields[key].annotation
            for candidate in get_args(annotation) or (annotation,):
                if isinstance(candidate, type) and issubclass(candidate, enum.Enum):
                    assert definition.choices == tuple(str(m.value) for m in candidate), key
                    checked += 1
        assert checked >= 11

    def test_a_collection_field_gets_no_value_set(self):
        """A picker is only for a scalar, so a list field stays free text."""
        from lilbee.core.config.schema import field_value_set

        assert field_value_set("ignore_dirs") is None
        assert SETTINGS_MAP["ocr_language"].choices is None

    def test_reranker_fields_in_settings_map(self):

        assert "reranker_type" in SETTINGS_MAP
        assert "reranker_prompt" in SETTINGS_MAP
        assert SETTINGS_MAP["reranker_type"].choices == ("auto", "cross_encoder", "llm")

    def test_neighbor_expansion_in_settings_map(self):

        defn = SETTINGS_MAP["neighbor_expansion"]
        assert defn.writable is True
        assert defn.nullable is False
        assert defn.group == "Retrieval"
        assert builtin_value("neighbor_expansion") == 0

    def test_fusion_knobs_in_settings_map(self):
        """The four adaptive-fusion / structural-filter knobs (which gate the
        on-by-default fusion behavior) are on the settings surface with their
        shipped defaults, so a dropped or typo'd entry fails CI."""

        assert builtin_value("lexical_fusion_weight") == 1.0
        assert builtin_value("adaptive_fusion") is False
        assert builtin_value("adaptive_fusion_margin") == 0.15
        assert builtin_value("filter_structural_chunks") is False
        for key in (
            "lexical_fusion_weight",
            "adaptive_fusion",
            "adaptive_fusion_margin",
            "filter_structural_chunks",
        ):
            assert SETTINGS_MAP[key].writable is True, key
            assert SETTINGS_MAP[key].group == "Retrieval", key


class TestReplicaDefaults:
    """embed/vision replica counts default to 0 = auto (one per GPU at placement)."""

    def test_replicas_default_to_auto_zero(self):
        from lilbee.core.config import Config

        assert Config().embed_replicas == 0
        assert Config().vision_replicas == 0

    def test_replicas_accept_zero(self):
        from lilbee.core.config import Config

        assert Config(embed_replicas=0, vision_replicas=0).embed_replicas == 0

    def test_replicas_reject_negative(self):
        import pydantic
        import pytest

        from lilbee.core.config import Config

        with pytest.raises(pydantic.ValidationError):
            Config(embed_replicas=-1)


class TestTableExtractionSetting:
    """The table-extraction flag is writable, grouped with ingest, and reindex-marked."""

    def test_table_extraction_in_settings_map(self):
        from lilbee.app.settings_map import SETTINGS_MAP

        defn = SETTINGS_MAP["table_extraction"]
        assert defn.writable is True
        assert defn.nullable is False
        assert defn.type is bool
        assert defn.group == "Ingest"
        assert builtin_value("table_extraction") is False

    def test_table_extraction_requires_reindex(self):
        from lilbee.config_meta import REINDEX_FIELDS, WRITABLE_CONFIG_FIELDS

        assert "table_extraction" in WRITABLE_CONFIG_FIELDS
        assert "table_extraction" in REINDEX_FIELDS


class TestFigureCaptionsSetting:
    """The figure-captions flag is writable, off by default, grouped with ingest, reindex-marked."""

    def test_figure_captions_in_settings_map(self):
        from lilbee.app.settings_map import SETTINGS_MAP

        defn = SETTINGS_MAP["figure_captions"]
        assert defn.writable is True
        assert defn.nullable is False
        assert defn.type is bool
        assert defn.group == "Ingest"
        assert builtin_value("figure_captions") is False

    def test_figure_captions_requires_reindex(self):
        from lilbee.config_meta import REINDEX_FIELDS, WRITABLE_CONFIG_FIELDS

        assert "figure_captions" in WRITABLE_CONFIG_FIELDS
        assert "figure_captions" in REINDEX_FIELDS


class TestLayoutDetectionSetting:
    """The layout-detection flag is writable, grouped with ingest, and reindex-marked."""

    def test_layout_detection_in_settings_map(self):
        from lilbee.app.settings_map import SETTINGS_MAP

        defn = SETTINGS_MAP["layout_detection"]
        assert defn.writable is True
        assert defn.nullable is False
        assert defn.type is bool
        assert defn.group == "Ingest"
        assert builtin_value("layout_detection") is False

    def test_layout_detection_requires_reindex(self):
        from lilbee.config_meta import REINDEX_FIELDS, WRITABLE_CONFIG_FIELDS

        assert "layout_detection" in WRITABLE_CONFIG_FIELDS
        assert "layout_detection" in REINDEX_FIELDS


class TestTableModelSetting:
    """The table-model choice is writable, grouped with ingest, and reindex-marked."""

    def test_table_model_in_settings_map(self):
        from lilbee.app.settings_map import SETTINGS_MAP

        defn = SETTINGS_MAP["table_model"]
        assert defn.writable is True
        assert defn.nullable is False
        assert defn.type is str
        assert defn.group == "Ingest"
        assert defn.choices == (
            "disabled",
            "tatr",
            "slanet_auto",
            "slanet_plus",
            "slanet_wired",
            "slanet_wireless",
        )
        assert builtin_value("table_model") == "slanet_auto"

    def test_table_model_requires_reindex(self):
        from lilbee.config_meta import REINDEX_FIELDS, WRITABLE_CONFIG_FIELDS

        assert "table_model" in WRITABLE_CONFIG_FIELDS
        assert "table_model" in REINDEX_FIELDS

    def test_table_model_change_flags_no_reindex_while_layout_detection_is_off(self, monkeypatch):
        """xberg reads table_model only inside layout detection, so the change is inert."""
        from lilbee.app import settings as appset

        monkeypatch.setattr(appset.cfg, "layout_detection", False)
        monkeypatch.setattr(appset.persistent_settings, "update_values", lambda *_a, **_k: None)
        result = appset.apply_settings_update({"table_model": "tatr"}, caller=SettingCaller.HOST)
        assert result.updated == ["table_model"]
        assert result.reindex_required is False

    @pytest.mark.usefixtures("index_holds_chunks")
    def test_table_model_change_flags_a_reindex_once_layout_detection_is_on(self, monkeypatch):
        from lilbee.app import settings as appset

        monkeypatch.setattr(appset.persistent_settings, "update_values", lambda *_a, **_k: None)
        monkeypatch.setattr(appset.cfg, "layout_detection", True)
        assert (
            appset.apply_settings_update(
                {"table_model": "tatr"}, caller=SettingCaller.HOST
            ).reindex_required
            is True
        )
        monkeypatch.setattr(appset.cfg, "layout_detection", False)
        both = appset.apply_settings_update(
            {"table_model": "disabled", "layout_detection": True}, caller=SettingCaller.HOST
        )
        assert both.reindex_required is True


class TestPdfBackendSetting:
    """The PDF reader choice is writable, grouped with ingest, and reindex-marked."""

    def test_pdf_backend_in_settings_map(self):
        from lilbee.app.settings_map import SETTINGS_MAP

        defn = SETTINGS_MAP["pdf_backend"]
        assert defn.writable is True
        assert defn.nullable is False
        assert defn.group == "Ingest"
        assert defn.choices == ("native", "pdfium")
        assert builtin_value("pdf_backend") == "native"

    def test_pdf_backend_requires_reindex(self):
        from lilbee.config_meta import REINDEX_FIELDS, WRITABLE_CONFIG_FIELDS

        assert "pdf_backend" in WRITABLE_CONFIG_FIELDS
        assert "pdf_backend" in REINDEX_FIELDS

    def test_pdf_backend_is_an_ingest_profile_field(self):
        from lilbee.core.config.enums import ProfileScope
        from lilbee.core.config.resolve import PROFILE_FIELDS

        assert PROFILE_FIELDS["pdf_backend"] is ProfileScope.INGEST

    def test_the_pdf_backend_enum_has_the_two_readers(self):
        from lilbee.core.config.enums import PdfBackend

        assert [reader.value for reader in PdfBackend] == ["native", "pdfium"]
        assert PdfBackend.NATIVE == "native"
        assert PdfBackend.PDFIUM == "pdfium"

    @pytest.mark.usefixtures("index_holds_chunks")
    def test_pdf_backend_change_flags_a_reindex_when_the_index_holds_chunks(self, monkeypatch):
        from lilbee.app import settings as appset

        monkeypatch.setattr(appset.persistent_settings, "update_values", lambda *_a, **_k: None)
        result = appset.apply_settings_update({"pdf_backend": "pdfium"}, caller=SettingCaller.HOST)
        assert result.updated == ["pdf_backend"]
        assert result.reindex_required is True

    @pytest.mark.usefixtures("index_is_empty")
    def test_pdf_backend_change_flags_no_reindex_when_the_index_is_empty(self, monkeypatch):
        from lilbee.app import settings as appset

        monkeypatch.setattr(appset.persistent_settings, "update_values", lambda *_a, **_k: None)
        result = appset.apply_settings_update({"pdf_backend": "pdfium"}, caller=SettingCaller.HOST)
        assert result.updated == ["pdf_backend"]
        assert result.reindex_required is False

    def test_pdf_backend_rejects_an_unknown_reader_by_name(self):
        from lilbee.app import settings as appset

        with pytest.raises(ValueError, match="foxit"):
            appset.apply_settings_update({"pdf_backend": "foxit"}, caller=SettingCaller.HOST)


class TestSemanticChunkingSetting:
    """The semantic-chunking flag is writable, grouped with ingest, and reindex-marked."""

    def test_semantic_chunking_in_settings_map(self):
        from lilbee.app.settings_map import SETTINGS_MAP

        defn = SETTINGS_MAP["semantic_chunking"]
        assert defn.writable is True
        assert defn.nullable is False
        assert defn.type is bool
        assert defn.group == "Ingest"
        assert builtin_value("semantic_chunking") is False

    def test_semantic_chunking_requires_reindex(self):
        from lilbee.config_meta import REINDEX_FIELDS, WRITABLE_CONFIG_FIELDS

        assert "semantic_chunking" in WRITABLE_CONFIG_FIELDS
        assert "semantic_chunking" in REINDEX_FIELDS

    @pytest.mark.usefixtures("index_holds_chunks")
    def test_semantic_chunking_change_flags_a_reindex(self, monkeypatch):
        from lilbee.app import settings as appset

        monkeypatch.setattr(appset.persistent_settings, "update_values", lambda *_a, **_k: None)
        result = appset.apply_settings_update(
            {"semantic_chunking": True}, caller=SettingCaller.HOST
        )
        assert result.updated == ["semantic_chunking"]
        assert result.reindex_required is True


class TestTopicThresholdSetting:
    """The topic-threshold value is writable, grouped with ingest, reindex-marked, and
    inert while semantic chunking is off (xberg reads it only inside that chunker)."""

    def test_topic_threshold_in_settings_map(self):
        from lilbee.app.settings_map import SETTINGS_MAP

        defn = SETTINGS_MAP["topic_threshold"]
        assert defn.writable is True
        assert defn.nullable is False
        assert defn.type is float
        assert defn.group == "Ingest"
        assert builtin_value("topic_threshold") == 0.75

    def test_topic_threshold_requires_reindex(self):
        from lilbee.config_meta import REINDEX_FIELDS, WRITABLE_CONFIG_FIELDS

        assert "topic_threshold" in WRITABLE_CONFIG_FIELDS
        assert "topic_threshold" in REINDEX_FIELDS

    def test_topic_threshold_change_flags_no_reindex_while_semantic_chunking_is_off(
        self, monkeypatch
    ):
        from lilbee.app import settings as appset

        monkeypatch.setattr(appset.cfg, "semantic_chunking", False)
        monkeypatch.setattr(appset.persistent_settings, "update_values", lambda *_a, **_k: None)
        result = appset.apply_settings_update({"topic_threshold": 0.5}, caller=SettingCaller.HOST)
        assert result.updated == ["topic_threshold"]
        assert result.reindex_required is False

    @pytest.mark.usefixtures("index_holds_chunks")
    def test_topic_threshold_change_flags_a_reindex_once_semantic_chunking_is_on(self, monkeypatch):
        from lilbee.app import settings as appset

        monkeypatch.setattr(appset.persistent_settings, "update_values", lambda *_a, **_k: None)
        monkeypatch.setattr(appset.cfg, "semantic_chunking", True)
        assert (
            appset.apply_settings_update(
                {"topic_threshold": 0.5}, caller=SettingCaller.HOST
            ).reindex_required
            is True
        )
        monkeypatch.setattr(appset.cfg, "semantic_chunking", False)
        both = appset.apply_settings_update(
            {"topic_threshold": 0.6, "semantic_chunking": True}, caller=SettingCaller.HOST
        )
        assert both.reindex_required is True


class TestOcrPageSelectionSettings:
    """The PDF OCR page-selection settings are writable and survive a config.toml reload."""

    def test_settings_map_entries(self):
        assert SETTINGS_MAP["ocr_strategy"].choices == ("auto", "scanned_pages")
        assert SETTINGS_MAP["ocr_scan_confidence"].type is float
        assert SETTINGS_MAP["force_ocr_pages"].type is list
        for key in ("ocr_strategy", "ocr_scan_confidence", "force_ocr_pages"):
            assert SETTINGS_MAP[key].group == "OCR-Tuning"
            assert key in WRITABLE_CONFIG_FIELDS
        assert builtin_value("ocr_strategy") == "auto"
        assert builtin_value("ocr_scan_confidence") == 0.7
        assert builtin_value("force_ocr_pages") == []

    def test_update_persists_and_reloads(self, tmp_path, monkeypatch):
        from lilbee.app import settings as appset

        monkeypatch.delenv("LILBEE_SKIP_TOML_CONFIG", raising=False)
        monkeypatch.setattr(appset.cfg, "data_root", tmp_path)
        monkeypatch.setattr(appset.cfg, "force_ocr_pages", [])
        monkeypatch.setattr(appset.cfg, "ocr_strategy", "auto")
        monkeypatch.setattr(appset.cfg, "ocr_scan_confidence", 0.7)
        appset.apply_settings_update(
            {
                "force_ocr_pages": "3,1",
                "ocr_strategy": "scanned_pages",
                "ocr_scan_confidence": 0.5,
            },
            caller=SettingCaller.HOST,
        )
        assert appset.cfg.force_ocr_pages == [1, 3]
        assert settings.load(tmp_path)["force_ocr_pages"] == "1\n3"

        appset.cfg.force_ocr_pages = []
        appset.cfg.ocr_strategy = "auto"
        appset.cfg.ocr_scan_confidence = 0.7
        settings.overlay_persisted_settings(tmp_path)
        assert appset.cfg.force_ocr_pages == [1, 3]
        assert appset.cfg.ocr_strategy == "scanned_pages"
        assert appset.cfg.ocr_scan_confidence == 0.5

    def test_an_invalid_page_rolls_the_update_back(self, monkeypatch):
        from lilbee.app import settings as appset

        monkeypatch.setattr(appset.cfg, "force_ocr_pages", [2])
        monkeypatch.setattr(appset.persistent_settings, "update_values", lambda *_a, **_k: None)
        with pytest.raises(ValueError, match="page numbers start at 1"):
            appset.apply_settings_update({"force_ocr_pages": [0]}, caller=SettingCaller.HOST)
        assert appset.cfg.force_ocr_pages == [2]

    @pytest.mark.parametrize(
        ("key", "value"),
        [("ocr_language", 5), ("ocr_language", True), ("n_gpu_layers", [1])],
    )
    def test_a_non_string_value_is_refused_as_a_value_error(self, monkeypatch, key, value):
        """The CLI, HTTP and MCP writes catch ValueError; a TypeError would crash them."""
        from lilbee.app import settings as appset

        monkeypatch.setattr(appset.persistent_settings, "update_values", lambda *_a, **_k: None)
        with pytest.raises(ValueError, match=key):
            appset.apply_settings_update({key: value}, caller=SettingCaller.HOST)


class TestMemoryTuningSettingsMap:
    """The dynamic-ctx tuning knobs are surfaced in the TUI settings map."""

    def test_num_ctx_max_in_settings_map(self):

        defn = SETTINGS_MAP["num_ctx_max"]
        assert defn.writable is True
        assert defn.nullable is True  # None = use model training_ctx as ceiling
        assert defn.group == "Generation"
        assert builtin_value("num_ctx_max") is None

    def test_chat_n_ctx_target_in_settings_map(self):

        defn = SETTINGS_MAP["chat_n_ctx_target"]
        assert defn.writable is True
        assert defn.nullable is False
        assert defn.group == "Generation"
        with mock.patch(
            "lilbee.core.system._read_total_memory_bytes",
            return_value=8 * 1024**3,
        ):
            assert builtin_value("chat_n_ctx_target") == 8192

    def test_flash_attention_in_settings_map(self):

        defn = SETTINGS_MAP["flash_attention"]
        assert defn.writable is True
        assert defn.nullable is True  # tri-state: None=auto
        assert defn.type is bool
        assert builtin_value("flash_attention") is None

    def test_kv_cache_type_in_settings_map(self):
        from lilbee.core.config.enums import KvCacheType

        defn = SETTINGS_MAP["kv_cache_type"]
        assert defn.writable is True
        assert defn.choices == tuple(t.value for t in KvCacheType)

    def test_n_gpu_layers_in_settings_map(self):

        defn = SETTINGS_MAP["n_gpu_layers"]
        assert defn.writable is True
        assert defn.nullable is True  # None = auto/all
        assert builtin_value("n_gpu_layers") is None

    def test_vision_ocr_max_tokens_in_settings_map(self):

        defn = SETTINGS_MAP["vision_ocr_max_tokens"]
        assert defn.writable is True
        assert defn.nullable is False
        assert defn.type is int
        assert defn.group == "OCR-Tuning"
        assert builtin_value("vision_ocr_max_tokens") == 4096

    def test_vision_ocr_concurrency_in_settings_map(self):

        defn = SETTINGS_MAP["vision_ocr_concurrency"]
        assert defn.writable is True
        assert defn.nullable is False
        assert defn.type is int
        assert defn.group == "OCR-Tuning"
        assert builtin_value("vision_ocr_concurrency") == 4

    def test_crawl_render_mode_in_settings_map(self):
        from lilbee.core.config.enums import CrawlRenderMode

        defn = SETTINGS_MAP["crawl_render_mode"]
        assert defn.writable is True
        assert defn.nullable is False
        assert defn.choices == tuple(m.value for m in CrawlRenderMode)

    def test_crawl_render_mode_is_writable_for_programmatic_surfaces(self):

        # The TUI checkbox persists the choice via apply_settings_update, so the
        # field must be writable through the HTTP / MCP / programmatic contract.
        assert "crawl_render_mode" in WRITABLE_CONFIG_FIELDS

    def test_list_default_comes_from_its_factory(self):
        from lilbee.core.config.defaults import DEFAULT_CRAWL_EXCLUDE_PATTERNS

        assert builtin_value("crawl_exclude_patterns") == list(DEFAULT_CRAWL_EXCLUDE_PATTERNS)

    def test_removed_crawler_settings_are_not_offered(self):
        for name in ("crawl_browser_recycle_pages", "crawl_convert_workers"):
            assert name not in SETTINGS_MAP
            assert name not in WRITABLE_CONFIG_FIELDS

    def test_browser_launch_flags_persist_and_reload(self, tmp_path, monkeypatch):
        from lilbee.app import settings as appset

        monkeypatch.delenv("LILBEE_SKIP_TOML_CONFIG", raising=False)
        monkeypatch.setattr(appset.cfg, "data_root", tmp_path)
        monkeypatch.setattr(appset.cfg, "crawl_browser_extra_args", [])
        appset.apply_settings_update(
            {"crawl_browser_extra_args": ["--lang=fr", "--mute-audio"]}, caller=SettingCaller.HOST
        )
        assert settings.load(tmp_path)["crawl_browser_extra_args"] == "--lang=fr\n--mute-audio"

        appset.cfg.crawl_browser_extra_args = []
        settings.overlay_persisted_settings(tmp_path)
        assert appset.cfg.crawl_browser_extra_args == ["--lang=fr", "--mute-audio"]

    def test_a_flag_crawlberg_refuses_persists_and_reloads(self, tmp_path, monkeypatch):
        from lilbee.app import settings as appset

        monkeypatch.delenv("LILBEE_SKIP_TOML_CONFIG", raising=False)
        monkeypatch.setattr(appset.cfg, "data_root", tmp_path)
        monkeypatch.setattr(appset.cfg, "crawl_browser_extra_args", [])
        appset.apply_settings_update(
            {"crawl_browser_extra_args": ["--headless=new", "gpu"]}, caller=SettingCaller.HOST
        )
        assert settings.load(tmp_path)["crawl_browser_extra_args"] == "--headless=new\ngpu"

        appset.cfg.crawl_browser_extra_args = []
        settings.overlay_persisted_settings(tmp_path)
        assert appset.cfg.crawl_browser_extra_args == ["--headless=new", "gpu"]

    def test_the_user_agent_is_a_writable_crawl_setting_with_no_override_by_default(self):
        user_agent = SETTINGS_MAP["crawl_user_agent"]
        assert user_agent.writable is True
        assert user_agent.type is str
        assert user_agent.group is SettingGroup.CRAWLING
        assert "crawl_user_agent" in WRITABLE_CONFIG_FIELDS
        assert builtin_value("crawl_user_agent") == ""

    def test_robots_txt_is_a_writable_crawl_setting_honoured_by_default(self):
        robots = SETTINGS_MAP["crawl_respect_robots_txt"]
        assert robots.writable is True
        assert robots.type is bool
        assert robots.group is SettingGroup.CRAWLING
        assert "crawl_respect_robots_txt" in WRITABLE_CONFIG_FIELDS
        assert builtin_value("crawl_respect_robots_txt") is True

    def test_extra_wait_is_a_writable_crawl_setting_off_by_default(self):
        wait = SETTINGS_MAP["crawl_browser_extra_wait_ms"]
        assert wait.writable is True
        assert wait.type is int
        assert wait.group is SettingGroup.CRAWLING
        assert "crawl_browser_extra_wait_ms" in WRITABLE_CONFIG_FIELDS
        assert builtin_value("crawl_browser_extra_wait_ms") == 0

    def test_extra_wait_persists_and_reloads(self, tmp_path, monkeypatch):
        from lilbee.app import settings as appset

        monkeypatch.delenv("LILBEE_SKIP_TOML_CONFIG", raising=False)
        monkeypatch.setattr(appset.cfg, "data_root", tmp_path)
        monkeypatch.setattr(appset.cfg, "crawl_browser_extra_wait_ms", 1000)
        appset.apply_settings_update({"crawl_browser_extra_wait_ms": 0}, caller=SettingCaller.HOST)
        assert settings.load(tmp_path)["crawl_browser_extra_wait_ms"] == 0

        appset.cfg.crawl_browser_extra_wait_ms = 1000
        settings.overlay_persisted_settings(tmp_path)
        assert appset.cfg.crawl_browser_extra_wait_ms == 0

    def test_robots_txt_off_persists_and_reloads(self, tmp_path, monkeypatch):
        from lilbee.app import settings as appset

        monkeypatch.delenv("LILBEE_SKIP_TOML_CONFIG", raising=False)
        monkeypatch.setattr(appset.cfg, "data_root", tmp_path)
        monkeypatch.setattr(appset.cfg, "crawl_respect_robots_txt", True)
        appset.apply_settings_update({"crawl_respect_robots_txt": False}, caller=SettingCaller.HOST)
        assert settings.load(tmp_path)["crawl_respect_robots_txt"] is False

        appset.cfg.crawl_respect_robots_txt = True
        settings.overlay_persisted_settings(tmp_path)
        assert appset.cfg.crawl_respect_robots_txt is False

    def test_the_user_agent_persists_and_reloads(self, tmp_path, monkeypatch):
        from lilbee.app import settings as appset

        monkeypatch.delenv("LILBEE_SKIP_TOML_CONFIG", raising=False)
        monkeypatch.setattr(appset.cfg, "data_root", tmp_path)
        monkeypatch.setattr(appset.cfg, "crawl_user_agent", "")
        appset.apply_settings_update({"crawl_user_agent": "Probe/1.0"}, caller=SettingCaller.HOST)
        assert settings.load(tmp_path)["crawl_user_agent"] == "Probe/1.0"

        appset.cfg.crawl_user_agent = ""
        settings.overlay_persisted_settings(tmp_path)
        assert appset.cfg.crawl_user_agent == "Probe/1.0"

    def test_browser_launch_flags_are_a_writable_list_setting(self):
        extra = SETTINGS_MAP["crawl_browser_extra_args"]
        assert extra.writable is True
        assert extra.type is list
        assert extra.validate_regex is False
        assert "crawl_browser_extra_args" in WRITABLE_CONFIG_FIELDS
        assert builtin_value("crawl_browser_extra_args") == [
            "--disable-dev-shm-usage",
            "--disable-gpu",
        ]


class TestCrawlRenderModeConfig:
    def test_default_is_http(self, tmp_path, monkeypatch):
        from lilbee.core.config.enums import CrawlRenderMode
        from lilbee.core.config.model import Config

        monkeypatch.setenv("LILBEE_DATA", str(tmp_path))
        monkeypatch.delenv("LILBEE_CRAWL_RENDER_MODE", raising=False)
        assert Config().crawl_render_mode is CrawlRenderMode.HTTP

    def test_env_var_overrides_to_browser(self, monkeypatch):
        from lilbee.core.config.enums import CrawlRenderMode
        from lilbee.core.config.model import Config

        monkeypatch.setenv("LILBEE_CRAWL_RENDER_MODE", "browser")
        assert Config().crawl_render_mode is CrawlRenderMode.BROWSER

    def test_an_invalid_env_value_stops_the_load(self, monkeypatch):
        from lilbee.core.config import RefusedVariableError
        from lilbee.core.config.model import Config

        monkeypatch.setenv("LILBEE_CRAWL_RENDER_MODE", "bogus")
        with pytest.raises(
            RefusedVariableError,
            match=r"^LILBEE_CRAWL_RENDER_MODE = 'bogus' is not one of http, browser$",
        ):
            Config()


class TestOverlayPersistedSettings:
    @pytest.mark.parametrize("text", [None, ""], ids=["no-file", "empty-file"])
    def test_a_root_with_no_value_resolves_to_the_built_ins(self, tmp_path, monkeypatch, text):
        from lilbee.app.settings import get_setting
        from lilbee.core.config import cfg
        from lilbee.core.config.enums import SettingSource

        monkeypatch.setattr(cfg, "data_root", tmp_path)
        monkeypatch.setattr(cfg, "chunk_size", 900)
        monkeypatch.setattr(cfg, "top_k", 7)
        if text is not None:
            (tmp_path / "config.toml").write_text(text, encoding="utf-8")
        settings.overlay_persisted_settings(tmp_path)
        assert (cfg.chunk_size, cfg.top_k) == (512, 12)
        info = get_setting("chunk_size")
        assert (info.value, info.source) == (512, SettingSource.BUILT_IN)

    @pytest.mark.parametrize(
        "text", [None, "", "chunk_overlap = 11\n"], ids=["no-file", "empty-file", "partial-file"]
    )
    @pytest.mark.parametrize(
        "key", ["chat_model", "embedding_model", "vision_model", "reranker_model"]
    )
    def test_a_model_the_root_does_not_name_keeps_its_value(self, tmp_path, monkeypatch, key, text):
        from lilbee.core.config import cfg

        monkeypatch.setattr(cfg, key, "ollama/held:latest")
        if text is not None:
            (tmp_path / "config.toml").write_text(text, encoding="utf-8")
        settings.overlay_persisted_settings(tmp_path)
        assert getattr(cfg, key) == "ollama/held:latest"

    def test_a_model_the_root_names_wins_and_the_other_models_stay(self, tmp_path, monkeypatch):
        from lilbee.core.config import cfg

        monkeypatch.setattr(cfg, "chat_model", "ollama/held:latest")
        monkeypatch.setattr(cfg, "embedding_model", "ollama/held-embed:latest")
        (tmp_path / "config.toml").write_text(
            'chat_model = "ollama/own:latest"\n', encoding="utf-8"
        )
        settings.overlay_persisted_settings(tmp_path)
        assert cfg.chat_model == "ollama/own:latest"
        assert cfg.embedding_model == "ollama/held-embed:latest"

    def test_a_blank_chat_model_in_the_root_names_no_model(self, tmp_path, monkeypatch):
        from lilbee.core.config import cfg

        monkeypatch.setattr(cfg, "chat_model", "ollama/held:latest")
        (tmp_path / "config.toml").write_text('chat_model = ""\n', encoding="utf-8")
        settings.overlay_persisted_settings(tmp_path)
        assert cfg.chat_model == "ollama/held:latest"

    def test_a_model_variable_wins_on_a_root_without_a_file(self, tmp_path, monkeypatch):
        from lilbee.core.config import cfg

        monkeypatch.setenv("LILBEE_CHAT_MODEL", "ollama/from-env:latest")
        monkeypatch.setattr(cfg, "chat_model", "ollama/held:latest")
        settings.overlay_persisted_settings(tmp_path)
        assert cfg.chat_model == "ollama/from-env:latest"

    def test_a_reranker_the_root_names_wins_and_the_held_chat_model_stays(
        self, tmp_path, monkeypatch
    ):
        from lilbee.core.config import cfg

        monkeypatch.setattr(cfg, "reranker_model", "org/Held-Rerank-GGUF/held-Q4.gguf")
        monkeypatch.setattr(cfg, "chat_model", "ollama/held:latest")
        (tmp_path / "config.toml").write_text(
            'reranker_model = "org/Own-Rerank-GGUF/own-Q4.gguf"\n', encoding="utf-8"
        )
        settings.overlay_persisted_settings(tmp_path)
        assert cfg.reranker_model == "org/Own-Rerank-GGUF/own-Q4.gguf"
        assert cfg.chat_model == "ollama/held:latest"

    def test_an_env_var_wins_on_a_root_without_a_file(self, tmp_path, monkeypatch):
        from lilbee.core.config import cfg

        monkeypatch.setenv("LILBEE_TOP_K", "9")
        monkeypatch.setattr(cfg, "top_k", 7)
        settings.overlay_persisted_settings(tmp_path)
        assert cfg.top_k == 9

    def test_a_root_without_a_file_leaves_no_file_behind(self, tmp_path, monkeypatch):
        from lilbee.core.config import cfg

        monkeypatch.setattr(cfg, "chunk_size", 900)
        settings.overlay_persisted_settings(tmp_path)
        assert not (tmp_path / "config.toml").exists()

    def test_a_root_without_a_file_keeps_the_paths_the_caller_set(self, tmp_path, monkeypatch):
        from lilbee.core.config import cfg

        documents = tmp_path / "documents"
        monkeypatch.setattr(cfg, "documents_dir", documents)
        settings.overlay_persisted_settings(tmp_path)
        assert cfg.documents_dir == documents

    def test_the_skip_switch_keeps_values_on_a_root_without_a_file(self, tmp_path, monkeypatch):
        from lilbee.core.config import cfg

        monkeypatch.setenv("LILBEE_SKIP_TOML_CONFIG", "1")
        monkeypatch.setattr(cfg, "chunk_size", 900)
        settings.overlay_persisted_settings(tmp_path)
        assert cfg.chunk_size == 900

    def test_a_file_that_does_not_parse_changes_nothing(self, tmp_path, monkeypatch):
        from lilbee.core.config import cfg

        monkeypatch.setattr(cfg, "chunk_size", 900)
        (tmp_path / "config.toml").write_text("not = [valid", encoding="utf-8")
        settings.overlay_persisted_settings(tmp_path)
        assert cfg.chunk_size == 900

    def test_empty_string_value_is_skipped(self, tmp_path, monkeypatch):
        """Legacy persisted empty strings (None written as "") skip overlay
        instead of corrupting the in-memory config or spamming warnings."""
        from lilbee.core.config import cfg

        monkeypatch.delenv("LILBEE_SKIP_TOML_CONFIG", raising=False)
        original = cfg.chat_model
        try:
            (tmp_path / "config.toml").write_text('chat_model = ""\n')
            settings.overlay_persisted_settings(tmp_path)
            assert cfg.chat_model == original
        finally:
            cfg.chat_model = original

    def test_env_var_wins_over_config_toml(self, tmp_path, monkeypatch):
        """An explicit LILBEE_<FIELD> env var overrides config.toml, as documented."""
        from lilbee.core.config import cfg

        original = cfg.vision_replicas
        try:
            monkeypatch.delenv("LILBEE_SKIP_TOML_CONFIG", raising=False)
            cfg.vision_replicas = 4  # value as loaded from LILBEE_VISION_REPLICAS
            monkeypatch.setenv("LILBEE_VISION_REPLICAS", "4")
            (tmp_path / "config.toml").write_text("vision_replicas = 2\n")
            settings.overlay_persisted_settings(tmp_path)
            assert cfg.vision_replicas == 4
        finally:
            cfg.vision_replicas = original

    def test_empty_env_var_does_not_suppress_config_toml(self, tmp_path, monkeypatch):
        """An empty LILBEE_<FIELD> env var is treated as unset; config.toml wins."""
        from lilbee.core.config import cfg

        original = cfg.vision_replicas
        try:
            monkeypatch.delenv("LILBEE_SKIP_TOML_CONFIG", raising=False)
            monkeypatch.setenv("LILBEE_VISION_REPLICAS", "")
            cfg.vision_replicas = 1
            (tmp_path / "config.toml").write_text("vision_replicas = 3\n")
            settings.overlay_persisted_settings(tmp_path)
            assert cfg.vision_replicas == 3
        finally:
            cfg.vision_replicas = original

    def test_empty_vision_model_env_keeps_config_toml_from_restoring_it(
        self, tmp_path, monkeypatch
    ):
        """An empty LILBEE_VISION_MODEL clears the role; config.toml's other keys still apply."""
        from lilbee.core.config import cfg

        original_vision, original_top_k = cfg.vision_model, cfg.top_k
        try:
            monkeypatch.delenv("LILBEE_SKIP_TOML_CONFIG", raising=False)
            monkeypatch.setenv("LILBEE_VISION_MODEL", "")
            cfg.vision_model = ""
            cfg.top_k = 5
            (tmp_path / "config.toml").write_text(
                'vision_model = "org/Test-Vision-GGUF/test-vision-Q4_K_M.gguf"\ntop_k = 9\n',
                encoding="utf-8",
            )
            settings.overlay_persisted_settings(tmp_path)
            assert cfg.vision_model == ""
            assert cfg.top_k == 9
            assert resolve("vision_model", read_layers(tmp_path)).source is SettingSource.ENV
            assert resolve("top_k", read_layers(tmp_path)).source is SettingSource.USER
        finally:
            cfg.vision_model, cfg.top_k = original_vision, original_top_k

    def test_empty_persisted_vision_model_clears_the_ambient_one(self, tmp_path, monkeypatch):
        """A vision_model cleared into config.toml stays cleared; an empty chunk_size is unset."""
        from lilbee.core.config import cfg

        originals = cfg.vision_model, cfg.chunk_size, cfg.top_k
        try:
            monkeypatch.delenv("LILBEE_SKIP_TOML_CONFIG", raising=False)
            monkeypatch.delenv("LILBEE_VISION_MODEL", raising=False)
            monkeypatch.delenv("LILBEE_CHUNK_SIZE", raising=False)
            cfg.vision_model = "org/Ambient-Vision-GGUF/ambient-Q4_K_M.gguf"
            (tmp_path / "config.toml").write_text(
                'vision_model = ""\nchunk_size = ""\ntop_k = 9\n'
                "[profile.values]\nchunk_size = 900\n",
                encoding="utf-8",
            )
            settings.overlay_persisted_settings(tmp_path)
            assert cfg.vision_model == ""
            assert cfg.chunk_size == 900
            assert cfg.top_k == 9
            assert resolve("vision_model", read_layers(tmp_path)).source is SettingSource.USER
        finally:
            cfg.vision_model, cfg.chunk_size, cfg.top_k = originals

    def test_config_toml_applies_when_env_absent(self, tmp_path, monkeypatch):
        """Without the env var, config.toml is still overlaid onto cfg."""
        from lilbee.core.config import cfg

        original = cfg.vision_replicas
        try:
            monkeypatch.delenv("LILBEE_SKIP_TOML_CONFIG", raising=False)
            monkeypatch.delenv("LILBEE_VISION_REPLICAS", raising=False)
            cfg.vision_replicas = 1
            (tmp_path / "config.toml").write_text("vision_replicas = 3\n")
            settings.overlay_persisted_settings(tmp_path)
            assert cfg.vision_replicas == 3
        finally:
            cfg.vision_replicas = original

    def test_skip_toml_config_makes_overlay_noop(self, tmp_path, monkeypatch):
        """LILBEE_SKIP_TOML_CONFIG=1 disables the overlay path too, so the escape
        hatch is honored consistently with the pydantic-settings source (the CLI
        and MCP overlay must not re-read config.toml behind the skip flag)."""
        from lilbee.core.config import cfg

        original = cfg.vision_replicas
        try:
            monkeypatch.setenv("LILBEE_SKIP_TOML_CONFIG", "1")
            cfg.vision_replicas = 1
            (tmp_path / "config.toml").write_text("vision_replicas = 3\n")
            settings.overlay_persisted_settings(tmp_path)
            assert cfg.vision_replicas == 1  # config.toml ignored while skipping
        finally:
            cfg.vision_replicas = original

    def test_a_refused_value_in_another_root_names_the_root_and_keeps_the_first_value(
        self, tmp_path, monkeypatch, caplog
    ):
        """The losing field: the other root's valid vision_replicas is set."""
        from lilbee.core.config import cfg
        from lilbee.core.config.model import _build_cfg

        first, other = tmp_path / "first", tmp_path / "other"
        first.mkdir()
        other.mkdir()
        monkeypatch.delenv("LILBEE_SKIP_TOML_CONFIG", raising=False)
        monkeypatch.setenv("LILBEE_DATA", str(first))
        monkeypatch.delenv("LILBEE_TOP_K", raising=False)
        monkeypatch.delenv("LILBEE_VISION_REPLICAS", raising=False)
        (first / "config.toml").write_text("top_k = 7\nvision_replicas = 1\n", encoding="utf-8")
        (other / "config.toml").write_text(
            'top_k = "many"\nvision_replicas = 3\n', encoding="utf-8"
        )
        loaded, at_load = _build_cfg()
        monkeypatch.setattr(cfg, "vision_replicas", loaded.vision_replicas)
        monkeypatch.setattr(cfg, "top_k", loaded.top_k)
        with caplog.at_level("WARNING"):
            settings.overlay_persisted_settings(other)
            settings.overlay_persisted_settings(other)
        assert at_load == ()
        assert (cfg.vision_replicas, cfg.top_k) == (3, 7)
        assert [record.getMessage() for record in caplog.records] == [
            f"{other / 'config.toml'}: top_k = 'many' is not a whole number; top_k keeps its value"
        ]

    @staticmethod
    def _load_from(tmp_path, monkeypatch, stored):
        """Build cfg's twin from *stored* in tmp_path and record it as the load."""
        from lilbee.core.config import model

        monkeypatch.delenv("LILBEE_SKIP_TOML_CONFIG", raising=False)
        monkeypatch.delenv("LILBEE_VISION_REPLICAS", raising=False)
        monkeypatch.delenv("LILBEE_TOP_K", raising=False)
        monkeypatch.setenv("LILBEE_DATA", str(tmp_path))
        path = tmp_path / "config.toml"
        path.write_text(stored, encoding="utf-8")
        loaded, at_load = model._build_cfg()
        monkeypatch.setattr(model, "loaded_config_file", model._config_file())
        monkeypatch.setattr(model, "load_warnings", at_load)
        return path, loaded, at_load

    @pytest.mark.parametrize("stored", ['top_k = "many"\nvision_replicas = 3\n', "top_k = = 9\n"])
    def test_the_file_cfg_was_built_from_is_not_reported_again(
        self, tmp_path, monkeypatch, caplog, stored
    ):
        """The twin of the two tests beside it, which overlay a file the load did not read."""
        from lilbee.core.config import cfg

        monkeypatch.setattr(cfg, "vision_replicas", 1)
        with caplog.at_level("WARNING"):
            _path, _loaded, at_load = self._load_from(tmp_path, monkeypatch, stored)
            reported = len(caplog.records)
            settings.overlay_persisted_settings(tmp_path)
        assert (len(at_load), reported) == (1, 1)
        assert len(caplog.records) == reported
        assert cfg.vision_replicas == (3 if "vision_replicas" in stored else 1)

    @pytest.mark.parametrize(
        ("after_start", "line"),
        [
            ('top_k = "many"\nchunk_size = "big"\n', "top_k = 'many' is not a whole number"),
            ('top_k = 7\nchunk_size = "huge"\n', "chunk_size = 'huge' is not a whole number"),
        ],
    )
    def test_a_value_that_goes_bad_after_the_load_is_reported_once(
        self, tmp_path, monkeypatch, caplog, after_start, line
    ):
        """The losing field: chunk_size = "big" was reported by the load and is not repeated."""
        from lilbee.core.config import cfg

        path, loaded, at_load = self._load_from(
            tmp_path, monkeypatch, 'top_k = 7\nchunk_size = "big"\n'
        )
        monkeypatch.setattr(cfg, "top_k", loaded.top_k)
        path.write_text(after_start, encoding="utf-8")
        caplog.clear()
        with caplog.at_level("WARNING"):
            settings.overlay_persisted_settings(tmp_path)
            settings.overlay_persisted_settings(tmp_path)
        assert at_load == (
            "config.toml: chunk_size = 'big' is not a whole number; chunk_size uses its default",
        )
        key = line.split(" ")[0]
        assert [record.getMessage() for record in caplog.records] == [
            f"{path}: {line}; {key} keeps its value"
        ]
        assert cfg.top_k == 7

    def test_another_root_with_the_same_bad_line_is_reported_under_its_own_path(
        self, tmp_path, monkeypatch, caplog
    ):
        """The load's report covers its own file; another root's identical line is its own news."""
        from lilbee.core.config import cfg

        _path, loaded, at_load = self._load_from(tmp_path, monkeypatch, 'chunk_size = "big"\n')
        other = tmp_path / "other"
        other.mkdir()
        (other / "config.toml").write_text('chunk_size = "big"\ntop_k = 3\n', encoding="utf-8")
        monkeypatch.setattr(cfg, "top_k", loaded.top_k)
        caplog.clear()
        with caplog.at_level("WARNING"):
            settings.overlay_persisted_settings(other)
        assert len(at_load) == 1
        assert [record.getMessage() for record in caplog.records] == [
            f"{other / 'config.toml'}: chunk_size = 'big' is not a whole number;"
            " chunk_size keeps its value"
        ]
        assert cfg.top_k == 3

    def test_a_file_that_stops_being_toml_after_the_load_is_reported(
        self, tmp_path, monkeypatch, caplog
    ):
        path, _loaded, at_load = self._load_from(tmp_path, monkeypatch, "top_k = 7\n")
        path.write_text("top_k = = 9\n", encoding="utf-8")
        caplog.clear()
        with caplog.at_level("WARNING"):
            settings.overlay_persisted_settings(tmp_path)
        assert at_load == ()
        assert [record.getMessage() for record in caplog.records] == [
            f"Failed to read {path}, ignoring"
        ]

    @pytest.mark.parametrize(
        ("bad", "line"),
        [
            (
                'top_k = "many"\n',
                "{path}: top_k = 'many' is not a whole number; top_k keeps its value",
            ),
            ("top_k = = 9\n", "Failed to read {path}, ignoring"),
        ],
        ids=["refused-value", "unreadable"],
    )
    def test_a_bad_file_that_returns_after_a_repair_is_reported_again(
        self, tmp_path, monkeypatch, caplog, bad, line
    ):
        """The losing half: two overlays of one state of the file report it once."""
        from lilbee.core.config import cfg

        monkeypatch.delenv("LILBEE_SKIP_TOML_CONFIG", raising=False)
        monkeypatch.delenv("LILBEE_TOP_K", raising=False)
        monkeypatch.setattr(cfg, "top_k", 4)
        path = tmp_path / "config.toml"

        def _write(text: str, mtime_ns: int) -> None:
            path.write_text(text, encoding="utf-8")
            os.utime(path, ns=(mtime_ns, mtime_ns))

        with caplog.at_level("WARNING"):
            _write(bad, 1_000_000_000)
            settings.overlay_persisted_settings(tmp_path)
            settings.overlay_persisted_settings(tmp_path)
            _write("top_k = 9\n", 2_000_000_000)
            settings.overlay_persisted_settings(tmp_path)
            _write(bad, 3_000_000_000)
            settings.overlay_persisted_settings(tmp_path)
            settings.overlay_persisted_settings(tmp_path)

        reported = line.format(path=path)
        assert [record.getMessage() for record in caplog.records] == [reported, reported]
        assert cfg.top_k == 9

    def test_a_rewrite_in_the_same_clock_tick_with_another_size_is_reported_again(
        self, tmp_path, monkeypatch, caplog
    ):
        """The size half of the state: the write time alone does not tell these two files apart."""
        from lilbee.core.config import cfg

        monkeypatch.delenv("LILBEE_SKIP_TOML_CONFIG", raising=False)
        monkeypatch.delenv("LILBEE_TOP_K", raising=False)
        monkeypatch.setattr(cfg, "top_k", 4)
        path = tmp_path / "config.toml"

        with caplog.at_level("WARNING"):
            for text in ('top_k = "many"\n', 'top_k = "many"\nchunk_size = 333\n'):
                path.write_text(text, encoding="utf-8")
                os.utime(path, ns=(1_000_000_000, 1_000_000_000))
                settings.overlay_persisted_settings(tmp_path)

        refused = f"{path}: top_k = 'many' is not a whole number; top_k keeps its value"
        assert [record.getMessage() for record in caplog.records] == [refused, refused]
        assert cfg.chunk_size == 333

    def test_the_load_reports_once_though_the_file_is_written_between_two_loads(
        self, tmp_path, monkeypatch, caplog
    ):
        """A child process loads after its parent wrote the file, and repeats nothing."""
        from lilbee.core.config import model

        with caplog.at_level("WARNING"):
            path, _loaded, at_load = self._load_from(tmp_path, monkeypatch, 'top_k = "many"\n')
            os.utime(path, ns=(3_000_000_000, 3_000_000_000))
            _again, at_second_load = model._build_cfg()
        assert at_second_load == at_load
        assert [record.getMessage() for record in caplog.records] == list(at_load)
        assert len(at_load) == 1

    def test_a_file_that_is_not_toml_changes_nothing_and_warns(self, tmp_path, monkeypatch, caplog):
        from lilbee.core.config import cfg

        monkeypatch.delenv("LILBEE_SKIP_TOML_CONFIG", raising=False)
        monkeypatch.setattr(cfg, "top_k", 4)
        path = tmp_path / "config.toml"
        path.write_text("top_k = = 9\n", encoding="utf-8")
        with caplog.at_level("WARNING"):
            settings.overlay_persisted_settings(tmp_path)
        assert cfg.top_k == 4
        assert [record.getMessage() for record in caplog.records] == [
            f"Failed to read {path}, ignoring"
        ]

    def test_a_root_without_config_toml_warns_about_nothing(self, tmp_path, monkeypatch, caplog):
        """The twin: the same call with a file in the root takes the file's value."""
        from lilbee.core.config import cfg

        monkeypatch.delenv("LILBEE_SKIP_TOML_CONFIG", raising=False)
        monkeypatch.delenv("LILBEE_TOP_K", raising=False)
        monkeypatch.setattr(cfg, "top_k", 4)
        with caplog.at_level("WARNING"):
            settings.overlay_persisted_settings(tmp_path)
        assert cfg.top_k == 12
        assert caplog.records == []
        (tmp_path / "config.toml").write_text("top_k = 9\n", encoding="utf-8")
        settings.overlay_persisted_settings(tmp_path)
        assert cfg.top_k == 9


def test_the_model_roles_that_can_be_off_are_the_clearable_ones():
    from lilbee.config_meta import MODEL_ROLE_FIELDS
    from lilbee.core.config.model import CLEARABLE_MODEL_FIELDS

    nullable_roles = {key for key in MODEL_ROLE_FIELDS if SETTINGS_MAP[key].nullable}
    assert nullable_roles == CLEARABLE_MODEL_FIELDS == {"vision_model", "reranker_model"}


class TestAutoSyncConfig:
    def test_auto_sync_defaults_true(self):
        from lilbee.core.config import Config

        assert Config().auto_sync is True

    def test_auto_sync_is_writable(self):

        assert "auto_sync" in WRITABLE_CONFIG_FIELDS

    def test_auto_sync_in_settings_map(self):

        assert "auto_sync" in SETTINGS_MAP


class TestListSettingRegexMarker:
    def test_only_regex_list_validates_as_regex(self):

        assert SETTINGS_MAP["crawl_exclude_patterns"].validate_regex is True
        # A list of plain values must not be regex-validated.
        assert SETTINGS_MAP["ocr_language"].validate_regex is False


class TestUtf8RoundTrip:
    """save() writes UTF-8 and load() reads it back correctly (finding #2)."""

    def test_non_ascii_value_round_trips(self, tmp_path) -> None:
        settings.save(tmp_path, {"model": "qwen3-中文"})
        result = settings.load(tmp_path)
        assert result == {"model": "qwen3-中文"}

    def test_file_is_utf8_encoded(self, tmp_path) -> None:
        settings.save(tmp_path, {"key": "éàü"})
        raw = (tmp_path / "config.toml").read_bytes()
        decoded = raw.decode("utf-8")
        assert "key" in decoded

    def test_overwriting_an_existing_file_round_trips_unicode(self, tmp_path) -> None:
        """The atomic replace must not lose the UTF-8 encoding on a rewrite."""
        settings.save(tmp_path, {"key": "value"})
        settings.save(tmp_path, {"key": "value", "unicode": "é"})
        result = settings.load(tmp_path)
        assert result["unicode"] == "é"


class TestTitleSearchSettings:
    """The title-arm knobs are exposed on every settings surface."""

    def test_title_search_in_settings_map(self):

        defn = SETTINGS_MAP["title_search"]
        assert defn.writable is True
        assert defn.type is bool
        assert defn.group == "Retrieval"
        assert builtin_value("title_search") is False

    def test_title_search_weight_in_settings_map(self):

        defn = SETTINGS_MAP["title_search_weight"]
        assert defn.writable is True
        assert defn.type is float
        assert defn.group == "Retrieval"
        assert builtin_value("title_search_weight") == 0.5

    def test_title_search_fields_are_writable_for_programmatic_surfaces(self):

        assert "title_search" in WRITABLE_CONFIG_FIELDS
        assert "title_search_weight" in WRITABLE_CONFIG_FIELDS


class TestConcurrentConfigWrites:
    """A server, a CLI run, and an MCP process share one data root."""

    def test_a_second_process_does_not_drop_the_first_processes_key(self, tmp_path):
        """Cross-process read-modify-write must serialize, not interleave.

        A threading.Lock only covers one interpreter, so two processes could
        both load the same snapshot and each save it back without the other's
        key. This drives real subprocesses, which a thread test cannot.
        """
        import subprocess
        import sys
        import textwrap

        # Each process holds the read-modify-write open for a beat. Under the
        # lock they queue up and every key survives; without it they all load
        # the same snapshot and the last writer wins.
        script = textwrap.dedent(
            f"""
            import sys, time
            from pathlib import Path
            from lilbee.core import settings

            real_save = settings.save
            def slow_save(root, values):
                time.sleep(0.3)
                real_save(root, values)
            settings.save = slow_save

            settings.update_values(Path({str(tmp_path)!r}), {{sys.argv[1]: sys.argv[1]}})
            """
        )
        procs = [subprocess.Popen([sys.executable, "-c", script, f"key{i}"]) for i in range(4)]
        for proc in procs:
            assert proc.wait(timeout=120) == 0

        result = settings.load(tmp_path)
        assert sorted(result) == [f"key{i}" for i in range(4)]

    @staticmethod
    def _writes():
        return {
            "delete_value": lambda root: settings.delete_value(root, "keep"),
            "update_values": lambda root: settings.update_values(root, {"key": "new"}),
            "delete_values": lambda root: settings.delete_values(root, ["keep"]),
            "mutate_value": lambda root: settings.mutate_value(
                root, "key", lambda _old: ("new", None)
            ),
        }

    @pytest.mark.parametrize(
        "write", ["delete_value", "update_values", "delete_values", "mutate_value"]
    )
    def test_a_write_that_cannot_take_the_lock_fails_and_changes_nothing(
        self, tmp_path, monkeypatch, write
    ):
        from filelock import FileLock

        from lilbee.core import settings as settings_mod
        from lilbee.core.security import FileLockUnavailableError

        settings.save(tmp_path, {"keep": "me", "key": "old"})
        before = (tmp_path / "config.toml").read_bytes()
        monkeypatch.setattr(settings_mod, "_CONFIG_LOCK_TIMEOUT_S", 0.01)
        held = FileLock(str(tmp_path / "config.toml") + ".lock")
        held.acquire()
        try:
            with pytest.raises(FileLockUnavailableError, match=r"held the lock on config\.toml"):
                self._writes()[write](tmp_path)
        finally:
            held.release()
        assert (tmp_path / "config.toml").read_bytes() == before

    def test_mutate_value_does_not_call_its_function_without_the_lock(self, tmp_path, monkeypatch):
        from filelock import FileLock

        from lilbee.core import settings as settings_mod
        from lilbee.core.security import FileLockUnavailableError

        monkeypatch.setattr(settings_mod, "_CONFIG_LOCK_TIMEOUT_S", 0.01)
        calls = []
        held = FileLock(str(tmp_path / "config.toml") + ".lock")
        held.acquire()
        try:
            with pytest.raises(FileLockUnavailableError):
                settings.mutate_value(tmp_path, "key", lambda old: calls.append(old) or (1, 1))
        finally:
            held.release()
        assert calls == []

    def test_a_lock_the_system_refuses_fails_and_changes_nothing(self, tmp_path, monkeypatch):
        import errno

        import filelock

        from lilbee.core.security import FileLockUnavailableError

        settings.save(tmp_path, {"key": "old"})
        before = (tmp_path / "config.toml").read_bytes()

        def refuse(self, *_args, **_kwargs):
            raise OSError(errno.ENOTSUP, "Operation not supported")

        monkeypatch.setattr(filelock.FileLock, "acquire", refuse)
        with pytest.raises(FileLockUnavailableError, match="cannot be taken"):
            settings.update_values(tmp_path, {"key": "new"})
        assert (tmp_path / "config.toml").read_bytes() == before

    @posix_only
    def test_a_filesystem_without_flock_refuses_the_write(self, tmp_path, monkeypatch):
        import errno
        import fcntl

        from lilbee.core.security import FileLockUnavailableError

        settings.save(tmp_path, {"key": "old"})
        before = (tmp_path / "config.toml").read_bytes()

        def no_locks(_fd, _op):
            raise OSError(errno.ENOLCK, "No locks available")

        monkeypatch.setattr(fcntl, "flock", no_locks)
        with pytest.raises(FileLockUnavailableError, match="No locks available"):
            settings.update_values(tmp_path, {"key": "new"})
        assert (tmp_path / "config.toml").read_bytes() == before

    @pytest.mark.parametrize("lock_file_exists", [False, True])
    @posix_only
    def test_a_refused_chmod_on_the_lock_file_still_writes_under_the_lock(
        self, tmp_path, monkeypatch, caplog, lock_file_exists
    ):
        import errno
        import fcntl
        import pathlib

        lock_path = tmp_path / "config.toml.lock"
        if lock_file_exists:
            lock_path.write_text("", encoding="utf-8")
            lock_path.chmod(0o644)
        settings.save(tmp_path, {"key": "old"})
        flocks = []
        real_flock = fcntl.flock

        def recording_flock(fd, op):
            flocks.append(op)
            return real_flock(fd, op)

        def refuse_chmod(*_args, **_kwargs):
            raise OSError(errno.ENOTSUP, "Operation not supported")

        monkeypatch.setattr(os, "fchmod", refuse_chmod)
        monkeypatch.setattr(pathlib.Path, "chmod", refuse_chmod)
        monkeypatch.setattr(fcntl, "flock", recording_flock)
        with caplog.at_level("WARNING"):
            settings.update_values(tmp_path, {"key": "new"})
        assert settings.load(tmp_path).get("key") == "new"
        assert fcntl.LOCK_EX in [op & ~fcntl.LOCK_NB for op in flocks]

    def test_the_write_goes_ahead_once_the_holder_lets_go(self, tmp_path, monkeypatch):
        from filelock import FileLock

        from lilbee.core import settings as settings_mod
        from lilbee.core.security import FileLockUnavailableError

        monkeypatch.setattr(settings_mod, "_CONFIG_LOCK_TIMEOUT_S", 0.01)
        held = FileLock(str(tmp_path / "config.toml") + ".lock")
        held.acquire()
        with pytest.raises(FileLockUnavailableError):
            settings.update_values(tmp_path, {"key": "value"})
        held.release()
        settings.update_values(tmp_path, {"key": "value"})
        assert settings.load(tmp_path).get("key") == "value"

    def test_reading_the_registry_still_proceeds_when_the_lock_is_busy(
        self, tmp_path, monkeypatch, caplog
    ):
        """A reader sees a whole file because writers replace it atomically."""
        from filelock import FileLock

        from lilbee.core import settings as settings_mod
        from lilbee.core.config import Config

        monkeypatch.delenv("LILBEE_SKIP_TOML_CONFIG", raising=False)
        settings.save(tmp_path, {"linked_roots": {"notes": "/n"}})
        monkeypatch.setattr(settings_mod, "_CONFIG_LOCK_TIMEOUT_S", 0.01)
        held = FileLock(str(tmp_path / "config.toml") + ".lock")
        held.acquire()
        config = Config(data_root=tmp_path)
        try:
            with caplog.at_level("WARNING"):
                settings.overlay_persisted_roots(config)
        finally:
            held.release()
        assert config.linked_roots == {"notes": "/n"}
        assert "proceeding without it" in caplog.text


_HOLD_LOCK = (
    "import sys\n"
    "from filelock import FileLock\n"
    "lock = FileLock(sys.argv[1])\n"
    "lock.acquire()\n"
    "print('held', flush=True)\n"
    "sys.stdin.read()\n"
)
_READ_BOUND_S = 5.0


@contextmanager
def _lock_held_by_another_process(data_root, monkeypatch):
    """Hold config.toml's lock in a second process; a reader waits 0.2 s for it."""
    from lilbee.core import settings as settings_mod

    monkeypatch.setattr(settings_mod, "_CONFIG_LOCK_TIMEOUT_S", 0.2)
    lock_path = str(data_root / "config.toml") + ".lock"
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLD_LOCK, lock_path],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    assert holder.stdin is not None
    assert holder.stdout is not None
    try:
        assert holder.stdout.readline() == "held\n"
        yield
    finally:
        holder.stdin.close()
        holder.stdout.close()
        holder.wait(timeout=10)


def _read_in_a_worker(read):
    """Run *read* in a thread; return ``(finished within the bound, outcome, seconds)``.

    A read that waits for the lock for good leaves its thread blocked until the holder
    exits, so the test still ends and the thread does not outlive it.
    """
    outcome: dict[str, object] = {}

    def run():
        try:
            outcome["value"] = read()
        except Exception as exc:
            outcome["raised"] = exc

    worker = threading.Thread(target=run, daemon=True)
    start = time.monotonic()
    worker.start()
    worker.join(_READ_BOUND_S)
    return not worker.is_alive(), outcome, time.monotonic() - start


class TestAReadProceedsWhileAnotherProcessHoldsTheLock:
    """A busy writer never blocks or fails a read; the read logs one warning."""

    def test_the_persisted_settings_read_returns_the_file(self, tmp_path, monkeypatch, caplog):
        monkeypatch.delenv("LILBEE_SKIP_TOML_CONFIG", raising=False)
        settings.save(tmp_path, {"top_k": 7})
        with (
            _lock_held_by_another_process(tmp_path, monkeypatch),
            caplog.at_level("WARNING"),
        ):
            finished, outcome, seconds = _read_in_a_worker(
                lambda: settings.read_persisted(tmp_path)
            )
        assert finished, f"the read still waited for the lock after {_READ_BOUND_S} s"
        assert "raised" not in outcome, outcome
        stamp, values = outcome["value"]
        assert stamp is not None
        assert values is not None
        assert values["top_k"] == 7
        assert seconds < _READ_BOUND_S
        warnings = [r for r in caplog.records if "proceeding without it" in r.getMessage()]
        assert len(warnings) == 1
        assert "config.toml" in warnings[0].getMessage()

    def test_the_source_registry_read_returns_the_file(self, tmp_path, monkeypatch, caplog):
        from lilbee.core.config import Config

        monkeypatch.delenv("LILBEE_SKIP_TOML_CONFIG", raising=False)
        settings.save(tmp_path, {"linked_roots": {"notes": "/n"}})
        config = Config(data_root=tmp_path)
        with (
            _lock_held_by_another_process(tmp_path, monkeypatch),
            caplog.at_level("WARNING"),
        ):
            finished, outcome, _seconds = _read_in_a_worker(
                lambda: settings.overlay_persisted_roots(config)
            )
        assert finished, f"the read still waited for the lock after {_READ_BOUND_S} s"
        assert "raised" not in outcome, outcome
        assert config.linked_roots == {"notes": "/n"}
        warnings = [r for r in caplog.records if "proceeding without it" in r.getMessage()]
        assert len(warnings) == 1

    @pytest.mark.parametrize("reader", ["read_persisted", "overlay_persisted_roots"])
    def test_the_default_wait_for_the_lock_is_finite(self, tmp_path, monkeypatch, reader):
        """A reader waits for a busy lock, then goes ahead: the wait it asks for must end."""
        import math

        from lilbee.core import settings as settings_mod
        from lilbee.core.config import Config
        from lilbee.core.security import file_lock_or_warn

        monkeypatch.delenv("LILBEE_SKIP_TOML_CONFIG", raising=False)
        settings.save(tmp_path, {"top_k": 7, "linked_roots": {"notes": "/n"}})
        waits: list[float] = []

        @contextmanager
        def recording_lock(path, timeout_s):
            waits.append(timeout_s)
            with file_lock_or_warn(path, timeout_s):
                yield

        monkeypatch.setattr(settings_mod, "file_lock_or_warn", recording_lock)
        if reader == "read_persisted":
            settings.read_persisted(tmp_path)
        else:
            settings.overlay_persisted_roots(Config(data_root=tmp_path))
        assert len(waits) == 1
        assert math.isfinite(waits[0])
        assert 0 < waits[0] <= 30


_LOCK_FREE_READERS = {
    "load": lambda root: settings.load(root),
    "persisted_values": lambda root: settings.persisted_values(root),
    "toml_values": lambda root: _toml_values(root / "config.toml"),
    "toml_value": lambda root: _toml_value(root / "config.toml", "top_k"),
    "read_toml": lambda root: read_config_table(root / "config.toml"),
}


class TestALockFreeReaderNeverTakesTheLock:
    """These readers neither wait for the settings lock nor warn about it."""

    @pytest.mark.parametrize("name", sorted(_LOCK_FREE_READERS))
    def test_the_reader_runs_while_both_locks_are_held(self, tmp_path, monkeypatch, caplog, name):
        monkeypatch.delenv("LILBEE_SKIP_TOML_CONFIG", raising=False)
        settings.save(tmp_path, {"top_k": 7})
        read = _LOCK_FREE_READERS[name]
        expected = read(tmp_path)
        assert expected
        settings._settings_lock.acquire()
        try:
            with (
                _lock_held_by_another_process(tmp_path, monkeypatch),
                caplog.at_level("WARNING"),
            ):
                finished, outcome, _seconds = _read_in_a_worker(lambda: read(tmp_path))
        finally:
            settings._settings_lock.release()
        assert finished, f"{name} waited for the settings lock for {_READ_BOUND_S} s"
        assert "raised" not in outcome, outcome
        assert outcome["value"] == expected
        assert not [r for r in caplog.records if "proceeding without it" in r.getMessage()]


class TestCredentialsAreMaskable:
    """Every credential must reach the settings surface marked as one.

    ``llm_api_key`` was writable but absent from SETTINGS_MAP, so the remote
    provider's key could not be set from the TUI at all, and nothing marked it
    for masking.
    """

    @staticmethod
    def _write_only_fields() -> set[str]:
        from lilbee.core.config.model import Config

        found = set()
        for name, info in Config.model_fields.items():
            extra = info.json_schema_extra or {}
            if isinstance(extra, dict) and extra.get("write_only"):
                found.add(name)
        return found

    def test_every_write_only_field_is_editable(self):
        missing = self._write_only_fields() - set(SETTINGS_MAP)
        assert not missing, f"credentials absent from the settings surface: {sorted(missing)}"

    def test_every_write_only_field_is_marked_secret(self):
        unmarked = {f for f in self._write_only_fields() if not SETTINGS_MAP[f].secret}
        assert not unmarked, f"credentials that would render in the clear: {sorted(unmarked)}"

    def test_no_credential_is_exposed_by_the_public_config_api(self):
        from lilbee.config_meta import PUBLIC_CONFIG_FIELDS

        leaked = self._write_only_fields() & set(PUBLIC_CONFIG_FIELDS)
        assert not leaked, f"credentials returned by GET /api/config: {sorted(leaked)}"


class TestEmbedReindexRequired:
    """The setter's answer comes from the same verdict search refuses on."""

    _OTHER = "acme/other-GGUF/other.gguf"

    @pytest.fixture()
    def real_store(self, tmp_path, monkeypatch):
        from lilbee.app import settings as appset
        from lilbee.app.services import set_services
        from lilbee.data.store import Store

        monkeypatch.setattr(appset.cfg, "lancedb_dir", tmp_path / "lancedb")
        monkeypatch.setattr(appset.cfg, "embedding_model", "acme/built-GGUF/built.gguf")
        monkeypatch.setattr(appset.cfg, "embedding_dim", 4)
        store = Store(appset.cfg)
        services = mock.MagicMock(store=store)
        services.provider.embed_train_window.return_value = None
        set_services(services)
        yield store

    @staticmethod
    def _index_one_chunk(store):
        store.add_chunks(
            [
                {
                    "source": "doc.md",
                    "content_type": "text",
                    "chunk_type": "raw",
                    "page_start": 0,
                    "page_end": 0,
                    "line_start": 0,
                    "line_end": 0,
                    "chunk": "text",
                    "chunk_index": 0,
                    "vector": [0.5, 0.5, 0.5, 0.5],
                }
            ]
        )

    def test_a_chunking_change_on_an_empty_index_needs_no_rebuild(self, real_store, monkeypatch):
        from lilbee.app import settings as appset

        monkeypatch.setattr(appset.persistent_settings, "update_values", lambda *_a, **_k: None)
        result = appset.apply_settings_update({"chunk_size": 300}, caller=SettingCaller.HOST)
        assert result.updated == ["chunk_size"]
        assert result.reindex_required is False

    def test_a_chunking_change_on_a_built_index_needs_a_rebuild(self, real_store, monkeypatch):
        from lilbee.app import settings as appset

        self._index_one_chunk(real_store)
        monkeypatch.setattr(appset.persistent_settings, "update_values", lambda *_a, **_k: None)
        assert (
            appset.apply_settings_update(
                {"chunk_size": 300}, caller=SettingCaller.HOST
            ).reindex_required
            is True
        )

    def test_a_chunking_change_with_no_services_built_builds_none(self, tmp_path, monkeypatch):
        from lilbee.app import settings as appset
        from lilbee.app.services import peek_services, set_services

        set_services(None)
        monkeypatch.setattr(appset.cfg, "lancedb_dir", tmp_path / "lancedb")
        monkeypatch.setattr(appset.persistent_settings, "update_values", lambda *_a, **_k: None)
        assert (
            appset.apply_settings_update(
                {"chunk_size": 300}, caller=SettingCaller.HOST
            ).reindex_required
            is False
        )
        assert peek_services() is None

    def test_no_index_needs_no_reindex(self, real_store):
        from lilbee.app import settings as appset

        assert appset._embed_reindex_required() is False

    def test_a_name_change_requires_reindex(self, real_store, monkeypatch):
        from lilbee.app import settings as appset

        self._index_one_chunk(real_store)
        monkeypatch.setattr(appset.cfg, "embedding_model", self._OTHER)
        assert appset._embed_reindex_required() is True

    def test_a_dimension_change_requires_reindex(self, real_store, monkeypatch):
        """The persisted width is compared against the new model's, so a same-name
        embedder of another width is not mistaken for the one that built the index."""
        from lilbee.app import settings as appset

        self._index_one_chunk(real_store)
        monkeypatch.setattr(appset.cfg, "embedding_dim", 8)
        assert appset._embed_reindex_required() is True

    def test_switching_back_to_the_building_model_needs_no_reindex(self, real_store, monkeypatch):
        from lilbee.app import settings as appset

        self._index_one_chunk(real_store)
        monkeypatch.setattr(appset.cfg, "embedding_model", self._OTHER)
        assert appset._embed_reindex_required() is True
        monkeypatch.setattr(appset.cfg, "embedding_model", "acme/built-GGUF/built.gguf")
        assert appset._embed_reindex_required() is False


class TestResolverIsTheOnlyWriter:
    """Every settings writer leaves cfg equal to what a fresh Config() resolves."""

    @staticmethod
    def _write_config(text: str):
        from lilbee.core.config import cfg

        cfg.data_root.mkdir(parents=True, exist_ok=True)
        (cfg.data_root / "config.toml").write_text(text, encoding="utf-8")
        return cfg.data_root

    @pytest.mark.parametrize("undo_fails", [False, True], ids=["undo_written", "undo_refused"])
    def test_a_write_that_fails_part_way_puts_cfg_back(self, monkeypatch, undo_fails):
        """The update lands and the delete raises: the file goes back, and cfg in every case."""
        from lilbee.app import settings as appset
        from lilbee.core.config import cfg

        root = self._write_config("top_k = 7\nseed = 5\n")
        settings.overlay_persisted_settings(root)
        real_update = appset.persistent_settings.update_values
        real_revert = appset.persistent_settings.revert_values
        writes: list[dict] = []
        undone: list[dict] = []

        def _update(data_root, updates, *, check=None):
            writes.append(dict(updates))
            return real_update(data_root, updates, check=check)

        def _revert(data_root, receipt):
            undone.append(dict(receipt.before))
            if undo_fails:
                raise OSError("disk full")
            real_revert(data_root, receipt)

        def _refuse_delete(_data_root, keys):
            if keys:
                raise OSError("disk full")

        monkeypatch.setattr(appset.persistent_settings, "update_values", _update)
        monkeypatch.setattr(appset.persistent_settings, "revert_values", _revert)
        monkeypatch.setattr(appset.persistent_settings, "delete_values", _refuse_delete)
        with pytest.raises(OSError, match="disk full"):
            appset.apply_settings_update({"top_k": 9, "seed": None}, caller=SettingCaller.HOST)
        assert (cfg.top_k, cfg.seed) == (7, 5)
        assert writes == [{"top_k": 9}]
        assert undone == [{"top_k": 7}]
        if not undo_fails:
            assert settings.load(root) == {"top_k": 7, "seed": 5}
        saved = settings.load(cfg.data_root)
        assert (saved["top_k"], saved["seed"]) == ((9, 5) if undo_fails else (7, 5))

    def test_a_changing_file_after_the_update_landed_puts_the_file_and_cfg_back(self, monkeypatch):
        """The file changes under the delete after the update was written: both go back in full."""
        from lilbee.app import settings as appset
        from lilbee.core.config import cfg

        root = self._write_config("top_k = 7\nseed = 5\n")
        settings.overlay_persisted_settings(root)

        def _file_changed(_data_root, keys):
            if keys:
                raise settings.ConfigChangedWhileReadError("config.toml changed while it was read")

        monkeypatch.setattr(appset.persistent_settings, "delete_values", _file_changed)
        with pytest.raises(settings.ConfigChangedWhileReadError):
            appset.apply_settings_update({"top_k": 9, "seed": None}, caller=SettingCaller.HOST)
        assert (cfg.top_k, cfg.seed) == (7, 5)
        saved = settings.load(cfg.data_root)
        assert (saved["top_k"], saved["seed"]) == (7, 5)

    def test_a_changing_file_before_any_write_leaves_the_file_to_its_editor(self, monkeypatch):
        """The read refuses before a write: cfg goes back, and the file is not written."""
        from lilbee.app import settings as appset
        from lilbee.core.config import cfg

        root = self._write_config("top_k = 7\nseed = 5\n")
        settings.overlay_persisted_settings(root)
        before_text = (root / "config.toml").read_text(encoding="utf-8")

        def _file_changed(_data_root, _updates, *, check=None):
            raise settings.ConfigChangedWhileReadError("config.toml changed while it was read")

        monkeypatch.setattr(appset.persistent_settings, "update_values", _file_changed)
        with pytest.raises(settings.ConfigChangedWhileReadError):
            appset.apply_settings_update({"top_k": 9}, caller=SettingCaller.HOST)
        assert (cfg.top_k, cfg.seed) == (7, 5)
        assert (root / "config.toml").read_text(encoding="utf-8") == before_text

    def test_live_cfg_matches_fresh_config_after_updates_and_nulls(self, monkeypatch):
        from lilbee.app import settings as appset
        from lilbee.core.config import Config, cfg
        from lilbee.core.config.resolve import ROOT_DERIVED_FIELDS
        from lilbee.providers.roles import MODEL_ROLE_FIELDS

        root = self._write_config(
            'top_k = 7\n[profile]\nname = "x"\n[profile.values]\n'
            "rerank_min_score = 0.7\nchunk_overlap = 50\n"
        )
        monkeypatch.setenv("LILBEE_MAX_TOKENS", "2048")
        settings.overlay_persisted_settings(root)
        appset.apply_settings_update(
            {"top_k": 9, "rerank_min_score": 0.3, "max_tokens": 1000, "seed": 5},
            caller=SettingCaller.HOST,
        )
        appset.apply_settings_update(
            {"rerank_min_score": None, "seed": None}, caller=SettingCaller.HOST
        )

        fresh = Config()
        keys = sorted((set(WRITABLE_CONFIG_FIELDS) | MODEL_ROLE_FIELDS) - ROOT_DERIVED_FIELDS)
        assert len(keys) > 100
        diverged = {k: (getattr(cfg, k), getattr(fresh, k)) for k in keys}
        diverged = {k: pair for k, pair in diverged.items() if pair[0] != pair[1]}
        assert diverged == {}
        assert (cfg.top_k, cfg.rerank_min_score, cfg.max_tokens, cfg.seed) == (9, 0.7, 2048, None)
        assert cfg.chunk_overlap == 50

    def test_update_under_env_keeps_env_value_in_cfg(self, monkeypatch):
        from lilbee.app import settings as appset
        from lilbee.core.config import cfg

        monkeypatch.setenv("LILBEE_TOP_K", "9")
        cfg.top_k = 9
        cfg.chunk_size = 512
        appset.apply_settings_update({"top_k": 7, "chunk_size": 900}, caller=SettingCaller.HOST)
        assert cfg.top_k == 9
        assert cfg.chunk_size == 900
        assert settings.load(cfg.data_root)["top_k"] == 7

    @pytest.mark.parametrize("env_model", ["acme/a-GGUF/a.gguf", None])
    def test_embed_swap_keeps_the_width_of_the_live_model(self, monkeypatch, env_model):
        from lilbee.app import settings as appset
        from lilbee.core.config import cfg

        widths = {"acme/a-GGUF/a.gguf": 768, "acme/b-GGUF/b.gguf": 1024}
        if env_model is not None:
            monkeypatch.setenv("LILBEE_EMBEDDING_MODEL", env_model)
        cfg.embedding_model = "acme/a-GGUF/a.gguf"
        cfg.embedding_dim = 768
        monkeypatch.setattr(appset, "_embedder_dim", lambda ref, *_, **_kw: widths[ref])
        monkeypatch.setattr(appset, "_pin_legacy_store_meta", lambda: None)
        monkeypatch.setattr(appset, "_invalidate_caches", lambda keys: None)
        monkeypatch.setattr(appset, "_embed_reindex_required", lambda: False)
        appset.apply_settings_update(
            {"embedding_model": "acme/b-GGUF/b.gguf"}, caller=SettingCaller.HOST
        )
        expected_model = env_model or "acme/b-GGUF/b.gguf"
        assert (cfg.embedding_model, cfg.embedding_dim) == (expected_model, widths[expected_model])
        assert settings.load(cfg.data_root)["embedding_model"] == "acme/b-GGUF/b.gguf"

    def test_null_update_resolves_to_profile_value(self):
        from lilbee.app import settings as appset
        from lilbee.core.config import cfg

        self._write_config("[profile.values]\nrerank_min_score = 0.7\n")
        appset.apply_settings_update({"rerank_min_score": 0.3}, caller=SettingCaller.HOST)
        assert cfg.rerank_min_score == 0.3
        appset.apply_settings_update({"rerank_min_score": None}, caller=SettingCaller.HOST)
        assert cfg.rerank_min_score == 0.7
        assert "rerank_min_score" not in settings.load(cfg.data_root)

    def test_blank_string_update_clears_a_sampling_field_like_null(self):
        """REST and MCP forward raw JSON with no blank-stripping of their own;
        the field validator is what makes "" behave like an explicit null."""
        from lilbee.app import settings as appset
        from lilbee.core.config import cfg

        # temperature carries no profile scope, so this [profile.values] entry
        # is dropped and the clear falls to the built-in default, same as null.
        self._write_config("[profile.values]\ntemperature = 0.7\n")
        appset.apply_settings_update({"temperature": 0.3}, caller=SettingCaller.HOST)
        assert cfg.temperature == 0.3
        appset.apply_settings_update({"temperature": ""}, caller=SettingCaller.HOST)
        assert cfg.temperature is None
        assert "temperature" not in settings.load(cfg.data_root)

    def test_null_update_refuses_an_invalid_profile_value_and_changes_nothing(self):
        from lilbee.app import settings as appset
        from lilbee.core.config import cfg

        self._write_config(
            'rerank_min_score = 0.4\n[profile.values]\nrerank_min_score = "banana"\n'
        )
        cfg.rerank_min_score = 0.4
        with pytest.raises(
            ValueError,
            match=r"Cannot apply 'rerank_min_score': its profile value 'banana' is invalid",
        ):
            appset.apply_settings_update({"rerank_min_score": None}, caller=SettingCaller.HOST)
        assert cfg.rerank_min_score == 0.4
        assert settings.load(cfg.data_root)["rerank_min_score"] == 0.4

    def test_overlay_resets_key_absent_from_new_root(self, tmp_path):
        from lilbee.core.config import cfg

        first = tmp_path / "first"
        first.mkdir()
        (first / "config.toml").write_text("top_k = 7\nchunk_size = 900\n", encoding="utf-8")
        second = tmp_path / "second"
        second.mkdir()
        (second / "config.toml").write_text("chunk_size = 700\n", encoding="utf-8")

        settings.overlay_persisted_settings(first)
        assert (cfg.top_k, cfg.chunk_size) == (7, 900)
        settings.overlay_persisted_settings(second)
        assert cfg.top_k == 12
        assert cfg.chunk_size == 700

    def test_overlay_keeps_the_root_derived_documents_dir(self, tmp_path):
        from lilbee.core.config import cfg

        root = tmp_path / "root"
        root.mkdir()
        (root / "config.toml").write_text("top_k = 7\n", encoding="utf-8")
        cfg.documents_dir = root / "documents"
        settings.overlay_persisted_settings(root)
        assert cfg.documents_dir == root / "documents"
        assert cfg.top_k == 7

    def test_profile_table_survives_update_and_delete(self):
        from lilbee.app import settings as appset
        from lilbee.core.config import cfg

        self._write_config('[profile]\nname = "scanned"\n[profile.values]\ntop_k = 4\n')
        appset.apply_settings_update({"chunk_size": 900}, caller=SettingCaller.HOST)
        appset.apply_settings_update({"seed": 3}, caller=SettingCaller.HOST)
        appset.apply_settings_update({"seed": None}, caller=SettingCaller.HOST)
        stored = settings.load(cfg.data_root)
        assert stored["profile"] == {"name": "scanned", "values": {"top_k": 4}}
        assert stored["chunk_size"] == 900
        assert "seed" not in stored

    def test_profile_is_not_a_settable_key(self):
        from lilbee.app import settings as appset

        with pytest.raises(ValueError, match="Unknown or read-only setting: profile"):
            appset.apply_settings_update({"profile": {"name": "x"}}, caller=SettingCaller.HOST)

    def test_no_config_field_holds_project_state(self):
        from lilbee.core.config import Config
        from lilbee.core.config.resolve import PROFILE_TABLE

        fields = set(Config.model_fields)
        state_keys = {field.name for field in dataclass_fields(ProjectState)}
        assert "top_k" in fields
        assert state_keys == {"analyzed_at", "tip_dismissed"}
        assert not state_keys & fields
        assert PROFILE_TABLE not in fields
        prefixed = {name for name in fields if name.startswith(("profile", "analyze"))}
        assert prefixed == ANALYZE_SETTINGS
        assert PROFILE_TABLE not in WRITABLE_CONFIG_FIELDS


class TestResetRemovesTheUserValue:
    """Reset deletes the key from config.toml and cfg takes the resolver's next source."""

    @staticmethod
    def _write_config(text: str):
        from lilbee.core.config import cfg

        cfg.data_root.mkdir(parents=True, exist_ok=True)
        (cfg.data_root / "config.toml").write_text(text, encoding="utf-8")
        return cfg.data_root

    def test_reset_leaves_cfg_equal_to_a_fresh_config(self, monkeypatch):
        from lilbee.app import settings as appset
        from lilbee.core.config import Config, cfg
        from lilbee.core.config.resolve import ROOT_DERIVED_FIELDS
        from lilbee.providers.roles import MODEL_ROLE_FIELDS

        root = self._write_config(
            "top_k = 7\nmax_distance = 0.3\nmax_tokens = 1000\nchunk_size = 900\n"
            "[profile.values]\nmax_distance = 0.7\n"
        )
        monkeypatch.setenv("LILBEE_MAX_TOKENS", "2048")
        settings.overlay_persisted_settings(root)
        appset.reset_settings(
            ["top_k", "max_distance", "max_tokens", "seed"], caller=SettingCaller.HOST
        )

        fresh = Config()
        keys = sorted((set(WRITABLE_CONFIG_FIELDS) | MODEL_ROLE_FIELDS) - ROOT_DERIVED_FIELDS)
        assert len(keys) > 100
        diverged = {k: (getattr(cfg, k), getattr(fresh, k)) for k in keys}
        diverged = {k: pair for k, pair in diverged.items() if pair[0] != pair[1]}
        assert diverged == {}
        assert (cfg.top_k, cfg.max_distance, cfg.max_tokens) == (12, 0.7, 2048)
        assert settings.load(root) == {
            "chunk_size": 900,
            "profile": {"values": {"max_distance": 0.7}},
        }

    def test_reset_under_env_pin_keeps_env_and_removes_user_key(self, monkeypatch):
        from lilbee.app import settings as appset
        from lilbee.core.config import cfg

        root = self._write_config("top_k = 7\nchunk_size = 900\n")
        monkeypatch.setenv("LILBEE_TOP_K", "9")
        cfg.top_k = 9
        result = appset.reset_settings(["top_k"], caller=SettingCaller.HOST)
        assert result.updated == ["top_k"]
        assert cfg.top_k == 9
        assert settings.load(root) == {"chunk_size": 900}

    def test_reset_resolves_to_the_profile_value(self):
        from lilbee.app import settings as appset
        from lilbee.core.config import cfg

        root = self._write_config(
            "max_distance = 0.3\ntop_k = 7\n[profile.values]\nmax_distance = 0.7\n"
        )
        cfg.max_distance = 0.3
        cfg.top_k = 7
        appset.reset_settings(["max_distance"], caller=SettingCaller.HOST)
        assert cfg.max_distance == 0.7
        assert cfg.top_k == 7
        stored = settings.load(root)
        assert "max_distance" not in stored
        assert stored["top_k"] == 7
        assert stored["profile"] == {"values": {"max_distance": 0.7}}

    def test_reset_of_a_key_not_in_config_toml_writes_nothing(self):
        from lilbee.app import settings as appset
        from lilbee.core.config import cfg

        root = self._write_config("chunk_size = 900\n")
        path = root / "config.toml"
        before = path.stat().st_mtime_ns
        cfg.top_k = 99
        result = appset.reset_settings(["top_k"], caller=SettingCaller.HOST)
        assert result.updated == ["top_k"]
        assert cfg.top_k == 12
        assert path.stat().st_mtime_ns == before
        assert settings.load(root) == {"chunk_size": 900}

    def test_reset_of_a_key_already_at_its_default_reports_no_reindex(self):
        """A key with no saved value already resolves to the default; resetting
        it changes nothing, so it must not be counted toward reindex_required."""
        from lilbee.app import settings as appset
        from lilbee.core.config import cfg
        from lilbee.core.config.resolve import builtin_value

        root = self._write_config("top_k = 7\n")
        cfg.chunk_size = builtin_value("chunk_size")
        result = appset.reset_settings(["chunk_size"], caller=SettingCaller.HOST)
        assert result.reindex_required is False
        assert cfg.chunk_size == builtin_value("chunk_size")
        assert settings.load(root) == {"top_k": 7}

    def test_reset_of_an_env_shadowed_key_reports_no_reindex(self, monkeypatch):
        """A LILBEE_* env var outranks the profile and the built-in, so removing
        the saved value leaves the resolved value exactly where it was."""
        from lilbee.app import settings as appset
        from lilbee.core.config import cfg

        monkeypatch.setenv("LILBEE_CHUNK_SIZE", "800")
        root = self._write_config("chunk_size = 2048\n")
        cfg.chunk_size = 800
        result = appset.reset_settings(["chunk_size"], caller=SettingCaller.HOST)
        assert result.reindex_required is False
        assert cfg.chunk_size == 800
        assert "chunk_size" not in settings.load(root)

    @pytest.mark.usefixtures("index_holds_chunks")
    def test_reset_reports_reindex_from_disk_even_when_cfg_is_stale(self):
        """A second writer (another process, or a hand edit) can change config.toml
        without this process's cfg ever observing it; the reindex verdict must come
        from the file's own before/after resolved value, never from cfg."""
        from lilbee.app import settings as appset
        from lilbee.core.config import cfg
        from lilbee.core.config.resolve import builtin_value

        root = self._write_config("chunk_size = 2048\n")
        cfg.chunk_size = builtin_value("chunk_size")  # stale: never observed the write above
        result = appset.reset_settings(["chunk_size"], caller=SettingCaller.HOST)
        assert result.reindex_required is True
        assert "chunk_size" not in settings.load(root)

    def test_reset_with_no_config_file_creates_none(self):
        from lilbee.app import settings as appset
        from lilbee.core.config import cfg

        cfg.data_root.mkdir(parents=True, exist_ok=True)
        cfg.seed = 5
        appset.reset_settings(["seed"], caller=SettingCaller.HOST)
        assert cfg.seed is None
        assert not (cfg.data_root / "config.toml").exists()

    def test_reset_refuses_a_chunk_size_below_the_kept_overlap(self):
        from lilbee.app import settings as appset
        from lilbee.core.config import cfg

        root = self._write_config("chunk_size = 2048\nchunk_overlap = 1000\n")
        cfg.chunk_size = 2048
        cfg.chunk_overlap = 1000
        with pytest.raises(
            ValueError, match=r"chunk_overlap \(1000\) must be < chunk_size \(512\)"
        ):
            appset.reset_settings(["chunk_size"], caller=SettingCaller.HOST)
        assert (cfg.chunk_size, cfg.chunk_overlap) == (2048, 1000)
        assert settings.load(root) == {"chunk_size": 2048, "chunk_overlap": 1000}

    def test_reset_refuses_model_roles_when_the_surface_owns_them_elsewhere(self):
        from lilbee.app import settings as appset
        from lilbee.core.config import cfg

        root = self._write_config('chat_model = "acme/a-GGUF/a.gguf"\n')
        with pytest.raises(ValueError, match="'chat_model' must be set through the dedicated"):
            appset.reset_settings(
                ["top_k", "chat_model"], allow_model_roles=False, caller=SettingCaller.HOST
            )
        assert settings.load(root) == {"chat_model": "acme/a-GGUF/a.gguf"}
        assert cfg.top_k == 12

    @pytest.mark.usefixtures("index_holds_chunks")
    def test_reset_embedding_model_pins_meta_first_and_reports_reindex(self, monkeypatch):
        from lilbee.app import settings as appset
        from lilbee.core.config import cfg

        root = self._write_config('embedding_model = "acme/b-GGUF/b.gguf"\n')
        cfg.embedding_model = "acme/b-GGUF/b.gguf"
        calls: list[str] = []

        def pin() -> None:
            calls.append(settings.load(root).get("embedding_model", "<gone>"))

        monkeypatch.setattr(appset, "_pin_legacy_store_meta", pin)
        monkeypatch.setattr(appset, "_embedder_dim", lambda ref, *_, **_kw: None)
        monkeypatch.setattr(appset, "_invalidate_caches", lambda keys: None)
        monkeypatch.setattr(appset, "_embed_reindex_required", lambda: True)
        result = appset.reset_settings(["embedding_model"], caller=SettingCaller.HOST)
        assert calls == ["acme/b-GGUF/b.gguf"]
        assert result.reindex_required is True
        assert cfg.embedding_model == builtin_value("embedding_model")
        assert "embedding_model" not in settings.load(root)

    @pytest.mark.usefixtures("index_holds_chunks")
    def test_reset_of_a_drifted_embedding_model_checks_the_store_but_skips_the_pin(
        self, monkeypatch
    ):
        """cfg never observed a second writer's embedding_model override, so cfg is
        already at what the reset resolves to (skip the pin, nothing for cfg to
        lose), but the store's own meta must still be checked against disk's real
        change, which the resolved fallback alone cannot see."""
        from lilbee.app import settings as appset
        from lilbee.core.config import cfg
        from lilbee.core.config.resolve import builtin_value

        root = self._write_config('embedding_model = "acme/b-GGUF/b.gguf"\n')
        cfg.embedding_model = builtin_value("embedding_model")  # stale: never observed the write
        pin_calls: list[None] = []
        embed_check_calls: list[None] = []
        monkeypatch.setattr(appset, "_pin_legacy_store_meta", lambda: pin_calls.append(None))
        monkeypatch.setattr(appset, "_invalidate_caches", lambda keys: None)
        monkeypatch.setattr(
            appset, "_embed_reindex_required", lambda: embed_check_calls.append(None) or True
        )
        result = appset.reset_settings(["embedding_model"], caller=SettingCaller.HOST)
        assert pin_calls == []
        assert embed_check_calls == [None]
        assert result.reindex_required is True
        assert cfg.embedding_model == builtin_value("embedding_model")
        assert "embedding_model" not in settings.load(root)

    def test_reset_validates_the_profile_value_it_falls_back_to(self):
        from lilbee.app import settings as appset
        from lilbee.core.config import cfg

        root = self._write_config(
            "chunk_size = 2048\nchunk_overlap = 1000\n[profile.values]\nchunk_size = 1500\n"
        )
        cfg.chunk_size = 2048
        cfg.chunk_overlap = 1000
        appset.reset_settings(["chunk_size"], caller=SettingCaller.HOST)
        assert (cfg.chunk_size, cfg.chunk_overlap) == (1500, 1000)
        assert "chunk_size" not in settings.load(root)

    def test_reset_refuses_an_invalid_profile_value_and_changes_nothing(self):
        from lilbee.app import settings as appset
        from lilbee.core.config import cfg

        root = self._write_config("max_distance = 0.3\n[profile.values]\nmax_distance = -5.0\n")
        cfg.max_distance = 0.3
        with pytest.raises(
            ValueError, match=r"Cannot reset 'max_distance': its profile value -5\.0 is invalid"
        ):
            appset.reset_settings(["max_distance"], caller=SettingCaller.HOST)
        assert cfg.max_distance == 0.3
        assert settings.load(root)["max_distance"] == 0.3

    @pytest.mark.parametrize("key", ["ollama_base_url", "lm_studio_base_url"])
    def test_reset_refusal_keeps_a_fallback_address_password_out(self, monkeypatch, key):
        """A reset falls back to the variable's value; the refusal must not print its password."""
        from lilbee.app import settings as appset

        self._write_config(f'{key} = "http://h:1"\n')
        monkeypatch.setenv(f"LILBEE_{key.upper()}", "http://u:s3cret@ollama:abc")
        with pytest.raises(ValueError, match=f"Cannot reset '{key}'") as refused:
            appset.reset_settings([key], caller=SettingCaller.HOST)
        assert "s3cret" not in str(refused.value)

    def test_reset_with_duplicate_keys_removes_the_key_once(self):
        from lilbee.app import settings as appset
        from lilbee.core.config import cfg

        root = self._write_config("top_k = 7\nseed = 3\n")
        cfg.top_k = 7
        assert appset.reset_settings(["top_k", "top_k"], caller=SettingCaller.HOST).updated == [
            "top_k"
        ]
        assert settings.load(root) == {"seed": 3}
        assert cfg.top_k == 12

    def test_reset_keeps_refusing_documents_dir(self):
        from lilbee.app import settings as appset

        with pytest.raises(
            ValueError, match="'documents_dir' has no default to reset to; set a folder path"
        ):
            appset.reset_settings(["documents_dir"], caller=SettingCaller.HOST)
        assert (
            appset.reset_settings(
                ["documents_dir"], skip_unresettable=True, caller=SettingCaller.HOST
            ).updated
            == []
        )

    def test_reset_unknown_key_is_refused(self):
        from lilbee.app import settings as appset

        with pytest.raises(ValueError, match="Unknown or read-only setting: nope"):
            appset.reset_settings(["nope"], caller=SettingCaller.HOST)


class TestDeleteValues:
    def test_absent_keys_write_nothing(self, tmp_path):
        settings.delete_values(tmp_path, ["top_k"])
        assert not (tmp_path / "config.toml").exists()

    def test_present_key_is_removed_and_others_kept(self, tmp_path):
        settings.update_values(tmp_path, {"top_k": 7, "seed": 3})
        settings.delete_values(tmp_path, ["top_k", "absent"])
        assert settings.load(tmp_path) == {"seed": 3}


class TestSourceOfAValueNoLayerSupplies:
    def test_an_inherited_model_does_not_say_built_in(self, monkeypatch, tmp_path):
        from lilbee.app import settings as appset

        monkeypatch.setattr(appset.cfg, "data_root", tmp_path)
        monkeypatch.setattr(appset.cfg, "chat_model", "acme/inherited-model")
        assert appset.setting_sources()["chat_model"] is SettingSource.AUTO
        assert appset.get_setting("chat_model").source is SettingSource.AUTO

    def test_the_source_reads_the_config_it_is_given_not_the_global_one(self, tmp_path):
        from lilbee.app import settings as appset
        from lilbee.core.config import Config

        layers = read_layers(tmp_path)
        live = Config.model_validate({"data_root": tmp_path, "chunk_size": 900})
        builtin = Config.model_validate({"data_root": tmp_path})
        assert appset._sources(layers, live)["chunk_size"] is SettingSource.AUTO
        assert appset._sources(layers, builtin)["chunk_size"] is not SettingSource.AUTO

    def test_a_root_that_does_not_parse_keeps_a_value_that_does_not_say_built_in(
        self, monkeypatch, tmp_path
    ):
        from lilbee.app import settings as appset

        (tmp_path / "config.toml").write_text("chunk_size = [", encoding="utf-8")
        monkeypatch.setattr(appset.cfg, "data_root", tmp_path)
        monkeypatch.setattr(appset.cfg, "chunk_size", 900)
        assert appset.setting_sources()["chunk_size"] is SettingSource.AUTO

    def test_only_the_root_paths_of_a_fresh_config_leave_built_in(self, monkeypatch, tmp_path):
        from lilbee.app import settings as appset
        from lilbee.core.config import Config

        monkeypatch.setattr(appset.cfg, "data_root", tmp_path)
        fresh = Config.model_validate({"data_root": tmp_path})
        for key in appset.Config.model_fields:
            if key != "data_root":
                monkeypatch.setattr(appset.cfg, key, getattr(fresh, key))
        sources = appset.setting_sources()
        expected = {k: resolve(k, read_layers(tmp_path)).source for k in sources}
        root_paths = {"data_root", "data_dir", "documents_dir", "lancedb_dir", "models_dir"}
        assert sources == {**expected, **dict.fromkeys(root_paths, SettingSource.AUTO)}


class TestListSettingsHidesNonPublicFields:
    def test_a_field_marked_not_public_is_not_listed(self, monkeypatch, tmp_path):
        from lilbee.app import settings as appset

        monkeypatch.setattr(appset.cfg, "data_root", tmp_path)
        keys = {info.key for info in appset.list_settings()}
        assert {"linked_roots", "placement"}.isdisjoint(keys)
        assert "chunk_size" in keys


class TestEmbedPickNeedsRebuild:
    def test_a_ref_the_write_refuses_is_compared_as_given(self):
        """The write reports the refusal itself; the question compares the raw ref."""
        from lilbee.app import settings as appset
        from lilbee.app.services import set_services

        store = mock.MagicMock()
        store.index_mismatch.return_value = None
        set_services(mock.MagicMock(store=store))
        with (
            mock.patch(
                "lilbee.modelhub.role_validator.validate_model_task_assignment",
                side_effect=ValueError("Model 'not-a-model' is not installed."),
            ),
            mock.patch.object(appset, "_embedder_dim", return_value=None),
        ):
            assert appset.embed_pick_needs_rebuild("not-a-model") is False
        store.index_mismatch.assert_called_once_with(
            model="not-a-model", dim=appset.cfg.embedding_dim
        )

    def test_a_gguf_qualifier_is_dropped_before_the_store_is_asked(self):
        from lilbee.app import settings as appset
        from lilbee.app.services import set_services

        store = mock.MagicMock()
        store.index_mismatch.return_value = None
        set_services(mock.MagicMock(store=store))
        with mock.patch.object(appset, "_embedder_dim", return_value=None):
            appset.embed_pick_needs_rebuild("org/repo/f.gguf#gguf")
        store.index_mismatch.assert_called_once_with(
            model="org/repo/f.gguf", dim=appset.cfg.embedding_dim
        )


HEADER_SECRET_KEYS = sorted([*PROVIDER_API_KEYS, "hf_token"])


class TestHeaderSecretWrite:
    @pytest.mark.parametrize("key", HEADER_SECRET_KEYS)
    @pytest.mark.parametrize("bad", ["sk-fake\nsecret", "sk-fake\x00secret", "sk-fäke"])
    def test_write_refuses_a_secret_a_header_cannot_carry(
        self, key: str, bad: str, monkeypatch, caplog
    ) -> None:
        from lilbee.app import settings as appset

        monkeypatch.setattr(appset.cfg, key, "")
        with (
            mock.patch.object(appset.persistent_settings, "update_values") as written,
            caplog.at_level("DEBUG"),
            pytest.raises(ValueError, match="cannot be sent") as exc,
        ):
            appset.apply_settings_update({key: bad}, caller=SettingCaller.HOST)
        assert key in str(exc.value)
        assert "secret" not in str(exc.value)
        assert "secret" not in caplog.text
        assert getattr(appset.cfg, key) == ""
        written.assert_not_called()

    @pytest.mark.parametrize("key", HEADER_SECRET_KEYS)
    def test_write_keeps_a_valid_secret_byte_identical(self, key: str, monkeypatch) -> None:
        from lilbee.app import settings as appset

        monkeypatch.setattr(appset.cfg, key, "")
        with mock.patch.object(
            appset.persistent_settings,
            "update_values",
            wraps=appset.persistent_settings.update_values,
        ) as written:
            appset.apply_settings_update(
                {key: "sk-FakeKey-0123_abc"}, caller=SettingCaller.HOST
            )  # pragma: allowlist secret
        assert getattr(appset.cfg, key) == "sk-FakeKey-0123_abc"  # pragma: allowlist secret
        written.assert_called_once_with(
            appset.cfg.data_root,
            {key: "sk-FakeKey-0123_abc"},  # pragma: allowlist secret
            check=None,
        )

    def test_a_bad_secret_in_a_batch_refuses_the_whole_batch(self, monkeypatch) -> None:
        from lilbee.app import settings as appset

        monkeypatch.setattr(appset.cfg, "openai_api_key", "")
        with pytest.raises(ValueError, match="mistral_api_key"):
            appset.apply_settings_update(
                {"openai_api_key": "sk-ok", "mistral_api_key": "sk-bad\nkey"},
                caller=SettingCaller.HOST,
            )
        assert appset.cfg.openai_api_key == ""

    def test_the_marker_covers_every_secret_that_reaches_a_header(self) -> None:
        """A new write-only secret must be marked, or named here as one that no header carries."""
        from lilbee.app import settings as appset
        from lilbee.core.config import Config

        write_only = {key for key in Config.model_fields if appset._is_write_only(key)}
        marked = {key for key in write_only if appset._field_flag(key, "header_value")}
        assert marked == set(HEADER_SECRET_KEYS)
        assert write_only - marked == {"crawl_authorization", "crawl_password", "crawl_cookie"}


class TestHfTokenWrite:
    @pytest.mark.parametrize("bad", ["hf_fake\nsecret", "hf_fake\x00secret"])
    def test_write_refuses_a_token_that_cannot_be_sent(self, bad: str, caplog) -> None:
        from lilbee.app import settings as appset

        before = appset.cfg.hf_token
        with caplog.at_level("DEBUG"), pytest.raises(ValueError, match="cannot be sent") as exc:
            appset.apply_settings_update({"hf_token": bad}, caller=SettingCaller.HOST)
        assert "secret" not in str(exc.value)
        assert "secret" not in caplog.text
        assert appset.cfg.hf_token == before

    def test_write_refuses_a_token_with_a_space(self) -> None:
        from lilbee.app import settings as appset

        with pytest.raises(ValueError, match="cannot be sent"):
            appset.apply_settings_update({"hf_token": "hf_fake secret"}, caller=SettingCaller.HOST)

    def test_write_keeps_a_valid_token_byte_identical(self, monkeypatch) -> None:
        from lilbee.app import settings as appset

        monkeypatch.setattr(appset.cfg, "hf_token", "")
        appset.apply_settings_update(
            {"hf_token": "hf_FakeToken-0123_abc"}, caller=SettingCaller.HOST
        )  # pragma: allowlist secret
        assert appset.cfg.hf_token == "hf_FakeToken-0123_abc"  # pragma: allowlist secret


class TestUnreadableConfigIsAReadFailure:
    """A read-modify-write that cannot read config.toml reports a read, not a write."""

    @pytest.fixture
    def unreadable_root(self, tmp_path):
        # A directory in place of the file: open fails with IsADirectoryError, even as root.
        (tmp_path / "config.toml").mkdir()
        return tmp_path

    @pytest.mark.parametrize(
        "call",
        [
            lambda root: settings.update_values(root, {"top_k": 7}),
            lambda root: settings.delete_value(root, "top_k"),
            lambda root: settings.delete_values(root, ["top_k"]),
        ],
    )
    def test_the_failure_text_says_read(self, unreadable_root, call) -> None:
        from lilbee.app.settings import config_write_failure_message

        with pytest.raises(settings.ConfigReadFailedError) as caught:
            call(unreadable_root)
        assert caught.value.errno is not None
        assert config_write_failure_message(caught.value).startswith("Could not read config.toml")

    def test_a_changed_file_says_read(self) -> None:
        from lilbee.app.settings import config_write_failure_message

        exc = settings.ConfigChangedWhileReadError("config.toml changed while it was read")
        assert config_write_failure_message(exc).startswith("Could not read config.toml")

    def test_a_write_failure_still_says_write(self) -> None:
        from lilbee.app.settings import config_write_failure_message

        text = config_write_failure_message(OSError(28, "No space left on device"))
        assert text.startswith("Could not write config.toml")


class TestThePersistedValuesReadTheFileOnce:
    """The overlay takes its accepted values, its layers and its readability from one parse."""

    @pytest.mark.parametrize(
        ("stored", "expected", "parses"),
        [
            ("top_k = 4\n", {"top_k": 4}, 1),
            ('top_k = "many"\nvision_replicas = 3\n', {"vision_replicas": 3}, 1),
            (None, {}, 0),
            ("top_k = = 9\n", None, 1),
        ],
        ids=["accepted", "refused", "missing", "unparsable"],
    )
    def test_one_parse_of_config_toml_and_the_same_values(
        self, tmp_path, monkeypatch, stored, expected, parses
    ):
        import tomllib

        monkeypatch.delenv("LILBEE_SKIP_TOML_CONFIG", raising=False)
        if stored is not None:
            (tmp_path / "config.toml").write_text(stored, encoding="utf-8")
        reads = []
        real_loads = tomllib.loads
        monkeypatch.setattr(tomllib, "loads", lambda s, *a, **k: reads.append(1) or real_loads(s))
        values = settings.persisted_values(tmp_path)
        if expected is None:
            assert values is None
        else:
            assert {k: values[k] for k in expected} == expected
        assert len(reads) == parses

    def test_an_unparsable_file_gives_an_empty_profile_table_and_empty_layers(self, tmp_path):
        (tmp_path / "config.toml").write_text("top_k = = 9\n", encoding="utf-8")
        table = read_profile_table(tmp_path)
        assert (table.name, dict(table.values)) == (None, {})
        assert read_layers(tmp_path).user == {}
