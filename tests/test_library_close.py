"""A close ends the running sync of a library instance, and a closed one refuses to sync."""

from __future__ import annotations

import asyncio
import threading
from unittest import mock

import pytest

from tests._library_instance import (
    fake_vectors,
    instance_config,
    instance_provider,
    write_note,
)

_NOTES = 6


def _blocked_sync(tmp_path, call="sync"):
    """An instance whose *call* waits in its first embed until ``release`` is set.

    One file is in work at a time.
    """
    from lilbee import Lilbee

    entered, release = threading.Event(), threading.Event()
    provider = instance_provider()

    def embed(texts):
        entered.set()
        assert release.wait(30), "the test never released the embed"
        return fake_vectors(texts)

    provider.embed.side_effect = embed
    config = instance_config(tmp_path / "bee", ingest_max_inflight=1)
    bee = Lilbee(config=config, provider=provider)
    folder = tmp_path / "outside" if call == "add" else bee.config.documents_dir
    for i in range(_NOTES):
        write_note(folder, f"note{i}.md", f"# Note {i}\nWords of note {i}.")
    arguments = ([folder],) if call == "add" else ()
    outcome: list[object] = []

    def run() -> None:
        try:
            outcome.append(getattr(bee, call)(*arguments))
        except Exception as exc:
            outcome.append(exc)

    worker = threading.Thread(target=run)
    worker.start()
    assert entered.wait(30), "the sync never reached an embed"
    return bee, provider, worker, release, outcome


def test_the_sync_ends_and_says_that_the_instance_was_closed(tmp_path):
    from lilbee import InstanceClosedError

    bee, provider, worker, release, outcome = _blocked_sync(tmp_path)
    syncing_at_shutdown: list[bool] = []
    provider.shutdown.side_effect = lambda: syncing_at_shutdown.append(not outcome)
    closer = threading.Thread(target=bee.close)
    closer.start()
    closer.join(0.5)
    assert closer.is_alive(), "close returned while the sync still ran"
    provider.shutdown.assert_not_called()

    release.set()
    worker.join(60)
    closer.join(60)

    assert not worker.is_alive()
    assert not closer.is_alive()
    assert isinstance(outcome[0], InstanceClosedError), outcome
    assert "was closed during the sync" in str(outcome[0])
    provider.shutdown.assert_called_once()
    assert len(syncing_at_shutdown) == 1


def test_close_returns_only_after_the_release_ended(tmp_path):
    bee, provider, worker, release, _outcome = _blocked_sync(tmp_path)
    releasing, finish = threading.Event(), threading.Event()

    def shutdown():
        releasing.set()
        assert finish.wait(30), "the test never let the release end"

    provider.shutdown.side_effect = shutdown
    closer = threading.Thread(target=bee.close)
    closer.start()
    closer.join(0.5)

    release.set()
    assert releasing.wait(60), "the instance was never released"
    closer.join(0.5)
    returned_early = not closer.is_alive()
    finish.set()
    worker.join(60)
    closer.join(60)

    assert not returned_early, "close returned while the release still ran"
    assert not worker.is_alive()
    assert not closer.is_alive()


def test_a_second_close_returns_only_after_the_release_ended(tmp_path):
    from lilbee import Lilbee

    provider = instance_provider()
    bee = Lilbee(config=instance_config(tmp_path / "bee"), provider=provider)
    releasing, finish = threading.Event(), threading.Event()

    def shutdown():
        releasing.set()
        assert finish.wait(30), "the test never let the release end"

    provider.shutdown.side_effect = shutdown
    first = threading.Thread(target=bee.close)
    first.start()
    assert releasing.wait(30), "the instance was never released"
    second = threading.Thread(target=bee.close)
    second.start()
    second.join(0.5)
    returned_early = not second.is_alive()
    finish.set()
    first.join(30)
    second.join(30)

    assert not returned_early, "the second close returned while the release still ran"
    assert not first.is_alive()
    assert not second.is_alive()
    provider.shutdown.assert_called_once()


def test_a_failed_release_reaches_close_and_not_the_sync(tmp_path):
    from lilbee import InstanceClosedError

    bee, provider, worker, release, outcome = _blocked_sync(tmp_path)
    provider.shutdown.side_effect = RuntimeError("shutdown failed")
    close_errors: list[Exception] = []

    def close() -> None:
        try:
            bee.close()
        except RuntimeError as exc:
            close_errors.append(exc)

    closer = threading.Thread(target=close)
    closer.start()
    closer.join(0.5)
    release.set()
    worker.join(60)
    closer.join(60)

    assert not worker.is_alive()
    assert not closer.is_alive()
    assert isinstance(outcome[0], InstanceClosedError), outcome
    assert [str(error) for error in close_errors] == ["shutdown failed"]


def test_a_failed_release_after_a_close_from_the_sync_is_logged(tmp_path, caplog):
    from lilbee import InstanceClosedError, Lilbee

    provider = instance_provider()
    bee = Lilbee(config=instance_config(tmp_path / "bee"), provider=provider)
    provider.shutdown.side_effect = RuntimeError("shutdown failed")

    async def closing_sync(**_kwargs):
        bee.close()
        raise asyncio.CancelledError

    patched = mock.patch("lilbee.data.ingest.sync", closing_sync)
    with patched, pytest.raises(InstanceClosedError, match="was closed"):
        bee.sync()

    assert "Releasing the closed lilbee instance failed" in caplog.text
    assert "shutdown failed" in caplog.text


def test_a_close_ends_a_sync_that_waits_for_its_turn_too(tmp_path):
    from lilbee import InstanceClosedError

    bee, provider, worker, release, outcome = _blocked_sync(tmp_path)
    second_outcome: list[object] = []

    def run_second() -> None:
        try:
            second_outcome.append(bee.sync())
        except Exception as exc:
            second_outcome.append(exc)

    second = threading.Thread(target=run_second)
    second.start()
    for _ in range(3000):
        if bee._syncing == 2:
            break
        second.join(0.01)
    assert bee._syncing == 2
    closer = threading.Thread(target=bee.close)
    closer.start()
    second.join(60)
    provider.shutdown.assert_not_called()

    release.set()
    worker.join(60)
    closer.join(60)

    assert not second.is_alive()
    assert not closer.is_alive()
    assert isinstance(second_outcome[0], InstanceClosedError), second_outcome
    assert isinstance(outcome[0], InstanceClosedError), outcome
    provider.shutdown.assert_called_once()


def test_a_close_from_the_syncing_thread_releases_as_the_sync_ends(tmp_path):
    from lilbee import InstanceClosedError, Lilbee

    provider = instance_provider()
    bee = Lilbee(config=instance_config(tmp_path / "bee"), provider=provider)
    shutdowns_inside: list[int] = []

    async def closing_sync(*, cancel, **_kwargs):
        bee.close()
        shutdowns_inside.append(provider.shutdown.call_count)
        assert cancel.is_set()
        raise asyncio.CancelledError

    patched = mock.patch("lilbee.data.ingest.sync", closing_sync)
    with patched, pytest.raises(InstanceClosedError, match="was closed"):
        bee.sync()

    assert shutdowns_inside == [0]
    provider.shutdown.assert_called_once()


def test_a_cancel_that_is_not_a_close_stays_a_cancel(tmp_path):
    from lilbee import Lilbee

    bee = Lilbee(config=instance_config(tmp_path / "bee"), provider=instance_provider())

    async def cancelled_sync(**_kwargs):
        raise asyncio.CancelledError

    patched = mock.patch("lilbee.data.ingest.sync", cancelled_sync)
    with patched, pytest.raises(asyncio.CancelledError):
        bee.sync()
    bee.close()


@pytest.mark.parametrize("call", ["sync", "rebuild", "add"])
def test_a_close_stops_the_run_before_it_reads_the_other_files(tmp_path, call):
    from lilbee import InstanceClosedError

    bee, provider, worker, release, outcome = _blocked_sync(tmp_path, call)
    closer = threading.Thread(target=bee.close)
    closer.start()
    closer.join(0.5)

    release.set()
    worker.join(60)
    closer.join(60)

    assert not worker.is_alive()
    assert not closer.is_alive()
    assert isinstance(outcome[0], InstanceClosedError), outcome
    assert provider.embed.call_count < _NOTES


def test_a_close_after_the_last_file_still_ends_the_sync_with_the_error(tmp_path):
    from lilbee import InstanceClosedError, Lilbee

    bee = Lilbee(config=instance_config(tmp_path / "bee"), provider=instance_provider())
    write_note(bee.config.documents_dir, "note.md", "# Note\nWords of the note.")
    closer = threading.Thread(target=bee.close)
    store = bee.store
    optimize = store.optimize_sources

    def close_during_the_passes():
        closer.start()
        assert bee._closing.wait(30)
        optimize()

    patched = mock.patch.object(store, "optimize_sources", close_during_the_passes)
    with patched, pytest.raises(InstanceClosedError, match="closed during the sync"):
        bee.sync()
    closer.join(60)

    assert not closer.is_alive()


@pytest.mark.parametrize("semantic", [False, True])
def test_a_close_from_the_provider_during_a_sync_returns(tmp_path, semantic):
    from lilbee import InstanceClosedError, Lilbee

    provider = instance_provider()
    config = instance_config(tmp_path / "bee", semantic_chunking=semantic)
    bee = Lilbee(config=config, provider=provider)
    paragraphs = "\n\n".join(f"Paragraph {i} is about subject {i}." for i in range(8))
    write_note(bee.config.documents_dir, "note.txt", paragraphs)

    def embed(texts):
        bee.close()
        return fake_vectors(texts)

    provider.embed.side_effect = embed
    outcome: list[object] = []

    def run() -> None:
        try:
            outcome.append(bee.sync())
        except Exception as exc:
            outcome.append(exc)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(60)

    assert not worker.is_alive(), "the close and the sync wait for each other"
    assert isinstance(outcome[0], InstanceClosedError), outcome
    provider.shutdown.assert_called_once()


@pytest.mark.parametrize("call", ["sync", "rebuild", "add"])
def test_a_closed_instance_refuses_to_sync(tmp_path, call):
    from lilbee import InstanceClosedError, Lilbee

    bee = Lilbee(config=instance_config(tmp_path / "bee"), provider=instance_provider())
    source = write_note(tmp_path, "outside.md", "words")
    bee.close()
    arguments = ([source],) if call == "add" else ()

    with pytest.raises(InstanceClosedError, match="is closed"):
        getattr(bee, call)(*arguments)

    assert bee.config.linked_roots == {}
