"""Tests for the backend callbacks that keep the library instance that registered them."""

from __future__ import annotations

import contextvars
import gc
import threading
import weakref

import pytest

import lilbee.app.services as svc_mod
from lilbee.core.config import active_config, cfg, config_scope
from lilbee.data.extract.backends.caller import bind_caller, caller_key
from tests.conftest import make_mock_services


def _on_a_bare_thread(fn):
    """The result of *fn* on a thread with an empty context, as xberg calls a backend."""
    results = []
    empty = contextvars.Context()
    thread = threading.Thread(target=empty.run, args=(lambda: results.append(fn()),))
    thread.start()
    thread.join()
    return results[0]


def _seen() -> tuple[str, object]:
    return active_config().embedding_model, svc_mod.scoped_services()


@pytest.fixture
def instance_config(monkeypatch):
    monkeypatch.setattr(cfg, "embedding_model", "org/process-GGUF/process.gguf")
    return cfg.model_copy(update={"embedding_model": "org/own-GGUF/own.gguf"})


def test_outside_a_library_call_the_function_is_unchanged(instance_config):
    assert bind_caller(_seen) is _seen
    assert caller_key() is None


def test_a_bound_call_reads_the_instance_config_and_services_on_any_thread(instance_config):
    services = make_mock_services()
    with config_scope(instance_config), svc_mod.services_scope(services):
        bound = bind_caller(_seen)
    assert _on_a_bare_thread(_seen) == ("org/process-GGUF/process.gguf", None)
    assert _on_a_bare_thread(bound) == ("org/own-GGUF/own.gguf", services)


def test_a_bound_call_without_scoped_services_binds_the_config_alone(instance_config):
    with config_scope(instance_config):
        bound = bind_caller(_seen)
    assert _on_a_bare_thread(bound) == ("org/own-GGUF/own.gguf", None)


def test_a_bound_call_keeps_no_services_alive(instance_config):
    services = make_mock_services()
    gone = weakref.ref(services)
    with config_scope(instance_config), svc_mod.services_scope(services):
        bound = bind_caller(_seen)
    del services
    gc.collect()
    assert gone() is None
    assert callable(bound)


def test_a_bound_call_whose_services_are_gone_is_refused(instance_config):
    services = make_mock_services()
    ran: list[bool] = []
    with config_scope(instance_config), svc_mod.services_scope(services):
        bound = bind_caller(lambda: ran.append(True))
    del services
    gc.collect()
    with pytest.raises(RuntimeError, match="is gone"):
        bound()
    assert ran == []


def test_a_bound_call_passes_its_arguments_on(instance_config):
    with config_scope(instance_config):
        bound = bind_caller(lambda a, b=0: (a, b))
    assert bound(1, b=2) == (1, 2)


def test_each_library_services_has_its_own_key(instance_config):
    with config_scope(instance_config):
        with svc_mod.services_scope(make_mock_services()):
            first = caller_key()
        with svc_mod.services_scope(make_mock_services()):
            second = caller_key()
    assert first != second


def test_each_library_config_has_its_own_key(instance_config):
    other = instance_config.model_copy()
    with config_scope(instance_config):
        first = caller_key()
    with config_scope(other):
        second = caller_key()
    assert None not in (first, second)
    assert first != second
