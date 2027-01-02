"""Routing provider: prefix-based dispatch between the SDK backend and the local engine."""

from __future__ import annotations

import contextlib
import logging
import threading
from collections.abc import Callable, Hashable, Mapping
from typing import TYPE_CHECKING, Any, Literal, overload

from lilbee.app.engine_choice import resolve_engines
from lilbee.core.client_text import for_client, full_text
from lilbee.core.config import active_config
from lilbee.core.health_warnings import HealthWarning, WarningCode
from lilbee.core.vectors import Vector
from lilbee.providers.base import (
    ChatMessage,
    ChatResult,
    ChatStreamItem,
    ChatToolResult,
    ClosableIterator,
    LLMProvider,
    ProviderError,
    require_role_ref,
)
from lilbee.providers.factory import create_sdk_provider
from lilbee.providers.fleet.binary import EngineSource
from lilbee.providers.fleet.engines.choice import EngineAssignment, EngineName, NoEngineError
from lilbee.providers.fleet.engines.llama_build import server_build
from lilbee.providers.local_servers.spec import LocalServerSpec
from lilbee.providers.model_ref import ProviderModelRef, parse_model_ref
from lilbee.providers.roles import ROLE_REGISTRY, ChatModelAdopt, RoleState, WorkerRole
from lilbee.providers.serving import (
    ServingEngine,
    assigned_adapter,
    log_name,
    serving_engine,
)
from lilbee.runtime.cancellation import CancelSignal

if TYPE_CHECKING:
    from lilbee.providers.fleet.gpu_backends.process_memory import HeldMemory
    from lilbee.providers.fleet.launch import CtxStep
    from lilbee.providers.fleet.placement import LowFreeMemory
    from lilbee.providers.sdk_llm_provider import SdkLLMProvider
    from lilbee.providers.warm_progress import WarmProgress

log = logging.getLogger(__name__)


def _models_leave_llama_server_idle(engines: EngineAssignment) -> bool:
    """Whether models are configured and none of them runs on llama-server."""
    config = active_config()
    runs_there: list[bool] = []
    for role, choice in engines.choices.items():
        ref = str(getattr(config, ROLE_REGISTRY[role].config_field))
        if ref:
            local = not parse_model_ref(ref).is_remote
            runs_there.append(local and choice.name is EngineName.LLAMA)
    return bool(runs_there) and not any(runs_there)


def _outdated_engine(engines: EngineAssignment) -> list[HealthWarning]:
    """The warning for an engine older than the pinned build.

    A file the user chose with LILBEE_LLAMA_SERVER_PATH raises no unprompted warning.
    """
    if _models_leave_llama_server_idle(engines):
        return []
    build = server_build()
    if build is None or build.source is EngineSource.OVERRIDE or build.description is None:
        return []
    return [
        HealthWarning(
            code=WarningCode.ENGINE_OUTDATED, message=build.description, remedy=build.remedy
        )
    ]


class RoutingProvider(LLMProvider):
    """Dispatches calls based on the model ref prefix.

    ``ollama/``, ``openai/``, ``anthropic/``, ``gemini/`` go to the SDK
    provider. Other refs (the HuggingFace ``<org>/<repo>/<file>.gguf``
    shape) go to the local llama-server engine, which resolves them against the native
    registry. A registry miss surfaces the native ProviderError
    unchanged, rather than silently falling through to a remote backend.
    """

    def __init__(
        self,
        *,
        hold_warm: bool = False,
        config_refresh: Callable[[], None] | None = None,
        held_writes: Callable[[], Mapping[str, object]] | None = None,
        followed_keys: Callable[[], frozenset[str]] | None = None,
        adopt_chat_model: ChatModelAdopt | None = None,
    ) -> None:
        self._noticed: dict[WorkerRole, str] = {}
        self._unread: dict[WorkerRole, str] = {}
        self._local: LLMProvider | None = None
        self._sdk_provider: SdkLLMProvider | None = None
        # Carried until the local fleet is lazily built, so a provider created for
        # an interactive session hands that down to the FleetProvider it composes.
        self._hold_warm = hold_warm
        self._config_refresh = config_refresh
        self._held_writes = held_writes
        self._followed_keys = followed_keys
        self._adopt_chat_model = adopt_chat_model
        # Guards both lazy inits so two concurrent first-callers on the shared
        # daemon don't each build a backend and leak the loser. (Construction is
        # cheap field init; FleetProvider defers the role-server spawn to first
        # use and single-flights it internally, so this lock is the singleton
        # guard, not the spawn guard.)
        self._init_lock = threading.Lock()

    def _get_local(self) -> LLMProvider:
        if self._local is None:
            # FleetProvider composes the llama-server stack; its role servers
            # spawn lazily on first use, not here. Double-checked under
            # _init_lock so only the first concurrent caller builds it.
            with self._init_lock:
                if self._local is None:
                    from lilbee.providers.fleet.provider import FleetProvider

                    self._local = FleetProvider(
                        hold_warm=self._hold_warm,
                        config_refresh=self._config_refresh,
                        held_writes=self._held_writes,
                        followed_keys=self._followed_keys,
                        adopt_chat_model=self._adopt_chat_model,
                    )
        return self._local

    def _get_sdk_provider(self) -> SdkLLMProvider:
        if self._sdk_provider is None:
            with self._init_lock:
                if self._sdk_provider is None:
                    self._sdk_provider = create_sdk_provider()
        return self._sdk_provider

    def _pick_backend(self, ref: ProviderModelRef) -> LLMProvider:
        """Pick the backend for *ref* purely by prefix."""
        if ref.is_remote:
            return self._get_sdk_provider()
        return self._get_local()

    def _log_served(self, role: WorkerRole, model: str, served: ServingEngine) -> None:
        """Name the engine that serves this request."""
        log.info(
            "served by engine=%s version=%s build=%s role=%s model=%s",
            served.engine,
            served.version,
            served.build,
            role.value,
            log_name(model),
        )
        if not served.unread:
            self._unread.pop(role, None)
        elif self._unread.get(role) != served.unread:
            self._unread[role] = served.unread
            log.warning(
                "Cannot read the pin of engine %s, reporting it unknown: %s",
                served.engine,
                served.unread,
            )

    def _warn_once(self, role: WorkerRole, engines: EngineAssignment) -> None:
        """Log why *role* did not get the engine asked for, once for each notice text."""
        choice = engines.choices[role]
        notice = None if choice.notice is None else full_text(choice.notice)
        if notice is not None and self._noticed.get(role) != notice:
            shown = notice in self._noticed.values()
            self._noticed[role] = notice
            if not shown:
                log.warning("%s", notice)

    def _announce(self, role: WorkerRole, ref: ProviderModelRef) -> None:
        """Log what serves *role*, and refuse a local run when it has no engine."""
        engines = resolve_engines(active_config(), (role,))
        self._warn_once(role, engines)
        adapter = assigned_adapter(engines, role)
        self._log_served(role, ref.raw, serving_engine(ref.raw, adapter))
        if not ref.is_remote:
            engines.for_role(role)

    def embed(self, texts: list[str]) -> list[Vector]:
        ref = parse_model_ref(require_role_ref(active_config().embedding_model, WorkerRole.EMBED))
        self._announce(WorkerRole.EMBED, ref)
        return self._pick_backend(ref).embed(texts)

    def embed_count_key(self) -> Hashable | None:
        """The configured embedder and the local servers that count for it."""
        local = self._local_embedder()
        served = None if local is None else local.embed_count_key()
        return None if served is None else (active_config().embedding_model, served)

    def count_tokens(self, text: str) -> int:
        ref = parse_model_ref(require_role_ref(active_config().embedding_model, WorkerRole.EMBED))
        return self._pick_backend(ref).count_tokens(text)

    def count_chat_text_tokens(self, text: str, cancel: CancelSignal | None = None) -> int | None:
        """Count on the backend the chat ref routes to; a remote backend has no tokenizer."""
        ref = parse_model_ref(require_role_ref(active_config().chat_model, WorkerRole.CHAT))
        return self._pick_backend(ref).count_chat_text_tokens(text, cancel)

    def count_chat_prompt_tokens(
        self,
        messages: list[ChatMessage],
        *,
        options: dict[str, Any] | None = None,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> int:
        """Count on the backend the chat ref routes to, same rules as :meth:`chat`."""
        chat_model = model or active_config().chat_model
        ref = parse_model_ref(require_role_ref(chat_model, WorkerRole.CHAT))
        return self._pick_backend(ref).count_chat_prompt_tokens(
            messages, options=options, model=model, tools=tools, tool_choice=tool_choice
        )

    def estimate_chat_tokens(self, text: str, *, model: str | None = None) -> int:
        """Estimate on the backend the chat ref routes to, same rules as :meth:`chat`."""
        chat_model = model or active_config().chat_model
        ref = parse_model_ref(require_role_ref(chat_model, WorkerRole.CHAT))
        return self._pick_backend(ref).estimate_chat_tokens(text, model=model)

    @overload
    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        stream: Literal[False] = False,
        options: dict[str, Any] | None = None,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        internal: bool = False,
        cancel: CancelSignal | None = None,
    ) -> ChatResult: ...

    @overload
    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        stream: Literal[True],
        options: dict[str, Any] | None = None,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        internal: bool = False,
        cancel: CancelSignal | None = None,
    ) -> ClosableIterator[ChatStreamItem]: ...

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        stream: bool = False,
        options: dict[str, Any] | None = None,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        internal: bool = False,
        cancel: CancelSignal | None = None,
    ) -> ChatResult | ClosableIterator[ChatStreamItem]:
        chat_model = model or active_config().chat_model
        ref = parse_model_ref(require_role_ref(chat_model, WorkerRole.CHAT))
        self._announce(WorkerRole.CHAT, ref)
        backend = self._pick_backend(ref)
        # Split on stream so each call resolves to a specific overload; the
        # base impl signature accepts bool but the @overloads on the LLMProvider
        # Protocol require Literal narrowing at the boundary.
        if stream:
            return backend.chat(
                messages,
                stream=True,
                options=options,
                model=model,
                tools=tools,
                tool_choice=tool_choice,
                internal=internal,
                cancel=cancel,
            )
        return backend.chat(
            messages,
            stream=False,
            options=options,
            model=model,
            tools=tools,
            tool_choice=tool_choice,
            internal=internal,
            cancel=cancel,
        )

    def supports_tools(self, model_ref: str) -> bool:
        """Delegate the tool-capability probe to the backend the ref routes to."""
        resolved = model_ref or active_config().chat_model
        if not resolved:
            return False  # no model configured: nothing to advertise tools
        return self._pick_backend(parse_model_ref(resolved)).supports_tools(resolved)

    def chat_with_tools(
        self,
        messages: list[dict[str, str]],
        *,
        tools: list[dict[str, Any]],
        tool_choice: str | dict[str, Any] | None = None,
        options: dict[str, Any] | None = None,
        model: str | None = None,
        internal: bool = False,
        cancel: CancelSignal | None = None,
    ) -> ChatToolResult:
        """Dispatch a tool-enabled chat turn to the backend the ref routes to."""
        chat_model = model or active_config().chat_model
        ref = parse_model_ref(require_role_ref(chat_model, WorkerRole.CHAT))
        self._announce(WorkerRole.CHAT, ref)
        backend = self._pick_backend(ref)
        return backend.chat_with_tools(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            options=options,
            model=model,
            internal=internal,
            cancel=cancel,
        )

    def vision_ocr(
        self,
        png_bytes: bytes,
        model: str,
        prompt: str = "",
        *,
        timeout: float | None = None,
        cancel: CancelSignal | None = None,
    ) -> str:
        """Dispatch by ``model``'s ref prefix, same rules as :meth:`chat`."""
        ref = parse_model_ref(model)
        self._announce(WorkerRole.VISION, ref)
        backend = self._pick_backend(ref)
        return backend.vision_ocr(png_bytes, model, prompt, timeout=timeout, cancel=cancel)

    def vision_slot_capacity(self) -> int | None:
        """Delegate to the local fleet, but never build it just to size the fan-out."""
        return self._local.vision_slot_capacity() if self._local is not None else None

    def list_models(self, *, server: LocalServerSpec | None = None) -> list[str]:
        """Return the union of native and SDK-visible models, or the names *server* lists.

        Both halves are wrapped so an unreachable remote backend or a
        missing native registry does not mask the other. The native half reads
        the registry and builds no local engine.
        """
        from lilbee.providers.fleet.provider import installed_model_refs

        native: set[str] = set()
        if server is None:
            with contextlib.suppress(Exception):
                native = set(installed_model_refs())
        sdk = self._get_sdk_provider()
        if not sdk.available():
            return sorted(native)
        try:
            remote = set(sdk.list_models(server=server))
        except Exception:
            return sorted(native)
        return sorted(native | remote)

    def list_chat_models(self, provider: str) -> list[str]:
        """Delegate to the SDK backend; the native engine has no catalog."""
        sdk = self._get_sdk_provider()
        if not sdk.available():
            return []
        return sdk.list_chat_models(provider)

    def pull_model(self, model: str, *, on_progress: Callable[..., Any] | None = None) -> None:
        """Pull via the SDK backend if installed, otherwise raise."""
        sdk = self._get_sdk_provider()
        if not sdk.available():
            raise for_client(
                ProviderError(f"Cannot pull model '{model}': no pull-capable backend available")
            )
        sdk.pull_model(model, on_progress=on_progress)

    def show_model(self, model: str) -> dict[str, Any] | None:
        """Show model info from the backend selected by the ref prefix."""
        return self._pick_backend(parse_model_ref(model)).show_model(model)

    def get_capabilities(self, model: str) -> list[str]:
        """Return capability tags from the backend selected by the ref prefix."""
        return self._pick_backend(parse_model_ref(model)).get_capabilities(model)

    def rerank(self, query: str, candidates: list[str]) -> list[float]:
        """Dispatch rerank to the backend that owns ``cfg.reranker_model``.

        The ref routes by the rule embed uses: a local ref goes to the local
        engine, which raises when no engine serves rerank; a remote ref goes
        through the SDK provider. Raises ``ProviderError`` when
        ``cfg.reranker_model`` is empty or the selected backend does not
        support reranking.
        """
        if not active_config().reranker_model:
            raise ProviderError("No reranker configured. Set cfg.reranker_model first.")
        ref = parse_model_ref(active_config().reranker_model)
        self._announce(WorkerRole.RERANK, ref)
        if not ref.is_remote:
            return self._get_local().rerank(query, candidates)
        sdk = self._get_sdk_provider()
        if not sdk.supports_rerank():
            raise ProviderError(
                f"Cannot rerank with '{active_config().reranker_model}': "
                "hosted rerank backend not available. "
                "Install the 'providers' extra to enable hosted reranking."
            )
        return sdk.rerank(query, candidates)

    def supports_rerank(self) -> bool:
        """Capability probe: can the routed backend rerank if configured?

        Pure capability check, NOT "a reranker is currently active". An
        empty ``cfg.reranker_model`` returns ``True`` so the settings UI
        keeps the picker visible; callers that need to know whether
        reranking is actually configured must check ``bool(cfg.reranker_model)``
        separately. Delegates to the backend that would handle the
        configured model when one is set.
        """
        model = active_config().reranker_model
        if not model:
            return True
        if not parse_model_ref(model).is_remote:
            return self._get_local().supports_rerank()
        return self._get_sdk_provider().supports_rerank()

    def shutdown(self) -> None:
        """Shut down sub-providers to release resources."""
        if self._local is not None:
            self._local.shutdown()
        if self._sdk_provider is not None:
            self._sdk_provider.shutdown()

    def stop_waiting(self) -> None:
        """Forward to the native side only; the SDK side has no work to wait on."""
        if self._local is not None:
            self._local.stop_waiting()

    def warm_up_pool(self) -> None:
        """Forward to the native side; the SDK side has no servers to warm.

        Lazily constructs the local engine if it isn't already up so
        eager-start during ``Services`` boot still warms the configured
        native roles, even when the user hasn't issued a chat call yet.
        """
        self._get_local().warm_up_pool()

    def reload_role(self, role: WorkerRole, *, wait: bool = False) -> None:
        """Forward to the native engine; the SDK side has no per-role servers."""
        if self._local is not None:
            self._local.reload_role(role, wait=wait)

    def reload_notice(self) -> str | None:
        """The reload notice of the native engine, or None when none exists."""
        return None if self._local is None else self._local.reload_notice()

    def chat_write_refusal(self) -> str | None:
        """The answer of the native engine, or None when none exists."""
        return None if self._local is None else self._local.chat_write_refusal()

    def replan_fleet(self, *, wait: bool = False) -> None:
        """Forward to the native engine; the SDK side has no GPU placement."""
        if self._local is not None:
            self._local.replan_fleet(wait=wait)

    def role_ready(self, role: WorkerRole) -> bool:
        """Whether *role* can serve a request right now.

        A role whose configured ref routes to the SDK backend needs no local
        server, so it is always ready; the local fleet's readiness is
        irrelevant to it. A native ref with no local engine built yet cannot
        serve a token, so it reports not-ready (without building the engine);
        health's ``chat_ready`` and the cold-start waits all rely on this
        being positive readiness, not reachability.
        """
        if self._role_routes_remote(role):
            return True
        if self._local is None:
            return False
        return self._local.role_ready(role)

    def role_state(self, role: WorkerRole) -> RoleState:
        """Where *role* stands, without building the local engine."""
        try:
            if self._role_routes_remote(role):
                return RoleState.REMOTE
            resolve_engines(active_config(), (role,)).for_role(role)
        except NoEngineError:
            return RoleState.NO_ENGINE
        except ValueError:  # the config rejects the model ref
            return RoleState.FAILED
        if self._local is None:
            return RoleState.NOT_STARTED
        return self._local.role_state(role)

    @staticmethod
    def _role_routes_remote(role: WorkerRole) -> bool:
        """Whether *role*'s configured model ref dispatches to the SDK backend."""
        ref = str(getattr(active_config(), ROLE_REGISTRY[role].config_field))
        return bool(ref) and parse_model_ref(ref).is_remote

    def max_concurrent_chats(self) -> int:
        """Chat concurrency of the local engine; 1 until one exists."""
        if self._local is None:
            return 1
        return self._local.max_concurrent_chats()

    def served_chat_ctx(self) -> int | None:
        """Per-slot chat context of the local engine, or None when none exists."""
        if self._local is None:
            return None
        return self._local.served_chat_ctx()

    def served_chat_ctx_steps(self) -> tuple[CtxStep, ...]:
        """The steps that lowered the local engine's chat window; empty when none exists."""
        if self._local is None:
            return ()
        return self._local.served_chat_ctx_steps()

    def served_chat_slots(self) -> int | None:
        """Chat batching slots of the local engine, or None when none exists."""
        if self._local is None:
            return None
        return self._local.served_chat_slots()

    def _local_embedder(self) -> LLMProvider | None:
        """The local engine when it serves the configured embedder, else None."""
        ref = active_config().embedding_model
        if not ref or parse_model_ref(ref).is_remote:
            return None
        return self._get_local()

    def embed_token_cap(self, *, known_only: bool = False) -> int | None:
        """Embed token cap of the local engine; None for a remote or unset embedder."""
        local = self._local_embedder()
        return None if local is None else local.embed_token_cap(known_only=known_only)

    def embed_train_window(self) -> int | None:
        """The local embedding model's own window; None for a remote or unset embedder."""
        local = self._local_embedder()
        return None if local is None else local.embed_train_window()

    def health_warnings(self) -> list[HealthWarning]:
        """Engine fallbacks, an outdated engine, and the local engine's degradations."""
        engines = resolve_engines(active_config())
        outdated = _outdated_engine(engines)
        return [*self._engine_fallbacks(engines), *outdated, *self._local_warnings()]

    def _engine_fallbacks(self, engines: EngineAssignment) -> list[HealthWarning]:
        """One warning for each distinct reason an engine choice did not hold.

        While a reload runs or after one failed, the live choice may not be what the
        server holds, so a warning says that before the engine warnings. Roles that
        share one reason share one warning.
        """
        notice = self.reload_notice()
        warnings = [] if notice is None else [notice]
        # Two reasons with the same words for a client can differ on the terminal.
        warnings.extend(
            {
                full_text(choice.notice): choice.notice
                for choice in engines.choices.values()
                if choice.notice is not None
            }.values()
        )
        return [HealthWarning(code=WarningCode.ENGINE_FALLBACK, message=m) for m in warnings]

    def _local_warnings(self) -> list[HealthWarning]:
        """Serving degradations of the local engine; the embed warning needs a local embedder."""
        local = self._local_embedder()
        if local is not None:
            return local.health_warnings()
        if self._local is None:
            return []
        return [
            w
            for w in self._local.health_warnings()
            if w.code != WarningCode.EMBED_WINDOW_BELOW_CHUNK
        ]

    def held_by_role(self) -> dict[WorkerRole, HeldMemory | None]:
        """What the OS says each local engine role holds; empty before the engine exists."""
        if self._local is None:
            return {}
        return self._local.held_by_role()

    def low_memory(self) -> dict[WorkerRole, LowFreeMemory]:
        """What the local engine started short of memory; empty before the engine exists."""
        if self._local is None:
            return {}
        return self._local.low_memory()

    def chat_prefill_progress(self) -> tuple[int, int] | None:
        """Chat prefill progress of the local engine, or None when none exists."""
        if self._local is None:
            return None
        return self._local.chat_prefill_progress()

    def warm_pending(self) -> bool:
        """Whether the local engine's warm is pending; False when none exists yet."""
        if self._local is None:
            return False
        return self._local.warm_pending()

    def warm_progress(self) -> WarmProgress | None:
        """Cold-load progress of the local engine, or None when none exists yet."""
        if self._local is None:
            return None
        return self._local.warm_progress()

    def add_spawn_listener(
        self,
        *,
        on_spawning: Callable[[WorkerRole], None] | None = None,
        on_spawned: Callable[[WorkerRole], None] | None = None,
    ) -> None:
        """Register on the native engine so its server spawns reach the TUI.

        Builds the local engine if it isn't up yet so the listener is attached
        before the first spawn, matching ``warm_up_pool``'s eager construction.
        """
        self._get_local().add_spawn_listener(on_spawning=on_spawning, on_spawned=on_spawned)

    def add_low_memory_listener(
        self, listener: Callable[[WorkerRole, LowFreeMemory], None]
    ) -> None:
        """Register on the native engine, built here if it is not up yet."""
        self._get_local().add_low_memory_listener(listener)
