"""lilbee's vision model exposed as a xberg custom OCR backend."""

from __future__ import annotations

import json
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from lilbee.app.services import get_services
from lilbee.core.client_text import for_client
from lilbee.core.config import active_config
from lilbee.data.extract.vision_gate import vision_gate, vision_slot_limit
from lilbee.data.types import MARKDOWN_MIME, OcrBackendName
from lilbee.providers.cut_pages import collect_cut_pages
from lilbee.runtime.cancellation import CancelSignal, TaskCancelledError
from lilbee.vision import resolve_ocr_prompt

from .caller import bind_caller

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    # OcrBackend types the config as the public xberg.OcrConfig; its
    # backend_options arrives as a JSON string at runtime (see _OcrConfigView).
    from xberg import ExtractedDocument, OcrBackendType, OcrConfig

# xberg doesn't propagate contextvars into process_image, so per-request state
# travels as this token in OcrConfig.backend_options and resolves via the registry.
_REQUEST_TOKEN_KEY = "req"  # noqa: S105  # JSON key name, not a secret
_ENDED_REQUEST = "The OCR request of this page has ended, so the page was not read."


def _call(fn: Callable[[], str]) -> str:
    """Run *fn*."""
    return fn()


@dataclass(frozen=True)
class OcrRequestContext:
    """Per-extraction state the backend needs but xberg won't carry for it.

    ``cancel_refused`` is set when the backend refuses a page because *cancel*
    is set. xberg wraps that refusal in its own error, so the extraction's
    caller reads this flag to tell a cancel from a file error. ``in_caller``
    runs a function under the library instance that made the context.
    ``ended`` is set when the request is over, and no page is read after it.
    ``cut_texts`` holds the kept text of each page the repeated-line guard cut.
    """

    timeout: float = 0.0
    cancel: CancelSignal | None = None
    token: str = field(default_factory=lambda: uuid.uuid4().hex)
    cancel_refused: threading.Event = field(default_factory=threading.Event)
    ended: threading.Event = field(default_factory=threading.Event)
    in_caller: Callable[[Callable[[], str]], str] = field(
        default_factory=lambda: bind_caller(_call)
    )
    cut_texts: list[str] = field(default_factory=list)


class _OcrRequestRegistry:
    """Token-keyed request contexts; lock-guarded (process_image runs on xberg threads)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_token: dict[str, OcrRequestContext] = {}

    def register(self, ctx: OcrRequestContext) -> None:
        with self._lock:
            self._by_token[ctx.token] = ctx

    def get(self, token: str | None) -> OcrRequestContext | None:
        if token is None:
            return None
        with self._lock:
            return self._by_token.get(token)

    def unregister(self, token: str) -> None:
        with self._lock:
            self._by_token.pop(token).ended.set()


ocr_requests = _OcrRequestRegistry()


@contextmanager
def ocr_request(
    *, timeout: float = 0.0, cancel: CancelSignal | None = None
) -> Generator[OcrRequestContext, None, None]:
    """Register a per-extraction context and yield it; its token goes in backend_options."""
    ctx = OcrRequestContext(timeout=timeout, cancel=cancel)
    ocr_requests.register(ctx)
    try:
        yield ctx
    finally:
        ocr_requests.unregister(ctx.token)


def backend_options_for(token: str) -> str:
    """The OcrConfig.backend_options JSON that carries a request token to process_image."""
    return json.dumps({_REQUEST_TOKEN_KEY: token})


class _OcrConfigView:
    """Typed reader over the xberg OcrConfig passed to process_image."""

    def __init__(self, config: OcrConfig) -> None:
        self._config = config

    @property
    def vlm_prompt(self) -> str | None:
        return self._config.vlm_prompt

    @property
    def names_a_request(self) -> bool:
        return _REQUEST_TOKEN_KEY in self._options

    @property
    def request_token(self) -> str | None:
        token = self._options.get(_REQUEST_TOKEN_KEY)
        return token if isinstance(token, str) else None

    @property
    def _options(self) -> dict[str, object]:
        """backend_options as a mapping; empty when it holds no JSON object."""
        options = self._config.backend_options
        if options is None:
            return {}
        try:
            decoded = json.loads(options)
        except json.JSONDecodeError:
            return {}
        # backend_options is free-form JSON; only lilbee's own object carries a token.
        return decoded if isinstance(decoded, dict) else {}


def _context_of(view: _OcrConfigView) -> OcrRequestContext:
    """The context of the request a page belongs to, or a new one if it names none.

    A page of a request that has ended is refused: a new context would read it
    with the provider of the process.
    """
    if not view.names_a_request:
        return OcrRequestContext()
    ctx = ocr_requests.get(view.request_token)
    if ctx is None:
        raise for_client(TaskCancelledError(_ENDED_REQUEST))
    return ctx


class _OcrFn(Protocol):
    # Positional-only so the provider's vision_ocr (named png_bytes) matches structurally.
    def __call__(
        self,
        image_bytes: bytes,
        model: str,
        prompt: str,
        /,
        *,
        timeout: float,
        cancel: CancelSignal | None,
    ) -> str: ...


def _lilbee_version() -> str:
    try:
        return version("lilbee")
    except PackageNotFoundError:
        return "0"


class VisionOcrBackend:
    """Routes xberg OCR calls to lilbee's vision model through the injected
    ``ocr_fn`` (single-image OCR) and ``model_ref_fn`` (the active vision model),
    one request per slot that ``slot_limit_fn`` reports."""

    def __init__(
        self,
        *,
        ocr_fn: _OcrFn,
        model_ref_fn: Callable[[], str],
        slot_limit_fn: Callable[[], int],
    ) -> None:
        self._ocr_fn = ocr_fn
        self._model_ref_fn = model_ref_fn
        self._slot_limit_fn = slot_limit_fn

    def name(self) -> str:
        return OcrBackendName.LILBEE_VISION

    def version(self) -> str:
        return _lilbee_version()

    def supported_languages(self) -> list[str]:
        return []

    def supports_language(self, lang: str) -> bool:
        return True

    def initialize(self) -> None: ...

    def shutdown(self) -> None: ...

    def backend_type(self) -> OcrBackendType:
        from xberg import OcrBackendType

        return OcrBackendType.CUSTOM

    def supports_table_detection(self) -> bool:
        return False

    def supports_document_processing(self) -> bool:
        return False

    def emits_structured_markdown(self) -> bool:
        # False keeps xberg's layout reconstruction (the validated path). The model
        # does emit markdown, so True is a valid optimization but changes OCR output.
        return False

    def process_image(self, image_bytes: bytes, config: OcrConfig) -> ExtractedDocument:
        # xberg passes a native OcrConfig and expects a native ExtractedDocument back.
        from xberg import ExtractedDocument

        view = _OcrConfigView(config)
        ctx = _context_of(view)
        text = ctx.in_caller(lambda: self._read(image_bytes, view.vlm_prompt, ctx))
        return ExtractedDocument(content=text, mime_type=MARKDOWN_MIME)

    def _read(self, image_bytes: bytes, vlm_prompt: str | None, ctx: OcrRequestContext) -> str:
        """The text of one page, read in one vision slot."""
        model = self._model_ref_fn()
        prompt = vlm_prompt or resolve_ocr_prompt(model)
        cancel = ctx.cancel
        try:
            if cancel is not None and cancel.is_set():
                raise TaskCancelledError
            with vision_gate.slot(self._slot_limit_fn, cancel):
                # The request can end while the page waits for its slot.
                if ctx.ended.is_set():
                    raise for_client(TaskCancelledError(_ENDED_REQUEST))
                with collect_cut_pages(ctx.cut_texts):
                    return self._ocr_fn(
                        image_bytes, model, prompt, timeout=ctx.timeout, cancel=cancel
                    )
        except TaskCancelledError:
            if cancel is not None and cancel.is_set():
                ctx.cancel_refused.set()
            raise

    def process_image_file(self, path: str, config: OcrConfig) -> ExtractedDocument:
        # OCR an image file by reading its bytes and delegating to process_image
        # (mirrors xberg's default OcrBackend::process_image_file).
        return self.process_image(Path(path).read_bytes(), config)

    def process_document(self, _path: str, _config: OcrConfig) -> ExtractedDocument:
        # Image-only backend: xberg only calls this when supports_document_processing()
        # is True, which it never is here, so document-level OCR is unreachable.
        raise NotImplementedError(
            "Document-level OCR is not supported by the lilbee vision backend"
        )


def _caller_ocr(
    image_bytes: bytes,
    model: str,
    prompt: str,
    /,
    *,
    timeout: float,
    cancel: CancelSignal | None,
) -> str:
    """Read one page with the provider of the calling instance."""
    provider = get_services().provider
    return provider.vision_ocr(image_bytes, model, prompt, timeout=timeout, cancel=cancel)


_registration_lock = threading.Lock()


def register_vision_backend() -> None:
    """Add the vision backend to xberg's OCR registry, once per process."""
    import xberg

    with _registration_lock:
        if OcrBackendName.LILBEE_VISION in xberg.list_ocr_backends():
            return
        xberg.register_ocr_backend(
            VisionOcrBackend(
                ocr_fn=_caller_ocr,
                model_ref_fn=lambda: active_config().vision_model,
                slot_limit_fn=lambda: vision_slot_limit(get_services().provider),
            )
        )
