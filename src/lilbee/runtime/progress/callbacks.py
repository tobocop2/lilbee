"""Progress callback protocol and no-op default."""

from collections.abc import Callable

from lilbee.runtime.progress.types import (
    AnalyzeEvent,
    BatchProgressEvent,
    ConceptEvent,
    CrawlDoneEvent,
    CrawlPageEvent,
    CrawlPageFailedEvent,
    CrawlStartEvent,
    EmbedEvent,
    EngineLoadEvent,
    EventType,
    ExtractEvent,
    FileDoneEvent,
    FileStartEvent,
    LibraryUpgradeEvent,
    OcrStartEvent,
    PlanProgressEvent,
    SetupDoneEvent,
    SetupProgressEvent,
    SetupStartEvent,
    SyncDoneEvent,
    SyncWaitEvent,
    WikiPageEvent,
    WikiPhaseEvent,
)

ProgressEvent = (
    FileStartEvent
    | FileDoneEvent
    | BatchProgressEvent
    | PlanProgressEvent
    | ExtractEvent
    | OcrStartEvent
    | EmbedEvent
    | SyncDoneEvent
    | SyncWaitEvent
    | EngineLoadEvent
    | CrawlStartEvent
    | CrawlPageEvent
    | CrawlPageFailedEvent
    | CrawlDoneEvent
    | SetupStartEvent
    | SetupProgressEvent
    | SetupDoneEvent
    | WikiPhaseEvent
    | WikiPageEvent
    | AnalyzeEvent
    | ConceptEvent
    | LibraryUpgradeEvent
)

DetailedProgressCallback = Callable[[EventType, ProgressEvent], None]


def noop_callback(event_type: EventType, data: ProgressEvent) -> None:
    """Default no-op callback: discards all events."""
