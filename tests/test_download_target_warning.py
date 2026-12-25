"""A pull warning from the task bar's download reaches the user as a warning toast."""

from __future__ import annotations

import pytest
from textual.app import ComposeResult
from textual.widgets import Static

from lilbee.app.models import PullResult, PullStatus
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.types import ModelTask
from lilbee.core.config import cfg
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import LilbeeAppHost

_WARNING = "Could not check acme/vl-GGUF for a vision projector. Run the pull again."


def _model() -> CatalogModel:
    return CatalogModel(
        hf_repo="acme/vl-GGUF",
        gguf_filename="model.gguf",
        size_gb=1.0,
        min_ram_gb=2.0,
        description="",
        featured=False,
        downloads=0,
        task=ModelTask.CHAT,
    )


class _App(LilbeeAppHost):
    def compose(self) -> ComposeResult:
        yield Static("host")


@pytest.mark.parametrize(
    ("warning", "expected"),
    [(_WARNING, [(_WARNING, "warning")]), (None, [])],
)
async def test_download_shows_the_pull_warning_as_a_warning_toast(
    monkeypatch: pytest.MonkeyPatch, warning: str | None, expected: list[tuple[str, str]]
) -> None:
    result = PullResult(
        model="acme/vl-GGUF", source="native", status=PullStatus.OK, warning=warning
    )
    monkeypatch.setattr("lilbee.app.models.pull_model_data", lambda *a, **kw: result)
    # A set chat model, so the finished download adds no toast of its own.
    monkeypatch.setattr(cfg, "chat_model", "acme/set-GGUF/set.gguf")
    async with _App().run_test(size=(120, 40)) as pilot:
        toasts: list[tuple[str, str]] = []
        monkeypatch.setattr(
            pilot.app,
            "notify",
            lambda message, *, severity="information", **_kw: toasts.append(
                (str(message), severity)
            ),
        )
        pilot.app.task_bar.start_download(_model())
        await wait_until(pilot, lambda: not pilot.app.task_bar.queue.active_tasks, max_pauses=100)
        await wait_until(pilot, lambda: bool(toasts), max_pauses=20)
        assert toasts == expected


class _Reporter:
    """The slice of the task reporter a download target writes to."""

    def __init__(self) -> None:
        self.updates: list[tuple[float, str]] = []

    def update(self, progress: float, detail: str = "") -> None:
        self.updates.append((progress, detail))

    def is_set(self) -> bool:
        return False


def test_a_failed_attempt_shows_in_the_task_detail_at_the_current_percent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from lilbee.catalog.models import DownloadProgress
    from lilbee.cli.tui.widgets.task_bar_controller import _download_target

    def _pull(*_a: object, on_update, on_retry, **_kw: object) -> PullResult:
        on_update(DownloadProgress(percent=40.0, detail="400 MB / 1 GB", is_cache_hit=False))
        on_retry("timed out. Attempt 1 of 6 failed; trying again.")
        return PullResult(model="acme/vl-GGUF", source="native", status=PullStatus.OK)

    monkeypatch.setattr("lilbee.app.models.pull_model_data", _pull)
    reporter = _Reporter()

    _download_target(reporter, _model())  # type: ignore[arg-type]

    name = _model().display_name
    assert reporter.updates == [
        (40.0, f"{name}: 400 MB / 1 GB"),
        (40.0, f"{name}: timed out. Attempt 1 of 6 failed; trying again."),
    ]
