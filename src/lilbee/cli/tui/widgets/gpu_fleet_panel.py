"""Live GPU fleet panel widget for the Fleet view.

Renders per-card utilization and VRAM bars styled via rose-pine theme tokens and
refreshes on a ~1 s interval.  The probe runs off the UI thread so the
event loop is never blocked by the nvidia-smi subprocess.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from textual import work
from textual.content import Content
from textual.screen import Screen
from textual.timer import Timer
from textual.widgets import Static

from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.thread_safe import call_from_thread
from lilbee.providers.fleet.gpu_stats import GpuStat, intel_util_hint, probe_gpu_stats

if TYPE_CHECKING:
    from lilbee.providers.fleet.gpu_backends import IntelUtilHint
    from lilbee.providers.fleet.gpu_stats import DeviceLike

log = logging.getLogger(__name__)

_CSS_FILE = Path(__file__).parent / "gpu_fleet_panel.tcss"

# A role badge is text, or content a caller styled itself (for example with an engine mark).
Badge = str | Content

# Bar render constants. Fill/track glyphs come from msg.progress_bar_glyphs()
# at render time: block elements where the terminal tiles them, box-drawing
# elsewhere.
_BAR_WIDTH = 16  # cells per bar
_BULLET = "●"  # colored dot before card label

# Utilization thresholds (%)
_UTIL_WARM = 40
_UTIL_HOT = 80

# VRAM saturation threshold (fraction)
_VRAM_HIGH = 0.85

# Temperature threshold (°C) above which temp is shown in error color
_TEMP_HOT = 75

# Refresh interval
_TICK_INTERVAL_S = 1.0

_GIB = 1024**3


# Shown as the util reading when utilization_pct is None
_UTIL_DASH = " -- "

# Rich color used when a theme token is absent (renders in terminal default)
_COLOR_FALLBACK = "default"

# Badge role/model separator
_BADGE_SEP = " - "


def _theme_color(theme: dict[str, str], token: str) -> str:
    """Resolve a theme token to a Rich color, falling back to terminal default."""
    return theme.get(token, _COLOR_FALLBACK)


def _heat_color(utilization_pct: int, theme: dict[str, str]) -> str:
    """Theme-token heat color keyed on utilization percentage."""
    if utilization_pct < _UTIL_WARM:
        return _theme_color(theme, "success")
    if utilization_pct < _UTIL_HOT:
        return _theme_color(theme, "warning")
    return _theme_color(theme, "error")


def _bar(fraction: float, width: int, fill_color: str, track_color: str) -> str:
    """Render a filled bar with a track for the remainder."""
    fill, track = msg.progress_bar_glyphs()
    clamped = max(0.0, min(1.0, fraction))
    filled = round(clamped * width)
    return f"[{fill_color}]{fill * filled}[/][{track_color}]{track * (width - filled)}[/]"


def _badge_content(badge: str, secondary: str, muted: str) -> Content:
    """The "role - model" badge as literal text: role in secondary, model in muted."""
    if _BADGE_SEP in badge:
        role_part, model_part = badge.split(_BADGE_SEP, 1)
        return Content.assemble((role_part, secondary), (f"{_BADGE_SEP}{model_part}", muted))
    return Content.styled(badge, secondary)


def _render_row(
    s: GpuStat,
    label: str,
    badge: Badge,
    theme: dict[str, str],
) -> Content:
    """Render one GPU as a single table row: bullet, label, util bar, vram bar, badge."""
    muted = _theme_color(theme, "text-muted")
    secondary = _theme_color(theme, "secondary")
    foreground = _theme_color(theme, "foreground")
    panel_color = _theme_color(theme, "panel")
    primary = _theme_color(theme, "primary")
    error = _theme_color(theme, "error")

    used_bytes = s.total_bytes - s.free_bytes
    vram_frac = used_bytes / s.total_bytes if s.total_bytes else 0.0
    used_gib = used_bytes / _GIB
    total_gib = s.total_bytes / _GIB
    vram_color = error if vram_frac >= _VRAM_HIGH else primary

    if s.utilization_pct is not None:
        heat = _heat_color(s.utilization_pct, theme)
        dot_color = heat
        util_bar = _bar(s.utilization_pct / 100, _BAR_WIDTH, heat, panel_color)
        util_pct = f"[{heat}]{s.utilization_pct:>3}%[/]"
    else:
        dot_color = muted
        util_bar = f"[{panel_color}]{msg.progress_bar_glyphs()[1] * _BAR_WIDTH}[/]"
        util_pct = f"[{muted}]{_UTIL_DASH}[/]"

    vram_bar = _bar(vram_frac, _BAR_WIDTH, vram_color, panel_color)
    vram_value = f"{used_gib:>5.1f}/{total_gib:>2.0f}G"
    if not s.total_bytes:
        vram_value = _UTIL_DASH.rjust(len(vram_value))
    vram_txt = f"[{muted}]{vram_value}[/]"
    row = Content.from_markup(
        f"  [{dot_color}]{_BULLET}[/] [bold {foreground}]{label:<6}[/]"
        f" {util_bar} {util_pct}  {vram_bar} {vram_txt}"
    )
    if not badge:
        return row
    if isinstance(badge, Content):
        return Content.assemble(row, "  ", badge)
    return Content.assemble(row, "  ", _badge_content(badge, secondary, muted))


def _render_stats(
    stats: dict[int, GpuStat],
    labels: dict[int, str],
    roles: dict[int, Badge],
    theme: dict[str, str],
    *,
    probed: bool,
) -> Content:
    """Build the unified GPU table (one row per GPU) from a stat snapshot.

    With no stats, ``probed`` picks the placeholder: the empty-GPUs text only
    once the device probe has completed, else the probing placeholder so a cold
    start never flashes '(no GPUs detected)' before the first device list lands.
    """
    if not stats:
        muted = _theme_color(theme, "text-muted")
        text = msg.FLEET_NO_GPUS if probed else msg.FLEET_GPU_PROBING
        return Content.styled(f"  {text}", muted)
    return Content("\n").join(
        _render_row(stats[idx], labels.get(idx, f"GPU{idx}"), roles.get(idx, ""), theme)
        for idx in sorted(stats)
    )


class GpuFleetPanel(Static):
    """Live GPU utilization and VRAM panel, refreshed every ~1 s.

    Mount on any Screen or Widget; devices must be set via `set_devices`
    before the first tick fires meaningful data.
    """

    DEFAULT_CSS: ClassVar[str] = _CSS_FILE.read_text(encoding="utf-8")

    def __init__(self) -> None:
        # Initial content is the probing state, not FLEET_NO_GPUS, so a multi-GPU
        # box doesn't flash the empty state while the first sample is in flight.
        super().__init__(f"  {msg.FLEET_GPU_PROBING}", id="gpu-fleet-panel")
        self._devices: Sequence[DeviceLike] = []
        self._labels: dict[int, str] = {}
        self._roles: dict[int, Badge] = {}
        self._timer: Timer | None = None
        # Single-flight: True while a probe worker is running, so a probe
        # slower than the tick interval skips ticks instead of stacking
        # threads (and their nvidia-smi subprocesses) without bound.
        self._probing = False
        # False until the parent device probe reports its result via set_devices;
        # gates the empty-GPUs text so a cold start holds the probing placeholder.
        self._probed = False
        # Indexes of the cards that have a row now.
        self._drawn: set[int] = set()
        # The device probe's failure reason; while set, ticks pause and the panel
        # shows the failure instead of stats.
        self._probe_error: str | None = None

    def set_devices(
        self,
        devices: Sequence[DeviceLike],
        *,
        labels: dict[int, str],
        roles: dict[int, Badge] | None = None,
    ) -> None:
        """Register the GPU devices the panel probes on each tick, and show new ones at once.

        `labels` maps device index to the short display label (e.g. "CUDA0").
        `roles` maps device index to a badge string (e.g. "chat - Qwen3-235B"), "" when idle.
        """
        self._devices = list(devices)
        self._labels = dict(labels)
        self._roles = dict(roles) if roles is not None else {}
        self._probed = True
        self._probe_error = None
        stats = {
            d.index: GpuStat(d.index, None, d.free_bytes, d.total_bytes) for d in self._devices
        }
        if not stats or set(stats) != self._drawn:
            self._apply_stats(stats, self._labels, self._roles, None)

    def set_probe_failed(self, reason: str) -> None:
        """Render the device probe's failure instead of the probing placeholder."""
        self._probed = True
        self._probe_error = reason
        self._drawn = set()
        theme = self._resolve_theme()
        error = _theme_color(theme, "error")
        self.update(Content.styled(f"  {msg.FLEET_GPU_PROBE_FAILED.format(reason=reason)}", error))

    def on_mount(self) -> None:
        self._timer = self.set_interval(_TICK_INTERVAL_S, self._request_stats)
        self.app.screen_change_signal.subscribe(self, self._follow_screen)
        # Populate immediately instead of waiting one full interval
        self._request_stats()

    def _follow_screen(self, _current: Screen) -> None:
        """Probe only while the panel's screen is on view; a kept screen stays mounted."""
        if timer := self._timer:
            if self.screen.is_current:
                timer.resume()
                self._request_stats()
            else:
                timer.pause()

    def on_unmount(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None

    def _request_stats(self) -> None:
        """Kick off an off-thread stats probe unless one is already in flight."""
        if self._probing or self._probe_error is not None:
            return
        self._probing = True
        self._probe_worker(
            list(self._devices),
            self._labels.copy(),
            self._roles.copy(),
        )

    def _resolve_theme(self) -> dict[str, str]:
        """Return the current app theme variables with `$` prefix stripped."""
        try:
            raw: dict[str, str] = self.app.theme_variables
            return {k.lstrip("$"): v for k, v in raw.items()}
        except AttributeError:
            return {}

    @work(thread=True, exit_on_error=False)
    def _probe_worker(
        self,
        devices: list[DeviceLike],
        labels: dict[int, str],
        roles: dict[int, Badge],
    ) -> None:
        """Probe GPU stats and the Intel util hint off the UI thread and push the result back."""
        try:
            stats = probe_gpu_stats(devices)
            # The hint is an extra line: a failing hint probe loses the hint, never the stats.
            try:
                hint = intel_util_hint(devices, stats)
            except Exception:
                log.debug("gpu_fleet_panel: intel hint probe failed", exc_info=True)
                hint = None
        except Exception:
            log.debug("gpu_fleet_panel: probe failed", exc_info=True)
            return
        finally:
            call_from_thread(self, setattr, self, "_probing", False)
        call_from_thread(self, self._apply_stats, stats, labels, roles, hint)

    def _apply_stats(
        self,
        stats: dict[int, GpuStat],
        labels: dict[int, str],
        roles: dict[int, Badge],
        hint: IntelUtilHint | None,
    ) -> None:
        """Update the rendered content with fresh stat data (main thread)."""
        if not self.is_attached:
            # The panel was removed after the worker queued this callback.
            return
        if self._probe_error is not None:
            # A stats worker already in flight when the probe failure landed
            # must not repaint the empty state over the failure message.
            return
        if stats.keys() != {d.index for d in self._devices}:
            # A sample of an earlier card list.
            return
        self._drawn = set(stats)
        theme = self._resolve_theme()
        content = _render_stats(stats, labels, roles, theme, probed=self._probed)
        if hint:
            muted = _theme_color(theme, "text-muted")
            hint_line = Content.styled(f"  {msg.intel_util_hint_text(hint)}", muted)
            content = Content.assemble(content, "\n", hint_line)
        self.update(content)
