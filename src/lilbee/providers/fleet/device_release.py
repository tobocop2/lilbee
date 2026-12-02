"""Wait for the cards to show the memory a replacement fleet is charged."""

from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence

from lilbee.providers.fleet.devices import FleetDevice
from lilbee.providers.fleet.gpu_stats import GpuStat, probe_gpu_stats
from lilbee.providers.fleet.launch import InstanceLaunch
from lilbee.providers.fleet.readback import device_label

log = logging.getLogger(__name__)

# The longest a restart waits for a driver to hand a stopped server's memory back.
RELEASE_WAIT_S = 20.0
_RELEASE_POLL_S = 0.5


def charged_per_card(launches: Iterable[InstanceLaunch]) -> Counter[str]:
    """What *launches* are charged on each card, keyed by the card's engine name."""
    charged: Counter[str] = Counter()
    for launch in launches:
        charged.update(launch.est_vram_by_device)
    return charged


def await_cards_free(
    launches: Sequence[InstanceLaunch],
    devices: Callable[[], Iterable[FleetDevice]],
    *,
    wait_s: float = RELEASE_WAIT_S,
) -> bool:
    """Block until each card shows its charge as free; False when *wait_s* ran out.

    The process exit of a stopped server is not the release of its memory: a driver can
    hand the bytes back later. The live reading of each card is the signal. A card with
    no live reading keeps its structural figure, which already covers the charge.
    *devices* is read only when a launch carries a charge.
    """
    charged = charged_per_card(launches)
    if not charged:
        return True
    cards = [d for d in devices() if device_label(d) in charged and not d.unified]
    if not cards:
        return True
    deadline = time.monotonic() + wait_s
    while True:
        short = _short_cards(cards, charged, probe_gpu_stats(cards))
        if not short:
            return True
        if time.monotonic() >= deadline:
            log.warning(
                "Cards %s did not free the memory the new servers are charged within %.0f s; "
                "starting them anyway.",
                ", ".join(short),
                wait_s,
            )
            return False
        time.sleep(_RELEASE_POLL_S)


def _short_cards(
    cards: Sequence[FleetDevice], charged: Counter[str], stats: dict[int, GpuStat]
) -> list[str]:
    """The labels of the cards whose live free memory is below their charge."""
    return [
        device_label(card)
        for card in cards
        if stats[card.index].free_bytes < charged[device_label(card)]
    ]
