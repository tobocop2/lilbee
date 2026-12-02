"""A stand-in for the NVIDIA adapter's tool runner, built from a fake that returns printed text."""

from __future__ import annotations

from collections.abc import Callable

_QUERY_PREFIX = "--query-gpu="


def prints(fake: Callable[..., str]) -> Callable[..., tuple[str, int | None]]:
    """Exit 0 with the fake's text; an empty text is a tool that cannot start (no exit code)."""

    def run(*args: object, **kwargs: object) -> tuple[str, int | None]:
        out = fake(*args, **kwargs)
        return (out, 0) if out else ("", None)

    return run


def card(
    pci: str,
    *,
    uuid: str = "",
    util: str = "40",
    temp: str = "60",
    used: int = 1024,
    total: int = 24576,
    name: str = "NVIDIA GeForce RTX 3090",
) -> dict[str, str]:
    """One card's cells, keyed by the nvidia-smi column that prints each of them."""
    return {
        "uuid": uuid or f"GPU-{pci}",
        "pci.bus_id": pci,
        "name": name,
        "utilization.gpu": util,
        "temperature.gpu": temp,
        "memory.used": str(used),
        "memory.total": str(total),
        "memory.free": str(total - used),
    }


def answers_by_column(*cards: dict[str, str]) -> Callable[..., tuple[str, int | None]]:
    """A tool runner that prints each asked column for each card, the index being its place.

    Both queries (the stats row and the card row) read the same cards, as one driver would
    answer them, so a test names a card once.
    """

    def fake(_tool: str, args: list[str], *_rest: object) -> str:
        asked = next(a for a in args if a.startswith(_QUERY_PREFIX))[len(_QUERY_PREFIX) :]
        return "".join(
            ", ".join(({"index": str(i)} | cells)[column] for column in asked.split(",")) + "\n"
            for i, cells in enumerate(cards)
        )

    return prints(fake)
