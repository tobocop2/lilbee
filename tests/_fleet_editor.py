"""What the rows of the Fleet editor say, pressed or not."""

from __future__ import annotations

from lilbee.cli.tui.widgets.fleet_body import FleetBody
from lilbee.providers.fleet.placement_spec import PlacementSpec, normalize_placement


def editor_spec(body: FleetBody) -> PlacementSpec | None:
    """The spec of every row of *body*, with each loaded entry that has no row."""
    loaded = body._loaded or {}
    entries = {role: entry for role, entry in loaded.items() if role not in body._edits}
    entries |= {role: body._entry_of(edit) for role, edit in body._edits.items()}
    if not entries:
        return None
    spec = PlacementSpec(roles=entries)
    normalize_placement(spec)
    return spec
