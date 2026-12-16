"""Read-only link inspection and deterministic set diff planning."""

from __future__ import annotations

from pathlib import Path

from .models import DiffRow, Operation, Plan, State, validate_destination, validate_source
from .settings import DESTINATIONS, current


def plan_set(
    root: Path,
    state: State,
    desired: dict[str, str],
    *,
    active_set: str,
    files: dict[str, bytes] | None = None,
    unavailable_sources: set[str] | None = None,
) -> Plan:
    """Plan an apply/switch without touching the filesystem."""
    unavailable = unavailable_sources or set()
    files = files or {}
    if set(files) != set(desired) & DESTINATIONS:
        raise ValueError("settings content must match selected destinations")
    normalized_desired = {
        validate_destination(destination): validate_source(destination, source)
        for destination, source in desired.items()
    }
    rows: list[DiffRow] = []
    operations: list[Operation] = []

    for destination in sorted(set(state.links) | set(normalized_desired)):
        path = root / destination
        exists, token, valid_type = current(path, destination)
        old_source = state.links.get(destination)
        new_source = normalized_desired.get(destination)

        if old_source is None:
            if exists:
                # A same-target symlink can still have been created by another
                # actor; only the state file can establish tool ownership.
                rows.append(DiffRow("conflict", destination, new_source or "-"))
            elif new_source is not None:
                label = "broken" if new_source in unavailable else "add"
                rows.append(DiffRow(label, destination, new_source))
                operations.append(Operation("add", destination, new_source))
            continue

        # The ownership check always precedes source availability checks.
        if exists and (not valid_type or token != old_source):
            rows.append(DiffRow("conflict", destination, new_source or old_source))
            continue

        if not exists:
            if new_source is None:
                rows.append(DiffRow("remove", destination, old_source))
                operations.append(Operation("remove", destination, old_source))
            else:
                label = "broken" if new_source in unavailable else "add"
                rows.append(DiffRow(label, destination, new_source))
                operations.append(Operation("add", destination, new_source))
            continue

        if new_source is None:
            rows.append(DiffRow("remove", destination, old_source))
            operations.append(Operation("remove", destination, old_source))
        elif new_source in unavailable:
            rows.append(DiffRow("broken", destination, new_source))
            operations.append(Operation("update", destination, new_source, old_source))
        elif new_source == old_source:
            rows.append(DiffRow("keep", destination, old_source))
        else:
            rows.append(DiffRow("update", destination, new_source))
            operations.append(Operation("update", destination, new_source, old_source))

    after = State(active_set=active_set, links=normalized_desired)
    return Plan(tuple(rows), tuple(operations), after, files)


def plan_remove(root: Path, state: State) -> Plan:
    """Plan removal of all state-owned links, retaining conflicts safely."""
    rows: list[DiffRow] = []
    operations: list[Operation] = []
    for destination in sorted(state.links):
        source = state.links[destination]
        exists, token, valid_type = current(root / destination, destination)
        if exists and (not valid_type or token != source):
            rows.append(DiffRow("conflict", destination, source))
        else:
            rows.append(DiffRow("remove", destination, source))
            operations.append(Operation("remove", destination, source))
    return Plan(tuple(rows), tuple(operations), State())


def inspect_recorded(root: Path, state: State, *, check_source) -> tuple[DiffRow, ...]:
    """Inspect only the manifest's links, without consulting current config."""
    rows: list[DiffRow] = []
    for destination in sorted(state.links):
        source = state.links[destination]
        exists, token, valid_type = current(root / destination, destination)
        if exists and (not valid_type or token != source):
            label = "conflict"
        elif not exists:
            label = "broken"
        elif destination not in DESTINATIONS and check_source(Path(source)) is not None:
            label = "broken"
        else:
            label = "keep"
        rows.append(DiffRow(label, destination, source))
    return tuple(rows)

