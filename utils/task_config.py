"""Dependency-free parsing helpers for multi-task experiment entrypoints."""
from __future__ import annotations

from collections.abc import Iterable


def _task_tokens(value, *, option_name: str) -> list[str]:
    if isinstance(value, str):
        raw_values = value.split(",")
    elif isinstance(value, Iterable) and not isinstance(value, (bytes, dict)):
        raw_values = list(value)
    else:
        raise ValueError(
            f"{option_name} must be a comma-separated string or a sequence"
        )

    tasks = []
    for raw in raw_values:
        task = str(raw).strip().lower()
        if task and task not in tasks:
            tasks.append(task)
    return tasks


def resolve_task_list(
    cli_value,
    config_value,
    *,
    default,
    supported,
    option_name: str = "--tasks",
) -> tuple[str, ...]:
    """Resolve CLI/config/default task precedence and validate the result.

    ``None`` means "not supplied". An explicitly supplied empty string or
    empty sequence is therefore rejected instead of silently falling back.
    """
    selected = cli_value if cli_value is not None else config_value
    if selected is None:
        selected = default

    tasks = _task_tokens(selected, option_name=option_name)
    if not tasks:
        raise ValueError(f"{option_name} must contain at least one task")

    allowed = tuple(str(task).strip().lower() for task in supported)
    unsupported = [task for task in tasks if task not in allowed]
    if unsupported:
        raise ValueError(
            f"{option_name} accepts only {','.join(allowed)}; "
            f"got {unsupported[0]!r}"
        )
    return tuple(tasks)
