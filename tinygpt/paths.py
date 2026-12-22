"""Portable paths for checkpoint metadata.

Checkpoints record which text they were trained on. An absolute path such as
/Users/me/llm_scratch/data/tiny_fables.txt breaks once the project folder is
moved or cloned elsewhere, so paths inside the project are stored relative to
the project root ("data/tiny_fables.txt") and resolved against the root at
load time, whatever the current working directory is. Paths outside the
project stay absolute.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def to_portable(path: str | Path) -> str:
    """Path to store in metadata: relative to the project root when inside it, else absolute."""
    p = Path(path).expanduser().resolve()
    try:
        return p.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(p)


def resolve_stored(path: str | Path) -> Path:
    """Inverse of to_portable: relative paths are relative to the project root."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else PROJECT_ROOT / p
