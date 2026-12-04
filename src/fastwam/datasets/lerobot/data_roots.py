from __future__ import annotations

from pathlib import Path
from typing import Iterable


def resolve_dataset_dirs(dataset_dirs: Iterable[str]) -> list[str]:
    """Expand dataset directories and newline-delimited ``.txt`` manifests."""
    resolved: list[str] = []
    for entry in dataset_dirs:
        path = Path(str(entry)).expanduser()
        if path.suffix.lower() != ".txt":
            value = str(path).rstrip("/")
            if value and value not in resolved:
                resolved.append(value)
            continue

        if not path.is_file():
            raise FileNotFoundError(f"Dataset manifest not found: {path}")
        for line in path.read_text(encoding="utf-8").splitlines():
            value = line.split("#", 1)[0].strip().rstrip("/")
            if value and value not in resolved:
                resolved.append(value)

    if not resolved:
        raise ValueError("No dataset directories were resolved.")
    return resolved
