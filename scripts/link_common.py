"""Helpers shared by the link measurement scripts."""

from __future__ import annotations

import json
import math
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sionna_bridge"))


def wilson(errors: int, trials: int, z: float = 1.96) -> list[float]:
    """95% Wilson score interval for a rate."""
    p = errors / trials
    d = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / d
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials**2)) / d
    return [round(max(0.0, centre - half), 5), round(min(1.0, centre + half), 5)]


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True
    ).stdout


def public(value):
    """Absolute paths shrink to their last part, so logs do not reveal local folders."""
    if isinstance(value, (str, Path)):
        path = Path(value)
        return path.name if path.is_absolute() else str(value).replace("\\", "/")
    return value


def run_info(device: str = "cpu") -> dict:
    """Environment record. `uncommitted` lists files that differ from the commit."""
    import sionna
    import torch

    return {
        "command": " ".join(["python", *map(public, sys.argv)]),
        "commit": git("rev-parse", "HEAD").strip(),
        "uncommitted": git("status", "--porcelain").splitlines(),
        "sionna": sionna.__version__,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "device": device,
        "processor": platform.processor(),
    }


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("wrote", path)
