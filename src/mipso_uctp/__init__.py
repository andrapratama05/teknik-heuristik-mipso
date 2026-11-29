"""Rekonstruksi MIPSO untuk University Course Timetabling (Purdue pu-spr07-cs)."""

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: Path | str | None = None) -> dict:
    """Baca config.yaml dari root project (atau path yang diberikan)."""
    path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def display_path(path: Path | str) -> str:
    """Path relatif ke root project untuk log; path absolut kalau di luar project."""
    path = Path(path)
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)
