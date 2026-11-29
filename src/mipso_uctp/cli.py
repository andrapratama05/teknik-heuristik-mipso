"""Satu-satunya tempat tahap pipeline didefinisikan.

main.py dan scripts/0x_*.py sama-sama memanggil fungsi di sini.
"""

from __future__ import annotations

import argparse

from . import load_config

STAGES = ("download", "inspect", "run", "figures")


def cmd_download(cfg: dict | None = None) -> None:
    from .download import download_all
    download_all(cfg or load_config())


def cmd_inspect(cfg: dict | None = None) -> None:
    from .dataset_stats import inspect_dataset
    inspect_dataset(cfg or load_config())


def cmd_run(cfg: dict | None = None) -> None:
    from .experiment import run_experiments
    run_experiments(cfg or load_config())


def cmd_figures(cfg: dict | None = None) -> None:
    from .visualize import make_figures
    make_figures(cfg or load_config())


COMMANDS = {"download": cmd_download, "inspect": cmd_inspect, "run": cmd_run,
            "figures": cmd_figures}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="main.py",
        description="Rekonstruksi MIPSO untuk penjadwalan mata kuliah (Purdue pu-spr07-cs). "
                    "Tanpa argumen: jalankan semua tahap berurutan.")
    ap.add_argument("stage", nargs="?", choices=STAGES,
                    help="tahap yang dijalankan (default: semua)")
    ap.add_argument("--config", default=None, help="path config.yaml (default: root project)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    for stage in [args.stage] if args.stage else STAGES:
        print(f"\n=== {stage} ===")
        COMMANDS[stage](cfg)
