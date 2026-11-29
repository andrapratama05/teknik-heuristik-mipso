"""Loop varian x M x seed, simpan hasil ke results/.

Output:
- runs.csv            : satu baris per run
- summary.csv         : ringkasan per (varian, M)
- convergence/*.npz   : kurva per run (best F dan C1 + C2 gbest per iterasi)
- best_schedule.csv   : jadwal gbest terbaik (+ best_schedule_meta.json)
- env.txt             : spesifikasi mesin
- baseline_runs.csv   : greedy konstruktif per seed
- baseline_summary.csv: ringkasan greedy dan sampel jadwal acak

Kurva di npz dipadding sampai T_max + 1 dengan nilai terakhir: setelah berhenti,
gbest memang tidak berubah lagi, jadi padding ini tidak mengarang data.
"""

from __future__ import annotations

import json
import os
import platform
import sys

import numpy as np
import pandas as pd

from . import PROJECT_ROOT, display_path
from .baseline import greedy_schedule, random_sampling
from .mipso import run_mipso
from .parser import parse_xml
from .problem import Problem

RUN_COLUMNS = ["variant", "M", "seed", "success", "best_F", "C1", "C2", "iterations", "time_s"]


# ------------------------------------------------------------------ env
def _cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def _ram_gb() -> str:
    if sys.platform == "win32":
        import ctypes

        class MEMSTAT(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MEMSTAT()
        m.dwLength = ctypes.sizeof(MEMSTAT)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return f"{m.ullTotalPhys / 2**30:.1f} GB"
    if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names:
        return f"{os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2**30:.1f} GB"
    return "unknown"


def write_env(path) -> None:
    import matplotlib
    lines = [
        f"OS        : {platform.platform()}",
        f"CPU       : {_cpu_name()}",
        f"CPU cores : {os.cpu_count()} (logical)",
        f"RAM       : {_ram_gb()}",
        f"Python    : {sys.version.split()[0]} ({platform.python_implementation()})",
        f"numpy     : {np.__version__}",
        f"pandas    : {pd.__version__}",
        f"matplotlib: {matplotlib.__version__}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ ringkasan
def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (variant, M), g in runs.groupby(["variant", "M"], sort=False):
        ok = g[g.success]
        rows.append({
            "variant": variant, "M": M, "n_runs": len(g),
            "success_rate": g.success.mean(),
            "iter_mean": g.iterations.mean(), "iter_std": g.iterations.std(ddof=1),
            "iter_median": g.iterations.median(),
            "iter_success_median": ok.iterations.median() if len(ok) else np.nan,
            "time_mean_s": g.time_s.mean(), "time_std_s": g.time_s.std(ddof=1),
            "time_median_s": g.time_s.median(),
            "time_per_iter_ms": (g.time_s / g.iterations.clip(lower=1)).mean() * 1e3,
            "best_F_mean": g.best_F.mean(),
            "C_final_mean": (g.C1 + g.C2).mean(),
            "C_final_max": (g.C1 + g.C2).max(),
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ jadwal terbaik
def export_best_schedule(cfg: dict, inst=None, problem=None) -> pd.DataFrame:
    """Tulis results/best_schedule.csv dari best_schedule_meta.json + convergence/*.npz.

    Tidak menjalankan ulang optimasi: indeks gbest diambil dari npz run yang tercatat di meta.
    """
    out = PROJECT_ROOT / cfg["results"]["dir"]
    if inst is None:
        inst = parse_xml(PROJECT_ROOT / cfg["data"]["raw_dir"] / cfg["data"]["instance_xml"])
    problem = problem or Problem.from_instance(inst)
    meta = json.loads((out / "best_schedule_meta.json").read_text(encoding="utf-8"))
    d = np.load(out / "convergence" / f"{meta['variant']}_M{meta['M']}.npz")
    k = int(np.flatnonzero(d["seeds"] == meta["seed"])[0])
    t, r = d["best_t"][k], d["best_r"][k]
    res = problem.conflicts(t, r)
    if (int(res.C1[0]), int(res.C2[0])) != (meta["C1"], meta["C2"]):
        raise RuntimeError("Jadwal di npz tidak cocok dengan best_schedule_meta.json")
    df = pd.DataFrame(problem.schedule_rows(t, r, inst.slots_per_day))
    df.to_csv(out / "best_schedule.csv", index=False)
    return df


# ------------------------------------------------------------------ baseline
def run_baseline(cfg: dict, problem: Problem | None = None) -> pd.DataFrame:
    """Greedy (seed sama dengan eksperimen MIPSO) + sampel jadwal acak."""
    exp, bl = cfg["experiment"], cfg["baseline"]
    out = PROJECT_ROOT / cfg["results"]["dir"]
    out.mkdir(parents=True, exist_ok=True)
    if problem is None:
        inst = parse_xml(PROJECT_ROOT / cfg["data"]["raw_dir"] / cfg["data"]["instance_xml"])
        problem = Problem.from_instance(inst)
    seeds = [exp["seed_base"] + i for i in range(exp["n_seeds"])]

    g = pd.DataFrame([
        {"method": "greedy", "seed": r.seed, "success": r.success, "best_F": r.best_F,
         "C1": r.C1, "C2": r.C2, "time_s": r.time_s}
        for r in (greedy_schedule(problem, s) for s in seeds)
    ])
    g.to_csv(out / "baseline_runs.csv", index=False)
    gc = g.C1 + g.C2

    rc = random_sampling(problem, int(bl["random_samples"]), int(bl["random_seed"]),
                         int(bl["random_batch"]))
    summary = pd.DataFrame([
        {"method": "greedy", "n": len(g), "success_rate": g.success.mean(),
         "C_min": gc.min(), "C_median": gc.median(), "C_mean": gc.mean(), "C_max": gc.max(),
         "time_mean_s": g.time_s.mean(), "time_median_s": g.time_s.median()},
        {"method": "random", "n": len(rc), "success_rate": float((rc == 0).mean()),
         "C_min": rc.min(), "C_median": float(np.median(rc)), "C_mean": rc.mean(),
         "C_max": rc.max(), "time_mean_s": np.nan, "time_median_s": np.nan},
    ])
    summary.to_csv(out / "baseline_summary.csv", index=False, float_format="%.6g")
    print(f"[greedy] success {g.success.sum()}/{len(g)}  C mean {gc.mean():.2f}  "
          f"time mean {g.time_s.mean() * 1e3:.1f} ms")
    print(f"[random] {len(rc)} jadwal: P(C=0) = {(rc == 0).mean():.6f}, C min {rc.min()}, "
          f"median {np.median(rc):.0f}")
    return summary


# ------------------------------------------------------------------ utama
def run_experiments(cfg: dict) -> pd.DataFrame:
    exp, params = cfg["experiment"], cfg["mipso"]
    out = PROJECT_ROOT / cfg["results"]["dir"]
    (out / "convergence").mkdir(parents=True, exist_ok=True)
    write_env(out / "env.txt")

    inst = parse_xml(PROJECT_ROOT / cfg["data"]["raw_dir"] / cfg["data"]["instance_xml"])
    problem = Problem.from_instance(inst)
    seeds = [exp["seed_base"] + i for i in range(exp["n_seeds"])]
    T = int(params["T_max"])

    records, best = [], None
    for variant in exp["variants"]:
        for M in exp["M_list"]:
            hist_F = np.empty((len(seeds), T + 1))
            hist_C = np.empty((len(seeds), T + 1), dtype=np.int64)
            best_t = np.empty((len(seeds), problem.n), dtype=np.int64)
            best_r = np.empty((len(seeds), problem.n), dtype=np.int64)
            for k, seed in enumerate(seeds):
                r = run_mipso(problem, M, seed, {**params, "variant": variant})
                L = len(r.hist_F)
                hist_F[k, :L], hist_F[k, L:] = r.hist_F, r.hist_F[-1]
                hist_C[k, :L], hist_C[k, L:] = r.hist_C, r.hist_C[-1]
                best_t[k], best_r[k] = r.best_t, r.best_r
                records.append({c: getattr(r, c) for c in RUN_COLUMNS})
                if variant == exp["best_schedule_variant"]:
                    key = (-r.best_F, r.iterations, M, seed)
                    if best is None or key < best[0]:
                        best = (key, r)
            np.savez_compressed(out / "convergence" / f"{variant}_M{M}.npz",
                                seeds=np.array(seeds), hist_F=hist_F, hist_C=hist_C,
                                iterations=np.array([rec["iterations"] for rec in records[-len(seeds):]]),
                                best_t=best_t, best_r=best_r)
            g = pd.DataFrame(records[-len(seeds):])
            print(f"[{variant:5s} M={M:2d}] success {g.success.sum():2d}/{len(g)}  "
                  f"iter median {g.iterations.median():6.0f}  time mean {g.time_s.mean():.3f}s")

    runs = pd.DataFrame(records, columns=RUN_COLUMNS)
    runs.to_csv(out / "runs.csv", index=False)
    summary = summarize(runs)
    summary.to_csv(out / "summary.csv", index=False, float_format="%.6g")

    if best is not None:
        r = best[1]
        meta = {"variant": r.variant, "M": r.M, "seed": r.seed, "best_F": r.best_F,
                "C1": r.C1, "C2": r.C2, "iterations": r.iterations,
                "rule": "F tertinggi, lalu iterasi paling sedikit, lalu M & seed terkecil"}
        (out / "best_schedule_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        export_best_schedule(cfg, inst, problem)

    print(f"[tersimpan] {len(runs)} run -> {display_path((out / 'runs.csv'))}, summary.csv, "
          f"convergence/, best_schedule.csv, env.txt")

    run_baseline(cfg, problem)
    return runs
