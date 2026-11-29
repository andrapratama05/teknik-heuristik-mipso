"""Gambar dari results/ (tidak menjalankan ulang eksperimen).

1. fig1_convergence.png   : median C1 + C2 vs iterasi, pita IQR, satu panel per M
2. fig2_boxplots.png      : boxplot iterasi dan waktu per M
3. fig3_success_rate.png  : success rate per M
4. fig4_time_pattern.png  : waktu ternormalisasi (÷ waktu di M terkecil) vs M, kita vs paper

Warna mengikuti entitas (varian / paper) dan sama di semua gambar.
"""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import PROJECT_ROOT, display_path

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LABEL = {"mipso": "MIPSO (constriction, tanpa w)", "ppt_w": "ppt_w (χ·[w·v + …])",
         "paper": "Paper acuan (Swari dkk. 2022)", "greedy": "Greedy konstruktif (baseline)"}


def _style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "legend.frameon": False, "font.size": 10, "axes.titlesize": 11,
        "lines.linewidth": 2.0,
    })


def _save(fig, path, dpi):
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {display_path(path)}")


def fig_convergence(conv_dir, variants, M_list, colors, path, dpi):
    fig, axes = plt.subplots(1, len(M_list), figsize=(3.2 * len(M_list), 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, M in zip(axes, M_list):
        for v in variants:
            d = np.load(conv_dir / f"{v}_M{M}.npz")
            C = d["hist_C"]
            q1, med, q3 = np.percentile(C, [25, 50, 75], axis=0)
            it = np.arange(C.shape[1])
            ax.fill_between(it, q1, q3, color=colors[v], alpha=0.18, linewidth=0)
            ax.plot(it, med, color=colors[v], label=LABEL[v])
        ax.set_title(f"M = {M}")
        ax.set_xlabel("Iterasi")
    axes[0].set_ylabel("C1 + C2 gbest (median, pita IQR)")
    axes[0].set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(variants), bbox_to_anchor=(0.5, 1.08))
    _save(fig, path, dpi)


def fig_boxplots(runs, variants, M_list, colors, path, dpi):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    width = 0.8 / len(variants)
    for ax, col, ylabel in [(axes[0], "iterations", "Iterasi sampai berhenti"),
                            (axes[1], "time_s", "Waktu optimasi (detik)")]:
        for k, v in enumerate(variants):
            data = [runs[(runs.variant == v) & (runs.M == M)][col].to_numpy() for M in M_list]
            pos = np.arange(len(M_list)) + (k - (len(variants) - 1) / 2) * width
            bp = ax.boxplot(data, positions=pos, widths=width * 0.85, patch_artist=True,
                            medianprops={"color": INK, "linewidth": 1.5},
                            whiskerprops={"color": INK2}, capprops={"color": INK2},
                            flierprops={"marker": "o", "markersize": 4, "markerfacecolor": colors[v],
                                        "markeredgecolor": "white", "alpha": 0.8})
            for b in bp["boxes"]:
                b.set(facecolor=colors[v], alpha=0.55, edgecolor=colors[v])
            ax.plot([], [], color=colors[v], linewidth=8, alpha=0.55, label=LABEL[v])
        ax.set_xticks(np.arange(len(M_list)), [f"M = {M}" for M in M_list])
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.1, 1.15), ncol=len(variants))
    _save(fig, path, dpi)


def fig_success(summary, variants, M_list, colors, path, dpi, baseline=None):
    """baseline: DataFrame baseline_summary.csv (opsional) -> garis acuan greedy."""
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    width = 0.8 / len(variants)
    for k, v in enumerate(variants):
        s = summary[summary.variant == v].set_index("M").reindex(M_list)
        pos = np.arange(len(M_list)) + (k - (len(variants) - 1) / 2) * width
        vals = s.success_rate.to_numpy() * 100
        ax.bar(pos, vals, width=width * 0.92, color=colors[v], label=LABEL[v],
               edgecolor="white", linewidth=1)
        for x, y in zip(pos, vals):
            ax.text(x, y + 1.5, f"{y:.0f}%", ha="center", va="bottom", fontsize=8.5, color=INK2)
    ax.set_xticks(np.arange(len(M_list)), [f"M = {M}" for M in M_list])
    if baseline is not None and (baseline.method == "greedy").any():
        g = float(baseline.loc[baseline.method == "greedy", "success_rate"].iloc[0]) * 100
        ax.axhline(g, color=colors["greedy"], linewidth=2, linestyle="--", label=LABEL["greedy"])
        ax.annotate(f"greedy {g:.0f}%", (-0.55, g), xytext=(0, 4), textcoords="offset points",
                    ha="left", va="bottom", fontsize=8.5, color=INK2)
    ax.set_ylabel("Run yang mencapai F = 1 (%)")
    ax.set_ylim(0, 110)
    ax.set_xlim(-0.6, len(M_list) - 0.4)
    ax.set_axisbelow(True)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2)
    _save(fig, path, dpi)


def time_pattern_table(summary: pd.DataFrame, paper: dict, variant: str = "mipso") -> pd.DataFrame:
    """Waktu ternormalisasi (÷ nilai di M terkecil) per M: paper vs hasil kita."""
    s = summary[summary.variant == variant].sort_values("M").reset_index(drop=True)
    pt = np.array(paper["time_s"], dtype=float)
    if list(s.M) != list(paper["M"]):
        raise ValueError(f"M hasil {list(s.M)} tidak sama dengan M paper {paper['M']}")
    return pd.DataFrame({
        "M": s.M,
        "paper_time_s": pt,
        "paper_norm": pt / pt[0],
        "ours_time_mean_s": s.time_mean_s,
        "ours_total_norm": s.time_mean_s / s.time_mean_s.iloc[0],
        "ours_time_per_iter_ms": s.time_per_iter_ms,
        "ours_per_iter_norm": s.time_per_iter_ms / s.time_per_iter_ms.iloc[0],
    })


def fig_time_pattern(summary, paper, colors, path, dpi, variant="mipso"):
    tab = time_pattern_table(summary, paper, variant)
    M = pM = tab.M.to_numpy()
    pt, total, per_it = (tab[c].to_numpy() for c in ("paper_norm", "ours_total_norm",
                                                     "ours_per_iter_norm"))

    fig, ax = plt.subplots(figsize=(6.5, 4))
    series = [
        (pM, pt, colors["paper"], "-", "o", "Paper: waktu total"),
        (M, total, colors[variant], "-", "o", "Kita: waktu total (rata-rata)"),
        (M, per_it, colors[variant], "--", "s", "Kita: waktu per iterasi"),
    ]
    for x, y, c, ls, mk, lab in series:
        ax.plot(x, y, color=c, linestyle=ls, marker=mk, markersize=8,
                markeredgecolor="white", markeredgewidth=1.5, label=lab)
        ax.annotate(f"{y[-1]:.2f}×", (x[-1], y[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK2)
    ax.axhline(1, color=AXIS, linewidth=1, zorder=0)
    ax.set_xticks(pM)
    ax.set_xlabel("Jumlah partikel M")
    ax.set_ylabel(f"Waktu ÷ waktu pada M = {pM[0]}")
    ax.set_xlim(pM[0] - 1, pM[-1] + 2.5)
    ax.legend(loc="upper left")
    _save(fig, path, dpi)


def fig_trace(trace: list[dict], labels: list[str], K, color="#257de0"):
    """Lintasan satu partikel per dimensi: x kontinu, indeks hasil decode, dan gbest.

    Dikembalikan sebagai Figure (untuk notebook), tidak disimpan.
    """
    _style()
    it = [s["it"] for s in trace]
    D = len(labels)
    ncol = 3
    nrow = int(np.ceil(D / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 2.5 * nrow), sharex=True)
    for d, ax in enumerate(np.ravel(axes)):
        if d >= D:
            ax.set_visible(False)
            continue
        ax.plot(it, [s["x"][d] for s in trace], color=color, marker="o", markersize=6,
                markeredgecolor="white", label="x (kontinu)")
        ax.step(it, [s["idx"][d] for s in trace], where="post", color=INK2, linewidth=1.2,
                linestyle="--", label="indeks = round(x)")
        ax.plot(it, [s["gbest"][d] for s in trace], color=INK, linewidth=1, alpha=0.5,
                label="gbest")
        ax.set_title(labels[d])
        ax.set_ylim(-0.2, max(K[d] - 1, 1) + 0.2)
        ax.set_yticks(range(int(K[d])))
        if d % ncol == 0:
            ax.set_ylabel("indeks kandidat")
    for ax in np.ravel(axes)[-ncol:]:
        ax.set_xlabel("iterasi")
    handles, lab = np.ravel(axes)[0].get_legend_handles_labels()
    fig.legend(handles, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    return fig


def make_figures(cfg: dict) -> None:
    # backend non-interaktif hanya untuk pipeline (main.py); notebook tetap pakai inline
    matplotlib.use("Agg")
    _style()
    res = PROJECT_ROOT / cfg["results"]["dir"]
    figdir = res / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(res / "runs.csv")
    summary = pd.read_csv(res / "summary.csv")
    variants = [v for v in cfg["experiment"]["variants"] if v in set(runs.variant)]
    M_list = cfg["experiment"]["M_list"]
    colors, dpi = cfg["figures"]["colors"], cfg["figures"]["dpi"]

    fig_convergence(res / "convergence", variants, M_list, colors, figdir / "fig1_convergence.png", dpi)
    fig_boxplots(runs, variants, M_list, colors, figdir / "fig2_boxplots.png", dpi)
    bpath = res / "baseline_summary.csv"
    baseline = pd.read_csv(bpath) if bpath.exists() else None
    fig_success(summary, variants, M_list, colors, figdir / "fig3_success_rate.png", dpi, baseline)
    fig_time_pattern(summary, cfg["paper"], colors, figdir / "fig4_time_pattern.png", dpi)
