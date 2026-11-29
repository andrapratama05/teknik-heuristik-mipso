"""MIPSO: PSO dengan constriction factor Clerc (Tuegeh dkk. 2009; Kanata dkk. 2013).

    φ = c1 + c2;  χ = 2 / |2 − φ − sqrt(φ² − 4φ)|
    v ← χ · [ v + c1·r1·(pbest − x) + c2·r2·(gbest − x) ]     (variant "mipso", default)
    v ← χ · [ w·v + c1·r1·(pbest − x) + c2·r2·(gbest − x) ]   (variant "ppt_w", pembanding)
    v ← clip(v, −K_d, K_d);  x ← clip(x + v, 0, K_d − 1);  indeks = round(x) saat decode

r1, r2 ~ U(0, 1) diundi per partikel per dimensi. Posisi x disimpan kontinu.
Berhenti jika F(gbest) = 1 atau iterasi = T_max.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from .problem import Problem

VARIANTS = ("mipso", "ppt_w")


def constriction_factor(c1: float, c2: float) -> float:
    phi = c1 + c2
    if phi <= 4:
        raise ValueError(f"Constriction Clerc butuh φ = c1 + c2 > 4, dapat {phi}")
    return 2.0 / abs(2.0 - phi - math.sqrt(phi * phi - 4.0 * phi))


@dataclass
class RunResult:
    variant: str
    M: int
    seed: int
    success: bool
    best_F: float
    C1: int
    C2: int
    iterations: int
    time_s: float
    hist_F: np.ndarray          # best F per iterasi (indeks 0 = setelah inisialisasi)
    hist_C: np.ndarray          # C1 + C2 gbest per iterasi
    best_t: np.ndarray          # indeks kandidat waktu gbest
    best_r: np.ndarray          # indeks kandidat ruang gbest


def _coefficients(params: dict) -> tuple[str, float, float, float, float]:
    """-> (variant, chi, c1, c2, w). Untuk variant 'mipso', w = 1 (tidak ada inertia weight)."""
    variant = params.get("variant", "mipso")
    if variant not in VARIANTS:
        raise ValueError(f"variant harus salah satu {VARIANTS}, dapat {variant!r}")
    c1, c2 = float(params["c1"]), float(params["c2"])
    w = float(params["w"]) if variant == "ppt_w" else 1.0
    return variant, constriction_factor(c1, c2), c1, c2, w


def update_velocity_position(x, v, pbest_x, gbest_x, r1, r2, chi, c1, c2, w, K):
    """Satu langkah update MIPSO. Dipakai bersama oleh run_mipso dan trace_mipso.

    v ← χ·[w·v + c1·r1·(pbest − x) + c2·r2·(gbest − x)];  v ← clip(v, −K, K);
    x ← clip(x + v, 0, K − 1).   Untuk variant 'mipso', w = 1.
    """
    v = velocity_components(x, v, pbest_x, gbest_x, r1, r2, chi, c1, c2, w)["v_raw"]
    v = np.clip(v, -K, K)
    x = np.clip(x + v, 0.0, K - 1.0)
    return x, v


def velocity_components(x, v, pbest_x, gbest_x, r1, r2, chi, c1, c2, w) -> dict:
    """Rincian suku velocity (sebelum clip). v_raw = inertia + cognitive + social."""
    inertia = chi * w * v
    cognitive = chi * c1 * r1 * (pbest_x - x)
    social = chi * c2 * r2 * (gbest_x - x)
    return {"inertia": inertia, "cognitive": cognitive, "social": social,
            "v_raw": inertia + cognitive + social}


def explain_step(rec: dict, params: dict) -> dict:
    """Rincian velocity untuk satu rekaman trace_mipso (it >= 1)."""
    _, chi, c1, c2, w = _coefficients(params)
    return velocity_components(rec["x_prev"], rec["v_prev"], rec["pbest_prev"],
                               rec["gbest_prev"], rec["r1"], rec["r2"], chi, c1, c2, w)


@dataclass
class _State:
    """Keadaan swarm setelah inisialisasi (it = 0) atau setelah satu iterasi.

    Array di sini dipakai ulang oleh generator, jadi salin kalau mau disimpan.
    r1, r2, x_prev, v_prev, pbest_prev, gbest_prev bernilai None pada it = 0.
    """
    it: int
    x: np.ndarray
    v: np.ndarray
    F: np.ndarray
    C1: np.ndarray
    C2: np.ndarray
    pbest_x: np.ndarray
    pbest_F: np.ndarray
    gbest_x: np.ndarray
    gbest_F: float
    gbest_C1: int
    gbest_C2: int
    r1: np.ndarray | None = None
    r2: np.ndarray | None = None
    x_prev: np.ndarray | None = None
    v_prev: np.ndarray | None = None
    pbest_prev: np.ndarray | None = None
    gbest_prev: np.ndarray | None = None


def _iterate(problem: Problem, M: int, seed: int, params: dict, keep_prev: bool = False):
    """Generator alur MIPSO. Satu-satunya implementasi loop (dipakai run & trace)."""
    _, chi, c1, c2, w = _coefficients(params)
    T_max = int(params["T_max"])
    rng = np.random.default_rng(seed)
    K = problem.K.astype(float)          # (D,)
    D = problem.D

    # 1. inisialisasi: x ~ U(0, K_d - 1), v ~ U(v_init_low, v_init_high)
    x = rng.uniform(0.0, 1.0, size=(M, D)) * (K - 1.0)
    v = rng.uniform(params["v_init_low"], params["v_init_high"], size=(M, D))

    # 2. evaluasi awal -> pbest, gbest
    res = problem.evaluate(x)
    pbest_x, pbest_F = x.copy(), res.F.copy()
    g = int(np.argmax(pbest_F))
    gbest_x, gbest_F = pbest_x[g].copy(), float(pbest_F[g])
    gbest_C1, gbest_C2 = int(res.C1[g]), int(res.C2[g])
    yield _State(0, x, v, res.F, res.C1, res.C2, pbest_x, pbest_F, gbest_x, gbest_F,
                 gbest_C1, gbest_C2)

    # 3. iterasi sampai F(gbest) = 1 atau T_max
    it = 0
    while gbest_F < 1.0 and it < T_max:
        it += 1
        r1 = rng.random((M, D))
        r2 = rng.random((M, D))
        prev = (x.copy(), v.copy(), pbest_x.copy(), gbest_x.copy()) if keep_prev else (None,) * 4
        x, v = update_velocity_position(x, v, pbest_x, gbest_x, r1, r2, chi, c1, c2, w, K)

        res = problem.evaluate(x)
        better = res.F > pbest_F                      # pbest diganti hanya jika lebih baik ketat
        pbest_x[better] = x[better]
        pbest_F[better] = res.F[better]

        g = int(np.argmax(pbest_F))
        if pbest_F[g] > gbest_F:
            gbest_x, gbest_F = pbest_x[g].copy(), float(pbest_F[g])
            # C1/C2 gbest berasal dari evaluasi iterasi ini (pbest baru = x sekarang)
            gbest_C1, gbest_C2 = int(res.C1[g]), int(res.C2[g])
        yield _State(it, x, v, res.F, res.C1, res.C2, pbest_x, pbest_F, gbest_x, gbest_F,
                     gbest_C1, gbest_C2, r1, r2, *prev)


def run_mipso(problem: Problem, M: int, seed: int, params: dict) -> RunResult:
    variant = _coefficients(params)[0]
    hist_F, hist_C = [], []
    t0 = time.perf_counter()
    for st in _iterate(problem, M, seed, params):
        hist_F.append(st.gbest_F)
        hist_C.append(st.gbest_C1 + st.gbest_C2)
    elapsed = time.perf_counter() - t0

    bt, br = problem.decode(st.gbest_x)
    return RunResult(
        variant=variant, M=M, seed=seed, success=bool(st.gbest_F >= 1.0), best_F=float(st.gbest_F),
        C1=st.gbest_C1, C2=st.gbest_C2, iterations=st.it, time_s=elapsed,
        hist_F=np.array(hist_F), hist_C=np.array(hist_C), best_t=bt[0], best_r=br[0],
    )


def trace_mipso(problem: Problem, M: int, seed: int, params: dict, particle: int = 0,
                max_iter: int | None = None) -> list[dict]:
    """Rekam detail tiap langkah untuk satu partikel (untuk demo / penjelasan rumus).

    Memakai generator yang sama dengan run_mipso, jadi dengan seed sama hasilnya identik.
    Tiap elemen: it, x, v, idx (hasil decode), F, C1, C2, pbest, gbest, gbest_F, dan
    (untuk it >= 1) x_prev, v_prev, pbest_prev, gbest_prev, r1, r2.
    """
    out = []
    for st in _iterate(problem, M, seed, params, keep_prev=True):
        p = particle
        t, r = problem.decode(st.x[p])
        rec = {"it": st.it, "x": st.x[p].copy(), "v": st.v[p].copy(),
               "idx": np.concatenate([t[0], r[0]]), "F": float(st.F[p]),
               "C1": int(st.C1[p]), "C2": int(st.C2[p]),
               "pbest": st.pbest_x[p].copy(), "pbest_F": float(st.pbest_F[p]),
               "gbest": st.gbest_x.copy(), "gbest_F": st.gbest_F}
        if st.it > 0:
            rec.update(x_prev=st.x_prev[p], v_prev=st.v_prev[p], pbest_prev=st.pbest_prev[p],
                       gbest_prev=st.gbest_prev, r1=st.r1[p].copy(), r2=st.r2[p].copy())
        out.append(rec)
        if max_iter is not None and st.it >= max_iter:
            break
    return out
