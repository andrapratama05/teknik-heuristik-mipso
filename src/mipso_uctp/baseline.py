"""Baseline pembanding untuk MIPSO (tidak mengubah MIPSO maupun fitness).

1. greedy_schedule: heuristik konstruktif "most constrained first".
   - Urutan kelas: jumlah kombinasi kandidat (K_waktu x K_ruang) paling sedikit dulu,
     lalu derajat (jumlah pasangan yang bisa bentrok) terbesar dulu, sisanya acak.
     Idenya sama dengan pewarnaan graf DSatur: yang paling sulit ditempatkan duluan.
   - Tiap kelas memilih kombinasi (waktu, ruang) dengan bentrok paling sedikit terhadap
     kelas yang SUDAH ditempatkan + kelas tetap. Seri dipecah acak (seed).
   - Satu lintasan, tanpa backtracking dan tanpa perbaikan.
2. random_sampling: jadwal acak murni, untuk melihat seberapa jarang jadwal bebas bentrok.

Bentrok yang dipakai sama persis dengan fitness: tabel overlap, pasangan, dan okupansi
tetap diambil dari Problem; hasil akhir dihitung ulang dengan Problem.conflicts.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .problem import NO_ROOM, Problem


@dataclass
class GreedyResult:
    seed: int
    success: bool
    best_F: float
    C1: int
    C2: int
    time_s: float
    t_idx: np.ndarray
    r_idx: np.ndarray


def _neighbors(problem: Problem) -> list[list[tuple[int, bool]]]:
    """Untuk tiap kelas: daftar (kelas lain, dosen sama?) yang bisa bentrok dengannya."""
    nb: list[list[tuple[int, bool]]] = [[] for _ in range(problem.n)]
    for i, j, ins in zip(problem.pair_i, problem.pair_j, problem.pair_ins):
        nb[i].append((int(j), bool(ins)))
        nb[j].append((int(i), bool(ins)))
    return nb


def greedy_schedule(problem: Problem, seed: int) -> GreedyResult:
    rng = np.random.default_rng(seed)
    n = problem.n
    nb = _neighbors(problem)
    t0 = time.perf_counter()

    combos = problem.K_time * problem.K_room
    degree = np.array([len(x) for x in nb])
    order = np.lexsort((rng.random(n), -degree, combos))   # kunci terakhir = prioritas utama

    t_idx = np.zeros(n, dtype=np.int64)
    r_idx = np.zeros(n, dtype=np.int64)
    placed = np.zeros(n, dtype=bool)
    for i in order:
        kt, kr = int(problem.K_time[i]), int(problem.K_room[i])
        g_cand = problem.tmap[i, :kt]                      # id waktu global kandidat
        r_cand = problem.rmap[i, :kr]                      # id ruang global kandidat
        cost = (problem.fix_c1[i, :kt, None] + problem.fix_c2[i, :kt, :kr]).astype(float)
        for j, ins in nb[i]:
            if not placed[j]:
                continue
            ov = problem.overlap[g_cand, problem.tmap[j, t_idx[j]]]          # (kt,)
            rj = problem.rmap[j, r_idx[j]]
            same_room = (r_cand == rj) & (rj != NO_ROOM)                     # (kr,)
            cost += ov[:, None] * (int(ins) + same_room[None, :])
        best = np.flatnonzero(cost.ravel() == cost.min())
        a, b = divmod(int(rng.choice(best)), kr)
        t_idx[i], r_idx[i] = a, b
        placed[i] = True

    elapsed = time.perf_counter() - t0
    res = problem.conflicts(t_idx, r_idx)
    return GreedyResult(seed=seed, success=bool(res.F[0] >= 1.0), best_F=float(res.F[0]),
                        C1=int(res.C1[0]), C2=int(res.C2[0]), time_s=elapsed,
                        t_idx=t_idx, r_idx=r_idx)


def random_sampling(problem: Problem, n_samples: int, seed: int, batch: int) -> np.ndarray:
    """C1 + C2 dari n_samples jadwal acak (indeks kandidat diundi seragam per dimensi)."""
    rng = np.random.default_rng(seed)
    out = []
    for start in range(0, n_samples, batch):
        m = min(batch, n_samples - start)
        idx = rng.integers(0, problem.K, size=(m, problem.D))   # seragam per dimensi
        res = problem.conflicts(idx[:, : problem.n], idx[:, problem.n:])
        out.append(res.C1 + res.C2)
    return np.concatenate(out)
