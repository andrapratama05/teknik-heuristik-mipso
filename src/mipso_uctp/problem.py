"""Overlap waktu, decode posisi partikel, dan fitness F = 1 / (1 + C1 + C2).

C1 = jumlah pasangan kelas dengan dosen sama dan waktu beririsan.
C2 = jumlah pasangan kelas di ruang sama dan waktu beririsan.
Pasangan yang dihitung: optimasi-optimasi dan optimasi-tetap (tetap-tetap TIDAK).

Layout vektor posisi (panjang D = 2n, n = jumlah kelas dioptimasi):
    x[:, :n]  -> indeks kandidat waktu kelas 0..n-1
    x[:, n:]  -> indeks kandidat ruang kelas 0..n-1
Kelas dengan 1 kandidat tetap punya dimensinya (K_d = 1, x selalu 0).

Supaya evaluasi cepat (dipanggil M x iterasi kali):
- semua pola waktu unik diberi id global, overlap antarpola dihitung sekali (matriks boolean);
- hanya pasangan opt-opt yang *bisa* bentrok (dosen sama / kandidat ruang beririsan) disimpan;
- bentrok opt-tetap dihitung sekali ke tabel [kelas, waktu, ruang].
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .parser import ClassInfo, Instance, TimeCand

NO_ROOM = -1
NO_ROOM_LABEL = "(tanpa ruang)"   # kelas dengan nrRooms="0" di XML


def time_overlap(a: TimeCand, b: TimeCand) -> bool:
    """Beririsan = ada hari yang sama DAN rentang jam overlap DAN dates overlap."""
    return bool(a.days & b.days) and a.start < b.end and b.start < a.end and bool(a.dates & b.dates)


def _time_key(t: TimeCand) -> tuple:
    return (t.days, t.start, t.length, t.dates)


@dataclass
class Conflicts:
    F: np.ndarray
    C1: np.ndarray
    C2: np.ndarray


class Problem:
    def __init__(self, classes: list[ClassInfo]):
        self.opt = [c for c in classes if c.is_optimized]
        self.fix = [c for c in classes if not c.is_optimized]
        n = self.n = len(self.opt)

        # --- id global untuk pola waktu & ruang ---
        tkeys: dict[tuple, int] = {}
        tlist: list[TimeCand] = []
        for c in classes:
            for t in c.times:
                if _time_key(t) not in tkeys:
                    tkeys[_time_key(t)] = len(tlist)
                    tlist.append(t)
        self.times = tlist
        U = len(tlist)
        O = np.zeros((U, U), dtype=bool)
        for i in range(U):
            for j in range(i, U):
                O[i, j] = O[j, i] = time_overlap(tlist[i], tlist[j])
        self.overlap = O

        room_ids = sorted({r.room_id for c in classes for r in c.rooms if r.room_id is not None})
        self.room_ids = room_ids
        rindex = {rid: k for k, rid in enumerate(room_ids)}

        def rid(r):
            return NO_ROOM if r.room_id is None else rindex[r.room_id]

        # --- kandidat kelas opt: (n, Kmax) dipadding ---
        self.K_time = np.array([c.n_time for c in self.opt], dtype=np.int64)
        self.K_room = np.array([c.n_room for c in self.opt], dtype=np.int64)
        self.K = np.concatenate([self.K_time, self.K_room])
        kt, kr = int(self.K_time.max(initial=1)), int(self.K_room.max(initial=1))
        self.tmap = np.zeros((n, kt), dtype=np.int64)
        self.rmap = np.full((n, kr), NO_ROOM, dtype=np.int64)
        for i, c in enumerate(self.opt):
            self.tmap[i, : c.n_time] = [tkeys[_time_key(t)] for t in c.times]
            self.rmap[i, : c.n_room] = [rid(r) for r in c.rooms]

        # --- pasangan opt-opt yang mungkin bentrok ---
        pi, pj, pins = [], [], []
        for i, j in combinations(range(n), 2):
            a, b = self.opt[i], self.opt[j]
            share_ins = bool(set(a.instructors) & set(b.instructors))
            share_room = bool({r.room_id for r in a.rooms if r.room_id}
                              & {r.room_id for r in b.rooms if r.room_id})
            if share_ins or share_room:
                pi.append(i)
                pj.append(j)
                pins.append(share_ins)
        self.pair_i = np.array(pi, dtype=np.int64)
        self.pair_j = np.array(pj, dtype=np.int64)
        self.pair_ins = np.array(pins, dtype=bool)

        # --- okupansi kelas tetap (dihitung sekali): tabel bentrok [kelas, waktu, ruang] ---
        self.fix_c1 = np.zeros((n, kt), dtype=np.int64)       # tidak bergantung ruang
        self.fix_c2 = np.zeros((n, kt, kr), dtype=np.int64)
        fix_occ = []   # (time_gid, set(room_id), set(instructor))
        for f in self.fix:
            # kelas tetap = kandidat tunggal; nrRooms>1 berarti menempati semua ruangnya
            fix_occ.append((tkeys[_time_key(f.times[0])],
                            {r.room_id for r in f.rooms if r.room_id},
                            set(f.instructors)))
        for i, c in enumerate(self.opt):
            ins = set(c.instructors)
            for a in range(c.n_time):
                g = self.tmap[i, a]
                for fg, frooms, fins in fix_occ:
                    if not O[g, fg]:
                        continue
                    if ins & fins:
                        self.fix_c1[i, a] += 1
                    for b, r in enumerate(c.rooms):
                        if r.room_id is not None and r.room_id in frooms:
                            self.fix_c2[i, a, b] += 1

    @classmethod
    def from_instance(cls, inst: Instance) -> "Problem":
        return cls(inst.classes)

    @property
    def D(self) -> int:
        return 2 * self.n

    # ------------------------------------------------------------------ decode
    def decode(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Posisi kontinu (M, D) -> indeks kandidat lokal (t_idx, r_idx), masing-masing (M, n).

        Pembulatan ke terdekat (setengah ke atas), lalu di-clip ke [0, K_d - 1].
        """
        x = np.atleast_2d(x)
        idx = np.floor(x + 0.5).astype(np.int64)
        idx = np.clip(idx, 0, self.K - 1)
        return idx[:, : self.n], idx[:, self.n:]

    # ----------------------------------------------------------------- fitness
    def conflicts(self, t_idx: np.ndarray, r_idx: np.ndarray) -> Conflicts:
        """Hitung C1, C2, F untuk satu atau beberapa jadwal (indeks lokal, bentuk (M, n))."""
        t_idx, r_idx = np.atleast_2d(t_idx), np.atleast_2d(r_idx)
        rows = np.arange(self.n)
        g = self.tmap[rows, t_idx]            # (M, n) id waktu global
        r = self.rmap[rows, r_idx]            # (M, n) id ruang global / NO_ROOM

        # opt-tetap
        c1 = self.fix_c1[rows, t_idx].sum(axis=1)
        c2 = self.fix_c2[rows, t_idx, r_idx].sum(axis=1)

        # opt-opt
        if len(self.pair_i):
            ov = self.overlap[g[:, self.pair_i], g[:, self.pair_j]]            # (M, P)
            ri, rj = r[:, self.pair_i], r[:, self.pair_j]
            c1 = c1 + (ov & self.pair_ins).sum(axis=1)
            c2 = c2 + (ov & (ri == rj) & (ri != NO_ROOM)).sum(axis=1)

        F = 1.0 / (1.0 + c1 + c2)
        return Conflicts(F=F, C1=c1, C2=c2)

    def evaluate(self, x: np.ndarray) -> Conflicts:
        return self.conflicts(*self.decode(x))

    # -------------------------------------------------- referensi (lambat, untuk test)
    def conflicts_naive(self, t_idx, r_idx) -> tuple[int, int]:
        """Brute force semua pasangan, langsung dari TimeCand/ClassInfo. Satu jadwal."""
        placed = []   # (time, set(rooms), set(instructors), is_opt)
        for i, c in enumerate(self.opt):
            room = c.rooms[int(r_idx[i])].room_id
            placed.append((c.times[int(t_idx[i])], {room} - {None}, set(c.instructors), True))
        for f in self.fix:
            placed.append((f.times[0], {r.room_id for r in f.rooms} - {None},
                           set(f.instructors), False))
        c1 = c2 = 0
        for a, b in combinations(placed, 2):
            if not (a[3] or b[3]):       # tetap-tetap tidak dihitung
                continue
            if not time_overlap(a[0], b[0]):
                continue
            c1 += bool(a[2] & b[2])
            c2 += bool(a[1] & b[1])
        return c1, c2

    # ------------------------------------------------------------------ export
    def schedule_rows(self, t_idx, r_idx, slots_per_day: int = 288) -> list[dict]:
        mins = 24 * 60 // slots_per_day
        day_names = ["Sen", "Sel", "Rab", "Kam", "Jum", "Sab", "Min"]

        def hhmm(slot):
            m = slot * mins
            return f"{m // 60:02d}:{m % 60:02d}"

        rows = []
        for i, c in enumerate(self.opt):
            t = c.times[int(t_idx[i])]
            room = c.rooms[int(r_idx[i])].room_id
            rows.append({
                "class_id": c.id,
                "instructor": ";".join(c.instructors),
                "days": "".join(d for d, b in zip(day_names, t.days_str) if b == "1"),
                "start": hhmm(t.start),
                "end": hhmm(t.end),
                "room": room if room is not None else NO_ROOM_LABEL,
            })
        return rows
