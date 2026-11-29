"""Instance mini buatan tangan untuk demo alur MIPSO di notebook.

3 kelas dioptimasi + 1 kelas tetap, 3 pilihan waktu, 2 ruang:
    A: waktu {Sen 08:00, Sen 09:00, Sel 08:00}, ruang {R1 (30), R2 (40)}, dosen D1
    B: waktu {Sen 08:00, Sen 09:00, Sel 08:00}, ruang {R1 (30), R2 (40)}, dosen D1
    C: waktu {Sen 08:00, Sen 09:00, Sel 08:00}, ruang {R1 (30)}
    X (tetap): Sen 08:00 di R1
D = 2 x 3 = 6 dimensi: [t_A, t_B, t_C, r_A, r_B, r_C], K = [3, 3, 3, 2, 2, 1].
Jadwal bebas bentrok ada (mis. A Sen 08 R2, B Sen 09 R1, C Sel 08 R1).
"""

from __future__ import annotations

from .parser import ClassInfo, RoomCand, TimeCand
from .problem import Problem

_SLOT_08, _SLOT_09, _LEN_60 = 96, 108, 12      # slot 5 menit
_ALL_DATES = 1


def _t(days: str, start: int) -> TimeCand:
    return TimeCand(days=int(days, 2), days_str=days, start=start, length=_LEN_60,
                    dates=_ALL_DATES, pref=0.0)


def _c(cid, times, rooms, instructors=(), committed=False) -> ClassInfo:
    cap = {"R1": 30, "R2": 40}
    return ClassInfo(id=cid, committed=committed, instructors=tuple(instructors),
                     times=list(times), rooms=[RoomCand(r, cap[r]) for r in rooms],
                     nr_rooms=1, class_limit=None, offering=None, subpart=None)


def mini_problem() -> Problem:
    times = [_t("1000000", _SLOT_08), _t("1000000", _SLOT_09), _t("0100000", _SLOT_08)]
    return Problem([
        _c("A", times, ["R1", "R2"], ["D1"]),
        _c("B", times, ["R1", "R2"], ["D1"]),
        _c("C", times, ["R1"]),
        _c("X", times[:1], ["R1"], committed=True),
    ])


def dimension_labels(problem: Problem) -> list[str]:
    """Nama tiap dimensi, mis. ['waktu A', 'waktu B', ..., 'ruang A', ...]."""
    return ([f"waktu {c.id}" for c in problem.opt] + [f"ruang {c.id}" for c in problem.opt])
