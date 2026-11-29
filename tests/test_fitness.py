from pathlib import Path

import numpy as np
import pytest
from _builders import MON9, MON10, TUE9, WED9, C

from mipso_uctp.parser import parse_xml
from mipso_uctp.problem import Problem

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


# ---------------------------------------------------------------- instance buatan tangan
#   A (opt): waktu {MON9, TUE9}, ruang {R1, R2}, dosen I1
#   B (opt): waktu {MON9, WED9}, ruang {R1},     dosen I1
#   C (opt): waktu {MON9, MON10}, ruang {R1, R2}, tanpa dosen
#   X (tetap): MON9 di R2
#   Y (tetap): MON9 di R2            -> X-Y bentrok, tapi tetap-tetap TIDAK dihitung
#   Z (tetap): MON9, tanpa ruang, dosen I1
# Urutan kandidat: waktu kronologis (Sen 9, Sen 10, Sel 9, Rab 9), ruang R1 (10) < R2 (20).
@pytest.fixture
def toy():
    classes = [
        C("A", [MON9, TUE9], ["R1", "R2"], ["I1"]),
        C("B", [MON9, WED9], ["R1"], ["I1"]),
        C("C", [MON9, MON10], ["R1", "R2"]),
        C("X", [MON9], ["R2"], committed=True),
        C("Y", [MON9], ["R2"], committed=True),
        C("Z", [MON9], [], ["I1"], committed=True),
    ]
    return Problem(classes)


def _idx(p, assign):
    """assign: {cid: (time, room_id)} -> (t_idx, r_idx) lokal."""
    t, r = [], []
    for c in p.opt:
        tc, rc = assign[c.id]
        t.append(c.times.index(tc))
        r.append([x.room_id for x in c.rooms].index(rc))
    return np.array(t), np.array(r)


CASES = [
    # semua di MON9, R1:
    #   A-B: dosen sama (C1) + ruang sama (C2); A-C: C2; B-C: C2
    #   A-Z, B-Z: dosen I1 (C1). X, Y di R2 -> tidak kena.
    #   C1 = 3, C2 = 3
    ({"A": (MON9, "R1"), "B": (MON9, "R1"), "C": (MON9, "R1")}, 3, 3),
    # tersebar: tidak ada waktu beririsan (C di MON10 bersebelahan dengan MON9) -> 0, 0
    ({"A": (TUE9, "R2"), "B": (WED9, "R1"), "C": (MON10, "R2")}, 0, 0),
    # A, C di MON9 R2: A-C (C2), A-X, A-Y, C-X, C-Y (C2) -> C2 = 5
    #   A-Z dosen I1 -> C1 = 1. B di WED9 aman. X-Y tidak dihitung.
    ({"A": (MON9, "R2"), "B": (WED9, "R1"), "C": (MON9, "R2")}, 1, 5),
    # C pindah ke MON10: A-B tetap bentrok dosen (C1) + ruang R1 (C2); A-Z, B-Z (C1)
    #   -> C1 = 3, C2 = 1
    ({"A": (MON9, "R1"), "B": (MON9, "R1"), "C": (MON10, "R1")}, 3, 1),
]


@pytest.mark.parametrize("assign, c1, c2", CASES)
def test_toy_counts(toy, assign, c1, c2):
    t, r = _idx(toy, assign)
    res = toy.conflicts(t, r)
    assert (res.C1[0], res.C2[0]) == (c1, c2)
    assert res.F[0] == pytest.approx(1.0 / (1 + c1 + c2))
    assert toy.conflicts_naive(t, r) == (c1, c2)


def test_toy_batch(toy):
    """Evaluasi beberapa jadwal sekaligus (M, n) = hasil per baris."""
    ts, rs = zip(*(_idx(toy, a) for a, _, _ in CASES))
    res = toy.conflicts(np.stack(ts), np.stack(rs))
    assert res.C1.tolist() == [c[1] for c in CASES]
    assert res.C2.tolist() == [c[2] for c in CASES]


def test_feasible_gives_F_one(toy):
    t, r = _idx(toy, CASES[1][0])
    assert toy.conflicts(t, r).F[0] == 1.0


def test_three_in_same_room_is_three_pairs():
    p = Problem([C(k, [MON9, TUE9], ["R1"]) for k in "PQR"])
    res = p.conflicts(np.zeros(3, int), np.zeros(3, int))
    assert (res.C1[0], res.C2[0]) == (0, 3)


def test_no_room_class_never_room_conflict():
    p = Problem([C("N1", [MON9, TUE9]), C("N2", [MON9, TUE9]),
                 C("F", [MON9], ["R1"], committed=True)])
    res = p.conflicts(np.zeros(2, int), np.zeros(2, int))
    assert (res.C1[0], res.C2[0]) == (0, 0)


def test_fixed_with_two_rooms_occupies_both():
    p = Problem([C("P", [MON9, TUE9], ["R1", "R2", "R3"]),
                 C("W", [MON9], ["R1", "R2"], committed=True)])
    for room_i, expected in [(0, 1), (1, 1), (2, 0)]:        # R1, R2 terpakai W; R3 bebas
        assert p.conflicts(np.array([0]), np.array([room_i])).C2[0] == expected
    assert p.conflicts(np.array([1]), np.array([0])).C2[0] == 0  # TUE9


def test_fixed_fixed_not_counted():
    p = Problem([C("P", [MON9, TUE9], ["R1"]),
                 C("X", [MON9], ["R2"], ["I9"], committed=True),
                 C("Y", [MON9], ["R2"], ["I9"], committed=True)])
    res = p.conflicts(np.array([0]), np.array([0]))
    assert (res.C1[0], res.C2[0]) == (0, 0)


def test_single_candidate_class_is_fixed():
    p = Problem([C("P", [MON9, TUE9], ["R1"]), C("S", [MON9], ["R1"])])  # S tidak committed
    assert [c.id for c in p.opt] == ["P"] and [c.id for c in p.fix] == ["S"]
    assert p.conflicts(np.array([0]), np.array([0])).C2[0] == 1


# ---------------------------------------------------------------- decode
def test_decode_round_and_clip():
    p = Problem([C("P", [MON9, MON10, TUE9, WED9], ["R1", "R2"]),
                 C("Q", [MON9, TUE9], ["R1"])])
    # layout: [t_P, t_Q, r_P, r_Q], K = [4, 2, 2, 1]
    assert p.K.tolist() == [4, 2, 2, 1]
    x = np.array([[1.49, 0.5, 0.51, 0.0],
                  [2.5, 1.0, 1.0, 0.0],
                  [99.0, -5.0, 7.0, 3.0]])     # di luar batas -> di-clip
    t, r = p.decode(x)
    assert t.tolist() == [[1, 1], [3, 1], [3, 0]]
    assert r.tolist() == [[1, 0], [1, 0], [1, 0]]


# ---------------------------------------------------------------- dataset asli
needs_data = pytest.mark.skipif(not (RAW / "pu-spr07-cs.xml").exists(),
                                reason="dataset belum diunduh")


@pytest.fixture(scope="module")
def real():
    return Problem.from_instance(parse_xml(RAW / "pu-spr07-cs.xml"))


@needs_data
def test_vectorized_matches_naive_on_real_data(real):
    rng = np.random.default_rng(0)
    x = rng.uniform(0, real.K - 1, size=(20, real.D))
    t, r = real.decode(x)
    res = real.conflicts(t, r)
    for m in range(len(x)):
        assert (res.C1[m], res.C2[m]) == real.conflicts_naive(t[m], r[m])


@needs_data
def test_unitime_committed_solution_is_conflict_free():
    """Solusi resmi UniTime (pu-spr07-cs-cs) seharusnya bebas bentrok dosen & ruang."""
    path = RAW / "pu-spr07-cs-cs.xml"
    if not path.exists():
        pytest.skip("file solusi belum diunduh")
    p = Problem.from_instance(parse_xml(path))
    t = np.array([c.solution_time for c in p.opt])
    r = np.array([c.solution_room for c in p.opt])
    res = p.conflicts(t, r)
    assert (res.C1[0], res.C2[0]) == (0, 0)
    assert p.conflicts_naive(t, r) == (0, 0)
