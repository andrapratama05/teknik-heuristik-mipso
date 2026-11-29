import numpy as np
from _builders import MON9, MON10, TUE9, WED9, C

from mipso_uctp.baseline import greedy_schedule, random_sampling
from mipso_uctp.problem import Problem


def _toy():
    # 4 kelas berebut 1 ruang di 4 slot + 1 kelas tetap di MON9 R1 -> butuh tepat 1 slot per kelas
    slots = [MON9, MON10, TUE9, WED9]
    return Problem([C(k, slots, ["R1"]) for k in "ABC"]
                   + [C("X", [MON9], ["R1"], committed=True)])


def test_greedy_solves_toy_and_counts_match_naive():
    p = _toy()
    for seed in range(5):
        r = greedy_schedule(p, seed)
        assert r.success and (r.C1, r.C2) == (0, 0)
        assert p.conflicts_naive(r.t_idx, r.r_idx) == (0, 0)
        assert 0 not in r.t_idx            # MON9 diisi kelas tetap X


def test_greedy_reproducible():
    p = _toy()
    a, b = greedy_schedule(p, 3), greedy_schedule(p, 3)
    assert np.array_equal(a.t_idx, b.t_idx) and np.array_equal(a.r_idx, b.r_idx)


def test_greedy_reports_unavoidable_conflict():
    # 3 kelas, 1 ruang, hanya 2 slot -> minimal 1 bentrok
    p = Problem([C(k, [MON9, TUE9], ["R1"]) for k in "PQR"])
    r = greedy_schedule(p, 0)
    assert not r.success and (r.C1, r.C2) == (0, 1)
    assert p.conflicts_naive(r.t_idx, r.r_idx) == (0, 1)


def test_random_sampling_shape_and_range():
    p = _toy()
    c = random_sampling(p, 25, seed=0, batch=10)
    assert c.shape == (25,) and c.min() >= 0
