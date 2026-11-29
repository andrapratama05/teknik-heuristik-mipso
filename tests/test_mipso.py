import numpy as np
import pytest
from _builders import MON9, MON10, TUE9, WED9, C

from mipso_uctp.mipso import constriction_factor, run_mipso, trace_mipso
from mipso_uctp.problem import Problem

PARAMS = {"variant": "mipso", "c1": 2.05, "c2": 2.05, "w": 0.7, "T_max": 200,
          "v_init_low": -1.0, "v_init_high": 1.0}


@pytest.fixture
def toy():
    # 4 kelas berebut 1 ruang di 4 slot -> solusi bebas bentrok ada
    slots = [MON9, MON10, TUE9, WED9]
    return Problem([C(k, slots, ["R1"]) for k in "ABCD"])


def test_constriction_factor_clerc():
    assert constriction_factor(2.05, 2.05) == pytest.approx(0.729843788, abs=1e-9)
    with pytest.raises(ValueError):
        constriction_factor(2.0, 2.0)


def test_reproducible_with_same_seed(toy):
    a, b = run_mipso(toy, 5, 42, PARAMS), run_mipso(toy, 5, 42, PARAMS)
    assert a.iterations == b.iterations and a.best_F == b.best_F
    assert np.array_equal(a.hist_C, b.hist_C) and np.array_equal(a.best_t, b.best_t)


def test_solves_toy_and_history_monotone(toy):
    r = run_mipso(toy, 10, 0, PARAMS)
    assert r.success and r.best_F == 1.0 and r.C1 + r.C2 == 0
    assert len(r.hist_C) == r.iterations + 1
    assert np.all(np.diff(r.hist_C) <= 0)            # gbest tidak pernah memburuk
    assert toy.conflicts_naive(r.best_t, r.best_r) == (0, 0)


def test_trace_matches_run_and_formula():
    """trace_mipso memakai alur yang sama dengan run_mipso, dan tiap langkah sesuai rumus."""
    from mipso_uctp.demo import mini_problem
    from mipso_uctp.mipso import _coefficients

    p = mini_problem()
    run = run_mipso(p, 3, 7, PARAMS)
    tr = trace_mipso(p, 3, 7, PARAMS)
    assert [s["gbest_F"] for s in tr] == run.hist_F.tolist()
    _, chi, c1, c2, w = _coefficients(PARAMS)
    K = p.K.astype(float)
    for s in tr[1:]:
        v = chi * (w * s["v_prev"] + c1 * s["r1"] * (s["pbest_prev"] - s["x_prev"])
                   + c2 * s["r2"] * (s["gbest_prev"] - s["x_prev"]))
        v = np.clip(v, -K, K)
        assert np.allclose(s["v"], v)
        assert np.allclose(s["x"], np.clip(s["x_prev"] + v, 0, K - 1))


def test_ppt_w_variant_runs(toy):
    r = run_mipso(toy, 5, 0, {**PARAMS, "variant": "ppt_w"})
    assert r.variant == "ppt_w" and 0 < r.best_F <= 1
