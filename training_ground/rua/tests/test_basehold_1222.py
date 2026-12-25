"""the held base pushes no harder than the real robot (rua/bodies/_twohand/basehold.py)."""
import numpy as np

from rua.bodies._twohand.basehold import BaseHold

DT, M, I = 1 / 120, 71.6, (30.0, 2.5)
LIM = {"push_n": 188.0, "weight_n": 702.0, "tip_nm": 119.0, "turn_nm": 38.0}
G = {"push_n": 60.0, "weight_n": 60.0, "tip_nm": 60.0, "turn_nm": 60.0}


def run(x0, outside, n=2400, wall=None):
    """One rigid body on its place 0: pose x (6), an outside force (6, N / N m) for some steps, a wall that x[0] cannot pass.
    -> the path, the largest force the hold put on it."""
    h, x, v = BaseHold(M, I, LIM, DT), np.array(x0, float), np.zeros(6)
    m = np.array([M] * 3 + [I[0]] * 2 + [I[1]])
    P, F = [], np.zeros(6)
    for k in range(n):
        w = h.write(v, -60.0 * x, np.zeros(6), G)
        F = np.maximum(F, np.abs((w - v) * m / DT))
        v = w + outside(k) * DT / m
        if wall is not None and x[0] + v[0] * DT < wall:
            v[0] = (wall - x[0]) / DT
        x = x + v * DT
        P.append(x.copy())
    return np.array(P), F, h


def test_under_the_limit_nothing_changes():
    h = BaseHold(M, I, LIM, DT)
    rng = np.random.default_rng(0)
    for _ in range(300):
        now = rng.normal(0, 0.05, 6)
        want = now + rng.normal(0, 0.004, 6)
        assert (h.write(now, want, np.zeros(6), G) == want).all()
    assert h.steps == 0


def test_a_wall_gets_no_more_than_the_wheels_give():
    P, F, h = run([0.35, 0, 0, 0, 0, 0], lambda k: np.zeros(6), wall=0.30)              # 0.30 m off its place and something solid in between
    assert P[-1, 0] >= 0.30 - 1e-9 and F[0] <= 188.0 * 1.001 and h.steps > 1000


def test_it_comes_back_without_swinging():
    for i, x in ((0, 0.35), (1, -0.1), (2, 0.02), (3, 0.05), (4, -0.05), (5, 0.3)):
        x0 = np.zeros(6)
        x0[i] = x
        P, F, _h = run(x0, lambda k: np.zeros(6))
        assert abs(P[-1, i]) < 1e-4, (i, P[-1, i])
        assert (np.sign(x) * P[:, i]).min() > -0.15 * abs(x), (i, "swings past its place")
        lim = [188.0, 188.0, 702.0, 119.0, 119.0, 38.0]
        assert (F <= np.array(lim) * 1.001).all()


def test_a_usual_push_does_not_move_it():
    P, _F, h = run(np.zeros(6), lambda k: np.array([-45.0, 0, 0, 0, 45.0 * 1.2, 45.0 * 0.4]))
    assert h.steps == 0 and np.abs(P[:, :3]).max() < 1e-3 and np.abs(P[:, 3:]).max() < 0.01


def test_a_limit_that_is_not_given_is_none():
    b = BaseHold(71.6, (30.0, 2.5), {"push_n": 188.0, "turn_nm": 38.0}, 1.0 / 120.0)
    got = b.write((0.0,) * 6, (3.0, 0.0, 9.0, 8.0, 7.0, 0.0), (0.0,) * 6, {"push_n": 12.0, "weight_n": 60.0, "tip_nm": 60.0, "turn_nm": 12.0})
    assert got[2:5].tolist() == [9.0, 8.0, 7.0] and 0.0 < got[0] < 0.03                    # height and tilt as asked, the thrust limited
