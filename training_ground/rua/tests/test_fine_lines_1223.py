"""HOST2_FINE_LINES (rua/bodies/_twohand/around.py): at the last margin the straight lines out of the start and into the goal are looked for once more, finely: solved to about
1 mm, 1 mm from things, for a held thing also level with a rise of 5 or 7 mm on the first 2 cm, and out of a goal that stands clear itself too.  Made-up scenes, the real robot model, no simulator."""
import numpy as np
import pytest

pytest.importorskip("warp")
from rua.tests import test_around_1222 as TA  # noqa: E402
from rua.tests import test_land_from_above_1223 as TL  # noqa: E402

AR = TA.AR


@pytest.mark.parametrize("roof", [0.018, 0.021])
def test_under_a_low_roof_the_held_thing_rises_a_little_and_goes_level(monkeypatch, roof):
    """A board 18 or 21 mm over the vial's top at its place: no line at 45 or 90 deg fits.  Before: level along the pan's top."""
    monkeypatch.setenv("HOST2_PLAN_WORK", "1")
    monkeypatch.setenv("HOST2_LAND_FROM_ABOVE", "1")
    monkeypatch.delenv("HOST2_FINE_LINES", raising=False)
    F0, q0, kw0, G0, w0, j0, _x = TL.way(0.0, roof=roof)
    assert F0.last.get("land") == 0 and TL.over_the_pan(F0, q0, kw0, G0, w0.Q, j0) < 0.001
    monkeypatch.setenv("HOST2_FINE_LINES", "1")
    F, q, kw, G, w, joints, _x = TL.way(0.0, roof=roof)
    assert w is not None and w.Q is not None and not w.goals and F.last.get("land") == 1
    assert TL.over_the_pan(F, q, kw, G, w.Q, joints) >= AR.FINE_LAND_M - 0.0005


def test_a_way_that_was_found_before_is_the_same(monkeypatch):
    """From over the pan a way is found at the wide margin: nothing of the new look is used."""
    monkeypatch.setenv("HOST2_LAND_FROM_ABOVE", "1")
    monkeypatch.setenv("HOST2_PLAN_WORK", "1")
    ways = []
    for on in ("0", "1"):
        monkeypatch.setenv("HOST2_FINE_LINES", on)
        F, _q, _kw, _G, w, _j, _x = TL.way(0.03)
        ways.append((w.Q, F.last.get("margin_mm")))
    assert ways[0][1] == ways[1][1] and ways[0][0].shape == ways[1][0].shape and np.allclose(ways[0][0], ways[1][0])


def test_the_fine_lines_are_lines(monkeypatch):
    F, q, kw, _G = TL.scene(0.0)
    J = F.b["arms"]["left"]
    mv, sc = F.picture(J, q, TA.ROOT, kw["held"], kw["palm_w"])
    x, h, m = np.array([[q[n] for n in J]]), [F.b["palms"]["left"]], int(round(AR.ESCAPE_M / AR.ESCAPE_STEP_M))
    args = (mv, sc, x, h, np.ones(len(J)), F._times(J, True), np.random.default_rng(0), 0)
    X0, good0, _e = F._lines(*args)
    X, good, end = F._lines(*args, fine=True)
    flat = AR.DIRS[AR.DIRS[:, 2] == 0.0]
    assert len(X0) == len(AR.DIRS) and len(X) == len(AR.DIRS) + len(flat) * len(AR.FINE_RISE_M) and set(end) == {0} and X.shape[1] == m + 1
    p0 = mv.at(mv.fk(x), *h[0])[0][0]
    D, rise = np.concatenate([AR.DIRS] + [flat] * len(AR.FINE_RISE_M)), np.concatenate([np.zeros(len(AR.DIRS)), np.repeat(AR.FINE_RISE_M, len(flat))])
    seen = 0
    for i in range(len(X)):
        for k in range(2, int(good[i]) + 1, 2):
            s = k * AR.ESCAPE_STEP_M
            want = p0 + D[i] * s + np.array([0.0, 0.0, rise[i] * min(1.0, s / AR.FINE_RUN_M)])
            assert np.linalg.norm(mv.at(mv.fk(X[i][[k]]), *h[0])[0][0] - want) < AR.FINE_POS_M + 1e-6
            seen += rise[i] > 0
    assert seen > 20


def test_a_goal_that_stands_clear_in_a_chamber_gets_its_lines_too(monkeypatch):
    """The empty hand's goal stands 17 mm clear in a box open towards the robot.  Before, lines were made only for ends that stand too near to something: none here, and the opening was left to chance."""
    monkeypatch.setenv("HOST2_PLAN_WORK", "1")
    F = TA.finder([TA.BENCH])
    J = F.b["arms"]["left"]
    q = TA.with_hand_at(F, "left", (0.30, 0.45, 1.15))
    x, g, R = TA.solve(F, q, "left", (0.42, 0.10, 1.12), J)
    c, lo, hi, x0, x1 = np.asarray(g) + [0, 0, TA.Z0], 0.135, 0.055, g[0] - 0.12, g[0] + 0.16
    m, w, h, z = 0.5 * (x0 + x1), x1 - x0, lo + hi, c[2] + 0.5 * (hi - lo)
    rows = [TA.BENCH] + [TA.box(f"/r/box/{n}", -1, p, s) for n, p, s in (("low", (m, c[1], c[2] - lo - 0.005), (w, 0.34, 0.01)), ("roof", (m, c[1], c[2] + hi + 0.005), (w, 0.34, 0.01)),
            ("back", (x1 + 0.005, c[1], z), (0.01, 0.34, h)), ("left", (m, c[1] + 0.075, z), (w, 0.01, h)), ("right", (m, c[1] - 0.075, z), (w, 0.01, h)))]
    X, got = TA.swing(np.array([q[n] for n in J]), x, 40), {}
    for on in ("0", "1"):
        monkeypatch.setenv("HOST2_FINE_LINES", on)
        F1, asked = TA.finder(rows), []
        old = F1._lines
        monkeypatch.setattr(F1, "_lines", lambda mv, sc, ends, *a, **k: asked.append((len(ends), bool(k.get("fine")))) or old(mv, sc, ends, *a, **k))
        F1.way(J, q, X, [("left", g, R)], TA.ROOT, limit_s=1.2)
        got[on] = asked
    assert not any(f for _n, f in got["0"]) and any(f and n >= 1 for n, f in got["1"]) and sum(n for n, _f in got["1"]) > sum(n for n, _f in got["0"])
