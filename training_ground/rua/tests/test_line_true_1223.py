"""HOST2_LINE_TRUE=1: the way of a slim thing along its own axis into an opening stays on that axis (rua/bodies/_twohand/around.py _line_out)."""
import numpy as np
import pytest

from rua.tests import test_around_1222 as TA

L, SEAT = 0.178, (0.42, 0.12, 0.86)


def way(monkeypatch, sw):
    """A 5 mm tube, hung 200 mm under the hand, into a ring 115 mm over its seat: how far its foot is beside the axis on the way down (mm)."""
    monkeypatch.setenv("HOST2_LINE_TRUE", sw)
    a = 0.012                                                # four bars round a hole of 12 mm (the rack's 6.5 mm is asked of its own mesh in a record of the project)
    bars = [TA.box(f"/r/rack/{n}", -1, (SEAT[0] + x, SEAT[1] + y, SEAT[2] + 0.115), s) for n, x, y, s in
            (("e", 0.5 * a + 0.02, 0, (0.04, 0.10, 0.004)), ("w", -0.5 * a - 0.02, 0, (0.04, 0.10, 0.004)), ("n", 0, 0.5 * a + 0.02, (a, 0.04, 0.004)), ("s", 0, -0.5 * a - 0.02, (a, 0.04, 0.004)))]
    start, goal, down = (0.40, 0.34, 1.22), (SEAT[0], SEAT[1], SEAT[2] + 0.20), 0.20
    tube = TA.rod("/r/tube/body", 0, (start[0], start[1], start[2] - down + L / 2), 0.0025, L)
    F = TA.finder([TA.BENCH, *bars, tube], ["/r/tube"])
    q = TA.with_hand_at(F, "left", start)
    J = F.b["arms"]["left"]
    mv = TA.mover(F, q, J)
    p, R = mv.at(mv.fk(np.array([[q[n] for n in J]])), "left_hand_palm_link", (0.0, 0.0, 0.0))
    w, joints, _x, _g = TA.go(F, q, "left", goal, held={"left": ["/r/tube"]}, palm_w={"left": (R[0], p[0])})
    assert w is not None and "own axis into" in w.info["way"]
    pp, RR = mv.at(mv.fk(np.asarray(w.Q)), "left_hand_palm_link", (0.0, 0.0, 0.0))
    foot = pp + RR @ (R[0].T @ (np.array([start[0], start[1], start[2] - down - TA.Z0]) - p[0]))
    end = foot[-1]
    into = foot[(foot[:, 2] < end[2] + 0.115) & (np.hypot(*(foot[:, :2] - end[:2]).T) < 0.02)]
    assert len(into) > 5
    return 1e3 * float(np.hypot(*(into[:, :2] - end[:2]).T).max())


def test_the_foot_stays_on_the_axis(monkeypatch):
    assert way(monkeypatch, "0") > 0.5 > 0.3 > way(monkeypatch, "1")


def test_no_plate_goes_between_the_balls_of_a_slim_thing(monkeypatch):
    from rua.bodies._twohand.spheres import of_thing

    def unseen(r, long):
        """The longest stretch of its middle line that lies in none of its balls (mm), and how many balls it has."""
        t = np.linspace(0, 2 * np.pi, 17)[:-1]
        s = of_thing([np.array([[r * np.cos(a), r * np.sin(a), z] for z in (0.0, long) for a in t])])
        z = np.linspace(0.0, long, 1000)
        out = (np.linalg.norm(np.array([[0, 0, v] for v in z])[:, None] - s[None, :, :3], axis=2) - s[None, :, 3]).min(1) > 0
        best = run = 0
        for o in out:
            run = run + 1 if o else 0
            best = max(best, run)
        return 1e3 * long * best / len(z), len(s)

    monkeypatch.setenv("HOST2_LINE_TRUE", "0")
    old, wide = unseen(0.0025, L), unseen(0.012, 0.10)
    monkeypatch.setenv("HOST2_LINE_TRUE", "1")
    assert old[0] > 8.0 and unseen(0.0025, L)[0] < 1.5       # (the rack's deck is 2 mm thick)
    assert unseen(0.012, 0.10) == wide                       # a thing thicker than the slack keeps its balls
