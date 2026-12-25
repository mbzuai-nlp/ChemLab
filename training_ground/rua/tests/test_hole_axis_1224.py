"""HOST2_HOLE_AXIS=1: a 15 mL tube goes into the hole of a rack along the hole's axis (rua/bodies/_twohand/around.py _line_out)."""
import numpy as np
import pytest

from rua.tests import test_around_1222 as TA

L, R_TUBE, SEAT, RIM = 0.110, 0.0085, (0.42, 0.12, 0.86), 0.080


def way(monkeypatch, sw, rack=True, start=(0.40, 0.34, 1.02)):
    """The tube hung 100 mm under the hand, to its seat: (the outcome's way, foot over the seat's height, foot beside the hole's axis: along the way, mm)."""
    monkeypatch.setenv("HOST2_HOLE_AXIS", sw)
    monkeypatch.setenv("HOST2_LINE_TRUE", "1")               # (as in the runs: without it the line is held to 2 mm only)
    a, rows = 0.0214, [TA.BENCH]                             # two plates with a hole of 21.4 mm round the seat's axis, their tops 45 and 80 mm over the seat
    for m, z in (("t", RIM - 0.002), ("u", 0.043)) if rack else ():
        rows += [TA.box(f"/r/rack/{m}{n}", -1, (SEAT[0] + x, SEAT[1] + y, SEAT[2] + z), s) for n, x, y, s in
                 (("e", 0.5 * a + 0.02, 0, (0.04, 0.24, 0.004)), ("w", -0.5 * a - 0.02, 0, (0.04, 0.24, 0.004)), ("n", 0, 0.5 * a + 0.05, (a, 0.10, 0.004)), ("s", 0, -0.5 * a - 0.05, (a, 0.10, 0.004)))]
    down, goal = 0.10, (SEAT[0], SEAT[1], SEAT[2] + 0.10)
    F = TA.finder([*rows, TA.rod("/r/tube/body", 0, (start[0], start[1], start[2] - down + L / 2), R_TUBE, L)], ["/r/tube"])
    q = TA.with_hand_at(F, "left", start)
    J = F.b["arms"]["left"]
    mv = TA.mover(F, q, J)
    p, R = mv.at(mv.fk(np.array([[q[n] for n in J]])), "left_hand_palm_link", (0.0, 0.0, 0.0))
    w, _j, _x, _g = TA.go(F, q, "left", goal, held={"left": ["/r/tube"]}, palm_w={"left": (R[0], p[0])})
    if w is None or w.Q is None:
        return w, None, None
    Q = np.asarray(w.Q)
    Q = np.concatenate([Q[:1]] + [a_ + (b_ - a_) * np.linspace(0, 1, 13)[1:, None] for a_, b_ in zip(Q[:-1], Q[1:])])
    pp, RR = mv.at(mv.fk(Q), "left_hand_palm_link", (0.0, 0.0, 0.0))
    foot = pp + RR @ (R[0].T @ (np.array([start[0], start[1], start[2] - down - TA.Z0]) - p[0]))
    return w, 1e3 * (foot[:, 2] - foot[-1, 2]), 1e3 * np.hypot(*(foot[:, :2] - foot[-1, :2]).T)


@pytest.mark.parametrize("start", [(0.40, 0.34, 1.02), (0.30, 0.30, 1.00), (0.46, 0.36, 1.06)])
def test_it_comes_down_on_the_holes_axis(monkeypatch, start):
    w, up, off = way(monkeypatch, "1", start=start)
    assert w is not None and "own axis into" in w.info["way"]
    low = up < 1e3 * RIM + 8.0
    k = np.nonzero(~low)[0][-1] + 1                          # from the last time it was 8 mm over the rack
    assert off[k:].max() < 0.5
    assert (up[:k][off[:k] < 40.0] > 1e3 * RIM + 3.0).all()  # and over the plate round the hole it was never lower than that


def test_off_is_the_way_of_before(monkeypatch):
    w, _up, _off = way(monkeypatch, "0")
    assert w is None or "own axis" not in str(w.info.get("way"))


def test_on_a_pad_nothing_changes(monkeypatch):
    """No opening there: 10 mm up nothing is near the tube any more."""
    a, b = way(monkeypatch, "0", rack=False)[0], way(monkeypatch, "1", rack=False)[0]
    assert (a is None) == (b is None) and (a is None or (a.Q is None and b.Q is None) or np.allclose(a.Q, b.Q))
    assert b is None or "own axis" not in str(b.info.get("way"))
