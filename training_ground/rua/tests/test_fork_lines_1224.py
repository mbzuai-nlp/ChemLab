"""HOST2_FORK_LINES: a held thing leaves the fork it stands in, and comes into it, along the fork's own open side, at whatever angle that lies to the robot."""
import math

import numpy as np
import pytest

pytest.importorskip("warp")
from rua.bodies._twohand import around as AR  # noqa: E402
from rua.host2 import hand_words as HW  # noqa: E402
from rua.tests import test_around_1222 as T  # noqa: E402

HOME, SIDE = (0.55, -0.10, 0.95), "right"                    # the tool's foot in its stand (action frame); a pipette 0.40 m long, held 0.32 m over its foot
RL = np.array(HW.rot_ypr(0, 0, 90.0)) @ np.array(T.S.PALM_IN_HAND[SIDE])          # fingers forward, palm left


def _turned(name, body, xyz, size, a):
    m = np.array(T.at(*xyz), float)
    m[0, :3], m[1, :3], m[2, 2] = size[0] * np.array([math.cos(a), math.sin(a), 0]), size[1] * np.array([-math.sin(a), math.cos(a), 0]), size[2]
    return (name, body, "Cube", {"axis": 2, "r": 0.0, "h": 0.0, "a": 0.5}, m)


def _stand(opens, foot):
    """The lab's own stand round its column: twelve teeth 24 x 22 x 32 mm, a slot every 30 deg; the tool's slot opens at `opens` deg from the robot's forward.  The tool: a shaft of 10 mm radius, a handle on the teeth."""
    u = np.array([math.cos(math.radians(opens)), math.sin(math.radians(opens))])
    c = np.array(HOME[:2]) - 0.08 * u
    rows = [T.rod("/r/stand/head", -1, (*c, HOME[2] + 0.264), 0.066, 0.016), T.box("/r/bench", -1, (c[0], c[1], HOME[2] - 0.08), (0.24, 0.24, 0.04))]
    for k in range(12):
        a = math.radians(opens + 15 + 30 * k)
        rows.append(_turned(f"/r/stand/tooth{k}", -1, (*(c + 0.0845 * np.array([math.cos(a), math.sin(a)])), HOME[2] + 0.264), (0.024, 0.022, 0.032), a))
    x = np.array(HOME) + foot
    return rows + [T.rod("/r/tool_pipette/shaft", 0, (x[0], x[1], x[2] + 0.19), 0.0092, 0.18), T.box("/r/tool_pipette/handle", 0, (x[0], x[1], x[2] + 0.338), (0.030, 0.026, 0.115))], u, c


def _ask(opens, a, b):
    """The finder's answer for the move of the held tool from its home + a to its home + b; -> (way, the foot's level places against the home along the way (along the open side, beside it), m)."""
    rows, u, c = _stand(opens, np.array(a))
    F = T.finder(rows, ["/r/tool_pipette"])
    q, J = T.rest(), list(F.b["torso"]) + F.b["arms"][SIDE]
    grip = np.array(HOME) + [0.0135, -0.07, 0.323]             # the palm's own point beside the handle, as a pinch holds it (measured, a policy's grip)
    x0, _g, _R = T.solve(F, q, SIDE, grip + a, J, RL)
    q.update(zip(J, x0))
    x1, g1, _R = T.solve(F, q, SIDE, grip + b, J, RL)
    mv, h = T.mover(F, q, J), F.b["palms"][SIDE]
    p, R = mv.at(mv.fk(x0[None]), h[0], (0.0, 0.0, 0.0))
    w = F.way(J, q, T.swing(x0, x1), [(SIDE, g1, RL)], T.ROOT, held={SIDE: ["/r/tool_pipette"]}, palm_w={SIDE: (R[0], p[0])}, speed=(0.15, 30.0), limit_s=4.0)
    Q = T.swing(x0, x1) if w is None else w.Q
    assert Q is not None, w.info
    Y, _s = F._dense(mv, Q, np.array([F.b["lever"][n] for n in J]), 0.003)
    P, _R = mv.at(mv.fk(Y), *h)
    d = (P - P[0] + a)[:, :2]
    return w, d @ u, d @ np.array([-u[1], u[0]])


def _off(along, beside):
    """How far beside the slot's middle (m) the tool is on the leg next to its place, 8 to 20 mm away from it."""
    d = np.hypot(along, beside)
    if d[0] > d[-1]:                                         # (the way into the stand, from its end)
        d, beside = d[::-1], beside[::-1]
    k = np.arange(len(d)) < int(np.argmax(d > 0.020))
    k &= d > 0.008
    assert k.any()
    return float(np.abs(beside[k]).max())


ASIDE = (0.02, 0.24, 0.10)


@pytest.mark.parametrize("opens", [120.0, -120.0, -150.0])      # 15 deg beside the finder's level lines, as the 10 mL pipette's slot
def test_out_of_the_fork_along_its_open_side(opens, monkeypatch):
    monkeypatch.setenv("HOST2_FORK_LINES", "1")
    w, x, y = _ask(opens, (0, 0, 0), ASIDE)
    assert w is not None and w.goals is None and _off(x, y) < 0.0035, (w and w.info, _off(x, y))


def test_into_the_fork_along_its_open_side(monkeypatch):
    monkeypatch.setenv("HOST2_FORK_LINES", "1")
    w, x, y = _ask(120.0, ASIDE, (0, 0, 0.008))
    assert w is not None and w.goals is None and _off(x, y) < 0.0025, (w and w.info, _off(x, y))


def test_straight_up_stays_as_asked(monkeypatch):
    monkeypatch.setenv("HOST2_FORK_LINES", "1")
    F = _ask(120.0, (0, 0, 0), (0, 0, 0.05))
    assert F[0] is None


def test_nothing_without_a_fork(monkeypatch):
    """Not in a fork (a hand's breadth out of it, a bottle on a bench, a tube in a closed hole): no line of its own, the same answer."""
    monkeypatch.setenv("HOST2_FORK_LINES", "1")
    seen = []
    was = AR.Finder._fork
    monkeypatch.setattr(AR.Finder, "_fork", lambda self, *a: seen.append(was(self, *a)) or seen[-1])
    _ask(120.0, (-0.10, 0.17, 0.02), ASIDE)
    assert seen and all(s is None for s in seen)


def test_off_is_as_before(monkeypatch):
    monkeypatch.delenv("HOST2_FORK_LINES", raising=False)
    monkeypatch.setattr(AR.Finder, "_fork", lambda *a: pytest.fail("looked at with the switch off"))
    w, x, y = _ask(120.0, (0, 0, 0), ASIDE)
    assert w is not None and _off(x, y) > 0.0035              # the fault: along the nearest of the lines every 45 deg
