"""HOST2_PORT_AXIS=1: a syringe goes into a channel that lies along the channel's axis (rua/bodies/_twohand/port_axis.py, around.py)."""
import numpy as np
import pytest

from rua.bodies._twohand import port_axis as PA
from rua.tests import test_around_1222 as TA

R_BARREL, L, HOLD, HALF, LONG = 0.0082, 0.130, 0.095, 0.0092, 0.0255      # a 10 mL syringe's barrel , longer here and held 95 mm over its end: the palm-down hand of these tests has its fingers' roots 80 mm to the side; the channel's half opening and its length
SEAT, X, Z = 0.100, 0.42, 1.05                                            # where its end comes to be, on an axis along y; the mouth to the left


def lying(name, body, xyz, r, h):
    n, b, k, p, m = TA.rod(name, body, xyz, r, h)
    return (n, b, k, dict(p, axis=1), m)


def way(monkeypatch, sw, start, channel="lrou", line=False):
    """-> (the way finder's word, the end of the barrel along the axis short of the seat, beside the axis: mm, all along the way).  line: the hand goes straight there, as the arm does it, not by a swing of its joints."""
    monkeypatch.setenv("HOST2_PORT_AXIS", sw)
    monkeypatch.setenv("HOST2_LINE_TRUE", "1")
    rows, t, y = [TA.BENCH], 0.005, SEAT + LONG / 2
    if channel:
        rows += [TA.box(f"/r/block/{n}", -1, (X + dx, y, Z + dz), (s[0], LONG, s[1])) for n, dx, dz, s in
                 [p for p in (("l", HALF + t / 2, 0, (t, 0.024)), ("r", -HALF - t / 2, 0, (t, 0.024)), ("o", 0, HALF + t / 2, (2 * HALF, t)), ("u", 0, -HALF - t / 2, (2 * HALF, t))) if p[0] in channel]]
    rows.append(lying("/r/syringe/body", 0, (start[0], start[1] - HOLD + L / 2, start[2]), R_BARREL, L))
    rows.append(TA.box("/r/syringe/flange", 0, (start[0] + 0.004, start[1] - HOLD + L, start[2]), (0.024, 0.002, 0.012)))       # to one side: it turns the line laid through all of it
    F = TA.finder(rows, ["/r/syringe"])
    q = TA.with_hand_at(F, "left", start)
    J, goal = F.b["arms"]["left"], (X, SEAT + HOLD, Z)
    mv = TA.mover(F, q, J)
    p, R = mv.at(mv.fk(np.array([[q[n] for n in J]])), "left_hand_palm_link", (0.0, 0.0, 0.0))
    kw = dict(held={"left": ["/r/syringe"]}, palm_w={"left": (R[0], p[0])})
    if line:
        W, now = [np.array([q[n] for n in J])], dict(q)
        for s in np.linspace(0, 1, 40)[1:]:
            x1, g, R1 = TA.solve(F, now, "left", tuple(np.array(start) + s * (np.array(goal) - start)), J)
            W.append(x1)
            now.update(zip(J, x1))
        W = np.array(W)
        w = F.way(J, q, W, [("left", g, R1)], TA.ROOT, limit_s=4.0, **kw)
    else:
        w, _j, x1, _g = TA.go(F, q, "left", goal, **kw)
        W = TA.swing(np.array([q[n] for n in J]), x1)
    Q = W if w is None or w.Q is None else np.asarray(w.Q)
    Q = np.concatenate([Q[:1]] + [a + (b - a) * np.linspace(0, 1, 13)[1:, None] for a, b in zip(Q[:-1], Q[1:])])
    pp, RR = mv.at(mv.fk(Q), "left_hand_palm_link", (0.0, 0.0, 0.0))
    end = pp + RR @ (R[0].T @ (np.array([start[0], start[1] - HOLD, start[2] - TA.Z0]) - p[0]))
    return w, 1e3 * (end[:, 1] - end[-1, 1]), 1e3 * np.hypot(*(end[:, ::2] - end[-1, ::2]).T)


def inside(short, off) -> float:
    """The most the end was beside the axis from the last time it was out before the mouth."""
    k = np.nonzero((short > 1e3 * LONG + 4.0) | (off > 40.0))[0]
    return float(off[k[-1] + 1 if len(k) else 0:].max())


STARTS = [(0.40, 0.34, 1.12), (0.36, 0.26, 1.00), (0.48, 0.30, 1.02)]
SLANT = [(X + 0.024, 0.34, Z + 0.004), (X - 0.022, 0.34, Z + 0.008)]                      # from here the straight line comes to the rim 4 to 5 mm beside the axis


@pytest.mark.parametrize("start", STARTS)
def test_it_goes_in_along_the_axis(monkeypatch, start):
    w, short, off = way(monkeypatch, "1", start)
    assert w is not None and "own axis into" in w.info["way"]
    assert inside(short, off) < 1.0
    n = len(w.Q) - w.led_from                                             # from there on the hand is held to its line as measured, and goes slowly
    assert short[w.led_from * 12] > 1e3 * LONG and np.diff(w.cum)[-(n - 1):].min() >= 0.99 * 0.005 / (PA.INTO_M_S / 120.0)


@pytest.mark.parametrize("start", SLANT)
def test_a_slanting_straight_way_was_let_pass(monkeypatch, start):
    w, short, off = way(monkeypatch, "0", start, line=True)
    assert (w is None or w.Q is None, w and w.info, inside(short, off) > 3.0) == (True, None, True)
    w, short, off = way(monkeypatch, "1", start, line=True)
    assert w is not None and "own axis into" in w.info["way"] and inside(short, off) < 1.0


def test_on_the_axis_already_the_way_is_left_alone(monkeypatch):
    w = way(monkeypatch, "1", (X, 0.30, Z), line=True)[0]
    assert (w and w.info) is None


def test_in_the_open_nothing_changes(monkeypatch):
    a, b = way(monkeypatch, "0", STARTS[0], channel=""), way(monkeypatch, "1", STARTS[0], channel="")
    assert (a[0] is None) == (b[0] is None) and np.allclose(a[1], b[1]) and np.allclose(a[2], b[2])


@pytest.mark.parametrize("round_it", ["u", "lru", "lro"])
def test_a_trough_or_a_rim_is_no_channel(monkeypatch, round_it):
    """Open to one side: a bottle that lies over a rim to pour, a tube on a cradle: the way there is as before."""
    for start, line in ((STARTS[0], False), (SLANT[0], True)):
        a, b = way(monkeypatch, "0", start, channel=round_it, line=line), way(monkeypatch, "1", start, channel=round_it, line=line)
        assert (a[0] is None) == (b[0] is None) and len(a[1]) == len(b[1]) and np.allclose(a[1], b[1]) and np.allclose(a[2], b[2])


def test_the_axis_of_a_thing_with_a_flange():
    t = np.linspace(-0.04, 0.04, 9)
    ball = np.array([[x, 0.0, 0.0, 0.0082] for x in t] + [[-0.04, 0.012, 0.0, 0.002]])
    ax = np.eye(3)
    line = np.array([np.cos(0.03), np.sin(0.03), 0.0])
    assert np.allclose(np.abs(PA.own_line(ball, line, ax)), [1, 0, 0])
    assert np.allclose(np.abs(PA.own_line(ball, np.zeros(3), ax)), [1, 0, 0])
    short = np.array([[x, y, 0.0, 0.02] for x in (-0.01, 0.01) for y in (-0.01, 0.01)])
    assert not np.abs(PA.own_line(short, np.zeros(3), ax)).any()              # a beaker has none
    far = np.array([np.cos(0.3), np.sin(0.3), 0.0])
    assert np.allclose(PA.own_line(ball, far, ax), far)


@pytest.mark.parametrize("sw", ["0", "1"])
def test_the_port_s_line_says_what_is_true_with_it(monkeypatch, sw):
    from rua.skills import _seat_axis as SA

    monkeypatch.setenv("HOST2_SEAT_AXIS", "2")
    monkeypatch.setenv("HOST2_PORT_AXIS", sw)
    d = {"place": {"axis_seat": {"deg": 109.0, "short": 500.0, "beside": 300.0, "port": {"across": 1.5, "short": 2.4, "past": 12.0, "deg": 10.0}, "seat": [0.6, 0.1, 1.25], "along": [-1.0, 0.0, 0.0],
                                 "hand": {"ypr": [101.5, -82.9, -112.9], "at": [0.5969, 0.1016, 1.2478], "out": [0.5383, 0.1016, 1.2347], "stop": None}}}, "hand": "right"}
    s = SA.text(d)
    assert "along that axis only" in s and "it is seated" in s.replace("where it is seated", "it is seated") and ("from another side it meets" in s) == (sw == "0")


@pytest.mark.parametrize("planned_free", [True, False])
def test_other_bends_of_the_arm_only_when_the_planned_one_has_no_way(monkeypatch, planned_free):
    """The elbow met the Ignite's housing with the arm bent as it was planned (k 215); bent otherwise it has room.  A line that goes as planned is taken as it is, nothing else is looked at."""
    asked = []

    class Mv:
        joints, link = ["a", "b"], {"palm": (3,)}
        fk, at = staticmethod(lambda X: X), staticmethod(lambda F, *h: (np.zeros((1, 3)), np.eye(3)[None]))

        @staticmethod
        def solve(X0, *a, **k):
            asked.append(len(X0))
            return X0, np.ones(len(X0), bool)

    class Sc:
        is_held, lf, own, ghost, links, n = np.array([False, False, True]), np.array([1, 3, 3]), np.zeros(1, bool), np.zeros((3, 1), bool), ["elbow", "palm", "held"], 1
        port_out = np.zeros(3)

        @staticmethod
        def pairs(X):                                                          # the elbow has room only bent by more than .3; the hand is always near
            return np.stack([np.stack([np.abs(X).max(1) - 0.3, np.full(len(X), 0.0), np.full(len(X), 0.0)], 1)], 2)
    lines = []

    class Fd:
        b = {"palms": {"right": ("palm", (0, 0, 0))}, "arms": {"right": ["a", "b"], "left": []}}

        @staticmethod
        def _line_out(mv, sc, x, side, goal):
            lines.append(np.array(x))
            return np.stack([x, x]) if planned_free or np.abs(x).max() > 0.3 else None
    got = list(PA.legs(Fd(), Mv, Sc, np.zeros((2, 2)), "right"))
    if planned_free:
        assert len(got) == 1 and not np.abs(got[0]).any() and not asked and len(lines) == 1
    else:
        assert got and all(np.abs(g).max() - 0.3 >= PA.ROOM_M for g in got) and asked.count(PA.BENDS) == 2          # (near a pose taken by chance, then exactly there)
        assert np.abs(lines[1]).max() >= 0.3 + PA.ROOM_M and all(np.abs(x).max() >= 0.3 - PA.ROOM_M for x in lines[1:])


def test_a_bend_whose_elbow_meets_something_half_way_out_is_not_the_first_to_be_tried():
    """06:06, k 206 held by two fingers: at the seat the elbow had 20 mm, 30 mm further out it stood 1 mm in the housing; the bends are drawn out along the axis all at once before one is looked at closely."""
    class Mv:
        @staticmethod
        def solve(Y, h, to, cost, **k):
            return np.asarray(Y) + [0.0, 0.01], np.array([True, True, len(Y) < 3 or k["nom"][2][1] < 0.02])

    class Sc:
        port_out = np.array([1.0, 0.0, 0.0])
    room = lambda Y: np.where(np.asarray(Y)[:, 0] > 0.5, 0.030 - np.asarray(Y)[:, 1], 0.020)          # noqa: E731 - the second arm pose comes nearer the farther the hand is out
    r = PA.drawn_out(Mv, Sc, np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]]), ("palm", (0, 0, 0)), np.zeros(3), np.eye(3), np.ones(2), room)
    assert r[0] == pytest.approx(0.020) and r[1] == pytest.approx(0.030 - 0.01 * round(PA.OUT_M / PA.IN_STEP_M)) and r[2] == -1.0          # the third: no arm pose leads on


def test_bends_are_solved_in_two_goes_and_leave_the_other_arm_alone():
    calls = []

    class Mv:
        @staticmethod
        def solve(X0, h, to, cost, **k):
            calls.append((np.array(X0), k))
            return np.array(X0), np.arange(len(X0)) % 2 == 0
    x = np.array([0.1, 0.2, 0.3])
    Y = PA.bends(Mv, x, np.array([True, True, False]), ("palm", (0, 0, 0)), np.zeros(3), np.eye(3), np.ones(3))
    assert len(calls) == 2 and "nom" in calls[0][1] and calls[1][1]["null"] == 0.0 and calls[1][1]["pos_tol"] <= 1e-4 and len(Y) == PA.BENDS // 2
    assert (calls[0][0][:, 2] == 0.3).all() and np.abs(calls[0][0][:, :2] - x[:2]).max() > 0.5


def test_a_busy_machine_still_looks_at_one_bend(monkeypatch):
    """The time counts from the first bend on, and the first is looked at however long the getting ready took (loaded machine: 1.1 s of the 1.5)."""
    t = [0.0]

    def clock():
        t[0] += 10.0
        return t[0]
    monkeypatch.setattr(PA.time, "perf_counter", clock)
    good = np.array([0.5, 0.0])
    monkeypatch.setattr(PA, "from_outside", lambda *a: [good])
    monkeypatch.setattr(PA, "bends", lambda *a: np.zeros((0, 2)))
    monkeypatch.setattr(PA, "drawn_out", lambda mv, sc, Z, *a: np.full(len(Z), 0.02))

    class Mv:
        joints, link = ["a", "b"], {"palm": (3,)}
        fk, at = staticmethod(lambda X: X), staticmethod(lambda F, *h: (np.zeros((1, 3)), np.eye(3)[None]))

    class Sc:
        is_held, lf, own, ghost, links, n = np.array([False, False, True]), np.array([1, 3, 3]), np.zeros(1, bool), np.zeros((3, 1), bool), ["elbow", "palm", "held"], 1
        pairs = staticmethod(lambda X: np.full((len(X), 3, 1), 0.02))

    class Fd:
        b = {"palms": {"right": ("palm", (0, 0, 0))}, "arms": {"right": ["a", "b"], "left": []}}
        _line_out = staticmethod(lambda mv, sc, x, side, goal: None if not np.abs(x).any() else np.stack([x, x]))
    got = list(PA.legs(Fd(), Mv, Sc, np.zeros((2, 2)), "right"))
    assert len(got) == 1 and (got[0][0] == good).all()


def test_the_rule_for_thin_tips_does_not_take_a_thick_thing_into_a_port():
    """06:17, k 215 held by two fingers: HOST2_TIP_LINE took the syringe for a tip in a mouth; its short line began 5 mm deep in the housing and PA.legs was not asked."""
    import inspect

    from rua.bodies._twohand import around as AR
    src = inspect.getsource(inspect.unwrap(AR.Finder.way))
    assert "None if port and e else self._mouth_out" in src and src.index("port = PA.on()") < src.index("None if port and e else")


def test_the_look_calls_a_way_with_another_bend_free_and_says_so():
    from types import SimpleNamespace as NS

    from rua.host2.bodies import G1D
    ses = NS(tgt=[0.0], J={"a": 0}, qdict=lambda q=None: {}, _model_pose=None, grasp_local=[0, 0, 0])

    def ask(**w):
        ANS = [{"status": "asked", "way": None, "arrives": {"a": 0.1}}, {"status": "asked", "way": NS(Q=None, **w)}]

        class B:
            would_go_in = G1D.would_go_in
            _found, _stand_in = staticmethod(G1D._found), staticmethod(G1D._stand_in)

            def _asked_move(self, *a):
                return ANS.pop(0)
        return B().would_go_in(ses, "right", (0.5, 0, 1), None, (0.56, 0, 1))
    elbow = {"part": "right_elbow_link", "in_the_way": ["ignite"], "at_share": 0.4}
    assert ask(goals=[], info=elbow, led_from=7) == {"free": True, "why": None, "bent": True}
    assert ask(goals=[], info=elbow, led_from=None)["why"] == "line" and ask(goals=[1], info=elbow, led_from=7)["why"] == "line"
    assert ask(goals=[], info={"part": "held syringe"}, led_from=7) == {"free": True, "why": None}          # only the syringe itself meets something on the straight way: the ordinary case


@pytest.mark.parametrize("answers,spun,stop", [({0: "bent"}, 20, False), ({k: "bent" for k in (0, 20)}, -20, False), ("all bent", 0, False), ({"rest": "line", 40: "bent"}, 40, False), ("line", 0, True)])
def test_a_turn_with_a_straight_way_goes_before_one_that_bends_the_arm(monkeypatch, answers, spun, stop):
    from types import SimpleNamespace as NS

    from rua.skills import _seat_axis as SA
    from rua.tests.test_seat_axis_1224 import told, unit

    word = {"bent": {"free": True, "why": None, "bent": True}, "free": {"free": True, "why": None}, "line": {"free": False, "why": "line", "part": "right_elbow_link", "thing": "ignite", "share": 0.4}}
    n = []

    def go(bs, h, x, R, to):
        n.append(1)
        d = SA.SPINS[len(n) - 1]
        return word["bent" if answers == "all bent" else "line" if answers == "line" else answers.get(d, answers.get("rest", "free"))]
    monkeypatch.setenv("HOST2_SEAT_AXIS", "1")
    s, d, _ = told(monkeypatch, None)
    d["place"].pop("axis_seat", None)
    s.reward_mem, s.ad.would, s.ad.would_go_in = {}, (lambda *a: {"free": True}), go
    monkeypatch.setattr(SA, "seat_of", lambda s, n, t: {"base": [0.637, 0.101, 1.255], "axis": unit([-0.97, 0.0, -0.25]), "port": None})
    SA.add(s, d, NS())
    g = d["place"]["axis_seat"]["hand"]
    assert (g["spun"], bool(g["stop"])) == (spun, stop)


@pytest.mark.parametrize("long_mm, flange_mm", [(92.0, 34.0), (81.0, 35.2)])
def test_a_syringe_is_a_long_thing_with_and_without_its_plunger(long_mm, flange_mm):
    """12-25, an earlier version: with HOST2_SYRINGE_PLUNGER=1 the plunger is a body of its own and the barrel alone is 81.0 mm long over a flange of 35.2 mm (2.3 times): it had no axis here (2.5 was asked), and the port's rule was silent."""
    z = np.linspace(0.0106, long_mm / 1e3 - 0.0106, 12)
    ball = [[0.0, 0.0, c, 0.0106] for c in z] + [[k * (flange_mm / 2e3 - 0.004), 0.0, long_mm / 1e3 - 0.004, 0.004] for k in (-1, 1)]
    assert np.allclose(np.abs(PA.own_line(np.array(ball), np.zeros(3), np.eye(3))), [0, 0, 1])
    assert not PA.own_line(np.array([[0.0, 0.0, c, 0.014] for c in (0.014, 0.030)]), np.zeros(3), np.eye(3)).any()          # a short thick thing has none
