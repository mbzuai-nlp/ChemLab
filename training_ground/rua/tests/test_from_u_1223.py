"""HOST2_FROM_U (rua/skills/_from_u.py): the receiver of a pipetting is out of the arm's reach: from which places of the wheels the hand gets there."""
import types

import numpy as np
import pytest

pytest.importorskip("warp")
from rua.isaac import observe as OB  # noqa: E402
from rua.host2.labtask import startway as SW  # noqa: E402
from rua.skills import _facts as F, _from_u as FR, _now as NW, _tool_words as TW  # noqa: E402
from rua.tests.test_around_1222 import box  # noqa: E402
from rua.tests.test_start_way_1223 import END, LEVEL, OVER, lab  # noqa: E402,F401

NS = types.SimpleNamespace


@pytest.fixture
def ask(lab, monkeypatch):  # noqa: F811
    """The receiver y m to the robot's left of the source; the station's line runs to the robot's right."""
    monkeypatch.setenv("HOST2_FROM_U", "1")
    monkeypatch.setattr(OB, "env_origin", lambda _i: np.zeros(3))
    monkeypatch.setattr(TW, "to_world", lambda _s, x: np.asarray(x, float))
    monkeypatch.setattr(F, "model_xyz", lambda _s, _h: list(OVER))

    def make(y=1.05, things=(), line=(-1.5, 1.5)):
        lab.make(list(things))
        lab.station, lab.stations = "bench", {"bench": {"origin_xy": (0.0, 0.0), "direction_xy": (0.0, -1.0), "facing_yaw": 0.0, "u_range": line}}
        lab._station_coords = lambda _n: (0.0, 0.06, 0.0)
        lab.hand_pose = lambda _s: (OVER, LEVEL @ lab.M["left"])                # as the session gives it: the palm link's turn
        monkeypatch.setattr(type(lab), "__module__", "rua.bodies.unitree_g1d_dex3.session", raising=False)
        monkeypatch.setattr(SW, "pairs", lambda _t, _i: [("src", "dst", np.array([0.5, 0.25, 0.96]), 1.0, np.array([0.5, y, 0.96]), 1.0)])
        s = NS(bs=lab, inner=NS(scene=NS(containers={"src": "src", "dst": "dst"})), reward_mem={})
        return s, NS(name="tool", verb="pipette")
    return make


def go(s, t, cid="dst"):
    return FR.of(s, t, "left", list(OVER), list(OVER + END), cid)


def test_the_places_of_the_wheels_are_told(ask):
    s, t = ask()
    r = go(s, t)
    assert r["now"] == 0.0 and r["station"] == "bench" and r["from"] is not None
    a, b = r["from"]
    assert -1.3 < a <= b < -0.3                                     # to the left: the line's numbers fall there; from now (0) it is not in reach
    w = FR.words(r)
    assert w.startswith("with the wheels at u_m -") and w.endswith(f" to {b:g} of bench (now 0) this hand, turned as now, gets over it and into it") or a == b


def test_asked_once_as_long_as_nothing_moves(ask, monkeypatch):
    s, t = ask()
    n = []
    monkeypatch.setattr(FR, "ask", lambda *a: n.append(1) or {"now": 0.0, "from": [-0.9, -0.7], "station": "bench"})
    assert go(s, t) == go(s, t) and len(n) == 1
    s.bs.root_p = np.array([0.0, 0.5, 0.0])
    go(s, t)
    assert len(n) == 2
    monkeypatch.setattr(FR, "ask", lambda *a: n.append(1) or {"now": 0.0, "from": None, "station": "bench"})
    s.reward_mem.clear()
    for _ in range(FR.AGAIN + 1):
        assert FR.words(go(s, t)) == ""
    assert len(n) == 4                                              # from nowhere: asked again after some turns (a roof may be open)


def test_a_roof_over_it_and_a_short_line(ask):
    s, t = ask(things=[box("/L/roof", -1, (0.50, 1.05, 1.10), (0.30, 0.30, 0.02))])
    r = go(s, t)
    assert r["from"] is None and FR.words(r).startswith("with the wheels at u_m -") and FR.words(r).endswith(" of bench (now 0) it is in reach of this hand, turned as now, but roof is in the way")
    s, t = ask(line=(-0.2, 0.2))
    assert go(s, t)["from"] is None and FR.words(go(s, t)) == ""


def test_off_or_no_pipette_or_a_fault_says_nothing(ask, monkeypatch, capsys):
    s, t = ask()
    assert go(s, NS(name="tool", verb="scrape")) is None
    monkeypatch.setattr(SW, "pairs", lambda *_a: 1 / 0)
    assert go(s, t) is None and "[from_u] ZeroDivisionError" in capsys.readouterr().out
    monkeypatch.setenv("HOST2_FROM_U", "0")
    n = {"in": "dst", "cross": {"no": {"over": "that is out of the arm's reach by 436 mm"}}}
    FR.add(s, t, "left", {"at": list(OVER + END)}, n)
    assert "from_u" not in n


def test_the_target_line(ask):
    s, t = ask()
    n = {"in": "dst", "what": "release", "cross": {"no": {"over": "that is out of the arm's reach by 436 mm"}}}
    FR.add(s, t, "left", {"at": list(OVER + END)}, n)
    d = {"hand": "left", "end": "the tip's end"}
    w = NW._t_tip_more(d, {**n, "words": True, "hand_at": [0.5, 1.05, 1.2], "in_at": [0.5, 1.05, 1.16]})
    assert w.startswith("; with the wheels at u_m -") and w.endswith("gets over it and into it")
    ok = {"in": "dst", "cross": {"no": {"over": "there the palm would be 12 mm inside mt_xpr204e"}}}
    FR.add(s, t, "left", {"at": list(OVER + END)}, ok)
    assert "from_u" not in ok                                       # in reach, something stands there: another line says it


def test_the_start_facts(ask, monkeypatch):
    s, t = ask()
    monkeypatch.setenv("HOST2_HAND_PLACES", "1")
    ph = lambda cid, *p: NS(holder=NS(cid=cid), p=p)      # noqa: E731
    t.plans, t.strokes = [NS(phases=[ph("src", 0.5, 0.25, 1.01), ph("dst", 0.5, 1.05, 1.01)])], 1
    monkeypatch.setattr(F, "at", lambda _s, p: [float(c) for c in p])
    monkeypatch.setattr(F, "over_opening", lambda _s, _t, p: p.p)
    monkeypatch.setattr(F, "_tool_place", lambda _s, _t, p, *_a: ("", (p.p[0], p.p[1], 0.96)))
    monkeypatch.setattr(TW, "hand_at", lambda H, what, p: ([p[0], p[1], p[2] + 0.2], None))
    monkeypatch.setattr(TW, "no_room", lambda _s, _H, _n, x, _y, sure=False: "that is out of the arm's reach by 436 mm" if x[1] > 0.7 else "")
    H = {"hand": "left", "g": list(OVER), "tip": list(OVER + END)}
    w = TW.places_line(s, t, H, "the tip's end")
    assert "out of the arm's reach by 436 mm" in w and " dst: with the wheels at u_m -" in w and w.endswith("gets over it and into it.")
    monkeypatch.setenv("HOST2_FROM_U", "0")
    assert "with the wheels" not in TW.places_line(s, t, H, "the tip's end")
