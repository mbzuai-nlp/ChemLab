"""HOST2_START_WAY (rua/host2/labtask/startway.py, rua/bodies/<body>/startway.py): a held pipetting begins with a grip, a place and a turn from which the tool also gets to the receiver."""
import time
import types

import numpy as np
import pytest

pytest.importorskip("warp")
from rua.bodies._twohand import roomshapes as RS  # noqa: E402
from rua.bodies.unitree_g1d_dex3 import around as AW, kin as KM, startway as BW  # noqa: E402
from rua.host2.labtask import heldstart as HS, startway as SW  # noqa: E402
from rua.skills import _facts as FA, _tool_words as TW  # noqa: E402
from rua.tests.test_around_1222 import box, rod  # noqa: E402
from rua.tests.test_come_in_1222 import robot  # noqa: E402

NS = types.SimpleNamespace
OVER = np.array([0.50, 0.25, 1.20])                          # the hand with the tool over the source; the tool's end 200 mm under it
LONG, END = 0.30, np.array([0.0, 0.0, -0.20])
LEVEL = np.eye(3)                                            # fingers forward, palm to the side


@pytest.fixture
def lab(monkeypatch):
    """robot + tool in the left hand's grip + things: way(things, places, ..)."""
    monkeypatch.setenv("HOST2_MOVE_AROUND", "1")
    s = robot(0.2, 5.0, 0.0, "left", OVER, KM.mat_to_quat(LEVEL))
    s.root_R, s.root_p, s.RA, s.oA, s._name = np.eye(3), np.zeros(3), np.eye(3), np.zeros(3), lambda p: p.split("/")[-1]
    s.torso = AW.body_of(s.K, KM.ROOT)["torso"]
    s.objects = {"tool": "/L/tool", "dst": "/L/dst"}
    mid = OVER + END + [0.0, 0.0, LONG / 2]

    def make(things):
        rows = [rod("/L/tool/shaft", 0, (0.0, 0.0, 0.0), 0.006, LONG), box("/L/far", -1, (3.0, 0.0, 1.0), (0.2, 0.2, 0.2)), *things]
        room = RS.RoomShapes.of_rows(rows, ("/L/tool", "/L/dst"), [(np.eye(3), mid), (np.eye(3), np.zeros(3))], ())
        room.poses = lambda: (np.array([np.eye(3)] * 2), np.array([mid, np.zeros(3)]))
        s._finder = AW.AR.Finder(AW.body_of(s.K, KM.ROOT), lambda: room, name=lambda p: p.split("/")[-1], log=print)
        return BW.Way(s, "left", ["/L/tool"], took=(LEVEL, OVER), leave=["/L/dst"])
    s.make = make
    return s


def hands(to=(0.50, -0.10), up=0.03, down=0.0):
    a, b = OVER, np.array([to[0], to[1], OVER[2]])
    z = [0.0, 0.0, up]
    return [(a, 0.009), (a + z, 0.003), (b + z, 0.001), (b, 0.003), (b - [0, 0, down], 0.003)]


def test_a_free_way(lab):
    assert lab.make([]).walk([(LEVEL, hands())]) == [("", 5)]


def test_a_thin_rail_the_places_do_not_touch(lab):
    """run4 k 180: every named place clear, a bar of the balance 6 mm thick between them at the height of the tool's end."""
    rail = box("/L/rail", -1, (0.50, 0.07, 1.05), (0.60, 0.006, 0.03))
    w = lab.make([rail])
    (why, i), = w.walk([(LEVEL, hands())])
    assert i == 2 and why.startswith("held") and "rail" in why
    assert w.walk([(LEVEL, hands(up=0.10))]) == [("", 5)]                                          # 100 mm higher it goes over it


def test_what_stands_in_the_way_down_and_the_vessels_own_mouth(lab):
    cup = box("/L/dst/wall", 1, (0.50, -0.10, 0.96), (0.06, 0.06, 0.08))                           # its top at 1.00: the tool's end goes 50 mm into it
    assert lab.make([cup]).walk([(LEVEL, hands(down=0.05))]) == [("", 5)]
    beside = box("/L/tube", -1, (0.50, -0.10, 0.96), (0.06, 0.06, 0.08))
    (why, i), = lab.make([beside]).walk([(LEVEL, hands(down=0.05))])
    assert i == 4 and "tube" in why


def test_the_hand_and_the_arm_need_room_too(lab):
    shelf = box("/L/shelf", -1, (0.50, -0.10, 1.33), (0.30, 0.10, 0.04))                           # over the tool, at the hand's height when it goes level
    (why, i), = lab.make([shelf]).walk([(LEVEL, hands(up=0.12))])
    assert i == 2 and "shelf" in why


def test_out_of_reach_and_several_turns_at_once(lab):
    w = lab.make([])
    t = time.time()
    got = w.walk([(LEVEL, hands()), (LEVEL, hands(to=(0.55, 1.35))), (HS.rot_z(-30.0), hands())])
    assert got[0] == ("", 5) and got[1][0] == "out of reach" and got[1][1] == 2 and got[2][0] == "" and time.time() - t < 20


def test_the_time_is_kept(lab):
    (why, _i), = lab.make([]).walk([(LEVEL, hands())], limit_s=0.0)
    assert "no time left" in why


# ------------------------------------------------------------------------------------------------ the host's side
PAIR = ("A", "B", np.array([0.5, 0.2, 0.90]), 1.00, np.array([0.5, -0.1, 0.80]), 0.85)


def test_the_places_of_the_way():
    p = [x for x, _m in SW.places(PAIR)]
    assert np.allclose(p, [(0.5, 0.2, 0.90), (0.5, 0.2, 1.01), (0.5, 0.2, 1.01), (0.5, -0.1, 1.01), (0.5, -0.1, 0.86), (0.5, -0.1, 0.80)])
    assert SW.places(PAIR, 0.06)[2][0][2] == pytest.approx(1.07) and SW.places(PAIR, 0.06)[4][0][2] == pytest.approx(0.86)


def test_off_by_default(monkeypatch):
    monkeypatch.delenv(SW.SETTING, raising=False)
    assert not SW.on() and SW.begin(None, {"goes": {}}, "pipette") is None and SW.rounds({1, 0}, None) == [(False, 0), (False, 1)]
    monkeypatch.setenv(SW.SETTING, "1")
    assert SW.begin(None, {"goes": 1}, "scrape") is None and SW.begin(None, {"goes": 1}, "pipette") is None      # (a fault: as before)
    assert SW.rounds({0}, object()) == [(True, 0), (False, 0)]


class _Way:
    """The body's answer, made up: say(turn R, tip places) -> (why, i)."""
    made, say = [], None

    def __init__(self, ses, side, paths, **kw):
        _Way.made.append(kw)

    def walk(self, turns, limit_s=None):
        return [_Way.say(round(float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))), pl) for R, pl in turns]


@pytest.fixture
def ask(monkeypatch):
    monkeypatch.setattr(SW, "pairs", lambda t, inner: [PAIR])
    monkeypatch.setattr(SW.importlib, "import_module", lambda n: NS(Way=_Way))
    _Way.made, _Way.say = [], lambda deg, pl: ("", 6)
    moved = []
    go = NS(sess=NS(tooluse=NS(name="tool")), inner=NS(scene=NS(containers={"A": "a", "B": "b"})), bs=NS(objects={"tool": "/L/t", "a": "/L/a", "b": (3, "/L/b")}), port=NS(SC=NS(env_origin=lambda i: (0.0, 0.0, 0.0))),
            body=NS(__name__="x.nearstart", frame_of=lambda bs, s, h: (np.eye(3), np.array([0.5, 0.2, 1.21])), fits=lambda *a, **k: ""), hand=lambda s: (np.eye(3), np.array([0.5, 0.2, 1.21])), along={},
            move=lambda s, R, p: moved.append((round(float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))), [round(float(v), 3) for v in p])) or {"status": "reached"})
    return SW.Ask(go, {"goes": {"now": (np.array([0.5, 0.2, 1.01]), np.array([0.0, 0.0, 1.0])), "to": 0, "then": 0}}), go, moved


def cand(grip="g", root="here"):
    return {"goal": {"id": grip, "hands": {"left": {"fingers": {}}}}, "root": (root, np.eye(3), np.zeros(3)), "q2": {}}


def test_a_grip_without_a_way_is_told_apart_and_asked_once(ask):
    a, _go, _m = ask
    assert a.tool == ["/L/t"] and a.vessels == ["/L/a", "/L/b"]
    assert a.no(cand()) is False and len(_Way.made) == 1 and _Way.made[0]["took"] is not None and a.no(cand()) is False and len(_Way.made) == 1
    _Way.say = lambda deg, pl: ("held tool 9 mm too deep in mt_xpr204e", 3) if deg else ("out of reach", 4)
    assert a.no(cand(root="u 0.15 v 0.06")) is True and "level to B: held tool 9 mm too deep in mt_xpr204e" in a.main()
    a.spent = 99.0
    assert a.no(cand("other")) is False                                                               # no time left: as before


def test_the_level_is_the_one_the_text_will_name(ask, monkeypatch):
    a, _go, _m = ask
    ups = []

    def say(deg, pl):
        ups.append(round(pl[3][0][2] - 0.35 - 1.01, 3))
        return ("", 6) if ups[-1] > 0.10 and deg == 90 else ("held tool 9 mm too deep in x", 3)
    _Way.say, z = say, (np.eye(3), np.array([0.0, 0.0, 0.35]))
    went = lambda: [(d, round(u, 3)) for d, u, *_x in a.ways("left", z, np.zeros(3), np.array([0.0, 0.0, 1.0]))]      # noqa: E731
    monkeypatch.setattr(TW, "clear_on", lambda: False)
    assert went() == [] and set(ups) == {0.0}
    a.rays, asked = {}, []
    monkeypatch.setattr(TW, "clear_on", lambda: True)
    monkeypatch.setattr(FA, "at", lambda sess, p: list(p))
    monkeypatch.setattr(TW, "between", lambda sess, name, p, q, off, up, skip: asked.append((name, round(p[2], 3), off[2], skip)) or (("frame", 0.5) if up < 0.08 else None))
    ups.clear()
    assert went() == [(90, 0.13)] and set(ups) == {0.08, 0.13} and len(asked) == 9 and asked[0] == ("tool", 1.36, 0.35, ("A", "B"))
    went()
    assert len(asked) == 9                                                                             # the rays once a hand
    monkeypatch.setattr(TW, "between", lambda *x, **k: ("frame", 0.5))
    a.rays = {}
    ups.clear()
    assert went() == [] and set(ups) == {0.0}                                                          # no height is clear: the usual one


def test_small_turns_first(ask):
    a, _go, _m = ask
    seen = []
    _Way.say = lambda deg, pl: seen.append(deg) or (("", 6) if deg in (-40, 120) else ("out of reach", 4))
    got = a.ways("left", (np.eye(3), np.zeros(3)), np.zeros(3), np.array([0.0, 0.0, 1.0]))
    assert [g[0] for g in got] == [-40] and seen == [0, 20, -20, 40, -40, 65, -65]


def test_the_tool_in_the_hand_is_turned_as_the_way_wants_it(ask):
    a, _go, moved = ask
    _Way.say = lambda deg, pl: ("", 6) if deg in (-40, 65) else ("out of reach", 4)
    r = {}
    o = a.carry("left", np.array([0.5, 0.2, 1.01]), np.array([0.0, 0.0, 1.0]), np.array([0.5, 0.2, 1.015]), np.array([0.5, 0.2, 0.9]), r)
    assert o["status"] == "reached" and moved == [(-40, [0.5, 0.2, 1.215])] and r["way"]["turn"] == -40 and r["way"]["up_mm"] == 0 and "took" not in _Way.made[-1]
    _Way.say = lambda deg, pl: ("out of reach", 4)
    assert a.carry("left", np.zeros(3), np.array([0.0, 0.0, 1.0]), np.zeros(3), np.zeros(3), r) is None and r["way"]["none"] == "down to B: out of reach"


def test_with_the_tool_in_the_hand_what_was_found_before_is_asked_first(ask):
    a, _go, moved = ask
    _Way.say = lambda deg, pl: ("", 6) if deg == -40 else ("out of reach", 4)
    assert a.no(cand()) is False and a.known[("g", "here")] == [-40]
    seen, was = [], _Way.say
    _Way.say = lambda deg, pl: seen.append(deg) or was(deg, pl)
    r = {"grip": "g", "base": "here"}
    a.carry("left", np.array([0.5, 0.2, 1.01]), np.array([0.0, 0.0, 1.0]), np.zeros(3), np.zeros(3), r)
    assert seen == [-40] and moved[0][0] == -40 and r["way"]["turn"] == -40
    _Way.say = lambda deg, pl: ("", 6) if deg == 20 else ("out of reach", 4)                              # it lies otherwise in the hand now: all are asked
    a.carry("left", np.array([0.5, 0.2, 1.01]), np.array([0.0, 0.0, 1.0]), np.zeros(3), np.zeros(3), r)
    assert moved[1][0] == 20


def test_a_way_that_the_hand_does_not_get_to_leaves_the_start_as_before(ask):
    a, go, _moved = ask
    asked = []
    go.move = lambda s, R, p: asked.append(1) or {"status": "refused", "reason": "IK_UNREACHABLE"}
    r = {"grip": "g", "base": "here"}
    assert a.carry("left", np.array([0.5, 0.2, 1.01]), np.array([0.0, 0.0, 1.0]), np.zeros(3), np.zeros(3), r) is None
    assert len(asked) == 3 and r["way"]["none"].startswith("over the source: 0: refused")


def test_a_fault_of_it_costs_no_start(ask):
    a, _go, _m = ask
    _Way.say = lambda deg, pl: 1 / 0
    assert a.no(cand()) is False and "ZeroDivisionError" in a.dead and a.late(time.time()) and a.carry("left", 0, 0, 0, 0, {}) is None
