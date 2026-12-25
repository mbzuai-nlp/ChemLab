"""HOST2_LET_GO_ROOM (rua/skills/_let_go.py, rua/bodies/unitree_g1d_dex3/let_go.py): how far the hand that holds a thing can open at its place."""
from types import SimpleNamespace as NS

import numpy as np

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.bodies.unitree_g1d_dex3 import let_go as BL
from rua.bodies.unitree_g1d_dex3 import spec as S
from rua.host2 import hand_words as HW
from rua.skills import _facts as F
from rua.skills import _let_go as LG
from rua.skills import _now as N
from rua.tests.test_doors6_1223 import ses  # noqa: F401
from rua.tests.test_top_ways_turned_1223 import vial  # noqa: F401 - the robot's model before the GC sampler's own boxes


def room(ses, hand, shape, xyz, ypr, open_m):  # noqa: F811
    R = np.asarray(HW.rot_ypr(*ypr))
    return BL.room(ses, hand, np.asarray(xyz) - R @ np.asarray(C.of_hand(C.grip_from_point(shape), hand)), R, shape, open_m)


def test_the_body_against_the_sampler(vial, ses):  # noqa: F811
    r = room(ses, "right", "tip", [0.393, 0.066, 1.352], (20, 8, -1), 0.013)         # run4 slot 3 k 120: told this place, hand(.., 'open') stopped at 109 mm on the GC
    assert 30 <= r["mm"] <= 44 and r["most"] == 51 and not r["open"]
    r = room(ses, "left", "nip", [0.393, 0.066, 1.346], (90, 15, 0), 0.012)          # turned to the left: its own shape opens all the way, all fingers straight still do not
    assert r["mm"] == r["most"] == 46 and not r["open"]
    r = room(ses, "right", "tip", [0.30, -0.35, 1.20], (0, 0, 0), 0.013)
    assert r["open"] and r["mm"] == r["most"]                                         # free air
    assert BL.room(ses, "right", [0.3, -0.3, 1.2], np.eye(3), "open", 0.17) is None    # no closing shape


def sess(monkeypatch, ses, vial):  # noqa: F811
    s = vial[0]
    s.reward_mem = {}
    s.ad.observe = lambda bs: {"hands": {"right": {"shape": "tip", "opening_m": 0.013, "quat_xyzw": HW.quat(HW.rot_ypr(20, 8, -1)), "xyz": [0, 0, 0]}}}
    ses._name = lambda p: p.rsplit("/", 1)[-1]
    monkeypatch.setattr(LG, "body", lambda _s: BL)
    monkeypatch.setattr(F, "model_xyz", lambda _s, h: [0.393, 0.066, 1.352])
    return s


def thing(**k):
    return {"name": "vial_2ml_1", "hand": "right", "at": [0.2, -0.2, 1.0], "place": dict({"name": "agilent_gc8890b:vial", "at": [0.393, 0.067, 1.322], "side_mm": 341.0, "up_mm": -322.0, "hand_at": [0.393, 0.066, 1.352],
                                                                                         "hand_ypr": [20, 8, -1]}, **k)}


def test_the_words_and_when_there_are_none(monkeypatch, vial, ses):  # noqa: F811
    s, d = sess(monkeypatch, ses, vial), thing()
    LG.add(s, d)
    assert "opens" not in d["place"]                                                   # the switch is 0
    monkeypatch.setenv(LG.ENV, "1")
    LG.add(s, d)
    t = LG.text(d)
    assert t.startswith("; with the right hand there its fingers have room up to tip open ") and "(value " in t and t.endswith("; opened further, or in the shape open (177 mm), one meets agilent_gc8890b")
    asked = []
    monkeypatch.setattr(BL, "room", lambda *a, **k: asked.append(a))
    LG.add(s, thing())                                                                 # the same place again: not asked again
    assert not asked
    d = thing(side_mm=0.4, up_mm=1.0)
    d["place"].pop("hand_at"), d["place"].pop("hand_ypr")
    LG.add(s, d)                                                                       # it is at its place now: the hand where it is
    assert LG.text(d).startswith("; where the right hand is now its fingers have room up to tip open")
    for d in (thing(hand_stop="x"), dict(thing(), hand=None), dict(thing(), place=None)):
        LG.add(s, d)
        assert not LG.text(d)
    d = thing()
    d["place"].pop("hand_at")                                                          # not there, and nothing says where the hand belongs
    LG.add(s, d)
    assert not LG.text(d)


def test_all_the_way_and_nothing_when_it_is_free(monkeypatch, vial, ses):  # noqa: F811
    s = sess(monkeypatch, ses, vial)
    monkeypatch.setenv(LG.ENV, "1")
    for r, want in (({"mm": 46, "most": 46, "met": None, "open": False, "open_met": None}, "have room for tip open 46 mm"), ({"mm": 50, "most": 50, "met": None, "open": True, "open_met": None}, None),
                    ({"mm": None, "most": 50, "met": None, "open": False, "open_met": None}, None), (None, None)):
        s.reward_mem.clear()
        monkeypatch.setattr(BL, "room", lambda *a, _r=r, **k: _r)
        d = thing()
        LG.add(s, d)
        assert (want in LG.text(d)) if want else not LG.text(d)


def test_the_target_line_carries_it(monkeypatch):
    d = thing(opens=dict(shape="tip", mm=36, all=False, open=False, say="tip open 36 mm (value 0.44)", met="agilent_gc8890b", now=False))
    d.update(held=True, tilt=0.0)
    monkeypatch.setattr(N, "_stands", lambda d: "in the right hand, upright")
    t = N._t_place(d)
    assert t.endswith("yaw_deg 20, pitch_deg 8, roll_deg -1; with the right hand there its fingers have room up to tip open 36 mm (value 0.44); opened further, or in the shape open (177 mm), one meets agilent_gc8890b")


def test_nothing_is_said_over_a_flat_place(monkeypatch, vial, ses):  # noqa: F811
    s = sess(monkeypatch, ses, vial)
    monkeypatch.setenv(LG.ENV, "1")
    for tol, said in (([69.0, 25.0], False), ([47.0, 25.0], False), ([20.0, 25.0], True), (None, True)):
        s.reward_mem.clear()
        d = thing(tol_mm=tol) if tol else thing()
        LG.add(s, d)
        assert ("have room up to" in LG.text(d)) is said, tol


def test_what_is_met_has_the_name_every_other_line_has(monkeypatch, vial, ses):  # noqa: F811
    """next_g4's rehearsal, 23:46, lab 1 k 295: "one meets pad_hood_pad_P2", where the same message calls it hood_pad:P2; a nameless shape by its owner (worldcontact.Named)."""
    from rua.bodies._twohand import worldcontact as WC
    s = sess(monkeypatch, ses, vial)
    monkeypatch.setenv(LG.ENV, "1")
    pump = WC.Named("Geometry/base_link")
    pump.owner = "vacuubrand_pc3001_vario_select_01"
    for raw, want in (("pad_hood_pad_P2", "hood_pad:P2"), (pump, "vacuubrand_pc3001_vario_select_01"), ("Geometry/base_link", "the bench or another fixed part of the room")):
        s.reward_mem.clear()
        ses._name = lambda p, _r=raw: _r
        monkeypatch.setattr(BL, "room", lambda *a, **k: {"mm": 44, "most": 50, "met": "x", "open": False, "open_met": "x"})
        d = thing()
        LG.add(s, d)
        assert LG.text(d).endswith(", one meets " + want)


# ---- 12-23, value 2: a digit inside the vessel that is held ---------------------------------------------------------------------------------------------------------------------
def crucible(ses, monkeypatch, hand="right", held="run4 s28 k131"):  # noqa: F811
    """A crucible (45 mm, 36 mm tall, wall 2.5 mm) in the hand as run4 held it: its wall between thumb and index finger, the thumb inside (tip open 12 mm); or from outside.  -> (its base's centre, its top's)"""
    from rua.bodies._twohand import around as AR
    from rua.bodies._twohand.roomshapes import RoomShapes
    from rua.bodies.unitree_g1d_dex3 import around as AW
    from rua.bodies.unitree_g1d_dex3 import kin as KM
    at, ypr, base, top = ([0.157, -0.239, 1.015], (15, 45, 0), [0.137, -0.244, 1.000], [0.149, -0.241, 1.034]) if held.startswith("run4") else ([0.156, -0.244, 1.025], (20, 45, 0), [0.157, -0.245, 1.0], [0.157, -0.245, 1.036])
    ses.M, ses.q, ses.root_R, ses.root_p = {h: np.array(S.PALM_IN_HAND[h]) for h in ("left", "right")}, ses.tgt.copy(), np.eye(3), ses.pAc.copy()
    mm = 0.012 if held.startswith("run4") else 0.042
    for n, v in S.shape_joint_q(hand, "tip", S.aperture_to_t("tip", mm)).items():
        ses.q[ses.J[n]] = v
    ses.qdict = lambda q=None: {n: float((ses.q if q is None else q)[i]) for n, i in ses.J.items()}
    R0 = np.asarray(HW.rot_ypr(*ypr), float)                                            # the hand's frame of the words, at the grip point
    Rp, pp = ses.K.fk(ses.qdict())[0][ses.palm[hand]]
    R1 = np.asarray(Rp) @ ses.M[hand].T                                                  # the same frame where the test's arm hangs
    g1 = np.asarray(pp) + ses.root_p + np.asarray(Rp) @ ses.grasp_local + R1 @ np.array(C.of_hand(C.grip_from_point("tip"), hand))
    go = lambda p: g1 + R1 @ R0.T @ (np.asarray(p, float) - np.asarray(at, float))      # noqa: E731
    b, t = go(base), go(top)
    z = (t - b) / np.linalg.norm(t - b)
    x = np.cross([0.3, 0.9, 0.1], z)
    x /= np.linalg.norm(x)
    y, rows = np.cross(z, x), []
    for i in range(16):
        a = 2 * np.pi * i / 16
        n, s = np.cos(a) * x + np.sin(a) * y, -np.sin(a) * x + np.cos(a) * y
        m = np.eye(4)
        m[0, :3], m[1, :3], m[2, :3], m[3, :3] = 0.0025 * n, 0.009 * s, 0.036 * z, b + 0.02125 * n + 0.018 * z
        rows.append((f"/w/crucible_2/wall_{i}", 0, "Cube", {"axis": 2, "r": 0.0, "h": 0.0, "a": 0.5}, m))
    room = RoomShapes.of_rows(rows, ["/w/crucible_2"], [(np.eye(3), np.zeros(3))])
    f = AR.Finder(AW.body_of(ses.K, KM.ROOT), lambda: room)
    monkeypatch.setattr(AW, "finder", lambda s: f)
    monkeypatch.setattr(AW, "on", lambda: True)
    ses._name = lambda p: p.rsplit("/", 1)[-1]
    return b, t


def test_the_thumb_inside_a_crucible_that_is_held_by_its_wall(monkeypatch, ses):  # noqa: F811
    b, t = crucible(ses, monkeypatch)
    assert BL.finger_inside(ses, "right", b, t - b, 0.0225, 0.036) == "thumb"
    r = BL.held_room(ses, "right", "tip", 0.012, ("crucible_2",), "thumb")
    assert r["digit"] == "thumb" and 15 <= r["mm"] <= 26                                 # opened to 50 mm it is well inside the far wall
    b, t = crucible(ses, monkeypatch, held="from outside")                        # run4 s25 r2 k25: tip open 42 mm round it
    assert BL.finger_inside(ses, "right", b, t - b, 0.0225, 0.036) is None


def test_the_words_of_the_wall(monkeypatch, vial, ses):  # noqa: F811
    s = sess(monkeypatch, ses, vial)
    it = {"base": [0.0, 0, 0], "top": [0, 0, 0.036], "axis": [0, 0, 1.0], "r": 0.0225}
    monkeypatch.setattr(F, "item", lambda _s, c, **k: it)
    monkeypatch.setattr(BL, "finger_inside", lambda *a: "thumb")
    monkeypatch.setattr(BL, "held_room", lambda *a: {"digit": "thumb", "mm": 19, "most": 50})
    monkeypatch.setattr(BL, "room", lambda *a, **k: None)
    d = thing()
    monkeypatch.setenv(LG.ENV, "1")
    LG.add(s, d)
    assert "wall" not in d and not LG.text(d)                                            # value 1: as before
    monkeypatch.setenv(LG.ENV, "2")
    LG.add(s, d)
    assert LG.text(d).startswith("; the right hand's thumb is inside vial_2ml_1: opened further than tip open 19 mm (value ") and LG.text(d).endswith(") it meets the wall from inside")
    s.reward_mem.clear()
    monkeypatch.setattr(BL, "held_room", lambda *a: {"digit": "thumb", "mm": None, "most": 50})
    d = dict(thing(), place=None)                                                        # wherever it stands: no place is needed
    LG.add(s, d)
    assert LG.text(d) == "; the right hand's thumb is inside vial_2ml_1: at no wider opening is it clear of the wall"
    s.reward_mem.clear()
    monkeypatch.setattr(BL, "finger_inside", lambda *a: None)                            # held from outside: nothing
    d = thing()
    LG.add(s, d)
    assert "wall" not in d
