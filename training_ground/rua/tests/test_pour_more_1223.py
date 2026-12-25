"""HOST2_POUR_FACTS, HOST2_POUR_ROOM (rua/skills/pour/more.py) and HOST2_HELD_WORDS (rua/host2/held_loss.py): what the text says of a pour, against the build's own pour model."""
from rua import where as WH
import importlib
import json
import math
import os
import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from rua.host2 import held_loss as HL, step_session as SS
from rua.skills import _facts as F, _now as NW, _reward as RW
from rua.skills.pour import more as PM
from rua.tests import needs

NS = types.SimpleNamespace
BUILD = Path(f"{WH.SNAPSHOT}/matterix_root/source/matterix_tasks/matterix_tasks/chemlab_embodied")
pytestmark = pytest.mark.skipif(not (BUILD / "pour_check.py").exists(), reason="the build is not on this machine")
LITRE, TUBE, CUP = "labware.duran_gl45_1000ml_clear", "labware.falcon_tube_15ml", "labware.haldenwanger_crucible"


@pytest.fixture()
def pc(monkeypatch):
    """The build's own pour_check with its own table of vessels."""
    needs.lab()
    for n, p in (("matterix_tasks", BUILD.parent), ("matterix_tasks.chemlab_embodied", BUILD)):
        m = types.ModuleType(n)
        m.__path__ = [str(p)]
        monkeypatch.setitem(sys.modules, n, m)
    monkeypatch.delitem(sys.modules, "matterix_tasks.chemlab_embodied.pour_check", raising=False)
    m = importlib.import_module("matterix_tasks.chemlab_embodied.pour_check")
    yield m
    sys.modules.pop("matterix_tasks.chemlab_embodied.pour_check", None)


def turned(about, deg):
    """xyzw of a turn"""
    a = np.array(about, float) / np.linalg.norm(about)
    s = math.sin(math.radians(deg) / 2)
    return [*(float(c) * s for c in a), math.cos(math.radians(deg) / 2)]


def world(pc, monkeypatch, src, p, q, tgt_q=(0.0, 0.0, 0.0, 1.0), hand=(0.1, 0.2, 1.3)):
    """The source at p, q; a litre bottle at [0.5, 0, 0.8] receives; world and action frame are one."""
    pose = {"src": ([float(c) for c in p], list(q)), "tgt": ([0.5, 0.0, 0.8], list(tgt_q))}
    R = lambda q: np.array([pc.qapply(q, e) for e in ((1, 0, 0), (0, 1, 0), (0, 0, 1))], float).T      # noqa: E731
    monkeypatch.setattr(F, "at", lambda _s, x: [float(c) for c in x])
    monkeypatch.setattr(F, "model_xyz", lambda _s, h: list(hand))
    monkeypatch.setattr(RW, "base_offset", lambda _i, n: 0.0)
    monkeypatch.setattr(F, "item", lambda _s, c: {"base": np.array(pose[c][0]), "axis": R(pose[c][1])[:, 2], "tilt": math.degrees(math.acos(max(-1.0, min(1.0, R(pose[c][1])[2, 2])))), "n": c})
    monkeypatch.setattr(F, "hand_of", lambda _s, d: "right")
    inner = NS(pose=lambda n: pose[n], scene=NS(assets={"src": src, "tgt": LITRE}))
    return NS(inner=inner, ctx={"container": "src", "receiver": "tgt", "pour_watch": NS(src="src", tgt="tgt")}, bs=NS(), step={})


def reading(fill, want, into=0.0, beside=0.0, band=0.1, **kw):
    return dict({"fill_ml": fill, "want_ml": want, "into_opening_ml": into, "spilled_ml": beside, "left_in_source_ml": fill - into - beside, "band_ml": band}, **kw)


def line(sess, r, side_m=0.1, up_m=0.05):
    return NW.text({"kind": "pour", **NW._pour(sess, r, {"across_m": side_m, "above_rim_m": up_m, "want_ml": r["want_ml"]})})


def own_left(pc, asset, deg, n=300000):
    """mL that stay at that tilt: points of the inside under the level of the lip's lowest point (an integration of its own)."""
    pr, rg, t = pc.profile(asset), np.random.default_rng(3), math.radians(deg)
    z, h, r = np.array([a for a, _ in pr["z"]]), np.array([b for _, b in pr["z"]]), np.array(pr["r"])
    v = math.pi * r * r * h
    i = rg.choice(len(v), n, p=v / v.sum())
    x = r[i] * np.sqrt(rg.random(n)) * np.cos(2 * math.pi * rg.random(n))
    H = (z[i] + (rg.random(n) - 0.5) * h[i]) * math.cos(t) - x * math.sin(t)
    return 1e6 * v.sum() * float((H <= pr["z_lip"] * math.cos(t) - pr["r_lip"] * math.sin(t)).mean())


def test_a_litre_bottle_is_told_as_finely_as_the_amount_asks(pc, monkeypatch):
    monkeypatch.setenv("HOST2_POUR_FACTS", "1")
    s = world(pc, monkeypatch, LITRE, (0.5, 0.0, 1.2), turned((1, 0, 0), 74.31))
    t = line(s, reading(947.0, 10.0, band=0.6))
    m = re.search(r"tilted 74\.31 deg .*start to leave at a tilt of (\d+\.\d\d) deg, what is missing of the 10 mL has left at (\d+\.\d\d) deg, 0\.27 deg further than now \(accepted: from (\d+\.\d\d) to (\d+\.\d\d) deg; there (\d+) mL leave per degree\)", t)
    assert m, t
    runs, mid, lo, hi, per = map(float, m.groups())
    left = lambda d: 1e6 * pc.retained_m3(pc.profile(LITRE), math.radians(d))      # noqa: E731
    assert runs < lo < mid < hi and all(9.4 - 1e-6 <= 947.0 - left(x) <= 10.6 + 1e-6 for x in (lo, mid, hi)) and 30 <= per <= 36          # what the judge would count at each told tilt
    monkeypatch.setenv("HOST2_POUR_FACTS", "0")
    assert "tilted 74 deg" in line(s, reading(947.0, 10.0, band=0.6)) and "accepted" not in line(s, reading(947.0, 10.0, band=0.6))


@pytest.mark.parametrize("asset,fill", [(LITRE, 947.0), (LITRE, 500.0), (TUBE, 10.0), (TUBE, 2.0)])
def test_the_tilts_against_an_integration_of_its_own(pc, asset, fill):
    d = PM.tilts(pc, pc.profile(asset), fill)
    assert abs(own_left(pc, asset, d["runs_deg"]) - fill) < 0.012 * fill + 0.1 and own_left(pc, asset, d["done_deg"]) < 0.004 * fill + 0.2
    assert d["n"] == 0 and PM.tilt_words(d, fill, NW.ml).endswith(f"all of it has left at {math.ceil(d['done_deg'] - 1e-6)} deg")


def test_powder_never_ends_before_it_begins(pc):
    k = next(n for n in pc._json("chemsim_labware/labware_index.json") if n.startswith(CUP) and not n.endswith("__cap"))
    d = PM.tilts(pc, pc.profile(k), 4.5e-5, None, small_keep=0.05 * 4.5e-5, lies=25.0)
    assert d["done_deg"] >= d["runs_deg"] > 80.0


def test_the_lean_and_the_turn_that_leans_it_on(pc):
    for about in ((1, 0, 0), (0, 1, 0), (-0.6, 0.8, 0)):
        k = PM.leaning(pc.qapply(turned(about, 40.0), (0, 0, 1)))
        assert np.allclose(k["about"], np.array(about) / np.linalg.norm(about), atol=1e-6) and abs(k["deg"] - 40.0) < 1e-6       # a positive turn about the told axis is what leaned it
    assert PM.leaning((0.0, 0.0, 1.0))["about"] is None
    assert np.allclose(pc.qapply(turned((0, 1, 0), 30), (0, 0, 1)), (0.5, 0, math.sqrt(0.75))) and pc.qapply(turned((1, 0, 0), 30), (0, 0, 1))[1] < 0          # forward; to the right


def test_the_hands_place_brings_the_lip_over_the_mouth(pc, monkeypatch):
    monkeypatch.setenv("HOST2_POUR_FACTS", "1")
    s = world(pc, monkeypatch, TUBE, (0.40, 0.05, 1.05), turned((1, 0, 0), 60))
    d = PM.now(s, reading(10.0, 10.0), "right")
    way = np.array(d["hand_at"]) - (0.1, 0.2, 1.3)
    lip = np.array(pc.lip_point(pc.profile(TUBE), (0.40, 0.05, 1.05), turned((1, 0, 0), 60))[0])
    assert np.allclose((lip + way)[:2], (0.5, 0.0), atol=1e-3) and abs(way[2]) < 1e-9 and d["at_mm"] == d["up_mm"]
    t = line(s, reading(10.0, 10.0))
    assert "it is not over the opening now: it is over its middle, " in t and "mm above the rim (beside its opening of " in t and "once the right hand is at [" in t and "leans it further that way" in t and "all of it has left at" in t
    near = world(pc, monkeypatch, TUBE, np.array((0.40, 0.05, 1.05)) + way, turned((1, 0, 0), 60))
    assert "hand_at" not in PM.now(near, reading(10.0, 10.0), "right")


def test_within_the_opening_no_other_place_is_told(pc, monkeypatch):
    """icp1 k243: the lip 5 to 8 mm beside the middle of a 17 mm mouth, told "not over that middle": 15 moves after it, the bottle pushed 100 mm along."""
    monkeypatch.setenv("HOST2_POUR_FACTS", "1")
    s = world(pc, monkeypatch, TUBE, (0.40, 0.05, 1.05), turned((1, 0, 0), 60))
    p = np.array((0.40, 0.05, 1.05)) + np.array(PM.now(s, reading(10.0, 10.0), "right")["hand_at"]) - (0.1, 0.2, 1.3)
    mm = 1e3 * pc.opening(LITRE)[1]
    for share, told in ((0.0, False), (0.5, False), (0.74, False), (0.9, True), (1.1, True)):
        w = world(pc, monkeypatch, TUBE, p + (1e-3 * share * mm, 0.0, 0.0), turned((1, 0, 0), 60))
        t = line(w, reading(10.0, 10.0))
        assert ("hand is at [" in t) is told, share
        assert ("(over its opening of " if share <= 1.0 else "(beside its opening of ") in t
        assert ("it is only just over the opening now" in t) is (share == 0.9) and ("it is not over the opening now" in t) is (share == 1.1)


def test_a_place_the_hand_does_not_fit_is_not_told_as_if_it_did(pc, monkeypatch):
    """icp1 k194: the told place was 110 mm inside the balance, 19 turns went there."""
    monkeypatch.setenv("HOST2_POUR_FACTS", "1")
    class Ad:
        def __init__(self, z): self.z, self.asked = z, []
        def stands_clear(self, bs, hand, p, R, skip=()): self.asked.append(float(p[2])); return p[2] >= self.z
        def would(self, bs, hand, p, R):
            self.sure = getattr(self, "sure", 0) + 1
            return {"free": True, "why": None} if p[2] >= getattr(self, "z_sure", self.z) else {"free": False, "why": "goal_inside", "part": "right_wrist_yaw_link", "thing": "mt_xpr204e", "mm": 110.0}
    s = world(pc, monkeypatch, TUBE, (0.40, 0.05, 1.05), turned((1, 0, 0), 60))
    s.bs.hand_pose = lambda h: ((0.1, 0.2, 1.4), np.eye(3))
    low = PM.now(s, reading(10.0, 10.0), "right")
    z = 1.4 + low["hand_at"][2] - 1.3
    s.ad = Ad(z + 0.03)                                                              # the lowest does not fit, 40 mm higher does
    d, t = PM.now(s, reading(10.0, 10.0), "right"), line(s, reading(10.0, 10.0))
    if low["at_mm"] + 40.0 <= pc.LIP_MAX_MM - 10.0:
        assert d["at_mm"] == low["at_mm"] + 40.0 and "no" not in d and ", but " not in t
    s.ad, _ = Ad(0.0), s.ctx.pop("pour_over")                                         # the quick look passes the lowest, move()'s own check does not (icp2 k194: "the palm would be 70 mm inside"): the higher one
    s.ad.z_sure = z + 0.03
    d = PM.now(s, reading(10.0, 10.0), "right")
    assert d["at_mm"] == low["at_mm"] + 40.0 and s.ad.sure == 2
    PM.now(s, reading(10.0, 10.0), "right")
    assert s.ad.sure == 2                                                            # asked once a place
    s.ad, _ = Ad(99.0), s.ctx.pop("pour_over")                                        # it fits nowhere: said with what is in the way
    d, t = PM.now(s, reading(10.0, 10.0), "right"), line(s, reading(10.0, 10.0))
    assert "hand_at" not in d and "hand is at [" not in t and "turned as now the right hand does not fit over it: there the right wrist yaw would be 110 mm inside mt_xpr204e" in t


@pytest.mark.parametrize("good", [-60, 30, 150, None])
def test_the_turn_at_which_the_hand_fits_is_told(pc, monkeypatch, good):
    """photoreactor k 93: "within reach" in the facts, "does not fit over it, turned as now" in the line, and no word of which turn does.  HOST2_POUR_FITS."""
    from rua.host2 import hand_words as HW
    from rua.skills._clear_turn import _rz
    monkeypatch.setenv("HOST2_POUR_FACTS", "1")
    R0 = np.array(HW.rot([0.0, 0.0, math.sin(0.2), math.cos(0.2)]))

    class Ad:
        asked = 0
        def fits(self, R): return good is not None and np.allclose(R, _rz(good) @ R0, atol=1e-6)      # noqa: E704
        def stands_clear(self, bs, hand, p, R, skip=()): self.asked += 1; self.last = p; return self.fits(R)      # noqa: E702,E704
        def would(self, bs, hand, p, R): return {"free": True, "why": None} if self.fits(R) else {"free": False, "why": "IK_UNREACHABLE", "mm": 23.0}      # noqa: E704
        def observe(self, bs): return {"hands": {"right": {"xyz": [0.1, 0.2, 1.3], "quat_xyzw": [0.0, 0.0, math.sin(0.2), math.cos(0.2)]}}}      # noqa: E704
    s = world(pc, monkeypatch, TUBE, (0.40, 0.05, 1.05), turned((1, 0, 0), 60))
    s.bs.hand_pose, s.ad = lambda h: ((0.1, 0.2, 1.4), R0), Ad()
    monkeypatch.setenv("HOST2_POUR_FITS", "0")
    old = line(s, reading(10.0, 10.0))
    assert "does not fit over it" in old and "about the upright" not in old
    s.ctx.pop("pour_over"); monkeypatch.setenv("HOST2_POUR_FITS", "1")      # noqa: E702
    d, t = PM.now(s, reading(10.0, 10.0), "right"), line(s, reading(10.0, 10.0))
    if good is None:
        assert d["fits"] is None and t == old + "; nor at any turn about the upright" and s.ad.asked < 20
        return
    f = d["fits"]
    m = re.search(r"; turned (\d+) deg about the upright to the (left|right) it does, with the hand at \[([^\]]*)\], ypr \[([^\]]*)\]", t)
    assert f["turn"] == good and t.replace(m[0], "", 1) == old and int(m[1]) == abs(good) and (m[2] == "left") is (good > 0)
    # the hand put there, rigid with the vessel: the lip stands over the middle, at the told height, and the vessel leans as before
    at, y = np.array(f["hand_at"]), np.array(HW.rot_ypr(*f["ypr"]))
    lip = at + y @ R0.T @ (np.array(d["lip"]) - [0.1, 0.2, 1.3])
    assert np.allclose(lip[:2], d["mouth"][:2], atol=0.012) and abs(1e3 * (lip[2] - d["mouth"][2]) - d["at_mm"]) < 12.0
    n = s.ad.asked; PM.now(s, reading(10.0, 10.0), "right"); assert s.ad.asked == n                      # noqa: E702 - asked once a place


def test_a_lip_too_high_over_the_mouth_is_told_a_lower_place(pc, monkeypatch):
    """icp2 k194: the lip over the middle, 279 mm over the rim, the text named that height again: 29.9 of 30 mL in, POURED_FROM_TOO_HIGH."""
    monkeypatch.setenv("HOST2_POUR_FACTS", "1")
    s = world(pc, monkeypatch, TUBE, (0.40, 0.05, 1.05), turned((1, 0, 0), 60))
    p = np.array((0.40, 0.05, 1.05)) + np.array(PM.now(s, reading(10.0, 10.0), "right")["hand_at"]) - (0.1, 0.2, 1.3) + (0.0, 0.0, 0.2)
    w = world(pc, monkeypatch, TUBE, p, turned((1, 0, 0), 60))
    d, t = PM.now(w, reading(10.0, 10.0), "right"), line(w, reading(10.0, 10.0))
    assert d["up_mm"] > pc.LIP_MAX_MM > d["at_mm"] and abs(d["hand_at"][2] - (1.3 + 1e-3 * (d["at_mm"] - d["up_mm"]))) < 1e-3
    assert "it is over the opening, but more than 200 mm above the rim: liquid that leaves it there does not count: it is over its middle, " in t


def test_a_closed_vessel_gives_and_takes_nothing(pc, monkeypatch):
    """a pour with both caps on was judged OK, 22.6 of 22.6 mL."""
    from rua.skills.pour import closed as CL
    from rua.skills.pour.judge import PourWatch, split
    for n in ("crosswalk",):
        m = types.ModuleType("matterix_tasks.chemlab_embodied." + n)
        m.asset_spec = lambda a: {}
        monkeypatch.setitem(sys.modules, m.__name__, m)
    rim, lip = pc.opening(LITRE)[0], None

    def pour(caps, later=()):
        s = world(pc, monkeypatch, TUBE, (0.5, 0.0, 1.0), (0, 0, 0, 1))
        pose, asked = {}, {"asked_ml": None, "sd": None, "kind": "all"}
        base = s.inner.pose
        s.inner.pose = lambda n: pose.get(n) or base(n)
        s.inner.tilt_deg = lambda q: math.degrees(math.acos(max(-1.0, min(1.0, pc.qapply(q, (0.0, 0.0, 1.0))[2]))))
        s.inner.cap_on = lambda n: caps.get(n)
        s.inner.env = NS(scene={"src": 0, "tgt": 0})
        w = PourWatch(s.inner, "src", "tgt", 10.0, asked)
        s.ctx["pour_watch"] = w
        for deg in list(range(0, 125, 2)) + [124.5]:
            if deg == 124.5:
                caps.update(later)
            q = turned((1, 0, 0), deg)
            at = pc.lip_point(pc.profile(TUBE), (0.0, 0.0, 0.0), q)[0]
            pose["src"] = ([0.5 - at[0], -at[1], 0.8 + rim + 0.05 - at[2]], q)                 # the lip 50 mm over the middle of the mouth
            w.sample()
        return s, [round(x, 1) for x in split(pc, pc.profile(TUBE), 10.0e-6, w.track, pc.opening(LITRE))]

    monkeypatch.setenv("HOST2_POUR_CLOSED", "0")
    assert pour({"src": True, "tgt": True})[1] == [10.0, 0.0, 0.0]                                 # as it was: through both caps
    monkeypatch.setenv("HOST2_POUR_CLOSED", "1")
    assert pour({"src": False, "tgt": False})[1] == [10.0, 0.0, 0.0]
    assert pour({"src": None, "tgt": None})[1] == [10.0, 0.0, 0.0]                                 # vessels without a cap
    s, got = pour({"src": True, "tgt": False})
    assert got == [0.0, 0.0, 10.0] and CL.of(s) == {"src": True, "to": False}
    monkeypatch.setenv("HOST2_POUR_FACTS", "1")
    t = line(s, reading(10.0, 10.0))
    assert "the cap of src is on: nothing leaves it at any tilt" in t and "start to leave" not in t and "has left at" not in t
    s, got = pour({"src": False, "tgt": True})
    assert got == [0.0, 10.0, 0.0] and "the cap of tgt is on: nothing gets into it" in line(s, reading(10.0, 10.0))      # it runs over the cap
    assert pour({"src": True, "tgt": False}, {"src": False})[1] == [10.0, 0.0, 0.0]                  # the cap comes off while it is tilted: then it runs


def test_a_receiver_that_was_pushed_is_told(pc, monkeypatch):
    """icp1 k243: the waste bottle went 100 mm along with the hand and no line said so."""
    from rua.host2 import step_session as SS
    monkeypatch.setenv("HOST2_POUR_FACTS", "1")
    s = world(pc, monkeypatch, TUBE, (0.40, 0.05, 1.05), turned((1, 0, 0), 60))
    s.ctx.setdefault("receiver", "tgt")
    assert "from where it was as the step began" not in line(s, reading(10.0, 10.0))
    was, tgt, pose = PM.receiver(s), s.ctx["pour_watch"].tgt, s.inner.pose
    assert PM.moved(s, was) is None
    s.inner.pose = lambda n: ((np.array(pose(n)[0]) + (0.0, -0.012, 0.0)), pose(n)[1]) if n == tgt else pose(n)
    d = PM.moved(s, was)
    assert d["moved_mm"] == 12.0 and SS._item_moved(d) == f"; in this call {d['name']} was moved 12 mm"
    assert "stands 12 mm from where it was as the step began" in line(s, reading(10.0, 10.0))
    monkeypatch.setenv("HOST2_POUR_FACTS", "0")
    assert PM.receiver(s) is None and PM.moved(s, None) is None


def test_a_receiver_that_lies_is_measured_where_its_mouth_is(pc, monkeypatch):
    monkeypatch.setenv("HOST2_POUR_FACTS", "1")
    s = world(pc, monkeypatch, TUBE, (0.5, 0.0, 1.1), turned((1, 0, 0), 60), tgt_q=turned((1, 0, 0), 90))
    t = line(s, reading(10.0, 10.0), side_m=0.001)
    mm = float(re.search(r"tgt leans 90 deg, its lip (\d+) mm sideways from the middle of the mouth where that is now", t)[1])
    rim = pc.opening(LITRE)[0]
    lip = pc.lip_point(pc.profile(TUBE), (0.5, 0.0, 1.1), turned((1, 0, 0), 60))[0]
    assert abs(mm - 1e3 * math.dist(lip[:2], (0.5, -rim))) < 1.0 and "hand is at" not in t


def test_a_tall_vessel_is_told_a_place_at_which_it_passes_the_receiver(pc, monkeypatch):
    bottle, tube = (0.176, 0.043), (0.014, 0.015)                                              # the 500 mL bottle over a 50 mL tube
    assert PM.place_mm(0.0, 57.0, (*bottle, *tube), 200.0) == 190.0                           # upright: its foot over the rim
    assert PM.place_mm(75.0, 57.0, (*bottle, *tube), 200.0) == 100.0                          # leaning, its belly is still wider than its mouth
    assert PM.place_mm(0.0, 5.0, (0.030, 0.006, 0.017, 0.045), 200.0) == 40.0                 # a vial
    assert PM.place_mm(0.0, 57.0, (0.230, 0.050, *tube), 200.0) is None
    monkeypatch.setenv("HOST2_POUR_FACTS", "1")
    s = world(pc, monkeypatch, LITRE, (0.3, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0))
    old = F.item
    monkeypatch.setattr(F, "item", lambda _s, c: dict(old(_s, c), h=0.23, r=0.05))
    t = line(s, reading(947.0, 10.0, band=0.6))
    assert "turned as now it cannot be over that middle: its own body would be in tgt" in t and "hand is at" not in t


def test_what_is_in_is_not_asked_again(pc, monkeypatch):
    monkeypatch.setenv("HOST2_POUR_FACTS", "1")
    s = world(pc, monkeypatch, LITRE, (0.5, 0.0, 1.2), turned((1, 0, 0), 74.6))
    t = line(s, reading(947.0, 10.0, into=9.9, band=0.6))
    assert "start to leave at" in t and "missing" not in t and "all of it" not in t
    assert re.search(r"start to leave at a tilt of \d+\.\d\d deg", t) and "tilted 74.60 deg" in t        # still as finely: what more leaves is too much


def test_the_arms_room(pc, monkeypatch):
    monkeypatch.setenv("HOST2_POUR_ROOM", "1")
    seen = []
    mod = types.ModuleType("body_of_a_test.tilt_room")
    mod.reach = lambda bs, side, about, c, deg: seen.append((side, tuple(np.round(about, 2)), tuple(c), deg)) or min(deg, 31.0)
    pkg = types.ModuleType("body_of_a_test")
    pkg.__path__ = []
    monkeypatch.setitem(sys.modules, "body_of_a_test", pkg)
    monkeypatch.setitem(sys.modules, "body_of_a_test.tilt_room", mod)
    bs = type("S", (), {"__module__": "body_of_a_test.session"})()
    s = world(pc, monkeypatch, TUBE, (0.5, 0.0, 1.1), turned((1, 0, 0), 60))
    s.bs = bs
    t = line(s, reading(10.0, 10.0))
    assert "the right arm leans it further that way to 91 deg (the joints alone, nothing in the way counted)" in t and seen[0][1] == (1.0, 0.0, 0.0) and "start to leave" in t
    s = world(pc, monkeypatch, TUBE, (0.5, 0.0, 1.1), (0.0, 0.0, 0.0, 1.0))
    s.bs = bs
    t = line(s, reading(10.0, 10.0))
    assert "leans it forward to 31 deg, to the right to 31 deg, to the left to 31 deg, back to 31 deg" in t
    r = pc.profile(TUBE)["r_lip"]
    assert abs(seen[-4][2][0] - 0.5 - r) < 1e-6 and seen[-4][1] == (0.0, 1.0, 0.0)          # forward: about the lip's front point
    s.bs = NS()
    assert "arm leans" not in line(s, reading(10.0, 10.0))                                    # a body that has no such reckoning


def test_the_start_facts_and_the_json_way(pc, monkeypatch):
    monkeypatch.setenv("HOST2_POUR_FACTS", "1")
    s = world(pc, monkeypatch, TUBE, (0.40, 0.05, 1.05), turned((1, 0, 0), 60))
    r = reading(10.0, 10.0)
    t = PM.start_line(s, r, "right", "src", "tgt")
    assert t.startswith("Now src is tilted 60 deg toward [") and t.endswith("turned as now.")
    d = {"kind": "pour", **NW._pour(s, r, {"across_m": 0.1, "above_rim_m": 0.05, "want_ml": 10.0})}
    said = NW.text(d)
    monkeypatch.setenv("HOST2_POUR_FACTS", "0")
    assert NW.text(json.loads(json.dumps(d))) == said                                        # the driver words the host's reading without asking its own switches
    assert "pf" not in NW._pour(s, r, {"across_m": 0.1, "above_rim_m": 0.05, "want_ml": 10.0})


def test_a_thing_still_gripped_is_not_lost(monkeypatch):
    ad = NS(hands=lambda b: ["left", "right"], holding=lambda b, h: None, gripped=lambda b, h: "tube" if h == "right" else None)
    s = NS(ad=ad, bs=None)
    had, a = {"right": "tube"}, {"control": "move", "hand": "right"}
    monkeypatch.setenv("HOST2_HELD_WORDS", "0")
    assert HL.left(had, HL.in_hands(s), a, HL.grips(s)) == {"right": "tube"}
    monkeypatch.setenv("HOST2_HELD_WORDS", "1")
    assert HL.left(had, HL.in_hands(s), a, HL.grips(s)) == {}
    ad.gripped = lambda b, h: None
    assert HL.left(had, HL.in_hands(s), a, HL.grips(s)) == {"right": "tube"}


def test_no_word_of_regrip_for_what_only_this_hand_carries():
    act = {"control": "turn", "hand": "right", "axis": [1, 0, 0], "angle_deg": 90}
    out = {"status": "stopped", "reason": "joint_limit", "turned_deg": 24.0, "part_deg": 24}
    ref = {"status": "refused", "reason": "IK_UNREACHABLE", "reachable_deg": 0.0, "message": "x"}
    for o in (out, ref):
        assert "regrip was False" in SS.say(act, dict(o)) and "regrip" not in SS.say(act, dict(o, carries="tube"))


def test_with_the_first_message_told_whole_the_facts_do_not_say_it_twice(monkeypatch):
    for v, first in (("", False), ("0", False), ("1", True), ("2", True)):
        monkeypatch.setenv("RUA_FIRST_TEXT", v)
        assert PM.first_line() is first
    import inspect
    src = inspect.getsource(F.pour)
    assert src.count("PM.first_line()") == 2 and "PM.start_line" in src


def test_a_closed_tube_and_its_cap_are_one_thing_in_the_hand(monkeypatch):
    """trip of next_f1, nmr_tube_2: "no longer holds nmr_tube_2_cap" while the state behind it said "holding nmr_tube_2"."""
    a = {"control": "move", "hand": "right"}
    for x, y in (("t_cap", "t"), ("t", "t_cap")):
        assert HL.left({"right": x}, {"right": y}, a, {}, {"t"}) == {}
        assert HL.left({"right": x}, {}, a, {"right": y}, {"t"}) == {}                      # only gripped, not held
        assert HL.left({"right": x}, {"right": y}, a, {}, set()) == {"right": x}             # the cap is off its thread: it is gone
        assert HL.left({"right": x}, {"left": y}, a, {}, {"t"}) == {"right": x}
        assert HL.left({"right": x}, {}, a, {}, {"t"}) == {"right": x}
    assert HL.left({"right": "t_cap"}, {"right": "u"}, a, {}, {"t"}) == {"right": "t_cap"}
    s = NS(inner=NS(cap_on=lambda n: {"t": True, "u": False}.get(n)))
    monkeypatch.setenv("HOST2_HELD_WORDS", "1")
    assert HL.shut(s, {"right": "t_cap", "left": "u"}) == {"t"} and HL.shut(s, {"left": "beaker"}) == set()
    monkeypatch.setenv("HOST2_HELD_WORDS", "0")
    assert HL.shut(s, {"right": "t_cap"}) == set()


def test_a_tube_that_fell_into_the_bottle_is_told_as_inside(pc, monkeypatch):
    """"not in a hand, tilted 31 deg, its lip 47 mm sideways, 69 mm below the rim" was a tube inside the waste bottle."""
    monkeypatch.setenv("HOST2_POUR_FACTS", "1")
    deep = pc.opening(LITRE)[0]
    for p, about, deg, held, says in (((0.49, 0.0, 0.81), (0, 1, 0), 10, False, True), ((0.5, 0.0, 0.8 + deep + 0.02), (0, 1, 0), 60, False, False),      # inside; over the mouth
                                      ((0.36, 0.0, 0.80), (0, 1, 0), 20, False, False), ((0.5, 0.0, 0.8 + deep - 0.02), (0, 1, 0), 0, True, False)):       # leans on it from outside; a held one dipped in by 20 mm
        s = world(pc, monkeypatch, TUBE, p, turned(about, deg))
        if not held:
            monkeypatch.setattr(F, "hand_of", lambda _s, d: None)
        t = line(s, reading(10.0, 10.0))
        assert ("it is inside tgt: " in t) == says, t
        if says:
            assert re.search(r"it is inside tgt: (\d+) of its (\d+) mm are under the rim", t)[1] == re.search(r"of its (\d+) mm are", t)[1], t


def test_a_call_says_how_far_the_vessel_leaned_on_the_way(monkeypatch):
    """12-23, the policy (it_0008) on a litre bottle: 49.14 + 25.06 = 74.20 deg as told, back in the same turn: the arm swung to 74.40 and 26.7 of 20 mL were out."""
    from rua.skills.pour import judge as J
    at = {"t": 49.14}
    inner = NS(pose=lambda n: ((0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0)), tilt_deg=lambda q: at["t"])
    w = J.PourWatch(inner, "src", "tgt")
    s = NS(inner=inner, ctx={"container": "bottle", "receiver": "beaker", "pour_watch": w, "pour_n": 2})
    monkeypatch.setattr(J.CL, "closed", lambda *_a: False)

    def call(*tilts):
        a = PM.lean_start(s)
        for t in tilts:
            at["t"] = t
            w.sample()
        return PM.leaned_words(PM.leaned(s, a))
    monkeypatch.setenv("HOST2_POUR_FACTS", "1")
    assert call(60.0, 74.40, 74.19) == "; on the way bottle leaned to 74.40 deg, at its end 74.19 deg"
    assert call(74.19, 60.0, 49.14) == ""                                                     # only back: nothing further than before
    assert call(60.0, 74.20) == ""                                                            # it stands where it leaned most
    s.ctx["pour_n"] = 0
    assert call(74.6, 74.4) == ""                                                             # told in whole degrees: 0.2 deg is nothing
    monkeypatch.setenv("HOST2_POUR_FACTS", "0")
    assert call(80.0, 74.4) == ""
    assert "on the way bottle leaned to 74.40 deg" in SS.say({"control": "turn", "hand": "right", "axis": [1, 0, 0], "angle_deg": 25.06}, {"status": "reached", "turned_deg": 25.1, "leaned": {"name": "bottle", "most_deg": 74.402, "end_deg": 74.19, "n": 2}})


def test_the_swing_of_a_turn_is_told_where_the_accepted_range_is_narrower(monkeypatch):
    from rua.bodies.unitree_g1d_dex3 import tilt_room as TR

    monkeypatch.setattr(TR, "SWING", ((30, 0.20), (3, 0.04)), raising=False)
    class Body: __module__ = "rua.bodies.unitree_g1d_dex3.session"      # noqa: E701
    s, t = NS(bs=Body()), {"part": True, "lo_deg": 74.16, "hi_deg": 74.23}
    assert PM.swing_words(PM.swing(s, t)) == "; before it stands a turn of the hand swings past its end by up to 0.20 deg at 30 deg/s, up to 0.04 deg at 3 deg/s"
    assert PM.swing(s, dict(t, lo_deg=70.0)) is None and PM.swing(s, dict(t, part=False)) is None and PM.swing(NS(bs=NS()), t) is None and PM.swing_words(None) == ""
    monkeypatch.setattr(TR, "SWING", None, raising=False)
    assert PM.swing(s, t) is None                                                             # not measured: not told


def test_how_much_further_it_has_to_lean_is_told(pc, monkeypatch):
    """12-23, it_0008 on the finished text: turned by the told tilt itself, 74.16 deg from 48.72, and the whole litre ran."""
    monkeypatch.setenv("HOST2_POUR_FACTS", "1")
    s = world(pc, monkeypatch, LITRE, (0.4, 0.0, 1.2), turned((0, 1, 0), 48.72))
    t = line(s, reading(970.0, 20.0, band=1.0))
    a, b = re.search(r"mL has left at (\d+\.\d+) deg, (\d+\.\d+) deg further than now \(accepted", t).groups()
    assert float(a) - 48.72 == pytest.approx(float(b), abs=0.011), t
    s = world(pc, monkeypatch, TUBE, (0.4, 0.0, 1.2), turned((0, 1, 0), 40))
    t = line(s, reading(10.0, 10.0))
    assert re.search(r"all of it has left at (\d+) deg, (\d+) deg further than now", t).groups() == ("91", "51"), t
    assert "further than now" not in PM.first_words(PM.of(s, reading(10.0, 10.0)))
    s = world(pc, monkeypatch, TUBE, (0.4, 0.0, 1.2), turned((0, 1, 0), 95))
    assert "further than now" not in line(s, reading(10.0, 10.0))


def test_at_the_very_edge_the_text_still_says_what_is_missing(pc, monkeypatch):
    """12-23, it_0008: 18.8 of 20 mL as read (to 0.1 mL), accepted from 18.8: WRONG_AMOUNT, and the line had left out what is missing."""
    monkeypatch.setenv("HOST2_POUR_FACTS", "1")
    s = world(pc, monkeypatch, LITRE, (0.4, 0.0, 1.2), turned((0, 1, 0), 47.84))
    assert "what is missing of the 20 mL has left at" in line(s, reading(970.0, 20.0, into=18.8, band=1.2))
    assert "what is missing" not in line(s, reading(970.0, 20.0, into=18.9, band=1.2))


def test_where_the_way_it_leans_ends_the_other_ways_are_told(pc, monkeypatch):
    """run4, slot 40, k 110: a cuvette leans 27 deg over the waste bottle, the arm leans it no further that way: that was all the text said (20 of run4's 73 pours).  Each other way is one turn from here: done
    on the vessel itself it gives the lean and the direction that are told."""
    from rua.skills.pour import more as PM_

    monkeypatch.setenv("HOST2_POUR_ROOM", "1")
    end = {"deg": 0.0}
    mod = types.ModuleType("body_of_a_test.tilt_room")
    mod.reach = lambda bs, side, about, c, deg: (end["deg"] if abs(about[0] - 1.0) < 1e-6 else deg if about[0] < -0.9 else min(deg, 50.0))
    pkg = types.ModuleType("body_of_a_test")
    pkg.__path__ = []
    monkeypatch.setitem(sys.modules, "body_of_a_test", pkg)
    monkeypatch.setitem(sys.modules, "body_of_a_test.tilt_room", mod)
    s = world(pc, monkeypatch, TUBE, (0.5, 0.0, 1.1), turned((1, 0, 0), 27))
    s.bs = type("S", (), {"__module__": "body_of_a_test.session"})()
    old = line(s, reading(10.0, 10.0))
    assert "leans it further that way to 27 deg (the joints alone" in old
    monkeypatch.setenv("HOST2_POUR_WAYS", "1")
    t = line(s, reading(10.0, 10.0))
    k = len(os.path.commonprefix([t, old]))
    said = t[k:k + len(t) - len(old)]
    assert len(said) + len(" (counts up to 200 mm)") < 150 and t[:k] + t[k + len(said):] == old, said       # at most two ways, under 150 characters in all
    rows = re.findall(r"turned (\d+) deg about \[([^\]]*)\] to (\d+) deg( and more)?", t)
    assert len(rows) == 2 and rows[0][3]
    f3 = lambda x: np.array([float(c) for c in x.split(",")])      # noqa: E731
    up = np.array([0.0, -math.sin(math.radians(27)), math.cos(math.radians(27))])                # what turned() makes of the axis: it leans to -y
    for by, about, to, more in rows:
        a, th = f3(about), math.radians(float(by) if more else 50.0)
        u = up * math.cos(th) + np.cross(a, up) * math.sin(th) + a * (a @ up) * (1 - math.cos(th))
        assert abs(math.degrees(math.acos(u[2])) - float(to)) < 1.6 and (float(to) >= 90 if more else True), (rows, u)
    end["deg"] = 180.0                                                                       # where the way it leans is long enough nothing is added
    assert "deg, turned" not in line(s, reading(10.0, 10.0))
    monkeypatch.setenv("HOST2_POUR_ROOM", "0")
    assert "leans it" not in line(s, reading(10.0, 10.0)) or not PM_.ways_on()


def test_near_the_judges_height_the_line_says_it(pc, monkeypatch):
    """12-23 21:03: begun 186 mm over the rim, 202 mm as it ran: POURED_FROM_TOO_HIGH, and the line had named the limit only from 200 mm on."""
    monkeypatch.setenv("HOST2_POUR_FACTS", "1")
    monkeypatch.setenv("HOST2_POUR_ROOM", "1")
    seen = {}
    for up in (1.0, 1.1, 1.15, 1.2, 1.25, 1.3):
        for on in ("0", "1"):
            monkeypatch.setenv("HOST2_POUR_WAYS", on)
            s = world(pc, monkeypatch, LITRE, (0.5, 0.0, up), turned((1, 0, 0), 60))
            seen[up, on] = line(s, reading(970.0, 20.0, band=1.0)), s
    mm = {k: float(re.search(r"([\d.]+) mm (?:above|below) the rim", t)[1]) for k, (t, _s) in seen.items()}
    for k, (t, _s) in seen.items():
        near = "above" in t and pc.LIP_MAX_MM - 50 < mm[k] <= pc.LIP_MAX_MM
        assert ("(counts up to 200 mm)" in t) == (k[1] == "1" and near), (k, mm[k], t)
    assert any("(counts up to 200 mm)" in t for t, _s in seen.values()), mm                        # the case is met at all


def test_the_swing_is_told_as_measured_again(monkeypatch):
    from rua.bodies.unitree_g1d_dex3 import tilt_room as TR

    class Body: __module__ = "rua.bodies.unitree_g1d_dex3.session"      # noqa: E701
    s, t = NS(bs=Body()), {"part": True, "lo_deg": 74.11, "hi_deg": 74.28}
    monkeypatch.setenv("HOST2_POUR_FACTS", "1")
    monkeypatch.setenv("HOST2_POUR_SWING", "0")
    assert PM.swing(s, t) == [list(x) for x in TR.SWING]
    monkeypatch.setenv("HOST2_POUR_SWING", "1")
    assert PM.swing(s, t) == [list(x) for x in TR.SWING_AGAIN] and "up to 0.18 deg at 5 deg/s" in PM.swing_words(PM.swing(s, t))
    monkeypatch.setenv("HOST2_TURN_SMALL", "1")
    assert PM.swing(s, t) == [list(x) for x in TR.SWING]


def test_only_a_way_that_leans_it_further_is_told(monkeypatch):
    """12-23 23:16, by hand beside the vacuum pump: "further that way to 91 deg .., turned 97 deg about .. to 56 deg, turned 97 deg about .. to 53 deg"."""
    for k in ("FACTS", "ROOM", "WAYS"):
        monkeypatch.setenv(f"HOST2_POUR_{k}", "1")
    monkeypatch.setenv("HOST2_POUR_CLEAR", "0")
    d = {"tilt": 45.0, "lean": {"about": [-1.0, 0.0, 0.0], "toward": [0.0, 1.0, 0.0], "deg": 45.0}, "lip": [0.8, 0.0, 1.1], "tilts": {"done_deg": 93.0, "runs_deg": 49.0}}
    monkeypatch.setattr(PM, "own_mouth", lambda _s: [0.8, 0.0, 1.1])

    def told(this, side):
        TR = types.SimpleNamespace(reach=lambda _b, _h, about, _c, deg: min(deg, (this - 45.0) if about == [-1.0, 0.0, 0.0] else side))
        monkeypatch.setattr(PM.importlib, "import_module", lambda _n: TR)
        return PM.room(NS(bs=NS()), "left", d, 0.01, {})
    assert len(told(91.0, 60.0)) == 1                       # the others end lower: not told
    assert len(told(54.0, 40.0)) == 1 and PM.others(d, 95.0, lambda _a, deg: min(deg, 40.0))[0][1] < 60.0
    r = told(50.0, 400.0)
    assert len(r) == 3 and all(q[2] for q in r[1:])         # the others lean it all the way: told
