"""HOST2_TRUE_SEATS (rua/host2/true_seat.py): a thing is placed at a seat when it stands in it.  No simulator."""
import math
import re
import sys
import types
from types import SimpleNamespace as NS

import pytest

from rua.host2 import true_seat as TS
from rua.skills import _facts as F, _now
from rua.skills.place import facts as PF, judge as J, reward as PR

from .test_rl_reward_1222 import claw, run
from .test_target_line_1222 import World, thing

CELL, PAN = {"instrument": "hach_dr6000", "slot": "cell"}, {"instrument": "mt_xpr204e", "slot": "pan"}
REST = (1.6, 0.1, 0.9)
SEAT = {"across": 0.005, "along": 0.010, "deg": 10.0, "at": list(REST), "off": 0.0}
SPECS = {"labware.hellma_10mm": dict(radius_m=0.0088, stands_upright=True), "labware.haldenwanger_crucible_79mf6": dict(radius_m=0.0225, stands_upright=True),
         "labware.nalgene_wm_hdpe_1000ml": dict(radius_m=0.0454, stands_upright=True), "labware.falcon_tube_50ml": dict(radius_m=0.0148, stands_upright=False)}


@pytest.fixture(autouse=True)
def lab(monkeypatch):
    pk, ce = types.ModuleType("matterix_tasks"), types.ModuleType("matterix_tasks.chemlab_embodied")
    X = NS(asset_spec=lambda a: dict({"height_m": 0.045, "base_offset_m": 0.0}, **SPECS.get(a, {"radius_m": 0.03})))
    ce.crosswalk = X
    monkeypatch.setitem(sys.modules, "matterix_tasks", pk)
    monkeypatch.setitem(sys.modules, "matterix_tasks.chemlab_embodied", ce)
    monkeypatch.setattr(PF, "seat_of", lambda inner, n, t: dict(SEAT) if t.world_loc == CELL else None)
    monkeypatch.setattr(J, "scene_name", lambda inner, cid: cid)
    monkeypatch.setenv("HOST2_XRD_STAGE", "0")
    monkeypatch.setenv(ENV, "1")


ENV = "HOST2_TRUE_SEATS"


class Inner:
    """One thing standing dx beside, dz over its place, leaning; the lab's own location rule says it is there (40 mm, 25 mm, 15 deg)."""

    def __init__(self, to, asset, dx=0.0, dz=0.0, tilt=0.0, kind="slot"):
        self.t = NS(kind=kind, key=":".join(to.values()), rest_w=REST, item_rot_w=None, grasp=None, world_loc=to)
        self.to, self.dx, self.dz, self.tilt, self.items = to, dx, dz, tilt, {"it": [[REST[0] + dx, REST[1], REST[2] + dz], [0.006, 0.006, 0.02], tilt]}
        self.scene = NS(target=lambda to, cid: self.t, assets={"it": "labware." + asset}, cid_of={}, containers={})
        self.env, self.station = NS(scene={"it": None}), "a"

    def pose(self, n):
        a = math.radians(self.tilt) / 2
        return [REST[0] + self.dx, REST[1], REST[2] + self.dz], [math.sin(a), 0.0, 0.0, math.cos(a)]

    def tilt_deg(self, q):
        return math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (q[0] ** 2 + q[1] ** 2)))))

    def where(self, n):
        ok = abs(self.dx) < 0.04 and abs(self.dz) < 0.025 and self.tilt < 15
        return (dict(self.to) if ok else None), self.t.key, {"tilt_deg": self.tilt, "off_centre_mm": 1e3 * self.dx}

    def held(self, n):
        return False

    def holding(self):
        return None


def judged(to, asset, **k):
    return J.check_place(Inner(to, asset, **k), {"container": "it", "plan": {"to": to}})


def test_at_0_the_lab_rule_stands(monkeypatch):
    for v in (None, "0", ""):
        monkeypatch.delenv(ENV, raising=False) if v is None else monkeypatch.setenv(ENV, v)
        r = judged(CELL, "hellma_10mm", dx=0.0265, dz=-0.001, tilt=6.0)
        assert r["code"] == "OK" and "seat" not in r
        assert TS.tighten(None, "it", None, 0.04, 0.025, 15.0) == (0.04, 0.025, 15.0) and TS.words(None, "it", None, "it") is None


@pytest.mark.parametrize("dx,dz,tilt,ok", [(0.0, 0.0, 0.0, True), (0.0026, 0.0024, 9.2, True), (0.0049, 0.0, 0.0, True), (0.0215, -0.0003, 6.5, False), (0.0265, -0.0003, 6.0, False),
                                           (0.0399, -0.001, 0.0, False), (0.002, 0.024, 0.0, False), (0.001, 0.0, 12.0, False)])
def test_a_cuvette_beside_the_cell_is_not_in_it(dx, dz, tilt, ok):
    """The places of run2 and run3 that counted (dr6000: 10 in the well, 8 on the floor beside it); in the well but jammed; on the walls."""
    r = judged(CELL, "hellma_10mm", dx=dx, dz=dz, tilt=tilt)
    assert (r["success"], r["code"], r["progress"]) == ((True, "OK", 1.0) if ok else (False, "MISPLACED", 0.9)) and r["seat"]["limits"] == [5.0, 10.0, 10.0]


def test_the_whole_foot_on_the_pan():
    assert [round(1e3 * TS.disc(0.045, f), 1) for f in (0.0152, 0.0117, 0.0115, 0.0148, 0.028, 0.0454, 0.0443)] == [29.8, 33.3, 33.5, 30.2, 22.5, 22.5, 22.5]
    ok = lambda asset, **k: judged(PAN, asset, **k)["success"]  # noqa: E731
    assert ok("haldenwanger_crucible_79mf6", dx=0.0259) and not ok("haldenwanger_crucible_79mf6", dx=0.034, tilt=13.2)      # run3: its foot on the pan; over its edge
    assert ok("nalgene_wm_hdpe_1000ml", dx=0.020) and not ok("nalgene_wm_hdpe_1000ml", dx=0.024)                             # where the helper sets the waste jar (HOST2_SET_NEARER)
    assert not ok("haldenwanger_crucible_79mf6", tilt=6.0) and ok("falcon_tube_50ml", dx=0.0033, tilt=5.4)                    # a tube leans in the pan's basket


def test_never_larger_than_the_lab_rule(monkeypatch):
    monkeypatch.setattr(PF, "seat_of", lambda inner, n, t: dict(SEAT, across=0.060, along=0.030, deg=20.0))
    assert TS.tighten(Inner(CELL, "hellma_10mm"), "it", Inner(CELL, "x").t, 0.04, 0.025, 15.0) == (0.04, 0.025, 15.0)


@pytest.mark.parametrize("why", ["turned", "apart", "tongs", "pad", "clip", "unreadable"])
def test_places_with_a_rule_of_their_own_are_left(monkeypatch, why):
    to = {"instrument": "rigaku_miniflex600_external_cooling", "slot": "sample"} if why == "clip" else {"place": "bench_pad", "position": "P1"} if why == "pad" else CELL
    i = Inner(to, "hellma_10mm", dx=0.03, kind="pad" if why == "pad" else "slot")
    ctx = {"container": "it", "plan": {"to": to}}
    if why == "turned":
        i.t.item_rot_w = (0.0, 0.0, 0.0, 1.0)
    if why == "apart":                                             # an Autosorb's port: the seat 25 mm under the place's point
        monkeypatch.setattr(PF, "seat_of", lambda inner, n, t: dict(SEAT, off=0.025))
    if why == "clip":
        monkeypatch.setenv("HOST2_XRD_STAGE", "1")
        monkeypatch.setattr(PF, "seat_of", lambda inner, n, t: dict(SEAT))
    if why == "unreadable":
        monkeypatch.setattr(PF, "seat_of", lambda inner, n, t: 1 / 0)
    tongs = NS(TX=NS()) if why == "tongs" else None
    assert TS.tighten(i, "it", i.t, 0.04, 0.025, 15.0, to, getattr(tongs, "TX", None)) == (0.04, 0.025, 15.0)
    if why != "clip":
        assert J.check_place(i, dict(ctx, tongs=tongs))["success"]


@pytest.mark.parametrize("to,asset", [(CELL, "hellma_10mm"), (PAN, "haldenwanger_crucible_79mf6"), (PAN, "nalgene_wm_hdpe_1000ml"), (PAN, "falcon_tube_50ml")])
def test_one_number_for_text_live_line_reward_and_judge(monkeypatch, to, asset):
    i = Inner(to, asset)
    side, up, lean = J.check_place(i, {"container": "it", "plan": {"to": to}})["seat"]["limits"]
    # the live line
    monkeypatch.setenv("HOST2_LIMIT_WORDS", "1")
    w = World(monkeypatch, "place", thing(list(REST)), ctx={"plan": {"to": to}, "container": "it"})
    w.item.update(n="it", spec=SPECS["labware." + asset], h=0.045)
    w.sess.inner = i
    now = _now.measure(w.sess, {}, dict(across_m=0.0, above_m=0.0, tilt_deg=0.0))
    assert now["place"]["tol_mm"] == pytest.approx([side, up], abs=0.06) and now["place"]["lean_max"] == lean
    # the first message
    for f in [f for f in dir(F) if callable(getattr(F, f)) and f.endswith("_line")] + ["place_beside", "hand_at", "standing_there", "space", "parts_of", "furnace_slot", "furnace_hook", "_stage_clip_lines"]:
        monkeypatch.setattr(F, f, lambda *a, **k: None)
    monkeypatch.setattr(F, "_of_step", lambda sess, ctx: "it")
    monkeypatch.setitem(sys.modules, "rua.isaac.step_facts", NS(_boat_lines=None, _tongs_lines=None))
    sess = NS(inner=i, ctx={})
    text = "\n".join(x for x in F.place(sess, {"container": "it", "plan": {"to": to}}, {}) if x)
    m = re.search(r"within (\d+) mm sideways and (\d+) mm in height, tilted less than (\d+) deg", text)
    assert [int(x) for x in m.groups()] == [round(side), round(up), round(lean)], text
    assert ("the pan is a round plate, 45 mm" in text) == (to is PAN and "tube" not in asset)
    # the reward: standing there, let go, as "release" just inside and not outside
    from rua.skills import _reward as RW
    monkeypatch.setattr(RW.CH, "scene_name", lambda inner, cid: cid)
    monkeypatch.setattr(RW.CH, "_local_corners", lambda inner, n: [[x, y, z] for x in (-0.006, 0.006) for y in (-0.006, 0.006) for z in (0.0, 0.04)])
    stage = lambda dx: run("place", Inner(to, asset, dx=dx), [claw([0.5, 0, 1.2])], {"success": False, "code": "X"}, {}, container="it", plan={"to": to})["stage"]  # noqa: E731
    assert (stage(1e-3 * side - 1e-4), stage(1e-3 * side + 1e-4)) == ("release", "let_go")
    assert not judged(to, asset, dx=1e-3 * side + 1e-4)["success"] and judged(to, asset, dx=1e-3 * side - 1e-4)["success"]


def test_the_rule_of_the_verb_says_it(monkeypatch):
    import importlib

    import rua.skills.place as P
    try:
        assert TS.RULE in importlib.reload(P).PACK.success
        monkeypatch.setenv(ENV, "0")
        assert TS.RULE not in importlib.reload(P).PACK.success
    finally:
        monkeypatch.undo()
        importlib.reload(P)


@pytest.mark.parametrize("v,shut", [(None, 0.006), ("0", 0.006), ("x", 0.006), ("2", 0.002), ("9", 0.006)])
def test_a_slide_asked_shut(monkeypatch, v, shut):
    """17 of 81 slides that counted as shut stood 2 to 6 mm open.  HOST2_SLIDE_SHUT_MM: only slides, only asked shut, never wider than the lab's."""
    from rua.skills.door import judge as DJ

    monkeypatch.delenv("HOST2_SLIDE_SHUT_MM", raising=False) if v is None else monkeypatch.setenv("HOST2_SLIDE_SHUT_MM", v)
    monkeypatch.setattr(sys.modules["matterix_tasks.chemlab_embodied"], "gestures", NS(SLIDE_TOL_M=0.006, SWING_TOL_RAD=0.06), raising=False)
    monkeypatch.setitem(sys.modules, "matterix_tasks.chemlab_embodied.gestures", NS(SLIDE_TOL_M=0.006, SWING_TOL_RAD=0.06))
    slide, swing = dict(kind="slide", target=0.0), dict(kind="swing", target=0.0)
    assert DJ.tolerance(slide) == shut and DJ.tolerance(dict(slide, target=0.15)) == 0.006
    assert DJ.tolerance(swing) == DJ.SHUT_TOL_RAD and DJ.tolerance(dict(swing, target=1.5)) == 0.06
    assert DJ.stands_there(0.0035, slide) is (shut > 0.0035)
