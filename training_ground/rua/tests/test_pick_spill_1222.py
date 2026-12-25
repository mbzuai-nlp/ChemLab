"""12-22 (reward): a pick that ends with an open, filled vessel held so that its content runs out is SPILLS, not OK (skills/_spill.py): by the lab's record of
contents and closure in the pick's plan (host2/labtask/expand.holds) and the pour's own liquid model; every place that tells the rule says it.  All of it only with
HOST2_PICK_SPILL=1 (default 0)."""
from rua import where as WH
import ast
import math
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

RUA = Path(__file__).resolve().parents[1]
BUILD = Path(f"{WH.SNAPSHOT}/matterix_root/source/matterix_tasks/matterix_tasks/chemlab_embodied/pour_check.py")


@pytest.fixture()
def pc(monkeypatch):
    """The build's own pour_check (its file alone: nothing of the simulator is imported), with one made-up vessel: a cylinder of 7 mm inner radius, 100 mm deep."""
    if not BUILD.exists():
        pytest.skip("the build is not on this machine")
    import importlib.util
    m = importlib.util.module_from_spec(importlib.util.spec_from_file_location("pour_check_under_test", BUILD))
    m.__spec__.loader.exec_module(m)
    zs, rs = m._slices([(0.0, 0.100, 0.007, 0.007)])
    from rua.skills import _spill as SP
    from rua.skills.pick import PACK  # noqa: F401 - the packs take their rule when they are loaded: before the setting is turned on here
    from rua.skills.place import PACK as _P  # noqa: F401
    monkeypatch.setattr(SP, "ON", True)
    monkeypatch.setattr(SP, "_FROM", {})
    monkeypatch.setattr(m, "profile", lambda a: {"z": zs, "r": rs, "z_lip": 0.100, "r_lip": 0.007} if a == "tube" else None)
    ce = types.ModuleType("matterix_tasks.chemlab_embodied")
    ce.pour_check = m
    mt = types.ModuleType("matterix_tasks")
    mt.chemlab_embodied = ce
    for k, v in {"matterix_tasks": mt, "matterix_tasks.chemlab_embodied": ce, "matterix_tasks.chemlab_embodied.pour_check": m}.items():
        monkeypatch.setitem(sys.modules, k, v)
    return m


class Inner:
    env_index = 0

    def __init__(self, tilt=0.0, held=True, cap=False, asset="tube"):
        self.tilt, self.h, self.cap = tilt, held, cap
        self.scene = types.SimpleNamespace(assets={"t": asset}, containers={"t": "t"})

    def where(self, n):
        return ({"robot": "gripper"}, "in the robot gripper", {}) if self.h else ({"place": "bench"}, "bench", {})

    def pose(self, n):
        a = math.radians(self.tilt) / 2
        return [0.0, 0.0, 1.0], [math.sin(a), 0.0, 0.0, math.cos(a)]

    def tilt_deg(self, q):
        return math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (q[0] ** 2 + q[1] ** 2)))))

    def cap_on(self, n):
        return self.cap

    def held(self, n):
        return self.h

    def _finger_width(self):
        return 0.0


REC = {"ml": 10.0, "solid_g": 0.0, "solid": False, "capped": False}
LIQ = {"family": "tube", "holds": REC}


def rec(**kw):
    return {"family": "tube", "holds": dict(REC, **kw)}


def judge(plan, **kw):
    from rua.skills.pick.judge import check_pick
    return check_pick(Inner(**kw), {"container": "t", "plan": plan})


def test_open_and_filled_laid_down_spills_and_upright_does_not(pc):
    r = judge(LIQ, tilt=98.0)
    assert (r["success"], r["code"], r["progress"]) == (False, "SPILLS", 0.66) and r["spill"]["runs_out_ml"] > 9.0
    r = judge(LIQ, tilt=5.0)
    assert (r["success"], r["code"], r["progress"]) == (True, "OK", 1.0) and r["spill"]["runs_out_ml"] == 0.0
    lim = r["spill"]["from_deg"]
    assert judge(LIQ, tilt=lim - 1.0)["code"] == "OK" and judge(LIQ, tilt=lim + 1.0)["code"] == "SPILLS"
    # 10 of the cylinder's 15.4 mL: it reaches the lip where the empty wedge under the lip holds the other 5.4 mL: 2 r tan(t) / 2 = 35 mm
    assert lim == pytest.approx(math.degrees(math.atan(2 * (0.100 - 10e-6 / (math.pi * 0.007 ** 2)) / 0.014)), abs=0.7)


@pytest.mark.parametrize("plan, kw", [
    ({}, {}), ({"container": "t"}, {}),                                                    # nothing recorded
    ({"holds": {k: v for k, v in REC.items() if k != "capped"}}, {}),                      # the closure not recorded
    (rec(ml=0.0), {}),                                                                     # empty
    (rec(ml=0.1), {}),                                                                     # one drop: the pour does not count it either
    (LIQ, {"cap": True}),                                                                  # closed: the scene's thread
    (rec(capped=True), {"cap": None}),                                                     # closed by a stopper only the lab's record knows
    (LIQ, {"asset": "something else"}), (LIQ, {"asset": None}),                            # no inner shape
    (dict(LIQ, family="syringe"), {}),                                                     # behind its plunger
    (rec(ml=None, solid_g=0.6), {}),                                                       # solids in it, their volume unknown
])
def test_everything_else_is_judged_as_before(pc, plan, kw):
    r = judge(plan, tilt=98.0, **kw)
    assert (r["success"], r["code"], r["progress"]) == (True, "OK", 1.0)
    assert not (r.get("spill") or {}).get("spills")


def test_open_without_a_cap_in_the_scene_and_open_by_the_thread(pc):
    assert judge(LIQ, tilt=98.0, cap=None)["code"] == "SPILLS" and judge(rec(capped=None), tilt=98.0, cap=None)["code"] == "SPILLS"
    assert judge(rec(capped=True), tilt=98.0, cap=False)["code"] == "SPILLS"         # the scene has the cap off: that is what counts


def test_not_held_is_as_before(pc):
    r = judge(LIQ, tilt=98.0, held=False)
    assert r["code"] == "PICK_FAILED" and "spill" not in r


def test_dry_powder_lies_still_up_to_the_pours_angle(pc):
    from rua.skills.pour.judge import DRY_LIES_DEG
    full = rec(ml=15.3, solid_g=12.0, solid=True, capped=None)
    assert judge(full, tilt=DRY_LIES_DEG - 1.0, cap=None)["code"] == "OK" and judge(full, tilt=DRY_LIES_DEG + 1.0, cap=None)["code"] == "SPILLS"
    assert judge(rec(ml=15.3, solid_g=12.0, capped=None), tilt=DRY_LIES_DEG - 1.0, cap=None)["code"] == "SPILLS"                       # a slurry flows


def test_a_record_larger_than_the_shape_does_not_spill_upright(pc):
    assert judge(rec(ml=40.0), tilt=0.0)["code"] == "OK"


def _phi(pc, monkeypatch, tilt, plan=LIQ, gripped=True, z=0.3):
    from rua.skills import _reward as RW
    from rua.skills.pick import reward as R
    inner = Inner(tilt=tilt, held=gripped)
    monkeypatch.setattr(RW.CH, "scene_name", lambda i, c: c)
    for k, v in dict(low_z=lambda i, n: z, item_box=lambda i, n: None, mouth_dist=lambda i, n: (lambda h: None), touch_item=lambda *a, **k: (0.0, 0.0),
                     in_hand=lambda c, n: "right" if gripped else None, standing=lambda i, n: "up", tilt_deg=lambda i, n: tilt).items():
        monkeypatch.setattr(RW, k, v)
    from rua.skills.pick.judge import check_pick
    ctx = {"container": "t", "plan": plan, "mem": {"low0": 0.0}, "hands": []}
    return R.phi(inner, dict(ctx, readout=check_pick(inner, ctx)))


def test_the_last_part_is_paid_only_where_the_pick_may_end(pc, monkeypatch):
    at = {t: _phi(pc, monkeypatch, t)["phi"] for t in (98.0, 88.0, 84.0, 80.0, 5.0)}
    assert at[5.0] == 1.0 and all(0.30 <= at[t] <= 0.50 for t in (98.0, 88.0, 84.0, 80.0))
    assert at[98.0] < at[88.0] < at[84.0] < at[80.0] < at[5.0]                              # bringing it upright pays all the way
    assert _phi(pc, monkeypatch, 98.0)["stage"] == "spills" and _phi(pc, monkeypatch, 98.0, plan={})["phi"] == 1.0


OLD = "a thing the fingers grip while it still stands on something is not held."


def _told(value):
    """What a process started with this setting says and judges: (codes, the full rule, the short rule)."""
    env = {k: v for k, v in os.environ.items() if k != "HOST2_PICK_SPILL"}
    code = ("import json; from rua.skills.pick import PACK; from rua.host2 import manual as M; from rua.xh import facts as XF; "
            "print(json.dumps([PACK.codes, XF.check_text('pick'), M.success_short('pick', 'unitree_g1d_dex3')]))")
    import json
    out = subprocess.run([sys.executable, "-B", "-c", code], env=dict(env, PYTHONPATH=str(RUA.parent), **({} if value is None else {"HOST2_PICK_SPILL": value})), capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_without_the_setting_nothing_changes(pc, monkeypatch):
    from rua.skills import _spill as SP
    monkeypatch.setattr(SP, "ON", False)
    r = judge(LIQ, tilt=98.0)
    assert (r["success"], r["code"], r["progress"]) == (True, "OK", 1.0) and "spill" not in r
    lying, up = _phi(pc, monkeypatch, 98.0), _phi(pc, monkeypatch, 0.0)
    assert (lying["phi"], lying["stage"]) == (up["phi"], up["stage"]) and "runs_out_ml" not in lying["terms"]
    a, b = _told(None), _told("0")
    assert a == b and a[0] == ["PICK_FAILED"] and "SPILLS" not in a[1] + a[2] and OLD in a[2]
    assert "SPILLS" not in (RUA / "skills/pick/CARD.md").read_text()


def test_the_rule_told_is_the_rule_that_judges(pc):
    from rua.skills import _now as NOW
    from rua.skills import _spill as SP
    from rua.xh import facts as XF
    codes, full, short = _told("1")
    assert codes == ["PICK_FAILED", "SPILLS"] and pc.DROP_ML == XF.POUR_DROP_ML
    assert "SPILLS" in full and "0.1 mL" in full and "SPILLS" in short and "0.1 mL" in short and OLD in short and "{" not in full + short
    assert "HOST2_PICK_SPILL" in (RUA / "rl_lab/CONTRACT.md").read_text()
    sess = types.SimpleNamespace(inner=Inner(tilt=0.0))
    s = SP.line(sess, {"plan": LIQ}, "t")
    assert "open and holds 10.0 mL" in s and "tilted 79 deg or more" in s
    assert SP.line(sess, {"plan": {}}, "t") is None and SP.line(types.SimpleNamespace(inner=Inner(cap=True)), {"plan": LIQ}, "t") is None
    d = dict(kind="pick", name="t", at=[0.4, 0, 1.0], top=[0.5, 0, 1.0], mid=[0.45, 0, 1.0], hand="right", tilt=98.0, up_mm=200.0)
    assert "run out" not in NOW.text(d)
    ran = dict(holds_ml=10.0, runs_out_ml=9.8, from_deg=78.7, tilt_max_deg=98.0)
    assert "at this tilt 9.8 of its 10 mL run out (from 79 deg on)" in NOW.text(dict(d, spill=dict(ran, before=False)))
    assert "tilted 98 deg earlier in this step, 9.8 of its 10 mL ran out (from 79 deg on)" in NOW.text(dict(d, tilt=0.0, spill=dict(ran, before=True)))


def test_the_picks_plan_carries_the_labs_record():
    src = (RUA / "host2/labtask/expand.py").read_text()
    assert src.count("self.holds(") == 5                                                    # the robot's pick and place, a person's step by hand (a pick, a place), an uncap with HOST2_UNCAP_SPILL=1, a recap with HOST2_RECAP_SPILL=1
    fn = next(f for c in ast.parse(src).body if isinstance(c, ast.ClassDef) and c.name == "Expander" for f in c.body if getattr(f, "name", "") == "holds")
    assert fn


class Vessel:
    """17 mL of liquid and 0.6 g of a solid of 1.2 g/mL packed to a half, as the lab's ledger says it: `liquid_volume_m3` counts the solid's particles too."""

    def __init__(self, ml, g):
        self.ml, self.g = ml, g

    def phases(self):
        return ({"water": self.ml * 1e-3} if self.ml else {}), ({"s": self.g * 1e-3} if self.g else {}), {}

    def liquid_volume_phase_m3(self):
        return self.ml * 1e-6

    def liquid_volume_m3(self):
        return self.ml * 1e-6 + self.g / 1.2 * 1e-6


def test_holds_reads_contents_closure_and_dryness(monkeypatch):
    from rua.host2.labtask import expand as EXP
    from rua.host2.labtask import milestones as MS
    world = types.ModuleType("chemlab.world")
    world.powder = types.SimpleNamespace(_peek=lambda c, s: None, packing=lambda pk, s, rho: {"bulk_density_kg_m3": rho / 2})
    world.substances = types.SimpleNamespace(density=lambda s: 1200.0 if s == "s" else 1000.0)
    monkeypatch.setitem(sys.modules, "chemlab", types.ModuleType("chemlab"))
    monkeypatch.setitem(sys.modules, "chemlab.world", world)
    monkeypatch.setattr(MS, "container_fact", lambda w, c: {"place": "x", "capped": None})
    e = EXP.Expander.__new__(EXP.Expander)

    def holds(ml, g, soaked=False):
        e.world = types.SimpleNamespace(containers={"a": Vessel(ml, g)}, robot=types.SimpleNamespace(_soaked=lambda c: soaked))
        return e.holds("a")["holds"]
    assert holds(17.0, 0.0) == {"ml": 17.0, "solid_g": 0.0, "solid": False, "capped": None}
    assert holds(17.0, 0.6) == {"ml": 17.5, "solid_g": 0.6, "solid": False, "capped": None}              # the particles once, not twice
    assert holds(0.0, 0.6) == {"ml": 1.0, "solid_g": 0.6, "solid": True, "capped": None}                 # a powder stands at its bulk volume
    assert holds(0.1, 0.6, soaked=True)["solid"] is True                                                 # damp: the lab pours it as a powder
    assert holds(0.0, 0.0)["ml"] == 0.0
    world.powder.packing = None
    assert holds(17.0, 0.6)["ml"] is None and e.holds("nobody") == {}
