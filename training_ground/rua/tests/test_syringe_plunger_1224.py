"""the 10 mL syringe's plunger as a sliding part (rua/host2/syringe_plunger.py, HOST2_SYRINGE_PLUNGER).  No simulator: the pure rules and what is written on a stage."""
from rua import where as WH
import math
import os
from pathlib import Path

import pytest

from rua.host2 import syringe_plunger as S

BODY = Path(f"{WH.SNAPSHOT}/matterix_root/source/matterix_assets/data/chemsim_labware/bd_luerlok_syringe_10ml_302995/body.usda")


def test_off_unless_one(monkeypatch):
    monkeypatch.delenv(S.ENV, raising=False)
    assert not S.on()
    monkeypatch.setenv(S.ENV, "0")
    assert not S.on()
    monkeypatch.setenv(S.ENV, "1")
    assert S.on()


def test_off_or_without_such_a_syringe_no_step_changes(monkeypatch):
    class Sess:
        inner = None

    monkeypatch.setenv(S.ENV, "0")
    monkeypatch.setitem(S.STATE, "bodies", {"syringe_10ml_1": {}})
    assert S.start(Sess(), "pipette", {"target": "syringe_10ml_1"}, None) is None
    ctx = {}
    assert S.pour_begin(Sess(), ctx, "syringe_10ml_1", "waste_org_1", {}) is False and ctx == {}
    assert S.install(None) == {}
    monkeypatch.setenv(S.ENV, "1")
    monkeypatch.setitem(S.STATE, "bodies", {})
    assert S.start(Sess(), "pipette", {"target": "syringe_10ml_1"}, None) is None
    assert S.pour_begin(Sess(), ctx, "vial_1", "waste_org_1", {}) is False and ctx == {}
    assert S.start(Sess(), "pour", {"target": "syringe_10ml_1"}, None) is None


def test_the_way_is_the_volume():
    r = S.BUILD["bore_r_m"]
    assert abs(2 * r - S.PUBLISHED["bore_d_m"]) < 1e-9                       # the build's bore is the published one
    assert abs(S.stroke() - 0.06115) < 5e-5                                  # 10 mL
    assert abs(S.travel_of(0.6e-6) - 0.003669) < 5e-6 and abs(S.travel_of(4.8e-6) - 0.029351) < 5e-6
    for ml in (0.1, 0.6, 4.8, 10.0):
        assert abs(S.volume_of(S.travel_of(ml * 1e-6)) * 1e6 - ml) < 1e-9
    assert abs(S.flow(0.0293, 0.0) * 1e6 + 4.792) < 0.01                     # pushed in: out of the syringe
    assert S.BUILD["pull_n"][0] <= S.ESTIMATED["friction_n"] <= 7.5           # inside the build's own assumption and the measured range named in the file


def test_where_the_plunger_is_in_its_barrel():
    q = (math.sin(0.6) * 0.6, math.sin(0.6) * 0.8, 0.0, math.cos(0.6))        # x y z w, some turn
    pa = (1.0, 2.0, 0.9)
    for s in (0.0, 0.0037, 0.0293, 0.06115):
        p, qq = S.pose_at(pa, q, s)
        r = S.rel(pa, q, p, qq)
        assert abs(r["travel_m"] - s) < 1e-9 and r["beside_m"] < 1e-6 and r["tilt_rad"] < 1e-6
        assert not S.strayed(r, S.stroke())
    R = S.quat_mat(q)
    assert abs(sum(R[i][2] ** 2 for i in range(3)) - 1.0) < 1e-9
    away = S.rel(pa, q, (1.3, 2.0, 0.9), q)                                   # the lab set the barrel somewhere: the plunger is no longer in it
    assert S.strayed(away, S.stroke())
    assert S.strayed(S.rel(pa, q, S.pose_at(pa, q, 0.07)[0], q), S.stroke())  # past the outer stop
    assert S.strayed(S.rel(pa, q, pa, (0.0, 0.0, 0.0, 1.0)), S.stroke())      # turned against it


def test_the_emptying_is_judged_by_the_plunger():
    k = dict(want_ml=0.6, band_ml=0.03, kind="all")
    assert S.pour_code(held=True, pushed_m=0.0, into_ml=0.0, beside_ml=0.0, end_travel_m=0.00367, **k) == "NO_FLOW"          # leaned as far as one likes: nothing left
    assert S.pour_code(held=True, pushed_m=0.00367, into_ml=0.6, beside_ml=0.0, end_travel_m=0.0, **k) == "OK"
    assert S.pour_code(held=True, pushed_m=0.00367, into_ml=0.0, beside_ml=0.6, end_travel_m=0.0, **k) == "SPILLED"           # pushed out beside the opening
    assert S.pour_code(held=True, pushed_m=0.002, into_ml=0.327, beside_ml=0.0, end_travel_m=0.00167, **k) == "WRONG_AMOUNT"   # half of it
    assert S.pour_code(held=True, pushed_m=0.0036, into_ml=0.589, beside_ml=0.0, end_travel_m=0.0007, **k) == "WRONG_AMOUNT"   # not at the stop
    assert S.pour_code(held=False, pushed_m=0.00367, into_ml=0.6, beside_ml=0.0, end_travel_m=0.0, **k) == "DROPPED"
    a = dict(want_ml=2.0, band_ml=0.2, kind="amount", held=True, beside_ml=0.0)
    assert S.pour_code(pushed_m=0.0122, into_ml=2.0, end_travel_m=0.017, **a) == "OK"
    assert S.pour_code(pushed_m=0.0150, into_ml=2.45, end_travel_m=0.014, **a) == "WRONG_AMOUNT"


def test_the_tip_over_the_opening():
    rim, up = (0.5, 0.1, 1.0), (0.0, 0.0, 1.0)
    assert S.over_opening((0.505, 0.1, 1.02), (0.0, 0.0, -1.0), rim, up, 0.012)["ok"]
    assert S.over_opening((0.505, 0.1, 0.99), (0.0, 0.0, -1.0), rim, up, 0.012)["ok"]                # the tip inside the neck
    assert not S.over_opening((0.52, 0.1, 1.02), (0.0, 0.0, -1.0), rim, up, 0.012)["ok"]             # beside the opening
    assert not S.over_opening((0.505, 0.1, 1.05), (0.0, 0.0, -1.0), rim, up, 0.012)["ok"]            # too high over the rim
    assert not S.over_opening((0.505, 0.1, 1.02), (1.0, 0.0, 0.0), rim, up, 0.012)["ok"]             # lying level: the jet goes elsewhere
    lean = math.radians(95.0)                                                                         # the false act: leaned to 95 deg as a vessel is poured
    assert not S.over_opening((0.505, 0.1, 1.02), (math.sin(lean), 0.0, -math.cos(lean)), rim, up, 0.012)["ok"]


def test_the_draw_is_judged_by_the_plunger():
    k = dict(travel_m=0.02935, tol_m=0.003, syringe_ok=True, still_held=False)
    assert S.draw_code(net_m=0.0293, air_m=0.0, **k) == (True, "OK")
    assert S.draw_code(net_m=0.0, air_m=0.0, **k) == (False, "PLUNGER_NOT_TAKEN")                     # fingers that slid over a still disc: nothing drawn
    assert S.draw_code(net_m=0.0293, air_m=0.004, **k) == (False, "NEEDLE_NOT_IN_LIQUID")
    assert S.draw_code(net_m=0.020, air_m=0.0, **k) == (False, "PULL_SHORT")
    assert S.draw_code(net_m=0.034, air_m=0.0, **k) == (False, "PULL_OVER")
    assert S.draw_code(net_m=0.0293, air_m=0.0, travel_m=0.02935, tol_m=0.003, syringe_ok=True, still_held=True) == (False, "PLUNGER_STILL_HELD")
    assert S.draw_code(net_m=0.0293, air_m=0.0, travel_m=0.02935, tol_m=0.003, syringe_ok=False, still_held=False) == (False, "SYRINGE_DROPPED")


def test_the_plunger_goes_with_its_syringe(monkeypatch):
    monkeypatch.setitem(S.STATE, "bodies", {"syringe_10ml_1": {"b": "/W/syringe_10ml_1_plunger"}})
    assert S.felt({"syringe_10ml_1": "/W/syringe_10ml_1", "vial_1": "/W/vial_1"}) == {"syringe_10ml_1_plunger": "/W/syringe_10ml_1_plunger"}
    assert S.felt({"vial_1": "/W/vial_1"}) == {}
    assert S.whole_name("syringe_10ml_1_plunger") == "syringe_10ml_1" and S.whole_name("vial_1_plunger") == "vial_1_plunger" and S.whole_name(None) is None

    class Body:
        @staticmethod
        def fitted(name):
            return (name + "_cap",)

        def _gripped_now(self, side):
            return "syringe_10ml_1_plunger" if side == "left" else "vial_1"

    assert S.chain(Body) == ["fitted", "_gripped_now"]
    assert Body.fitted("syringe_10ml_1") == ("syringe_10ml_1_cap", "syringe_10ml_1_plunger") and Body.fitted("vial_1") == ("vial_1_cap",)
    assert Body()._gripped_now("left") == "syringe_10ml_1" and Body()._gripped_now("right") == "vial_1"
    assert S.chain(Body) == ["fitted", "_gripped_now"] and Body.fitted("syringe_10ml_1") == ("syringe_10ml_1_cap", "syringe_10ml_1_plunger")      # a second opening does not chain twice


def _hand(thumb, index):
    """A G1-D session's table: 3 links (thumb, index, middle) x 3 bodies (syringe, its plunger, a vial), N."""
    import numpy as np

    class Body:
        finger_links = {"left": {"thumb": ["t"], "index": ["i"], "middle": ["m"]}}
        si = {"t": 0, "i": 1, "m": 2}
        obj_names = ["syringe_10ml_1", "syringe_10ml_1_plunger", "vial_1"]

        @staticmethod
        def fitted(name):
            return ()

        def _finger_on(self, side, name):
            k = self.obj_names.index(name)
            return {f: float(np.linalg.norm(sum(self.f_mat[self.si[l], k] for l in ls))) for f, ls in self.finger_links[side].items()}

        def _gripped_now(self, side):
            for n in self.obj_names:
                ff = self._finger_on(side, n)
                if min(ff["thumb"], max(ff["index"], ff["middle"])) >= 0.3:
                    return n
            return None

    b = Body()
    b.f_mat = np.zeros((3, 3, 3))
    for link, on in ((0, thumb), (1, index)):
        for k, n in on.items():
            b.f_mat[link, k] = [n, 0.0, 0.0]
    return b, Body


def test_thumb_on_the_barrel_and_finger_on_the_plunger_hold_one_syringe(monkeypatch):
    monkeypatch.setitem(S.STATE, "bodies", {"syringe_10ml_1": {"b": "/W/syringe_10ml_1_plunger"}})
    assert S.said("RigidObjects_Labware_syringe_10ml_1_plunger") == S.said("syringe_10ml_1_plunger") == "the plunger of syringe_10ml_1"
    assert S.said("syringe_10ml_1") == "syringe_10ml_1" and S.said("RigidObjects_Labware_vial_1") == "RigidObjects_Labware_vial_1"
    b, cls = _hand({0: 2.0}, {1: -2.0})                        # a pick: thumb on the barrel, index on the rod inside it
    assert b._gripped_now("left") is None
    assert "_finger_on" in S.chain(cls)
    assert b._finger_on("left", "syringe_10ml_1") == {"thumb": 2.0, "index": 2.0, "middle": 0.0}
    assert b._gripped_now("left") == "syringe_10ml_1"
    S.chain(cls)                                                   # a second opening: not counted twice
    assert b._finger_on("left", "syringe_10ml_1")["index"] == 2.0
    b, cls = _hand({0: 2.0}, {2: -2.0})                        # thumb on the barrel, index on a vial: no hold of either
    S.chain(cls)
    assert b._gripped_now("left") is None
    b, cls = _hand({}, {1: -2.0})                              # one finger alone is no hold
    S.chain(cls)
    assert b._gripped_now("left") is None


@pytest.mark.skipif(not BODY.is_file(), reason="the build's syringe model is not on this machine")
def test_what_is_written_on_the_stage():
    pxr = pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    st = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(st, "/World")
    x = UsdGeom.Xform.Define(st, "/World/syringe_10ml_1")
    x.GetPrim().GetReferences().AddReference(str(BODY))
    x.AddTranslateOp().Set(Gf.Vec3d(1.0, 2.0, 0.9))
    x.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(0.7071068, 0.7071068, 0, 0))
    other = UsdGeom.Xform.Define(st, "/World/vial_1")
    root = st.GetPrimAtPath("/World/syringe_10ml_1")
    assert S.is_syringe(root) and not S.is_syringe(other.GetPrim())
    rod = S._range(st, root.GetPrimAtPath("collisions/c003"), root)
    disc = S._range(st, root.GetPrimAtPath("collisions/c004"), root)
    r = S.author(st, "/World/syringe_10ml_1")
    assert r["plunger"] == "/World/syringe_10ml_1_plunger" and r["joint"] == "/World/syringe_10ml_1/plunger_joint" and "error" not in r
    assert sorted(r["colliders_off"]) == ["/collisions/c003/mesh", "/collisions/c004/mesh"] and r["not_drawn"] == ["visual_1"]
    for n in ("c003", "c004"):                                                 # the barrel's own rod and disc no longer collide; barrel, tip and flange do
        assert UsdPhysics.CollisionAPI(root.GetPrimAtPath(f"collisions/{n}/mesh")).GetCollisionEnabledAttr().Get() is False
    for n in ("c000", "c001", "c002"):
        assert UsdPhysics.CollisionAPI(root.GetPrimAtPath(f"collisions/{n}/mesh")).GetCollisionEnabledAttr().Get() is not False
    p = st.GetPrimAtPath(r["plunger"])
    assert p.HasAPI(UsdPhysics.RigidBodyAPI) and abs(UsdPhysics.MassAPI(p).GetMassAttr().Get() - 0.0030) < 1e-9
    assert [str(o.Get()) for o in UsdGeom.Xformable(p).GetOrderedXformOps()][0] == "(1, 2, 0.9)"            # in the barrel's own frame
    d = st.GetPrimAtPath(r["plunger"] + "/p_disc")
    assert abs(d.GetAttribute("radius").Get() - 0.5 * (disc[1][0] - disc[0][0])) < 1e-5 and abs(d.GetAttribute("height").Get() - (disc[1][2] - disc[0][2])) < 1e-6
    lo, hi = r["rod_mm"][0], r["rod_mm"][2]
    assert abs(lo - 1e3 * (rod[1][0] - rod[0][0])) < 0.01 and abs(hi - 1e3 * (rod[1][2] - S.BUILD["barrel_z"][0])) < 0.01                     # the model's rod, as long as the barrel
    assert hi > 1e3 * S.stroke() + 12.0                                                                   # it stays in the barrel over the whole stroke
    j = UsdPhysics.PrismaticJoint(st.GetPrimAtPath(r["joint"]))
    assert j.GetAxisAttr().Get() == "Z" and j.GetLowerLimitAttr().Get() == 0.0 and abs(j.GetUpperLimitAttr().Get() - S.stroke()) < 1e-6
    assert j.GetCollisionEnabledAttr().Get() is False and j.GetExcludeFromArticulationAttr().Get() is True
    assert [str(t) for t in j.GetBody0Rel().GetTargets()] == ["/World/syringe_10ml_1"] and [str(t) for t in j.GetBody1Rel().GetTargets()] == [r["plunger"]]
    dr = UsdPhysics.DriveAPI(j.GetPrim(), "linear")
    assert dr.GetStiffnessAttr().Get() == S.ESTIMATED["stick_n_m"] and dr.GetTargetPositionAttr().Get() == 0.0 and dr.GetMaxForceAttr().Get() == S.ESTIMATED["friction_n"]
    assert dr.GetTargetVelocityAttr().Get() == 0.0 and dr.GetDampingAttr().Get() == S.ESTIMATED["brake_n_s_m"]   # a spring to the anchor, at most the friction force
    for q in (root, p):                                                                                  # 12-25: it comes to rest standing on its tip (never at rest it lay down by itself after 5 to 30 s)
        assert q.GetAttribute("physxRigidBody:angularDamping").Get() == S.ESTIMATED["turn_damping_1_s"] == 25.0
        assert q.GetAttribute("physxRigidBody:sleepThreshold").Get() == pytest.approx(5.0e-5) and not q.GetAttribute("physxRigidBody:cfmScale").HasAuthoredValue()
    assert S.author(st, "/World/syringe_10ml_1").get("skipped")                                           # a second spawn pass writes nothing more
    assert not st.GetPrimAtPath("/World/vial_1_plunger").IsValid()


def test_the_pours_own_watch_stays_and_reads_the_plunger(monkeypatch):
    calls = []

    class PourWatch:                     # the pour's own: its other readers (rua/skills/pour/*.py) keep their object
        src, tgt = "syringe_10ml_1", "waste_org_1"

        def sample(self):
            calls.append("tilt")

        def readout(self, ctx):
            return {"code": "OK", "by": "leaning"}

    class Plunger:
        def __init__(self, sess, ctx, sn, tn, plan):
            pass

        def sample(self):
            calls.append("plunger")

        def readout(self, ctx):
            return {"code": "NO_FLOW", "by": "the plunger"}

    class Sess:
        inner = None

    monkeypatch.setenv(S.ENV, "1")
    monkeypatch.setitem(S.STATE, "bodies", {"syringe_10ml_1": {}})
    monkeypatch.setattr(S, "PlungerPour", Plunger)
    pw, other = PourWatch(), PourWatch()
    sess, ctx = Sess(), {"pour_watch": pw}
    sess.watch = pw
    assert S.pour_begin(sess, ctx, "syringe_10ml_1", "waste_org_1", {}) is True
    assert ctx["pour_watch"] is pw and sess.watch is pw and isinstance(ctx["plunger_watch"], Plunger)
    calls.clear()
    pw.sample()
    assert calls == ["tilt", "plunger"]                                      # one sample of the session reads both
    assert pw.readout(ctx) == {"code": "NO_FLOW", "by": "the plunger"}       # the judge (pour/judge.check) reads the plunger: leaned out is nothing out
    assert other.readout({}) == {"code": "OK", "by": "leaning"}              # every other pour as it was


def test_the_record_moves_the_plunger_only_when_it_changes(monkeypatch):
    b = {"cid": "syringe_10ml_1", "bore_r_m": S.BUILD["bore_r_m"], "stroke_m": S.stroke()}
    at, rec, sets = {"s": 0.0}, {"ml": 0.0}, []
    monkeypatch.setitem(S.STATE, "bodies", {"sy": b})
    monkeypatch.setattr(S, "record_ml", lambda inner, cid, name, plan=None: rec["ml"])
    monkeypatch.setattr(S, "_poses", lambda b_: (None,) * 4)
    monkeypatch.setattr(S, "rel", lambda *a: {"travel_m": at["s"], "beside_m": 0.0, "tilt_rad": 0.0})
    monkeypatch.setattr(S, "set_travel", lambda name, s: (sets.append(round(s, 5)), at.update(s=s)) and True)
    assert S.recorded(None, "sy") is False and sets == []                    # empty and in: nothing to do
    rec["ml"] = 4.8                                                           # the helper drew, or the amount was booked
    assert S.recorded(None, "sy") is True and abs(sets[-1] - 0.02935) < 2e-5
    at["s"] = 0.010                                                           # the hands pushed it and the record did not change: it stays where they left it
    assert S.recorded(None, "sy") is False and len(sets) == 1
    rec["ml"] = 0.6                                                           # the instrument pushed 4.2 mL out
    assert S.recorded(None, "sy") is True and abs(sets[-1] - 0.00367) < 2e-5
    assert S.recorded(None, "other") is False


class _Lab:
    """A stand-in lab for the emptying: a syringe (frame: z from the tip to the plunger) and a receiver whose opening is 12 mm in radius, its rim at height 1.0."""

    def __init__(self, monkeypatch, fill_ml=0.7877):
        import sys
        from types import SimpleNamespace as NS

        import numpy as np

        PC = NS(opening=lambda a: (0.2, 0.012), asked_of=lambda plan, args, v0, world, cid: {"asked_ml": v0, "kind": "all", "sd": None, "basis": "all of it"},
                band_ml=lambda want, sd=None: 0.05 * want)                    # the build's own modules need the simulator's program: stood in for (as test_rl_reward_1222 does)
        X, TS = NS(asset_spec=lambda a: {"base_offset_m": 0.0}), NS(SYRINGES={S.TYPES[0]: {"tip_z": 0.0, "barrel_z": (0.009, 0.0761), "flange_top_z": 0.0781, "flange_m": (0.0312, 0.00986),
                                                                                             "od_m": 0.01643, "bore_r_m": 0.007215, "rod_m": (0.00866, 0.012), "disc_m": (0.0092, 0.0015)}})
        assets = NS(tool_specs=TS)
        pkg = NS(pour_check=PC, crosswalk=X, assets=assets)
        for k, v in {"matterix_tasks": NS(chemlab_embodied=pkg), "matterix_tasks.chemlab_embodied": pkg, "matterix_tasks.chemlab_embodied.pour_check": PC,
                     "matterix_tasks.chemlab_embodied.crosswalk": X, "matterix_tasks.chemlab_embodied.assets": assets, "matterix_tasks.chemlab_embodied.assets.tool_specs": TS}.items():
            monkeypatch.setitem(sys.modules, k, v)
        self.np = np
        self.s = S.travel_of(fill_ml * 1e-6)
        self.tip, self.axis, self.held = np.array((0.5, 0.1, 1.01)), np.array((0.0, 0.0, 1.0)), True
        lab = self

        class Scene:
            assets = {"syringe_10ml_1": "sy", "waste_org_1": "waste"}

        class Inner:
            scene = Scene()

            @staticmethod
            def held(n):
                return lab.held

        class Sess:
            inner = Inner()

        def mat(inner, name):
            if name == "waste_org_1":
                return np.array((0.5, 0.1, 0.8)), np.eye(3)
            z = lab.axis / np.linalg.norm(lab.axis)
            x = np.cross((0.0, 1.0, 0.0), z)
            x = x / np.linalg.norm(x)
            return lab.tip.copy(), np.stack([x, np.cross(z, x), z], axis=1)

        monkeypatch.setenv(S.ENV, "1")
        monkeypatch.setitem(S.STATE, "bodies", {"syringe_10ml_1": {"cid": "syringe_10ml_1", "type": S.TYPES[0], "bore_r_m": S.BUILD["bore_r_m"], "stroke_m": S.stroke()}})
        monkeypatch.setattr(S, "_mat", mat)
        monkeypatch.setattr(S, "now", lambda name: {"travel_m": lab.s, "beside_m": 0.0, "tilt_rad": 0.0})
        monkeypatch.setattr(S, "sync", lambda *a, **k: {"record_ml": fill_ml})
        self.sess, self.ctx = Sess(), {"container": "syringe_10ml_1", "receiver": "waste_org_1", "fill0": (fill_ml, "the lab's record"), "plan": {}, "args": []}
        self.w = S.PlungerPour(self.sess, self.ctx, "syringe_10ml_1", "waste_org_1", {})
        self.ctx["plunger_watch"] = self.w

    def push(self, to_m, steps=8):
        s0 = self.s
        for i in range(1, steps + 1):
            self.s = s0 + (to_m - s0) * i / steps
            self.w.sample()


def test_emptying_read_out_on_a_stand_in(monkeypatch):
    lab = _Lab(monkeypatch)
    r = lab.w.readout(lab.ctx)
    assert r["code"] == "NO_FLOW" and r["tip_now"]["counts"] and r["plunger_travel_mm"] == pytest.approx(4.82, abs=0.01)
    lab.axis = lab.np.array((math.sin(math.radians(95.0)), 0.0, math.cos(math.radians(95.0))))        # leaned out as a vessel is poured: nothing leaves
    for _ in range(5):
        lab.w.sample()
    r = lab.w.readout(lab.ctx)
    assert r["code"] == "NO_FLOW" and r["flowed_ml"] == 0.0 and not r["tip_now"]["counts"]
    lab.axis = lab.np.array((0.0, 0.0, 1.0))
    lab.push(lab.s / 2)                                                                             # half pushed in over the opening
    r = lab.w.readout(lab.ctx)
    assert r["code"] == "WRONG_AMOUNT" and r["into_opening_ml"] == pytest.approx(0.394, abs=0.002) and 0.45 < r["progress"] < 0.55
    lab.push(0.0)
    r = lab.w.readout(lab.ctx)
    assert r["code"] == "OK" and r["success"] and r["into_opening_ml"] == pytest.approx(0.7877, abs=0.001) and r["spilled_ml"] == 0.0 and r["left_in_source_ml"] == 0.0
    assert [e["event"] for e in r["events"]][:2] == ["the plunger moves in", "the plunger stands"]
    lab.held = False
    assert lab.w.readout(lab.ctx)["code"] == "DROPPED"


def test_emptying_beside_the_opening_is_spilled_on_a_stand_in(monkeypatch):
    lab = _Lab(monkeypatch)
    lab.tip = lab.np.array((0.53, 0.1, 1.01))                                                       # 30 mm beside the axis of an opening 12 mm in radius
    lab.push(0.0)
    r = lab.w.readout(lab.ctx)
    assert r["code"] == "SPILLED" and r["spilled_ml"] == pytest.approx(0.7877, abs=0.001) and r["into_opening_ml"] == 0.0 and r["first_flow"]["ok"] is False
    lab2 = _Lab(monkeypatch)
    lab2.push(lab2.s + 0.010)                                                                       # pulled out over the opening: takes nothing back, gives nothing
    r = lab2.w.readout(lab2.ctx)
    assert r["code"] == "NO_FLOW" and r["drawn_back_mm"] == pytest.approx(10.0, abs=0.01)


def test_what_the_plunger_drew_back_is_not_counted_twice(monkeypatch):
    lab = _Lab(monkeypatch)
    lab.push(-0.0013)                                                                               # one press: past the stop and back, as in the lab (k 383)
    lab.push(0.0002)
    r = lab.w.readout(lab.ctx)
    assert r["code"] == "OK" and r["into_opening_ml"] == pytest.approx(0.7877, abs=0.001)
    lab = _Lab(monkeypatch)
    s0 = lab.s
    for _ in range(4):                                                                              # half in and out again, four times: air goes in and out, half of it has left
        lab.push(s0 / 2)
        lab.push(s0)
    r = lab.w.readout(lab.ctx)
    assert r["code"] == "WRONG_AMOUNT" and r["into_opening_ml"] == pytest.approx(0.394, abs=0.002)
    lab.tip = lab.np.array((0.53, 0.1, 1.01))                                                       # the rest beside the opening
    lab.push(0.0)
    r = lab.w.readout(lab.ctx)
    assert r["code"] == "SPILLED" and r["spilled_ml"] == pytest.approx(0.394, abs=0.002)


def test_the_target_line_is_the_plungers(monkeypatch):
    from rua.skills import _facts as AF

    lab = _Lab(monkeypatch)
    monkeypatch.setattr(AF, "at", lambda sess, p: [float(c) for c in p])
    monkeypatch.setattr(AF, "way", lambda sess, v: [round(float(c), 2) + 0.0 for c in v])
    lab.sess.ctx = {}
    assert S.pour_now(lab.sess) is None                                                             # another pour: its line stays
    lab.sess.ctx = lab.ctx
    t = S.pour_words(S.pour_now(lab.sess), "syringe_10ml_1", "waste_org_1", "right")
    assert "its plunger 4.8 mm from its inner stop (at the stop = empty); now in the right hand, its Luer tip at [0.500, 0.100, 1.010], 0 mm beside the axis" in t
    assert "10 mm over the rim, pointing 0 deg from straight down: what the plunger pushes out there counts as in it" in t and "the plunger's disc at [0.500, 0.100, 1.106]" in t and "tilt" not in t
    lab.tip = lab.np.array((0.53, 0.1, 1.01))
    t = S.pour_words(S.pour_now(lab.sess), "syringe_10ml_1", "waste_org_1", None)
    assert "not in a hand" in t and "counts as spilled; from the Luer tip to the middle of the mouth, 15 mm over the rim: [-0.030, +0.000, +0.005]" in t


def test_the_helper_holds_it_for_its_emptying(monkeypatch):
    from types import SimpleNamespace as NS

    from rua.host2.labtask import assist as A
    from rua.skills import _next_place as NP

    verbs = ({"verb_class": "pick", "item": "sy"}, {"verb_class": "base", "item": None}, {"verb_class": "pour", "item": "sy"}, {"verb_class": "place", "item": "sy", "target": "form_drawer:X5"})
    monkeypatch.setattr(NP, "verbs_of", lambda task: verbs)
    monkeypatch.setitem(S.STATE, "bodies", {"sy": {}})
    monkeypatch.setenv(S.ENV, "1")
    act = lambda k: S.next_act(NS(next_task="t", next_k=k), "sy")                                   # noqa: E731
    assert [act(k) for k in (0, 1, 2, 3, 4)] == [None, "empty", "empty", None, None] and S.next_act(NS(), "sy") is None
    ids = lambda **k: [g["id"] for g in A.grips_for("unitree_g1d_dex3", S.TYPES[1], True, "sy", **k)]       # noqa: E731
    assert ids(act="empty")[:2] == ["syringe10_flange_right", "syringe10_tip_right"] and "syringe10_flange_right" not in ids() + ids(act="other")
    monkeypatch.setenv(S.ENV, "0")
    assert "syringe10_flange_right" not in ids(act="empty") and act(1) is None


def test_emptying_facts_say_the_plunger_and_never_a_method(monkeypatch):
    from rua.skills import _facts as AF

    lab = _Lab(monkeypatch)
    monkeypatch.setattr(AF, "at", lambda sess, p: [float(c) for c in p])
    monkeypatch.setattr(AF, "way", lambda sess, v: "down" if float(v[2]) < -0.9 else "another way")
    L = lab.w.short_facts(lab.sess)
    t = " ".join(L)
    assert "leaning it lets nothing out" in t and "4.8 mm out of 61.1 mm" in t and "6.11 mm of plunger travel = 1 mL" in t and "counts." in t and "about 5 N" in t
    assert "radius 12.0 mm" in t and "30 mm over its rim" in t and "45 deg" in t
    for word in ("press(", "index finger", "left hand", "right hand", "first ", "then "):           # facts, never a recipe
        assert word not in t, word


def test_emptying_reward_rises_along_the_way(monkeypatch):
    from rua.skills import _reward as RW

    lab = _Lab(monkeypatch)
    monkeypatch.setattr(RW, "item_dist", lambda inner, n: (lambda h: 0.0))
    np = lab.np

    def phi(tip, free_at, s=None):
        lab.tip = np.array(tip)
        if s is not None:
            lab.push(s)
        disc = lab.tip + lab.axis * (0.0781 + 0.013 + lab.s)
        ctx = dict(lab.ctx, hands=[RW.Hand("left", lab.tip + (0.0, 0.0, 0.045), holding="syringe_10ml_1"), RW.Hand("right", disc + np.array(free_at))], mem=mem)
        return S.phi(lab.sess.inner, ctx, lab.w.readout(lab.ctx))

    mem = {}
    a = phi((0.2, 0.1, 1.20), (0.3, 0.0, 0.0))            # far from the opening
    b = phi((0.5, 0.1, 1.01), (0.3, 0.0, 0.0))            # over it, the other hand far
    c = phi((0.5, 0.1, 1.01), (0.0, 0.0, 0.01))           # the other hand at the disc
    d = phi((0.5, 0.1, 1.01), (0.0, 0.0, 0.01), s=lab.s / 2)
    e = phi((0.5, 0.1, 1.01), (0.0, 0.0, 0.01), s=0.0005)
    assert a["phi"] < b["phi"] < c["phi"] < d["phi"] < e["phi"] < 1.0
    assert (a["stage"], b["stage"], c["stage"], d["stage"]) == ("over", "disc", "disc", "push") and c["phi"] <= 0.55 <= d["phi"]
    lab.axis = np.array((math.sin(math.radians(95.0)), 0.0, math.cos(math.radians(95.0))))
    lean = _Lab(monkeypatch)
    lean.axis = lab.axis
    ctx = dict(lean.ctx, hands=[RW.Hand("left", lean.tip, holding="syringe_10ml_1"), RW.Hand("right", lean.tip + (0.3, 0.0, 0.0))], mem={})
    assert S.phi(lean.sess.inner, ctx, lean.w.readout(lean.ctx))["phi"] < b["phi"]                   # leaning earns less than holding it tip down over the opening


def test_a_written_barrel_takes_its_plunger_along(monkeypatch):
    calls = []

    class Asset:                                    # the lab's object of one syringe: three of its functions write where it is
        def write_root_link_pose_to_sim_index(self, root_pose=None, env_ids=None):
            calls.append(("pose", root_pose))
            return "written"

        def write_root_pose_to_sim(self, pose, env_ids=None):
            return self.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=env_ids)

        def write_root_link_velocity_to_sim_index(self, root_velocity=None, env_ids=None):
            calls.append(("velocity", root_velocity))

        def write_root_state_to_sim(self, state):
            calls.append(("state", state))

    monkeypatch.setitem(S.STATE, "bodies", {"sy": {"last_s": 0.0293}})
    monkeypatch.setattr(S, "set_travel", lambda name, s: calls.append(("plunger", name, s)) or True)
    a, other = Asset(), Asset()
    assert sorted(S.with_barrel(a, "sy")) == ["write_root_link_pose_to_sim_index", "write_root_pose_to_sim", "write_root_state_to_sim"]
    assert a.write_root_link_pose_to_sim_index(root_pose=(1, 2, 3), env_ids=0) == "written"
    assert calls == [("pose", (1, 2, 3)), ("plunger", "sy", 0.0293)]              # right after the write, at the way it had: no step with the two apart
    calls.clear()
    a.write_root_link_velocity_to_sim_index(root_velocity=0)
    other.write_root_link_pose_to_sim_index(root_pose=(4, 5, 6))
    assert calls == [("velocity", 0), ("pose", (4, 5, 6))]                        # a speed alone, and every other thing of the lab: as before
    assert S.with_barrel(a, "sy") == []                                           # a second opening of the room does not wrap twice
    calls.clear()
    monkeypatch.setitem(S.STATE, "bodies", {})
    a.write_root_state_to_sim("x")
    assert calls == [("state", "x")]                                              # a room that is gone: the write alone


def test_the_friction_remembers_where_the_plunger_was_left():
    """The anchor stays while the plunger is within friction / stiffness of it, follows that far behind once it was moved further, and never leaves the stops."""
    lim = S.slip_m()
    assert abs(lim - S.ESTIMATED["friction_n"] / S.ESTIMATED["stick_n_m"]) < 1e-12 and 1e-5 < lim < 2e-4
    assert S.anchor_after(0.0100 + 0.5 * lim, 0.0100, lim, 0.061) == 0.0100
    assert S.anchor_after(0.0100 - 0.9 * lim, 0.0100, lim, 0.061) == 0.0100
    assert abs(S.anchor_after(0.0150, 0.0100, lim, 0.061) - (0.0150 - lim)) < 1e-12
    assert abs(S.anchor_after(0.0050, 0.0100, lim, 0.061) - (0.0050 + lim)) < 1e-12
    assert S.anchor_after(-0.001, 0.0100, lim, 0.061) == 0.0 and S.anchor_after(0.07, 0.0100, lim, 0.061) == 0.061


def test_value_1_leaves_the_draw_to_the_other_judges_and_2_takes_it(monkeypatch):
    """the emptying by the plunger does not change who judges a draw; 2 does."""
    seen = []
    monkeypatch.setitem(S.STATE, "bodies", {"syringe_10ml_1": {}})

    class Sess:
        @property
        def inner(self):
            seen.append(1)
            raise RuntimeError("asked for the room")

    for v, on, draws, asked in (("0", False, False, 0), ("1", True, False, 0), ("2", True, True, 1)):
        monkeypatch.setenv(S.ENV, v)
        seen.clear()
        assert (S.on(), S.draws()) == (on, draws)
        assert S.start(Sess(), "pipette", {"target": "syringe_10ml_1"}, None) is None and len(seen) == asked


def test_a_closed_receiver_takes_nothing(monkeypatch):
    """HOST2_POUR_CLOSED: the plunger pushed in with the tip over the capped bottle: spilled, not poured; open again the rest counts."""
    lab = _Lab(monkeypatch)
    shut = {"waste_org_1": True}
    type(lab.sess).inner.__class__.cap_on = staticmethod(lambda n: shut.get(n, False))
    monkeypatch.setenv("HOST2_POUR_CLOSED", "1")
    lab.push(lab.s / 2)
    r = lab.w.readout(lab.ctx)
    assert r["code"] != "OK" and r["into_opening_ml"] == 0.0 and r["spilled_ml"] == pytest.approx(0.394, abs=0.002)
    assert r["message"] == "the cap of waste_org_1 is on: a closed vessel gives and takes nothing" and not r["tip_now"]["counts"]
    shut["waste_org_1"] = False
    lab.push(0.0)
    r = lab.w.readout(lab.ctx)
    assert r["code"] != "OK" and r["into_opening_ml"] == pytest.approx(0.394, abs=0.002) and "message" not in r and r["tip_now"]["counts"]
    d = {"left_mm": 4.8, "what": "Luer tip", "tip": (0, 0, 1), "beside_mm": 1.0, "over_mm": 15.0, "down_deg": 2.0, "counts": False, "closed": True, "way": (0, 0, 0), "disc": (0, 0, 1.1), "push": (0, 0, -1)}
    assert "the cap of waste_org_1 is on" in S.pour_words(d, "syringe_10ml_1", "waste_org_1", "right")
