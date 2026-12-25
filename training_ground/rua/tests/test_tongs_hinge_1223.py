"""rua/host2/tongs_hinge.py: the muffle furnace's bow tongs as a true pair.  Setting HOST2_TONGS_HINGE, default 0."""
from rua import where as WH
import importlib
import math
import os
import types

import pytest

TH = importlib.import_module("rua.host2.tongs_hinge")
USDA = (f"{WH.SNAPSHOT}/matterix_root/source/matterix_tasks/matterix_tasks/chemlab_embodied/assets/"
        "mse_ls0174_crucible_tongs.usda")


def _corners(box):
    _n, c, z, y = box
    cs, sn = math.cos(y), math.sin(y)
    return [(c[0] + cs * dx - sn * dy, c[1] + sn * dx + cs * dy) for dx in (-z[0] / 2, z[0] / 2) for dy in (-z[1] / 2, z[1] / 2)]


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("HOST2_TONGS_HINGE", raising=False)
    assert not TH.on()
    assert TH.install(object()) == {} and TH.wrap(object(), "the build's episode") == "the build's episode"


def test_the_published_numbers_are_the_pair_s():
    A, B = TH.half("a"), TH.half("b")
    pts = [p for b in A + B for p in _corners(b)]
    assert max(p[0] for p in pts) == pytest.approx(0.450, abs=1e-9) and min(p[0] for p in pts) == pytest.approx(0.0, abs=1e-9)          # A: total length
    bow = [p for b in A + B if b[0].startswith("bow_") for p in _corners(b)]
    assert max(p[1] for p in bow) - min(p[1] for p in bow) == pytest.approx(0.0349, abs=1e-6)                                            # D: across the bow, closed
    assert TH.RIVET_X == 0.1503                                                                                                         # C: rivet to the tip end
    out = next(b for b in A if b[0] == "loop_out_a")
    assert out[2][0] == pytest.approx(0.0579, abs=1e-6)                                                                                 # B: the loop along the handle
    assert TH.mass_props(A)[0] + TH.mass_props(B)[0] == pytest.approx(0.288)
    assert TH.bow_inner(0.0) == pytest.approx(0.0349 - 2 * 0.0065)


def test_half_b_is_half_a_mirrored():
    for (na, ca, za, ya), (nb, cb, zb, yb) in zip(TH.half("a"), TH.half("b")):
        assert na[:-2] == nb[:-2] and ca[0] == pytest.approx(cb[0]) and ca[1] == pytest.approx(-cb[1]) and za == pytest.approx(zb) and ya == pytest.approx(-yb)


def test_the_estimates_are_named():
    for k in ("handles_apart_closed_m", "loop_width_m", "open_max_deg", "rivet_friction_nm"):
        assert k in TH.ESTIMATED
    assert not set(TH.ESTIMATED) & set(TH.PUBLISHED)


def test_a_finger_passes_each_loop():
    for w in "ab":
        h = TH.hole(w)
        assert h["size"] == pytest.approx((0.0449, 0.026))
        s = 1.0 if w == "a" else -1.0
        for b in TH.half(w):                                           # no bar of the half reaches into the hole
            for k in range(11):
                for m in range(11):
                    q = ((k - 5) / 5 * (h["size"][0] / 2 - 1e-4), (m - 5) / 5 * (h["size"][1] / 2 - 1e-4))
                    px, py = h["centre"][0] + q[0], h["centre"][1] + q[1]
                    dx, dy = px - b[1][0], py - b[1][1]
                    lx, ly = math.cos(-b[3]) * dx - math.sin(-b[3]) * dy, math.sin(-b[3]) * dx + math.cos(-b[3]) * dy
                    assert abs(lx) > b[2][0] / 2 - 1e-9 or abs(ly) > b[2][1] / 2 - 1e-9, (b[0], k, m)


def test_openings():
    t = TH.angle_for_inner(0.0375)                                     # the 79 MF/6 at half its height
    assert math.degrees(t) == pytest.approx(12.39, abs=0.02) and TH.bow_inner(t) == pytest.approx(0.0375)
    assert TH.bow_inner(TH.OPEN_MAX) > 0.045 + 2 * 0.004               # the stop is past the crucible's 45 mm rim
    assert TH.holes_apart(0.0) < TH.holes_apart(t) < TH.holes_apart(TH.OPEN_MAX)
    assert TH.LOOP_ARM / TH.BOW_ARM == pytest.approx(3.76, abs=0.01)
    assert TH.holes_apart(0.0) == pytest.approx(0.040) and TH.holes_apart(t) == pytest.approx(0.0983, abs=3e-4)
    out = [p for w in "ab" for b in TH.half(w) if b[0].startswith("loop_") for p in _corners(b)]                   # 79 mm across both loops, closed (the photo: about 75)
    assert max(p[1] for p in out) - min(p[1] for p in out) == pytest.approx(0.079, abs=1e-9)
    inn = [p[1] for b in TH.half("a") if b[0].startswith("loop_") for p in _corners(b)]
    assert min(inn) > 0.0004                                           # a half's ring stays on its own side of the axis


def test_pair_reads_what_follow_pose_wrote():
    pa, qa = [1.0, 2.0, 0.9], (0.0, 0.0, math.sin(0.4), math.cos(0.4))
    for t in (0.0, 0.1, 0.43):
        pb, qb = TH.follow_pose(pa, qa, t)
        d = TH.pair(pa, qa, pb, qb)
        assert d["opening_rad"] == pytest.approx(t, abs=1e-9) and d["rivet_gap_m"] == pytest.approx(0.0, abs=1e-12)
        assert d["holes_apart_m"] == pytest.approx(TH.holes_apart(t), abs=1e-9) and d["bow_clear_m"] == pytest.approx(TH.bow_inner(t))
    pb, qb = TH.follow_pose(pa, qa, 9.0)                               # never past the stop
    assert TH.pair(pa, qa, pb, qb)["opening_rad"] == pytest.approx(TH.OPEN_MAX)
    assert TH.pair(pa, qa, [1.0, 2.05, 0.9], qa)["rivet_gap_m"] == pytest.approx(0.05)


def test_in_the_jaws_and_in_the_hand_are_read_from_forces():
    assert TH.in_jaws([0.4, 0.5], True) and not TH.in_jaws([0.4, 0.1], True) and not TH.in_jaws([2.0, 2.0], False) and not TH.in_jaws([], True)
    assert TH.gripped_by({"thumb": 0.5, "index": 0.0, "middle": 0.4, "palm": 9.0})
    assert not TH.gripped_by({"thumb": 0.5, "index": 0.1, "middle": 0.0, "palm": 9.0}) and not TH.gripped_by({"thumb": 0.0, "index": 3.0, "middle": 3.0})


def test_principal_axes_give_the_tensor_back():
    _m, _c, I = TH.mass_props(TH.half("a"))
    d, q = TH.principal(I)
    th = 2 * math.atan2(q[3], q[0])
    cs, sn = math.cos(th), math.sin(th)
    assert d[0] * cs * cs + d[1] * sn * sn == pytest.approx(I[0][0], rel=1e-9) and (d[0] - d[1]) * cs * sn == pytest.approx(I[0][1], rel=1e-9) and d[2] == I[2][2]
    assert min(d) > 0


def _stage():
    pxr = pytest.importorskip("pxr")
    if not os.path.exists(USDA):
        pytest.skip("the build's tongs file is not on this machine")
    from pxr import Usd, UsdGeom

    st = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(st, "/World/envs/env_0")
    t = UsdGeom.Xform.Define(st, "/World/envs/env_0/tongs_x")
    t.GetPrim().GetReferences().AddReference(USDA)
    t.AddTranslateOp().Set((1.0, 2.0, 0.9))
    return st


def test_the_stage_gets_two_bodies_and_one_rivet():
    st = _stage()
    from pxr import Usd, UsdGeom, UsdPhysics

    root = st.GetPrimAtPath("/World/envs/env_0/tongs_x")
    assert TH.is_tongs(root) and not TH.is_tongs(st.GetPrimAtPath("/World/envs/env_0"))
    r = TH.author(st, "/World/envs/env_0/tongs_x")
    b = st.GetPrimAtPath("/World/envs/env_0/tongs_x_half_b")
    assert r["half_b"] == str(b.GetPath()) and b.HasAPI(UsdPhysics.RigidBodyAPI) and root.HasAPI(UsdPhysics.RigidBodyAPI)
    assert [p.GetName() for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI)] == ["tongs_x"]          # the build's body is still the only body under its prim
    assert UsdGeom.Xformable(b).ComputeLocalToWorldTransform(0).ExtractTranslation() == UsdGeom.Xformable(root).ComputeLocalToWorldTransform(0).ExtractTranslation()
    for p, w in ((root, "a"), (b, "b")):
        on = [c for c in p.GetChildren() if c.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(c).GetCollisionEnabledAttr().Get() is not False]
        assert sorted(c.GetName() for c in on) == sorted("h_" + x[0] for x in TH.half(w))                           # every bar collides, nothing of the one-piece shape does
        assert UsdPhysics.MassAPI(p).GetMassAttr().Get() == pytest.approx(0.144)
        ops = p.GetMetadata("apiSchemas")                               # (a PhysX schema is not known to USD outside the simulator: read as written)
        named = list(ops.prependedItems) + list(ops.appendedItems) + list(ops.explicitItems)
        assert "PhysxRigidBodyAPI" in named and p.GetAttribute("physxRigidBody:solverPositionIterationCount").Get() == 16
        assert "PhysxContactReportAPI" in named or p == root            # the build's body gets its contact reporting from host2's own spawn part
    for n in TH.OLD_PARTS:
        assert UsdGeom.Imageable(root.GetChild(n)).GetVisibilityAttr().Get() == "invisible"
    j = UsdPhysics.RevoluteJoint(st.GetPrimAtPath(r["joint"]))
    assert [str(x) for x in j.GetBody0Rel().GetTargets()] == [str(root.GetPath())] and [str(x) for x in j.GetBody1Rel().GetTargets()] == [str(b.GetPath())]
    assert j.GetAxisAttr().Get() == "Z" and j.GetLowerLimitAttr().Get() == -TH.ESTIMATED["open_max_deg"] and j.GetUpperLimitAttr().Get() == 0.0
    assert tuple(j.GetLocalPos0Attr().Get()) == pytest.approx((0.1503, 0.0, 0.0)) and tuple(j.GetLocalPos1Attr().Get()) == pytest.approx((0.1503, 0.0, 0.0))
    d = UsdPhysics.DriveAPI(j.GetPrim(), "angular")
    assert d.GetMaxForceAttr().Get() == pytest.approx(TH.ESTIMATED["rivet_friction_nm"]) and d.GetStiffnessAttr().Get() == 0.0
    assert TH.author(st, "/World/envs/env_0/tongs_x").get("skipped")                                                # a second spawn hook changes nothing


class _Inner:
    def __init__(self):
        self.tongs_hold, self.calls, self.grip = {}, [], True
        self.env = types.SimpleNamespace(physics_dt=1 / 120, scene=types.SimpleNamespace(env_origins=[(0.0, 0.0, 0.0)]))

    def _tool_body_path(self, n):
        return "/World/envs/env_0/" + n

    def held(self, n):
        return self.grip

    def _tongs_joint_on(self, tg, obj):
        self.calls.append(("on", obj))
        self.tongs_hold[obj] = {"tongs": tg, "by": "contact"}

    def _tongs_joint_off(self, obj):
        self.calls.append(("off", obj))
        self.tongs_hold.pop(obj, None)


def _episode(monkeypatch, forces):
    monkeypatch.setenv("HOST2_TONGS_HINGE", "1")
    monkeypatch.setitem(TH.STATE, "bodies", {"tongs_1": {"a": "/a", "b": "/b"}})
    monkeypatch.setattr(TH, "press", lambda tg, v, dt: forces[0])
    pa, qa = [0.0, 0.0, 1.0], (0.0, 0.0, 0.0, 1.0)
    monkeypatch.setattr(TH, "now", lambda n: TH.pair(pa, qa, *TH.follow_pose(pa, qa, math.radians(12.4))))
    inner = _Inner()
    t = types.SimpleNamespace(inner=inner, tg="tongs_1", obj="crucible_obj", cid="crucible_1", error=None, events=[], zg=0.018, s=None, sample=lambda: None,
                              readout=lambda r: dict(r, read=True), facts=lambda frames: ["Tongs geometry: one rigid body.", "actuate(tool 'tongs_1', 'draw') closes the jaws", "kept"])
    return TH.wrap(types.SimpleNamespace(env_steps=7, __dict__={}), t, "pick", {}), inner


def test_in_the_jaws_follows_contact_and_actuate_moves_nothing(monkeypatch):
    f = [[0.0, 0.0]]
    t, inner = _episode(monkeypatch, f)
    assert t.no_stroke
    r = t.actuate("tongs_1", "draw")
    assert r["status"] == "done" and r["actuated"] is False and r["in_jaws"] is False and inner.calls == []        # the jaws do not have it: no hold is made
    f[0] = [1.2, 1.1]
    for _ in range(3):
        t.sample()
    assert "crucible_obj" in inner.tongs_hold and inner.calls == [("on", "crucible_obj")]
    assert t.actuate("tongs_1", "release")["in_jaws"] is True                                                     # 'release' does not open them either
    f[0] = [0.0, 0.0]
    for _ in range(3):
        t.sample()
    assert "crucible_obj" not in inner.tongs_hold and inner.calls[-1] == ("off", "crucible_obj")
    f[0] = [1.2, 1.1]
    inner.grip = False                                                                                            # pressed between the halves, but no hand has the tongs
    for _ in range(3):
        t.sample()
    assert "crucible_obj" not in inner.tongs_hold
    assert t.actuate("tongs_1", "draw")["reason"] == "TOOL_NOT_HELD" and t.actuate("x", "draw")["reason"] == "NOT_THE_TOOL"
    assert t.readout({"success": True})["tongs_pair"]["opening_deg"] == pytest.approx(12.4)


def test_the_second_half_is_part_of_the_pair_for_the_body_s_contact_rule(monkeypatch):
    class Body:
        fitted = staticmethod(lambda name: ("tube",) if name == "flask" else ())
        screwed = staticmethod(lambda name: ())
    monkeypatch.setitem(TH.STATE, "bodies", {"tongs_1": {}})
    assert TH.chain(Body) == ["fitted", "screwed"] and TH.chain(Body) == ["fitted", "screwed"]                    # a second opening chains the room's answer once, not twice

    class Named(Body):
        fitted = staticmethod(lambda name: ())

        def _gripped_now(self, side):
            return {"left": "tongs_1_half_b", "right": "tongs_1"}.get(side, "flask_half_b")

        def _holding_now(self, side):
            return None

    assert TH.chain(Named) == ["fitted", "_gripped_now", "_holding_now"] and TH.chain(Named)[1:] == ["_gripped_now", "_holding_now"]
    b = Named()
    assert b._gripped_now("left") == "tongs_1" and b._gripped_now("right") == "tongs_1"                              # a hand on the second half alone has the pair
    assert b._gripped_now("other") == "flask_half_b" and b._holding_now("left") is None                              # no pair of that name: the name as it is
    assert Body.fitted("tongs_1") == ("tongs_1_half_b",) and Body.screwed("tongs_1") == ("tongs_1_half_b",)
    assert Body.fitted("flask") == ("tube",) and Body.screwed("flask") == () and Body.fitted("tongs_1_half_b") == ()
    monkeypatch.setitem(TH.STATE, "bodies", {})
    assert Body.fitted("tongs_1") == () and Body.screwed("tongs_1") == ()                                           # no pair in the room: the room's own answers


def test_a_hold_by_contact_ends_outside_a_furnace_step_too(monkeypatch):
    class Inner:
        def __init__(self):
            self.tongs_hold = {"cruc": {"tongs": "tongs_1", "path": None, "k": -1, "by": "contact"}, "other": {"tongs": "old", "path": "/j", "k": 3}}
            self.off, self.in_hand = [], True

        _tool_body_path = staticmethod(lambda obj: "/World/" + obj)

        def held(self, tg):
            return self.in_hand

        def _tongs_joint_off(self, obj):
            self.off.append(obj)
            self.tongs_hold.pop(obj, None)

    f = [[2.0, 2.0]]
    monkeypatch.setattr(TH, "press", lambda tg, v, dt: f[0])
    inner = Inner()
    assert [TH.let_go_lost(inner) for _ in range(5)] == [[]] * 5 and "cruc" in inner.tongs_hold            # pressed by both halves, the tongs in a hand: it stays
    f[0] = [0.0, 0.0]
    assert TH.let_go_lost(inner) == [] and TH.let_go_lost(inner) == []                                       # one or two looks without force: the mean of three still holds
    assert TH.let_go_lost(inner) == ["cruc"] and inner.off == ["cruc"]                                       # gone from the jaws: let go, the build's own way
    assert TH.let_go_lost(inner) == [] and list(inner.tongs_hold) == ["other"]                               # a hold by the build's joint is never asked
    inner = Inner()
    f[0], inner.in_hand = [2.0, 2.0], False
    assert [TH.let_go_lost(inner) for _ in range(3)] == [[], [], ["cruc"]]                                   # the tongs no longer in a hand: let go too
    f[0] = None
    inner = Inner()
    assert [TH.let_go_lost(inner) for _ in range(4)] == [[]] * 4 and "cruc" in inner.tongs_hold              # the force cannot be read: nothing is decided


def test_the_judge_s_code_is_the_build_s():
    TG = importlib.import_module("rua.isaac.tongs_rua")
    k = dict(base_code="OK", base_success=True, ever_held=True, tongs_held=False, tongs_docked=True, tongs_off_dock_mm=0.0, hand_holds=True, at_slot=True)
    assert TG.tongs_code("pick", in_jaws=False, **k) == (True, "OK") and TG.tongs_code("pick", in_jaws=True, **k) == (False, "STILL_IN_TONGS")


def test_the_text_says_what_the_pair_is():
    pa, qa = [0.0, 0.0, 1.0], (0.0, 0.0, 0.0, 1.0)
    d = TH.pair(pa, qa, *TH.follow_pose(pa, qa, math.radians(12.4)))
    L = TH.sentences("crucible_1", "tongs_1", d, lambda p, dd=None: ([round(c, 3) for c in p], [round(c, 3) for c in p]), True, [1.0, 0.9], 18.0)
    s = " ".join(L)
    assert "two halves on one rivet 150 mm" in s and "12.4 deg open" in s and "37.5 mm clear" in s and "actuate() moves nothing" in s and "one rigid body" not in s
    for w in ("should", "must", "first ", "then ", "try "):               # facts, no method
        assert w not in s.lower()
    old = ["Truth points 'tongs_1:grip' and 'tongs_1:work' give the grip and the jaws' working point now. They are one rigid body: actuate closes / opens the jaws "
           "symbolically. They leave the rack when held.", "kept"]                                              # as the lab's step text carried it
    new = TH.without_one_piece(old)
    assert "one rigid body" not in " ".join(new) and new[0].startswith("Truth points") and new[0].endswith("They leave the rack when held.") and new[1] == "kept"
    src = open(importlib.import_module("rua.isaac.tongs_rua").__file__).read().replace('"\n                 "', "")
    assert TH.ONE_PIECE.strip() in src                                    # the build's own wording, unchanged
