"""12-23 (reward): what a pick and a place are judged by over the step, not at one reading.
HOST2_PICK_SPILL: the largest tilt of an open, filled vessel while the step is open (rua/skills/_spill.py), for pick and place alike; a pour's solids counted once.
HOST2_HELD_STEADY: "in the hand" = gripped and carried by more than half of its weight, for the greater part of the last 0.5 s (rua/skills/_in_hand.py HoldWatch)."""
import types
from pathlib import Path

import numpy as np
import pytest

from rua.tests.test_pick_spill_1222 import LIQ, Inner, _told, pc  # noqa: F401 - pc: the build's own pour_check with one made-up vessel

RUA = Path(__file__).resolve().parents[1]
TO = {"place": "bench"}


def ctx_of(inner, plan=LIQ, tilts=()):
    from rua.skills import _spill as SP
    ctx = {"container": "t", "plan": dict(plan, to=TO)}
    ctx["spill_watch"] = SP.watch(inner, "t", ctx)
    for t in tilts:
        inner.tilt = t
        if ctx["spill_watch"]:
            ctx["spill_watch"].sample()
    return ctx


def pick(inner, ctx):
    from rua.skills.pick.judge import check_pick
    return check_pick(inner, ctx)


def place(inner, ctx, monkeypatch):
    from rua.skills.place import judge as J
    monkeypatch.setattr(J, "_target_xyz", lambda *a: [0.0, 0.0, 1.0])
    monkeypatch.setattr(J, "_on_floor_place", lambda *a: False)
    return J.check_place(inner, ctx)


def test_tipped_and_righted_again_is_a_spill_in_both_steps(pc, monkeypatch):
    i = Inner(tilt=0.0)
    r = pick(i, ctx_of(i, tilts=(20.0, 98.0, 40.0, 3.0)))
    assert (r["code"], r["success"]) == ("SPILLS", False) and r["spill"]["before"] and r["spill"]["tilt_max_deg"] == 98.0 and r["spill"]["tilt_deg"] == 3.0
    i = Inner(tilt=0.0)
    ctx = ctx_of(i, tilts=(20.0, 98.0, 3.0))
    i.h = False
    r = place(i, ctx, monkeypatch)
    assert (r["code"], r["success"], r["progress"]) == ("SPILLS", False, 0.66)


def test_under_its_limit_all_the_way_is_as_before(pc, monkeypatch):
    i = Inner(tilt=0.0)
    ctx = ctx_of(i, tilts=(20.0, 70.0, 77.0, 3.0))                      # this vessel runs out from 79 deg on
    assert pick(i, ctx)["code"] == "OK"
    i.h = False
    assert place(i, ctx, monkeypatch)["code"] == "OK"


def test_one_that_lies_at_the_start_counts_from_when_it_is_first_under_its_limit(pc):
    i = Inner(tilt=90.0)
    ctx = ctx_of(i, tilts=(95.0, 90.0))
    assert pick(i, ctx)["code"] == "SPILLS" and not pick(i, ctx)["spill"]["before"]     # held lying: as at the end pose
    i.tilt = 10.0; ctx["spill_watch"].sample()
    assert pick(i, ctx)["code"] == "OK"                                                # set upright: the step can be done
    i.tilt = 95.0; ctx["spill_watch"].sample(); i.tilt = 10.0; ctx["spill_watch"].sample()
    assert pick(i, ctx)["code"] == "SPILLS"


@pytest.mark.parametrize("plan, kw", [({}, {}), (dict(LIQ, holds=dict(LIQ["holds"], ml=0.0)), {}), (dict(LIQ, holds=dict(LIQ["holds"], ml=0.05)), {}), (LIQ, {"cap": True})])
def test_nothing_to_run_out_no_watch(pc, plan, kw):
    i = Inner(tilt=0.0, **kw)
    ctx = ctx_of(i, plan, tilts=(98.0, 0.0))
    assert ctx["spill_watch"] is None and pick(i, ctx)["code"] == "OK"


def test_the_place_that_cannot_be_done_any_more_earns_no_last_part(pc, monkeypatch):
    from rua.skills import _reward as RW
    from rua.skills.place import reward as R
    for full, most in ((0.9, 0.6), (0.3, 0.3)):
        monkeypatch.setattr(R, "way_there", lambda *a, _p=full: {"phi": _p, "stage": "release", "terms": {}})
        monkeypatch.setattr(RW.CH, "scene_name", lambda i, c: c)
        i = Inner(tilt=0.0)
        ctx = ctx_of(i, tilts=(98.0, 0.0))
        o = R.phi(i, dict(ctx, readout={"success": False}, mem={}, hands=[]))
        assert o["stage"] == "spills" and 0.5 * most <= o["phi"] <= 0.55 * most and o["terms"]["runs_out_ml"] > 9.0       # nearly all of it is out: about half
        i = Inner(tilt=0.0)
        assert R.phi(i, dict(ctx_of(i, tilts=(20.0, 0.0)), readout={"success": False}, mem={}, hands=[]))["phi"] == full


def test_place_tells_the_rule_it_is_judged_by():
    from rua.skills.place import PACK
    import json, os, subprocess, sys
    code = ("import json; from rua.skills.place import PACK; from rua.host2 import manual as M; from rua.xh import facts as XF; "
            "print(json.dumps([PACK.codes, XF.check_text('place'), M.success_short('place', 'unitree_g1d_dex3'), M.success_short('pick', 'unitree_g1d_dex3')]))")
    def told(**kw):
        env = {k: v for k, v in os.environ.items() if k not in ("HOST2_PICK_SPILL", "HOST2_HELD_STEADY", "HOST2_HELD_STEADY_ALL", "HOST2_HELD_ALONE")}
        return json.loads(subprocess.run([sys.executable, "-B", "-c", code], env=dict(env, PYTHONPATH=str(RUA.parent), **kw), capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1])
    alone = told(HOST2_HELD_STEADY="1", HOST2_HELD_ALONE="1")
    off, on, steady = told(), told(HOST2_PICK_SPILL="1"), told(HOST2_HELD_STEADY="1")
    assert "SPILLS" not in off[0] and all("SPILLS" not in t and "last 0.5 s" not in t for t in off[1:])
    assert "SPILLS" in on[0] and all("SPILLS" in t and "0.1 mL" in t and "{" not in t for t in on[1:])
    assert steady[0] == off[0] and all("greater part of the last 0.5 s no hand grips it" in t for t in steady[1:3])
    from rua.skills import _in_hand as IH
    from rua.isaac import checks as CH
    assert "its lowest point is 5 mm or more above where it stood" in steady[3] and "'holding' in the state" not in steady[3] and IH.LEFT_MM == CH.KNOCK_MOVE_MM
    assert "SPILLS" not in PACK.codes
    assert told(HOST2_HELD_ALONE="1") == off and alone[:3] == steady[:3]                       # nothing without the first setting; the pick only
    assert "is all that touches it" in alone[3] and "0.05 N" in alone[3] and "does not matter" not in alone[3] and "{" not in alone[3] and "does not matter" in steady[3]


# ---------------------------------------------------------------- in the hand
class Body:
    """A thing of `kg` in the air or on something: what the hand reads now."""

    def __init__(self):
        self.grip, self.share, self.push = "t", 1.0, (0.0, 0.0, 0.0)

    def hands(self, bs):
        return ("left", "right")

    def gripped(self, bs, h):
        return self.grip if h == "right" else None

    def bears(self, bs, h, n):
        return self.gripped(bs, h) == n and self.share > 0.5

    def pushed_by_else(self, bs, n):
        return self.push


def hold(rows, held=True, monkeypatch=None, had=False, under=None):
    """(the judge's context, the scene) after rows of (seconds, gripped, share of its weight the hand carries[, mm up: 50 when carried]), 0.02 s a sample; held: what the one
    reading of held() says at the end.  The step begins with the thing on its place and no hand on it (had: in the hand)."""
    from rua.skills import _in_hand as IH
    from rua.isaac import checks as CH
    monkeypatch.setattr(IH, "STEADY", True)
    monkeypatch.setattr(IH, "ALL", True)
    monkeypatch.setattr(CH, "_local_corners", lambda i, n: [(0.0, 0.0, 0.0)])
    monkeypatch.setattr(CH, "support_under", lambda i, n, p, low: (1.0 if under is None else under, "/bench"))
    ad, i = Body(), Inner(tilt=0.0, held=held)
    i.where = lambda n: ({"robot": "gripper"}, "in the robot gripper", {}) if i.held(n) else ({"place": "bench"}, "bench", {})
    s = types.SimpleNamespace(ad=ad, bs=None, inner=i, sim_s=0.0)
    off = [0.0]
    i.pose = lambda n: ([0.0, 0.0, 1.0 + 1e-3 * off[0]], [0.0, 0.0, 0.0, 1.0])
    ad.grip, ad.share = ("t" if had else None), 1.0
    w = IH.watch(s, "t")
    for sec, g, share, *mm in rows:
        ad.grip, ad.share = ("t" if g else None), share
        off[0] = mm[0] if mm else 50.0 if share > 0.5 else off[0]
        for _ in range(round(sec / 0.02)):
            s.sim_s += 0.02
            w.sample()
    return {"container": "t", "plan": {"to": TO}, "hold_watch": w}, i


@pytest.mark.parametrize("rows, one, want", [
    ([(1.0, True, 1.0)], True, "OK"),
    ([(1.0, True, 1.0)], False, "OK"),                                    # in the air, leaning on a wire at this reading (run2: slot13 n 115, slot14 n 127)
    ([(1.0, True, 1.0), (0.04, False, 1.0)], False, "OK"),                # the grip read empty for one look
    ([(1.0, True, 1.0, 0.0)], True, "PICK_FAILED"),                       # the fingers take its whole weight, and it still stands (22 done picks of run2: 0 to 4 mm up)
    ([(1.0, True, 1.0, 5.5)], True, "OK"),
    ([(1.0, True, 0.0)], True, "PICK_FAILED"),                            # gripped where it stands, lighter than 0.3 N: "held" by the one reading
    ([(1.0, True, 0.0), (0.04, True, 0.9)], True, "PICK_FAILED"),         # ... and unloaded for a moment
    ([(1.0, True, 1.0), (0.4, False, 1.0)], False, "PICK_FAILED"),        # it slipped out
])
def test_a_pick_is_judged_by_the_greater_part_of_the_last_half_second(rows, one, want, monkeypatch):
    ctx, i = hold(rows, one, monkeypatch)
    r = pick(i, ctx)
    assert r["code"] == want and (r["where"] == {"robot": "gripper"}) == (want == "OK")
    if one != (want == "OK"):                                              # without the setting: the one reading decides
        assert pick(i, {k: v for k, v in ctx.items() if k != "hold_watch"})["code"] == ("OK" if one else "PICK_FAILED")
    assert i.held("t") == one                                              # the scene's own answer is left as it was


def test_lowered_from_a_shelf_it_is_in_the_hand_when_there_is_air_under_it(monkeypatch):
    for under, want in ((0.70, "OK"), (0.898, "PICK_FAILED")):                                    # 10 cm lower than it stood: 20 cm of air, or 2 mm over the bench
        ctx, i = hold([(1.0, True, 1.0, -100.0)], True, monkeypatch, under=under)
        assert pick(i, ctx)["code"] == want


def test_what_hangs_in_a_port_with_air_under_it_must_leave_it_too(monkeypatch):
    for mm, want in ((0.0, "PICK_FAILED"), (-3.0, "PICK_FAILED"), (-6.0, "OK"), (6.0, "OK")):     # the Autosorb's tube (run2: slot18 n 330): the fingers have its weight, it has not moved
        ctx, i = hold([(1.0, True, 1.0, mm)], True, monkeypatch, under=0.3)
        assert pick(i, ctx)["code"] == want


@pytest.mark.parametrize("rows, one, want", [
    ([(1.0, False, 0.0)], False, "OK"),
    ([(1.0, False, 0.0), (0.04, True, 0.0)], True, "OK"),                 # an open hand round it touches it for one look
    ([(1.0, True, 0.0)], True, "STILL_HELD"), ([(1.0, True, 0.0)], False, "STILL_HELD"),
    ([(1.0, True, 1.0)], False, "STILL_HELD"),
])
def test_a_place_too(rows, one, want, monkeypatch):
    ctx, i = hold(rows, one, monkeypatch, had=True)
    assert place(i, ctx, monkeypatch)["code"] == want


def test_live_and_at_done_are_the_same_reading_when_nothing_moves(monkeypatch):
    for rows, one in (([(1.0, True, 1.0)], True), ([(1.0, True, 0.0)], True), ([(0.6, True, 1.0), (0.1, True, 0.0)], False)):
        ctx, i = hold(rows, one, monkeypatch)
        live = pick(i, ctx)["code"]
        i.h = not one                                                     # the one reading flickers
        assert pick(i, ctx)["code"] == live


def test_a_tool_or_a_thing_in_tweezers_keeps_its_own_rule(monkeypatch):
    from rua.skills import _in_hand as IH
    monkeypatch.setattr(IH, "STEADY", True)
    monkeypatch.setattr(IH, "ALL", True)
    from rua.isaac import checks as CH
    monkeypatch.setattr(CH, "_local_corners", lambda i, n: None)
    s, inner = dict(ad=Body(), bs=None, sim_s=0.0), lambda *tools: types.SimpleNamespace(tool_list=list(tools), pose=lambda n: ([0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]))
    assert IH.watch(types.SimpleNamespace(inner=inner("t"), **s), "t") is None
    assert IH.watch(types.SimpleNamespace(inner=inner(), boat=object(), **s), "t") is None
    assert IH.watch(types.SimpleNamespace(inner=inner(), **s), "t") is not None
    monkeypatch.setattr(IH, "ALL", False)                                   # HOST2_HELD_STEADY alone: pick and place, not the other four
    assert [c for c in ("pick", "place", "swirl", "pour", "uncap", "recap") if IH.watch(types.SimpleNamespace(inner=inner(), **s), "t", cls=c) is not None] == ["pick", "place"]
    monkeypatch.setattr(IH, "STEADY", False)
    assert IH.watch(types.SimpleNamespace(inner=inner(), **s), "t") is None


def test_the_share_of_the_weight_a_hand_carries():
    from rua.bodies.unitree_g1d_dex3.session import Session as G1
    from rua.bodies.unitree_h2plus.session import Session as H2
    for up, share in ((0.0, 1.0), (0.0196, 0.9), (0.1962, 0.0), (0.3, None)):          # a tube of 20 g
        a = types.SimpleNamespace(obj_mass={"t": 0.018, "t_cap": 0.002}, obj_names=["t", "t_cap"], rv_obj=None, _parts=lambda n: [0, 1], _outside=lambda n, m, o: np.array([2.0, 0.0, up]), f_mat=None, f_obj=None)
        kg = lambda m: (types.SimpleNamespace(root_view=types.SimpleNamespace(get_masses=lambda: np.array([[m]]))), "/World/x")      # as the physics has it now, the cap with it
        b = types.SimpleNamespace(objects={"t": kg(0.018), "t_cap": kg(0.002)}, onames=["t", "t_cap"], _piece=lambda n: (n,), _others_on=lambda n: np.array([1.0, 0.0, up / 2]))
        for x in (G1.lifted_share(a, "t"), H2.lifted_share(b, "t")):                    # pushed on from the side with 2 N: no matter
            assert x == pytest.approx(share, abs=1e-3) if share is not None else x < 0.0
    a = types.SimpleNamespace(obj_mass={"t": 20.0, "t_cap": 0.002}, obj_names=["t", "t_cap"], _rperm=[1, 0], rv_obj=types.SimpleNamespace(get_masses=lambda: np.array([[0.002], [0.018]])),
                              _parts=lambda n: [0, 1], _outside=lambda n, m, o: np.array([0.0, 0.0, 0.1962]), f_mat=None, f_obj=None)
    assert G1.lifted_share(a, "t") == pytest.approx(0.0, abs=1e-3)                      # a clamp had it a thousand times heavier when the step began: the mass of now counts


def test_the_body_loop_samples_both():
    src = (RUA / "host2/session.py").read_text()
    i = src.index("for w in (self.watch, ")
    assert 'getattr(self, "spill_watch", None), getattr(self, "hold_watch", None)' in src[i:i + 600]
    for c in ("pick", "place"):
        s = (RUA / f"skills/{c}/scene.py").read_text()
        assert 'sess.spill_watch = ctx["spill_watch"]' in s and s.index("sess.boat = ") < s.index("sess.hold_watch = ")


# ---------------------------------------------------------------- the same reading in swirl, pour, uncap and recap
def both(rows, monkeypatch, **k):
    """hold() for a step of one container: (HoldWatch, scene)."""
    ctx, i = hold(rows, k.pop("one", True), monkeypatch, **k)
    return ctx["hold_watch"], i


@pytest.mark.parametrize("rows, had, want", [
    ([(1.0, True, 1.0)], True, "OK"),
    ([(1.0, True, 0.0)], True, "DROPPED"),                                # set down and only squeezed
    ([(1.0, False, 0.0)], True, "DROPPED"),
    ([(1.0, True, 1.0, 0.0)], False, "NOT_SWIRLED"),                       # fetched: pushed round on the table with its weight off it: no swirl in the hand
])
def test_a_swirl_counts_what_the_hand_carries(rows, had, want, monkeypatch):
    from rua.skills.swirl import judge as J
    for one in (True, False):                                             # whatever the one reading says at the end
        h, i = both([(1.0, True, 1.0)] if had else rows, monkeypatch, had=had, one=one)
        w = J.SwirlWatch(i, "t", had, rest_xy=(0.0, 0.0)); w.hold = h
        at, i.pose = i.pose, lambda n: ([0.03 * np.cos(t), 0.03 * np.sin(t), 1.0], [0.0, 0.0, 0.0, 1.0])
        for t in np.arange(0.0, 2.2 * 2 * np.pi, 0.1):
            w.sample()
        i.pose = at
        if had:
            for sec, g, share, *_ in rows:
                i_ad = h.sess.ad; i_ad.grip, i_ad.share = ("t" if g else None), share
                for _ in range(round(sec / 0.02)):
                    h.sess.sim_s += 0.02; h.sample()
        assert w.readout({})["code"] == want
        w.hold = None
        assert w.readout({})["held"] == one


def test_a_swirl_back_on_its_place_and_still_squeezed(monkeypatch):
    from rua.skills.swirl import judge as J
    for g, want in ((True, "STILL_HELD"), (False, "OK")):
        h, i = both([(1.0, g, 0.0)], monkeypatch, one=False)
        w = J.SwirlWatch(i, "t", False, rest_xy=(0.0, 0.0)); w.hold = h
        w.turn_deg = w.best_deg = w.best_round = 800.0; w.xs, w.ys = [0.0, 0.05], [0.0, 0.05]
        assert w.readout({})["code"] == want


@pytest.mark.parametrize("rows, held", [([(1.0, True, 1.0)], True), ([(1.0, True, 0.0)], False), ([(1.0, False, 0.0)], False)])
def test_a_pour_ends_with_the_source_carried(rows, held, monkeypatch, pc):
    from rua.skills.pour import judge as J
    for one in (True, False):
        h, i = both(rows, monkeypatch, had=True, one=one)
        i.scene = types.SimpleNamespace(assets={"t": None, "u": None})
        from matterix_tasks.chemlab_embodied import pour_check as PC
        monkeypatch.setattr(PC, "profile", lambda a: None); monkeypatch.setattr(PC, "opening", lambda a: None, raising=False)
        import sys
        monkeypatch.setattr(sys.modules["matterix_tasks.chemlab_embodied"], "crosswalk", types.SimpleNamespace(asset_spec=lambda a: {}), raising=False)
        w = J.PourWatch(i, "t", "u"); ctx = {"container": "t", "hold_watch": h}
        assert w.readout(ctx)["still_held"] == held and w.readout({"container": "t"})["still_held"] == one


def cap_case(monkeypatch, cap, own, cls="uncap", near=False):
    """The judge of an uncap / recap after a last second with (gripped, share) for the cap and for the container; near: the older line of the two-finger gripper says 'in the hand'."""
    from rua.isaac import observe as OB
    from rua.skills import _in_hand as IH
    from rua.skills.recap import judge as RJ
    from rua.skills.uncap import judge as UJ
    ctx, i = hold([(0.02, False, 0.0)], False, monkeypatch)
    ad, s = Body(), ctx["hold_watch"].sess
    s.ad = ad
    ad.gripped = lambda bs, h: {"left": "t_cap" if cap[0] else None, "right": "t" if own[0] else None}[h]
    ad.bears = lambda bs, h, n: ad.gripped(bs, h) == n and {"t": own, "t_cap": cap}[n][1] > 0.5
    c = {"container": "t", "where0": {"place": "bench"}, "tcp_world": [0.0, 0.0, 1.0] if near else [9.0, 9.0, 9.0], "hold_watch": IH.watch(s, "t", ("t",) if cls == "uncap" else None),
         "cap_watch": IH.watch(s, "t_cap", ("t_cap",))}
    ws = IH.Watches((c["hold_watch"], c["cap_watch"]))
    for _ in range(50):
        s.sim_s += 0.02; ws.sample()
    J = UJ if cls == "uncap" else RJ
    monkeypatch.setattr(OB, "finger_width", lambda inner: 0.01)
    monkeypatch.setattr(J, "scene_name", lambda inner, cid: cid); monkeypatch.setattr(J, "turned_here", lambda *a: True)
    monkeypatch.setattr(J, "_cap_state", lambda inner, n: {"cap_on": cls == "recap", "cap_body": "t_cap", "cap_xyz": [0.0, 0.0, 1.0], "cap_gripped": False, "cap_twist_deg": 0.0})
    monkeypatch.setattr(UJ, "cap_on_mouth", lambda inner, n: False)
    return J.check(i, c)["code"], J.check(i, {k: v for k, v in c.items() if not k.endswith("_watch")})["code"]


@pytest.mark.parametrize("cap, own, near, want", [
    ((False, 0.0), (False, 0.0), False, ("OK", "OK")),
    ((True, 0.0), (False, 0.0), False, ("CAP_IN_HAND", "OK")),            # put down and still squeezed (the made-up scene says held() alone)
    ((True, 1.0), (False, 0.0), False, ("CAP_IN_HAND", "OK")),
    ((False, 0.0), (False, 0.0), True, ("OK", "CAP_IN_HAND")),            # a shut hand 5 cm beside a cap it does not touch
    ((False, 0.0), (True, 0.0), False, ("CONTAINER_MOVED", "OK")),
])
def test_an_uncap_ends_with_cap_and_container_out_of_the_hands(cap, own, near, want, monkeypatch):
    assert cap_case(monkeypatch, cap, own, near=near) == want


@pytest.mark.parametrize("cap, own, want", [((False, 0.0), (False, 0.0), "OK"), ((True, 0.0), (False, 0.0), "STILL_HELD"), ((False, 0.0), (True, 0.0), "STILL_HELD")])
def test_a_recap_too(cap, own, want, monkeypatch):
    assert cap_case(monkeypatch, cap, own, cls="recap")[0] == want


def test_the_four_tell_what_in_the_hand_is():
    import json, os, subprocess, sys
    code = ("import json; from rua.host2 import manual as M; from rua.xh import facts as XF; "
            "print(json.dumps({c: [XF.check_text(c), M.success_short(c, 'unitree_g1d_dex3')] for c in ('swirl', 'pour', 'uncap', 'recap', 'press')}))")
    def told(**kw):
        env = {k: v for k, v in os.environ.items() if k not in ("HOST2_PICK_SPILL", "HOST2_HELD_STEADY", "HOST2_HELD_STEADY_ALL")}
        return json.loads(subprocess.run([sys.executable, "-B", "-c", code], env=dict(env, PYTHONPATH=str(RUA.parent), **kw), capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1])
    off, on = told(), told(HOST2_HELD_STEADY="1", HOST2_HELD_STEADY_ALL="1")
    assert told(HOST2_HELD_STEADY="1") == off == told(HOST2_HELD_STEADY_ALL="1")             # pick and place alone; and nothing without the first setting
    assert on["press"] == off["press"] and not any("greater part" in t for c in off for t in off[c])
    for c in ("swirl", "pour", "uncap", "recap"):
        for t in on[c]:
            assert "{" not in t and ("no hand grips it" in t) == (c != "pour") and ("more than half of its weight" in t) == (c in ("swirl", "pour")), (c, t)
            assert "50 mm" not in t and "35 mm" not in t
    assert "35 mm" in off["uncap"][1]


def test_each_of_the_four_steps_opens_its_watch():
    for c in ("swirl", "pour", "uncap"):
        s = (RUA / f"skills/{c}/scene.py").read_text()
        assert "sess.hold_watch" in s and "_in_hand.watch(sess, " in s
    assert "from ..uncap.scene import _begin" in (RUA / "skills/recap/scene.py").read_text()


# ---------------------------------------------------------------- strokes out and back are no swirl (RUA_SWIRL_STROKES)
def strokes(deg, n=24, r=0.03):
    p = [(0.0, 0.0)]
    for k in range(n):
        p += [(r * np.cos(np.radians(deg * k)), r * np.sin(np.radians(deg * k))), (0.0, 0.0)]
    return p


def rounds(path, monkeypatch, on, step=0.0033):
    from rua.skills.swirl import judge as J
    monkeypatch.setattr(J, "COUNT", True); monkeypatch.setattr(J, "STROKES", on); monkeypatch.setattr(J.SwirlWatch, "STEP_MIN_MM", 1.0)
    i = types.SimpleNamespace(held=lambda n: True, tilt_deg=lambda q: 0.0)
    i.pose = lambda n: ([*i.at, 1.0], [0.0, 0.0, 0.0, 1.0])
    i.at = path[0]; w = J.SwirlWatch(i, "t", True); w.sample()
    for a, b in zip(path, path[1:]):
        n = max(1, int(np.hypot(b[0] - a[0], b[1] - a[1]) / step))
        for k in range(1, n + 1):
            i.at = (a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n); w.sample()
    return w.readout({})["revolutions"]


def test_strokes_out_and_back_make_no_turns_and_a_circle_does(monkeypatch):
    for deg in (60, -61, 90, 119, -119, 45):
        assert rounds(strokes(deg), monkeypatch, True) < 0.5, deg
    assert rounds(strokes(60), monkeypatch, False) > 2.0                  # as it was
    ring = [(0.02 * np.cos(np.radians(t)), 0.02 * np.sin(np.radians(t))) for t in range(0, 2 * 360 + 20, 12)]
    assert rounds(ring, monkeypatch, True) == rounds(ring, monkeypatch, False) >= 2.0
    back = ring[:40] + [ring[36]] + ring[40:]                             # one step back in it
    a, b = rounds(back, monkeypatch, True), rounds(back, monkeypatch, False)
    assert a >= 2.0 and b >= 2.0
    rng = np.random.default_rng(5)
    for _ in range(40):                                                   # never more than without it, whatever the path
        p = [tuple(x) for x in rng.uniform(-0.05, 0.05, (25, 2))]
        assert rounds(p, monkeypatch, True) <= rounds(p, monkeypatch, False)


def test_a_wide_carry_is_worth_nothing_before_it_turns(monkeypatch):
    from rua.skills import _reward as RW
    from rua.skills.swirl import judge as J, reward as R
    monkeypatch.setattr(RW, "reach", lambda *a: (1.0, 0.0)); monkeypatch.setattr(RW, "item_dist", lambda *a: None)
    w = types.SimpleNamespace(n="t", REVS_MIN=2.0, SPAN_MIN_MM=10.0, TILT_MAX_DEG=20.0)
    f = lambda turns: R.phi(None, {"swirl_watch": w, "readout": {"held": True, "held_at_start": False, "revolutions": turns, "span_mm": 60.0}})["phi"]
    for on, lo in ((False, 0.355), (True, 0.3)):
        monkeypatch.setattr(J, "STROKES", on)
        assert f(0.0) == pytest.approx(lo) and f(1.0) == pytest.approx(0.6025) and f(0.1) > f(0.0)


# ---------------------------------------------------------------- a pour's solids
def test_the_solids_of_a_pours_source_are_counted_once(monkeypatch):
    from rua.skills import _spill as SP
    plan = {"src_liquid_ml_before": 0.1555, "src_fill_ml_before": 0.3109, "src_liquid_ml_once": 0.0, "src_fill_ml_once": 0.2978, "src_solid_g_before": 0.5193}
    a, b = dict(plan), {"src_liquid_ml_before": 2.0}
    monkeypatch.setattr(SP, "ON", False); SP.fill_once(a)
    assert a == plan
    monkeypatch.setattr(SP, "ON", True); SP.fill_once(a); SP.fill_once(b)
    assert (a["src_liquid_ml_before"], a["src_fill_ml_before"]) == (0.0, 0.2978) and b == {"src_liquid_ml_before": 2.0}
    src = (RUA / "skills/pour/scene.py").read_text()
    assert src.index("_spill.fill_once(plan)") < src.index("PC.fill_ml(")


# ---------------------------------------------------------------- nothing but the hand touches it (HOST2_HELD_ALONE)
def leaned(pushes, monkeypatch, alone=True, cls="pick"):
    """A thing 50 mm up in the hand that something else pushes on: rows of (seconds, N sideways)."""
    from rua.skills import _in_hand as IH
    monkeypatch.setattr(IH, "ALONE", alone)
    ctx, i = hold([(1.0, True, 1.0)], True, monkeypatch)
    w = IH.watch(ctx["hold_watch"].sess, "t", cls=cls)
    w.low0, w.at0, w.had = ctx["hold_watch"].low0, ctx["hold_watch"].at0, cls == "place"        # it stood on its place when the step began
    for sec, n in pushes:
        w.sess.ad.push = (n, 0.0, 0.0)
        for _ in range(round(sec / 0.02)):
            w.sess.sim_s += 0.02
            w.sample()
    return dict(ctx, hold_watch=w), i


@pytest.mark.parametrize("pushes, want", [
    ([(1.0, 0.0)], "OK"), ([(1.0, 0.02)], "OK"),
    ([(1.0, 0.32)], "PICK_FAILED"), ([(1.0, 0.06)], "PICK_FAILED"),                             # the wire of its rack (icp k 109, slot12: 0.30 to 0.35 N)
    ([(1.0, 0.32), (0.4, 0.0)], "OK"), ([(1.0, 0.0), (0.04, 0.32)], "OK"),                      # lifted clear of it; brushed for one look
    ([(1.0, 0.32), (0.1, 0.0)], "PICK_FAILED"),
])
def test_a_thing_that_leans_on_something_is_not_in_the_hand_yet(pushes, want, monkeypatch):
    ctx, i = leaned(pushes, monkeypatch)
    assert pick(i, ctx)["code"] == want
    ctx, i = leaned(pushes, monkeypatch, alone=False)                                           # the setting off: what it touches from the side does not matter
    assert pick(i, ctx)["code"] == "OK" and ctx["hold_watch"].touched() is False


def test_only_the_pick_asks_it(monkeypatch):
    assert [c for c in ("pick", "place", "swirl", "pour", "uncap", "recap") if leaned([(1.0, 0.3)], monkeypatch, cls=c)[0]["hold_watch"].alone] == ["pick"]
    ctx, i = leaned([(1.0, 0.3)], monkeypatch, cls="place")
    assert place(i, ctx, monkeypatch)["code"] == "STILL_HELD"                                   # a place is stricter, never easier: what the hand has is in the hand


@pytest.mark.parametrize("names, push, said", [
    (["rack_falcon"], 0.32, "50 mm above where it stood; still touches: rack_falcon (0.32 N)"), ([], 0.32, "still touches: something beside the hand (0.32 N)"),
    (["a", "b"], 0.32, "still touches: a or b (0.32 N)"), (["a"], 0.0, "50 mm above where it stood"),      # free now, not yet for the greater part of the 0.5 s
])
def test_the_line_names_what_still_touches_it(names, push, said, monkeypatch):
    from rua.skills import _facts as F
    from rua.skills import _in_hand as IH
    from rua.skills import _now as N
    ctx, i = leaned([(1.0, 0.32)], monkeypatch)
    ctx["hold_watch"].sess.ad.push = (0.0, -push, 0.0)
    monkeypatch.setattr(IH, "beside", lambda s, n, f: names)
    monkeypatch.setattr(F, "item", lambda s, c: {"n": "t", "base": [0.0, 0.0, 1.05], "tilt": 0.0, "held": False, "where": None, "cap": None})
    monkeypatch.setattr(F, "at", lambda s, p: [float(c) for c in p])
    monkeypatch.setattr(F, "hand_of", lambda s, it: "right")
    line = N._stands(N._thing(types.SimpleNamespace(inner=i, ctx=ctx, reward_mem={("now0", "t"): [0.0, 0.0, 1.0]}), "t"))
    assert line.startswith("gripped by the right hand, not in it as this step counts it (last 0.5 s), ") and line.endswith(said)


def test_both_bodies_say_what_else_pushes():
    import numpy as np
    from rua.host2 import bodies as B
    g = types.SimpleNamespace(f_mat="M", f_obj="O", _outside=lambda o, m, f: np.array([0.1, 0.0, 0.2]) if (o, m, f) == ("t", "M", "O") else None)
    h = types.SimpleNamespace(_piece=lambda o: (o, o + "_cap"), _others_on=lambda o: np.array([0.1, 0.0, 0.0]) if o == "t" else np.array([0.0, 0.0, 0.2]))
    got = [np.asarray(c.pushed_by_else(None, s, "t")).tolist() for c in vars(B).values() if isinstance(c, type) and "pushed_by_else" in vars(c) for s in ([g] if "bears" in vars(c) and "ses.gripped(hand)" in __import__("inspect").getsource(c.bears) else [h])]
    assert got == [[0.1, 0.0, 0.2]] * 2


# ---------------------------------------------------------------- the state's line says what the judge would
@pytest.mark.parametrize("row, had, said", [
    ((1.0, True, 1.0, 0.0), False, "gripped by the right hand, not in it as this step counts it (last 0.5 s), 0 mm above where it stood"),
    ((1.0, True, 1.0, 50.0), False, "in the right hand, 50 mm above where it stood"),
    ((1.0, True, 0.0, 0.0), True, "in the right hand, 0 mm above where it stood"),              # a place: it was in the hand when the step began, and out of it is what counts there
])
def test_the_line_of_a_thing_that_is_only_gripped(row, had, said, monkeypatch):
    from rua.skills import _facts as F
    from rua.skills import _now as N
    ctx, i = hold([row], True, monkeypatch, had=had)
    monkeypatch.setattr(F, "item", lambda s, c: {"n": "t", "base": [0.0, 0.0, 1.0 + 1e-3 * row[3]], "tilt": 0.0, "held": True, "where": None, "cap": None})
    monkeypatch.setattr(F, "at", lambda s, p: [float(c) for c in p])
    monkeypatch.setattr(F, "hand_of", lambda s, it: "right")
    s = types.SimpleNamespace(inner=i, ctx=ctx, reward_mem={("now0", "t"): [0.0, 0.0, 1.0]})
    d = N._thing(s, "t")
    assert N._stands(d) == said and d.get("only_gripped", False) == (row[3] < 5.0 and not had)
    del ctx["hold_watch"]                                                                     # the setting off: the line as before
    assert N._stands(N._thing(s, "t")).startswith("in the right hand, ")
