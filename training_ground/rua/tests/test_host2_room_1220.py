"""Room scene (rua/host2/room/): the setting, the room's tables, aisle paths, the body-level station table, the placement
transforms and the walk, offline (no simulator).  The room files are read, never written."""
from __future__ import annotations

import math
import types

import numpy as np
import pytest

from rua.host2 import room as R
from rua.host2.room import nav as N
from rua.host2.room import place as P
from rua.host2.room import route as RT
from rua.host2.room import tables as T
from rua.tests import needs

GC_ESTER_STATIONS = ("pads_fume_hood", "esco_efa5uduvw", "radleys_mya4", "pads_storage", "flammables_cabinet", "acids_cabinet",
                     "fridge_4c", "gas_cabinet_flammable", "agilent_gc8890b", "ws_gc", "ws_rotavap", "pads_analysis")


class ThirdBody:
    """A made-up body: frame 0.3 m behind its front, standoff 0.1 m, Spec range (0, 1)."""
    v_default = 0.1
    spec = types.SimpleNamespace(base_v_range_m=(0.0, 1.0))
    name = "third"

    def frame_from_front(self, ox, oy, u, v, yaw=0.0, direction=(0.0, -1.0)):
        f = (math.cos(yaw), math.sin(yaw))
        return ox + u * direction[0] - (v + 0.3) * f[0], oy + u * direction[1] - (v + 0.3) * f[1]


@pytest.fixture(scope="module")
def room():
    needs.lab()
    return T.load("lab1")


@pytest.fixture(scope="module")
def occ(room):
    return N.Occupancy(room)


def test_setting(monkeypatch):
    monkeypatch.delenv(R.SETTING, raising=False)
    assert R.active() is None and R.setting() == "lab"
    monkeypatch.setenv(R.SETTING, "lab")
    assert R.active() is None
    monkeypatch.setenv(R.SETTING, "room:lab1")
    assert R.active()["lab"] == "lab1"
    monkeypatch.setenv(R.SETTING, "room:nowhere")
    with pytest.raises(ValueError):
        R.active()


def test_room_names(room):
    assert room.unit_of_instrument("agilent_gc8890b") == "agilent_gc8890b_01"
    assert room.unit_of_instrument("esco_efa5uduvw") == "esco_efa5uduvw_01"
    assert room.unit_of_place("flammables_cabinet") == "asecos_q90_195_120_01"
    assert room.unit_of_place("fridge_4c") == "liebherr_lkv3910_01"
    assert room.zone_station("fume_hood") == "pads_fume_hood"
    for rid in ("isoamyl_alcohol_250ml", "acetic_acid_100ml", "gc_cal_isoamyl_acetate"):
        assert (room.record(rid) or {}).get("unit"), rid
    yaw, unit = room.facing_yaw("radleys_mya4")
    assert unit == "esco_efa5uduvw_01" and abs(yaw) < 1e-6            # a unit in a hood is worked from the hood


def test_occupancy_and_station_lines(room, occ):
    assert occ.occ.shape == (560, 600)
    tab = N.stations_for_body(room, occ, ThirdBody(), 0.30)
    for s in GC_ESTER_STATIONS:
        e = tab[s]
        assert e is not None and e["approach_xy"] is not None, s
        assert occ.clearance(e["approach_xy"]) >= 0.30
        f = (math.cos(e["facing_yaw"]), math.sin(e["facing_yaw"]))
        assert abs(f[0] * e["direction_xy"][0] + f[1] * e["direction_xy"][1]) < 1e-6      # u axis across the facing
        # the line is the first occupied cell ahead of the standing cell
        assert occ.occ[occ.cell((e["origin_xy"][0] + 0.5 * N.CELL * f[0], e["origin_xy"][1] + 0.5 * N.CELL * f[1]))]


def test_paths_through_the_aisles(room, occ):
    tab = N.stations_for_body(room, occ, ThirdBody(), 0.376)
    for a, b in (("flammables_cabinet", "pads_fume_hood"), ("fridge_4c", "agilent_gc8890b"), ("gas_cabinet_flammable", "acids_cabinet")):
        p = occ.path(tab[a]["approach_xy"], tab[b]["approach_xy"], 0.376)
        assert p["ok"], (a, b, p)
        pts = p["points"]
        for i in range(1, len(pts) - 2):                                 # every pulled inner segment stays where the body fits
            assert occ.segment_free(pts[i], pts[i + 1], 0.376 - 1e-6)
        assert p["length_m"] >= math.dist(pts[0], pts[-1]) - 1e-6


def test_transforms():
    t = P.T.between(((1.0, 2.0, 0.0), (0, 0, 0, 1)), ((5.0, 5.0, 1.0), (0, 0, math.sin(math.pi / 4), math.cos(math.pi / 4))))
    assert np.allclose(t.p((1, 2, 0)), (5, 5, 1)) and np.allclose(t.p((2, 2, 0)), (5, 6, 1)) and abs(math.degrees(t.yaw()) - 90) < 1e-6
    q = t.q((0, 0, 0, 1))
    assert np.allclose(P.q2R(q), t.R)
    tg = types.SimpleNamespace(rest_w=(2.0, 2.0, 0.9), yaw_w=0.0, item_rot_w=None, frame_offset_w=(1.0, 0.0, 0.0),
                               grasp={"tcp_w": (1.0, 2.0, 0.0), "pinch_w": (1.0, 0.0)})
    P.move_target(tg, t)
    assert np.allclose(tg.rest_w, (5, 6, 1.9)) and abs(tg.yaw_w - math.pi / 2) < 1e-9
    assert np.allclose(tg.frame_offset_w, (0, 1, 0)) and np.allclose(tg.grasp["tcp_w"], (5, 5, 1)) and np.allclose(tg.grasp["pinch_w"], (0, 1))
    P.move_target(tg, t)                                                  # moved once only
    assert np.allclose(tg.rest_w, (5, 6, 1.9))


class FakeSes:
    def __init__(self, xy, yaw=0.0):
        self.xy, self.yaw, self.station, self.stations, self.calls = list(xy), yaw, None, {}, []


class WalkBody(ThirdBody):
    def base_xy_yaw(self, ses):
        return ses.xy[0], ses.xy[1], ses.yaw


def _fake_act(fail_at=None):
    def act(ses, a):
        st = ses.stations[a["station"]]
        ses.calls.append(a["station"])
        if fail_at is not None and len(ses.calls) - 1 == fail_at:
            return {"outcome": {"status": "stopped", "reason": "contact", "steps": 5}}
        x, y = WalkBody().frame_from_front(st["origin_xy"][0], st["origin_xy"][1], a["u_m"], a["v_m"], st["facing_yaw"], st["direction_xy"])
        ses.xy, ses.yaw, ses.station = [x, y], st["facing_yaw"], a["station"]
        return {"outcome": {"status": "reached", "steps": 10, "station": a["station"]}}
    return act


def test_walk_follows_the_path(room, occ):
    ad = WalkBody()
    tab = N.stations_for_body(room, occ, ad, 0.376)
    tab = {k: v for k, v in tab.items() if v is not None}
    ses = FakeSes(tab["flammables_cabinet"]["approach_xy"])
    ses.stations = dict(tab)
    n0 = len(ses.stations)
    r = RT.walk(ad, ses, {"control": "base", "station": "pads_fume_hood", "u_m": 0.0, "v_m": 0.1}, occ=occ, radius=0.376, table=tab,
                to_room=lambda xy: xy, act=_fake_act())
    o = r["outcome"]
    assert o["status"] == "reached" and ses.station == "pads_fume_hood" and ses.calls[-1] == "pads_fume_hood"
    assert len(ses.calls) >= 3 and all(c.startswith(RT.VIA) for c in ses.calls[:-1])
    assert len(ses.stations) == n0                                         # the way-point lines are gone again
    assert o["route"]["path_m"] > 5.0 and len(o["route"]["legs"]) == len(ses.calls)
    want = ad.frame_from_front(*tab["pads_fume_hood"]["origin_xy"], 0.0, 0.1, tab["pads_fume_hood"]["facing_yaw"], tab["pads_fume_hood"]["direction_xy"])
    assert np.allclose(ses.xy, want)


def test_walk_stops_at_the_first_leg_that_does_not_reach(room, occ):
    ad = WalkBody()
    tab = {k: v for k, v in N.stations_for_body(room, occ, ad, 0.376).items() if v is not None}
    ses = FakeSes(tab["flammables_cabinet"]["approach_xy"])
    ses.stations = dict(tab)
    r = RT.walk(ad, ses, {"control": "base", "station": "pads_fume_hood", "u_m": 0.0, "v_m": 0.1}, occ=occ, radius=0.376, table=tab,
                to_room=lambda xy: xy, act=_fake_act(fail_at=1))
    o = r["outcome"]
    assert o["status"] == "stopped" and o["reason"] == "contact" and o["station"] is None and o["route"]["stopped_at_leg"] == 1
    assert ses.station is None or not ses.station.startswith(RT.VIA)
    assert not any(k.startswith(RT.VIA) for k in ses.stations)


def test_room_code_names_no_robot():
    """The room code is a bridge too: no body name, URDF link / joint name or hand name of a body (test_host2_bridges_1219's words)."""
    import re

    from rua.tests.test_host2_bridges_1219 import _robot_words

    root, words = _robot_words()
    bad = []
    for f in sorted((root / "rua/host2/room").glob("*.py")):
        txt = f.read_text()
        for w in words:
            pat = re.escape(w) if w.startswith(('"', "'")) else r"(?<![A-Za-z0-9_])" + re.escape(w) + r"(?![A-Za-z0-9_])"
            if re.search(pat, txt):
                bad.append((f.name, w))
    assert bad == []


def test_port_session_gives_packs_their_fields():
    """The room port turns a lab-task verb into the index-step fields the skill packs read; the body is kept between verbs."""
    from rua.host2.room import port as PT

    made = []

    class Q:
        @staticmethod
        def submit(fn, *a, timeout=None):
            return fn(*a)

    class Sess:
        station = "pads_fume_hood"

        def _cleanup(self):
            pass

    def make(inner, row, d, bs, proxy, station, ga):
        made.append((row, station, ga))
        return Sess()

    sc = types.SimpleNamespace(ga_off=lambda inner: "ga2")
    p = PT.RoomPort(SR=None, IDX=None, Q=Q, swap_in=None, make_session=make, SC=sc, out_dir="/nonexistent")
    inner = types.SimpleNamespace(scene=types.SimpleNamespace(instruments={"agilent_gc8890b": 1}, containers={"waste_org_rotavap": "w"}))
    p.r, p.body = {"inner": inner}, ["bs", "proxy", "pads_storage", "ga1"]
    s = p.session({"verb_class": "base", "station": "esco_efa5uduvw", "args": []})
    assert made[-1][0]["args"] == ["esco_efa5uduvw"] and made[-1][1] == "pads_storage" and made[-1][2] == "ga1"
    s._cleanup()
    assert p.body[2] == "pads_fume_hood"
    p.session({"verb_class": "place", "item": "hs_vial_20ml_1", "target": "hood_pad:P1", "plan": {}})
    row, _st, ga = made[-1]
    assert row["container"] == "hs_vial_20ml_1" and row["plan"]["to"] == {"place": "hood_pad", "position": "P1"} and ga == "ga2"
    p.session({"verb_class": "place", "item": "vial_2ml_1", "target": "agilent_gc8890b:vial"})
    assert made[-1][0]["plan"]["to"] == {"instrument": "agilent_gc8890b", "slot": "vial"}
    p.session({"verb_class": "place", "item": "acetic_acid_100ml", "target": "acids_cabinet:A:S2-02"})
    assert made[-1][0]["plan"]["to"] == {"place": "acids_cabinet", "position": "A:S2-02"}
    p.session({"verb_class": "pour", "item": "vial_2ml_1", "target": "waste_org_rotavap"})
    assert made[-1][0]["plan"]["target"] == "waste_org_rotavap" and made[-1][0]["container"] == "vial_2ml_1"
    p.session({"verb_class": "uncap", "item": "hs_vial_20ml_1"})
    assert made[-1][0]["args"] == ["hs_vial_20ml_1"]


# ---------------------------------------------------------------------------------------------------- round 2
FP = (-0.30, 0.30, -0.29, 0.29)      # a made-up oriented footprint (body frame box)


def test_box_free_is_oriented(occ, room):
    ln = N.station_line(room, occ, "pads_fume_hood")
    ad = ThirdBody()
    p = ad.frame_from_front(*ln["origin_xy"], 0.0, 0.6, ln["facing_yaw"], ln["direction_xy"])
    assert occ.box_free(p, ln["facing_yaw"], FP)
    assert not occ.box_free(ln["origin_xy"], ln["facing_yaw"], FP)          # on the bench edge: inside the bench


def test_footprint_approach_reaches_the_balance_corner(room, occ):
    """The balance (mt_xpr204e) had no approach point for a 0.376 m circle; with the oriented box it has one (a few cm along the line)."""
    ad = ThirdBody()
    circ = N.stations_for_body(room, occ, ad, 0.376)["mt_xpr204e"]
    box = N.stations_for_body(room, occ, ad, 0.32, footprint=FP)["mt_xpr204e"]
    assert circ["approach_xy"] is None and box["approach_xy"] is not None


class FollowBody(WalkBody):
    def __init__(self, stop=False):
        self.stop, self.followed = stop, []

    def follow(self, ses, pts):
        self.followed.append(list(pts))
        if self.stop:
            return {"status": "stopped", "reason": "contact", "message": "met something", "steps": 7, "contact_by": "body"}
        ses.xy = list(pts[-1])
        return {"status": "reached", "reason": None, "message": "", "steps": 100}


class OutcomeSes(FakeSes):
    def _outcome(self, control, status, steps, reason=None, message="", **kw):
        return dict({"control": control, "status": status, "steps": steps, "reason": reason, "message": message}, **kw)

    def observe(self):
        return {}


def test_walk_with_a_follower_is_one_motion_then_the_station_move(room, occ):
    ad = FollowBody()
    tab = {k: v for k, v in N.stations_for_body(room, occ, ad, 0.32, footprint=FP).items() if v is not None}
    ses = OutcomeSes(tab["flammables_cabinet"]["approach_xy"])
    ses.stations = dict(tab)
    r = RT.walk(ad, ses, {"control": "base", "station": "pads_fume_hood", "u_m": 0.2, "v_m": 0.1}, occ=occ, radius=0.32, table=tab,
                to_room=lambda xy: xy, act=_fake_act(), footprint=FP)
    o = r["outcome"]
    assert len(ad.followed) == 1 and ses.calls == ["pads_fume_hood"] and o["status"] == "reached"
    end = ad.followed[0][-1]                                                # the walk ends at the asked u's approach point
    ln = tab["pads_fume_hood"]
    want, _v = N.approach_at(occ, ad, ln, 0.2, 0.32, FP)
    assert np.allclose(end, want)


def test_follow_stop_ends_the_walk(room, occ):
    ad = FollowBody(stop=True)
    tab = {k: v for k, v in N.stations_for_body(room, occ, ad, 0.32, footprint=FP).items() if v is not None}
    ses = OutcomeSes(tab["flammables_cabinet"]["approach_xy"])
    ses.stations = dict(tab)
    r = RT.walk(ad, ses, {"control": "base", "station": "pads_fume_hood", "u_m": 0.0, "v_m": 0.1}, occ=occ, radius=0.32, table=tab,
                to_room=lambda xy: xy, act=_fake_act(), footprint=FP)
    o = r["outcome"]
    assert o["status"] == "stopped" and o["reason"] == "contact" and ses.calls == [] and ses.station is None


def test_timing_aid_commits_failed_verbs():
    from rua.host2.labtask.executor import LabTaskExecutor

    class R_:
        def __init__(self):
            self.n = 0

        def run(self, spec, ctx):
            self.n += 1
            return {"success": False, "code": "ABSTAINED"}

    ctx = types.SimpleNamespace(step=1, t_lab_s=0.0)
    for aid, ok, n in ((False, False, 1), (True, True, 2)):
        r_ = R_()
        ex = LabTaskExecutor(runner=r_, timing_aid_commit_failed=aid)
        ex.trace = []
        res = ex._run(ctx, {"verb": "x"}, [{"k": 1, "verb_class": "pick", "verb": "pick"}, {"k": 2, "verb_class": "place", "verb": "place"}])
        assert bool(res.ok if hasattr(res, "ok") else res.success) == ok and r_.n == n and ex.failed is not None


def test_task_inventory_file():
    from rua.host2.room import port as PO

    inv = PO.inventory("l6_lab1_gc_monitored_ester")
    assert len(inv["items"]) == 16 and set(inv["add"]) <= set(inv["items"]) and set(inv["bring"]) <= set(inv["items"])
    assert inv["valves_open_at_start"] == ["cyl_h2_1"] and PO.inventory("no_such_task") is None
