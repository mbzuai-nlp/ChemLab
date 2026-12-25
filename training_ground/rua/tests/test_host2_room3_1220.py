"""Room round 3: free u 0 of a station line, a pad's own free spot, the pipette plan's locations, start places named by the
lab task's text world.  No simulator."""
from __future__ import annotations

import math
import sys
import types

import numpy as np
import pytest

from rua.host2.room import nav as N
from rua.host2.room import place as P
from rua.host2.room import tables as T
from rua.tests import needs

FP = (-0.30, 0.30, -0.29, 0.29)      # a made-up oriented footprint (body frame box)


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


def test_ws_gc_u0_moves_to_a_free_standing_position(room, occ):
    """A thing stands in ws_gc's standing spot: the line's u 0 moves along the same line to the nearest position where the body's
    footprint is free at its default standoff; lines whose u 0 is free keep it."""
    ad = ThirdBody()
    tab = N.stations_for_body(room, occ, ad, 0.32, footprint=FP)
    raw = N.station_line(room, occ, "ws_gc")
    e = tab["ws_gc"]
    assert e["u0_shift_m"] and abs(e["u0_shift_m"]) <= N.U0_SHIFT_MAX_M
    d = e["direction_xy"]
    assert math.isclose(e["origin_xy"][0], raw["origin_xy"][0] + e["u0_shift_m"] * d[0], abs_tol=1e-3)
    assert math.isclose(e["origin_xy"][1], raw["origin_xy"][1] + e["u0_shift_m"] * d[1], abs_tol=1e-3)
    fx = ad.frame_from_front(*e["origin_xy"], 0.0, ad.v_default, e["facing_yaw"], d)
    assert occ.box_free(fx, e["facing_yaw"], FP) and occ.clearance(fx) >= 0.32
    # the walk ends where the body can turn on the spot (half-diagonal circle free), then the straight drive in is free
    assert e["turn_clear"] and e["approach_v_m"] >= ad.v_default
    assert occ.clearance(e["approach_xy"]) >= N.turn_radius(FP)
    assert tab["flammables_cabinet"].get("u0_shift_m") is None
    assert tab["flammables_cabinet"]["origin_xy"] == N.station_line(room, occ, "flammables_cabinet")["origin_xy"]


def _stations_stub(monkeypatch):
    m = types.ModuleType("matterix_tasks.chemlab_embodied.stations")
    m.BENCH_TOP_M, m.BENCH_DEPTH_M, m.BENCH_LENGTH_M, m.PAD_PITCH_M = 0.857, 1.5, 4.5, 0.17
    m.STATION_ORIGINS = {"bench": (0.0, 0.0)}
    pkg = types.ModuleType("matterix_tasks.chemlab_embodied")
    pkg.stations = m
    monkeypatch.setitem(sys.modules, "matterix_tasks", types.ModuleType("matterix_tasks"))
    monkeypatch.setitem(sys.modules, "matterix_tasks.chemlab_embodied", pkg)
    monkeypatch.setitem(sys.modules, m.__name__, m)


def test_single_pad_gets_its_own_free_spot(monkeypatch, room):
    """A pad of a zone that does not stand free where the zone put it moves alone to the nearest free spot on the same surface,
    one pad pitch from every other carried thing; its target key gets the same transform."""
    _stations_stub(monkeypatch)
    pts = {"pad_bench_pad_P1": (0.46, -0.2, 0.857), "pad_bench_pad_P2": (0.46, 0.0, 0.857)}
    built = types.SimpleNamespace(poses={k: {"pos": v} for k, v in pts.items()})
    blocked = {"n": 0}

    def free(room_, q, blocking, margin=0.03):           # the room surface: free except around y > -0.05 (made up)
        blocked["n"] += 1
        return q[1] < -0.05 or q[1] > 0.4
    monkeypatch.setattr(P, "_free_on_surface", free)
    A = {"zone_pads": {"bench": P.T(why="zone bench")}, "blocking": [], "scene": None}
    out = P.fit_single_pads(built, room, A)
    assert set(out) == {"pad_bench_pad_P2"} and "bench_pad:P2" in A["pad_T"]
    q = out["pad_bench_pad_P2"].p(pts["pad_bench_pad_P2"])
    assert q[1] - P.PAD_HALF_M > 0.4 or q[1] + P.PAD_HALF_M < -0.05
    assert math.hypot(q[0] - 0.46, q[1] + 0.2) >= 0.17 - 1e-9
    t = types.SimpleNamespace(key="bench_pad:P2", station="bench", rest_w=pts["pad_bench_pad_P2"], scene_obj=None)
    assert P.target_anchor(A, t) is out["pad_bench_pad_P2"]


def test_pipette_plan_gets_where_the_containers_stand():
    """A lab-task pipette verb names its containers only: the port fills source_at / target_at from where they stand now."""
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
        made.append(row)
        return Sess()

    locs = {"a_b": ({"place": "flammables_cabinet", "position": "S3-02"}, "flammables_cabinet:S3-02", {}),
            "v_b": ({"robot": "gripper"}, "in the robot gripper", {})}
    sc = types.SimpleNamespace(containers={"a": "a_b", "v": "v_b"}, loc_now=lambda c: {"place": "bench_pad", "position": "P1"})
    inner = types.SimpleNamespace(scene=sc, where=lambda n: locs[n])
    p = PT.RoomPort(SR=None, IDX=None, Q=Q, swap_in=None, make_session=make, SC=types.SimpleNamespace(ga_off=lambda i: "g"), out_dir="/x")
    p.r, p.body = {"inner": inner}, ["bs", "proxy", "pads_fume_hood", "ga"]
    p.session({"verb_class": "pipette", "item": "a", "target": "v", "plan": {"source": "a", "target": "v", "asked_m3": 5e-6}})
    pl = made[-1]["plan"]
    assert pl["source_at"] == {"place": "flammables_cabinet", "position": "S3-02"}
    assert pl["target_at"] == {"place": "bench_pad", "position": "P1"}          # in a hand -> the build's bookkeeping
    assert pl["asked_m3"] == 5e-6 and pl["container"] == "a"


def test_loc_text_is_the_build_key_form():
    assert P._loc_text({"place": "ws_gc", "position": "P2"}) == "ws_gc:P2"
    assert P._loc_text({"place": "acids_cabinet", "position": "A:S2-02"}) == "acids_cabinet:A:S2-02"


def test_open_releases_a_room_episode_the_host_ended_without_close(monkeypatch):
    """R1: the host's idle rule ends a lab-task episode in its own table only; the next open releases the stale room episode first."""
    from rua.host2.room import port as RP

    released = []
    SR = types.SimpleNamespace(release=lambda readout, gold, wait_s=0: released.append(gold) or {"ok": True})
    p = RP.RoomPort(SR=SR, IDX=types.SimpleNamespace(find=lambda sid: None), Q=None, swap_in=None, make_session=None,
                    SC=types.SimpleNamespace(ROOM_START="X"), log=lambda *a: None)
    p.r, p.body, p._hold = {"gold": "G0", "inner": None}, [None] * 4, None
    monkeypatch.setattr(RP, "inventory", lambda t: None)
    with pytest.raises(RuntimeError, match="not in the step index"):      # gets past the stale check, stops at the (fake) index
        p.open("l6_x", None)
    assert released == ["G0"] and p.r is None and p.body is None


def test_valve_verb_gets_the_pack_args():
    """R6: a lab-task valve verb (item = cylinder, target = close) reaches the valve pack as args [cylinder, close]."""
    from rua.host2.room import port as RP

    src = __import__("inspect").getsource(RP.RoomPort.session)
    assert 'cls == "valve"' in src and 'row["args"] = [row["item"], str(to)]' in src


def test_back_out_is_straight_back_on_the_present_line():
    """R5: the first move out of a station is the body's own base move on the line it stands at, same u, larger standoff."""
    from rua.host2.room import route as R

    class Occ:
        def clearance(self, xy):
            return 1.0

    calls = []
    ad = types.SimpleNamespace(front_x=0.27, v_default=0.06, base_xy_yaw=lambda ses: (1.0 - 0.27 - 0.06, 0.2, 0.0),
                               frame_from_front=lambda ox, oy, u, v, yaw, d: (ox + u * d[0] - (v + 0.27) * math.cos(yaw),
                                                                             oy + u * d[1] - (v + 0.27) * math.sin(yaw)))
    ses = types.SimpleNamespace(station="A")
    table = {"A": {"origin_xy": (1.0, 0.0), "direction_xy": (0.0, 1.0), "facing_yaw": 0.0, "u_range": (-1, 1)}}
    orig = R.N if hasattr(R, "N") else None
    import rua.host2.room.nav as NV
    old = NV.approach_at
    NV.approach_at = lambda occ, adapter, ln, u, radius, fp=None: ((0.0, 0.0), 0.4)
    try:
        out = R.back_out(ad, ses, occ=Occ(), radius=0.3, table=table, to_room=lambda xy: xy,
                         act=lambda s, a: calls.append(a) or {"outcome": {"status": "reached"}}, goal_station="B")
    finally:
        NV.approach_at = old
    assert calls == [{"control": "base", "station": "A", "u_m": 0.2, "v_m": 0.4}]
    assert out["stop"] is None and out["leg"]["from_v_m"] == pytest.approx(0.06)
    assert orig is None or orig


def test_reach_box_reads_the_body_envelope():
    """R4: a pad is in reach when it is no further beyond the chassis front than the body's envelope row at its height, |y| < 0.30."""
    m = P._reach_model("unitree_g1d_dex3")
    assert m is not None
    assert P._in_reach(m, (0.0, 0.0), 0.0, (m[3] + 0.5, 0.1, 0.9))
    assert not P._in_reach(m, (0.0, 0.0), 0.0, (m[3] + 0.5, 0.35, 0.9))
    assert not P._in_reach(m, (0.0, 0.0), 0.0, (m[3] + 0.95, 0.0, 0.9))
