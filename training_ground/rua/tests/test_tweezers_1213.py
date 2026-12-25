"""12-13 (amendment TW): the RUA tweezers path for tweezers items (rua/isaac/boat_rua.py) - pure parts, no Isaac, no Matterix import."""
import json
import math

import pytest

from rua.isaac import boat_rua as BR


# ------------------------------------------------------------------ the scene's squeeze test, transcribed (skills_tools._boat_verb)
def test_wall_check_bounds():
    # DMA quartz boat long wall: half_len 0.0285, slant length 0.0045 (1.5 .. 6 mm), capture_top 1 mm, tol 1.5 mm
    ok = BR.wall_check(0.0, 0.0, 0.002, 0.0045, 0.0285, 0.0015, 0.001)
    assert ok["ok"] and ok["fails"] == []
    assert BR.wall_check(0.0015, 0.0, 0.002, 0.0045, 0.0285, 0.0015)["ok"]                  # on the edge: abs(d) > tol fails, = passes
    assert BR.wall_check(0.0016, 0.0, 0.002, 0.0045, 0.0285, 0.0015)["fails"] == ["across"]
    assert BR.wall_check(-0.0016, 0.0, 0.002, 0.0045, 0.0285, 0.0015)["fails"] == ["across"]
    assert BR.wall_check(0.0, 0.0265, 0.002, 0.0045, 0.0285, 0.0015)["ok"]                 # half_len - 2 mm
    assert BR.wall_check(0.0, -0.0266, 0.002, 0.0045, 0.0285, 0.0015)["fails"] == ["along"]
    assert BR.wall_check(0.0, 0.0, 0.0009, 0.0045, 0.0285, 0.0015)["fails"] == ["slant"]    # under 1 mm up the slant
    assert BR.wall_check(0.0, 0.0, 0.0036, 0.0045, 0.0285, 0.0015, 0.001)["fails"] == ["slant"]   # over L - capture_top
    r = BR.wall_check(0.002, 0.03, 0.0, 0.0045, 0.0285, 0.0015)
    assert r["fails"] == ["across", "along", "slant"] and r["across_tol_mm"] == 1.5 and r["along_tol_mm"] == 26.5


def test_pinch_check_bounds():
    # a 4 mm wide item, 8 mm gap: room 2 mm a side; tips 10 mm long; 2 mm tall item, band 0.5 mm
    a = dict(w_ac=0.004, gap=0.008, tip_len=0.010, h=0.002, min_band=0.0005)
    assert BR.pinch_check(0.0, 0.0015, 0.0007, 0.0002, **a)["ok"]
    assert BR.pinch_check(0.0021, 0.0015, 0.0007, 0.0002, **a)["fails"] == ["across"]
    assert BR.pinch_check(0.0, 0.0004, 0.0007, 0.0002, **a)["fails"] == ["along"]
    assert BR.pinch_check(0.0, 0.0096, 0.0007, 0.0002, **a)["fails"] == ["along"]
    assert BR.pinch_check(0.0, 0.0015, 0.0016, 0.0002, **a)["fails"] == ["band"]
    assert BR.pinch_check(0.0, 0.0015, 0.0007, -0.0004, **a)["fails"] == ["corner"]


def test_pinch_parity_and_rel_pose():
    I = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    assert BR.pinch_parity((1.0, 0.1, 0.0), I) == 0 and BR.pinch_parity((0.1, -1.0, 0.0), I) == 1
    c, s = math.cos(0.7), math.sin(0.7)
    Rt = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    o_t, o_b = (0.1, 0.2, 0.3), (0.15, 0.18, 0.29)
    o_rel, R_rel = BR.rel_pose(o_t, Rt, o_b, I)
    back = [o_t[i] + sum(Rt[i][k] * o_rel[k] for k in range(3)) for i in range(3)]       # _boat_hook: o_b = o_t + R_t o_rel
    assert all(abs(back[i] - o_b[i]) < 1e-12 for i in range(3))
    RR = [[sum(Rt[i][k] * R_rel[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    assert all(abs(RR[i][j] - I[i][j]) < 1e-12 for i in range(3) for j in range(3))


def test_hand_offset_of_the_tweezers_grip():
    # tools.TWEEZERS: work (tips' centre) 5 mm from the tips' end, the grip 205 mm; pencil grip EE z = -x_T
    off = BR.hand_offset((0.005, 0.0, 0.0), (0.205, 0.0, 0.0), ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0)))
    assert [round(c, 6) for c in off] == [0.0, 0.0, 0.2]


def test_boat_code():
    kw = dict(used_tweezers=True, ever_held=True, tw_held=False, tw_docked=True, tw_off_dock_mm=0.0, in_tips_end=False)
    assert BR.boat_code("pick", base_code="OK", base_success=True, **dict(kw, tw_held=True, tw_docked=False, in_tips_end=True)) == (True, "OK")
    assert BR.boat_code("pick", base_code="PICK_FAILED", base_success=False, **dict(kw, ever_held=False)) == (False, "TOOL_NOT_TAKEN")
    assert BR.boat_code("pick", base_code="PICK_FAILED", base_success=False, **kw) == (False, "NOT_IN_TIPS")
    assert BR.boat_code("place", base_code="OK", base_success=True, **kw) == (True, "OK")
    assert BR.boat_code("place", base_code="OK", base_success=True, **dict(kw, tw_held=True, tw_docked=False)) == (False, "TOOL_NOT_RETURNED")
    assert BR.boat_code("place", base_code="OK", base_success=True, **dict(kw, tw_docked=False, tw_off_dock_mm=40.0)) == (False, "TOOL_NOT_RETURNED")
    assert BR.boat_code("place", base_code="OK", base_success=True, **dict(kw, tw_docked=False, tw_off_dock_mm=900.0)) == (False, "TOOL_DROPPED")
    assert BR.boat_code("place", base_code="STILL_HELD", base_success=False, **kw) == (False, "STILL_HELD")
    assert BR.boat_code("place", base_code="OK", base_success=True, **dict(kw, used_tweezers=False, tw_held=True)) == (True, "OK")


# ------------------------------------------------------------------ the symbolic squeeze on a stand-in scene
class _Inner:
    def __init__(self):
        self.boat_hold, self.boat_grips, self.let_go, self.slot = {}, {}, [], []
        self._held = {"tw": True}

    def held(self, n):
        return self._held.get(n, False) or n in self.boat_hold

    def _tool_pose(self, n):
        return (0.0, 0.0, 0.1), [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

    def _boat_pose(self, n):
        return (0.01, 0.0, 0.09), 0.0, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

    def _boat_slot_held(self, obj):
        self.slot.append(obj)

    def _boat_let_go(self, obj):
        self.boat_hold.pop(obj, None)
        self.let_go.append(obj)


def _bt(ok=True):
    b = object.__new__(BR.BoatTweezers)
    b.inner, b.obj, b.tweezers, b.events, b.ever_held, b.dropped_with_tool, b.error = _Inner(), "boat", ["tw"], [], False, False, None
    b.in_tips_check = lambda tw: {"ok": ok, "wall": 1 if ok else None, "checks": []}
    b._mirror = lambda tw, k: -1
    return b


def test_squeeze_holds_only_when_the_scene_test_passes_and_release_lets_go():
    b = _bt(ok=False)
    o = b.actuate("tw", "draw")
    assert o["actuated"] and not o["boat_in_tips"] and b.inner.boat_hold == {}
    b = _bt(ok=True)
    assert b.actuate("other", "draw")["reason"] == "NOT_THE_TOOL"
    o = b.actuate("tw", "draw")
    assert o["boat_in_tips"] and b.inner.boat_hold["boat"][0] == "tw" and b.inner.slot == ["boat"] and b.inner.boat_grips["boat"] == (1, -1)
    assert [round(c, 6) for c in b.inner.boat_hold["boat"][1]] == [0.01, 0.0, -0.01]
    assert b.actuate("tw", "draw")["boat_in_tips"] and "already" in b.events[-1]["effect"]
    o = b.actuate("tw", "release")
    assert not o["boat_in_tips"] and b.inner.let_go == ["boat"]


def test_tweezers_out_of_the_hand_open_the_tips():
    b = _bt(ok=True)
    b.actuate("tw", "draw")
    b.inner._held["tw"] = False
    b.sample()
    assert b.inner.boat_hold == {} and b.dropped_with_tool and b.inner.let_go == ["boat"]
    b2 = _bt(ok=True)
    b2.inner._held["tw"] = False
    assert not b2.actuate("tw", "draw")["actuated"] and b2.inner.boat_hold == {}


# ------------------------------------------------------------------ the operator facts and the no-model program
FACTS = "\n".join("- " + x for x in [
    "dma_boat_1 (labware.milestone_dma8347_quartz_boat) is moved by the scene's own pick / place with tweezers (Matterix tools.is_boat: a weighing / sample boat type, tools.BOAT_TYPES).",
    "Tweezers tool_tweezers_analysis (the pair the scene's own pick takes): rack at the analysis, standing tips down in a rack hole; in the rack now. "
    "Their rack pose's grip point (where the TCP is when the hand holds them as they stand there): world [1.0, 2.0, 1.2], action frame [0.45, 0.1, 0.3]; "
    "the hand orientation that holds them as they stand: quat_xyzw world [0.0, 1.0, 0.0, 0.0], action frame [0.0, 1.0, 0.0, 0.0].",
    "Tweezers tool_tweezers_bench: rack at the bench, standing tips down in a rack hole; in the rack now. Their rack pose's grip point (where the TCP is "
    "when the hand holds them as they stand there): world [5.0, 2.0, 1.2], action frame [4.0, 0.1, 0.3]; the hand orientation that holds them as they "
    "stand: quat_xyzw world [0.0, 1.0, 0.0, 0.0], action frame [0.0, 1.0, 0.0, 0.0].",
    "The tweezers (A&D AX-TWEEZERS-25, 250 mm, 30 g): held in a pencil grip 205 mm from the tips' end ... Held as gripped, the tips' centre is at "
    "TCP + R_hand * [0.0, 0.0, 0.2] (m, the hand's own frame: x, y, z of the TCP quaternion).",
    "dma_boat_1: body origin (on its support, under its floor's centre) now world [1.1, 2.2, 0.9], action frame [0.6, 0.0, 0.0]; its long axis (x) at yaw 0.0 deg (world); tilt 0.0 deg; not held.",
    "Wall 1 (+y side of dma_boat_1; half length 28.5 mm, slant length 4.5 mm, leaning 0 deg from vertical): the scene's grip (k 1, mirror +1) puts "
    "the tips' centre at world [1.1, 2.2, 0.9045], action frame [0.6, 0.004, 0.0045], the tweezers' axis (tips -> hand) world [-0.9, 0.0, 0.34], "
    "action frame [-0.9, 0.0, 0.34]; the hand that holds the tweezers so: quat_xyzw world [0.1, 0.2, 0.3, 0.9], action frame [0.1, 0.2, 0.3, 0.9].",
    "Wall 3 (-y side of dma_boat_1; half length 28.5 mm, slant length 4.5 mm, leaning 0 deg from vertical): the scene's grip (k 3, mirror -1) puts "
    "the tips' centre at world [1.1, 2.19, 0.9045], action frame [0.6, -0.004, 0.0045], the tweezers' axis (tips -> hand) world [0.9, 0.0, 0.34], "
    "action frame [0.9, 0.0, 0.34]; the hand that holds the tweezers so: quat_xyzw world [0.0, 0.0, 0.0, 1.0], action frame [0.0, 0.0, 0.0, 1.0].",
    "dma_boat_1 is held in the tips of tool_tweezers_analysis: its body origin is now at the tips' centre + world [0.0, -0.004, -0.0045] m. With the "
    "hand at quat_xyzw world [0.5, 0.5, 0.5, 0.5], action frame [0.5, 0.5, 0.5, 0.5] the boat in the tips is level at its present yaw (its pose "
    "relative to the tips is fixed while held).",
    "The rack hole the tweezers go back to at the bench (the scene's rule: their own hole at their own station, else a free visitor hole in that "
    "station's rack): grip point when standing in it world [5.0, 2.09, 1.2], action frame [4.0, 0.19, 0.3]; hand quat_xyzw world [0.0, 1.0, 0.0, 0.0], "
    "action frame [0.0, 1.0, 0.0, 0.0].",
])


# ------------------------------------------------------------------ the preflight's tweezers proof
TRACE = {"containers_touched": {"boat_1": {"type": "labware.globe_weighing_boat_3620", "where": "bench_pad:P2"}, "b": {"type": "labware.x"}},
         "robot_start": {"station": "bench"}, "bridges": ["mt_xpr204e"],
         "requests": [{"argv": ["chemlab", "robot", "goto", "bench"]}, {"argv": ["chemlab", "run", "mt_xpr204e", "door", "open"]},
                      {"argv": ["chemlab", "robot", "pick", "boat_1"]}, {"argv": ["chemlab", "robot", "place", "mt_xpr204e:pan"]},
                      {"argv": ["chemlab", "robot", "pick", "boat_1"]}, {"argv": ["chemlab", "robot", "goto", "characterization"]},
                      {"argv": ["chemlab", "robot", "place", "characterization_pad:P1"]}, {"argv": ["chemlab", "robot", "pick", "b"]}],
         "trace": [{"req": 0, "station_before": "bench"}, {"req": 2, "station_before": "bench"}, {"req": 3, "station_before": "bench"},
                   {"req": 4, "station_before": "bench"}, {"req": 5, "station_before": "bench"}, {"req": 6, "station_before": "characterization"}]}


def _verbs(pick_ro, place_ro):
    return [{"mode": "program", "verb_class": "pick", "args": ["boat_1"], "readout": pick_ro},
            {"mode": "program", "verb_class": "place", "args": ["characterization_pad:P1"], "readout": place_ro}]


def test_commit_and_account_of_a_tweezers_place():
    from robot_harness.executors import rua as R
    assert "TOOL_NOT_RETURNED" in R.TWEEZERS_NOT_BACK
    s = R.physical_account("place", {"tweezers_used": True, "container": "boat_1", "boat_in_tips": False, "where": None,
                                     "where_text": "bench_pad:P3", "tweezers": "tw", "tweezers_held": True})
    assert "at bench_pad:P3" in s and "in the gripper" in s
    assert R.physical_account("pick", {"code": "OK"}) == ""                                 # any other pick: as before


