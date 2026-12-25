"""12-13 (amendment TG): the tongs path - pure parts (no Isaac)."""
from __future__ import annotations

import json
import types

from rua.isaac import tongs_rua as TG


def test_jaws_check_is_the_scripted_test():
    assert TG.jaws_check(0.0039, -0.0039, 0.004)["ok"]
    c = TG.jaws_check(0.0041, 0.0, 0.004)
    assert not c["ok"] and c["fails"] == ["across"]
    c = TG.jaws_check(0.0, 0.0045, 0.004)
    assert not c["ok"] and c["fails"] == ["height"]


def test_set_down_ok_is_tx_ok_at():
    tol = (0.008, 0.004, 6.0)
    assert TG.set_down_ok({"off_mm": 8.0, "dz_mm": -4.0, "tilt_deg": 6.0}, tol)
    assert not TG.set_down_ok({"off_mm": 8.1, "dz_mm": 0.0, "tilt_deg": 0.0}, tol)
    assert not TG.set_down_ok({"off_mm": 0.0, "dz_mm": 4.1, "tilt_deg": 0.0}, tol)
    assert not TG.set_down_ok({"off_mm": 0.0, "dz_mm": 0.0, "tilt_deg": 6.1}, tol)


def _code(verb, **kw):
    d = dict(base_code="OK", base_success=True, ever_held=True, tongs_held=False, tongs_docked=True, tongs_off_dock_mm=0.0,
             in_jaws=False, hand_holds=True, at_slot=True)
    d.update(kw)
    return TG.tongs_code(verb, **d)


def test_tongs_code_pick():
    assert _code("pick") == (True, "OK")
    assert _code("pick", ever_held=False, base_success=False, base_code="PICK_FAILED") == (False, "TOOL_NOT_TAKEN")
    assert _code("pick", in_jaws=True) == (False, "STILL_IN_TONGS")
    assert _code("pick", hand_holds=False) == (False, "NOT_HELD")
    assert _code("pick", tongs_docked=False, tongs_held=True) == (False, "TOOL_NOT_RETURNED")
    assert _code("pick", tongs_docked=False, tongs_off_dock_mm=500.0) == (False, "TOOL_DROPPED")


def test_tongs_code_place():
    assert _code("place", hand_holds=False) == (True, "OK")
    assert _code("place", base_success=False, base_code="STILL_HELD") == (False, "STILL_HELD")
    assert _code("place", at_slot=False) == (False, "MISPLACED")
    assert _code("place", in_jaws=True) == (False, "STILL_IN_TONGS")
    assert _code("place", tongs_docked=False, tongs_held=True) == (False, "TOOL_NOT_RETURNED")


class _Inner:
    def __init__(self):
        self.tongs_hold = {}
        self._held = {"tool_tongs_mf_analysis": True}
        self.calls = []
        self.err = (0.001, 0.002)

    def held(self, n):
        return self._held.get(n, False) or n in self.tongs_hold

    def _tx_jaws_err(self, tg, obj, h, zg):
        self.calls.append(("err", tg, obj, h, zg))
        return self.err

    def _tongs_joint_on(self, tg, obj):
        self.tongs_hold[obj] = {"tongs": tg}

    def _tongs_joint_off(self, obj):
        self.tongs_hold.pop(obj, None)

    def _tx_rel(self, tg, obj):
        return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))

    def _suspend_container_holds(self, on, which=None):
        self.calls.append(("suspend", on))
        return ["ga"] if on else []


def _use(inner):
    u = TG.TongsUse.__new__(TG.TongsUse)
    u.s = types.SimpleNamespace(env_steps=7)
    u.inner, u.verb, u.cid, u.obj, u.tg = inner, "place", "crucible_1", "crucible_1", "tool_tongs_mf_analysis"
    u.h_v, u.zg, u.error, u.events, u.ever_held, u.suspended, u.dropped_with_tool = 0.04, 0.02, None, [], False, None, False
    u.TX = types.SimpleNamespace(JAW_TOL_M=0.004, PLACE_TOL=(0.008, 0.004, 6.0))
    return u


def test_actuate_draw_release_and_sample():
    inner = _Inner()
    u = _use(inner)
    assert u.actuate("other", "draw")["reason"] == "NOT_THE_TOOL"
    r = u.actuate(u.tg, "draw")
    assert r["in_jaws"] and "crucible_1" in inner.tongs_hold and inner.calls[0] == ("err", u.tg, "crucible_1", 0.04, 0.02)
    r = u.actuate(u.tg, "release")
    assert r["released"] and not inner.tongs_hold
    inner.err = (0.005, 0.0)
    r = u.actuate(u.tg, "draw")
    assert not r["in_jaws"] and r["check"]["fails"] == ["across"]
    # tongs in the hand: the containers' hold start suspended once; out of the hand with the vessel in the jaws: let go there
    u.sample()
    assert u.ever_held and u.suspended == ["ga"]
    inner.tongs_hold["crucible_1"] = {"tongs": u.tg}
    inner._held[u.tg] = False
    u.sample()
    assert not inner.tongs_hold and u.dropped_with_tool and u.suspended is None and ("suspend", False) in inner.calls
    inner._held[u.tg] = False
    assert u.actuate(u.tg, "draw")["reason"] == "TOOL_NOT_HELD"


FACTS = [
    "Tongs tool_tongs_mf_analysis (LS0174 bow tongs, 450 mm long, 288 g): lying on their rack at the analysis; on their rack now. Their rack "
    "pose's grip point (where the TCP is when the hand holds them as they lie): world [1.0, 2.0, 1.1], action frame [0.45, 0.1, 0.3]; the "
    "hand orientation that holds them as they lie: quat_xyzw world [1.0, 0.0, 0.0, 0.0], action frame [1.0, 0.0, 0.0, 0.0].",
    "Tongs geometry: held across both handles (grip width 13.0 mm); the jaws' working point (between the jaws / the bow's centre) is at "
    "TCP + R_hand * [-0.0, 0.0, 0.33] m; ...",
    "crucible_1: base centre now world [1.1, 2.2, 0.9], action frame [0.5, 0.0, 0.1]; its grip point for the jaws (axis, 25.4 mm over the base) "
    "world [1.1, 2.2, 0.93], action frame [0.5, 0.0, 0.13].",
    "Furnace nabertherm_l9, slot hearth_1: a vessel stands there with its base centre at world [1.2, 11.3, 0.97], action frame [0.6, 0.0, 0.2]; "
    "the opening faces the robot, into the furnace is world [1.0, 0.0, 0.0], action frame [1.0, 0.0, 0.0] (horizontal).",
    "With the jaws' working point at crucible_1's grip point in the slot and the tongs pointing into the furnace (pitched 0 deg tips down): TCP "
    "world [0.9, 11.3, 1.0], action frame [0.3, 0.0, 0.2]; hand quat_xyzw world [1.0, 0.0, 0.0, 0.0], action frame [1.0, 0.0, 0.0, 0.0].",
    "With the jaws' working point at crucible_1's grip point in the slot and the tongs pointing into the furnace (pitched 10 deg tips down): TCP "
    "world [0.9, 11.3, 1.05], action frame [0.3, 0.0, 0.25]; hand quat_xyzw world [0.0, 1.0, 0.0, 0.0], action frame [0.0, 1.0, 0.0, 0.0].",
    "The scene's own way in / out of the opening runs along the tongs' axis over 0.24 m, 45 mm over the set-down height (the vessel passes "
    "over what stands in front of its place), then straight down / up at the place; a set-down ends with the vessel's base 1 mm over its support "
    "before the jaws open.",
    "Hand-over point (where the scene's own verb passes crucible_1 between the bare hand and the tongs; nabertherm_l9 flap door (open), work "
    "platform): a vessel's base centre there world [1.2, 11.28, 1.19], action frame [0.5, 0.0, 0.4]. With the jaws' working point at crucible_1's "
    "grip point there, the tongs pointing along world [1.0, 0.0, 0.0] level: TCP world [0.9, 11.28, 1.22], action frame [0.2, 0.0, 0.43]; hand "
    "quat_xyzw world [1.0, 0.0, 0.0, 0.0], action frame [1.0, 0.0, 0.0, 0.0]. The scene's bare hand sets down / picks there from above with the "
    "hand at quat_xyzw world [0.0, 1.0, 0.0, 0.0].",
]


TRACE = {"containers_touched": {"crucible_1": {"type": "labware.haldenwanger_crucible_79mf6"}}, "robot_start": {"station": "bench"},
         "requests": [{"argv": ["chemlab", "robot", "goto", "analysis"]}, {"argv": ["chemlab", "run", "nabertherm_l9", "door", "open"]},
                      {"argv": ["chemlab", "robot", "pick", "crucible_1"]}, {"argv": ["chemlab", "robot", "place", "nabertherm_l9:hearth_1"]},
                      {"argv": ["chemlab", "run", "nabertherm_l9", "door", "close"]}, {"argv": ["chemlab", "robot", "pick", "crucible_1"]}],
         "trace": [{"req": 0, "verb": "goto", "station_before": "bench"},
                   {"req": 2, "verb": "pick", "args": ["crucible_1"], "station_before": "analysis",
                    "pre_locations": {"crucible_1": {"place": "solid_tray", "position": "S4"}}},
                   {"req": 3, "verb": "place", "args": ["nabertherm_l9:hearth_1"], "holding_before": "crucible_1", "station_before": "analysis",
                    "to_location": {"instrument": "nabertherm_l9", "slot": "hearth_1"}},
                   {"req": 5, "verb": "pick", "args": ["crucible_1"], "station_before": "analysis",
                    "pre_locations": {"crucible_1": {"instrument": "nabertherm_l9", "slot": "hearth_1"}}}]}


def test_commit_tongs_codes():
    from robot_harness.executors import rua as RX
    assert set(RX.TONGS_NOT_DONE) >= {"TOOL_NOT_RETURNED", "STILL_IN_TONGS", "MISPLACED"}
    ex = RX.RuaExecutor.__new__(RX.RuaExecutor)
    ex.policy, ex.session_cfg, ex.session_kind, ex.inner = "session", {}, "isaac", None
    assert ex._session_takes("pick", ["x"], None)
    ex.session_cfg = {"only": "tongs"}
    assert not ex._session_takes("pick", ["x"], None)      # no scene: nothing is a tongs step
