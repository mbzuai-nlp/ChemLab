"""12-12 (amendment HS, round 1212_2040_hs): hand state and verb-end defects of round 1212_1523 - no Isaac, no model.

HS-1 the clean-up of a verb runs once on every end (done / cap inside act, end, close, a failed start);
HS-2 the state's 'holding' is the scene's hold (an id or nothing), not the finger opening;
HS-3 a gripper command runs until the fingers stop;
HS-4 tool-verb caps follow the planned strokes; a done-only verb reads ABSTAINED;
HS-5 the whole-task episode ends when the host ends it (no more model turns);
HS-6 door / part / knob verbs take the bridged-joint mirror rows out of the sync and put them back as the gold gesture does.
"""
from __future__ import annotations

import math
import types

import pytest

from rua import api


# ---------------------------------------------------------------- fakes
class _Q:
    def on_owner(self):
        return True

    def submit(self, fn, *a, timeout=None, **k):
        return fn(*a, **k)


class _Finish:
    def __init__(self):
        self.n = 0

    def finish(self):
        self.n += 1


# ---------------------------------------------------------------- HS-1


# ---------------------------------------------------------------- HS-2
class _Pred:
    def __init__(self, on, grip, cap_w=0.03, no_contact=None):
        self.on, self._grip = [on], [grip]
        self._eb_cap_w = cap_w
        if no_contact is not None:
            self._eb_no_contact = [no_contact]
        self.cfg = types.SimpleNamespace(cap_grasp_m=0.0)


def _inner(holding=None, caps=None, cap_xyz=(0.0, 0.0, 1.0), width=0.029):
    caps = caps or {}
    return types.SimpleNamespace(
        holding=lambda: holding, scene=types.SimpleNamespace(cid_of={"vial_a_obj": "vial_a", "bottle_obj": "bottle_b"}),
        handled=sorted(caps), env_index=0, P=lambda k: caps.get(k.split("/")[0]) if k.endswith("/ScrewCap") else None,
        pose=lambda n: (list(cap_xyz), [0, 0, 0, 1]), _finger_width=lambda: width)


def test_world_hold_names_the_held_item():
    from rua.isaac import observe as OB

    assert OB.world_hold(_inner("vial_a_obj"), [0, 0, 1]) == "vial_a"
    assert OB.world_hold(_inner("tool_spatula_bench"), [0, 0, 1]) == "tool_spatula_bench"   # tools keep the name actuate takes
    assert OB.world_hold(_inner(None), [0, 0, 1]) is None


def test_world_hold_cap_off_its_thread_in_the_hand():
    from rua.isaac import observe as OB

    inner = _inner(None, {"bottle_obj": _Pred(on=False, grip=True)}, cap_xyz=(0.0, 0.0, 1.01))
    assert OB.world_hold(inner, [0.0, 0.0, 1.0]) == "bottle_b:cap"
    assert OB.world_hold(inner, [0.3, 0.0, 1.0]) is None                     # the cap is not at the hand
    on = _inner(None, {"bottle_obj": _Pred(on=True, grip=True)}, cap_xyz=(0.0, 0.0, 1.0))
    assert OB.world_hold(on, [0.0, 0.0, 1.0]) is None                         # still on its thread: nothing carried


def test_world_hold_cap_needs_fingers_on_it_and_close_to_the_tcp():
    """12-13 (round 1213_0406 pt_btex rows 29, 32): the grip flag alone is no hold."""
    from rua.isaac import observe as OB

    far = _inner(None, {"bottle_obj": _Pred(on=False, grip=True)}, cap_xyz=(0.0, 0.0, 1.04))
    assert OB.world_hold(far, [0.0, 0.0, 1.0]) is None                        # 40 mm from the TCP
    shut = _inner(None, {"bottle_obj": _Pred(on=False, grip=True)}, cap_xyz=(0.0, 0.0, 1.0), width=0.0)
    assert OB.world_hold(shut, [0.0, 0.0, 1.0]) is None                       # fingers shut on nothing
    wide = _inner(None, {"bottle_obj": _Pred(on=False, grip=True)}, cap_xyz=(0.0, 0.0, 1.0), width=0.06)
    assert OB.world_hold(wide, [0.0, 0.0, 1.0]) is None                       # open far wider than the cap
    nopad = _inner(None, {"bottle_obj": _Pred(on=False, grip=True, no_contact=True)}, cap_xyz=(0.0, 0.0, 1.0))
    assert OB.world_hold(nopad, [0.0, 0.0, 1.0]) is None                      # the scene's pad test: not both pads on it
    pads = _inner(None, {"bottle_obj": _Pred(on=False, grip=True, no_contact=False)}, cap_xyz=(0.0, 0.0, 1.0))
    assert OB.world_hold(pads, [0.0, 0.0, 1.0]) == "bottle_b:cap"


def test_cap_held_rule():
    from rua.isaac import observe as OB

    ok = dict(on_thread=False, grip_on=True, opening_m=0.031, cap_width_m=0.03, dist_m=0.01)
    assert OB.cap_held_rule(**ok)
    assert not OB.cap_held_rule(**dict(ok, on_thread=True))
    assert not OB.cap_held_rule(**dict(ok, grip_on=False))
    assert OB.cap_held_rule(**dict(ok, opening_m=0.034))                       # width + 4 mm: still on the cap
    assert not OB.cap_held_rule(**dict(ok, opening_m=0.0345))
    assert not OB.cap_held_rule(**dict(ok, opening_m=0.017))                   # closed past the cap (< 0.6 x width)
    assert not OB.cap_held_rule(**dict(ok, dist_m=0.016))
    assert not OB.cap_held_rule(**dict(ok, pads_contact=False))
    assert OB.cap_held_rule(**dict(ok, pads_contact=True))
    assert OB.cap_held_rule(**dict(ok, cap_width_m=None, opening_m=0.05))       # width unknown: only 'not shut'
    assert not OB.cap_held_rule(**dict(ok, cap_width_m=None, opening_m=0.001))


def test_cap_count_view():
    from rua.isaac import observe as OB

    v = OB.cap_count_view(True, math.radians(45.0), math.radians(450.0), math.radians(360.0))
    assert v["cap_on"] and v["cap_count_deg"] == 45.0 and v["cap_needed_deg"] == 450.0 and "counter-clockwise" in v["cap_count_sense"]
    v = OB.cap_count_view(False, math.radians(-30.0), math.radians(450.0), math.radians(360.0))
    assert not v["cap_on"] and v["cap_count_deg"] == 30.0 and v["cap_needed_deg"] == 360.0 and v["cap_count_sense"].startswith("clockwise")
    assert OB.cap_count_view(True, -0.1, 1.0, 1.0)["cap_count_deg"] == 0.0


def test_cap_rules_in_play():
    from rua.isaac import observe as OB

    class P2:
        def __init__(self, on, tw, grip):
            self.on, self.twist, self._grip = [on], [tw], [grip]
            self.cfg = types.SimpleNamespace(unscrew_rad=math.pi, screw_rad=math.pi / 2)
    caps = {"bottle_obj": P2(True, 0.5, False), "vial_a_obj": P2(False, -0.2, True), "other_obj": P2(True, 0.0, False)}
    inner = types.SimpleNamespace(handled=sorted(caps), env_index=0, P=lambda k: caps.get(k.split("/")[0]),
                                  scene=types.SimpleNamespace(cid_of={"vial_a_obj": "vial_a", "bottle_obj": "bottle_b"},
                                                              containers={"bottle_b": "bottle_obj", "vial_a": "vial_a_obj"}))
    st = OB.cap_rules_in_play(inner, "bottle_b")
    assert [s["container"] for s in st] == ["bottle_b", "vial_a"]              # own first, then any gripped cap; ungripped others not
    assert st[0]["cap_gripped"] is False and abs(st[0]["cap_count_deg"] - math.degrees(0.5)) < 0.1
    assert st[1]["cap_on"] is False and st[1]["cap_needed_deg"] == 90.0
    assert [s["container"] for s in OB.cap_rules_in_play(inner, None)] == ["vial_a"]


# ---------------------------------------------------------------- HS-3


# ---------------------------------------------------------------- HS-4
def test_tool_caps_follow_the_strokes():
    assert api.episode_caps(None) == (api.MAX_PRIMITIVES, api.STEP_WALL_S)
    assert api.episode_caps(0) == (api.MAX_PRIMITIVES, api.STEP_WALL_S)
    n, w = api.episode_caps(104)
    assert n >= api.MAX_PRIMITIVES + 2 * 104 * 3 and w > api.STEP_WALL_S
    assert api.episode_caps(True) == (api.MAX_PRIMITIVES, api.STEP_WALL_S)


# ---------------------------------------------------------------- HS-5


# ---------------------------------------------------------------- HS-6
class _Sync:
    pass


def test_tool_taken_seen_without_actuate():
    from rua.isaac.tool_rua import ToolUse

    tu = object.__new__(ToolUse)
    held = {"v": False}
    tu.error, tu.ever_held, tu.name = None, False, "tool_spatula_bench"
    tu.inner = types.SimpleNamespace(held=lambda n: held["v"])
    tu.sample()
    assert tu.ever_held is False
    held["v"] = True
    tu.sample()
    held["v"] = False                                     # put back afterwards: it was taken
    tu.sample()
    assert tu.ever_held is True
