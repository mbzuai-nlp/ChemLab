"""12-19 (body terms): the success rules and the Franka-worded step facts of the skill packs, rendered offline (no simulator) with
fake scene objects, so that a test can compare what the model is told before and after a text change.

texts(body=None) -> {name: text}.  body None or 'franka_panda_2f': a session without an adapter (the Franka's RuaSession);
another body: a session whose `ad.name` is that body (host2's TwoHandSession).  franka_1219.json next to this file holds the
Franka's texts as they were BEFORE the body terms were introduced (captured 12-19 with this module against the unchanged packs)."""
from __future__ import annotations

import json
import math
import os
import sys
import types
from types import SimpleNamespace as NS

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE = os.path.join(HERE, "franka_1219.json")
FRANKA = "franka_panda_2f"


def _mod(name, **kw):
    m = types.ModuleType(name)
    for k, v in kw.items():
        setattr(m, k, v)
    return m


def _fake_matterix():
    """Stand-ins for the build's modules the fact builders import (their constants only)."""
    def _hold_update_cmd(*a):
        return None

    GC = _mod("matterix_tasks.chemlab_embodied.grasp_cmd", SHUT_M=0.004, RELEASE_M=0.003, HOLD_START_CONTACT=True, CLOSE_CMD_M=0.01,
              SQUEEZE_M=0.005, STOPPED_M=0.0005, HOLD_START_TOL_M=0.0015, CAP_LIFT=True, BODY_HOLD=True,
              _screw_cap_of=lambda ga: NS(cfg=NS(capture_radial_m=0.011)))
    GF = _mod("matterix_tasks.chemlab_embodied.grip_force", CAP_OPEN_GATE=True, CAP_SQUEEZE_GATE=True, CAP_SQUEEZE_CMD_M=0.004,
              CAP_OFF_M=0.006, CAP_TOUCH_FRAC=0.6)
    targets = {"k1": {"lo": 0.0, "travel": 0.002}, "k2": {"lo": 0.0}, "_x": {"lo": 0.0}}
    rects = {"k1": ([0, 1], ((0.0, 0.012), (0.0, 0.010))), "k2": ([0, 1], ((0.020, 0.032), (0.0, 0.010)))}
    G = _mod("matterix_tasks.chemlab_embodied.gestures", TIP_BLOCK_M=(0.0204, 0.0152), END_BEYOND_IK_M=0.0,
             _press_targets=lambda iid: targets, _footprint_rect=lambda t: rects["k1" if "travel" in t else "k2"])
    CVH = _mod("matterix_tasks.chemlab_embodied.cyl_valve_head", DIAMETER_M={"handwheel": 0.05, "knob": 0.04},
               joint_value=lambda inner, cid, part: 0.3, RIM_CENTRE_M=0.08, VALVE_BODY_TOP_M=0.06)
    SMO = _mod("matterix_tasks.chemlab_embodied.scene_more", cylinder_parts=lambda a: {"handwheel": (0.0, 0.0, 1.2), "knob": (0.1, 0.0, 1.1),
                                                                                       "knob_axis": (1.0, 0.0, 0.0)},
               cylinder_wheel_rim=lambda a: (0.06, 0.012))
    pkg = _mod("matterix_tasks.chemlab_embodied", grasp_cmd=GC, grip_force=GF, gestures=G, cyl_valve_head=CVH, scene_more=SMO)
    top = _mod("matterix_tasks", chemlab_embodied=pkg)
    caps = _mod("fake_caps_1219", _ARMED_HELD_NOWRITE=True)
    return {"matterix_tasks": top, "matterix_tasks.chemlab_embodied": pkg, "matterix_tasks.chemlab_embodied.grasp_cmd": GC,
            "matterix_tasks.chemlab_embodied.grip_force": GF, "matterix_tasks.chemlab_embodied.gestures": G,
            "matterix_tasks.chemlab_embodied.cyl_valve_head": CVH, "matterix_tasks.chemlab_embodied.scene_more": SMO,
            "fake_caps_1219": caps}


class _Inner:
    env_index = 0

    def __init__(self, cmd=True, agent="robot"):
        def _hold_update_cmd(*a):
            return None

        def _stock(*a):
            return None

        cfg = NS(grasp_pos=(0.0, 0.0, 0.03), capture_m=0.02, gripper_closed_m=0.07, axis_capture_height_m=0.05, rim_capture=True,
                 release_open_m=0.004)
        self.ga = NS(cfg=cfg, _hold_update=_hold_update_cmd if cmd else _stock, _suspend_start=True, _shut_m=0.003)
        Cap = type("ScrewCap", (), {"__module__": "fake_caps_1219"})
        pr = Cap()
        pr.cfg = NS(gripper_closed_m=0.075, unscrew_rad=2 * math.pi, screw_rad=math.pi, cap_grasp_m=0.01, grasp_radial_m=0.012,
                    grasp_radius_m=0.02, capture_radial_m=0.008, capture_axial_m=0.015, capture_tilt_rad=math.radians(20.0),
                    thread_start_m=0.004, thread_torque_nm=0.1, seat_rot=(0.0, 0.0, 0.0, 1.0), seat_pos=(0.0, 0.0, 0.1), agent=agent)
        pr._eb_held_gate, pr._eb_cap_w = True, 0.03
        pr.on, pr.twist = [True], [1.0]
        self.pr = pr
        self.env = NS(cfg=NS(sim=NS(enable_scene_query_support=True)))
        self.scene = NS(containers={"jar_1": "jar_1"}, cid_of={"other_1": "beaker_2"}, cylinders={"cyl_1": ("asset_cyl", "S3")},
                        cylinder_pose=lambda cid: ((1.0, 2.0, 0.0), 0.3), assets={})

    def P(self, path):
        if path.endswith("/GraspAttach"):
            return self.ga
        if path.endswith("/ScrewCap"):
            return self.pr
        return None

    def pose(self, n):
        return np.array([0.5, 0.1, 0.9]), np.array([0.0, 0.0, 0.0, 1.0])

    def holding(self):
        return "other_1"

    def held(self, n):
        return False

    def where(self, n):
        return None, "the bench", {}

    def tilt_deg(self, q):
        return 0.0


def _sess(body, inner):
    s = NS(inner=inner, step={"gesture": {"keys": ["k1"]}, "instrument": "panel_1"},
           _press_tools=lambda: [("rod_1", "rod_1", {"name_en": "press rod", "size_m": [0.1, 0.006, 0.006], "press_tip_r_m": 0.002})])
    if body not in (None, FRANKA):
        s.ad = NS(name=body)
    return s


def texts(body=None) -> dict:
    """Every text this module covers, for one body."""
    from rua import skills as SK
    from rua.isaac import observe as OB

    saved = {k: sys.modules.get(k) for k in _fake_matterix()}
    sys.modules.update(_fake_matterix())
    orig_T = OB.T_world_base
    OB.T_world_base = lambda inner: np.eye(4)
    out = {}
    try:
        from rua.skills.pick import facts as PK
        from rua.skills.press import facts as PR
        from rua.skills.uncap import facts as UC
        from rua.skills.valve import facts as VF

        for n in SK.NAMES:
            out[f"success_template:{n}"] = _success_template(n, body)
            if body in (None, FRANKA):
                from rua.xh import facts as F

                out[f"check_text:{n}"] = F.check_text(n)
        for cmd in (True, False):
            s = _sess(body, _Inner(cmd=cmd))
            out[f"pick.hold_facts:cmd={cmd}"] = "\n".join(PK._hold_facts(s, "jar_1", "jar_1"))
            out[f"pick._pick:cmd={cmd}"] = "\n".join(PK._pick(s, "jar_1"))
        s = _sess(body, _Inner())
        out["press._press"] = "\n".join(PR._press(s, {"keys": ["k1"]}, "panel_1"))
        out["press.PRESS_TOOL_RULE"] = PR.PRESS_TOOL_RULE
        out["uncap._thread_facts"] = "\n".join(UC._thread_facts(s, "jar_1", s.inner.pr, s.inner.pr.cfg))
        s.inner.pr.on = [False]
        out["uncap._thread_facts:off"] = "\n".join(UC._thread_facts(s, "jar_1", s.inner.pr, s.inner.pr.cfg))
        out["uncap.cap_rule_behaviour:nowrite"] = "\n".join(UC.cap_rule_behaviour_facts(0.075, 20.0, True, 0.004))
        out["uncap.cap_rule_behaviour:write"] = "\n".join(UC.cap_rule_behaviour_facts(0.075, 20.0, False, 0.004))
        out["uncap.count_rule"] = "\n".join(UC.count_rule_facts(360.0, 180.0, ["a gate"], True))
        out["valve._cylinder_step:valve"] = "\n".join(VF._cylinder_step(s, {"sense": 1}, ["cyl_1"], "valve"))
        out["valve._cylinder_step:regulator"] = "\n".join(VF._cylinder_step(s, {"sense": -1}, ["cyl_1"], "regulator"))
    finally:
        OB.T_world_base = orig_T
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return out


def _success_template(n, body):
    from rua import skills as SK

    if body in (None, FRANKA):
        return SK.success_text(n)
    return SK.success_text(n, body)


if __name__ == "__main__":
    with open(FIXTURE, "w", encoding="utf-8") as f:
        json.dump(texts(), f, indent=1, ensure_ascii=False, sort_keys=True)
    print("wrote", FIXTURE)
