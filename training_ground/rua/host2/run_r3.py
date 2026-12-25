"""Round-3 coupling smokes of host2 (no model): the driver acts like a sensible agent - it picks the station position, the hand, via
points above / in front, and retries up to MAX_TRIES times with another choice.  Nothing about the scene, its rules or its judges is
changed; every outcome is recorded as it came, with what was hit (outcome 'hit', PhysX's contact report, host2 session._hits).
Not a scripted program for training: the log in rua/host2/checks/ is the only artefact.

    python -m rua.host2.run_r3 PORT BODY stand|press|pick|launch

  stand   l4_gc_calibration_curve_1/1/base   5 s still, tuck, base along the line, base to the storage station (re-watch), back
  press   l4_dls_sol_1/2/press               the step's key (key_door_left), then key_door_right; the scene's press rule judges
  pick    l4_aw_target_1/7/pick              bottle_100ml_1 loose on bench_pad:P3 (the step's own target); the step's pick rule judges
  launch  l4_gc_calibration_curve_1/2/pick   round 2's G1-D try 1 repeated action for action (the body was thrown after the close)
"""
from __future__ import annotations

import json
import os
import math
import sys
import time
from pathlib import Path

from rua.host2.client import HostError
from rua.host2.run_milestones import CHECKS, Run

MAX_TRIES = 8
KEEP = ("control", "status", "reason", "steps", "sim_s", "message", "pos_err_mm", "rot_err_deg", "peak_force_n", "depth_m", "travel_m",
        "stop", "holding", "base_err_mm", "station", "u_m", "v_m", "contact", "opening_m", "fingers_stopped", "held", "hit", "hit_peak", "watched",
        "contact_on", "contact_force_n")
G1D, H2 = "unitree_g1d_dex3", "unitree_h2plus"


class R3(Run):
    fresh = True

    def act(self, a):
        t = time.time()
        try:
            r = self.c.post("/rua/act", {"ep": self.ep, "action": a})
        except HostError as e:
            self.rec["actions"].append({"action": a, "error": e.body, "wall_s": round(time.time() - t, 1)})
            print("ACT ERROR", a.get("control"), str(e.body)[:300], flush=True)
            self.over = self.over or (isinstance(e.body, dict) and e.body.get("error") == "EPISODE_OVER")
            return None
        o = r["outcome"]
        self.state = r["state"]
        self.over = bool((self.state.get("episode") or {}).get("over") or self.state.get("over"))
        self.rec["actions"].append({"try": self.try_no, "action": a, "outcome": {k: o.get(k) for k in KEEP if k in o},
                                    "wall_s": round(time.time() - t, 1), "base": (self.state.get("base") or {}).get("pose_world"),
                                    "balance": self.state.get("balance")})
        print(a["control"], json.dumps(self.rec["actions"][-1], default=str)[:700], flush=True)
        return o

    def hand(self, h):
        return list(self.state["hands"][h]["xyz"])

    def check(self):
        try:
            return self.c.post("/rua/check", {"ep": self.ep}).get("readout")
        except HostError as e:
            return {"error": str(e.body)[:300]}


def ok(o):
    return bool(o) and o.get("status") == "reached"


def new_episode(R, sid):
    if R.ep:
        try:
            R.c.post("/rua/close", {"ep": R.ep})
        except HostError:
            pass
    R.ep = None
    r = R.c.post("/rua/reset", {"step_task": sid})
    R.ep, R.state, R.over, R.fresh = r["ep"], r["state"], False, True
    R.rec.setdefault("resets", []).append({"step": sid, "ep": R.ep, "t": time.strftime("%H:%M:%S"), "swap": r["reset"].get("swap")})
    print("reset", sid, R.ep, flush=True)
    return r


def items(R):
    return R.c.post("/rua/x/items", {"ep": R.ep})


def lift_then_tuck(R):
    """Recovery between tries: each hand straight up 0.10 m (no orientation asked; before opening, so the fingers do not open
    against the bench top), open, back to a ready point near the chest (0.20 m forward, 0.25 m to its side, 1.05 m up), then tuck
    (straight from a hand low over the bench, the tuck's joint path took the fingers through the bench top: r3 G1-D press try 5)."""
    for h in ("left", "right"):
        x, y, z = R.hand(h)
        R.act({"control": "move", "max_steps": 600, "hand": h, "xyz": [x, y, z + 0.10], "use": "arm"})
        R.act({"control": "hand", "hand": h, "shape": "power", "value": 1.0})
        R.act({"control": "move", "max_steps": 600, "hand": h, "xyz": [0.20, 0.25 if h == "left" else -0.25, 1.05], "use": "arm"})
    o = R.act({"control": "tuck", "hand": "both"})
    return ok(o)


def ready(R, side, roll, z_up=1.0, z=1.05, x_ready=None, y_ready=0.22, use="whole"):
    """The body checks' own 'ready' (rua/bodies/<body>/checks/primitives_check.py): straight up beside the body with the hand levelled,
    then forward over the bench's front edge."""
    sy = 1.0 if side == "left" else -1.0
    x0, y0, z0 = R.hand(side)
    if z0 < z_up - 0.05:
        R.act({"control": "move", "max_steps": 600, "hand": side, "xyz": [x0, y0, z_up], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": roll, "use": "arm"})
    return R.act({"control": "move", "max_steps": 600, "hand": side, "xyz": [x_ready, y_ready * sy, z], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": roll, "use": use})


# ------------------------------------------------------------------------------------------------------------------------- stand
def run_stand(R):
    R.try_no = 0
    new_episode(R, "l4_gc_calibration_curve_1/1/base")
    R.rec["rest_contact"] = {h: (R.state["hands"].get(h) or {}).get("finger_contact") for h in ("left", "right")}
    if R.body == G1D:
        R.rec["rest_drift_lab"] = R.c.post("/rua/x/rest_drift", {"ep": R.ep, "seconds": 5.0})
        print("rest_drift", json.dumps(R.rec["rest_drift_lab"])[:500], flush=True)
    n = 300 if R.body == G1D else 125
    b0 = (R.state.get("base") or {}).get("pose_world")
    R.act({"control": "hold", "steps": n})
    R.act({"control": "hold", "steps": n})
    R.rec["stand_5s"] = {"base_before": b0, "base_after": (R.state.get("base") or {}).get("pose_world"), "balance": R.state.get("balance")}
    R.act({"control": "tuck", "hand": "both"})
    u = float((R.state.get("base") or {}).get("u_m") or 0.0)
    R.act({"control": "base", "station": "bench", "u_m": round(u + 0.30, 3)})
    o = R.act({"control": "base", "station": "storage", "u_m": 0.0})
    R.rec["second_station"] = {"outcome": o and {k: o.get(k) for k in KEEP if k in o}}
    R.act({"control": "hold", "steps": n})
    if ok(o):
        R.act({"control": "base", "station": "bench", "u_m": 0.0})
    R.rec["readout"] = R.check()


def run_stand2(R):
    """The second station without driving through furniture: the stations lie one behind the other on one axis, so the straight
    way from the bench to the storage line crosses the storage table (round 3 stand: stopped by post_place_bench_storage).  As an
    agent would: along the bench line past the tables' ends, across to the storage line at that u, then along it to u 0."""
    R.try_no = 0
    new_episode(R, "l4_gc_calibration_curve_1/1/base")
    ext = {}
    for n in ("post_place_bench_storage", "post_place_bench_bench"):
        try:
            ext[n] = R.c.post("/rua/x/item", {"ep": R.ep, "name": n})
        except HostError as e:
            ext[n] = {"error": str(e.body)[:200]}
    R.rec["tables"] = ext
    ends = [abs(v["u_m"]) + v["size"][1] / 2 for v in ext.values() if "u_m" in v]
    u_det = round((max(ends) if ends else 2.0) + 0.45, 3)
    R.rec["detour_u_m"] = u_det
    print("tables", json.dumps(ext)[:400], "detour u", u_det, flush=True)
    R.act({"control": "tuck", "hand": "both"})
    legs = [("bench", u_det), ("storage", u_det), ("storage", 0.0)]
    R.rec["legs"] = []
    for st, u in legs:
        if R.over:
            break
        o = R.act({"control": "base", "station": st, "u_m": u})
        R.rec["legs"].append({"station": st, "u_m": u, "outcome": o and {k: o.get(k) for k in KEEP if k in o}})
        if not ok(o):
            break
    R.rec["readout"] = R.check()


# ------------------------------------------------------------------------------------------------------------------------- press
def press_try(R, key_name, hand, finger, du, ready_z, extra=None):
    """One press try: tuck, base to the key's u (+ du), the hand up and over to a point above / in front of the key, press."""
    if R.try_no > 1 and not R.fresh:
        ok_ = lift_then_tuck(R)
    else:
        ok_ = ok(R.act({"control": "tuck", "hand": "both"})) or lift_then_tuck(R)
    if not ok_:
        return {"stage": "tuck"}
    R.fresh = False
    k = R.c.post("/rua/x/keys", {"ep": R.ep})
    st = k["station"]
    o = R.act({"control": "base", "station": st, "u_m": round(k["keys"][key_name]["u_m"] + du, 4)})
    if not ok(o):
        return {"stage": "base", "hit": o and o.get("hit")}
    key = R.c.post("/rua/x/keys", {"ep": R.ep})["keys"][key_name]
    p, ax = key["xyz"], key["axis"]
    sy = 1.0 if hand == "left" else -1.0
    x0, y0, z0 = R.hand(hand)
    R.act({"control": "move", "max_steps": 600, "hand": hand, "xyz": [x0, y0, max(z0 + 0.05, ready_z)], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": 0, "use": "arm"})
    above = [p[0] - ax[0] * 0.10, p[1] - ax[1] * 0.10, p[2] - ax[2] * 0.10 + 0.05]
    o = R.act({"control": "move", "max_steps": 600, "hand": hand, "xyz": above})
    if not ok(o):
        R.rec.setdefault("press_notes", []).append({"try": R.try_no, "via_failed": o and {k: o.get(k) for k in KEEP if k in o}})
    o = R.act({"control": "press", "hand": hand, "xyz": p, "axis": ax, "finger": finger, **(extra or {})})
    return {"stage": "press", "outcome": o and {k: o.get(k) for k in KEEP if k in o}, "key": key, "sy": sy}


def press_both_try(R, keys, hand, finger, extra=None):
    """Both keys of the step from one base stand (the keys are 0.149 m apart on the balance's front): base once to the middle
    of the two keys, then for each key the hand to a point 0.10 m back along its press axis and 0.05 m up, press, and back to
    that point.  Fewer primitives than a base move per key: the step's 900 s of primitive wall time holds both presses."""
    ok_ = ok(R.act({"control": "tuck", "hand": "both"})) or lift_then_tuck(R)
    if not ok_:
        return {"stage": "tuck"}
    k = R.c.post("/rua/x/keys", {"ep": R.ep})
    u_mid = round(sum(k["keys"][n]["u_m"] for n in keys) / len(keys), 4)
    o = R.act({"control": "base", "station": k["station"], "u_m": u_mid})
    if not ok(o):
        return {"stage": "base", "hit": o and o.get("hit")}
    kk = R.c.post("/rua/x/keys", {"ep": R.ep})["keys"]
    x0, y0, z0 = R.hand(hand)
    R.act({"control": "move", "max_steps": 600, "hand": hand, "xyz": [x0, y0, max(z0 + 0.05, 1.05)], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": 0, "use": "arm"})
    out = {"stage": "press", "u_mid": u_mid, "presses": []}
    for n in keys:
        p, ax = kk[n]["xyz"], kk[n]["axis"]
        via = [p[0] - ax[0] * 0.10, p[1] - ax[1] * 0.10, p[2] - ax[2] * 0.10 + 0.05]
        R.act({"control": "move", "max_steps": 600, "hand": hand, "xyz": via})
        o = R.act({"control": "press", "hand": hand, "xyz": p, "axis": ax, "finger": finger, **(extra or {})})
        out["presses"].append({"key": n, "outcome": o and {k_: o.get(k_) for k_ in KEEP if k_ in o}})
        R.act({"control": "move", "max_steps": 600, "hand": hand, "xyz": via})
    return out


def run_press(R):
    sid = "l4_dls_sol_1/2/press"
    new_episode(R, sid)
    R.rec["keys"] = R.c.post("/rua/x/keys", {"ep": R.ep})
    plans = []
    two = R.body == G1D                                  # the G1-D presses with index or middle; the H2 Plus with the index only
    for key_name in ("key_door_left", "key_door_right"):
        y = R.rec["keys"]["keys"][key_name]["xyz"][1]
        near = "left" if y > 0 else "right"
        far = "right" if near == "left" else "left"
        plans += [(key_name, near, "index", 0.0, 1.05, None),
                  (key_name, near, "middle" if two else "index", 0.0, 1.15, {"depth_m": 0.02}),
                  (key_name, near, "index", -0.08 if near == "left" else 0.08, 1.10, {"depth_m": 0.02}),
                  (key_name, far, "index", 0.0, 1.10, None)]
    R.rec["tries"] = []
    if os.environ.get("R3_PRESS_BOTH", "1") == "1":         # first: both keys from one stand, with the hand nearer the keys
        both = ("key_door_left", "key_door_right")
        for R.try_no, (hand, extra) in enumerate((("right", None), ("right", {"depth_m": 0.02}), ("left", None)), 1):
            if R.try_no > 1:
                new_episode(R, sid)
            print(f"--- press try {R.try_no}: both keys from the middle, {hand} index {extra}", flush=True)
            res = press_both_try(R, both, hand, "index", extra)
            ro = R.check()
            res.update(plan={"keys": both, "hand": hand, "finger": "index", "extra": extra, "from": "middle"}, readout=ro)
            R.rec["tries"].append(res)
            R.rec["keys_ever_pressed"] = sorted(set(R.rec.get("keys_ever_pressed", [])) | set((ro or {}).get("keys_pressed") or []))
            print("readout", json.dumps(ro, default=str)[:600], flush=True)
            if (ro or {}).get("success"):
                R.rec["completed"] = True
                R.rec["key_press_completed"] = True
                return
        new_episode(R, sid)
    done, got = False, set()                             # the step asks for both keys: once a key reads pressed, go on to the next
    first = len(R.rec["tries"]) + 1                    # at most MAX_TRIES tries in all, the both-keys tries included
    for R.try_no, (key_name, hand, finger, du, rz, extra) in enumerate(plans[:MAX_TRIES - first + 1], first):
        if key_name in got:
            continue
        if R.over:
            new_episode(R, sid)
            got = set()
        print(f"--- press try {R.try_no}: {key_name} {hand} {finger} du {du} ready_z {rz} {extra}", flush=True)
        res = press_try(R, key_name, hand, finger, du, rz, extra)
        ro = R.check()
        res.update(plan={"key": key_name, "hand": hand, "finger": finger, "du": du, "ready_z": rz, "extra": extra}, readout=ro)
        R.rec["tries"].append(res)
        print("readout", json.dumps(ro, default=str)[:600], flush=True)
        got |= set((ro or {}).get("keys_pressed") or [])
        R.rec.setdefault("keys_ever_pressed", [])
        R.rec["keys_ever_pressed"] = sorted(set(R.rec["keys_ever_pressed"]) | got)
        if (ro or {}).get("success"):
            done = True
            break
    R.rec["completed"] = done                            # the step's own success (both keys)
    R.rec["key_press_completed"] = bool(R.rec.get("keys_ever_pressed"))


# ------------------------------------------------------------------------------------------------------------------------- pick
def g1d_grasp(R, it, side, use):
    """The G1-D check's side grasp (checks/primitives_check.py side_grasp): palm facing the item, fingers forward, from its side."""
    from rua.bodies.unitree_g1d_dex3 import spec as S

    sy = 1.0 if side == "left" else -1.0
    roll = 90.0 if side == "right" else -90.0
    c, sz = it["center"], it["size"]
    r = max(sz[0], sz[1]) / 2
    zg = it["bottom_z"] + max(sz[2] / 2, 0.055)
    off = r + S.PALM_FACE_M
    x_ready = S.CHASSIS_FRONT_X_M + 0.06 + 0.10
    pose = {"yaw_deg": 0, "pitch_deg": 0, "roll_deg": roll, "use": use}
    R.act({"control": "hand", "hand": side, "shape": "power", "value": 1.0})
    ready(R, side, roll, x_ready=x_ready)
    R.act({"control": "move", "max_steps": 600, "hand": side, "xyz": [c[0], c[1] + sy * (off + 0.07), zg + 0.06], **pose})
    R.act({"control": "move", "max_steps": 600, "hand": side, "xyz": [c[0], c[1] + sy * (off + 0.07), zg], **pose})
    o = R.act({"control": "move", "max_steps": 600, "hand": side, "xyz": [c[0], c[1] + sy * (off + 0.003), zg], **pose})
    R.act({"control": "hand", "hand": side, "shape": "power", "value": -1.0})
    R.act({"control": "move", "max_steps": 600, "hand": side, "xyz": [c[0], c[1] + sy * (off + 0.003), zg + 0.10], **pose})
    return o


def h2_grasp(R, it, side, use):
    """The H2 Plus check's side grasp (checks/primitives_check.py grasp_side): low stance, palm facing inwards, thumb up."""
    import numpy as np

    from rua.bodies.unitree_h2plus import session as SES
    from rua.bodies.unitree_h2plus import spec as S

    sg = 1.0 if side == "right" else -1.0
    roll = 90.0 * sg
    R.act({"control": "posture", "height_m": 0.96})
    c, sz = it["center"], it["size"]
    r = max(sz[0], sz[1]) / 2
    zg = it["bottom_z"] + max(sz[2] / 2, S.HAND_BELOW_GRASP_POINT_M + 0.004) + float(os.environ.get("R3_H2_ZUP", "0"))
    H = SES.euler_H(0, 0, roll)
    g = np.array([c[0], c[1], zg]) - H @ SES.R_REF @ ((r - S.GRASP_REF_RADIUS_M) * np.array([1.0, 0.0, 1.0]))
    back = H @ SES.R_REF @ np.array([-(S.THUMB_OUT_OPEN_POWER_M + 0.03), 0.0, 0.0])
    ang = {"yaw_deg": 0, "pitch_deg": 0, "roll_deg": roll}
    R.act({"control": "hand", "hand": side, "shape": "power", "value": 1.0})
    R.act({"control": "move", "max_steps": 600, "hand": side, "xyz": [0.10, -0.25 * sg, 1.10], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": 0})
    R.act({"control": "move", "max_steps": 600, "hand": side, "xyz": [float(v) for v in g + back + [0, 0, 0.12]], **ang})
    o = R.act({"control": "move", "max_steps": 600, "hand": side, "xyz": [float(v) for v in g + back], **ang})
    if not ok(o):                                        # no plunge from above the item when its side point is not reached
        return o
    o = R.act({"control": "move", "max_steps": 600, "hand": side, "xyz": [float(v) for v in g], **ang})
    R.act({"control": "hand", "hand": side, "shape": "power", "value": -1.0})
    lift = float(os.environ.get("R3_H2_LIFT", "0.10"))
    R.act({"control": "move", "max_steps": 600, "hand": side, "xyz": [float(v) for v in g + [0, 0, lift]], **ang})
    pull = float(os.environ.get("R3_H2_PULL", "0"))        # out of a shelf compartment: lift a little, then straight back
    if pull:
        R.act({"control": "move", "max_steps": 600, "hand": side, "xyz": [float(v) for v in g + [-pull, 0, lift]], **ang})
    return o


def run_pick(R):
    sid = os.environ.get("R3_PICK_STEP", "l4_aw_target_1/7/pick")
    target = os.environ.get("R3_PICK_TARGET", "bottle_100ml_1")
    R.rec["pick_step"], R.rec["pick_target"] = sid, target
    if os.environ.get("R3_ATTACH_EP"):                   # go on in the open episode of a stopped run (its reset replays 6 steps: ~46 min)
        R.ep, R.over, R.fresh = os.environ["R3_ATTACH_EP"], False, False
        R.rec.setdefault("resets", []).append({"step": sid, "ep": R.ep, "attached": True, "t": time.strftime("%H:%M:%S")})
        R.act({"control": "tuck", "hand": "both"})
    else:
        new_episode(R, sid)
    its = items(R)
    R.rec["items_at_start"] = [{k: i[k] for k in ("name", "center", "size", "where")} for i in its["items"]][:60]
    t0 = [i for i in its["items"] if i["name"] == target]
    R.rec["target"] = t0[0] if t0 else None
    if not t0:
        R.rec["error"] = f"{target} not among the station's items"
        return
    plans = [(0.0, "right", "whole"), (0.0, "left", "whole"), (0.05, "right", "whole"), (-0.05, "left", "whole"),
             (0.0, "right", "arm"), (0.10, "right", "whole"), (-0.10, "left", "whole"), (0.0, "left", "arm")]
    if os.environ.get("R3_PICK_PLANS"):                  # a later run's plans: [[du, hand, use, v_m | null], ...]
        plans = [tuple(p) for p in json.loads(os.environ["R3_PICK_PLANS"])]
    first = int(os.environ.get("R3_FIRST_TRY", "1"))
    R.rec["tries"] = []
    done = False
    for R.try_no, (du, side, use, *vv) in enumerate(plans[:MAX_TRIES - first + 1], first):
        v_m = vv[0] if vv else None
        if R.over:
            new_episode(R, sid)
        print(f"--- pick try {R.try_no}: du {du} {side} {use}", flush=True)
        o = R.act({"control": "tuck", "hand": "both"})
        if not ok(o) and not lift_then_tuck(R):
            R.rec["tries"].append({"try": R.try_no, "stage": "tuck"})
            continue
        its = items(R)
        it = [i for i in its["items"] if i["name"] == target][0]
        o = R.act({"control": "base", "station": its["station"], "u_m": round(it["u_m"] + du, 4), **({"v_m": v_m} if v_m is not None else {})})
        if not ok(o):
            R.rec["tries"].append({"try": R.try_no, "stage": "base", "hit": o and o.get("hit")})
            continue
        it = [i for i in items(R)["items"] if i["name"] == target][0]
        R.c.post("/rua/x/pick_check", {"ep": R.ep, "name": target, "mark": True})
        ap = (g1d_grasp if R.body == G1D else h2_grasp)(R, it, side, use)
        rule = R.c.post("/rua/x/pick_check", {"ep": R.ep, "name": target})
        ro = R.check()
        R.rec["tries"].append({"try": R.try_no, "plan": {"du": du, "hand": side, "use": use, "v_m": v_m}, "item": it, "approach": ap and {k: ap.get(k) for k in KEEP if k in ap},
                               "pick_rule": rule, "readout": ro})
        print("pick_rule", json.dumps(rule, default=str)[:500], flush=True)
        print("readout", json.dumps(ro, default=str)[:500], flush=True)
        if (ro or {}).get("success") or (rule or {}).get("success"):
            done = True
            R.rec["held_after"] = {h: R.state["hands"][h].get("holding") for h in ("left", "right")}
            break
        lift_then_tuck(R)
    R.rec["completed"] = done
    if done:
        try:
            for i in items(R)["items"]:
                if i["name"] in ("pipette", "tool_pipette_bench", "tool_pipette10_bench", "tool_pipette200_bench"):
                    R.rec["pipette_in_reach"] = i
        except HostError:
            pass


# ------------------------------------------------------------------------------------------------------------------------ launch
def run_launch(R):
    """Round 2's G1-D pick try 1, action for action (rua/host2/checks/unitree_g1d_dex3_pick_try1.json), after the base change; items and
    the body watched before and after."""
    R.try_no = 0
    src = json.loads((CHECKS / "unitree_g1d_dex3_pick_try1.json").read_text())
    new_episode(R, src["step"])
    before = None
    R.rec["source_actions"] = [a["action"] for a in src["actions"]]
    for a in R.rec["source_actions"]:
        if a["control"] == "actuate":
            continue
        R.act(a)
        if a["control"] == "base":                 # items compared in the action frame from here on (the base no longer moves)
            before = {i["name"]: i for i in items(R)["items"]}
        if R.over:
            break
    before = before or {}
    after = {i["name"]: i for i in items(R)["items"]}
    moved = []
    for n, i in before.items():
        if n in after:
            d = math.dist(i["center"], after[n]["center"])
            if d > 0.02:
                moved.append({"name": n, "moved_m": round(d, 4), "from": i["center"], "to": after[n]["center"]})
    R.rec["items_moved_over_2cm_action_frame"] = moved
    R.rec["base_track"] = [a.get("base") for a in R.rec["actions"]]
    R.rec["readout"] = R.check()


def main(argv):
    port, body, which = int(argv[0]), argv[1], argv[2]
    R = R3(port, body, f"r3_{which}{os.environ.get('R3_TAG', '')}")
    R.try_no, R.over = 0, False
    try:
        globals()["run_" + which](R)
    except Exception as exc:  # noqa: BLE001
        import traceback

        R.rec["error"] = f"{type(exc).__name__}: {exc}"[:1500]
        R.rec["traceback"] = traceback.format_exc()[-2000:]
        print("ERROR", R.rec["error"], flush=True)
    finally:
        R.save()


if __name__ == "__main__":
    main(sys.argv[1:])
