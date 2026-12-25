"""The gas lines' tube ends (connect / disconnect) in a lab room, for a body with hands.

What exists and is reused: the build's tube ends (plugin_acts_stub: Swagelok SS-T2-S-028 tube, 3.175 mm OD, 60 mm, nut SS-202-1; one per port
frame of a station, lying on a LabUtopia placement pad), its port frames (PORTS / port_pose, e.g. the Parr 4591's gas inlet), its seat test
(seat_error / seated_ok), its thread joint (_joint_on) and the judge of rua/isaac/plugin_rua.py (PlugIn: read-out, facts).

What was missing in a room:
  1. the pad and its tube ends ride no unit's anchor, so room/place.py parked them outside the room (lab 5: 70 m from the reactor), and their
     rest places (scene.stub_homes) stayed in the build's frame.  place(): the pad goes on the room's bench top beside the instrument whose
     ports the tube ends serve (the port's side first, the nearest free stretch), the tube ends on it in the build's row, each standing on
     its nut's face with the tube up (the build's other rest of a tube end, its "side" grip mode); the rest places are measured there.
     Only in a task whose inventory has "tube_ends": true (lab 5 Parr, lab 3 CuO: the tasks with connect / disconnect verbs).
  2. the judge's two hooks (the pinch that holds a tube end, the seat at the release) were called by the one-arm session's gripper command
     only.  PlugIn2: the same two rules read from the hand interface every step of the body (HandBody.gripped / opening), no body named:
       hold  - the thumb and one more finger of a hand press on a tube end and the hand's measured opening is within the build's tolerance of
               the tube's diameter (max(1.5 mm, 10 %) of 3.175 mm; on the nut it does not hold): the scene's hand - tube joint (as the build's
               _grip_on: the friction of a 3 mm tube between pads is not simulated);
       let go - that hand's opening has grown OPEN_M over the opening at the hold: the build's seat test where the tube end is now, then the
               thread's joint or nothing (PlugIn.on_open, unchanged).
"""
from __future__ import annotations

import math
import re

import numpy as np

OPEN_M = 0.003          # the hand let go of a tube end: its measured opening this much above the opening at the hold
PAD_FRONT_M = 0.035     # the pad's front edge behind the station's bench line (the room's task pads stand 25 to 45 mm behind it)
PAD_GAP_M = 0.05        # free bench between the pad and an instrument's box
ITEM_CLEAR_M = 0.08     # ... and between the pad and any other scene body's origin
STATE = {"placed": None}
ENV = "HOST2_TUBE_ENDS"   # 1 (default; rua/rl_lab/host_up.sh) = as this file says; 0 = the lab as it was: the tube ends stay parked where the build put them, the build's judge unread


def enabled() -> bool:
    """The switch and the open task's inventory ("tube_ends": true)."""
    import os

    from . import carrier as _Cr

    return os.environ.get(ENV, "1") != "0" and bool((_Cr.STATE.get("inv") or {}).get("tube_ends"))


def _PAS():
    from matterix_tasks.chemlab_embodied import plugin_acts_stub as PAS

    return PAS


# ---------------------------------------------------------------------------------------------------------------- the place in the room
def _stage():
    import isaaclab.sim as sim_utils

    return sim_utils.get_current_stage()


def _box_w(inner, name):
    """World box (lo, hi) of a scene entity's prim (its spawn pose: instruments do not move)."""
    from pxr import Usd, UsdGeom

    prim = _stage().GetPrimAtPath(str(inner.env.scene[name].cfg.prim_path).replace("env_.*", "env_0"))
    r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(prim).ComputeAlignedRange()
    return np.array(r.GetMin(), float), np.array(r.GetMax(), float)


def _write(inner, name, p, q_xyzw):
    """The scene's kinematic write (root pose + zero velocity), env frame, as the build's own (god_assist._write_pose)."""
    import torch

    env = inner.env
    dev, o0 = env.device, env.scene.env_origins[0]
    ids = torch.arange(1, device=dev)
    with torch.inference_mode():
        o = env.scene[name]
        o.write_root_link_pose_to_sim_index(root_pose=torch.tensor([[p[0] + float(o0[0]), p[1] + float(o0[1]), p[2] + float(o0[2]), *q_xyzw]],
                                                                   dtype=torch.float32, device=dev), env_ids=ids)
        o.write_root_link_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=dev), env_ids=ids)


def _qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def _standing(room) -> list:
    """[(name, lo, hi)] (world) of what stands in the room itself: its instruments, storage units and props (the layout's own list, as the search of room/spots.py takes it).
    plan() knew the boxes of the TASK's instruments and the middle points of its small things only; with two pads near the hose ends' old place it went on to the next free
    stretch and found one inside lab 5's freeze dryer (18.256, 0.853: 125 mm deep in it), and the solver threw all four ends 36 to 109 mm in the first second."""
    from .tables import aabb_of

    dress, out = set(room.stage_children("Dressing")), []
    for it in room.layout.get("items") or []:
        if it.get("kind") in ("inst", "sto") or (it.get("kind") == "prop" and it.get("name") not in dress):
            lo, hi = aabb_of(it["M"], it["bmin"], it["bmax"])
            out.append((it.get("name"), np.asarray(lo, float), np.asarray(hi, float)))
    return out


def _in_standing(c, half, z, standing) -> str | None:
    """the standing thing a pad of half width `half` round c (world xy) on a surface at z would be in (its lowest 100 mm), by more than 1 mm; None: it stands free"""
    for name, lo, hi in standing:
        if lo[2] < z + 0.10 and hi[2] > z + 0.005 and all(lo[i] + 1e-3 < c[i] + half and c[i] - half < hi[i] - 1e-3 for i in (0, 1)):
            return str(name)
    return None


def plan(inner, room) -> dict:
    """{pad: {"at": [x, y, z], "beside": iid, "axis": [ax, ay], "stubs": {name: (pos, quat xyzw)}}} in the env frame: nothing is written."""
    from rua.host2 import scene as SC

    from . import place as PL

    PAS, scene = _PAS(), inner.scene
    homes = getattr(scene, "stub_homes", None) or {}
    poses = getattr(getattr(scene, "built", None), "poses", None) or {}
    if not homes or room is None:
        return {}
    sts = SC.stations(inner)
    eo = np.array(SC.env_origin(inner), float)
    half = 0.5 * float(PAS.PAD_M)
    others = {}
    for k in inner.env.scene.keys():
        if k in homes or k.startswith("stub_pad_") or "robot" in k:
            continue
        try:
            others[k] = np.array([float(c) for c in inner.pose(k)[0]], float) + eo
        except Exception:  # noqa: BLE001
            continue
    inst = set((getattr(scene, "instruments", {}) or {}).keys())
    boxes = {}
    standing = _standing(room)
    out, taken = {}, []
    for st, iids in PAS.stub_stations(scene).items():
        pads = sorted({poses[n]["on"] for n, h in homes.items() if h.get("station") == st and n in poses and poses[n].get("on") in poses})
        ports = [p for p in PAS.station_ports(scene, st) if p in PAS.PORTS and PAS.PORTS[p][0] in sts]
        if not pads or not ports:
            continue
        ports.sort(key=lambda p: (sts[PAS.PORTS[p][0]].get("kind") != "instrument", "exhaust" in p))   # a bench instrument's own port first
        iid = PAS.PORTS[ports[0]][0]
        s = sts[iid]
        o, d = np.array(s["origin_xy"], float), np.array(s["direction_xy"], float)
        f = np.array([math.cos(s["facing_yaw"]), math.sin(s["facing_yaw"])])
        P, n = PAS.port_pose(inner, ports[0])
        P, n = np.array(P, float) + eo, np.array(n, float)
        a = n[:2] / np.linalg.norm(n[:2]) if np.linalg.norm(n[:2]) > 0.5 else -f       # the port's outward direction, level (reported)
        lo, hi = _box_w(inner, iid)
        us = [float((np.array(c) - o) @ d) for c in ((lo[0], lo[1]), (lo[0], hi[1]), (hi[0], lo[1]), (hi[0], hi[1]))]
        u_lo, u_hi, u_p = min(us), max(us), float((P[:2] - o) @ d)
        side = 1.0 if u_p >= 0.5 * (u_lo + u_hi) else -1.0
        cands = []
        for k in range(0, 13):
            for sg in (side, -side):
                edge = u_hi if sg > 0 else u_lo
                cands.append(edge + sg * (PAD_GAP_M + half + 0.05 * k))
        cands.sort(key=lambda u: (abs(u - u_p), u))
        v = PAD_FRONT_M + half

        def free(c):
            cs = [c + sx * half * d + sy * half * f for sx in (-1, 1) for sy in (-1, 1)]
            zs = [PL._room_top_z(room, (float(q[0]), float(q[1]))) for q in cs + [c]]
            if any(z is None for z in zs) or max(zs) - min(zs) > 1e-3:
                return None
            if _in_standing(c, half, zs[0], standing):
                return None
            for k, p in others.items():
                if abs(p[2] - zs[0]) > 0.6:
                    continue
                if k in inst:
                    if k not in boxes:
                        try:
                            boxes[k] = _box_w(inner, k)
                        except Exception:  # noqa: BLE001
                            boxes[k] = (p - 0.15, p + 0.15)
                    blo, bhi = boxes[k]
                    if all(blo[i] - PAD_GAP_M + 1e-6 < c[i] + half and c[i] - half < bhi[i] + PAD_GAP_M - 1e-6 for i in (0, 1)):
                        return None
                elif max(abs(float((p[:2] - c) @ d)), abs(float((p[:2] - c) @ f))) < half + ITEM_CLEAR_M:
                    return None
            if any(max(abs(float((t - c) @ d)), abs(float((t - c) @ f))) < 2 * half + 0.02 for t in taken):
                return None
            return float(zs[0])

        for pn in pads:
            got = None
            for u in cands:
                c = o + u * d + v * f
                z = free(c)
                if z is not None:
                    got = (c, z)
                    break
            if got is None:
                out[pn] = {"error": f"no free bench stretch for the tube ends' pad beside {iid}"}
                continue
            c, z = got
            taken.append(c)
            pad0 = np.array(poses[pn]["pos"], float)
            stubs = {}
            for nme in sorted(homes):
                if poses.get(nme, {}).get("on") != pn:
                    continue
                rel = np.array(poses[nme]["pos"], float) - pad0     # the build's row on the pad (its second axis), kept along the bench
                xy = c + rel[1] * d
                # standing on its nut's face, the tube up (the build's other rest, CHEMLAB_PLUGIN_STUB_GRIP=side: identity rotation, pad top
                # + 0.5 mm): lying, its 3 mm tube is 6 mm above the pad and no fingertip of a hand gets beside it (12-22, k 77: the index
                # came down on the pad with 54 N); standing, 48 mm of tube are free above the nut
                stubs[nme] = ([float(xy[0] - eo[0]), float(xy[1] - eo[1]), float(z + PAS.PAD_TOP_M + 0.0005 - eo[2])], (0.0, 0.0, 0.0, 1.0))
            out[pn] = {"at": [float(c[0] - eo[0]), float(c[1] - eo[1]), float(z - eo[2])], "beside": iid, "port": ports[0],
                       "port_out": [round(float(a[0]), 3), round(float(a[1]), 3)], "stubs": stubs}
    return out


def unplug_all(inner) -> int:
    """Every thread / hand joint of a tube end off and the judge's state of them empty (the joints are prims of the stage: they outlive an
    episode).  -> how many joints were on."""
    from pxr import Usd, UsdPhysics

    PAS, stage, n = _PAS(), _stage(), 0
    for name in (getattr(inner.scene, "stub_homes", None) or {}):
        try:
            root = stage.GetPrimAtPath(str(inner.env.scene[name].cfg.prim_path).replace("env_.*", "env_0"))
        except Exception:  # noqa: BLE001
            continue
        for p in Usd.PrimRange(root):
            if p.GetName().startswith(("vb1_thread_joint_", "vb1_grip_joint_")) and p.IsA(UsdPhysics.Joint):
                en = UsdPhysics.Joint(p).GetJointEnabledAttr()
                if not en or en.Get() is not False:
                    PAS._joint_off(str(p.GetPath()))
                    n += 1
    PAS._state(inner).clear()
    (inner.__dict__.get("_vb1_grip") or {}).clear()
    return n


def place(inner, room, settle=None) -> dict:
    """Room open: the pads and tube ends to their place in the room (plan), the rest places measured there.  -> a short report."""
    if not enabled():                                                 # only in a task whose inventory asks for them (its verbs plug a line); else they stay parked
        return {}
    PAS = _PAS()
    unplug_all(inner)                                            # a new episode: no line is plugged in at the start of the task
    pl = plan(inner, room)
    rep = {}
    for pn, r in pl.items():
        if "error" in r:
            rep[pn] = r["error"]
            continue
        _write(inner, pn, r["at"], (0.0, 0.0, 0.0, 1.0))
        _keep(pn, r["at"], (0.0, 0.0, 0.0, 1.0))
        for n, (p, q) in r["stubs"].items():
            _write(inner, n, p, q)
            _keep(n, p, q)
    if settle is not None and any("at" in r for r in pl.values()):
        settle()
    homes = inner.scene.stub_homes
    for pn, r in pl.items():
        if "error" in r:
            continue
        for n in r["stubs"]:
            p, _q = PAS._root_pose(inner, n)
            homes[n]["home"] = tuple(float(c) for c in p)
            homes[n]["beside"] = r["beside"]
        rep[pn] = {"at": [round(c, 3) for c in r["at"]], "beside": r["beside"], "port_out": r["port_out"],
                   "tube_ends": {n: [round(float(c), 4) for c in homes[n]["home"]] for n in r["stubs"]}}
    STATE["placed"] = rep
    return rep


def _keep(name, p, q) -> None:
    """Named to the room's start check (room/standing.py, the last thing of the open): written again before each of its first steps and after
    them, then measured 20 free steps later.  Why (measured 12-23, lab 3): with the furnace's hook in the room the pad and all five tube ends were
    back at the build's parked place (69 m away) after the SECOND physics step of every episode, whoever stepped; once written again after that
    step they stay (33 steps, the hook put back, two holds).  A write at the open alone is therefore not enough.
    Setting HOST2_TUBE_ENDS_KEEP (default 0 = the open as it was: no start check for them, no extra step)."""
    import os

    if str(os.environ.get("HOST2_TUBE_ENDS_KEEP", "0")).strip() != "1":
        return
    try:
        from . import standing as STD

        STD.expect(name, "tube ends", (), ([float(c) for c in p], [float(c) for c in q]))
    except Exception as exc:  # noqa: BLE001 - the write stands
        print(f"[host2 room] tube ends: start check not told of {name}: {type(exc).__name__}: {exc}"[:240], flush=True)


def set_lines(inner, want) -> dict:
    """The helper's way (as it sets caps, parts and valves; labtask/assist.py): the tube ends as the text world has the lines after a stretch
    of verbs.  want = {port: True (a line is plugged in) | False}.  A port without a body in the room is left out (not measured)."""
    if not enabled():
        return {}
    PAS = _PAS()
    from rua.host2 import scene as SC

    st_, homes, rep = PAS._state(inner), inner.scene.stub_homes, {}
    from . import hood_fitting as _HF

    built, sts = set((getattr(inner.scene, "instruments", {}) or {}).keys()), SC.stations(inner)
    eo = np.array(SC.env_origin(inner), float)
    for p, on in want.items():
        hood = p == _HF.PORT and _HF.frame(inner) is not None                              # 12-23: the room hood's own fitting (hood_fitting.py)
        if p not in PAS.PORTS or not (hood or (PAS.PORTS[p][0] in built and PAS.PORTS[p][0] in sts)):
            continue
        P, n = PAS.port_pose(inner, p)
        if not hood and math.dist((np.array(P, float) + eo)[:2], sts[PAS.PORTS[p][0]]["origin_xy"]) > 3.0:      # the port's body is not in the room
            continue
        now = [m for m in sorted(homes) if (st_.get(m) or {}).get("seated") == p]
        if on and not now:
            free = [m for m in sorted(homes) if not (st_.get(m) or {}).get("seated") and not PAS.gripped(inner, m)]
            if not free:
                rep[p] = "no free tube end"
                continue
            m = min(free, key=lambda k: math.dist(PAS._root_pose(inner, k)[0], P))
            z = np.array(n, float) / np.linalg.norm(n)                                   # the tube end's axis (its local z) along the port's outward direction
            x = np.cross([0.0, 0.0, 1.0], z) if abs(z[2]) < 0.9 else np.cross([0.0, 1.0, 0.0], z)
            x = x / np.linalg.norm(x)
            _write(inner, m, [float(c) for c in P], _quat(np.column_stack([x, np.cross(z, x), z])))
            path = PAS._joint_on(inner, m, PAS.PORTS[p][0], p)
            st_.setdefault(m, {}).update(seated=p, joint=path, hand=None)
            rep[p] = f"{m} seated"
        elif not on and now:
            for m in now:
                if st_[m].get("joint"):
                    PAS._joint_off(st_[m]["joint"])
                st_[m].update(seated=None, joint=None, hand=None)
                st_[m].pop("unthreaded_from", None)
                _write(inner, m, [float(c) for c in homes[m]["home"]], (0.0, 0.0, 0.0, 1.0))
                rep[p] = f"{m} back at its rest place"
    return rep


# ---------------------------------------------------------------------------------------------------------------- the judge's two hooks
def _rb_pose(path):
    import omni.physx

    t = omni.physx.get_physx_interface().get_rigidbody_transformation(path)
    return np.array([float(c) for c in t["position"]]), tuple(float(c) for c in t["rotation"])       # world, quat xyzw


def _rot(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _quat(R):
    w = math.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2.0
    if w > 1e-6:
        return ((R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w)
    i = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]]))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(max(1e-12, 1.0 + R[i, i] - R[j, j] - R[k, k])) * 2.0
    q = [0.0, 0.0, 0.0, 0.0]
    q[i], q[j], q[k], q[3] = 0.25 * s, (R[j, i] + R[i, j]) / s, (R[k, i] + R[i, k]) / s, (R[k, j] - R[j, k]) / s
    return tuple(q)


def make(sess, verb, args, plan_):
    """The judge of a connect / disconnect step for a body with hands (PlugIn of rua/isaac/plugin_rua.py with the two hooks read from the
    hand interface)."""
    from rua.isaac import plugin_rua as PR

    if not enabled():
        class Plain(PR.PlugIn):                  # the build's judge as it was; the session samples every judge it holds (rua/host2/session.py): nothing to sample here
            def sample(self):
                return None

        return Plain(sess, verb, args, plan_)

    class PlugIn2(PR.PlugIn):
        def __init__(self, sess_, verb_, args_, plan__):
            super().__init__(sess_, verb_, args_, plan__)
            self.ad, self.bs = sess_.ad, sess_.bs
            self.in_hand, self.w0, self._one = {}, {}, None
            S = self.PAS.SPEC.STUB
            self.w_tube, self.w_tol = float(S["tube_od_m"]), max(float(self.PAS.GRIP_W_TOL_M), 0.1 * float(S["tube_od_m"]))

        def gripped(self):
            return [self._one] if self._one is not None else super().gripped()

        def pressed(self, hand, n, w):
            """HOST2_TUBE_HELD=1: {"thing", "open_mm", "from_mm", "to_mm"} of a tube end the fingers of ``hand`` press on that this judge does not call held: with the
            hand's opening ``w`` outside the hold rule's window; else None.  The body's own rule (thumb and a finger press, next to nothing else carries it) said "holding" for it:
            8 of 17 disconnects closed at 7 to 42 mm, read "holding stub_fume_hood_3" beside "not in a hand" of the [target] line and drew back an empty hand."""
            if n not in self.homes or self.in_hand.get(hand) == n or w is None or abs(float(w) - self.w_tube) <= self.w_tol:
                return None
            return {"thing": n, "open_mm": round(1e3 * float(w)), "from_mm": round(1e3 * (self.w_tube - self.w_tol), 1), "to_mm": round(1e3 * (self.w_tube + self.w_tol), 1)}

        # -- every step of the body (Session._on_env_step)
        def sample(self):
            if not self.begun:
                return
            ad, bs = self.ad, self.bs
            for hand in ad.hands(bs):
                n = self.in_hand.get(hand)
                try:
                    w = float(ad.opening(bs, hand))
                except Exception:  # noqa: BLE001
                    continue
                if n is None:
                    g = ad.gripped(bs, hand)
                    if g in self.homes and not self.PAS.gripped(self.inner, g):
                        self.on_close(hand, g, w)
                elif w > self.w0[hand] + OPEN_M:
                    self.on_open(hand)

        def on_close(self, hand=None, n=None, w=None):
            """The thumb and one more finger of ``hand`` press on tube end ``n`` with the hand's opening ``w``: the scene's pinch test."""
            if hand is None:
                return
            PAS = self.PAS
            if abs(w - self.w_tube) > self.w_tol:
                ev = {"event": "touch_no_hold", "stub": n, "hand": hand, "width_mm": round(w * 1e3, 1)}
                if not self.events or {k: self.events[-1].get(k) for k in ("event", "stub", "hand")} != {k: ev[k] for k in ("event", "stub", "hand")}:
                    self.events.append(ev)
                return
            self._joint(hand, n)
            self.in_hand[hand], self.w0[hand] = n, w
            ev = {"event": "held", "stub": n, "hand": hand, "width_mm": round(w * 1e3, 1)}
            st_ = PAS._state(self.inner).get(n) or {}
            if st_.get("seated") and st_.get("joint"):
                PAS._joint_off(st_["joint"])          # gripped on its port: off the thread
                ev["thread_off"] = st_["seated"]
                st_["joint"] = None
                st_["unthreaded_from"] = st_["seated"]
            self.events.append(ev)

        def on_open(self, hand=None):
            """``hand`` let go of its tube end: the build's seat test where it is now (PlugIn.on_open, for this one)."""
            if hand is None:
                return
            self._one = self.in_hand.pop(hand, None)
            self.w0.pop(hand, None)
            try:
                if self._one is not None:
                    stood = self._stood(self._one)
                    super().on_open()
                    self.events[-1]["hand"] = hand
                    if stood and self.events[-1].get("let_go"):
                        self.events[-1]["stood"] = stood
            finally:
                self._one = None

        def _stood(self, n):
            """(HOST2_RARE_SAYS=1, else None): how tube end ``n`` stands to the nearest port of a connect as the hand opens: the build's own seat error."""
            from rua.skills import _rare as RA

            if not RA.says() or self.verb != "connect":
                return None
            L = []
            for p in self.ends:
                try:
                    e = self.PAS.seat_error(self.inner, n, p)
                    L.append({k: float(e[k]) for k in ("along_m", "across_m", "angle_deg")})
                except Exception:  # noqa: BLE001 - a fact for the line, never the end of a turn
                    continue
            return min(L, key=lambda e: e["along_m"] ** 2 + e["across_m"] ** 2, default=None)

        def finish(self):
            self.in_hand.clear()
            super().finish()

        def _joint(self, hand, n):
            """The hand - tube end joint at their present relative pose (the build's _grip_on with this hand's palm link as body 0)."""
            from pxr import Gf, Sdf, Usd, UsdPhysics

            PAS, ex = self.PAS, self.inner
            stage = _stage()
            links = self.ad.hand_link_paths(self.bs, hand)
            hb = next((p for p in links if "palm" in p.rsplit("/", 1)[-1]), links[-1])
            croot = str(ex.env.scene[n].cfg.prim_path).replace("env_.*", "env_0")
            cp = next((str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath(croot)) if p.HasAPI(UsdPhysics.RigidBodyAPI)), croot)
            ph, qh = _rb_pose(hb)
            pc, qc = _rb_pose(cp)
            Rh, Rc = _rot(qh), _rot(qc)
            loc, qr = Rh.T @ (pc - ph), _quat(Rh.T @ Rc)
            path = f"{cp}/vb1_grip_joint_{PAS._jn(ex)}"
            j = UsdPhysics.FixedJoint.Define(stage, path)
            j.CreateBody0Rel().SetTargets([Sdf.Path(hb)])
            j.CreateBody1Rel().SetTargets([Sdf.Path(cp)])
            j.CreateLocalPos0Attr(Gf.Vec3f(*(float(c) for c in loc)))
            j.CreateLocalRot0Attr(Gf.Quatf(float(qr[3]), float(qr[0]), float(qr[1]), float(qr[2])))
            j.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
            j.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            j.CreateCollisionEnabledAttr(False)
            j.CreateExcludeFromArticulationAttr(True)
            j.CreateJointEnabledAttr(True)
            ex.__dict__.setdefault("_vb1_grip", {})[n] = path
            return path

        def facts(self, frames) -> list:
            """The judge's facts; its two rule lines are worded for a gripper's command there (left out for a body with hands): here as
            this judge applies them."""
            L = super().facts(frames)
            T = self.PAS.SPEC.SEAT_TOL
            wh = self.s.__dict__.get("facts_withheld_terms")
            if isinstance(wh, list):
                wh[:] = [w for w in wh if not str(w).startswith(("Hold rule", "Seat rule"))]
            rules = [f"Hold rule (the scene's pinch): when the thumb and one more finger of a hand press on a tube end and that hand's measured "
                     f"opening (thumb pad to finger pad) is within {self.w_tol * 1e3:.1f} mm of the tube's {self.w_tube * 1e3:.2f} mm, it is fixed "
                     f"in that hand until the hand's opening has grown by {OPEN_M * 1e3:.0f} mm; closing on the nut does not hold it.",
                     f"Seat rule: when the hand that holds a tube end opens, it is seated on a port if its nut face lies within "
                     f"{T['axial_m'] * 1e3:.1f} mm of the port point along the port's axis and {T['lateral_m'] * 1e3:.1f} mm across it, and its axis "
                     f"is within {T['angle_deg']:.0f} deg of the port's outward direction (the tube pointing out of the port); the nut's thread "
                     "then holds it there."]
            L = [ln for ln in L if not ln.startswith(("Hold rule", "Seat rule"))]
            for hand, n in self.in_hand.items():                  # a verb that begins with a tube end in the hand (heldstart.py)
                L = [re.sub(r" \([^)]*\): body origin", f" (in the {hand} hand): body origin", ln, count=1) if ln.startswith(f"Tube end {n} ") else ln for ln in L]
            for n, hm in self.homes.items():                      # the pad stands beside an instrument of the room, not at the build's station
                if hm.get("beside"):
                    L = [ln.replace(f"on its pad at the {hm.get('station')})", f"on its pad beside {hm['beside']})") if ln.startswith(f"Tube end {n} ") else ln
                         for ln in L]
            k = next((i for i, ln in enumerate(L) if ln.startswith("Otherwise it is let go")), len(L))
            return L[:k] + rules + L[k:]

    return PlugIn2(sess, verb, args, plan_)
