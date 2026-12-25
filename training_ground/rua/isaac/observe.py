"""B1: state (tcp / base / joints / gripper, proprioceptive only), camera geometry (K, T_w2c, T_world2c) and the pose packet.

Everything here runs on the Isaac main thread (callers go through the main-thread queue) and reads the scene; nothing writes it.
Frames: 'world' = the env frame of env 0 (env origin subtracted); 'action frame' = the robot base frame (x forward, y left, z up).
Quaternions (x, y, z, w).
"""
from __future__ import annotations

import math

import numpy as np

ARM_JOINTS = tuple(f"panda_joint{i}" for i in range(1, 8))
FINGER_JOINTS = ("panda_finger_joint1", "panda_finger_joint2")
CAMERA_MODE = (424, 240)          # a D405 / D435 stream mode (chemlab_embodied/cameras.py RESOLUTIONS)
_CAM_CACHE = {}


# ------------------------------------------------------------------------------------------------ small math (numpy, xyzw)
def qmat(q) -> np.ndarray:
    x, y, z, w = (float(c) for c in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def mat_quat(m) -> list:
    m = np.asarray(m, dtype=float)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = ((m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s)
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = (0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s)
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = ((m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s)
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = ((m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s)
    q = np.asarray(q) / np.linalg.norm(q)
    if q[3] < 0:
        q = -q
    return [float(c) for c in q]


def T_of(p, q) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = qmat(q)
    T[:3, 3] = [float(c) for c in p]
    return T


def T_inv(T) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


def rot_err_deg(qa, qb) -> float:
    d = abs(sum(float(a) * float(b) for a, b in zip(qa, qb)))
    return math.degrees(2 * math.acos(min(1.0, d)))


def _t(v):
    return v.torch if hasattr(v, "torch") else v


def _r(v, k=4):
    return [round(float(c), k) for c in v]


# ------------------------------------------------------------------------------------------------ robot
def robot(inner):
    from matterix_tasks.chemlab_embodied.scene_builder import ROBOT

    return inner.env.scene[ROBOT]


def env_origin(inner) -> np.ndarray:
    return np.array([float(c) for c in inner.env.scene.env_origins[0]])


def base_pose_world(inner) -> tuple:
    """(p, q) of the robot root in the env frame."""
    rob = robot(inner)
    p = np.array([float(c) for c in _t(rob.data.root_link_pos_w)[0]]) - env_origin(inner)
    q = [float(c) for c in _t(rob.data.root_link_quat_w)[0]]
    return p, q


def T_world_base(inner) -> np.ndarray:
    p, q = base_pose_world(inner)
    return T_of(p, q)


def joints(inner) -> dict:
    rob = robot(inner)
    names = list(rob.joint_names)
    q, qd = _t(rob.data.joint_pos)[0], _t(rob.data.joint_vel)[0]
    want = list(ARM_JOINTS) + list(FINGER_JOINTS)
    idx = [names.index(n) for n in want if n in names]
    return {"names": [names[i] for i in idx], "q": [round(float(q[i]), 5) for i in idx], "qd": [round(float(qd[i]), 5) for i in idx]}


def arm_q(inner) -> list:
    j = joints(inner)
    return [v for n, v in zip(j["names"], j["q"]) if n in ARM_JOINTS]


def tcp(sa) -> tuple:
    """TCP in the action frame = SkillAction.ee_b() (the lowlevel executor's EE: the IK point)."""
    p, q = sa.ee_b()
    return [float(c) for c in p[0]], [float(c) for c in q[0]]


RUA_SPOT = "rua_"


def stations(inner) -> dict:
    """{station: {u_range, z_default}} of the hosted stations (u along the robot line, metres; z = base height, world)."""
    from matterix_tasks.chemlab_embodied import stations as S

    out = {}
    for name, lay in (getattr(inner.scene, "lays", {}) or {}).items():
        # the layout's own spots only: rua_* spots added by base primitives (primitives._base) never widen the range
        us = [float(sp.u) for n, sp in lay.spots.items() if not str(n).startswith(RUA_SPOT)] or [0.0]
        home = lay.spots.get("home")
        out[name] = {"u_range": [round(min(us) - 0.3, 3), round(max(us) + 0.3, 3)],
                     "z_default": round(float(home.z if home is not None else S.BENCH_TOP_M), 3),
                     # round 2: the floor plan (layout standing spots, name -> u); rua_* spots excluded
                     "spots": {str(n): round(float(sp.u), 3) for n, sp in lay.spots.items() if not str(n).startswith(RUA_SPOT)
                               and "@" not in str(n)}}
    return out


def base_state(inner) -> dict:
    lay = (getattr(inner.scene, "lays", {}) or {}).get(inner.station)
    sp = lay.spots.get(inner.spot) if lay is not None else None
    try:
        carry = [round(float(c), 4) for c in inner._carry_pose_m()]     # the base move's precondition (primitives._base)
    except Exception:  # noqa: BLE001
        carry = None
    return {"station": inner.station, "spot": inner.spot, "u_m": None if sp is None else round(float(sp.u), 4),
            "z_m": None if sp is None else round(float(sp.z), 4),
            "v_m": None if sp is None else round(float(getattr(sp, "v", 0.06)), 4),     # R3-4: standing distance from the front line
            "T_world_base": T_world_base(inner).round(5).tolist(),
            "stations": stations(inner), "carry_pose_m": carry}


def finger_width(inner) -> float:
    return float(inner._finger_width())


CAP_IN_HAND_M = 0.05      # a cap off its thread and gripped counts as in the hand within this distance of the TCP (checks.check_uncap)
CAP_HELD_TCP_M = 0.015    # 12-13 (holding): the cap's grasp point within this of the TCP (round 1213_0406 pt_btex: '<cid>:cap' was
#                           reported with the cap 40 mm from the TCP and with the fingers shut on nothing)
CAP_HELD_OVER_M = 0.004   # ... the finger opening at most the cap's gripped width + this
CAP_HELD_MIN_FRAC = 0.6   # ... and at least this fraction of it (under it the fingers closed past the cap: the scene's own touch test,
#                           grip_force.CAP_TOUCH_FRAC)
CAP_SHUT_M = 0.002        # ... and, when the cap's width is unknown, more than this (not shut)


def cap_held_rule(on_thread: bool, grip_on: bool, opening_m: float, cap_width_m, dist_m: float, pads_contact=None) -> bool:
    """12-13: is a cap in the hand?  Off its thread, the thread model's grip on, the finger opening on the cap (CAP_HELD_MIN_FRAC x its
    gripped width .. width + CAP_HELD_OVER_M; width unknown: not shut), the cap's grasp point within CAP_HELD_TCP_M of the TCP and, when
    the scene reports it, both finger pads on the cap (pads_contact None: not reported).  Pure."""
    if on_thread or not grip_on:
        return False
    w = float(opening_m)
    if cap_width_m:
        if not (CAP_HELD_MIN_FRAC * float(cap_width_m) <= w <= float(cap_width_m) + CAP_HELD_OVER_M):
            return False
    elif w <= CAP_SHUT_M:
        return False
    if float(dist_m) > CAP_HELD_TCP_M:
        return False
    return pads_contact is None or bool(pads_contact)


def _cap_width_m(inner, c, pr):
    """The cap's gripped width: the scene's own (grip_force: the cap's diameter or its handle's grip width), else the catalogue's."""
    w = getattr(pr, "_eb_cap_w", None)
    if w:
        return float(w)
    try:
        from matterix_tasks.chemlab_embodied import crosswalk as X

        return 2.0 * float(X.asset_spec(X.asset_spec(inner.scene.assets[c])["cap"])["radius_m"])
    except Exception:  # noqa: BLE001
        return None


def _flag(v, e):
    if v is None:
        return None
    try:
        return bool(v[e])
    except Exception:  # noqa: BLE001
        return None


def cap_grasp_point(inner, c, pr):
    """The cap's grasp point (ScrewCap: cap origin + cap_grasp_m along the cap's own axis), env frame."""
    p, q = inner.pose(f"{c}_cap")
    ax = qmat([float(x) for x in q])[:, 2]
    return np.asarray([float(x) for x in p]) + ax * float(getattr(getattr(pr, "cfg", None), "cap_grasp_m", 0.0) or 0.0)


def world_hold(inner, tcp_world=None):
    """12-12 (amendment HS-2): what the scene's own hold carries in the hand now, by the id the lab uses, or None.
    * a container or a hand tool: IntegratedExecutor.holding() (GraspAttach holds it and the fingers are not shut: the pick read-out's
      rule) -> its chemlab id (scene.cid_of; a tool keeps its scene name, the name actuate() takes);
    * a cap off its container (cap_held_rule): the container's ScrewCap is off its thread with its grip on, the fingers on the cap
      (opening within its width + 4 mm, not closed past it), the cap's grasp point within CAP_HELD_TCP_M of the TCP and, where the scene's
      pad-contact test ran, both pads on the cap -> '<container id>:cap'.
    Never the finger opening alone (that is gripper_opening_m)."""
    try:
        n = inner.holding()
    except Exception:  # noqa: BLE001
        n = None
    if n is not None:
        return str((getattr(inner.scene, "cid_of", {}) or {}).get(n, n))
    if tcp_world is None:
        return None
    e = int(getattr(inner, "env_index", 0) or 0)
    for c in list(getattr(inner, "handled", []) or []):
        try:
            pr = inner.P(f"{c}/ScrewCap")
            if pr is None or bool(pr.on[e]) or not bool(pr._grip[e]):
                continue
            g = cap_grasp_point(inner, c, pr)
            d = math.dist([float(x) for x in g], [float(x) for x in tcp_world])
            nc = _flag(getattr(pr, "_eb_no_contact", None), e)
            if cap_held_rule(False, True, finger_width(inner), _cap_width_m(inner, c, pr), d, None if nc is None else not nc):
                return str((getattr(inner.scene, "cid_of", {}) or {}).get(c, c)) + ":cap"
        except Exception:  # noqa: BLE001 - a container without a cap / thread model
            continue
    return None


def cap_count_view(on: bool, twist_rad: float, unscrew_rad: float, screw_rad: float) -> dict:
    """12-13: the thread model's count as the operator reads it (Matterix ScrewCap.twist): on the thread, the counter-clockwise turn (seen
    from above) counted so far toward unscrewing (twist >= 0; needed unscrew_rad); off the thread, the clockwise turn counted so far toward
    screwing on (twist <= 0; needed screw_rad).  Pure."""
    if on:
        return {"cap_on": True, "cap_count_deg": round(math.degrees(max(0.0, float(twist_rad))), 1),
                "cap_needed_deg": round(math.degrees(float(unscrew_rad)), 1),
                "cap_count_sense": "counter-clockwise seen from above (unscrewing)"}
    return {"cap_on": False, "cap_count_deg": round(math.degrees(max(0.0, -float(twist_rad))), 1),
            "cap_needed_deg": round(math.degrees(float(screw_rad)), 1), "cap_count_sense": "clockwise seen from above (screwing on)"}


def cap_rule_state(inner, c) -> dict | None:
    """12-13: the thread model (ScrewCap) of scene container c as the rule holds it now: {container, cap_on, cap_count_deg,
    cap_needed_deg, cap_count_sense, cap_gripped}; None when c has no thread model."""
    pr = inner.P(f"{c}/ScrewCap")
    if pr is None or getattr(pr, "cfg", None) is None:
        return None
    e = int(getattr(inner, "env_index", 0) or 0)
    cfg = pr.cfg
    on = bool(pr.on[e])
    v = cap_count_view(on, float(pr.twist[e]), float(cfg.unscrew_rad), float(getattr(cfg, "screw_rad", cfg.unscrew_rad)))
    out = {"container": str((getattr(inner.scene, "cid_of", {}) or {}).get(c, c))}
    out.update(v)
    out["cap_gripped"] = bool(pr._grip[e])
    return out


def cap_rules_in_play(inner, cid=None) -> list:
    """12-13: the thread models in play: the verb's own container's (chemlab id cid, when it has one) first, then every other container
    whose cap grip is on now.  [cap_rule_state, ...]."""
    names = list(getattr(inner, "handled", []) or [])
    own = None
    if cid:
        own = (getattr(inner.scene, "containers", {}) or {}).get(cid) or (cid if cid in names else None)
    out = []
    e = int(getattr(inner, "env_index", 0) or 0)
    for c in ([own] if own else []) + [c for c in names if c != own]:
        try:
            pr = inner.P(f"{c}/ScrewCap")
            if pr is None:
                continue
            if c != own and not bool(pr._grip[e]):
                continue
            s = cap_rule_state(inner, c)
        except Exception:  # noqa: BLE001
            continue
        if s is not None:
            out.append(s)
    return out


def tcp_world(inner, sa) -> list:
    p, _q = tcp(sa)
    Twb = T_world_base(inner)
    return (Twb[:3, :3] @ np.array(p) + Twb[:3, 3]).tolist()


def robot_state(inner, sa=None, grip_cmd: float | None = None) -> dict:
    """Proprioceptive state (CONTRACT.md section 3 'state' minus the episode counters, which RuaSession adds) plus, since 12-12
    (amendment HS-2), tcp.holding = what the scene's hold carries (world_hold: an id or None), not a guess from the finger opening.
    ``grip_cmd`` is kept for old callers and not used."""
    if sa is None:
        from matterix_tasks.chemlab_embodied.agent_backend import SkillAction

        sa = SkillAction(inner.env, 0.08, 0.5)
    p, q = tcp(sa)
    w = finger_width(inner)
    try:
        held = world_hold(inner, tcp_world(inner, sa))
    except Exception:  # noqa: BLE001
        held = None
    return {"tcp": {"xyz": _r(p), "quat_xyzw": _r(q, 5), "gripper_opening_m": round(w, 4), "holding": held},
            "base": base_state(inner), "joints": joints(inner)}


# ------------------------------------------------------------------------------------------------ cameras
def _intrinsics(spec, width, height) -> list:
    from matterix_tasks.chemlab_embodied import cameras as C

    f = C.focal_px(spec, width)
    return [[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]]


def _station_cam(inner, station: str, width: int, height: int) -> dict:
    k = (station, width, height)
    if k not in _CAM_CACHE:
        from matterix_tasks.chemlab_embodied import cameras as C

        lay = inner.scene.lays[station]
        _CAM_CACHE[k] = C.choose_station_camera(lay, width=width, height=height)
    return _CAM_CACHE[k]


def _body_pose(inner, body: str):
    rob = robot(inner)
    i = list(rob.body_names).index(body)
    p = np.array([float(c) for c in _t(rob.data.body_link_pos_w)[0, i]]) - env_origin(inner)
    q = [float(c) for c in _t(rob.data.body_link_quat_w)[0, i]]
    return p, q


def camera_geometry(inner, width: int = CAMERA_MODE[0], height: int = CAMERA_MODE[1]) -> dict:
    """{cam: {K, T_w2c (action frame -> camera, OpenCV), T_world2c, width, height, mount, product}}.  Scene = the station's D435
    (cameras.choose_station_camera: the mount the embodied camera check chose; an assumption flagged there); wrist = the D405 on the
    Franka Hand (cameras.wrist_mount)."""
    from matterix_tasks.chemlab_embodied import cameras as C

    Twb = T_world_base(inner)
    out = {}
    try:
        sc = _station_cam(inner, inner.station, width, height)
        ax = sc["axes"]
        R_wc = np.array([list(ax[0]), list(ax[1]), list(ax[2])]).T          # columns: camera x, y, z in world
        T_world_cam = np.eye(4)
        T_world_cam[:3, :3] = R_wc
        T_world_cam[:3, 3] = [float(c) for c in sc["eye"]]
        T_world2c = T_inv(T_world_cam)
        out["scene"] = {"K": _intrinsics(C.D435, width, height), "T_world2c": T_world2c.round(6).tolist(),
                        "T_w2c": (T_world2c @ Twb).round(6).tolist(), "width": width, "height": height,
                        "mount": f"station {inner.station}: {sc.get('mount')}", "product": C.D435.product}
    except Exception as exc:  # noqa: BLE001 - geometry missing is reported, never invented
        out["scene"] = {"error": f"{type(exc).__name__}: {exc}"[:300], "width": width, "height": height}
    try:
        m = C.wrist_mount()
        ph, qh = _body_pose(inner, "panda_hand")
        T_world_hand = T_of(ph, qh)
        T_hand_cam = T_of(m["pos"], m["quat_xyzw"])
        T_world2c = T_inv(T_world_hand @ T_hand_cam)
        out["wrist"] = {"K": _intrinsics(C.D405, width, height), "T_world2c": T_world2c.round(6).tolist(),
                        "T_w2c": (T_world2c @ Twb).round(6).tolist(), "width": width, "height": height,
                        "mount": "panda_hand -x face bracket (cameras.wrist_mount)", "product": C.D405.product}
    except Exception as exc:  # noqa: BLE001
        out["wrist"] = {"error": f"{type(exc).__name__}: {exc}"[:300], "width": width, "height": height}
    return out


# ------------------------------------------------------------------------------------------------ pose packet (frame providers only)
def _prim(cfg_path: str) -> str:
    return str(cfg_path or "").replace("{ENV_REGEX_NS}", "/World/envs/env_0")


def pose_packet(inner, step_id: int, t_sim_s: float = 0.0, cameras: dict | None = None) -> dict:
    """CONTRACT.md section 4 (every moving body, world frame, xyzw).  Only frame providers may read it."""
    o = env_origin(inner)
    sc = inner.env.scene
    bodies, jts = [], {}
    rob = robot(inner)
    rp = _prim(getattr(rob.cfg, "prim_path", ""))
    P, Q = _t(rob.data.body_link_pos_w)[0], _t(rob.data.body_link_quat_w)[0]
    for i, b in enumerate(rob.body_names):
        bodies.append({"name": f"robot/{b}", "usd_path": f"{rp}/{b}", "pose": _r(list(np.array([float(c) for c in P[i]]) - o) + [float(c) for c in Q[i]], 5)})
    jts["robot"] = {n: round(float(v), 5) for n, v in zip(rob.joint_names, _t(rob.data.joint_pos)[0])}
    names = list(getattr(inner, "handled", []) or [])
    names += [f"{n}_cap" for n in names if f"{n}_cap" in sc.keys()]
    for n in names:
        try:
            ob = sc[n]
        except KeyError:
            continue
        p = np.array([float(c) for c in _t(ob.data.root_link_pos_w)[0]]) - o
        q = [float(c) for c in _t(ob.data.root_link_quat_w)[0]]
        bodies.append({"name": n, "chemlab_id": inner.scene.cid_of.get(n, n), "usd_path": _prim(getattr(ob.cfg, "prim_path", "")), "pose": _r(list(p) + q, 5)})
    for iid in sorted(getattr(inner.scene, "instruments", {}) or {}):
        try:
            art = sc[iid]
        except KeyError:
            continue
        ap = _prim(getattr(art.cfg, "prim_path", ""))
        p = np.array([float(c) for c in _t(art.data.root_link_pos_w)[0]]) - o
        q = [float(c) for c in _t(art.data.root_link_quat_w)[0]]
        bodies.append({"name": iid, "usd_path": ap, "pose": _r(list(p) + q, 5)})
        try:
            jts[iid] = {n: round(float(v), 5) for n, v in zip(art.joint_names, _t(art.data.joint_pos)[0])}
            BP, BQ = _t(art.data.body_link_pos_w)[0], _t(art.data.body_link_quat_w)[0]
            for i, b in enumerate(art.body_names):
                if i == 0:
                    continue
                bodies.append({"name": f"{iid}/{b}", "usd_path": f"{ap}/{b}", "pose": _r(list(np.array([float(c) for c in BP[i]]) - o) + [float(c) for c in BQ[i]], 5)})
        except Exception:  # noqa: BLE001 - an articulation without joints
            pass
    cams = cameras if cameras is not None else camera_geometry(inner)
    return {"step_id": int(step_id), "t_sim_s": round(float(t_sim_s), 4), "frame": "world",
            "bodies": bodies, "joints": jts,
            "cameras": {k: {kk: v.get(kk) for kk in ("K", "T_world2c", "width", "height")} for k, v in cams.items()}}


def host_cameras(cams: dict) -> dict:
    """The host's 'cameras' reply: geometry only (it never renders)."""
    return {k: {kk: v.get(kk) for kk in ("K", "T_w2c", "T_world2c", "width", "height", "mount", "product", "error") if kk in v} for k, v in cams.items()}
