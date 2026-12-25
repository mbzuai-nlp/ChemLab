"""B1: the per-class physical read-outs (CONTRACT.md section 1 table).  Pure read-out, no method encoded.

Every function reads the scene as it physically is (main thread) and returns the readout dict
    {success, code, progress (0..1), final, ...class fields}
The rules are the executors' own:
  pick   lowlevel commit rule: IsaacExecutor.where(X) == {'robot': 'gripper'} (GraspAttach + fingers not shut)
  place  lowlevel commit rule: X out of the hand and where(X) matches every key of the plan's 'to'; else MISPLACED / DROPPED / STILL_HELD
  press  gestures.GestureRunner._press_post (the gesture's own post-condition: key joint travel / fingertip in the key zone + contact)
         evaluated on the samples taken during the episode; any other key of the panel meeting it -> WRONG_KEY
  door   the joint within the gold's tolerance (gestures SLIDE_TOL_M / SWING_TOL_RAD, or the recorded tol) of the gold's target
collateral for every class: another container whose where() changed or that tipped > 30 deg -> KNOCKED.

12-17: the per-class judges (the rules above and the newer classes: base, valve / regulator, uncap / recap, pour, swirl, part / knob,
pipette / scrape, connect / disconnect) live in their skill packs, rua/skills/<class>/judge.py, one folder per kind of step.  This
module keeps what every class shares - scene names, collateral (KNOCKED / DROPPED), the SYNC tracker, scene / joint state, part
sync - and check(), which calls the pack's judge (rua.skills.check) and adds collateral.  The moved names stay reachable here
(CH.check_place, CH.PressWatch ...: module __getattr__ at the end).
"""
from __future__ import annotations

import math

import numpy as np

TIP_KNOCK_DEG = 30.0
# 12-10 (amendment CR): a collateral entry needs a real change: displacement >= KNOCK_MOVE_MM or tilt change >= KNOCK_TILT_DEG
# (resting noise is ~0.03 mm (round 1210_2158 noise.json); 5 mm sits above the 2.3 mm in-episode drift of the 1210_1931 RBF; CONTRACT CR)
KNOCK_MOVE_MM = 5.0
KNOCK_TILT_DEG = 5.0


def scene_name(inner, cid):
    if cid is None:
        return None
    sc = inner.scene
    n = (getattr(sc, "containers", {}) or {}).get(cid)
    if n:
        return n
    try:
        from matterix_tasks.chemlab_embodied import crosswalk as X

        return X.scene_name(cid)
    except Exception:  # noqa: BLE001
        return cid


def _loc_key(loc):
    return None if loc is None else tuple(sorted((str(k), str(v)) for k, v in loc.items()))


def snapshot(inner, skip=(), track=True) -> dict:
    """{scene name: {loc, text, tilt_deg, pos}} of every container (collateral baseline).  track (SYNC only): start the verb's contact
    tracker (the baseline call); collateral's own 'now' read passes False."""
    out = {}
    for n in list(getattr(inner, "handled", []) or []):
        if n in skip:
            continue
        try:
            loc, text, nums = inner.where(n)
            p, q = inner.pose(n)
            out[n] = {"loc": loc, "text": text, "tilt_deg": round(float(inner.tilt_deg(q)), 1), "pos": [round(float(c), 4) for c in p]}
        except Exception as exc:  # noqa: BLE001
            out[n] = {"error": f"{type(exc).__name__}: {exc}"[:200]}
    if track and sync_part() is not None:
        # SYNC (LW-07): the baseline also starts the verb's contact tracker (who the hand / the held item / what they pushed came near)
        try:
            CollatTracker.start(inner, [n for n in out if "error" not in out[n]], skip)
        except Exception as exc:  # noqa: BLE001 - no tracker: collateral keeps the 12-12 rule for this verb
            inner.__dict__["_sync_collat"] = None
            inner.__dict__["_sync_collat_error"] = f"{type(exc).__name__}: {exc}"[:200]
    return out


def collateral(inner, pre: dict, own=()) -> list:
    bad, held_out = [], []
    if sync_part() is not None:
        inner.__dict__["_sync_held_facts"] = []
    now = snapshot(inner, skip=own, track=False) if sync_part() is not None else snapshot(inner, skip=own)
    for n, a in pre.items():
        if n in own or "error" in a:
            continue
        b = now.get(n) or {}
        if "error" in b:
            continue
        moved = _loc_key(a.get("loc")) != _loc_key(b.get("loc"))
        tipped = float(b.get("tilt_deg") or 0.0) > TIP_KNOCK_DEG and float(a.get("tilt_deg") or 0.0) <= TIP_KNOCK_DEG
        if a.get("loc") == {"robot": "gripper"} and b.get("loc") == {"robot": "gripper"}:
            continue                     # 12-10 (amendment CR): carried in the hand from start to end, not a bystander
        if sync_part() is not None and a.get("loc") == {"robot": "gripper"}:
            held_out.append((n, a, b))   # SYNC: the item held at the start is judged by what happened to IT
            continue
        if moved or tipped:
            d_mm = 1e3 * math.dist(a.get("pos") or [0, 0, 0], b.get("pos") or [0, 0, 0])
            d_tilt = abs(float(b.get("tilt_deg") or 0.0) - float(a.get("tilt_deg") or 0.0))
            # 12-10 (amendment CR): a location label that flips (or a tilt that crosses 30 deg) with no real displacement / tilt
            # change is the label rule at its edge, not a knock (round 1210_1931: an RBF 0.8 m away drifted 2.3 mm in its cabinet
            # seat at 24 deg and its label flipped).  Real = above the scene's resting noise (KNOCK_MOVE_MM / KNOCK_TILT_DEG).
            if d_mm < KNOCK_MOVE_MM and d_tilt < KNOCK_TILT_DEG:
                continue
            cid = inner.scene.cid_of.get(n, n)
            bad.append({"container": cid, "was": a.get("text"), "now": b.get("text"), "tilt_deg": b.get("tilt_deg"),
                        "moved_mm": round(d_mm, 1), "tilt_change_deg": round(d_tilt, 1), "_scene": n})
    tr = inner.__dict__.get("_sync_collat") if sync_part() is not None else None
    if tr is not None:
        bad = tr.attribute(bad)            # SYNC (LW-07): only what the verb's motion can have caused stays
    if held_out:
        bad = bad + _held_entries(inner, held_out, tr)
    for e in bad:
        e.pop("_scene", None)
    return bad


# ------------------------------------------------------------------------------------------------ SYNC (LW-07): who moved it
COLLAT_REST_V_M_S = 0.05       # a body faster than this at the baseline was already moving (thrown, sliding): not the verb's doing
COLLAT_REST_W_RAD_S = 0.5
TOUCH_MARGIN_M = 0.02          # bound-box gap that counts as contact (bound boxes are the render bound: a few mm larger than the collider)
HAND_R_M = 0.06                # a hand / finger / wrist link as a sphere of this radius (Franka hand 0.2 x 0.06 m, fingers 0.02 x 0.05)
NEAR_FILTER_M = 0.8            # bodies whose baseline centre is farther than this from every agent are not read in that step
ROBOT_LINK_WORDS = ("hand", "finger", "link5", "link6", "link7", "tcp", "leftfinger", "rightfinger")


def _qrot(q, v):
    """v rotated by q = (x, y, z, w)."""
    x, y, z, w = (float(c) for c in q)
    vx, vy, vz = (float(c) for c in v)
    tx, ty, tz = 2.0 * (y * vz - z * vy), 2.0 * (z * vx - x * vz), 2.0 * (x * vy - y * vx)
    return (vx + w * tx + (y * tz - z * ty), vy + w * ty + (z * tx - x * tz), vz + w * tz + (x * ty - y * tx))


def world_box(corners, pos, q):
    """World axis-aligned box ((xmin, ymin, zmin), (xmax, ymax, zmax)) of a body's local bound corners at pose (pos, q)."""
    pts = [[float(pos[k]) + c for k, c in enumerate(_qrot(q, v))] for v in corners]
    return tuple(min(p[k] for p in pts) for k in range(3)), tuple(max(p[k] for p in pts) for k in range(3))


def box_gap(a, b) -> float:
    """Distance between two axis-aligned boxes (0 when they overlap)."""
    d = [max(0.0, a[0][k] - b[1][k], b[0][k] - a[1][k]) for k in range(3)]
    return math.sqrt(sum(x * x for x in d))


def point_box_gap(p, b) -> float:
    d = [max(0.0, b[0][k] - p[k], p[k] - b[1][k]) for k in range(3)]
    return math.sqrt(sum(x * x for x in d))


class CollatTracker:
    """SYNC (finding LW-07): which bodies the verb's motion can have moved.  Started by snapshot() (the collateral
    baseline), sampled every env step through the executor's step_hook (chained: an existing hook still runs first), read by collateral().
    The host gives no per-body contact reports (no contact sensors on the labware; a PhysX contact-report subscription is not set up in
    the RUA host), so contact is PROXIMITY of bound boxes: a body is touched when the hand (robot hand / finger / wrist links as
    HAND_R_M spheres), the held item, or a body already touched comes within TOUCH_MARGIN_M of its bound box during the verb (a body
    resting on a touched one is within the margin: the chain covers 'it stood on something the verb moved').  A body counts against
    the verb only if it was at rest at the baseline AND it was touched; any other body that moved is a scene fact."""

    def __init__(self, inner, names, skip=()):
        self.inner = inner
        self.skip = set(skip or ())
        self.names = [n for n in names if n not in self.skip]
        self.base, self.v0, self.corners = {}, {}, {}
        for n in self.names:
            try:
                p, q = inner.pose(n)
                self.base[n] = [float(c) for c in p]
                self.v0[n] = self._vel(n)
                self.corners[n] = _local_corners(inner, n) or [[x, y, z] for x in (-0.05, 0.05) for y in (-0.05, 0.05) for z in (-0.05, 0.05)]
            except Exception:  # noqa: BLE001
                continue
        self.touched = {}          # name -> (step, by)
        self.samples = 0
        self.prev_hook = getattr(inner, "step_hook", None)

    @classmethod
    def start(cls, inner, names, skip=()):
        old = inner.__dict__.get("_sync_collat")
        if old is not None:
            old.stop()
        tr = cls(inner, names, skip)
        prev = tr.prev_hook

        def hook(ex, _tr=tr, _prev=prev):
            if _prev is not None:
                _prev(ex)
            _tr.sample()
        tr.hook = hook
        inner.step_hook = hook
        inner.__dict__["_sync_collat"] = tr
        return tr

    def stop(self):
        if getattr(self.inner, "step_hook", None) is getattr(self, "hook", None):
            self.inner.step_hook = self.prev_hook
        if self.inner.__dict__.get("_sync_collat") is self:
            self.inner.__dict__["_sync_collat"] = None

    def _vel(self, n):
        try:
            import torch

            o = self.inner.env.scene[n]
            e = int(getattr(self.inner, "env_index", 0))
            with torch.inference_mode():
                v = o.data.root_link_lin_vel_w
                w = o.data.root_link_ang_vel_w
                v = v.torch if hasattr(v, "torch") else v
                w = w.torch if hasattr(w, "torch") else w
                return (math.sqrt(sum(float(c) ** 2 for c in v[e])), math.sqrt(sum(float(c) ** 2 for c in w[e])))
        except Exception:  # noqa: BLE001
            return (None, None)

    def at_rest(self, n) -> bool | None:
        v, w = self.v0.get(n, (None, None))
        if v is None:
            return None
        return v <= COLLAT_REST_V_M_S and (w is None or w <= COLLAT_REST_W_RAD_S)

    def _hand_points(self):
        try:
            import torch

            r = self.inner.env.scene["robot"]
            names = list(getattr(r, "body_names", None) or getattr(r.data, "body_names", []) or [])
            e = int(getattr(self.inner, "env_index", 0))
            with torch.inference_mode():
                P = r.data.body_pos_w
                P = P.torch if hasattr(P, "torch") else P
                o0 = self.inner.env.scene.env_origins[e]
                return [[float(P[e, i, k] - o0[k]) for k in range(3)] for i, b in enumerate(names)
                        if any(w in b.lower() for w in ROBOT_LINK_WORDS)]
        except Exception:  # noqa: BLE001
            return []

    def _box(self, n):
        p, q = self.inner.pose(n)
        return world_box(self.corners[n], [float(c) for c in p], q)

    def sample(self):
        """One env step: mark every body within TOUCH_MARGIN_M of an agent (hand links, held item, bodies touched before)."""
        self.samples += 1
        pts = self._hand_points()
        agents = []                                    # (kind, point or box, label)
        for p in pts:
            agents.append(("pt", p, "hand"))
        try:
            h = self.inner.holding()
        except Exception:  # noqa: BLE001
            h = None
        if h is not None and h in self.corners:
            agents.append(("box", self._box(h), "held:" + h))
        for n in list(self.touched):
            if n in self.corners:
                agents.append(("box", self._box(n), "pushed:" + n))
        if not agents:
            return
        centres = [a[1] if a[0] == "pt" else [0.5 * (a[1][0][k] + a[1][1][k]) for k in range(3)] for a in agents]
        for n in self.names:
            if n in self.touched or n == h or n not in self.base:
                continue
            b0 = self.base[n]
            if min(math.dist(b0, c) for c in centres) > NEAR_FILTER_M:
                continue
            bx = self._box(n)
            for (kind, g, label) in agents:
                if label == "pushed:" + n:
                    continue
                gap = (point_box_gap(g, bx) - HAND_R_M) if kind == "pt" else box_gap(g, bx)
                if gap <= TOUCH_MARGIN_M:
                    self.touched[n] = (self.samples, label)
                    break

    def attribute(self, bad: list) -> list:
        """Split collateral entries: kept = the verb's (at rest at the baseline and touched); the others go to the scene-fact list
        (inner._sync_moved_other).  No step sampled (the hook never ran): the entries are kept (the 12-12 rule), marked."""
        keep, other = [], []
        for e in bad:
            n = e.get("_scene")
            if self.samples == 0:
                keep.append(dict(e, attributed="no contact samples (12-12 rule)"))
                continue
            rest = self.at_rest(n)
            t = self.touched.get(n)
            if rest is not False and t is not None:
                keep.append(dict(e, attributed="touched by " + t[1]))
            else:
                why = "already moving at the start (%.0f mm/s)" % (1e3 * self.v0[n][0]) if rest is False else \
                    "nothing the robot held or touched came near it"
                other.append(dict(e, why=why))
        self.inner.__dict__["_sync_moved_other"] = other
        self.stop()
        return keep


def moved_other_facts(inner) -> list:
    """SYNC (LW-07): scene-fact lines of the bodies that moved during the last verb but not by it (popped once)."""
    other = inner.__dict__.pop("_sync_moved_other", None) or []
    out = []
    for e in other:
        s = "%s moved %.0f mm" % (e.get("container"), float(e.get("moved_mm") or 0.0))
        if float(e.get("tilt_change_deg") or 0.0) >= KNOCK_TILT_DEG:
            s += " and tilted %.0f deg" % float(e["tilt_change_deg"])
        out.append(s + " during this action; %s" % e.get("why"))
    for e in inner.__dict__.pop("_sync_held_facts", None) or []:
        out.append("%s (in the hand when this action began) was let go and now stands upright at %s" % (e.get("container"), e.get("now")))
    return out


# ------------------------------------------------------------------------------------------------ SYNC: the held item
def held_verdict(after: dict, on_floor, moving) -> tuple:
    """SYNC: what happened to the item that was in the hand when the verb began -> (verdict, why).  Pure.  after = its snapshot entry
    now; on_floor = body_floor's answer (None: unknown -> origin z < FLOOR_Z_M); moving = still moving at the end (None: unknown).
    'held': still in the hand (no charge).  'set_down': out of the hand, at rest, upright (tilt <= TIP_KNOCK_DEG, the collateral's own
    tip line) and not on the floor = standing on a support (a fact line, no charge).  'dropped': out of the hand and on the floor,
    tipped / lying, or still moving (charged, by name).  How far it travelled with the hand is never part of the verdict."""
    if after.get("loc") == {"robot": "gripper"}:
        return "held", ""
    tilt = float(after.get("tilt_deg") or 0.0)
    pos = after.get("pos") or [0.0, 0.0, 1.0]
    floor = bool(on_floor) if on_floor is not None else float(pos[2]) < FLOOR_Z_M
    if floor:
        return "dropped", "let go: it is on the floor"
    if tilt > TIP_KNOCK_DEG:
        return "dropped", "let go: it lies tipped at %.0f deg" % tilt
    if moving:
        return "dropped", "let go: still moving at the end of the action"
    return "set_down", ""


def _held_entries(inner, held_out, tr=None) -> list:
    """SYNC: collateral entries (charged drops) for the items held at the verb's start; set-downs go to inner._sync_held_facts."""
    charged, facts = [], []
    for n, a, b in held_out:
        on_floor, moving = None, None
        try:
            on_floor = body_floor(inner, n, b["pos"], inner.pose(n)[1]).get("on_floor")
        except Exception:  # noqa: BLE001 - origin height rule
            on_floor = None
        try:
            v, w = (tr._vel(n) if tr is not None else (None, None))
            moving = None if v is None else (v > COLLAT_REST_V_M_S or (w is not None and w > COLLAT_REST_W_RAD_S))
        except Exception:  # noqa: BLE001
            moving = None
        verdict, why = held_verdict(b, on_floor, moving)
        if verdict == "held":
            continue
        cid = inner.scene.cid_of.get(n, n)
        d_mm = 1e3 * math.dist(a.get("pos") or [0, 0, 0], b.get("pos") or [0, 0, 0])
        e = {"container": cid, "was": a.get("text"), "now": b.get("text"), "tilt_deg": b.get("tilt_deg"), "moved_mm": round(d_mm, 1),
             "tilt_change_deg": round(abs(float(b.get("tilt_deg") or 0.0) - float(a.get("tilt_deg") or 0.0)), 1)}
        if verdict == "set_down":
            facts.append(e)
        else:
            charged.append(dict(e, dropped=True, attributed="in the hand at the start; " + why))
    inner.__dict__["_sync_held_facts"] = facts
    return charged


# ------------------------------------------------------------------------------------------------ 12-12 (amendment CT): physical state
FLOOR_Z_M = 0.30              # a body whose origin is lower than this (world z) lies on the floor (as CAP_FLOOR_Z_M below)
TOPPLE_DEG = 45.0             # tilted more than this = lying / knocked over (the scripted executor's _knock_sub rule)
SAME_LEVEL_M = 0.07           # a place counts as the surface a loose body rests on when its rest height is within this of the body
NEAR_PLACE_M = 0.30           # ... and its centre within this horizontally (where()'s own 'nearest place on the same level' radius)
JOINT_MOVE_TOL = 0.01         # m or rad: an instrument joint moved (scene_readback.TOL, gestures.settle_and_compare's agreement)


# ------------------------------------------------------------------------------------------------ 12-14 part 'sync' (agent sync, PHYSSYNC)
# Everything below marked SYNC is used only when the overlay part 'sync' is ON in this process (EB_PHYS1214 selects it: its apply()
# marks Matterix scene_readback with _phys1214_sync).  Off (pt1213 overlay, EB_PHYS1214=0 / all,-sync, offline mocks): the 12-13 rules.
FLOOR_SURFACE_Z_M = 0.0       # SYNC: the lab floor's top (solid_bench row 325: one static box collider whose top is z 0)
FLOOR_CONTACT_M = 0.025       # SYNC: a body touches the floor when its lowest point is within this of it (where()'s own 25 mm seat dz)


def sync_part():
    """The part 'sync' module when it is on in this process, else None (SYNC)."""
    import sys

    SR = sys.modules.get("matterix_tasks.chemlab_embodied.scene_readback")
    if SR is None or not getattr(SR, "_phys1214_sync", False):
        return None
    return sys.modules.get("matterix_tasks.chemlab_embodied.phys1214_sync")


def _qrot_z(q, v) -> float:
    """World z of the body-frame vector v rotated by q = (x, y, z, w) (the scene's quaternion order: executor.tilt_deg)."""
    x, y, z, w = (float(c) for c in q)
    vx, vy, vz = (float(c) for c in v)
    # third row of the rotation matrix of a unit quaternion
    return 2.0 * (x * z - w * y) * vx + 2.0 * (y * z + w * x) * vy + (1.0 - 2.0 * (x * x + y * y)) * vz


def _local_corners(inner, n):
    """8 corners of body n's bound in its own frame (SYNC).  The spawn-time USD bound of the body prim (as the QA harness's Geo.local_bounds)
    when Isaac is up, else the container's catalog cylinder (crosswalk.asset_spec: radius, height, base_offset); cached per body."""
    cache = inner.__dict__.setdefault("_sync_corners", {})
    if n in cache:
        return cache[n]
    L = None
    try:
        import numpy as _np
        import omni.usd
        from pxr import Usd, UsdGeom

        o = inner.env.scene[n]
        path = (getattr(o.cfg, "prim_path", "") or "").replace("env_.*", "env_0").replace(".*", "0")
        st = omni.usd.get_context().get_stage()
        p = st.GetPrimAtPath(path)
        if p and p.IsValid():
            r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_], useExtentsHint=False).ComputeWorldBound(p).ComputeAlignedRange()
            if not r.IsEmpty():
                a, b = r.GetMin(), r.GetMax()
                C = _np.array([[x, y, z, 1.0] for x in (a[0], b[0]) for y in (a[1], b[1]) for z in (a[2], b[2])])
                M = _np.asarray(UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(p), dtype=_np.float64)
                L = [[float(v) for v in row] for row in (C @ _np.linalg.inv(M))[:, :3]]
    except Exception:  # noqa: BLE001 - no Isaac (offline) / no prim: the catalog cylinder
        L = None
    if L is None:
        try:
            from matterix_tasks.chemlab_embodied import crosswalk as X

            s = X.asset_spec(inner.scene.assets[n])
            r, h, bo = float(s["radius_m"]), float(s["height_m"]), float(s.get("base_offset_m", 0.0))
            L = [[x, y, z] for x in (-r, r) for y in (-r, r) for z in (-bo, h - bo)]
        except Exception:  # noqa: BLE001
            L = None
    cache[n] = L
    return L


def lowest_z(corners, pos, q):
    """Lowest world z of a body's bound corners at pose (pos, q (x, y, z, w)); None without corners (SYNC)."""
    if not corners:
        return None
    return min(float(pos[2]) + _qrot_z(q, c) for c in corners)


def support_under(inner, n, pos, low):
    """(z, collider path) of the highest collider straight under the body's centre, the body itself and the robot left out (PhysX scene
    query); None when the query is not available (SYNC)."""
    try:
        from omni.physx import get_physx_scene_query_interface

        sq = get_physx_scene_query_interface()
        o = inner.env.scene[n]
        own = (getattr(o.cfg, "prim_path", "") or "").replace("env_.*", "env_0").replace(".*", "0")
    except Exception:  # noqa: BLE001
        return None
    hits = []

    def cb(h):
        try:
            hits.append((float(h.position[2]), str(h.collision)))
        except Exception:  # noqa: BLE001
            pass
        return True

    try:
        sq.raycast_all((float(pos[0]), float(pos[1]), float(max(pos[2], low + 0.01))), (0.0, 0.0, -1.0), 2.0, cb)
    except Exception:  # noqa: BLE001
        return None
    hits = [h for h in hits if not (own and h[1].startswith(own)) and "/robot" not in h[1].lower()]
    # cert CE-sync: a loose container is not a support surface - a bottle lying on the floor against / 2 mm into another
    # fallen bottle had its ray stop on that bottle ('not floor').  The ray looks through every loose container to the furniture / floor.
    loose = _loose_paths(inner, skip=(n,))
    hits = [h for h in hits if not any(h[1] == p or h[1].startswith(p + "/") for p in loose)]
    return max(hits) if hits else (None, None)


def _loose_paths(inner, skip=()) -> list:
    """SYNC: prim paths (env 0) of the scene's loose containers (inner.handled), the ones in skip left out."""
    out = []
    for m in list(getattr(inner, "handled", []) or []):
        if m in skip:
            continue
        try:
            p = (getattr(inner.env.scene[m].cfg, "prim_path", "") or "").replace("env_.*", "env_0").replace(".*", "0")
        except Exception:  # noqa: BLE001
            continue
        if p:
            out.append(p.rstrip("/"))
    return out


def floor_state(low, support) -> dict:
    """SYNC: is a body lying on the lab floor?  Pure: low = its lowest point (world z, None: unknown); support = (top z, collider path) of
    the highest collider under it (None: no scene query).  On the floor = its lowest point touches the floor surface (FLOOR_CONTACT_M)
    and what is under it is the floor, not a shelf / cabinet bottom / tray standing at floor level.  -> {on_floor, lowest_z, support}"""
    if low is None:
        return {"on_floor": None, "lowest_z": None, "support": None}
    touches = low <= FLOOR_SURFACE_Z_M + FLOOR_CONTACT_M
    sup = None
    if support is not None and support[0] is not None:
        sup = {"z": round(float(support[0]), 4), "path": support[1]}
        on_other = float(support[0]) > FLOOR_SURFACE_Z_M + 0.005 and float(support[0]) >= low - FLOOR_CONTACT_M
        touches = touches and not on_other
    return {"on_floor": bool(touches), "lowest_z": round(float(low), 4), "support": sup}


def body_floor(inner, n, pos, q) -> dict:
    """SYNC: floor_state of body n at its pose now."""
    low = lowest_z(_local_corners(inner, n), pos, q)
    sup = support_under(inner, n, pos, low) if low is not None and low <= FLOOR_SURFACE_Z_M + 0.2 else None
    return floor_state(low, sup)


def _nearest_places(inner, n, pos):
    """[(dist_xy_m, dz_m, world_loc, key)] of the scene's named places for body n, nearest first (cap pads skipped)."""
    out = []
    try:
        cands = inner._candidate_targets(n)
    except Exception:  # noqa: BLE001
        return out
    for t in cands:
        try:
            if t is None or str(t.key).startswith("cap_pad:") or not getattr(t, "world_loc", None):
                continue
            out.append((math.dist(pos[:2], t.rest_w[:2]), abs(pos[2] - t.rest_w[2]), dict(t.world_loc), t.key))
        except Exception:  # noqa: BLE001
            continue
    out.sort(key=lambda x: x[0])
    return out


def body_state(inner, n) -> dict:
    """What one container body is physically now: {scene, container, loc (where() or None), text, pos, tilt_deg, held, lying,
    on_floor, near ({loc, key, d_mm, dz_mm}: the nearest named place on the level the body rests on, None if none within
    NEAR_PLACE_M), nearest_any ({key, d_mm, dz_mm})}."""
    loc, text, nums = inner.where(n)
    p, q = inner.pose(n)
    pos = [round(float(c), 4) for c in p]
    tilt = round(float(inner.tilt_deg(q)), 1)
    held = loc == {"robot": "gripper"}
    out = {"scene": n, "container": inner.scene.cid_of.get(n, n), "loc": loc, "text": text, "pos": pos, "tilt_deg": tilt, "held": held,
           "lying": (not held) and tilt > TOPPLE_DEG, "on_floor": (not held) and pos[2] < FLOOR_Z_M, "near": None, "nearest_any": None}
    if sync_part() is not None and not held:
        # SYNC (SY-05): the body's lowest point on the floor surface with the floor under it - not its origin under 0.30 m (bottles
        # on the bottom shelf of a storage cabinet, origin z 0.11-0.19, were 'on the floor'; pilot 1214 record, 24 of 34 failures)
        try:
            fs = body_floor(inner, n, p, q)
        except Exception as exc:  # noqa: BLE001
            fs = {"on_floor": None, "error": f"{type(exc).__name__}: {exc}"[:120]}
        if fs.get("on_floor") is not None:
            out["on_floor"] = fs["on_floor"]
        out["floor"] = dict(fs, rule="sync")
    if not held and loc is None and not out["on_floor"]:
        pl = _nearest_places(inner, n, pos)
        same = [x for x in pl if x[1] <= SAME_LEVEL_M and x[0] <= NEAR_PLACE_M]
        if same:
            d, dz, wl, key = same[0]
            out["near"] = {"loc": wl, "key": key, "d_mm": round(d * 1e3, 1), "dz_mm": round(dz * 1e3, 1)}
        if pl:
            d, dz, wl, key = min(pl, key=lambda x: math.hypot(x[0], x[1]))
            out["nearest_any"] = {"loc": wl, "key": key, "d_mm": round(d * 1e3, 1), "dz_mm": round(dz * 1e3, 1)}
    return out


def scene_state(inner) -> dict:
    """{container id: body_state} of every container body the scene handles (main thread)."""
    out = {}
    for n in list(getattr(inner, "handled", []) or []):
        try:
            b = body_state(inner, n)
            out[b["container"]] = b
        except Exception as exc:  # noqa: BLE001
            out[inner.scene.cid_of.get(n, n)] = {"scene": n, "error": f"{type(exc).__name__}: {exc}"[:200]}
    return out


def _bridged_joints(iid) -> list:
    """[(joint, state id, scale, offset)] of the instrument's bridged joints (joint_coupling's mappings: the runtime state each drives)."""
    try:
        from matterix.managers.semantics.primitive_semantics.chemsim.joint_coupling import bridge_joint_mappings
        from matterix_tasks.chemlab_embodied import crosswalk as X

        return [(m["joint"], m.get("state"), float(m.get("scale", 1.0)), float(m.get("offset", 0.0)))
                for m in bridge_joint_mappings(X.instrument_asset(iid)) if m.get("joint")]
    except Exception:  # noqa: BLE001
        return []


PART_WORDS = ("door", "lid", "cover", "sash", "drawer", "tray", "shield", "hatch", "hood", "flap",
              "guard", "latch", "flange", "enclosure", "furnace")
# 12-13 (round 1213_1102, l4_pt_btex_1): the text world's own part vocabulary (chemlab compile/shared_gen.PART_WORDS) - the Atomx
# guard, pushed open by the arm, was no "part" here: never compared with its record, never told
NOT_PART_WORDS = ("key", "button", "switch", "knob", "dial")


def _is_part(name) -> bool:
    """A part a hand moves and that stays where it is put (door, lid, cover ...).  Knobs and dials are left out: undriven knob joints
    drift in the scene by themselves (probe 1212_2040_ct: pccell_ed64002 knobs ran to their limits during base moves)."""
    low = str(name).lower()
    return any(w in low for w in PART_WORDS) and not any(w in low for w in NOT_PART_WORDS)


def _part_joints(iid) -> list:
    """Names of the instrument's articulated joints that are parts a hand can move (doors, lids, covers, sashes, drawers, trays,
    shields; not keys or buttons), from the articulation index."""
    try:
        from matterix_tasks.chemlab_embodied import crosswalk as X

        js = (X.articulation_index().get(X.instrument_asset(iid)) or {}).get("joints") or []
    except Exception:  # noqa: BLE001
        return []
    out = []
    for j in js:
        name = j.get("name") if isinstance(j, dict) else str(j)
        low = str(name).lower()
        if name and _is_part(low):
            out.append(name)
    return out


SYNC_FLAGS = ("ramping", "pending", "hand_set", "hand_moved_on")
"""SYNC: what the part 'sync' says about a joint (phys1214_sync.runtime_joint_target): on its way to the runtime's value / being taken up by
the runtime / standing where a hand left it (no drive of the product moves it) / moved on since (not recorded yet)."""


def joint_state(inner, world=None, iids=None) -> dict:
    """{iid: {joint: {value, state, runtime (the value the runtime's state asks of the joint, bridged joints only)}}} of the hosted
    instruments' movable parts (main thread)."""
    out = {}
    try:
        runner = inner.attach_gestures().runner
    except Exception:  # noqa: BLE001
        return out
    rt_of = None
    if world is not None:
        try:
            from matterix_tasks.chemlab_embodied.gestures import runtime_state as rt_of
        except Exception:  # noqa: BLE001
            rt_of = None
    tgt_of = None
    if world is not None:
        try:
            from matterix_tasks.chemlab_embodied.scene_readback import runtime_joint_target as tgt_of
        except Exception:  # noqa: BLE001 - an older Matterix: bool / table parts are not compared
            tgt_of = None
    SP = sync_part()
    for iid in list(iids if iids is not None else (getattr(inner.scene, "instruments", None) or {})):
        maps = {j: (s, sc, of) for j, s, sc, of in _bridged_joints(iid)}
        names = [j for j in dict.fromkeys(list(maps) + _part_joints(iid)) if _is_part(j)]
        ub, npr, rk = {}, {}, {}
        if SP is not None:
            # SYNC (SY-03): every bridged joint the table reads back (valves, knobs, stages ...; not velocity rows); (SY-04) the
            # unbridged parts with the runtime state that is their position (or none: a scene fact)
            npr = SP.rows_of("nonpart").get(iid) or {}
            names += [j for j, r in npr.items() if j in maps and j not in names and "velocity row" not in str(r.get("reason") or "")]
            ub = SP.rows_of("unbridged").get(iid) or {}
            names += [j for j in ub if j not in names]
            rk = {j: r for j, r in (SP.rows_of("rocker").get(iid) or {}).items() if r.get("decision") != "bridge_row"}
            names += [j for j in rk if j not in names]
        if not names:
            continue
        st = {}
        if rt_of is not None and (maps or any(r.get("state") for r in list(ub.values()) + list(rk.values()))):
            try:
                st = rt_of(world, iid) or {}
            except Exception:  # noqa: BLE001
                st = {}
        row = {}
        for j in names:
            try:
                v = runner.joint_value(iid, j)
            except Exception:  # noqa: BLE001
                v = None
            if v is None:
                continue
            e = {"value": round(float(v), 5), "state": None, "runtime": None}
            if j in rk:
                e.update(_rocker_entry(rk[j], st, float(v)))
            elif j in ub and j not in maps:
                e.update(_unbridged_entry(ub[j], st, float(v)))
            elif SP is not None and (npr.get(j) or {}).get("decision") == "manual_no_writer":
                # SYNC: a manual valve / knob / lever the runtime has no way to record: its position is a scene fact (no runtime
                # value -> never driven back; a move is stated); record_value = what the record says, for the read-out only
                s, sc, of = maps[j]
                e.update(state=s, scale=sc, offset=of, manual_no_writer=True)
                rv = st.get(s) if s else None
                if isinstance(rv, (int, float)) and not isinstance(rv, bool):
                    e["record_value"] = round(float(rv) * sc + of, 5)
            elif j in maps:
                s, sc, of = maps[j]
                e.update(state=s, scale=sc, offset=of)
                rv = st.get(s) if s else None
                if isinstance(rv, (int, float)) and not isinstance(rv, bool):
                    e["runtime"] = round(float(rv) * sc + of, 5)
                elif isinstance(rv, bool):
                    e["runtime_bool"] = rv
                if e["runtime"] is None and tgt_of is not None:
                    # 12-13 (amendment PT): a part whose runtime state is a bool / an enumerated value: the joint value the scene's own
                    # sync asks of it (Matterix scene_readback.runtime_joint_target: open -> the upper limit, ...)
                    try:
                        t = tgt_of(inner, iid, j)
                    except Exception:  # noqa: BLE001
                        t = None
                    if t and t.get("q_runtime") is not None:
                        e.update(runtime=round(float(t["q_runtime"]), 5), runtime_kind=t.get("kind"), tol=t.get("tol"),
                                 range=[t.get("lo"), t.get("hi")])
                    if t:
                        for k in SYNC_FLAGS:                    # SYNC: the part 'sync' runtime_joint_target adds them
                            if t.get(k):
                                e[k] = True
                elif SP is not None and tgt_of is not None:
                    try:                                         # SYNC: a number row still on its way to the runtime's value
                        t = tgt_of(inner, iid, j)
                    except Exception:  # noqa: BLE001
                        t = None
                    for k in SYNC_FLAGS:
                        if t and t.get(k):
                            e[k] = True
            row[j] = e
        if row:
            out[iid] = row
    if SP is not None and iids is None:
        for n, row in storage_parts(inner, runner, set(out) | set(getattr(inner.scene, "instruments", None) or {})).items():
            out[n] = row
    return out


def _unbridged_entry(r: dict, st: dict, q: float) -> dict:
    """SYNC (SY-04): joint_state fields of a part no bridge row maps (part 'sync' table row group 'unbridged').  With a runtime state for it:
    the value the record puts the part at (number: state * scale + offset; as_bool: the end the record has, tolerance half the travel,
    so only the other side of half travel disagrees - BridgedJointSync's bool rule); without one: untracked (a scene fact)."""
    out = {"unbridged": True, "state": r.get("state")}
    rg = r.get("range") or [None, None]
    if rg[0] is not None and rg[1] is not None:
        out["range"] = [float(rg[0]), float(rg[1])]
    if not r.get("state"):
        out["untracked"] = True
        return out
    rv = st.get(r["state"])
    sc, of = float(r.get("scale", 1.0)), float(r.get("offset", 0.0))
    if r.get("as_bool") and "range" in out:
        lo, hi = out["range"]
        if isinstance(rv, bool):
            open_ = rv
        elif isinstance(rv, (int, float)):
            open_ = (float(rv) * sc + of - lo) / max(hi - lo, 1e-9) > 0.5
        else:
            return out
        out.update(runtime=round(hi if open_ else lo, 5), runtime_bool=open_, runtime_kind="bool", tol=round(0.5 * (hi - lo) - 1e-6, 6),
                   scale=sc, offset=of)
    elif isinstance(rv, (int, float)) and not isinstance(rv, bool):
        out.update(runtime=round(float(rv) * sc + of, 5), scale=sc, offset=of)
    return out


def _rocker_entry(r: dict, st: dict, q: float) -> dict:
    """SYNC (part drives' bistable rockers): joint_state fields of a rotary / rocker switch (part sync table group 'rocker').
    now = the stable position nearest the joint; with a runtime state for the switch the record's position (runtime value ->
    value_to_position) and its angle as 'runtime', tolerance half the gap to the nearest other position (only a rocker on another
    position disagrees); state key 'rocker:<state>' (its writer).  Without one: untracked (a scene fact)."""
    pos = {k: float(v) for k, v in (r.get("positions") or {}).items()}
    out = {"rocker": True}
    if pos:
        now = min(pos, key=lambda n: (abs(pos[n] - q), n))
        out["position"] = now
        out["positions"] = pos
    if r.get("decision") not in ("writer", "writer_interlocked") or not r.get("state") or not pos:
        out.update(untracked=True, state=r.get("state"))
        if r.get("stable_rad"):
            out["range"] = [float(min(r["stable_rad"])), float(max(r["stable_rad"]))]
        return out
    rv = st.get(r["state"])
    if isinstance(rv, dict) and r.get("value_key"):
        rv = rv.get(r["value_key"])
    rec = (r.get("value_to_position") or {}).get(str(rv).lower()) if isinstance(rv, bool) else None
    out["state"] = "rocker:" + r["state"]
    if rec is None or rec not in pos:
        return out
    gap = min([abs(pos[rec] - pos[n]) for n in pos if n != rec] or [0.0])
    out.update(runtime=round(pos[rec], 5), record_position=rec, runtime_kind="rocker", tol=round(0.5 * gap - 1e-6, 6), scale=1.0,
               offset=0.0)
    return out


STORAGE_CLOSED_FRAC = 0.05     # SYNC: a storage leaf / lid within this fraction of its travel from its lower end is shut


def storage_parts(inner, runner=None, skip=()) -> dict:
    """SYNC: {articulation: {joint: {value, state None, runtime None, furniture True, untracked True, range}}} of the scene's
    articulations that are not instruments and not the robot (storage furniture: cabinet leaves, freezer / fridge doors and drawers,
    the desiccator lid): their position is a scene fact; the lab record has no state for them (no new text-world state)."""
    out = {}
    try:
        arts = dict(getattr(inner.env.scene, "articulations", {}) or {})
    except Exception:  # noqa: BLE001
        return out
    import torch

    for n, a in sorted(arts.items()):
        if n in skip or "robot" in n.lower():
            continue
        try:
            names = list(getattr(a, "joint_names", None) or getattr(a.data, "joint_names", []) or [])
            with torch.inference_mode():
                q = a.data.joint_pos
                q = q.torch if hasattr(q, "torch") else q
                L = a.data.joint_pos_limits
                L = L.torch if hasattr(L, "torch") else L
            e0 = int(getattr(inner, "env_index", 0))
            row = {}
            for i, j in enumerate(names):
                if not _is_part(j):
                    continue
                lo, hi = float(L[e0, i, 0]), float(L[e0, i, 1])
                row[j] = {"value": round(float(q[e0, i]), 5), "state": None, "runtime": None, "furniture": True, "untracked": True,
                          "range": [round(lo, 5), round(hi, 5)]}
            if row:
                out[n] = row
        except Exception:  # noqa: BLE001
            continue
    return out


def untracked_facts(js: dict, only_open: bool = True) -> list:
    """SYNC: fact lines of the parts the lab record does not track (unbridged instrument parts without a runtime state, storage furniture),
    as they physically stand now: 'door_left_joint of gas_cabinet_flammable stands open 1.571 of 0..3.142 rad (50 %)'.  only_open: the
    ones away from their lower (shut) end by more than STORAGE_CLOSED_FRAC of their travel."""
    out = []
    for n, row in sorted((js or {}).items()):
        for j, e in sorted(row.items()):
            if not e.get("untracked"):
                continue
            v = float(e["value"])
            if e.get("rocker") and e.get("position"):
                if e["position"] not in ("off", "standby") or not only_open:
                    out.append("%s of %s stands at its '%s' position (%.3f rad; the lab record does not track this switch)" % (
                        j, n, e["position"], v))
                continue
            rg = e.get("range") or [None, None]
            if rg[0] is None or rg[1] is None or rg[1] <= rg[0]:
                out.append("%s of %s stands at %.3f (the lab record does not track this part)" % (j, n, v))
                continue
            f = (v - rg[0]) / (rg[1] - rg[0])
            if only_open and f <= STORAGE_CLOSED_FRAC:
                continue
            out.append("%s of %s stands %s at %.3f of %.3f..%.3f (%d %% of its travel; the lab record does not track this part)" % (
                j, n, "shut" if f <= STORAGE_CLOSED_FRAC else "open", v, rg[0], rg[1], round(100 * f)))
    return out


HAND_PART_TOL_M = 0.005    # a hand-moved part (drawer, probe head) whose joint is this far from the record = the record is wrong


def hand_parts(inner) -> list:
    """[(iid, joint)] of the parts only a hand moves (part_moves: the furniture drawers, the probe / head joints, the parts that carry
    a slot) plus every part the scene already has a recorded position for."""
    from matterix_tasks.chemlab_embodied import part_moves as PM

    keys = [(place, j) for place, d in (getattr(PM, "DRAWERS", None) or {}).items() for j in d.values()]
    keys += [(iid, jv[0]) for iid, jv in (getattr(PM, "PROBE_JOINTS", None) or {}).items()]
    keys += [(k[0], j) for k, j in (getattr(PM, "RIDES", None) or {}).items()]
    keys += list((inner.scene.__dict__.get("part_pos") or {}).keys())
    return list(dict.fromkeys(keys))


def refresh_part_pos(inner) -> dict:
    """12-13 (wave 2): the scene's record of the hand-moved parts (scene.part_pos, which where() and the drawer slots' targets read)
    := the joints as they stand NOW.  part_moves.run wrote it only after its own gesture: a drawer the arm pushed back in during a
    pick stayed 'open 0.29 m' in the record, and a watch glass standing in it was called 'elsewhere' / 'on the floor' / 'D1-01' by
    turns (round 1213_1814, l4_freeze_dry_1).  -> {"iid:joint": value} of every part read (main thread)."""
    from matterix_tasks.chemlab_embodied import part_moves as PM

    out = {}
    try:
        run_ = PM._runner(inner)
    except Exception:  # noqa: BLE001
        return out
    pp = inner.scene.__dict__.setdefault("part_pos", {})
    for iid, j in hand_parts(inner):
        try:
            v = run_.joint_value(iid, j)
        except Exception:  # noqa: BLE001
            v = None
        if v is None:
            continue
        pp[(iid, j)] = float(v)
        out[f"{iid}:{j}"] = round(float(v), 4)
    return out


def part_sync_plan(live: dict, text_value, part_key, tol: float = HAND_PART_TOL_M) -> tuple:
    """(effect part_state or None, fact lines, rows) for the hand-moved parts whose joint does not stand where the lab record has it.
    live: {"iid:joint": value}; text_value(key) -> the record's value; part_key("iid:joint") -> the record's key ('freezer_m20c:D1').
    The lab's effect takes ONE part a time: the part farthest off goes into the effect, every part off is stated as a fact (the
    others follow at the next verbs' reads)."""
    rows = []
    for part, v in sorted((live or {}).items()):
        try:
            key = part_key(part)
            rec = float(text_value(key))
        except Exception:  # noqa: BLE001 - no record for it: nothing to correct
            continue
        if abs(float(v) - rec) > tol:
            rows.append({"part": part, "key": key, "now": round(float(v), 4), "record": round(rec, 4)})
    if not rows:
        return None, [], rows
    rows.sort(key=lambda r: -abs(r["now"] - r["record"]))
    facts = ["%s stands %.3f m out now (the lab record had %.3f m)" % (r["key"], r["now"], r["record"]) for r in rows]
    return {"part": rows[0]["part"], "value_m": rows[0]["now"]}, facts, rows


def joints_moved(pre: dict, now: dict, own=(), tol: float = JOINT_MOVE_TOL) -> list:
    """[{instrument, joint, was, now, state, runtime, agrees, driven}] of the parts that moved by more than tol between two joint_state
    reads (own: (iid, joint) pairs the verb itself moves).  agrees: the joint stands where the runtime's state puts it (None: no
    runtime state for it).  driven: it moved toward the runtime's value (the instrument's own drive)."""
    out = []
    for iid, js in (now or {}).items():
        for j, e in js.items():
            if (iid, j) in set(own):
                continue
            a = ((pre or {}).get(iid) or {}).get(j)
            if a is None or abs(float(e["value"]) - float(a["value"])) <= tol:
                continue
            rt = e.get("runtime")
            out.append({"instrument": iid, "joint": j, "was": a["value"], "now": e["value"], "state": e.get("state"), "runtime": rt,
                        "scale": e.get("scale", 1.0), "offset": e.get("offset", 0.0),
                        "agrees": None if rt is None else abs(float(e["value"]) - float(rt)) <= tol,
                        # 12-13: the part travelled TOWARD where the runtime has it = the instrument's own drive (the bridge ramps a
                        # joint to a new runtime value over many steps: a cover opening after its command, an episode's first steps),
                        # not something the robot pushed (preflight 1213_0345: ika_c6000 cover 0.000 -> 0.172 of 0.195 -> KNOCKED)
                        "driven": rt is not None and abs(float(e["value"]) - float(rt)) < abs(float(a["value"]) - float(rt)) - tol})
    return out


def joints_off_runtime(js: dict, tol: float = JOINT_MOVE_TOL) -> list:
    """[{instrument, joint, value, state, runtime}] of the bridged joints of a joint_state read that stand more than tol from where
    their runtime state puts them (the scene and the text world disagree about that part)."""
    out = []
    for iid, row in (js or {}).items():
        for j, e in row.items():
            rt = e.get("runtime")
            if e.get("ramping") or e.get("pending") or e.get("hand_set"):
                continue          # SYNC: the scene's sync is still moving it to the runtime's value / the runtime is taking it up / a part
                # without a drive that stands where the hand left it (the record has what it can say about it)
            t = max(float(tol), float(e.get("tol") or 0.0))             # a bool / table part: the scene sync's own tolerance
            if rt is not None and abs(float(e["value"]) - float(rt)) > t:
                o = {"instrument": iid, "joint": j, "value": e["value"], "state": e.get("state"), "runtime": rt,
                     "scale": e.get("scale", 1.0), "offset": e.get("offset", 0.0)}
                for k in ("runtime_kind", "runtime_bool", "range", "hand_moved_on"):
                    if e.get(k) is not None:
                        o[k] = e[k]
                out.append(o)
    return out


def off_not_moved(off: list, js: dict = None, tol: float = JOINT_MOVE_TOL) -> tuple:
    """SYNC (cert CE-sync 12-14 19:49): split joints_off_runtime entries (each with 'was' = its value when the verb began, from the
    executor's pre read) -> (moved during the verb: the record follows them, did not move: left as they are).  The record changes only
    when a part physically moves; a part that already stood off its record when the verb began (a start pose not set to the task's
    start record, a refused write of an earlier verb) or whose record a command of this verb changed is not written back.  Without
    'was' (no pre read) an entry counts as moved (the 12-14 rule).  hand_moved_on: a hand-set part that went on moving after the last
    commit (a lid that fell on) is recorded now."""
    moved, still = [], []
    for o in off or []:
        w = o.get("was")
        if w is not None and not o.get("hand_moved_on") and abs(float(o["value"]) - float(w)) <= float(tol):
            still.append(o)
        else:
            moved.append(o)
    return moved, still


def _target_xyz(inner, cid, to):
    """World rest point of the plan's target place (scene.target), or None."""
    if not to:
        return None
    try:
        t = inner.scene.target(dict(to), cid)
        return None if t is None else [float(c) for c in t.rest_w]
    except Exception:  # noqa: BLE001
        return None


# ------------------------------------------------------------------------------------------------ classes
# 12-17: the per-class judges live in their skill packs, rua/skills/<class>/judge.py (rua.skills.check); the old names below
# (CH.check_place, CH.PressWatch ...) still resolve through __getattr__ at the end of this module.


def check(verb_class: str, inner, step_row: dict, pre_state: dict) -> dict:
    """-> readout {success, code, progress, final, ...class fields}; collateral (KNOCKED) for every class.
    ``pre_state``: the context RuaSession collected at the episode start (container, plan, gesture, collateral snapshot, press watch)."""
    ctx = dict(pre_state)
    from rua import skills as SK                     # 12-17: the class judges are the skill packs' judge.py (imported here: no cycle)

    r = SK.check(verb_class, inner, ctx)
    if r is None:
        return {"success": None, "code": "NOT_IMPLEMENTED", "progress": 0.0, "final": False,
                "message": f"verb class {verb_class} is spec only this round (CONTRACT.md section 1)"}
    own = [scene_name(inner, ctx.get("container"))] if ctx.get("container") else []
    own += [f"{o}_cap" for o in own if o]
    knocked = collateral(inner, ctx.get("collateral") or {}, own=own)
    r["collateral"] = knocked
    # 12-13 (amendment PT): the verb's own goal, before collateral: a whole-task commit judges the verb by this (what else moved is
    # recorded in the text world, it does not undo a goal that was met); a single-step episode keeps `success` (collateral fails it)
    r["own_success"], r["own_code"] = r.get("success"), r.get("code")
    dropped = [e["container"] for e in knocked if e.get("dropped")] if sync_part() is not None else []
    if dropped:
        r["dropped"] = dropped           # SYNC: the item held at the start was let go and fell / tipped (charged by name)
    if knocked and r.get("success"):
        r["success"], r["code"] = False, ("DROPPED" if dropped and len(dropped) == len(knocked) else "KNOCKED")
    elif knocked:
        r["knocked_too"] = True
    if getattr(inner, "diverged", None):
        r["success"], r["code"], r["diverged"] = False, "DIVERGED", str(inner.diverged)
    return r


# 12-17: names that moved to a skill pack's judge.py, reachable here under their old names (CH.PressWatch, from .checks import ...)
_MOVED = {
    "_on_floor_place": "place",
    "check_pick": "pick",
    "in_the_way": "pick",
    "check_place": "place",
    "PressWatch": "press",
    "door_code": "door",
    "check_door": "door",
    "CAP_FLOOR_Z_M": "uncap",
    "QUARTER_RAD": "valve",
    "check_base": "base",
    "check_turn_part": "valve",
    "_cap_state": "uncap",
    "_container_kept": "uncap",
    "check_uncap": "uncap",
    "check_recap": "recap",
    "SwirlWatch": "swirl",
    "PourWatch": "pour",
    "check_part": "part",
}


def __getattr__(name):
    pack = _MOVED.get(name)
    if pack is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(f"rua.skills.{pack}.judge"), name)
