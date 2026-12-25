"""the lab rules' once-per-env-step pass - one array pass per rule instead of a Python loop per item.  Speed only: every
value the lab keeps, every write to the simulator and every rule outcome is the one the code before made; nothing of a build file, a
rule, a threshold or the physics changes.  Setting rule_batch (HOST2_RULE_BATCH, off 0; read in rua/host2/fastpaths.py, SPEED.md).

Measured before (rua/host2/checks/SUMMARY.json an earlier check, lab scene, standing): the slot rule (25 SlotAttach, 7 of them over 161-162 items)
took 47 ms per env step on the 120 Hz body; a third of it was the rest skip's own test 'has this item moved since this rule last looked at it'
(rest_skip.begin of the build: two lazy data reads and two torch.equal per item, ~1230 items per env step), a tenth the slot poses
(SlotAttach._all_slot_poses, worked out anew at every rule step although the instruments do not move).

slot rule, 'has the item moved' (rest_skip.begin): the lab asks, for each item of the rule, whether its root pose and com velocity are
the same bits as at this rule's last step.  Here the raw transforms and velocities of every rigid object of the scene are read in one
call each (a rigid body view over the same prim paths as the assets' own views: the buffers Isaac Lab's root_link_pose_w /
root_com_vel_w are read from) and the rule's items' rows are compared with the rows kept from its last step, bit for bit, in one NumPy
pass.  Everything else of begin() is the lab's code, unchanged (it is called with the per-item test answered).  An item that is not
one of the scene's rigid objects, a view that cannot be made: the lab's begin() for that rule.
slot poses (SlotAttach._all_slot_poses): a function of the instrument's root / link poses, the slots' local poses and their offsets.
The tensors it returned are given again while those inputs are the same bits; any bit different: the lab's function.

Proof mode (HOST2_FAST_SHADOW=1): the lab's code runs every time; the batched answer is compared with it (report(): compared /
mismatches).
"""
from __future__ import annotations

import os
import sys
import time

R4 = {"moved_test": {"rules": 0, "items": 0, "batched": 0, "fallback": 0, "compared": 0, "mismatches": 0, "reads": 0},
      "slot_poses": {"calls": 0, "kept": 0, "compared": 0, "mismatches": 0},
      "notes": [], "first_mismatch": None}


def _shadow() -> bool:
    return os.environ.get("HOST2_FAST_SHADOW") == "1"


def _note(s):
    if len(R4["notes"]) < 40:
        R4["notes"].append(str(s)[:300])


def report() -> dict:
    return {k: (dict(v) if isinstance(v, dict) else (list(v) if isinstance(v, list) else v)) for k, v in R4.items()}


def _t(v):
    return v.torch if hasattr(v, "torch") else v


def _np(a):
    import numpy as np

    if hasattr(a, "numpy"):
        a = a.numpy()
    elif hasattr(a, "detach"):
        a = a.detach().cpu().numpy()
    return np.asarray(a)


CLOCK = {"steps": 0, "writes": 0, "on": False}
"""Physics steps (env.sim.step) and rigid object writes (every write_*_to_sim* method of the scene's rigid object classes) made so far:
a raw read is valid while both are unchanged."""


def _hook_clock(env) -> str:
    sim = env.sim
    st = sim.__dict__.get("step")
    if not getattr(st, "_h4", False):
        s0 = sim.step

        def step(*a, _s0=s0, **k):
            CLOCK["steps"] += 1
            try:
                return _s0(*a, **k)
            finally:
                CLOCK["steps"] += 1

        step._h4 = True
        sim.step = step
    n = 0
    for cls in {type(o) for o in env.scene.rigid_objects.values()}:
        for name in dir(cls):
            if not (name.startswith("write_") and "_to_sim" in name):
                continue
            f0 = getattr(cls, name, None)
            if not callable(f0) or getattr(f0, "_h4", False):
                continue

            def w(self, *a, _f0=f0, **k):
                CLOCK["writes"] += 1
                try:
                    return _f0(self, *a, **k)
                finally:
                    CLOCK["writes"] += 1

            w._h4 = True
            setattr(cls, name, w)
            n += 1
    CLOCK["on"] = True
    return f"clock: {n} write methods"


class Raw:
    """Raw root transforms + velocities of every rigid object of the scene, two calls (one rigid body view)."""

    def __init__(self, env):
        import isaaclab.sim as sim_utils

        self.rows, paths = {}, []
        for o in env.scene.rigid_objects.values():
            rv = getattr(o, "root_view", None)
            for e, p in enumerate(list(getattr(rv, "prim_paths", None) or [])):
                self.rows[(id(o), e)] = len(paths)
                paths.append(str(p))
        self.keep = list(env.scene.rigid_objects.values())          # the ids above stay valid
        self.view = None
        if paths:
            sim = sim_utils.SimulationContext.instance().physics_sim_view
            v = sim.create_rigid_body_view(paths)
            if v.count != len(paths) or [str(x) for x in v.prim_paths] != paths:
                raise RuntimeError(f"raw view: {v.count} of {len(paths)} bodies, or in another order")
            self.view = v

    def read(self):
        """(rows, 13) int32: the bits of x y z qx qy qz qw vx vy vz wx wy wz (float32 as read).  The last read is given again while
        no physics step and no write to a rigid object has been made since (CLOCK: counted by the hooks install() puts on)."""
        k = (CLOCK["steps"], CLOCK["writes"])
        if CLOCK["on"] and self.__dict__.get("_k") == k:
            R4["moved_test"]["reads_kept"] = R4["moved_test"].get("reads_kept", 0) + 1
            return self._X
        X = self._read()
        self._k, self._X = k, X
        return X

    def _read(self):
        import numpy as np

        tr = _np(self.view.get_transforms()).reshape(-1, 7)
        ve = _np(self.view.get_velocities()).reshape(-1, 6)
        if tr.dtype != np.float32 or ve.dtype != np.float32:
            raise TypeError(f"raw view dtypes {tr.dtype} / {ve.dtype}")
        R4["moved_test"]["reads"] += 1
        return np.concatenate((tr, ve), axis=1).view(np.int32)


def install(env) -> dict:
    """Wrap the build's rest_skip.begin (slot rule) and SlotAttach._all_slot_poses.  Idempotent; a build without the rest skip: only
    the slot pose memo."""
    import sys

    from . import scene as _SC

    out = {}
    sems = _SC.semantics_of(env, "SlotAttach")
    if not sems:
        return {"rule_batch": "no slot rule in this scene"}
    shadow = _shadow()
    for cls in {type(x) for x in sems}:
        f0 = cls.__dict__.get("_all_slot_poses")
        if f0 is not None and not getattr(f0, "_h4", False):
            cls._all_slot_poses = _slot_pose_memo(f0, shadow)
    out["slot_poses"] = "kept while the instrument rests"
    RS = next((m for k, m in list(sys.modules.items()) if k.endswith("chemsim.rest_skip") and hasattr(m, "begin")), None)
    if RS is None:
        out["moved_test"] = "this build has no rest skip"
        return {"rule_batch": out}
    b0 = getattr(RS.begin, "_h4_orig", None) or RS.begin
    try:
        raw = Raw(env)
    except Exception as exc:  # noqa: BLE001 - the lab's begin stays
        out["moved_test"] = f"not installed ({type(exc).__name__}: {exc})"[:300]
        _note(out["moved_test"])
        return {"rule_batch": out}
    if raw.view is None:
        out["moved_test"] = "no rigid objects"
        return {"rule_batch": out}
    out["clock"] = _hook_clock(env)
    # Same scene, same generation. Raw.read invalidates after a step or a
    # rigid write, including writes by earlier rules in this very pass.
    env.scene._host2_rule_raw = raw
    RS.begin = _begin(RS, b0, raw, shadow)
    out["moved_test"] = "shadow" if shadow else "on"
    out["bodies"] = len(raw.rows)
    return {"rule_batch": out}


def uninstall() -> None:
    import sys

    RS = next((m for k, m in list(sys.modules.items()) if k.endswith("chemsim.rest_skip") and hasattr(m, "begin")), None)
    if RS is not None and getattr(RS.begin, "_h4_orig", None) is not None:
        RS.begin = RS.begin._h4_orig


# ------------------------------------------------------------------------------------------------------------ slot rule: moved test
def _begin(RS, b0, raw, shadow):
    """rest_skip.begin with its per-item loop (same = pose and com velocity bit-equal to the ones of this rule's last step) answered
    from one raw read.  The rest of begin is the lab's: it is run with every item's reference set so that its own loop finds what
    the batched test found (see _answer)."""
    import numpy as np

    st = R4["moved_test"]
    OFF = {"on": True}

    def plan_of(sem, rs):
        """index rows of the rule's items in the raw read, or None (an item that is not a scene rigid object)."""
        p = rs.__dict__.get("_h4")
        if p is not None and p["objs"] is rs.objs:
            return p
        rows = []
        for o in rs.objs:
            for e in range(rs.n):
                r = raw.rows.get((id(o), e))
                if r is None:
                    p = rs.__dict__["_h4"] = {"objs": rs.objs, "idx": None, "prev": None}
                    return p
                rows.append(r)
        p = rs.__dict__["_h4"] = {"objs": rs.objs, "idx": np.asarray(rows, dtype=np.int64), "prev": None}
        return p

    def batched_same(sem, rs, p):
        X = raw.read()
        cur = X[p["idx"]].reshape(rs.N, -1)
        prev = p["prev"]
        p["prev"] = cur
        if prev is None or prev.shape != cur.shape:
            return None                                     # no rows of its last step yet (installed after it ran): the lab's test
        return (cur == prev).all(axis=1).tolist()

    def lab(sem, rs0=None):
        """The lab's begin.  A record this file has answered keeps 'True' for a kept pose: those items get no reference (the lab's
        loop then finds them moved and runs its body for them - its answer, one step later)."""
        rs0 = rs0 if rs0 is not None else sem.__dict__.get("_rest_skip")
        if rs0 is not None and rs0.__dict__.pop("_h4_marked", False):
            for i, x in enumerate(rs0.pose):
                if x is True:
                    rs0.pose[i] = None
                    rs0.same[i] = rs0.lf[i] = False
        return b0(sem)

    def begin(sem):
        # Only a successful batched pass may supply rows for this turn.
        sem.__dict__.pop("_host2_slot_rows", None)
        m = RS.MODE["m"]
        if m == "off":
            return lab(sem)
        rs0 = sem.__dict__.get("_rest_skip")
        if rs0 is None or rs0.objs != sem._objects or rs0.n != int(sem.env.num_envs) or not rs0.ok:
            st["fallback"] += 1
            rs = lab(sem, rs0)                              # the first step of a rule (it makes its record) / a rule it never skips
            if rs is not None and OFF["on"] and rs.ok:      # the rows the lab's loop just took as its references
                try:
                    p = plan_of(sem, rs)
                    if p["idx"] is not None:
                        batched_same(sem, rs, p)
                except Exception as exc:  # noqa: BLE001
                    _note(f"moved test off ({type(exc).__name__}: {exc})")
                    OFF["on"] = False
            return rs
        if not OFF["on"]:
            return lab(sem, rs0)
        p = plan_of(sem, rs0)
        if p["idx"] is None:
            st["fallback"] += 1
            return lab(sem, rs0)
        try:
            same = batched_same(sem, rs0, p)
        except Exception as exc:  # noqa: BLE001 - another kind of view: the lab's test from now on
            _note(f"moved test off ({type(exc).__name__}: {exc})")
            OFF["on"] = False
            return lab(sem, rs0)
        if same is None:
            st["fallback"] += 1
            return lab(sem, rs0)
        st["rules"] += 1
        st["items"] += rs0.N
        if m == "shadow" or shadow:
            rs = lab(sem, rs0)
            if rs is not None:
                st["compared"] += 1
                if list(rs.same) != same:
                    st["mismatches"] += 1
                    if R4["first_mismatch"] is None:
                        R4["first_mismatch"] = {"rule": str(getattr(sem, "name", "?")), "lab": list(rs.same)[:40], "batched": same[:40]}
            return rs
        st["batched"] += 1
        sem.__dict__["_host2_slot_rows"] = p["prev"]
        return _answer(RS, sem, rs0, same)

    begin._h4_orig = b0
    return begin


def _answer(RS, sem, rs, same):
    """rest_skip.begin after its per-item loop, with the loop's answers given: the lab's lines (rest_skip.py begin), the item loop
    replaced by 'same' (an item that moved: its flags cleared and its grasp point forgotten, as the loop does; its kept clone is
    not read again - the test above is by the raw rows)."""
    import torch

    A = RS._att()
    if not A.SCAN_FAST:
        return None
    rs.shadow = False
    try:
        pose = sem._all_slot_poses()
    except Exception as exc:  # noqa: BLE001 - as the lab's begin
        if len(RS.STATS["notes"]) < 20:
            RS.STATS["notes"].append(f"{getattr(sem, 'name', '?')}: slot poses not read ({type(exc).__name__}): not skipped")
        return None
    eq = torch.equal
    if rs.sp is None or not (eq(pose[0], rs.sp) and eq(pose[1], rs.sq) and eq(sem._capture, rs.cap)):
        rs.sp, rs.sq, rs.cap = pose[0], pose[1], sem._capture.clone()
        rs.epoch += 1
    rs.pose_now = pose
    S, lf, P0, G = rs.same, rs.lf, rs.pose, rs.G
    for i, s in enumerate(same):
        if s and P0[i] is not None:
            S[i] = True
        else:
            S[i] = lf[i] = False
            P0[i], G[i] = True, None                        # (P0: 'has a reference', all grasp_seen asks of it)
    rs.__dict__["_h4_marked"] = True
    RS.STATS["slot_steps"] += 1
    RS.STATS["pairs"] += rs.N
    rs.would = rs.far_would = rs.pred = None
    return rs


# ------------------------------------------------------------------------------------------------------------ slot rule: slot poses
def _slot_pose_memo(f0, shadow):
    import torch

    st = R4["slot_poses"]
    eq = torch.equal

    def _all_slot_poses(self):
        st["calls"] += 1
        art = self.parent_asset
        d = getattr(art, "data", None)
        cache = self.__dict__.get("_scan_static")
        if d is None or cache is None or "has_body" not in cache:
            return f0(self)
        try:
            ins = [_t(d.root_link_pos_w), _t(d.root_link_quat_w)]
            if cache["has_body"]:
                ins += [_t(d.body_link_pos_w), _t(d.body_link_quat_w)]
        except AttributeError:
            return f0(self)
        own = (self.slot_offset, self._slot_pos, self._slot_quat, cache["bidx"], cache["root"])
        ins = ins + list(own)                               # (bit compare: inference tensors keep no version counter)
        ver = tuple(id(x) for x in own) + (len(self.slot_names), cache["has_body"])
        m = self.__dict__.get("_h4_sp")
        hit = m is not None and m[0] == ver and all(a.dtype == b.dtype and a.shape == b.shape and eq(a, b) for a, b in zip(ins, m[1]))
        if hit and not shadow:
            st["kept"] += 1
            return m[2]
        out = f0(self)
        if hit:
            st["compared"] += 1
            if not (eq(out[0], m[2][0]) and eq(out[1], m[2][1])):
                st["mismatches"] += 1
        self.__dict__["_h4_sp"] = (ver, [x.clone() for x in ins], out, own)
        return out

    _all_slot_poses._h4 = True
    _all_slot_poses._h4_orig = f0
    return _all_slot_poses


# ------------------------------------------------------------------------------------------------------------ verb snapshot memo
# Setting snap_reuse (HOST2_SNAP_REUSE, off 0).  rua/isaac/checks.snapshot(inner) - the collateral baseline of every container
# (where() + pose + tilt per container, ~32 ms each, 159 in the lab-1 room) - runs at every verb's start and again in its read-out.  An
# entry is a function of the simulator state and the scene's bookkeeping that where() reads; it is given again from the last snapshot
# while ALL of that is the same: one fingerprint of the whole scene (raw transforms + velocities of every rigid object, root pose and
# joint positions of every articulation but the scene's agent - the body, which where() reads only through held() -, every slot rule's
# attached / occupant / blocked table, every hand hold's flag, the answer of inner.held() for every container, the scene and its
# container list).  Anything different by one bit - a physics step that moved
# anything, a text command that wrote a joint or seated an item, a reset: every entry is worked out anew by the lab's code.  An entry
# that raised is never kept.  The contact tracker the baseline starts (track=True) is started exactly as the lab's snapshot does.
SNAP = {"calls": 0, "entries": 0, "kept": 0, "fresh": 0, "fingerprints": 0, "compared": 0, "mismatches": 0, "on": False}
R4["snapshot"] = SNAP


def _fingerprint(inner, names):
    import hashlib

    import numpy as np

    env = inner.env
    sc = env.scene
    h = hashlib.blake2b(digest_size=20)
    h.update(repr((id(inner), id(sc), tuple(names))).encode())
    raw = inner.__dict__.get("_h4_raw")
    if raw is None or raw[0] is not sc:
        raw = inner.__dict__["_h4_raw"] = (sc, Raw(env))
    h.update(raw[1].read().tobytes() if raw[1].view is not None else b"-")
    agent = None
    try:
        agent = sc["robot"] if "robot" in sc.keys() else None    # the scene's agent entity (the body): where() reads it only through held()
    except Exception:  # noqa: BLE001
        agent = None
    for k, a in sc.articulations.items():
        if a is agent:
            continue
        d = a.data
        h.update(k.encode())
        h.update(np.ascontiguousarray(_np(_t(d.root_link_pose_w))).tobytes())
        h.update(np.ascontiguousarray(_np(_t(d.joint_pos))).tobytes())
    from . import scene as _SC

    for s in _SC.semantics_of(env, "SlotAttach"):
        for f in ("attached", "occupant", "_blocked", "slot_offset", "slot_locked"):
            v = getattr(s, f, None)
            if v is not None:
                h.update(np.ascontiguousarray(_np(v)).tobytes())
    for g in _SC.semantics_of(env, "GraspAttach"):
        v = getattr(g, "held", None)
        if v is not None:
            h.update(np.ascontiguousarray(_np(v)).tobytes())
    held = []
    for n in names:
        try:
            held.append(bool(inner.held(n)))
        except Exception as exc:  # noqa: BLE001
            held.append(repr(type(exc)))
    h.update(repr(held).encode())
    SNAP["fingerprints"] += 1
    return h.digest()


def install_snapshot_memo() -> dict:
    import copy

    from rua.isaac import checks as CH

    if getattr(CH.snapshot, "_h4", False):
        SNAP["on"] = True
        return {"snap_reuse": "already"}
    s0 = CH.snapshot
    shadow = _shadow() or os.environ.get("HOST2_SNAP_SHADOW") == "1"     # (HOST2_SNAP_SHADOW=1: proof mode for this part only)

    def snapshot(inner, skip=(), track=True):
        if not SNAP["on"]:
            return s0(inner, skip=skip, track=track)
        SNAP["calls"] += 1
        names = [n for n in list(getattr(inner, "handled", []) or [])]
        _t0 = time.perf_counter()
        try:
            fp = _fingerprint(inner, names)
        except Exception as exc:  # noqa: BLE001 - no fingerprint: the lab's snapshot
            _note(f"snapshot fingerprint: {type(exc).__name__}: {exc}")
            return s0(inner, skip=skip, track=track)
        memo = inner.__dict__.get("_h4_snap")
        if memo is None or memo[0] != fp:
            memo = inner.__dict__["_h4_snap"] = (fp, {})
        keep = memo[1]
        want = [n for n in names if n not in skip]
        if shadow:
            out = s0(inner, skip=skip, track=track)
            for n in want:
                if n in keep and "error" not in out.get(n, {"error": 1}):
                    SNAP["compared"] += 1
                    if keep[n] != out[n]:
                        SNAP["mismatches"] += 1
                        if R4["first_mismatch"] is None:
                            R4["first_mismatch"] = {"snapshot": n, "kept": keep[n], "lab": out[n]}
            for n in want:
                if n in out and "error" not in out[n]:
                    keep.setdefault(n, copy.deepcopy(out[n]))
            print(f"[perf4] snapshot proof: compared {SNAP['compared']} mismatches {SNAP['mismatches']} "
                  f"fingerprints {SNAP['fingerprints']}", file=sys.stderr, flush=True)
            return out
        miss = [n for n in want if n not in keep]
        _t1 = time.perf_counter()
        fresh = s0(inner, skip=[n for n in names if n not in miss], track=False) if miss else {}
        _t2 = time.perf_counter()
        SNAP["fp_s"] = round(SNAP.get("fp_s", 0.0) + (_t1 - _t0), 3)
        SNAP["fresh_s"] = round(SNAP.get("fresh_s", 0.0) + (_t2 - _t1), 3)
        if os.environ.get("HOST2_SNAP_LOG") == "1":
            print(f"[perf5] snapshot: fingerprint {_t1 - _t0:.3f} s, {len(miss)} fresh entries {_t2 - _t1:.3f} s, "
                  f"where filter {WHEREF['kept_targets']}/{WHEREF['targets']} targets, candidates {WHEREF.get('cand_s', 0.0):.2f} s, "
                  f"walk {WHEREF.get('walk_s', 0.0):.2f} s (totals)", file=sys.stderr, flush=True)
        out = {}
        for n in want:
            if n in keep:
                out[n] = copy.deepcopy(keep[n])
                SNAP["kept"] += 1
            else:
                e = fresh.get(n)
                if e is None:
                    continue
                out[n] = e
                SNAP["fresh"] += 1
                if "error" not in e:
                    keep[n] = copy.deepcopy(e)
        SNAP["entries"] += len(out)
        if track and CH.sync_part() is not None:          # the lab's snapshot's own tail, unchanged
            try:
                CH.CollatTracker.start(inner, [n for n in out if "error" not in out[n]], skip)
            except Exception as exc:  # noqa: BLE001
                inner.__dict__["_sync_collat"] = None
                inner.__dict__["_sync_collat_error"] = f"{type(exc).__name__}: {exc}"[:200]
        return out

    snapshot._h4 = True
    snapshot._h4_orig = s0
    CH.snapshot = snapshot
    SNAP["on"] = True
    return {"snap_reuse": "shadow" if shadow else "on"}


def uninstall_snapshot_memo() -> None:
    SNAP["on"] = False


# ------------------------------------------------------------------------------------------------------------ where(): far targets left out
# (setting where_filter).  executor.where(obj) walks every candidate target of the container (about 1000: every pad,
# slot, storage and world place position) and keeps the nearest one within its tolerance; when none is, the nearest one on the same
# level within 0.30 m.  A target whose level differs by 0.025 m or more, or whose distance is at or over max(0.30 m, its tolerance)
# can be neither: it is left out of the list the lab's own where() walks (same order, same arithmetic for the rest - math.dist, as
# the lab).  Only for an upright container (tilt under 15 deg; a lying one uses the support-offset measure: the lab's walk as is)
# and one not held.  Proof mode: the lab's where() on the full list too, every answer compared.
WHEREF = {"calls": 0, "filtered": 0, "targets": 0, "kept_targets": 0, "lab": 0, "compared": 0, "mismatches": 0, "on": False}
R4["where_filter"] = WHEREF


def _tol_bound(t):
    g = getattr(t, "grasp", None) or {}
    st = g.get("seat_tol_m") if isinstance(g, dict) else None
    b = 0.30
    if getattr(t, "item_rot_w", None) is not None and st:
        b = max(b, float(st) * 2.0)
    return max(b, 0.075)


def install_where_filter() -> dict:
    import math

    ex_mod = next((m for k, m in list(sys.modules.items()) if k.endswith("chemlab_embodied.executor") and m is not None), None)
    cls = None
    for v in (vars(ex_mod).values() if ex_mod is not None else ()):
        if isinstance(v, type) and "where" in vars(v) and "_candidate_targets" in vars(v):
            cls = v
            break
    if cls is None:
        return {"where_filter": "no executor.where in this build"}
    w0 = vars(cls)["where"]
    if getattr(w0, "_h5", False):
        WHEREF["on"] = True
        return {"where_filter": "already"}
    shadow = _shadow() or os.environ.get("HOST2_WHERE_SHADOW") == "1"
    X = getattr(ex_mod, "X", None)

    def where(self, obj):
        if not WHEREF["on"]:
            return w0(self, obj)
        WHEREF["calls"] += 1
        try:
            if self.held(obj):
                WHEREF["lab"] += 1
                return w0(self, obj)
            p, q = self.pose(obj)
            pw = (float(p[0]), float(p[1]), float(p[2]))
            spec = X.asset_spec(self.scene.assets[obj]) if obj in self.scene.assets else {"base_offset_m": 0.0}
            base_z = pw[2] - spec.get("base_offset_m", 0.0)
            if self.tilt_deg(q) >= 15.0:
                WHEREF["lab"] += 1
                return w0(self, obj)
            _c0 = time.perf_counter()
            full = self._candidate_targets(obj)
            WHEREF["cand_s"] = WHEREF.get("cand_s", 0.0) + (time.perf_counter() - _c0)
            keep = []
            for t in full:
                rw = t.rest_w
                if abs(base_z - rw[2]) < 0.025 and math.dist(pw[:2], rw[:2]) < _tol_bound(t):
                    keep.append(t)
        except Exception as exc:  # noqa: BLE001 - anything unexpected: the lab's where()
            _note(f"where filter: {type(exc).__name__}: {exc}")
            return w0(self, obj)
        WHEREF["filtered"] += 1
        WHEREF["targets"] += len(full)
        WHEREF["kept_targets"] += len(keep)
        d = self.__dict__
        d["_candidate_targets"] = lambda o, _k=keep, _o=obj: list(_k) if o == _o else cls._candidate_targets(self, o)
        _w0 = time.perf_counter()
        try:
            r = w0(self, obj)
        finally:
            d.pop("_candidate_targets", None)
        WHEREF["walk_s"] = WHEREF.get("walk_s", 0.0) + (time.perf_counter() - _w0)
        if shadow:
            r0 = w0(self, obj)
            WHEREF["compared"] += 1
            if r0 != r:
                WHEREF["mismatches"] += 1
                if R4.get("first_mismatch") is None:
                    R4["first_mismatch"] = {"where": obj, "filtered": repr(r)[:300], "lab": repr(r0)[:300]}
                return r0
            if WHEREF["compared"] % 50 == 0:
                print(f"[perf5] where proof: compared {WHEREF['compared']} mismatches {WHEREF['mismatches']}; candidate lists compared "
                      f"{CANDS['compared']} mismatches {CANDS['mismatches']} (static kept {CANDS['static_kept']} built "
                      f"{CANDS['static_built']}, poses kept {CANDS['poses_kept']} read {CANDS['poses_read']})", file=sys.stderr, flush=True)
        return r

    where._h5, where._h5_orig = True, w0
    where.__doc__ = w0.__doc__
    cls.where = where
    WHEREF["on"] = True
    return {"where_filter": "shadow" if shadow else "on"}


def uninstall_where_filter():
    WHEREF["on"] = False


# ------------------------------------------------------------------------------------------------------------ where(): the candidate list
# (setting where_filter, same switch).  executor._candidate_targets(obj) builds, for every container at every snapshot, the list
# where() walks: every pad / clamp position of every layout and every instrument slot (scene.target for each: the lab's own cache,
# one key string each), the start target, the 'on <carrier>' targets (a walk over every other container - held?, pose, distance),
# the cap pads, the family's holder seats and the world places (the lab caches those).  Here the same list in the same order:
#   - the layout + instrument part is kept per (scene, container id) while the scene's target cache is the same dict of the same
#     size (scene.target answers from it, and an entry is never replaced: the same objects come back);
#   - the carrier walk reads every container's pose once per physics state (the poses the lab's walk reads, the same call), not once
#     per container asked about; the test, its order and everything after it are the lab's lines;
#   - the rest is the lab's calls.
# Proof mode (HOST2_FAST_SHADOW=1 or HOST2_WHERE_SHADOW=1): the lab's _candidate_targets too, the two lists compared target by target
# (Target is a dataclass: every field, plus its world location; the cap pads are new Target objects at every call, in the lab too).
CANDS = {"calls": 0, "static_kept": 0, "static_built": 0, "poses_read": 0, "poses_kept": 0, "compared": 0, "mismatches": 0, "on": False}
R4["candidates"] = CANDS


def install_candidates() -> dict:
    import math

    ex_mod = next((m for k, m in list(sys.modules.items()) if k.endswith("chemlab_embodied.executor") and m is not None), None)
    cls = None
    for v in (vars(ex_mod).values() if ex_mod is not None else ()):
        if isinstance(v, type) and "where" in vars(v) and "_candidate_targets" in vars(v) and "_on_carrier_targets" in vars(v):
            cls = v
            break
    if cls is None:
        return {"candidates": "no executor._candidate_targets in this build"}
    c_outer = vars(cls)["_candidate_targets"]
    cell = None
    c0 = c_outer
    if getattr(c_outer, "_phys1214_sync", False):            # the sync part's wrapper (seat order, live seats) around the lab's own:
        fv = dict(zip(c_outer.__code__.co_freevars, c_outer.__closure__ or ()))
        cell = fv.get("f")                                   # this replaces the lab's own list inside it; the wrapper stays
        if cell is None:
            return {"candidates": "sync wrapper without its inner function: not installed"}
        c0 = cell.cell_contents
    if getattr(c0, "_h5", False):
        CANDS["on"] = True
        return {"candidates": "already"}
    pkg = ex_mod.__name__.rsplit(".", 1)[0]
    shadow = _shadow() or os.environ.get("HOST2_WHERE_SHADOW") == "1"

    # 12-22 (rooms): a place can ride on a part of an instrument that moves (the ports under the NanoAssemblr's turning block, an Autosorb port that sinks 20 mm when its
    # cell leaves).  The kept list had it where it was when the list was made, and an item standing in it read as "off its hang point"; it is asked again once the part has moved.
    def part(self, iid, ln):
        k = (CLOCK["steps"], CLOCK["writes"]) if CLOCK["on"] else None
        m = self.__dict__.setdefault("_h5_parts", {})
        e = m.get((iid, ln))
        if k is None or e is None or e[0] != k:
            r = self._occ._delta(iid, ln)
            e = m[(iid, ln)] = (k, None if r is None else tuple(round(float(c), 4) for v in (*r[0], r[1]) for c in v))
        return e[1]

    def ridden(self, sc, cid, e):
        if e[2]:
            now = [part(self, *pl) for pl in e[3]]
            if now != e[4]:
                for i, loc in e[2]:
                    t = sc.target(dict(loc), cid)
                    if t is not None:
                        e[1][i] = t
                e[4] = now
        return e[1]

    def static(self, sc, cid):
        cache = getattr(sc, "_target_cache", None)
        d = self.__dict__.setdefault("_h5_static", {})
        k0 = (id(sc), id(cache), -1 if cache is None else len(cache), id(self.world), len(sc.lays), len(getattr(sc, "instruments", ()) or ()))
        e = d.get(cid)
        if cache is not None and e is not None and e[0] == k0:
            CANDS["static_kept"] += 1
            return ridden(self, sc, cid, e)
        out, occ, rides, parts = [], getattr(self, "_occ", None), [], []
        for lay in sc.lays.values():                         # the lab's lines (_candidate_targets, first two blocks)
            for k, it in lay.items.items():
                if it.kind in ("pad", "clamp"):
                    place, pos = k.split(":")
                    t = sc.target({"place": place, "position": pos}, cid)
                    if t is not None:
                        out.append(t)
        if self.world is not None:
            for iid in sc.instruments:
                br = self.world.bridges.get(iid)
                for s in (getattr(br, "slots", {}) or {}):
                    t = sc.target({"instrument": iid, "slot": s}, cid)
                    if t is not None:
                        pl = occ._target_link(t) if occ is not None else (None, None)
                        if pl[0] is not None:
                            rides.append((len(out), {"instrument": iid, "slot": s}))
                            if tuple(pl) not in parts:
                                parts.append(tuple(pl))
                        out.append(t)
        CANDS["static_built"] += 1
        if cache is not None:
            k1 = (id(sc), id(cache), len(cache), id(self.world), len(sc.lays), len(getattr(sc, "instruments", ()) or ()))
            d[cid] = [k1, out, rides, parts, [part(self, *pl) for pl in parts]]
        return out

    def poses(self, sc):
        k = (CLOCK["steps"], CLOCK["writes"], id(sc)) if CLOCK["on"] else None
        e = self.__dict__.get("_h5_poses")
        if k is not None and e is not None and e[0] == k:
            CANDS["poses_kept"] += 1
            return e[1]
        P = {}
        for _ocid, oname in sc.containers.items():
            try:
                op, _ = self.pose(oname)
                P[oname] = (float(op[0]), float(op[1]), float(op[2]))
            except Exception:  # noqa: BLE001 - asked again by the lab's own line below
                P[oname] = None
        CANDS["poses_read"] += 1
        if k is not None:
            self.__dict__["_h5_poses"] = (k, P)
        return P

    def carriers(self, obj, cid):
        """executor._on_carrier_targets, its lines; the pose of each other container from poses() (the same call's floats)."""
        sc = self.scene
        if self.__dict__.get("_on_guard") or cid is None:
            return []
        p, _ = self.pose(obj)
        P = poses(self, sc)
        out = []
        self._on_guard = True
        try:
            for ocid, oname in sc.containers.items():
                if ocid == cid or oname == obj:
                    continue
                op = P.get(oname)
                if op is not None and (math.dist((float(p[0]), float(p[1])), (op[0], op[1])) > 0.08 or op[2] >= float(p[2])):
                    continue                                 # the lab's distance test fails for it (held or not: it is skipped)
                if self.held(oname):
                    continue
                op_, _ = self.pose(oname)
                if math.dist((float(p[0]), float(p[1])), (float(op_[0]), float(op_[1]))) > 0.08 or float(op_[2]) >= float(p[2]):
                    continue
                cloc = self.where(oname)[0]
                if not cloc or cloc.get("robot"):
                    continue
                locs = sc.current_locs
                had, keep = ocid in locs, locs.get(ocid)
                locs[ocid] = dict(cloc)
                try:
                    t = sc.target({"on": ocid}, cid)
                finally:
                    if had:
                        locs[ocid] = keep
                    else:
                        locs.pop(ocid, None)
                if t is not None:
                    out.append(t)
        finally:
            self._on_guard = False
        return out

    def cands(self, obj):
        if not CANDS["on"] or "_on_carrier_targets" in self.__dict__ or type(self)._on_carrier_targets is not vars(cls)["_on_carrier_targets"]:
            return c0(self, obj)
        CANDS["calls"] += 1
        try:
            sc = self.scene
            cid = sc.cid_of.get(obj)
            out = list(static(self, sc, cid))
            st = sc.start_targets.get(cid)
            if st is not None:
                out.append(st)
            if getattr(ex_mod, "WHERE_ON_NOW", False):
                out += carriers(self, obj, cid)
            for lay in sc.lays.values():
                out.append(sc.cap_pad(lay.station))
            out += list(sc.extra_candidates(cid) if hasattr(sc, "extra_candidates") else [])
            _WP = sys.modules.get(pkg + ".where_places")
            if _WP is None:
                import importlib

                _WP = importlib.import_module(pkg + ".where_places")
            out += _WP.world_place_targets(self, cid)
        except Exception as exc:  # noqa: BLE001
            _note(f"candidates: {type(exc).__name__}: {exc}")
            return c0(self, obj)
        if shadow:
            lab = c0(self, obj)
            CANDS["compared"] += 1
            if lab != out or [getattr(t, "world_loc", None) for t in lab] != [getattr(t, "world_loc", None) for t in out]:
                CANDS["mismatches"] += 1
                if R4.get("first_mismatch") is None:
                    R4["first_mismatch"] = {"candidates": obj, "lab_n": len(lab), "ours_n": len(out)}
                return lab
        return out

    cands._h5, cands._h5_orig = True, c0
    cands.__doc__ = c0.__doc__
    if cell is not None:
        cell.cell_contents = cands
    else:
        cls._candidate_targets = cands
    CANDS["on"] = True
    return {"candidates": "shadow" if shadow else "on"}


def uninstall_candidates():
    CANDS["on"] = False
