"""fixed costs of the lab-task path.  Speed only: every value the lab reads out is the one the code before gave;
nothing of a build file, a rule, a threshold, a placement or the physics changes.  Settings (read in rua/host2/fastpaths.py, SPEED.md):

snap_delta (HOST2_SNAP_DELTA, default 0) - the verb's container snapshot (rua/isaac/checks.snapshot: where() + pose + tilt of every
container; the collateral baseline at a verb's start and again in its read-out after the 0.5 s settle) gives a container's entry again
when nothing its where() reads can have changed since that entry was worked out:
  - the scene-wide inputs are the same bits: every hold flag and held() of every container, every slot rule's tables, the container list, the lab's target cache (same dict, same size), the text world's
    container locations and places, the scene's current locations and pins (G below);
  - the container's own pose is the same bits;
  - no container whose pose changed was, before or after, within CARRIER_NEAR_M (0.12 m; the lab's carrier test is 0.08 m) of it
    horizontally - where() of a container reads other containers only through that test (executor._on_carrier_targets, one level deep).
The comparison is made against the previous snapshot call (whatever its kind), and an entry that is not valid any more is dropped, so a
kept entry is always the lab's answer at the last call by induction.  Anything unexpected: the lab's snapshot.
Proof mode (HOST2_SNAP_SHADOW=1 or HOST2_FAST_SHADOW=1): the lab's snapshot runs every time; every entry this path would have kept is
compared with the lab's (report()['snap_delta']: compared / mismatches).
"""
from __future__ import annotations

import os
import sys
import time

CARRIER_NEAR_M = 0.12

P6 = {"snap_delta": {"calls": 0, "asked": 0, "kept": 0, "fresh": 0, "g_changed": 0, "pose_changed": 0, "near_dropped": 0,
                     "compared": 0, "mismatches": 0, "fallback": 0, "key_s": 0.0, "fresh_s": 0.0, "on": False},
      "notes": [], "first_mismatch": None}


def _note(s):
    if len(P6["notes"]) < 40:
        P6["notes"].append(str(s)[:300])


def report() -> dict:
    return {k: (dict(v) if isinstance(v, dict) else (list(v) if isinstance(v, list) else v)) for k, v in P6.items()}


def _shadow() -> bool:
    return os.environ.get("HOST2_FAST_SHADOW") == "1" or os.environ.get("HOST2_SNAP_SHADOW") == "1"


def _np(a):
    import numpy as np

    if hasattr(a, "torch"):
        a = a.torch
    if hasattr(a, "detach"):
        a = a.detach().cpu().numpy()
    elif hasattr(a, "numpy"):
        a = a.numpy()
    return np.ascontiguousarray(np.asarray(a))


# ------------------------------------------------------------------------------------------------------------ snapshot: per container
def _global_key(inner, names, conts):
    """The scene-wide inputs of where() (see the module text), as one digest."""
    import hashlib

    env = inner.env
    sc = env.scene
    h = hashlib.blake2b(digest_size=20)
    h.update(repr((id(inner), id(sc), tuple(names), tuple(conts))).encode())
    # (no articulation state: where() reads an instrument / holder only through targets the lab resolved once and keeps in its target
    # cache - its size is below - and through the slot tables; the instruments' drives move their joints by float noise at every step)
    from . import scene as _SC

    for s in _SC.semantics_of(env, "SlotAttach"):
        for f in ("attached", "occupant", "_blocked", "slot_offset", "slot_locked"):
            v = getattr(s, f, None)
            if v is not None:
                h.update(_np(v).tobytes())
    for g in _SC.semantics_of(env, "GraspAttach"):
        v = getattr(g, "held", None)
        if v is not None:
            h.update(_np(v).tobytes())
    held = []
    for n in sorted(set(names) | set(conts)):
        try:
            held.append(bool(inner.held(n)))
        except Exception as exc:  # noqa: BLE001
            held.append(repr(type(exc)))
    h.update(repr(held).encode())
    scn = inner.scene
    cache = getattr(scn, "_target_cache", None)
    h.update(repr((id(cache), -1 if cache is None else len(cache))).encode())
    w = getattr(inner, "world", None)
    if w is not None:
        cs = getattr(w, "containers", None) or {}
        h.update(repr((id(w), len(getattr(w, "places", None) or ()),
                       sorted((str(k), repr(getattr(v, "location", None))) for k, v in cs.items()))).encode())
    h.update(repr(sorted((str(k), repr(v)) for k, v in (getattr(scn, "current_locs", None) or {}).items())).encode())
    h.update(repr(sorted((str(k), repr(v)) for k, v in (getattr(scn, "needle_box_pins", None) or {}).items())).encode())
    h.update(repr(inner.__dict__.get("_on_guard")).encode())
    return h.digest()


def _poses(inner, names):
    """{name: (bytes key, (x, y))} of the root pose the lab's pose() reads (same call)."""
    out = {}
    for n in names:
        p, q = inner.pose(n)
        pa, qa = _np(p), _np(q)
        out[n] = (pa.tobytes() + qa.tobytes(), (float(pa[0]), float(pa[1])))
    return out


def install_snapshot_delta() -> dict:
    """CH.snapshot -> the lab's snapshot with per-container reuse.  Installed under the whole-scene memo (that one wraps this);
    idempotent."""
    from rua.isaac import checks as CH

    S = P6["snap_delta"]
    cur = CH.snapshot
    f = cur
    while f is not None and not getattr(f, "_p6", False):
        f = getattr(f, "_h4_orig", None)
    if f is not None:
        S["on"] = True
        return {"snap_delta": "already"}
    if getattr(cur, "_h4", False):
        return {"snap_delta": "not installed (the perf4 memo is installed first: restart the host with both set)"}
    s0 = cur
    shadow = _shadow()

    def snapshot(inner, skip=(), track=True):
        if not S["on"]:
            return s0(inner, skip=skip, track=track)
        S["calls"] += 1
        names = [n for n in list(getattr(inner, "handled", []) or [])]
        want = [n for n in names if n not in skip]
        S["asked"] += len(want)
        _t0 = time.perf_counter()
        try:
            sc = inner.scene
            conts = [str(v) for v in (getattr(sc, "containers", None) or {}).values()]
            allnames = list(dict.fromkeys(names + conts))
            g = _global_key(inner, names, conts)
            P = _poses(inner, allnames)
        except Exception as exc:  # noqa: BLE001 - no key: the lab's snapshot, the memo dropped
            _note(f"snap_delta key: {type(exc).__name__}: {exc}")
            S["fallback"] += 1
            inner.__dict__.pop("_p6_snap", None)
            return s0(inner, skip=skip, track=track)
        m = inner.__dict__.get("_p6_snap")
        keep = {}
        if m is not None and m["g"] == g:
            changed = [n for n in allnames if m["P"].get(n) is None or m["P"][n][0] != P[n][0]]
            near = [P[c][1] for c in changed] + [m["P"][c][1] for c in changed if m["P"].get(c) is not None]
            for n, e in m["ent"].items():
                pn = P.get(n)
                if pn is None or (m["P"].get(n) or (None,))[0] != pn[0]:
                    S["pose_changed"] += 1
                    continue
                x, y = pn[1]
                if any((x - a) * (x - a) + (y - b) * (y - b) <= CARRIER_NEAR_M * CARRIER_NEAR_M for a, b in near):
                    S["near_dropped"] += 1
                    continue
                keep[n] = e
        elif m is not None:
            S["g_changed"] += 1
        _t1 = time.perf_counter()
        S["key_s"] = round(S["key_s"] + (_t1 - _t0), 3)
        import copy

        if shadow:
            out = s0(inner, skip=skip, track=track)
            for n in want:
                if n in keep and n in out and "error" not in out[n]:
                    S["compared"] += 1
                    if keep[n] != out[n]:
                        S["mismatches"] += 1
                        if P6["first_mismatch"] is None:
                            P6["first_mismatch"] = {"snapshot": n, "kept": keep[n], "lab": out[n]}
            ent = dict(keep)
            for n, e in out.items():
                if "error" not in e:
                    ent[n] = copy.deepcopy(e)
                else:
                    ent.pop(n, None)
            inner.__dict__["_p6_snap"] = {"g": g, "P": P, "ent": ent}
            if S["calls"] % 10 == 0:
                print(f"[perf6] snap_delta proof: compared {S['compared']} mismatches {S['mismatches']}", file=sys.stderr, flush=True)
            return out
        miss = [n for n in want if n not in keep]
        fresh = s0(inner, skip=[n for n in names if n not in miss], track=False) if miss else {}
        S["fresh_s"] = round(S["fresh_s"] + (time.perf_counter() - _t1), 3)
        out = {}
        for n in want:
            if n in keep:
                out[n] = copy.deepcopy(keep[n])
                S["kept"] += 1
            elif n in fresh:
                out[n] = fresh[n]
                S["fresh"] += 1
        ent = dict(keep)
        for n, e in fresh.items():
            if "error" not in e:
                ent[n] = copy.deepcopy(e)
            else:
                ent.pop(n, None)
        inner.__dict__["_p6_snap"] = {"g": g, "P": P, "ent": ent}
        if track and CH.sync_part() is not None:          # the lab's snapshot's own tail, unchanged
            try:
                CH.CollatTracker.start(inner, [n for n in out if "error" not in out[n]], skip)
            except Exception as exc:  # noqa: BLE001
                inner.__dict__["_sync_collat"] = None
                inner.__dict__["_sync_collat_error"] = f"{type(exc).__name__}: {exc}"[:200]
        return out

    snapshot._p6 = True
    snapshot._h4_orig = s0                 # (the chain is walked through this name)
    CH.snapshot = snapshot
    S["on"] = True
    return {"snap_delta": "shadow" if shadow else "on"}


def uninstall_snapshot_delta() -> None:
    P6["snap_delta"]["on"] = False


# ------------------------------------------------------------------------------------------------------------ lab-task open: pre-pass
# room_keep (HOST2_ROOM_KEEP, default 0).  A lab-task open builds the room through the host's reset at the CARRIER task's first step
# (rua/host2/room/port.py); that reset first runs embodied_gold.prepass(carrier) - one text run of the carrier's whole gold so the
# gold plug-ins can plan (about 54 s in lab 1).  Its only effects are the plug-ins' module-level run state (every ^_[A-Z_]+$ dict of a
# plug-in with prepass_begin - the same state rua/isaac/step_reset.py's own pre-pass memo keeps for snapshot resets), the build's
# rewrite log (put back by prepass itself) and WT.STATE (cleared by prepass itself), plus its record files under <out>/_prepass.
# Here: the first pre-pass of a carrier task in this host runs for real and the plug-ins' state after it is kept; a later open of the
# same carrier puts that state back instead of running it again (the record files are not written again).  Proof mode
# (HOST2_ROOM_KEEP=shadow or HOST2_FAST_SHADOW=1): the real pre-pass runs every time and the plug-ins' state after it is compared
# with the kept one (report()['room_keep']).
P6["room_keep"] = {"on": False, "installed": None, "hits": 0, "misses": 0, "compared": 0, "mismatches": 0, "saved_s": 0.0,
                   "run_s": [], "first_mismatch_key": None}
_PRE = {"cache": {}, "orig": None}


def _pre_mods():
    eg = sys.modules.get("embodied_gold")
    names = list((getattr(eg, "LOG", None) or {}).get("plugins") or [])
    return [sys.modules[n] for n in names if hasattr(sys.modules.get(n), "prepass_begin")]


def _pre_state(mods) -> dict:
    import copy
    import re

    out = {}
    for m in mods:
        for k, v in vars(m).items():
            if re.fullmatch(r"_[A-Z_]+", k) and isinstance(v, dict):
                out[(m.__name__, k)] = copy.deepcopy(v)
    return out


def install_prepass_memo(mode: str) -> dict:
    """embodied_gold.prepass -> kept per carrier task (see above).  Idempotent; 'off': the build's prepass is called."""
    R = P6["room_keep"]
    R["on"] = mode not in ("0", "off", "")
    eg = sys.modules.get("embodied_gold")
    if eg is None:
        # the build host imports it inside the first reset, after this open is called: the memo is put on when the build imports it
        # (an import watcher; nothing is imported here)
        return {"room_keep": _watch_import(mode)}
    if eg is None or not hasattr(eg, "prepass"):
        return {"room_keep": "embodied_gold not loaded"}
    if _PRE["orig"] is not None:
        return {"room_keep": "already"}
    f = eg.prepass
    shadow = mode == "shadow" or os.environ.get("HOST2_FAST_SHADOW") == "1"

    def prepass(tid, out):
        if not R["on"]:
            return f(tid, out)
        hit = _PRE["cache"].get(tid)
        if hit is not None and not shadow:
            import copy

            ran, state, dt = hit
            for (mn, k), v in state.items():
                d = getattr(sys.modules[mn], k)
                d.clear()
                d.update(copy.deepcopy(v))
            if ran:
                eg.WT.STATE.update(trace=[], requests=[], world=None, start=None)
            R["hits"] += 1
            R["saved_s"] = round(R["saved_s"] + dt, 1)
            return ran
        t0 = time.time()
        ran = f(tid, out)
        dt = time.time() - t0
        R["run_s"].append(round(dt, 1))
        try:
            st = _pre_state(_pre_mods())
        except Exception as exc:  # noqa: BLE001 - not copyable: nothing kept for this task
            _note(f"room_keep state: {type(exc).__name__}: {exc}")
            return ran
        if hit is not None:
            R["compared"] += 1
            same = hit[0] == ran and set(hit[1]) == set(st)
            bad = None
            for k in st:
                try:
                    if not same or hit[1].get(k) != st[k]:
                        bad = k
                        break
                except Exception:  # noqa: BLE001 - not comparable: counted as different
                    bad = k
                    break
            if bad is not None or not same:
                R["mismatches"] += 1
                R["first_mismatch_key"] = R["first_mismatch_key"] or repr(bad)
            print(f"[perf6] room_keep proof: {tid}: compared {R['compared']} mismatches {R['mismatches']} ({len(st)} state dicts)",
                  file=sys.stderr, flush=True)
        else:
            _PRE["cache"][tid] = (ran, st, dt)
            R["misses"] += 1
        return ran

    prepass._p6 = True
    _PRE["orig"] = f
    eg.prepass = prepass
    R["installed"] = "shadow" if shadow else "on"
    return {"room_keep": R["installed"]}


# ------------------------------------------------------------------------------------------------------------ slot rule: hand reads
# slot_batch (HOST2_SLOT_BATCH, default 0).  Slot rule, once per env step, for each of the 25 rules (host2 activity.SlotActivity.held):
# the rule's stand-in hand is read twice - its frame sensor (value unused: the read keeps the sensor's lazy update where it was) and
# its gripper joints (closed test: a closed gripper sends the rule to the lab's own _held).  All rules of a scene name the same stand-in
# hand, and between two rules of one pass no physics step and no write to an articulation happens, so the 2nd..25th pair of reads give
# what the first gave.  Here the pair is read once per physics state (physics steps and articulation writes counted; key: the
# sensor and articulation objects, the grip joint ids, the threshold) and the closed answer is given again.  Proof mode
# (HOST2_SLOT_BATCH=shadow or HOST2_FAST_SHADOW=1): the reads are made every time and compared.
P6["slot_batch"] = {"on": False, "shadow": False, "calls": 0, "read": 0, "kept": 0, "compared": 0, "mismatches": 0, "art_hooks": 0}
_HC = {"memo": {}, "art_w": 0}


def _hook_art_writes(env) -> int:
    n = 0
    for cls in {type(a) for a in env.scene.articulations.values()}:
        for name in dir(cls):
            if not (name.startswith("write_") and "_to_sim" in name) or name == "write_data_to_sim":
                continue                     # (write_data_to_sim sends drive targets / efforts: no joint state, no pose)
            f0 = getattr(cls, name, None)
            if not callable(f0) or getattr(f0, "_p6", False):
                continue

            def w(self, *a, _f0=f0, **k):
                _HC["art_w"] += 1
                try:
                    return _f0(self, *a, **k)
                finally:
                    _HC["art_w"] += 1

            w._p6 = True
            setattr(cls, name, w)
            n += 1
    return n


def install_slot_batch(env, mode: str) -> dict:
    from . import fastpaths_rules as F4

    B = P6["slot_batch"]
    if mode in ("0", "off", ""):
        B["on"] = False
        return {"slot_batch": "off"}
    if not F4.CLOCK["on"]:
        B["on"] = False
        return {"slot_batch": "no physics step clock (HOST2_RULE_BATCH off): not installed"}
    B["art_hooks"] += _hook_art_writes(env)
    _HC["memo"].clear()
    B["shadow"] = mode == "shadow" or os.environ.get("HOST2_FAST_SHADOW") == "1"
    B["on"] = True
    return {"slot_batch": "shadow" if B["shadow"] else "on"}


def hand_closed(sa, A) -> bool:
    """activity.SlotActivity.held's two stand-in hand reads -> closed (bool), once per physics state."""
    import torch

    from . import fastpaths_rules as F4

    B = P6["slot_batch"]
    B["calls"] += 1
    gi = sa._grip_ids
    gk = tuple(int(x) for x in (gi.tolist() if hasattr(gi, "tolist") else gi))
    key = (id(sa._ee), id(sa._robot), gk, float(sa.cfg.gripper_closed_m))
    clk = (F4.CLOCK["steps"], _HC["art_w"]) if F4.CLOCK["on"] else None
    e = _HC["memo"].get(key)
    if clk is not None and e is not None and e[0] == clk and e[2] is sa._ee and e[3] is sa._robot and not B["shadow"]:
        B["kept"] += 1
        return e[1]
    t = A._t
    t(sa._ee.data.target_pos_w)[:, 0, :].to(torch.float32)
    jp = t(sa._robot.data.joint_pos)[:, sa._grip_ids].to(torch.float32).sum(dim=-1)
    closed = bool((jp < sa.cfg.gripper_closed_m).any())
    B["read"] += 1
    if B["shadow"] and clk is not None and e is not None and e[0] == clk:
        B["compared"] += 1
        if e[1] != closed:
            B["mismatches"] += 1
    if clk is not None:
        _HC["memo"][key] = (clk, closed, sa._ee, sa._robot)
    return closed


class _Watch:
    """sys.meta_path entry: when the build imports embodied_gold, the module is loaded by its own finder and loader as before, and
    install_prepass_memo runs right after the module's code (before anything can call prepass).  Removes itself."""

    def __init__(self, mode):
        self.mode = mode

    def find_spec(self, name, path=None, target=None):
        if name != "embodied_gold":
            return None
        import importlib.util

        sys.meta_path[:] = [f for f in sys.meta_path if f is not self]
        spec = importlib.util.find_spec(name)
        if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
            return spec
        ld, mode = spec.loader, self.mode

        class _L:
            def create_module(self, sp):
                return ld.create_module(sp) if hasattr(ld, "create_module") else None

            def exec_module(self, module):
                ld.exec_module(module)
                sys.modules[name] = module
                try:
                    P6["room_keep"]["watch"] = install_prepass_memo(mode).get("room_keep")
                except Exception as exc:  # noqa: BLE001 - the build's pre-pass stays
                    _note(f"room_keep watch: {type(exc).__name__}: {exc}")

        spec.loader = _L()
        return spec


def _watch_import(mode) -> str:
    if any(isinstance(f, _Watch) for f in sys.meta_path):
        return "waiting for the build's import of embodied_gold"
    sys.meta_path.insert(0, _Watch(mode))
    return "waiting for the build's import of embodied_gold"
