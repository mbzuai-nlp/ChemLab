"""Scene write, every physics step: the lab's cap thread-joint / cap-hold bookkeeping only for caps it can change (12-21, setting
cap_write, HOST2_CAP_WRITE; off 0, proof mode 'shadow').  Host only; nothing of a build file, a rule, a threshold or the physics
changes.

What it replaces.  Before every physics step the lab's write wrapper (chemlab_embodied/clamps.py install_cap_substep_writes)
walks every jointed cap three times: the thread stop, 'the thread joint follows the cap's on', 'the hold (limit lock or drive)
follows on / held / container in hand / container pinned'.  Each walk compares what it works out with what it stored last time
(its jstate / hstate) and calls the simulator only on a difference.  For a cap that is on, not held, with nothing changed, all
three do nothing - but working that out costs ~50 us per cap in small tensor calls: 98 caps = ~5 ms per physics step (measured in
the room, 12-21: 19 % of a walking step).

What is done instead.  Before the lab's wrapper runs, each cap is asked the same questions on the same objects (NumPy views of the
same tensors, the lab's own _container_held and pinned, its own jstate / hstate): 'on in every env, held in none, the stored joint
state is on / not engaged / anchor 0, the stored hold is what it would be now'.  Caps for which all of that holds are left out of
the list the lab's three walks go through, for this one call; every other cap goes through the lab's code as before, in the same
order.  The cap rest part (_CAPREST.sync) still gets the whole list.

Caps that are off (setting cap_far, HOST2_CAP_FAR; 0 = they always go through the lab's walks).  Measured in the sensitiser's room with 7 caps lying on their pads: the
walks for these 7 took 45 % of a physics step, 1.4 ms a cap, and did nothing.  A loose cap (one env) is left out as well when the walks cannot do anything for it: it is farther from its seat
than any point of the zone in which the thread stop and the thread joint act (capture_radial_m beside it, capture_axial_m above it, 5 mm below it) + 1 mm, its thread joint is off and was off in
the last walk, its stored joint state is 'off' and its stored hold is 'none', and it is not a cap of the open verb screwed on so far that the thread may catch it in the hand (cap_thread.py, HOST2_CAP_HOLD).  The only thing not done
then is a note of the fingers' positions (_eb_r2750_fp), which the lab reads only for a cap whose joint was on a step before; such a cap is never left out.

Proof mode (HOST2_CAP_WRITE=shadow): the lab's wrapper runs on the whole list; for every cap this part would have left out, its
jstate / hstate entries must be the same after the call and none of the lab's simulator setters (_set_cap_joint, _set_cap_hold,
_set_cap_joint_anchor, _write_cap_still) may have been called for it (report(): compared / mismatches).

Valid for the lab build whose clamps.py it relies on (_KNOWN); another build, loose caps or slot writes in the wrapper: off.
"""
from __future__ import annotations

import hashlib
import math
import sys

STATS = dict(writes=0, caps_seen=0, caps_left_out=0, far_left_out=0, all_left_out=0, fallbacks=0, compared=0, mismatches=0)
NOTES = []
_KNOWN = "2639231cc8eeded5b8610eebce43c6665a956dcb5eb8b1e5fcc9c43c0113b87c"
_SETTERS = ("_set_cap_joint", "_set_cap_hold", "_set_cap_joint_anchor", "_write_cap_still")
_SH = {"quiet": None}
_FAR_M = 0.001                                               # beyond the lab's zone, for the rounding of the two ways to work the distance out


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def report() -> dict:
    return dict(STATS, notes=list(NOTES))


def _note(s):
    if len(NOTES) < 12 and str(s)[:200] not in NOTES:
        NOTES.append(str(s)[:200])


def mode() -> str:
    from .fastpaths import setting

    v = setting("cap_write")
    return "off" if v == "0" else ("shadow" if v == "shadow" else "on")


def _locate(top, filename_end, name="write_data_to_sim", depth=14):
    """The wrapper of the chain under top whose code lives in a file ending with filename_end, and what holds it: a closure cell of
    the wrapper above it, or None when it is top itself."""
    seen, todo = set(), [(top, None, 0)]
    while todo:
        f, cell, d = todo.pop(0)
        f = getattr(f, "__func__", f)
        code = getattr(f, "__code__", None)
        if code is None or id(f) in seen or d > depth:
            continue
        seen.add(id(f))
        if code.co_filename.endswith(filename_end) and code.co_name == name:
            return f, cell
        for c in (f.__closure__ or ()):
            try:
                v = c.cell_contents
            except ValueError:
                continue
            if callable(v):
                todo.append((v, c, d + 1))
    return None, None


def install(env) -> dict:
    """Called by fastpaths.install when a body takes a scene over; idempotent per scene."""
    from . import fastpaths as FP

    m = mode()
    if m == "off":
        return {"cap_write": "off"}
    sc = env.scene
    f, cell = _locate(sc.write_data_to_sim, "chemlab_embodied/clamps.py")
    if f is None:
        return {"cap_write": "no cap substep part in this scene"}
    if getattr(sc, "_h2_cap_write", None) is f:
        return {"cap_write": "already"}
    try:
        with open(f.__code__.co_filename, "rb") as fh:
            if hashlib.sha256(fh.read()).hexdigest() != _KNOWN:
                return {"cap_write": "another lab build: off"}
    except OSError:
        return {"cap_write": "the lab's clamps.py cannot be read: off"}
    cells, G = FP._cells(f), f.__globals__
    if any(k not in cells for k in ("jcaps", "jstate", "hstate", "pinned", "caps", "slots")) or any(k not in G for k in (
            "CAP_REST_LOCK", "CAP_LOCK_NOT_IN_HAND", "CAP_LOCK_NOT_PINNED", "_container_held") + _SETTERS):
        return {"cap_write": "the lab's write wrapper is not the known one: off"}
    full = cells["jcaps"].cell_contents
    if not isinstance(full, list) or not full or cells["caps"].cell_contents or cells["slots"].cell_contents:
        return {"cap_write": "no jointed caps, or loose caps / slot writes in the wrapper: off"}
    W = _Writer(f, cells, G, m == "shadow")
    cr = G.get("_CAPREST")
    if cr is not None and not getattr(cr.sync, "_cap_write", False):
        s0 = cr.sync

        def sync(jcaps, CLm, hstate, _s0=s0):                # the cap rest part: the whole list, as before
            given = _GIVEN.get(id(jcaps))
            return _s0(given if given is not None else jcaps, CLm, hstate)

        sync._cap_write = True
        if getattr(s0, "_h3", False):
            sync._h3 = True                                  # (fastpaths_rest.install_caprest_memo's 'already' mark)
        cr.sync = sync
    if m == "shadow":
        for nm in _SETTERS:
            g0 = G[nm]
            if getattr(g0, "_cap_write", False):
                continue

            def spy(sem, *a, _g0=g0, _nm=nm, **kw):
                q = _SH["quiet"]
                if q is not None and id(sem) in q:
                    STATS["mismatches"] += 1
                    _note(f"{_nm} called for a cap that would have been left out: {getattr(getattr(sem, 'cfg', None), 'cap', '?')}")
                return _g0(sem, *a, **kw)

            spy._cap_write = True
            G[nm] = spy

    def write_data_to_sim():                                 # (f stays in this closure: the host's chain searches follow it)
        return W.write(f)

    write_data_to_sim._cap_write = True
    if cell is None:
        sc.write_data_to_sim = write_data_to_sim
    else:
        cell.cell_contents = write_data_to_sim
    sc._h2_cap_write = f
    return {"cap_write": m, "caps": len(full)}


_GIVEN = {}                                                  # id(the shortened list in the lab's wrapper now) -> its whole list


class _Writer:
    def __init__(self, f, cells, G, shadow):
        self.f, self.cells, self.G, self.shadow = f, cells, G, shadow
        self.rec = {}
        self.dead = False
        from .fastpaths import setting

        self.far = setting("cap_far") == "1" and bool(G.get("CAP_THREAD_HANDOVER")) and bool(G.get("CAP_THREAD_KEEP"))
        self.zone = {}                                       # id(sem) -> (square of the distance from which nothing acts, the seat in the container's frame)

    def _view(self, r, k, t):
        e = r[k]
        if e is None or e[0] is not t:
            e = r[k] = (t, t.numpy().reshape(-1))            # shared memory: it follows every in-place change
        return e[1]

    def _quiet(self, sem, js, hs, pinned) -> bool:
        """True: the lab's three walks would do nothing for this cap now (module doc)."""
        G = self.G
        on = getattr(sem, "on", None)
        if on is None:
            return True                                      # the lab's walks skip it (and its thread stop returns at once)
        sid = id(sem)
        r = self.rec.get(sid)
        if r is None:
            nm = str(sem.cfg.cap)
            r = self.rec[sid] = [None, None, None, nm[:-4] if nm.endswith("_cap") else None]
        onv = self._view(r, 0, on)
        if not (onv[0] if onv.size == 1 else onv.all()):
            return self.far and onv.size == 1 and self._loose(sem, sid, js, hs)
        gh = getattr(sem, "held", None)
        if gh is not None and gh.shape == on.shape:
            held = self._view(r, 1, gh)
            if (held[0] if held.size == 1 else held.any()):
                return False
        lock = G["CAP_REST_LOCK"]
        chv = None
        if lock and G["CAP_LOCK_NOT_IN_HAND"]:
            ch = G["_container_held"](sem)
            if ch is not None:
                chv = self._view(r, 2, ch)
        ask = lock and G["CAP_LOCK_NOT_PINNED"] and pinned is not None and r[3] is not None
        for i in range(onv.size):
            v = True
            if chv is not None and chv[i]:
                v = "drive"
            elif ask and bool(pinned(r[3], i)):
                v = "drive"
            if hs.get((sid, i)) != v or js.get((sid, i)) is not True or js.get((sid, i, "e")) is not False \
                    or js.get((sid, i, "z"), 0.0) != 0.0:
                return False
        return True

    def _loose(self, sem, sid, js, hs) -> bool:
        """True: the cap is off, and the lab's three walks would do nothing for it now (module doc, 'Caps that are off')."""
        if js.get((sid, 0)) is not False or js.get((sid, 0, "e")) is not False or hs.get((sid, 0)) is not False:
            return False
        eng = getattr(sem, "_eb_thr_eng", None)
        if eng is None or bool(eng[0]) or getattr(sem, "_eb_r2750_tn", None) is not None:
            return False
        exc = getattr(sem, "_eb_r2750_exc", None)
        if exc is None or bool(exc[0]):
            return False
        ct = sys.modules.get(__package__ + ".cap_thread")
        row = ct._HELD.get(sid) if ct is not None else None
        if row is not None and (row.z is not None or -float(sem.twist[0]) - row.back >= math.radians(ct.CATCH_DEG) - 1e-4):
            return False                                     # a cap of the open verb that the thread holds, or may catch (HOST2_CAP_HOLD)
        z = self.zone.get(sid)
        if z is None:
            c = sem.cfg
            r = math.hypot(float(c.capture_radial_m), max(float(c.capture_axial_m), 0.005), float(self.G.get("CAP_THREAD_KEEP_MAX_M") or 0.0)) + _FAR_M
            z = self.zone[sid] = (r * r, tuple(float(v) for v in c.seat_pos))
        d = sem.parent_asset.data
        px, py, pz = _t(d.root_link_pos_w)[0].tolist()
        x, y, zq, w = _t(d.root_link_quat_w)[0].tolist()
        cx, cy, cz = _t(sem._cap.data.root_link_pos_w)[0].tolist()
        sx, sy, sz = z[1]
        tx, ty, tz = 2 * (y * sz - zq * sy), 2 * (zq * sx - x * sz), 2 * (x * sy - y * sx)
        ax = px + sx + w * tx + y * tz - zq * ty - cx
        ay = py + sy + w * ty + zq * tx - x * tz - cy
        az = pz + sz + w * tz + x * ty - y * tx - cz
        if not ax * ax + ay * ay + az * az > z[0]:           # (a pose that is not a number: the lab's code)
            return False
        STATS["far_left_out"] += 1
        return True

    def _marks(self, sem):
        """What the walks keep in the cap itself (proof mode)"""
        return tuple(None if v is None else tuple(v.tolist()) for v in (getattr(sem, k, None) for k in ("_eb_thr_eng", "_eb_r2750_exc", "_eb_r2750_tn")))

    def write(self, f):
        if self.dead:
            return f()
        STATS["writes"] += 1
        cell = self.cells["jcaps"]
        full = cell.cell_contents
        try:
            js, hs = self.cells["jstate"].cell_contents, self.cells["hstate"].cell_contents
            pinned = self.cells["pinned"].cell_contents
            if self.cells["caps"].cell_contents or self.cells["slots"].cell_contents:
                raise TypeError("loose caps or slot writes appeared in the wrapper")
            active = [sem for sem in full if not self._quiet(sem, js, hs, pinned)]
        except Exception as exc:  # noqa: BLE001 - another kind of tensor, a lab object not as expected: the lab's code, from now on
            self.dead = True
            STATS["fallbacks"] += 1
            _note(f"off ({type(exc).__name__}: {exc})")
            return f()
        n, k = len(full), len(full) - len(active)
        STATS["caps_seen"] += n
        if self.shadow:
            act = {id(s) for s in active}
            quiet = [s for s in full if id(s) not in act]
            keys = [(id(s), i) + t for s in quiet for i in range(int(s.on.shape[0])) if getattr(s, "on", None) is not None
                    for t in ((), ("e",), ("z",))]
            before, kept = [(js.get(q, _NO), hs.get(q, _NO)) for q in keys], [self._marks(s) for s in quiet if self.far]
            _SH["quiet"] = {id(s) for s in quiet}
            try:
                return f()
            finally:
                _SH["quiet"] = None
                STATS["compared"] += len(quiet)
                STATS["caps_left_out"] += k
                after = [(js.get(q, _NO), hs.get(q, _NO)) for q in keys]
                if any(a[0] is not b[0] and a[0] != b[0] or a[1] is not b[1] and a[1] != b[1] for a, b in zip(before, after)):
                    STATS["mismatches"] += 1
                    _note("the lab's stored joint / hold state changed for a cap that would have been left out")
                if kept and kept != [self._marks(s) for s in quiet]:
                    STATS["mismatches"] += 1
                    _note("what the lab keeps in the cap changed for one that would have been left out")
        if not k:
            return f()
        STATS["caps_left_out"] += k
        if not active:
            STATS["all_left_out"] += 1
        _GIVEN[id(active)] = full
        cell.cell_contents = active
        try:
            return f()
        finally:
            cell.cell_contents = full
            _GIVEN.pop(id(active), None)


_NO = object()
