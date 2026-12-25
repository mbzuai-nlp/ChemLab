"""second part of steplight.py: HOST2_STEP_LIGHT2 = 0 (as before, default) | 1 | shadow (proof mode: the code before runs too and its result
stays, every difference is counted) | a list of parts ("follow,scan"; with "shadow" in it as proof).  Same numbers to the last bit; nothing of the physics, its
rate, its solver, its contacts, or of what a rule decides is touched: each part leaves out work whose answer the inputs already fix.

launch  A compiled kernel (Isaac Lab's buffers) is packed anew for every call, 20 to 40 us, though the same arrays go into it at every step.  A call whose kernel,
        size and arguments (array: address, shape, strides; number: value) are those of an earlier one runs that one's packed form.
follow  What stands in a moving part of an instrument is looked for among all containers of the room before every physics step.  A container that has not moved a
        bit against seats that have not moved a bit, and had none in reach, has none now.
scan    An instrument's slot rule works out for an item that moves whether one of its slots is near, some 30 tensor operations.  One comparison of distances with
        the largest distance at which the rule could say yes comes first.
seat    Where a cap's seat is on its container is worked out 2 to 4 times a step for every cap: kept while the container's pose is the same bits.
world   Whether a body has left the room or is not a number any more, asked for every body singly: all at once from the raw rows.
hits    The names of the touching pairs of the contact report: kept by pair.
joined  Whether every cap of the room is idle, eight flags a cap: the flags' arrays are looked up again only where one was replaced.
"""
from __future__ import annotations

import ctypes
import math
import sys

import numpy as np

PARTS = ("launch", "follow", "scan", "seat", "world", "hits", "joined")
MODE = {p: "0" for p in PARTS}
STATS = {p: dict(done=0, plain=0, compared=0, mismatches=0) for p in PARTS}
NOTES = []


def modes(value: str) -> dict:
    v = (value or "0").strip()
    if v in ("0", ""):
        return {p: "0" for p in PARTS}
    if v in ("1", "shadow"):
        return {p: v for p in PARTS}
    on = {x.strip() for x in v.split(",")}
    how = "shadow" if "shadow" in on else "1"
    return {p: how if p in on else "0" for p in PARTS}


def report() -> dict:
    return {"mode": dict(MODE), **{p: dict(s) for p, s in STATS.items()}, "notes": NOTES[-5:]}


def _note(s):
    if s not in NOTES:
        NOTES.append(s[:300])


def _miss(part, what=""):
    STATS[part]["mismatches"] += 1
    if what:
        _note(f"{part}: {what}")


# ---------------------------------------------------------------- arrays as they lie in memory
_VIEWS: dict = {}


def view(x):
    """A NumPy view on the memory of a CPU buffer (Isaac Lab's array proxy, a warp array or a tensor), kept while it is the same object on the same address."""
    e = _VIEWS.get(id(x))
    if e is not None and e[0] is x:
        w = e[1]
        if w is None or (getattr(x, "warp", x) is w and w.ptr == e[2]):
            return e[3]
    w = getattr(x, "warp", None)
    w = x if w is None and hasattr(x, "ptr") else w
    a = x.detach().numpy() if w is None else w.numpy()
    if w is not None and a.__array_interface__["data"][0] != w.ptr:
        raise TypeError("a copy, not a view")
    if w is None:                                            # a tensor: only one somebody keeps is worth keeping (the address is its object's for life)
        return a
    if len(_VIEWS) > 4096:
        _VIEWS.clear()
    _VIEWS[id(x)] = (x, w, w.ptr, a)
    return a


_TV: dict = {}


def held_view(t):
    """The same for a tensor that is a rule's own state (kept as long as it is that object)."""
    e = _TV.get(id(t))
    if e is None or e[0] is not t:
        if len(_TV) > 8192:
            _TV.clear()
        e = _TV[id(t)] = (t, t.detach().numpy())
    return e[1]


def _pose(o):
    return view(o.data.root_link_pose_w)


# ---------------------------------------------------------------- launch
_L: dict = {}


def _ident(a):
    """What a kernel's packed argument is made of; None = not one to keep."""
    t = type(a)
    if t is int or t is bool or t is float:
        return (t, a)
    w = getattr(a, "warp", a)
    p = getattr(w, "ptr", None)
    if p is not None and hasattr(w, "strides"):
        return None if w.grad is not None else (id(w.dtype), p, w.shape, w.strides)
    if hasattr(a, "data_ptr"):
        if a.requires_grad:
            return None
        return (a.dtype, a.data_ptr(), a.shape, a.stride())
    return None


def install_launch(wp) -> dict:
    l0 = getattr(wp.launch, "_sl2_orig", wp.launch)
    if MODE["launch"] == "0":
        wp.launch = l0
        _L.clear()
        return {"launch": "0"}
    st, shadow = STATS["launch"], MODE["launch"] == "shadow"
    ctx = sys.modules[l0.__module__]
    ctx.runtime.tape, ctx.runtime._apic_capture, ctx._build_cpu_args_structs      # noqa: B018 - this warp's own names; another warp: not installed, instead of an error inside a step

    def launch(kernel, dim, inputs=(), outputs=(), *more, **kw):
        dev = kw.get("device")
        if more or len(kw) != (1 if dev is not None else 0) or str(dev) != "cpu" or ctx.runtime.tape is not None or ctx.runtime._apic_capture is not None \
                or getattr(kernel, "is_generic", True) or type(dim) not in (int, tuple):
            st["plain"] += 1
            return l0(kernel, dim, inputs, outputs, *more, **kw)
        key = [id(kernel), dim]
        for a in (*inputs, *outputs):
            i = _ident(a)
            if i is None:
                st["plain"] += 1
                return l0(kernel, dim, inputs, outputs, device=dev)
            key.append(i)
        key = tuple(key)
        e = _L.get(key)
        if e is not None and e[0] is kernel and not shadow:
            st["done"] += 1
            e[1](e[2], e[3])
            return None
        c = l0(kernel, dim, inputs, outputs, device=dev, record_cmd=True)
        if c is None:                                        # nothing to do (size 0)
            return None
        args = ctx._build_cpu_args_structs(kernel, c.hooks, c.params, False)[0]
        if e is not None and e[0] is kernel:
            st["compared"] += 1
            if bytes(args) != bytes(e[5]) or bytes(c.params[0]) != bytes(e[4].params[0]) or ctypes.cast(c.hooks.forward, ctypes.c_void_p).value != \
                    ctypes.cast(e[1], ctypes.c_void_p).value:
                _miss("launch", str(kernel.key))
        else:
            if len(_L) > 4096:
                _L.clear()
            _L[key] = (kernel, c.hooks.forward, ctypes.byref(c.params[0]), ctypes.byref(args), c, args)
            st["plain"] += 1
        return c.launch()

    launch._sl2_orig = l0
    wp.launch = launch
    return {"launch": MODE["launch"]}


# ---------------------------------------------------------------- follow
def _families(sc):
    return [d for d in (getattr(sc, n, None) for n in ("_articulations", "_deformable_objects", "_rigid_objects", "_rigid_object_collections", "_surface_grippers",
                                                       "_sensors", "_extras")) if isinstance(d, dict)]


def install_follow(C) -> dict:
    names = ("_scan_prep", "_containers", "_slot_attach_let_go")
    old = {n: getattr(vars(C)[n], "_sl2_orig", vars(C)[n]) for n in names}
    if MODE["follow"] == "0":
        for n, f in old.items():
            setattr(C, n, f)
        return {"follow": "0"}
    st, shadow = STATS["follow"], MODE["follow"] == "shadow"
    prep0, cont0, go0 = (old[n] for n in names)

    def seats(self):
        """All the seat search asks of the seats: which are free, where they lie, the function that judges; the same object while none of it changed."""
        arts = {id(s["art"]): s["art"] for s in self.slots}
        now = ([(s["occupant"] is None, id(s["art"]), s["body"], s["p_link"], s["up_link"], s.get("hang")) for s in self.slots],
               [view(a.data.body_link_pose_w).tobytes() for a in arts.values()], type(self)._seat)
        g = self.__dict__.get("_sl2_seats")
        if g is None or g[0] != now[0] or g[1] != now[1] or g[2] is not now[2]:
            g = self.__dict__["_sl2_seats"] = now
        return g

    def _scan_prep(self, name):
        fc = self._fc
        if fc is None:
            return prep0(self, name)
        g = fc.get("_sl2")
        if g is None:
            g = fc["_sl2"] = seats(self)
        M = self.__dict__.setdefault("_sl2_far", {})
        obj, asset = self.env.scene[name], self.scene.assets[name]
        p = _pose(obj).tobytes()
        m = M.get(name)
        same = m is not None and m[0] is g and m[1] is obj and m[2] == p and m[3] == asset
        if same and not shadow:
            st["done"] += 1
            return []
        out = prep0(self, name)
        if same:
            st["compared"] += 1
            if out != []:
                _miss("follow", f"{name}: {str(out)[:60]}")
        else:
            st["plain"] += 1
        if out == []:
            M[name] = (g, obj, p, asset)
        else:
            M.pop(name, None)
        return out

    def _containers(self):
        now = [list(self.scene.containers.values())] + [list(d) for d in _families(self.env.scene)]
        m = self.__dict__.get("_sl2_names")
        if m is not None and m[0] == now and len(now) > 3:
            if not shadow:
                return m[1]                                  # (its one caller walks through it)
            out = cont0(self)
            st["compared"] += 1
            if out != m[1]:
                _miss("follow", "the containers' names")
            return out
        out = cont0(self)
        self.__dict__["_sl2_names"] = (now, out)
        return out

    def rows(self, name, iid, slot):
        """The slot rules that know this item: (rule, the item's row, the slot's number there or None)."""
        P = getattr(self.env.semantic_manager, "full_semantic_predicates", {}) or {}
        A = self.__dict__.get("_sl2_rules")
        if A is None or A[0] is not P or A[1] != len(P):
            A = self.__dict__["_sl2_rules"] = (P, len(P), [(k, p) for k, p in P.items() if k.endswith("/SlotAttach")], {})
        n = [(len(getattr(p, "object_names", None) or ()), len(getattr(p, "slot_names", None) or ())) for _k, p in A[2]]
        r = A[3].get((name, iid, slot))
        if r is None or r[0] != n:
            out = []
            for k, p in A[2]:
                if name in list(getattr(p, "object_names", []) or []):
                    s = p.slot_names.index(slot) if iid is not None and k.split("/")[0] == iid and slot in list(getattr(p, "slot_names", []) or []) else None
                    out.append((p, p.object_names.index(name), s))
            r = A[3][(name, iid, slot)] = (n, out)
        return r[1]

    def _slot_attach_let_go(self, name, iid=None, slot=None):
        R = rows(self, name, iid, slot)
        do = [(p, i, int(held_view(p.attached)[self.e, i]) >= 0, s) for p, i, s in R]
        if shadow:
            had = [(self.e, name) in p._api_detach for p, _i, _a, _s in do]
            was = [int(p._blocked[self.e, i]) for p, i, _a, _s in do]
            go0(self, name, iid, slot)
            st["compared"] += 1
            if any(((self.e, name) in p._api_detach) != (h or a) or int(p._blocked[self.e, i]) != (b if s is None else s) for (p, i, a, s), h, b in zip(do, had, was)):
                _miss("follow", f"let go {name}")
            return
        for p, i, a, s in do:
            if a:
                p._api_detach.add((self.e, name))
            if s is not None:
                b = held_view(p._blocked)
                if b[self.e, i] != s:
                    b[self.e, i] = s
        st["done"] += 1

    for n, f in zip(names, (_scan_prep, _containers, _slot_attach_let_go)):
        f._sl2_orig = old[n]
        setattr(C, n, f)
    return {"follow": MODE["follow"]}


# ---------------------------------------------------------------- scan
def install_scan(cls, A) -> dict:
    f0 = getattr(vars(cls)["_scan_slots"], "_sl2_orig", vars(cls)["_scan_slots"])
    if MODE["scan"] == "0":
        cls._scan_slots = f0
        return {"scan": "0"}
    st, shadow = STATS["scan"], MODE["scan"] == "shadow"
    m = float(A.SCAN_MARGIN_M)

    def reach(self, i, spec, cap):
        """Per slot, the largest distance between the item's origin and the slot's at which _scan_slots can name the slot.  near = across < c + m and |along| <
        c + .02 + m, with d = across part + along * axis and |axis| < 1.1 (|q|^2 < 1.02, asked in far()): |d| < (c + m) + 1.1 (c + .02 + m); and d is the
        distance of the origins less the anchor's offset (turned with the slot or with the item).  1 mm for rounding.  c < -m - .02: the slot takes nothing."""
        off = np.abs(np.array([float(self._anchor_offset(k, spec)) for k in range(len(cap))]))
        return np.where(cap + m <= 0.0, -1.0, 1.1 * off + (cap + m) + 1.1 * np.maximum(cap + 0.02 + m, 0.0) + 1e-3)

    def far(self, i, spec, pos, quat) -> bool:
        if pos.shape[0] != 1 or len(self.slot_names) == 0:
            return False
        if held_view(self._blocked)[0, i] >= 0 or (self._seat_refused and any(x[1] == i for x in self._seat_refused)):
            return False
        d = self.__dict__
        pose = d["_scan_pose"] if "_scan_pose" in d else self._all_slot_poses()
        d["_scan_pose"] = pose                               # as the lab's function leaves it
        S = d.get("_sl2_scan")
        if S is None:
            S = d["_sl2_scan"] = {"sp": None, "cap": None, "R": {}}
        if S["sp"] is not pose[0]:
            q = pose[1].numpy()[0].astype(np.float64)
            S["sp"], S["p"], S["ok"] = pose[0], pose[0].numpy()[0].astype(np.float64), bool(((q * q).sum(1) < 1.02).all())
        if not S["ok"]:
            return False
        c = held_view(self._capture)[:len(self.slot_names)]
        cb = c.tobytes()
        if S["cap"] != cb:
            S["cap"], S["R"] = cb, {}
        r = S["R"].get(i)
        if r is None:
            r = reach(self, i, spec, c.astype(np.float64))
            r = S["R"][i] = np.where(r < 0.0, -1.0, r * r)
        q = quat.numpy()[0].astype(np.float64)
        if not float(q @ q) < 1.02:
            return False
        v = S["p"] - pos.numpy()[0].astype(np.float64)
        return bool(((v * v).sum(1) > r).all())              # (not a number: no)

    def _scan_slots(self, i, spec, pos, quat, loose):
        try:
            f = far(self, i, spec, pos, quat)
        except Exception as exc:  # noqa: BLE001 - another kind of rule: the lab's test
            _note(f"scan: {type(exc).__name__}: {exc}")
            f = False
        if not f:
            st["plain"] += 1
            return f0(self, i, spec, pos, quat, loose)
        if shadow:
            out = f0(self, i, spec, pos, quat, loose)
            st["compared"] += 1
            if list(out):
                _miss("scan", f"{getattr(self, 'name', '')} item {i}: {out}")
            return out
        st["done"] += 1
        return []

    _scan_slots._sl2_orig = f0
    _scan_slots._host2_fast = getattr(f0, "_host2_fast", False)
    _scan_slots._host2_orig = getattr(f0, "_host2_orig", f0)
    cls._scan_slots = _scan_slots
    return {"scan": MODE["scan"]}


# ---------------------------------------------------------------- seat
def install_seat(cls) -> dict:
    f0 = getattr(vars(cls)["seat_pose_w"], "_sl2_orig", vars(cls)["seat_pose_w"])
    if MODE["seat"] == "0":
        cls.seat_pose_w = f0
        return {"seat": "0"}
    st, shadow = STATS["seat"], MODE["seat"] == "shadow"

    def seat_pose_w(self):
        try:
            k = (_pose(self.parent_asset).tobytes(), held_view(self._seat_pos).tobytes(), held_view(self._seat_rot).tobytes())
        except Exception as exc:  # noqa: BLE001
            _note(f"seat: {type(exc).__name__}: {exc}")
            st["plain"] += 1
            return f0(self)
        m = self.__dict__.get("_sl2_seat")
        if m is not None and m[0] == k:
            if not shadow:
                st["done"] += 1
                return m[1].clone(), m[2].clone()
            out = f0(self)
            st["compared"] += 1
            if out[0].numpy().tobytes() != m[1].numpy().tobytes() or out[1].numpy().tobytes() != m[2].numpy().tobytes():
                _miss("seat", str(getattr(self, "name", "")))
            return out
        out = f0(self)
        self.__dict__["_sl2_seat"] = (k, out[0].clone(), out[1].clone())
        st["plain"] += 1
        return out

    seat_pose_w._sl2_orig = f0
    cls.seat_pose_w = seat_pose_w
    return {"seat": MODE["seat"]}


# ---------------------------------------------------------------- world
def install_world(C, M) -> dict:
    f0 = getattr(vars(C)["_diverged_now"], "_sl2_orig", vars(C)["_diverged_now"])
    if MODE["world"] == "0":
        C._diverged_now = f0
        return {"world": "0"}
    st, shadow = STATS["world"], MODE["world"] == "shadow"
    lim, robot = float(M.DIVERGED_M) * (1.0 - 1e-4), M.ROBOT

    def calm(self) -> bool:
        """True: every watched body is where the test finds nothing wrong, by a margin.  Else (also before the test's own list is made): the test itself."""
        names = getattr(self, "_div_names", None)
        if names is None:
            return False
        sc = self.env.scene
        raw = getattr(sc, "_host2_rule_raw", None)
        W = self.__dict__.get("_sl2_world")
        if W is None or W[0] is not names or W[1] is not raw:
            rows, rest = [], []
            for k in names:
                r = raw.rows.get((id(sc[k]), 0)) if raw is not None else None
                rest.append(sc[k]) if r is None else rows.append(r)
            W = self.__dict__["_sl2_world"] = (names, raw, np.array(rows, dtype=np.int64), rest, np.asarray(sc.env_origins[0].tolist(), dtype=np.float64))
        o0 = W[4]
        P = [_pose(o)[0, :3] for o in W[3]]
        if len(W[2]):
            P.append(raw.read()[W[2], :3].view(np.float32))
        v = np.vstack(P).astype(np.float64) - o0
        return bool(((v * v).sum(1) < lim * lim).all()) and bool(np.isfinite(view(sc[robot].data.joint_pos)[0]).all())

    def _diverged_now(self):
        try:
            c = calm(self)
        except Exception as exc:  # noqa: BLE001
            _note(f"world: {type(exc).__name__}: {exc}")
            c = False
        if not c:
            st["plain"] += 1
            return f0(self)
        if shadow:
            out = f0(self)
            st["compared"] += 1
            if out is not None:
                _miss("world", str(out))
            return out
        st["done"] += 1
        return None

    _diverged_now._sl2_orig = f0
    C._diverged_now = _diverged_now
    return {"world": MODE["world"]}


# ---------------------------------------------------------------- hits
def install_hits(S) -> dict:
    f0 = getattr(vars(S)["_key_of_path"], "_sl2_orig", vars(S)["_key_of_path"])
    if MODE["hits"] == "0":
        S._key_of_path = f0
        return {"hits": "0"}
    st, shadow = STATS["hits"], MODE["hits"] == "shadow"

    def _key_of_path(self, path):
        kp = getattr(self, "_keys_by_path", None)
        m = self.__dict__.get("_sl2_keys")
        if kp is not None and m is not None and m[0] is kp and path in m[1]:
            if not shadow:
                st["done"] += 1
                return m[1][path]
            out = f0(self, path)
            st["compared"] += 1
            if out != m[1][path]:
                _miss("hits", path)
            return out
        out = f0(self, path)
        st["plain"] += 1
        kp = getattr(self, "_keys_by_path", None)
        if m is None or m[0] is not kp or len(m[1]) > 4096:
            m = self.__dict__["_sl2_keys"] = (kp, {})
        m[1][path] = out
        return out

    _key_of_path._sl2_orig = f0
    S._key_of_path = _key_of_path
    return {"hits": MODE["hits"]}


# ---------------------------------------------------------------- joined (called by fastpaths.install_cap_hold: joined_np)
def joined(st, pad_stop: bool, carry: bool, before):
    """-> joined_np(caps): the same answer as before(caps); its arrays are looked up again only where a cap's state holds another tensor than last time."""
    keys = ("on", "still", "latched") + (("stop_set",) if pad_stop else ()) + (("ucarry", "prev_on") if carry else ())
    K = {}

    def look(caps):
        """The tensors by identity, in one flat list; None where the answer before is asked."""
        out = []
        for sem in caps:
            s = st.get(id(sem))
            if s is None:
                return None
            d = sem.__dict__
            if d.get("_cap") is None or d.get("_ee") is None or d.get("_robot") is None or d.get("_grip_ids") is None or (pad_stop and s.get("stop") is None):
                return None
            out.append(d["_grip"])
            out.append(d["on"])
            for k in keys:
                out.append(s.get(k))
            out.append(bool(s.get("uc_said")) if carry else False)
        return out

    def make(caps, T):
        w = 3 + len(keys)
        flags, pv, on = [], [], []
        for j in range(len(caps)):
            row = T[j * w:(j + 1) * w]
            t = dict(zip(keys, row[2:]))
            if any(x is None for x in t.values()) or (carry and (t["prev_on"].shape != row[1].shape or t["ucarry"].shape != row[1].shape)):
                return None
            flags += [row[0]] + [t[k] for k in keys if k != "prev_on"]
            if carry:
                pv.append(t["prev_on"])
                on.append(row[1])
        v = [[held_view(x).reshape(-1) for x in y] for y in (flags, pv, on)]
        if any(a.dtype != np.bool_ for y in v for a in y):
            return None
        return T, v

    def joined_np(caps):
        S = STATS["joined"]
        if MODE["joined"] == "0":
            return before(caps)
        T = look(caps)
        e = K.get("e")
        if T is not None and (e is None or len(T) != len(e[0]) or any(a is not b for a, b in zip(T, e[0]))):
            e = K["e"] = make(caps, T)
        if T is None or e is None:
            S["plain"] += 1
            return before(caps)
        flags, pv, on = e[1]
        said = carry and any(T[2 + len(keys)::3 + len(keys)])
        out = (False, False) if flags and bool(np.concatenate(flags).any()) else \
            (True, (not carry) or (not said and bool(np.array_equal(np.concatenate(pv), np.concatenate(on)))))
        if MODE["joined"] == "shadow":
            was = before(caps)
            S["compared"] += 1
            if was != out:
                _miss("joined", f"{out} / {was}")
            return was
        S["done"] += 1
        return out

    return joined_np


# ---------------------------------------------------------------- all of them
def _mods(end, has):
    return [m for n, m in list(sys.modules.items()) if n.endswith(end) and hasattr(m, has)]


def install(env) -> dict:
    from . import fastpaths as F

    MODE.update(modes(F.setting("step_light2")))
    out = {"step_light2": dict(MODE)}

    def do(part, fn):
        try:
            out.update(fn())
        except Exception as exc:  # noqa: BLE001 - the lab's own path stays
            MODE[part] = "0"
            _note(f"{part} not installed ({type(exc).__name__}: {exc})")

    if MODE["launch"] != "0" or _L:
        do("launch", lambda: install_launch(sys.modules["warp"]))
    for m in _mods("chemlab_embodied.occupant_follow", "OccupantFollow"):
        do("follow", lambda m=m: install_follow(m.OccupantFollow))
    for m in _mods("chemsim.attachments", "SlotAttach"):
        do("scan", lambda m=m: install_scan(m.SlotAttach, m))
    for m in _mods("chemsim.caps", "ScrewCap"):
        do("seat", lambda m=m: install_seat(m.ScrewCap))
    for m in _mods("chemlab_embodied.executor", "DIVERGED_M"):
        for c in [c for c in vars(m).values() if isinstance(c, type) and "_diverged_now" in vars(c)]:
            do("world", lambda m=m, c=c: install_world(c, m))
    for m in _mods("rua.host2.session", "CapHand"):
        for c in [c for c in vars(m).values() if isinstance(c, type) and "_key_of_path" in vars(c)]:
            do("hits", lambda c=c: install_hits(c))
    if NOTES:
        out["step_light2_notes"] = NOTES[-3:]
    return out
