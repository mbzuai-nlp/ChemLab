"""four pieces of a physics step that worked out again what nobody asked or nothing had changed.  HOST2_STEP_LIGHT: 0 = as
before (default), 1 = on, 'shadow' = proof mode (the code before runs too, its result stays, every difference is counted); a list of
parts ("acc,slots") switches only those.  Nothing of the physics, its rate, its solver or its contacts is touched.

acc     Articulation data keep every joint's acceleration by a compiled kernel launched for each articulation at every step (25 to 40 us
        each; nobody in this build reads them).  The same three lines in NumPy on the same buffers, float32 as the kernel's.
slots   The rule that lets doors, lids and sample carriers follow the instruments asks an instrument for ALL its states at every step
        (each copied whole, twice) and takes one or two of them.  Now it asks for those it takes: the instrument's own read() with
        state_ids.  A state never asked before is read the old way once.
drives  A resting instrument's drive command is staged again (with torque telemetry only the robot's is read of) before it is found unchanged
        and left out (idle.py DriveSleep).  Now the command's own buffers are compared first, bit by bit, with those of the last time it
        was left out; PhysX's targets are still read back, since others can write them.  The instruments' torque telemetry then stands
        still while they rest.
stick   The build's stick friction of lids, slides and doors (phys1214_gravity.stick_step3) runs some 40 tensor operations for each such
        instrument at every step.  It is a function of the joints' position and speed and of its own state: where the last run changed
        nothing and wrote nothing, and position and speed are the same bits, it would change nothing again; it is left out then.
"""
from __future__ import annotations

import numpy as np

PARTS = ("acc", "slots", "drives", "stick")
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


def _view(x):
    """(the object, its warp array, its pointer, NumPy view on the same memory) of a CPU float32 2-D buffer, or None."""
    w = getattr(x, "warp", None)
    w = x if w is None else w
    if getattr(w, "ptr", None) is None or not hasattr(w, "numpy"):
        return None
    a = w.numpy()
    if a.dtype != np.float32 or a.ndim != 2 or not a.flags.c_contiguous or a.__array_interface__["data"][0] != w.ptr:
        return None
    return x, w, w.ptr, a


def _same(e, x) -> bool:
    return x is e[0] and getattr(x, "warp", x) is e[1] and e[1].ptr == e[2]


# ---------------------------------------------------------------- acc
def install_acc(cls) -> dict:
    u0 = getattr(cls.update, "_sl_orig", cls.update)
    if MODE["acc"] == "0":
        cls.update = u0
        return {"acc": "0"}
    st, shadow = STATS["acc"], MODE["acc"] == "shadow"

    def views(self):
        v = [_view(x) for x in (self.joint_vel, self._previous_joint_vel, self._joint_acc.data)]
        ok = str(self.device) == "cpu" and all(e is not None for e in v) and v[0][3].shape == v[1][3].shape == v[2][3].shape
        self.__dict__["_sl_acc"] = v if ok else False
        return v if ok else False

    def update(self, dt):
        b = self._joint_acc
        t = self._sim_timestamp + dt
        if not b.timestamp < t:
            st["plain"] += 1
            return u0(self, dt)
        V = self.__dict__.get("_sl_acc")
        if V is False:
            st["plain"] += 1
            return u0(self, dt)
        self._sim_timestamp = t
        jv = self.joint_vel                                  # (read at this moment, as before: the buffer the whole step sees)
        if V is None or not (_same(V[0], jv) and _same(V[1], self._previous_joint_vel) and _same(V[2], b.data)):
            V = views(self)
            if V is False:
                st["plain"] += 1
                self.joint_acc
                return None
        v, p, a = V[0][3], V[1][3], V[2][3]
        by = np.float32(t - b.timestamp)
        if shadow:
            mine = (v - p) / by, v.copy()
            self.joint_acc
            st["compared"] += 1
            if mine[0].tobytes() != a.tobytes() or mine[1].tobytes() != p.tobytes():
                st["mismatches"] += 1
            return None
        np.subtract(v, p, out=a)
        np.divide(a, by, out=a)
        np.copyto(p, v)
        b.timestamp = t
        st["done"] += 1
        return None

    update._sl_orig = u0
    cls.update = update
    return {"acc": MODE["acc"]}


# ---------------------------------------------------------------- slots
def install_slots(cls) -> dict:
    r0 = getattr(cls.read_slot, "_sl_orig", cls.read_slot)
    if MODE["slots"] == "0":
        cls.read_slot = r0
        return {"slots": "0"}
    st, shadow = STATS["slots"], MODE["slots"] == "shadow"

    def read_slot(self, env_id, state_id, evaluator=True):
        if not evaluator:
            return r0(self, env_id, state_id, evaluator)
        key = (self.env.common_step_counter, self._mutations)
        full = self._read_cache.get((env_id, True))
        if full is not None and full[0] == key:              # somebody has read them all at this step already
            st["plain"] += 1
            return r0(self, env_id, state_id)
        L = self.__dict__.setdefault("_sl_slots", {})
        W = L.get(env_id)
        if W is None:
            W = L[env_id] = [None, {}, []]                   # key, {state: value}, the states asked for so far
        if state_id not in W[2]:
            v = r0(self, env_id, state_id)
            got = self._read_cache[(env_id, True)][1]
            if state_id in got:                              # one the instrument reports: from now on it is asked for by name
                W[2].append(state_id)
            st["plain"] += 1
            return v
        if W[0] != key or state_id not in W[1]:
            r = self.hosts[env_id].read(state_ids=list(W[2]), evaluator=True)
            o = r.get("observations") if r.get("status") == "succeeded" else None
            if o is None or any(s not in o for s in W[2]):
                W[2].clear()                                 # one of them is not reported now: the old way, and they are learnt anew
                st["plain"] += 1
                return r0(self, env_id, state_id)
            W[0], W[1] = key, {s: e.get("value") for s, e in o.items()}
            st["done"] += 1
        v = W[1].get(state_id)
        if shadow:
            was = r0(self, env_id, state_id)
            self._read_cache.pop((env_id, True), None)       # (or the next question of this step would find it and not be compared)
            st["compared"] += 1
            if not (v == was or (v != v and was != was)) or type(v) is not type(was):
                st["mismatches"] += 1
                _note(f"slots: {getattr(self, 'instance_id', '')} {state_id}: {str(v)[:80]} / {str(was)[:80]}")
            return was
        return v

    read_slot._sl_orig = r0
    cls.read_slot = read_slot
    return {"slots": MODE["slots"]}


# ---------------------------------------------------------------- drives (called by idle.DriveSleep.write)
class Still:
    """What a resting drive's command was made of when it was last left out."""
    __slots__ = ("key", "src", "was", "view", "tgt")

    def __init__(self, drive, art, key):
        D = art._data
        self.key = None
        src = [_view(x) for x in (D.joint_pos_target, D.joint_vel_target, D.joint_effort_target)]
        out = [_view(x) for x in (art._joint_pos_target_sim, art._joint_vel_target_sim, art._joint_effort_target_sim)]
        if any(e is None for e in src + out) or any(a[3].tobytes() != b[3].tobytes() for a, b in zip(src, out)):
            return                                           # the staged command is not simply the wanted one: never short
        self.view = art.root_view
        self.tgt = [_view(x) for x in (self.view.get_dof_position_targets(), self.view.get_dof_velocity_targets())]
        if any(e is None for e in self.tgt):
            return
        self.src, self.was = src, [e[3].tobytes() for e in src]
        self.key = key                                       # DriveSleep.previous of that time, the object itself

    def holds(self, drive, art) -> bool:
        if self.key is None or drive.previous is not self.key or art.root_view is not self.view:
            return False
        D, s, w = art._data, self.src, self.was
        if not (_same(s[0], D.joint_pos_target) and _same(s[1], D.joint_vel_target) and _same(s[2], D.joint_effort_target)):
            return False
        if s[0][3].tobytes() != w[0] or s[1][3].tobytes() != w[1] or s[2][3].tobytes() != w[2]:
            return False
        p, v = self.view.get_dof_position_targets(), self.view.get_dof_velocity_targets()
        a, b = self.tgt
        return (_same(a, p) and _same(b, v) and a[3].tobytes() == w[0] and b[3].tobytes() == w[1])


# ---------------------------------------------------------------- stick
def _state(st) -> tuple:
    return tuple((k, x.numpy().tobytes() if hasattr(x, "numpy") else x) for k, x in ((k, st.get(k)) for k in ("tgt", "fw", "slip", "rest", "switches", "fwrites", "sync", "vsync")))


def install_stick(mod) -> dict:
    f0 = getattr(mod.stick_step3, "_sl_orig", mod.stick_step3)
    if MODE["stick"] == "0":
        mod.stick_step3 = f0
        return {"stick": "0"}
    st_, shadow = STATS["stick"], MODE["stick"] == "shadow"

    def stick_step3(art, rec):
        ids, st = rec[0], rec[3]
        if "k0" not in st:                                   # its first run sets the friction up
            return f0(art, rec)
        D = art.data
        q, v, g = _view(D.joint_pos), _view(D.joint_vel), _view(D.joint_pos_target)
        if q is None or v is None or g is None:
            st_["plain"] += 1
            return f0(art, rec)
        q, v, g = q[3][:, ids], v[3][:, ids], g[3]
        now = (q.tobytes(), v.tobytes())
        M = st.get("_sl")
        same = (M is not None and M[0] == now and M[1] is st["tgt"] and "sync" not in st and "vsync" not in st and g[:, ids].tobytes() == M[2]
                and M[3] is st["slip"] and M[4] is st["fw"])
        if same and not shadow:
            st_["done"] += 1
            return None
        was = _state(st)
        f0(art, rec)
        quiet = _state(st) == was and not bool(st["slip"].any())
        if same:
            st_["compared"] += 1
            if not quiet or g[:, ids].tobytes() != M[2]:
                st_["mismatches"] += 1
        st["_sl"] = (now, st["tgt"], g[:, ids].tobytes(), st["slip"], st["fw"]) if quiet else None
        return None

    stick_step3._sl_orig = f0
    mod.stick_step3 = stick_step3
    return {"stick": MODE["stick"]}


def install(env) -> dict:
    from . import fastpaths as F

    MODE.update(modes(F.setting("step_light")))
    out = {"step_light": dict(MODE)}
    import sys

    arts = [a for n, a in env.scene.articulations.items()]
    for cls in {type(a._data) for a in arts if hasattr(a, "_data")}:
        try:
            out.update(install_acc(cls))
        except Exception as exc:  # noqa: BLE001 - the lab's own path stays
            MODE["acc"] = "0"
            _note(f"acc not installed ({type(exc).__name__}: {exc})")
    B = [m for n, m in list(sys.modules.items()) if n.endswith("chemsim.runtime_bridge")]
    for m in B:
        for c in list(vars(m).values()):
            if isinstance(c, type) and "read_slot" in vars(c) and "observations" in vars(c):
                try:
                    out.update(install_slots(c))
                except Exception as exc:  # noqa: BLE001
                    MODE["slots"] = "0"
                    _note(f"slots not installed ({type(exc).__name__}: {exc})")
    for m in [m for n, m in list(sys.modules.items()) if n.endswith("phys1214_gravity") and hasattr(m, "stick_step3")]:
        try:
            out.update(install_stick(m))
        except Exception as exc:  # noqa: BLE001
            MODE["stick"] = "0"
            _note(f"stick not installed ({type(exc).__name__}: {exc})")
    if NOTES:
        out["step_light_notes"] = NOTES[-3:]
    return out
