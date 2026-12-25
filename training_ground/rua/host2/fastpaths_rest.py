"""the per-physics-step cost of the scene follows what moves or is driven, not how many assets rest in it.  Speed
only: every value the lab or Isaac Lab keeps, every write to the simulator and every rule outcome is the one the code before made;
nothing of a build file, a rule, a threshold or the physics changes.  Settings (read in rua/host2/fastpaths.py, SPEED.md):

rest_watch (HOST2_REST_WATCH, off 0) - work the lab repeats before every physics step for every cap is not redone for caps whose
inputs have not changed:
  * cap rest (the build's phys1214_caprest, CapRest.sync): every 5th physics step it works out, for each of the ~90 seated caps, the
    cap's turn relative to its container from the two bodies' orientations (clamps._cap_joint_angle_deg: two pose reads and a
    quaternion product per cap).  Here the poses of all rigid objects are read in ONE call (a rigid body view over the same prim
    paths as the assets' own views) at the first angle a sync asks for; a cap whose cap body and container body have the same raw
    pose bits as when its angle was last worked out gets that angle again (a function of those two orientations only).  Any bit
    different, a body that is not one of the scene's rigid objects, a call outside a sync: the lab's function.
  * cap hold (rua/host2/fastpaths.py, the joined idle test of all caps at the first cap of a write): the same booleans read through
    NumPy views of the same tensors (kept per tensor object; they share its memory), not by joining ~470 tensors at every step.

batch (HOST2_BATCH, off 0) - one call per kind instead of one per asset:
  * sensor marks: at a marked physics step every lazy sensor (about 2260 frame transformers in the lab scene) was told the time,
    one call each.  Now the time is put once on the scene's list of marks; a sensor applies the marks it has not seen, in order and
    by the same function, when it is next read, updated or reset (a reset of every env overwrites all the marks change: they are
    dropped then).  Only sensor classes whose own code never touches the time fields are taken; the others are told at once.
  * rigid object writes: Isaac Lab's scene write calls every rigid object's write; for an object whose two force composers have
    nothing to apply and are clean (the build's exact composer reset then returns at once) the call does nothing.  Such objects are
    left out of the loop; a composer that changes one of its flags puts its object back in.
  * rigid object clocks: every rigid object's data adds dt to its own clock at every physics step (its lazy reads compare with it).
    Now the step is put once on a shared list; an object's clock adds the steps it has not seen, in order, when it is read.
  * actuators: an articulation whose actuator groups are all implicit computes its reported efforts and copies its targets in one
    NumPy pass over all its groups (the same float32 operations in the same order) instead of Isaac Lab's per-group Python.

Proof mode (HOST2_FAST_SHADOW=1): the code before runs every time; each kept answer / skipped call / deferred value is compared
with it (report(): compared / mismatches per part).
"""
from __future__ import annotations

import os

R = {"caprest": {"calls": 0, "kept": 0, "compared": 0, "mismatches": 0, "reads": 0, "fallback": 0},
     "caphold_joined": {"tests": 0, "kept": 0, "compared": 0, "mismatches": 0},  # kept = answered from the views
     "sensor_marks": {"marks": 0, "lazy": 0, "eager": 0, "replayed": 0, "dropped": 0, "compared": 0, "mismatches": 0},
     "rigid_write": {"steps": 0, "objects": 0, "called": 0, "skipped": 0, "compared": 0, "mismatches": 0},
     "rigid_time": {"steps": 0, "objects": 0, "replayed": 0, "compared": 0, "mismatches": 0},
     "notes": []}


def _shadow() -> bool:
    return os.environ.get("HOST2_FAST_SHADOW") == "1"


def _note(s):
    if len(R["notes"]) < 40:
        R["notes"].append(str(s)[:300])


def report() -> dict:
    return {k: (dict(v) if isinstance(v, dict) else list(v)) for k, v in R.items()}


# ------------------------------------------------------------------------------------------------------------------ rest_watch
class Poses:
    """One raw pose read of every rigid object's bodies (a rigid body view over the same prim paths as the assets' own views)."""

    def __init__(self, env):
        import isaaclab.sim as sim_utils

        self.rows, paths = {}, []
        for o in env.scene.rigid_objects.values():
            rv = getattr(o, "root_view", None)
            pp = list(getattr(rv, "prim_paths", None) or [])
            for e, p in enumerate(pp):
                self.rows[(id(o), e)] = len(paths)
                paths.append(str(p))
        self.keep = list(env.scene.rigid_objects.values())          # the ids above stay valid
        self.view = None
        if paths:
            sim = sim_utils.SimulationContext.instance().physics_sim_view
            v = sim.create_rigid_body_view(paths)
            got = [str(x) for x in v.prim_paths]
            if v.count != len(paths) or got != paths:
                raise RuntimeError(f"pose view: {v.count} of {len(paths)} bodies, or in another order")
            self.view = v

    def read(self):
        import numpy as np

        a = self.view.get_transforms()
        a = a.numpy() if hasattr(a, "numpy") else (a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a))
        R["caprest"]["reads"] += 1
        return np.ascontiguousarray(a).reshape(-1, 7)


def install_caprest_memo(env) -> dict:
    import sys

    CL = next((m for k, m in list(sys.modules.items()) if k.endswith("chemlab_embodied.clamps") and hasattr(m, "_cap_joint_angle_deg")), None)
    cr = getattr(CL, "_CAPREST", None) if CL is not None else None
    if cr is None:
        return {"caprest_memo": "no cap rest part in this build"}
    if getattr(cr.sync, "_h3", False):
        return {"caprest_memo": "already"}
    P = Poses(env)
    if P.view is None:
        return {"caprest_memo": "no rigid objects"}
    a0 = CL._cap_joint_angle_deg
    a0 = getattr(a0, "_h3_orig", a0)
    shadow = _shadow()
    S = {"in": False, "tr": None}
    memo = {}
    st = R["caprest"]

    def angle(sem, env_i=0):
        if not S["in"]:
            return a0(sem, env_i)
        e = int(env_i)
        rc = P.rows.get((id(getattr(sem, "parent_asset", None)), e))
        rk = P.rows.get((id(getattr(sem, "_cap", None)), e))
        if rc is None or rk is None:
            st["fallback"] += 1
            return a0(sem, env_i)
        st["calls"] += 1
        if S["tr"] is None:
            S["tr"] = P.read()
        tr = S["tr"]
        key = tr[rc].tobytes() + tr[rk].tobytes()
        k = (id(sem), e)
        m = memo.get(k)
        if m is not None and m[0] == key:
            if shadow:
                v = a0(sem, env_i)
                st["compared"] += 1
                if not (v == m[1] or (v != v and m[1] != m[1])):
                    st["mismatches"] += 1
                return v
            st["kept"] += 1
            return m[1]
        v = a0(sem, env_i)
        memo[k] = (key, v, sem)
        return v

    angle._h3_orig = a0
    sync0 = cr.sync

    def sync(jcaps, CLm, hstate):
        S["in"], S["tr"] = True, None
        try:
            return sync0(jcaps, CLm, hstate)
        finally:
            S["in"], S["tr"] = False, None

    sync._h3 = True
    cr.sync = sync
    CL._cap_joint_angle_deg = angle
    return {"caprest_memo": "shadow" if shadow else "on", "bodies": len(P.rows)}


# ------------------------------------------------------------------------------------------------------------------ batch
_SB = {"done": False, "U0": None}


def _sensor_ok(x) -> bool:
    """A lazy sensor whose class never touches the time fields itself (only SensorBase's update / reset / outdated do)."""
    import inspect

    from isaaclab.sensors.sensor_base import SensorBase

    cls = type(x)
    ok = _SB.setdefault("cls", {})
    if cls not in ok:
        good = True
        for c in cls.__mro__:
            if c is SensorBase:
                break
            if c is object or any(k in c.__dict__ for k in ("update", "_update_outdated_buffers")):
                good = False
                break
            try:
                src = inspect.getsource(c)
            except (OSError, TypeError):
                good = False
                break
            if "_timestamp" in src or "_is_outdated" in src:
                good = False
                break
        ok[cls] = good
    if not ok[cls]:
        return False
    try:
        return bool(x._is_initialized) and float(x.cfg.update_period) == 0.0 and "cpu" in str(x._device) and not x._is_visualizing
    except Exception:  # noqa: BLE001
        return False


class _Ghost:
    """Proof mode: a copy of a sensor's three time fields, told every mark at once by the same function (the eager path)."""

    def __init__(self, x):
        import warp as wp

        self._is_initialized, self.cfg, self._device, self._is_visualizing = True, x.cfg, x._device, False
        self._timestamp, self._timestamp_last_update, self._is_outdated = (wp.clone(x._timestamp), wp.clone(x._timestamp_last_update),
                                                                          wp.clone(x._is_outdated))

    def same(self, x) -> bool:
        import numpy as np

        return all(np.array_equal(a.numpy().view(np.uint8), b.numpy().view(np.uint8)) for a, b in
                   ((self._timestamp, x._timestamp), (self._timestamp_last_update, x._timestamp_last_update), (self._is_outdated, x._is_outdated)))


def _marks_at_once() -> bool:
    """HOST2_MARKS_AT_ONCE (default 0)"""
    from .fastpaths import setting

    return setting("marks_at_once").strip() == "1"


_MARKS = {"L": None, "a": None, "n": 0, "sum": {}}


def _apply_at_once(x, L, at, n) -> bool:
    """The marks at..n of L on sensor x in one pass, the same bits as one call each (Isaac Lab's update_timestamp_kernel on the CPU: float32 clock + dt,
    one after the other; outdated once the clock has reached the last update, the update period being 0 for every lazy sensor, _sensor_ok).
    About 2,260 sensors of a lab rest side by side; where one read asks them all (a cap put on by the helper: assist.set_caps, then hold), a room up
    for an hour stood still for 2 to 8 minutes.  The clocks of most are the same number, so the sum is made once.
    False: not this case (a mark below 0, a clock before its last update, an array elsewhere): the caller goes mark by mark."""
    import numpy as np

    M = _MARKS
    if M["L"] is not L or M["n"] < n:                    # the list only ever grows: its float32 copy is made longer by what is new
        old = M["a"][:M["n"]] if M["L"] is L else np.zeros(0, np.float32)
        M.update(L=L, a=np.concatenate([old, np.asarray(L[len(old):], np.float32)]), n=len(L), sum={})
    m = M["a"][at:n]
    try:
        t, last, out = x._timestamp.numpy(), x._timestamp_last_update.numpy(), x._is_outdated.numpy()
    except (AttributeError, RuntimeError):
        return False
    if t.dtype != np.float32 or last.dtype != np.float32 or t.ndim != 1 or not (t.shape == last.shape == out.shape):
        return False
    new = []
    for v in t:
        k = (at, n, v.tobytes())
        r = M["sum"].get(k)
        if r is None:
            if m.min() < 0 or not np.isfinite(v):
                return False
            if len(M["sum"]) > 4096:
                M["sum"].clear()
            r = M["sum"][k] = np.add.accumulate(np.concatenate([np.array([v], np.float32), m]), dtype=np.float32)[-1]
        new.append(r)
    new = np.asarray(new, np.float32)
    if not (new >= last).all():
        return False
    t[:] = new
    out[:] = True
    R["sensor_marks"]["at_once"] = R["sensor_marks"].get("at_once", 0) + 1
    return True


def _catch_up(x, d):
    """Apply the marks sensor x has not seen, in order, by the update function before this file's."""
    L, at = d["_h3_L"], d["_h3_at"]
    n = len(L)
    if at != n:
        if n - at < 32 or not _marks_at_once() or not _apply_at_once(x, L, at, n):
            U0 = _SB["U0"]
            for i in range(at, n):
                U0(x, L[i], False)
        R["sensor_marks"]["replayed"] += n - at
        d["_h3_at"] = n


def _sensor_patch():
    """SensorBase's update / outdated / reset first apply the marks the sensor has not seen (once per process)."""
    if _SB["done"]:
        return
    from isaaclab.sensors.sensor_base import SensorBase

    U0, O0, Z0 = SensorBase.update, SensorBase._update_outdated_buffers, SensorBase.reset
    _SB["U0"] = U0
    st = R["sensor_marks"]

    def catch(x, d):
        _catch_up(x, d)
        g = d.get("_h3_ghost")
        if g is not None:
            st["compared"] += 1
            if not g.same(x):
                st["mismatches"] += 1

    def resync(d, x):
        if d.get("_h3_ghost") is not None:
            d["_h3_ghost"] = _Ghost(x)

    def update(self, dt, force_recompute=False):
        d = self.__dict__
        if "_h3_L" in d:
            catch(self, d)
            r = U0(self, dt, force_recompute)
            resync(d, self)
            return r
        return U0(self, dt, force_recompute)

    def outdated(self):
        d = self.__dict__
        if "_h3_L" in d:
            catch(self, d)
            r = O0(self)
            resync(d, self)
            return r
        return O0(self)

    def reset(self, env_ids=None, env_mask=None):
        d = self.__dict__
        if "_h3_L" in d:
            full = env_ids is None and env_mask is None
            if not full and env_mask is not None and env_ids is None:
                try:
                    import numpy as np

                    m = env_mask.numpy() if hasattr(env_mask, "numpy") else np.asarray(env_mask)
                    full = bool(np.asarray(m).all())
                except Exception:  # noqa: BLE001
                    full = False
            if full and d.get("_h3_ghost") is None:          # the reset writes every field the marks change, in every env
                st["dropped"] += len(d["_h3_L"]) - d["_h3_at"]
                d["_h3_at"] = len(d["_h3_L"])
            else:
                catch(self, d)
            r = Z0(self, env_ids, env_mask)
            resync(d, self)
            return r
        return Z0(self, env_ids, env_mask)

    SensorBase.update, SensorBase._update_outdated_buffers, SensorBase.reset = update, outdated, reset
    _SB["done"] = True


class SensorMarks:
    def __init__(self):
        self.L, self.of, self.n, self.eager, self.lazy = [], None, -1, [], []
        self.shadow = _shadow()
        _sensor_patch()

    def _classify(self, sensors):
        self.of, self.n = sensors, len(sensors)
        self.eager, self.lazy = [], []
        for x in sensors.values():
            d = x.__dict__
            if "_h3_L" in d and d["_h3_L"] is not self.L:           # a sensor of an earlier list: its marks first
                _catch_up(x, d)
                d.pop("_h3_L")
                d.pop("_h3_at")
                d.pop("_h3_ghost", None)
            if _sensor_ok(x):
                if "_h3_L" not in d:
                    d["_h3_L"], d["_h3_at"] = self.L, len(self.L)
                    if self.shadow:
                        d["_h3_ghost"] = _Ghost(x)
                self.lazy.append(x)
            else:
                if "_h3_L" in d:
                    _catch_up(x, d)
                    d.pop("_h3_L")
                    d.pop("_h3_at")
                    d.pop("_h3_ghost", None)
                self.eager.append(x)
        R["sensor_marks"]["lazy"], R["sensor_marks"]["eager"] = len(self.lazy), len(self.eager)

    def mark(self, owed, sensors):
        if sensors is not self.of or len(sensors) != self.n:
            self._classify(sensors)
        for x in self.eager:
            x.update(owed, force_recompute=False)
        self.L.append(owed)
        R["sensor_marks"]["marks"] += 1
        if self.shadow:
            U0 = _SB["U0"]
            for x in self.lazy:
                g = x.__dict__.get("_h3_ghost")
                if g is not None:
                    U0(g, owed, False)


def _composer_patch():
    """A force composer that changes one of its flags puts its object back in the write loop (once per process)."""
    if _SB.get("wc"):
        return
    from isaaclab.utils.wrench_composer import WrenchComposer

    base = WrenchComposer.__setattr__
    names = ("_active", "_dirty", "_pf_clean")

    def __setattr__(self, k, v):
        base(self, k, v)
        if k in names:
            t = self.__dict__.get("_h3_touch")
            if t is not None:
                t[0].add(t[1])

    WrenchComposer.__setattr__ = __setattr__
    _SB["wc"] = True


def _quiet(o) -> bool:
    """Isaac Lab's rigid object write does nothing for this object now (no force to apply; the build's exact reset returns at once)."""
    i, p = o._instantaneous_wrench_composer, o._permanent_wrench_composer
    return (not p._active) and (not i._active) and (not i._dirty) and bool(i.__dict__.get("_pf_clean"))


class Batch:
    """Setting batch for one scene: sensor marks, rigid object writes, rigid object clocks."""

    def __init__(self, env):
        import sys

        from isaaclab_physx.assets.rigid_object.rigid_object import RigidObject
        from isaaclab_physx.assets.rigid_object.rigid_object_data import RigidObjectData

        self.env, self.sc = env, env.scene
        self.shadow = _shadow()
        self.marks = SensorMarks()
        sc = self.sc
        self.table = sc._rigid_objects
        self.order = list(self.table.values())
        self.plain = [o for o in self.order if type(o).write_data_to_sim is RigidObject.write_data_to_sim and "write_data_to_sim" not in o.__dict__
                      and type(o).update is RigidObject.update and "update" not in o.__dict__
                      and getattr(type(o.data), "update", None) is RigidObjectData.update and "update" not in o.data.__dict__]
        plain_ids = {id(o) for o in self.plain}
        self.pos = {id(o): i for i, o in enumerate(self.order)}
        self.always = [o for o in self.order if id(o) not in plain_ids]
        self.byid = {id(o): o for o in self.plain}
        self.dirty = set(self.byid)
        pp = next((m for k, m in list(sys.modules.items()) if k.endswith("chemlab_embodied.perf_profile")), None)
        self.pf = "wrench" in ((getattr(pp, "_STATE", None) or {}).get("paths") or set())
        _composer_patch()
        for o in self.plain:
            for c in (o._instantaneous_wrench_composer, o._permanent_wrench_composer):
                c.__dict__["_h3_touch"] = (self.dirty, id(o))
        R["rigid_write"]["objects"] = len(self.plain)
        self.write_installed = self._install_write() if self.pf else "not installed: the build's exact composer reset is not on"
        self.clock = self._install_clock()
        try:
            self.actuators = install_actuators()["actuators"]
        except Exception as exc:  # noqa: BLE001 - Isaac Lab's actuator step stays
            self.actuators = f"not installed ({type(exc).__name__}: {exc})"[:300]

    def info(self) -> dict:
        return {"sensors_lazy": len(self.marks.lazy), "rigid_objects": len(self.order), "rigid_plain": len(self.plain),
                "rigid_write": self.write_installed, "rigid_clocks": self.clock, "actuators": self.actuators}

    # ---- rigid object writes
    def _install_write(self):
        """Isaac Lab's scene write at the bottom of the lab's wrapper chain is replaced by the same loops with the quiet rigid objects
        left out (the lab's wrappers above it are untouched)."""
        sc = self.sc
        from isaaclab.scene.interactive_scene import InteractiveScene

        f0 = InteractiveScene.write_data_to_sim
        top = sc.__dict__.get("write_data_to_sim")
        cell = _cell_of(top, lambda v: getattr(v, "__func__", None) is f0 and getattr(v, "__self__", None) is sc) if top is not None else None
        me = self
        stick = stick_part(f0)

        def write_data_to_sim():
            if stick is not None:                                      # the build's per-step rule of lids held by friction (phys1214_gravity)
                stick(sc)
            for a in sc._articulations.values():
                a.write_data_to_sim()
            for x in sc._deformable_objects.values():
                x.write_data_to_sim()
            me.rigid_write()
            for x in sc._surface_grippers.values():
                x.write_data_to_sim()
            for x in sc._rigid_object_collections.values():
                x.write_data_to_sim()

        write_data_to_sim._h3 = True
        if cell is not None:
            cell.cell_contents = write_data_to_sim
            return "in the lab's chain"
        if top is None:
            sc.write_data_to_sim = write_data_to_sim
            return "scene"
        return "not found (the scene's own write stays)"

    def rigid_write(self):
        st = R["rigid_write"]
        st["steps"] += 1
        sc = self.sc
        if sc._rigid_objects is not self.table:
            for o in sc._rigid_objects.values():                   # the scene's table was changed: the plain loop
                o.write_data_to_sim()
            return
        if self.shadow:
            for o in self.order:
                if id(o) in self.byid and id(o) not in self.dirty:
                    st["compared"] += 1
                    if not _quiet(o):
                        st["mismatches"] += 1
                o.write_data_to_sim()
            self._settle()
            return
        todo = self.always + [self.byid[i] for i in self.dirty]
        if len(todo) > 1:
            pos = self.pos
            todo.sort(key=lambda o: pos[id(o)])
        for o in todo:
            o.write_data_to_sim()
        st["called"] += len(todo)
        st["skipped"] += len(self.order) - len(todo)
        self._settle()

    def _settle(self):
        if self.dirty:
            for i in [i for i in self.dirty if _quiet(self.byid[i])]:
                self.dirty.discard(i)

    # ---- rigid object clocks
    def _install_clock(self):
        self.TL = []
        n = 0
        for o in self.plain:
            d = o.data
            cls = type(d)
            if cls.__dict__.get("_h3_lazy"):
                v = d._sim_timestamp                                # an earlier list: its steps first
            else:
                lz = _SB.setdefault("lazy_cls", {})
                if cls not in lz:
                    lz[cls] = _lazy_class(cls)
                v = d.__dict__.pop("_sim_timestamp")
                d.__class__ = lz[cls]
            dd = d.__dict__
            dd["_h3_ts"], dd["_h3_L"], dd["_h3_at"] = v, self.TL, 0
            if self.shadow:
                dd["_h3_eager"] = v
            else:
                dd.pop("_h3_eager", None)
            n += 1
        lazy_ids = {id(o) for o in self.plain}
        self.rest = {k: o for k, o in self.table.items() if id(o) not in lazy_ids}
        R["rigid_time"]["objects"] = n
        return n

    def scene_update(self, dt):
        """The scene's update with the lazy clocks advanced once (every other asset as before)."""
        sc = self.sc
        allr = sc._rigid_objects
        if allr is not self.table:
            return sc.update(dt=dt)
        sc._rigid_objects = self.rest
        try:
            sc.update(dt=dt)
        finally:
            sc._rigid_objects = allr
        self.TL.append(dt)
        R["rigid_time"]["steps"] += 1
        if self.shadow:
            for o in self.plain:
                o.data.__dict__["_h3_eager"] += dt


def _lazy_class(cls):
    st = R["rigid_time"]

    def _get(self):
        d = self.__dict__
        L, at = d["_h3_L"], d["_h3_at"]
        n = len(L)
        if at != n:
            ts = d["_h3_ts"]
            for i in range(at, n):
                ts += L[i]
            d["_h3_ts"], d["_h3_at"] = ts, n
            st["replayed"] += n - at
        if "_h3_eager" in d:
            st["compared"] += 1
            if d["_h3_eager"] != d["_h3_ts"]:
                st["mismatches"] += 1
        return d["_h3_ts"]

    def _set(self, v):
        d = self.__dict__
        d["_h3_ts"], d["_h3_at"] = v, len(d["_h3_L"])
        if "_h3_eager" in d:
            d["_h3_eager"] = v

    return type(cls.__name__, (cls,), {"_sim_timestamp": property(_get, _set), "_h3_lazy": True, "__module__": cls.__module__,
                                        "__qualname__": cls.__qualname__})


def stick_part(f0):
    """The build wraps the class's own scene write with one physics step of its friction element (phys1214_gravity stick_step: a lid / slide a
    hand or a command leaves somewhere stays there).  Taking f0's place without it left those joints' springs at the target of the start: the
    DR6000's lid, opened by the lab's command, was pulled shut again.  -> that step alone (the wrapper with nothing under it), None without it."""
    import types

    if not getattr(f0, "_phys1214_stick", False) or "orig" not in f0.__code__.co_freevars:
        return None
    cells = tuple(types.CellType(lambda *a, **k: None) if n == "orig" else c for n, c in zip(f0.__code__.co_freevars, f0.__closure__))
    return types.FunctionType(f0.__code__, f0.__globals__, f0.__name__, f0.__defaults__, cells)


def _cell_of(fn, pred, depth=16):
    """The closure cell in fn's wrapper chain whose content satisfies pred."""
    seen, todo = set(), [(fn, 0)]
    while todo:
        f, dd = todo.pop(0)
        f = getattr(f, "__func__", f)
        if id(f) in seen or dd > depth or getattr(f, "__closure__", None) is None:
            continue
        seen.add(id(f))
        for c in f.__closure__:
            try:
                v = c.cell_contents
            except ValueError:
                continue
            if pred(v):
                return c
            if callable(v):
                todo.append((v, dd + 1))
    return None


# ------------------------------------------------------------------------------------------------------------------ batch: actuators
_AM = {"done": False, "calls": 0, "fused": 0, "groups": 0, "compared": 0, "mismatches": 0, "plain": 0,
       "fast": 0, "fast_plans": 0, "fast_not_for": 0, "fast_compared": 0, "fast_mismatches": 0, "fast_mode": "off"}
R["actuators"] = _AM


def _np(x):
    w = getattr(x, "warp", None)
    if w is not None:
        return w.numpy()
    if hasattr(x, "detach"):
        return x.detach().numpy()
    return x.numpy()


def install_actuators(cls=None) -> dict:
    """batch, actuators.  Isaac Lab's actuator step for an articulation whose groups are all implicit (the drive is PhysX's): per
    group it builds an action object, slices the three targets and the joint state with torch, computes the reported effort
    (stiffness x position error + damping x velocity error + feed-forward, clipped to the limit) and copies seven arrays into the
    articulation's buffers - about 75 us of Python per group, ~45 groups of resting instruments per physics step.  Here the same
    arithmetic (the same float32 element operations in the same order) runs on NumPy views of the same buffers, all groups of the
    articulation in one pass; the targets sent to PhysX are copied as before.  Any other actuator kind, a non-CPU device or another
    dtype: Isaac Lab's (the build's) code.  Proof mode: the code before runs and every array it leaves is compared with this one's."""
    if _AM["done"]:
        return {"actuators": "already"}
    import numpy as np
    import torch
    from isaaclab.actuators.actuator_base import ActuatorBase
    from isaaclab.actuators.actuator_pd import ImplicitActuator

    if cls is None:
        from isaaclab_physx.assets.articulation.articulation import Articulation as cls
    Articulation = cls
    a0 = Articulation._apply_actuator_model
    shadow = _shadow()
    f32 = np.float32

    def plan(self):
        """(groups [(actuator, index array, start, end)], all indices) or None (not all implicit / overlapping groups / not CPU)."""
        if "cpu" not in str(self.device):
            return None
        out, cols, n = [], [], 0
        for act in self.actuators.values():
            if type(act).compute is not ImplicitActuator.compute or type(act)._clip_effort is not ActuatorBase._clip_effort:
                return None
            ji = act.joint_indices
            if ji == slice(None) or ji is None:
                ji = self._ALL_JOINT_INDICES
            ix = np.array(_np(ji), copy=True).reshape(-1)
            out.append((act, ix, n, n + ix.shape[0]))
            cols.append(ix)
            n += ix.shape[0]
        if not out:
            return None
        allx = np.concatenate(cols)
        if np.unique(allx).shape[0] != allx.shape[0]:
            return None                                     # groups that share a joint: the per-group order matters, Isaac Lab's code
        return out, allx

    def view(V, x):
        """A NumPy view of a buffer, kept while it is the same object over the same memory (its values are always the live ones)."""
        if isinstance(x, torch.Tensor):
            w, ptr = x, x.data_ptr()
        else:
            w = getattr(x, "warp", None)
            if w is None:
                if getattr(x, "ptr", None) is None or not hasattr(x, "shape"):
                    return _np(x)
                w = x                                       # a plain warp array (the three '..._target_sim' buffers): kept too
            ptr = w.ptr
        e = V.get(id(x))
        if e is not None and e[0] is x and e[1] is w and e[2] == ptr and e[3].shape == tuple(w.shape):
            return e[3]
        a = x.detach().numpy() if isinstance(x, torch.Tensor) else w.numpy()
        V[id(x)] = (x, w, ptr, a)
        return a

    def fused(self, pk, write=True):
        pl, allx = pk
        D = self._data
        V = self.__dict__.setdefault("_h3_views", {})
        if len(V) > 256:
            V.clear()
        TP, TV, TE = view(V, D.joint_pos_target), view(V, D.joint_vel_target), view(V, D.joint_effort_target)
        JP, JV = view(V, D.joint_pos), view(V, D.joint_vel)
        if TP.dtype != f32 or TV.dtype != f32 or TE.dtype != f32 or JP.dtype != f32 or JV.dtype != f32:
            return None
        sts, dms, lims = [], [], []
        for act, _ix, _a, _b in pl:
            st, dm, lim = act.stiffness, act.damping, act.effort_limit
            if not (isinstance(st, torch.Tensor) and isinstance(dm, torch.Tensor) and isinstance(lim, torch.Tensor)) or \
                    st.dtype != torch.float32 or dm.dtype != torch.float32 or lim.dtype != torch.float32:
                return None
            sts.append(view(V, st))
            dms.append(view(V, dm))
            lims.append(view(V, lim))
        one = len(pl) == 1
        S = sts[0] if one else np.concatenate(sts, axis=1)
        DM = dms[0] if one else np.concatenate(dms, axis=1)
        LIM = lims[0] if one else np.concatenate(lims, axis=1)
        tp, tv, te, jp, jv = TP[:, allx], TV[:, allx], TE[:, allx], JP[:, allx], JV[:, allx]
        ce = S * (tp - jp) + DM * (tv - jv) + te            # ImplicitActuator.compute, element by element in float32
        ae = np.minimum(np.maximum(ce, -LIM), LIM)          # ActuatorBase._clip_effort: torch.clip(effort, -limit, limit)
        res = []
        for act, ix, a, b in pl:
            if one:
                res.append((act, ix, tp, tv, te, ce, ae))
            else:
                res.append((act, ix, tp[:, a:b], tv[:, a:b], te[:, a:b], np.ascontiguousarray(ce[:, a:b]), np.ascontiguousarray(ae[:, a:b])))
        if write:
            view(V, self._joint_pos_target_sim)[:, allx] = tp
            view(V, self._joint_vel_target_sim)[:, allx] = tv
            view(V, self._joint_effort_target_sim)[:, allx] = te
            view(V, D.computed_torque)[:, allx] = ce
            view(V, D.applied_torque)[:, allx] = ae
            GR, SV = D.gear_ratio, D.soft_joint_vel_limits
            for act, ix, _tp, _tv, _te, ce_g, ae_g in res:
                act.computed_effort = torch.from_numpy(ce_g)
                act.applied_effort = torch.from_numpy(ae_g)
                gr, vl = getattr(act, "gear_ratio", None), act.velocity_limit
                if gr is not None:
                    view(V, GR)[:, ix] = gr if isinstance(gr, np.ndarray) else view(V, gr)
                if vl is not None:
                    view(V, SV)[:, ix] = vl if isinstance(vl, np.ndarray) else view(V, vl)
        return res

    # ---- 12-21, setting act_fast: the same step from a plan kept per articulation ------------------------------------------------
    # fused() above spends most of its ~100 us per articulation (38 of them in the lab-1 room, measured 12-21) on finding its
    # buffers again (19 lookups), on ten index-array gathers / scatters and on two per-group scatters of constants.  Here the
    # buffers are found once and only checked (same object, same memory) at each call; the arithmetic runs on whole arrays in joint
    # order (the same float32 element operations in the same order per element); a group whose joints are one run is written as a
    # slice.  For an articulation whose groups cover every joint exactly once and whose buffers are float32 arrays of one shape;
    # any other: fused().  'shadow': after it the code before (a0) runs and every array / tensor both leave is compared.
    from .fastpaths import setting as _setting

    _v = _setting("act_fast")
    FAST = "off" if (_v == "0" or shadow) else ("shadow" if _v == "shadow" else "on")
    _AM["fast_mode"] = FAST

    def _buf(x):
        """(object, the array whose memory is checked or None for a tensor, pointer, NumPy view, plain warp array?) or None."""
        if isinstance(x, torch.Tensor):
            return (x, None, x.data_ptr(), x.detach().numpy(), False) if x.device.type == "cpu" else None
        w = getattr(x, "warp", None)
        raw = w is None
        if raw:
            if getattr(x, "ptr", None) is None or not hasattr(x, "shape"):
                return None
            w = x
        return (x, w, w.ptr, w.numpy(), raw)

    def _sources(self):
        D = self._data                                      # (read in fused()'s order: targets, state, gains, outputs)
        return D, (D.joint_pos_target, D.joint_vel_target, D.joint_effort_target, D.joint_pos, D.joint_vel)

    def _outputs(self, D):
        return (D.computed_torque, D.applied_torque, D.gear_ratio, D.soft_joint_vel_limits,
                self._joint_pos_target_sim, self._joint_vel_target_sim, self._joint_effort_target_sim)

    def fast_plan(self, pk, xs, ys):
        pl, allx = pk
        J = int(allx.shape[0])
        bufs = [_buf(x) for x in xs + ys]
        if any(b is None for b in bufs):
            return None
        arrs = [b[3] for b in bufs]
        shape = arrs[0].shape
        if len(shape) != 2 or shape[1] != J or any(a.dtype != f32 or a.shape != shape for a in arrs):
            return None
        rng = np.arange(J)
        if not np.array_equal(np.sort(allx), rng):
            return None                                     # a joint without a group: fused()
        ident = bool(np.array_equal(allx, rng))
        inv = np.empty(J, dtype=np.intp)
        inv[allx] = rng
        groups, sts, dms, lims = [], [], [], []
        for act, ix, a, b in pl:
            g = [act, a, b, slice(int(ix[0]), int(ix[-1]) + 1) if bool((np.diff(ix) == 1).all()) else ix]
            for t in (act.stiffness, act.damping, act.effort_limit):
                if not isinstance(t, torch.Tensor) or t.dtype != torch.float32 or t.device.type != "cpu" or tuple(t.shape) != (shape[0], b - a):
                    return None
                g += [t, t.data_ptr(), t.detach().numpy()]
            for t in (getattr(act, "gear_ratio", None), act.velocity_limit):
                if t is None:
                    g += [None, 0, None]
                elif isinstance(t, torch.Tensor) and t.device.type == "cpu":
                    g += [t, t.data_ptr(), t.detach().numpy()]
                else:
                    return None
            groups.append(g)
            sts.append(g[6])
            dms.append(g[9])
            lims.append(g[12])
        return (bufs, arrs, groups, sts, dms, lims, ident, inv, len(groups) == 1, allx)

    def fast(self, pk):
        """True: done.  False: not for this articulation (fused() does it)."""
        d = self.__dict__
        D, xs = _sources(self)
        F = d.get("_h3_fast")
        if F is not None and F[0] is pk:
            F = F[1]
            if F is None:
                return False
            ok = True
            i = 0
            bufs = F[0]
            for x in xs:
                e = bufs[i]
                i += 1
                w = e[1]
                if x is not e[0] or (x.data_ptr() != e[2] if w is None else ((x if e[4] else x.warp) is not w or w.ptr != e[2])):
                    ok = False
                    break
            if ok:
                for g in F[2]:
                    act = g[0]
                    st, dm, lim, gr, vl = act.stiffness, act.damping, act.effort_limit, getattr(act, "gear_ratio", None), act.velocity_limit
                    if st is not g[4] or dm is not g[7] or lim is not g[10] or gr is not g[13] or vl is not g[16] \
                            or st.data_ptr() != g[5] or dm.data_ptr() != g[8] or lim.data_ptr() != g[11] \
                            or (gr is not None and gr.data_ptr() != g[14]) or (vl is not None and vl.data_ptr() != g[17]):
                        ok = False
                        break
            if ok:
                for x in _outputs(self, D):
                    e = bufs[i]
                    i += 1
                    w = e[1]
                    if x is not e[0] or (x.data_ptr() != e[2] if w is None else ((x if e[4] else x.warp) is not w or w.ptr != e[2])):
                        ok = False
                        break
            if not ok:
                F = None
        else:
            F = None
        if F is None:
            F = fast_plan(self, pk, xs, _outputs(self, D))
            d["_h3_fast"] = (pk, F)
            _AM["fast_plans"] += 1
            if F is None:
                _AM["fast_not_for"] += 1
                return False
        _bufs, arrs, groups, sts, dms, lims, ident, inv, one, allx = F
        TP, TV, TE, JP, JV, CT, AT, GR, SV, SP, SVT, SE = arrs
        if one:
            S, DM, LIM = sts[0], dms[0], lims[0]
        else:
            S, DM, LIM = np.concatenate(sts, axis=1), np.concatenate(dms, axis=1), np.concatenate(lims, axis=1)
        if not ident:
            S, DM, LIM = S[:, inv], DM[:, inv], LIM[:, inv]
        ce = S * (TP - JP) + DM * (TV - JV) + TE            # ImplicitActuator.compute, element by element in float32
        ae = np.minimum(np.maximum(ce, -LIM), LIM)          # ActuatorBase._clip_effort
        np.copyto(SP, TP)
        np.copyto(SVT, TV)
        np.copyto(SE, TE)
        np.copyto(CT, ce)
        np.copyto(AT, ae)
        if not ident:
            ce, ae = ce[:, allx], ae[:, allx]
        for g in groups:
            act = g[0]
            if one:
                act.computed_effort = torch.from_numpy(ce)
                act.applied_effort = torch.from_numpy(ae)
            else:
                a, b = g[1], g[2]
                act.computed_effort = torch.from_numpy(np.ascontiguousarray(ce[:, a:b]))
                act.applied_effort = torch.from_numpy(np.ascontiguousarray(ae[:, a:b]))
            if g[15] is not None:
                GR[:, g[3]] = g[15]
            if g[18] is not None:
                SV[:, g[3]] = g[18]
        return True

    def fast_checked(self):
        """Proof mode of act_fast: what fast() left against what the code before leaves (it runs second and is what stays)."""
        F = self.__dict__["_h3_fast"][1]
        mine = [a.copy() for a in F[1][5:]] + [_np(t).copy() for g in F[2] for t in (g[0].computed_effort, g[0].applied_effort)]
        a0(self)
        D = self._data
        now = [_np(x) for x in _outputs(self, D)] + [_np(t) for g in F[2] for t in (g[0].computed_effort, g[0].applied_effort)]
        _AM["fast_compared"] += 1
        if len(mine) != len(now) or any(a.shape != b.shape or a.dtype != b.dtype or a.tobytes() != np.ascontiguousarray(b).tobytes()
                                        for a, b in zip(mine, now)):
            _AM["fast_mismatches"] += 1

    def apply_model(self):
        _AM["calls"] += 1
        d = self.__dict__
        pk = d.get("_h3_plan")
        if pk is None or pk[0] is not self.actuators or len(pk[3]) != len(self.actuators) or \
                any(a is not b for a, b in zip(self.actuators.values(), pk[3])):
            p_ = plan(self)
            pk = d["_h3_plan"] = (self.actuators, None, p_, list(self.actuators.values()))
        pl = pk[2]
        if pl is None:
            _AM["plain"] += 1
            return a0(self)
        if shadow:
            mine = fused(self, pl, write=False)
            a0(self)
            if mine is not None:
                D = self._data
                bad = False
                for act, idx, tp, tv, te, ce, ae in mine:
                    for got, want in ((_np(self._joint_pos_target_sim)[:, idx], tp), (_np(self._joint_vel_target_sim)[:, idx], tv),
                                      (_np(self._joint_effort_target_sim)[:, idx], te), (_np(D.computed_torque)[:, idx], ce),
                                      (_np(D.applied_torque)[:, idx], ae), (_np(act.computed_effort), ce), (_np(act.applied_effort), ae)):
                        if got.shape != want.shape or got.tobytes() != np.ascontiguousarray(want).tobytes():
                            bad = True
                _AM["compared"] += 1
                _AM["mismatches"] += int(bad)
            return None
        if FAST != "off" and fast(self, pl):
            _AM["fast"] += 1
            if FAST == "shadow":
                fast_checked(self)
            return None
        if fused(self, pl) is None:
            _AM["plain"] += 1
            return a0(self)
        _AM["fused"] += 1
        _AM["groups"] += len(pl[0])
        return None

    apply_model._h3_orig = a0
    Articulation._apply_actuator_model = apply_model
    _AM["done"] = True
    return {"actuators": "shadow" if shadow else ("fused per articulation" + ("" if FAST == "off" else f", kept plan {FAST}"))}
