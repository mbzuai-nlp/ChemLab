"""Exact idle fast paths for the lab's per-physics-step parts.  Speed only: every state the lab keeps and every write
to the simulator is the one the lab's own code makes; nothing of a build file, a rule, a threshold or the physics changes.

Why: host2 runs the lab at the body's physics rate (120 / 200 Hz), so a part of the lab that works through every cap of the scene
before every physics step costs 2 - 3.3 times what it costs at the lab's own 60 Hz.  Measured (rua/host2/checks/SUMMARY.json an earlier check):
the cap hold (matterix_tasks.chemlab_embodied.cap_hold, a wrapper of env.scene.write_data_to_sim) took half of the wall time of a
physics step in a 94-cap scene while no hand gripped any cap.

cap hold, idle cap: cap_hold.install's ``drive(sem)`` is called for every ScrewCap before every physics step.  For a cap whose grip
flag is off (``sem._grip``, set by the lab's own cap rule), with no hold on / latched-off release / pad stop in its state, drive()
reads poses, computes the capture zone, finds nothing to do and returns; the only things it changes are entries of its own state
dict (fp_prev, prev_on, ucarry, latched, uc_said), and for an idle cap their new values are known without the arithmetic.  The
fast path leaves exactly those values (below, ``idle_apply``).  The reads of the
cap's arm and hand frame (``sem._robot.data.joint_pos``, ``sem._ee.data.target_pos_w / target_quat_w``) are still made when those
objects are not Isaac Lab's own (a bridge's stand-in may count physics steps in them); Isaac Lab's are lazy reads of the simulator
state and reading them changes nothing.  Every other case (grip on, a hold running, a release, a pad stop set, first call) runs the
lab's drive() untouched.

Proof mode (HOST2_FAST_SHADOW=1): the fast path is not used; for every call that it WOULD take, the state dict is copied, the lab's
drive() runs, and the state it leaves is compared entry by entry (bitwise for tensors) with what the fast path makes of the copy;
simulator writes during such a call are counted.  ``report()`` gives calls / fast / compared / mismatches / writes.

install(env) is called by host2's SimProxy when a body takes the scene over; it is idempotent per scene and returns the report dict.
Settings (SETTINGS below, the one place they are read): HOST2_IDLE_SKIP, HOST2_LAB_EVERY, HOST2_REACH_CACHE, HOST2_REST_SKIP,
HOST2_WHERE_CACHE, HOST2_REST_WATCH, HOST2_BATCH (these two: rua/host2/fastpaths_rest.py), HOST2_RULE_BATCH
(rua/host2/fastpaths_rules.py), HOST2_CAP_TOUCH_ONCE (idle_apply below);
HOST2_FAST=0 gives all of them their 'before' value.  rua/host2/SPEED.md says what each does and what was measured.
"""
from __future__ import annotations

import os

SETTINGS = {
    "drive_sleep": ("HOST2_DRIVE_SLEEP", "0", "0", "allow PhysX to sleep fixed instruments with identical drive targets"),
    "idle_batch": ("HOST2_IDLE_BATCH", "1", "0", "reuse cap and slot body reads, skip unchanged room follow work and cache contact paths"),
    # name: (environment variable, default, value that gives the behaviour before 12-19, what it does)
    "asset_sleep": ("HOST2_ASSET_SLEEP", "1", "0", "per-session cap proximity index, shared hand frames and slot work selection"),
    "idle_skip": ("HOST2_IDLE_SKIP", "1", "0", "lab parts that run before every physics step skip the items no hand is on (cap hold); "
                                               "a body's grip questions are worked out once per contact reading"),
    "lab_every": ("HOST2_LAB_EVERY", "auto", "1", "physics steps per run of the lab's per-step bookkeeping while the scene rests"),
    "hand_read_near_m": ("HOST2_HAND_READ_NEAR_M", "0.30", "0", "a cap nothing grips reads the hands at a physics step only while a hand is "
                                                                 "within this distance; farther, when the lab's rule reads it (env step)"),
    "reach_cache": ("HOST2_REACH_CACHE", "1", "0", "the lab's reach memo is kept in a file between hosts"),
    "rest_skip": ("HOST2_REST_SKIP", "1", "0", "the lab's slot rule and cap rule do not work through items / caps at rest and untouched "
                                               "(overlay part restskip; a build without it: nothing to switch)"),
    "where_cache": ("HOST2_WHERE_CACHE", "1", "0", "reset: two questions the lab's where() asks of the task's spec for every place of every "
                                                   "container are answered once per scene"),
    "rest_watch": ("HOST2_REST_WATCH", "1", "0", "per physics step, the cap parts are not worked through again for caps whose inputs have not "
                                                 "changed (cap rest angles from one pose read of all bodies; the cap hold's joined idle test)"),
    "batch": ("HOST2_BATCH", "1", "0", "one call per kind instead of one per asset: sensor time marks applied when a sensor is read, quiet "
                                       "rigid objects left out of the scene write, rigid object clocks advanced once"),
    "rule_batch": ("HOST2_RULE_BATCH", "1", "0", "perf4: the slot rule's 'has the item moved' test for all items of a rule from one raw read "
                                                 "(one array compare); an instrument's slot poses kept while it rests"),
    "cap_touch_once": ("HOST2_CAP_TOUCH_ONCE", "1", "0", "perf4: an idle cap's stand-in arm and hand frame (one hand reader) are read once per "
                                                         "physics step, not twice"),
    "cap_idle_one": ("HOST2_CAP_IDLE_ONE", "1", "0", "12-22: while a hand holds one cap, every other cap that is idle by its own test takes the short "
                                                     "form (before: the lab's drive and a comparison for each of them at every step)"),
    "snap_reuse": ("HOST2_SNAP_REUSE", "1", "0", "perf4: a verb's container snapshot (collateral baseline / read-out) gives an entry again while "
                                                 "the whole scene's fingerprint is the same bits"),
    "snap_delta": ("HOST2_SNAP_DELTA", "0", "0", "perf6 (12-21 night): a verb's container snapshot gives a container's entry again while "
                                                 "the scene-wide inputs of where() are the same bits, its own pose is, and no container "
                                                 "that moved was within 0.12 m of it (rua/host2/fastpaths_perf6.py)"),
    "room_keep": ("HOST2_ROOM_KEEP", "0", "0", "perf6 (12-21 night): lab-task open - the carrier task's text pre-pass runs once per host; a "
                                               "later open of the same carrier puts the gold plug-ins' state after it back; 'shadow' = "
                                               "proof mode (rua/host2/fastpaths_perf6.py)"),
    "slot_batch": ("HOST2_SLOT_BATCH", "0", "0", "perf6 (12-21 night): slot rule, per env step - the rules' stand-in hand reads (frame "
                                                 "sensor + gripper closed test) once per physics state, not once per rule; 'shadow' = "
                                                 "proof mode (rua/host2/fastpaths_perf6.py, used in activity.SlotActivity.held)"),
    "cap_turn_memo": ("HOST2_CAP_TURN_MEMO", "1", "0", "perf5: the cap hand's turn angle is worked out on the hand rotation it already read "
                                                       "this physics step (the hand interface's default turn_angle, same lines)"),
    "where_filter": ("HOST2_WHERE_FILTER", "1", "0", "perf5: where() of an upright, not held container walks only the targets on its level "
                                                     "within max(0.30 m, their tolerance) - the only ones its answer can come from"),
    "cap_defer": ("HOST2_CAP_DEFER", "1", "0", "12-21: cap rule, per env step - the hand reads of an idle cap far from both hands, not moved "
                                               "since its last read, are owed and made (same code, same order) only when something reads "
                                               "that cap's hand; 'shadow' = proof mode on a copy (rua/host2/capdefer.py).  Room proof run "
                                               "12-21: 26608 compares, 0 mismatches; walking 34.2 -> 27.4 ms per physics step"),
    "cap_far": ("HOST2_CAP_FAR", "0", "0", "12-23: the same bookkeeping also leaves out caps that lie off their container, farther from the seat than the thread's zone "
                                          "(1.4 ms a cap and physics step; needs cap_write; capwrite.py 'Caps that are off')"),
    "cap_write": ("HOST2_CAP_WRITE", "1", "0", "12-21: scene write, per physics step - the lab's cap thread-joint / hold bookkeeping "
                                               "only for caps it can change (on, not held, stored state as it would be now: left out); "
                                               "'shadow' = proof mode (rua/host2/capwrite.py)"),
    "step_light": ("HOST2_STEP_LIGHT", "0", "0", "12-23: joint accelerations without a compiled kernel per articulation, instrument states asked for by name, resting "
                                                 "instruments' commands found unchanged before they are staged; 'shadow' = proof mode (rua/host2/steplight.py)"),
    "step_light2": ("HOST2_STEP_LIGHT2", "0", "0", "12-23: kernels' packed arguments kept, seats, slots and caps' states not looked for again where nothing moved; "
                                                   "'shadow' = proof mode (rua/host2/steplight2.py)"),
    "force_rest": ("HOST2_FORCE_REST", "0", "0", "12-24: a bottle whose cap a hand has turned may come to rest again: the zero torque left over from the turn is no longer "
                                                 "handed to the simulator at every step (rua/host2/force_rest.py)"),
    "marks_at_once": ("HOST2_MARKS_AT_ONCE", "0", "0", "12-24: a resting sensor that is read again gets the time marks it missed in one pass, not one call each (the same "
                                                       "bits; rua/host2/fastpaths_rest.py)"),
    "act_fast": ("HOST2_ACT_FAST", "1", "0", "12-21: scene write - the instruments' drive step from a plan kept per articulation "
                                             "(buffers found once and checked, whole-array arithmetic in joint order); 'shadow' = "
                                             "proof mode against the code before (rua/host2/fastpaths_rest.py install_actuators)"),
}


def setting(name: str) -> str:
    """The value of one speed setting.  HOST2_FAST=0 gives every setting its 'before' value (one switch for comparisons)."""
    var, default, before, _what = SETTINGS[name]
    if os.environ.get("HOST2_FAST", "1") == "0":
        return before
    return os.environ.get(var, default)


def active() -> dict:
    """The settings in force, for the host's info / health output and the episode record."""
    out = {n: setting(n) for n in SETTINGS}
    out["all_off"] = os.environ.get("HOST2_FAST", "1") == "0"
    return out


STATE = {"kept": 0, "calls": 0, "fast": 0, "full": 0, "compared": 0, "mismatches": 0, "writes_in_idle": 0, "installed": 0, "notes": [], "first_mismatch": None}


def _find(fn, filename_end, name="write_data_to_sim", depth=12):
    """The function of the wrapper chain under fn whose code lives in a file ending with filename_end (closures are followed)."""
    seen, todo = set(), [(fn, 0)]
    while todo:
        f, d = todo.pop(0)
        f = getattr(f, "__func__", f)
        code = getattr(f, "__code__", None)
        if code is None or id(f) in seen or d > depth:
            continue
        seen.add(id(f))
        if code.co_filename.endswith(filename_end) and code.co_name == name:
            return f
        for c in (f.__closure__ or ()):
            try:
                v = c.cell_contents
            except ValueError:
                continue
            if callable(v):
                todo.append((v, d + 1))
    return None


def _cells(f):
    return dict(zip(f.__code__.co_freevars, f.__closure__ or ()))


def _own(x):
    """True for Isaac Lab's own asset / sensor objects (their data reads are lazy reads of the simulator state)."""
    return type(x).__module__.split(".")[0] in ("isaaclab", "isaaclab_physx", "matterix_assets", "matterix")


def _same(a, b):
    import torch

    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.shape == b.shape and a.dtype == b.dtype and bool(
            ((a == b) | (torch.isnan(a) & torch.isnan(b))).all() if a.is_floating_point() else (a == b).all())
    return a is b or a == b


def install_cap_hold(env) -> dict:
    sc = env.scene
    wd = _find(sc.write_data_to_sim, "chemlab_embodied/cap_hold.py")
    if wd is None:
        return {"cap_hold": "no cap hold in this scene"}
    cells = _cells(wd)
    drive0 = cells["drive"].cell_contents
    if getattr(drive0, "_host2_fast", False):
        return {"cap_hold": "already"}
    dc = _cells(drive0)
    st, genv = dc["st"].cell_contents, dc["env"].cell_contents
    G = drive0.__globals__
    pad_stop, carry = bool(G.get("CAP_PAD_STOP")), bool(G.get("CAP_UNSCREW_CARRY"))
    shadow = os.environ.get("HOST2_FAST_SHADOW") == "1"
    import torch
    dev = genv.device

    def idle(sem, s):
        if getattr(sem, "_cap", None) is None or getattr(sem, "_ee", None) is None or getattr(sem, "_robot", None) is None \
                or getattr(sem, "_grip_ids", None) is None:
            return False                                    # the lab's drive returns at once
        if bool(sem._grip.any()) or bool(s["on"].any()) or bool(s["still"].any()) or bool(s["latched"].any()):
            return False
        if pad_stop:
            ss = s.get("stop_set")
            if ss is None or bool(ss.any()) or s.get("stop") is None:
                return False
        if carry:
            pv, uc = s.get("prev_on"), s.get("ucarry")
            if pv is None or uc is None or pv.shape != sem.on.shape or uc.shape != sem.on.shape or bool(uc.any()):
                return False
        return True

    ONCE = STATE.setdefault("_once", {"on": setting("cap_touch_once") != "0", "kept": 0})
    ONE = setting("cap_idle_one") != "0"

    def _one_reader(rob, ee):
        """(setting cap_touch_once): the arm and the hand frame are stand-ins of one hand reader (host2 CapHand: both read
        data.ch).  Its read is idle_update(): far from every hand it changes nothing; near, it runs update(), which marks the physics
        step - a second read in the same step returns at once.  So the second read is left out."""
        c1, c2 = getattr(getattr(rob, "data", None), "ch", None), getattr(getattr(ee, "data", None), "ch", None)
        return c1 is not None and c1 is c2 and callable(getattr(c1, "idle_update", None))

    def touch(x):
        """A stand-in arm / hand frame (not Isaac Lab's own) may do its once-per-physics-step read inside the first data read of the
        step: that read is made (its ``data.ch.update()`` when it has one - the read without building the row tensors - else the
        properties the lab's drive reads)."""
        d = x.data
        ch = getattr(d, "ch", None)
        u = getattr(ch, "update" if shadow else "idle_update", None) or getattr(ch, "update", None)
        if callable(u):
            u()
            return True
        return False

    def idle_apply(sem, s, synced=False):
        """What the lab's drive() leaves in its state for an idle cap (cap_hold.py: _pad_stop's else branch, the row 3470 block,
        the 'latched' line); the stand-in reads first, in the lab's order."""
        rob, ee = sem._robot, sem._ee
        if not _own(rob) and not touch(rob):
            rob.data.joint_pos                              # noqa: B018 - the read itself (a stand-in may count the step in it)
        if pad_stop:
            s["fp_prev"] = None
        if not _own(ee):
            if ONCE["on"] and not shadow and _one_reader(rob, ee):
                ONCE["kept"] += 1                            # the same hand reader, just read (its second read changes nothing)
            elif not touch(ee):
                ee.data.target_pos_w                        # noqa: B018
                ee.data.target_quat_w                       # noqa: B018
        elif float(getattr(getattr(ee, "cfg", None), "update_period", 0.0) or 0.0) != 0.0:
            ee.data.target_pos_w                            # noqa: B018 (a sensor with an update period refreshes when it is read)
            ee.data.target_quat_w                           # noqa: B018
        if carry and not synced:
            # the lab's lines (row 3470) with the grip off: prev_on = the cap's 'on' now; ucarry = (ucarry | (prev_on & ~on & grip))
            # & grip & ~on = all False, which it is (idle() asked); so only a changed 'on' is copied
            on_ = sem.on.to(dev)
            if not torch.equal(s["prev_on"], on_):
                s["prev_on"] = on_.clone()
            if s.get("uc_said"):
                s["uc_said"] = False
        # (the lab's 'latched = latched & grip' = all False, which it is: idle() asked)

    caps_cell = cells["caps"]
    R = {"at": -1, "all": False, "sync": False}
    from . import fastpaths_rest as _FR

    J = {"on": setting("rest_watch") != "0", "views": {}, "off": False}
    JS = _FR.R["caphold_joined"]
    import numpy as _np

    def _v(t):
        """A NumPy view (shared memory: it follows every in-place change) of a CPU bool tensor, kept while it is the same object."""
        e = J["views"].get(id(t))
        if e is None or e[0] is not t:
            if t.dtype != torch.bool or t.device.type != "cpu":
                raise TypeError("not a CPU bool tensor")
            e = J["views"][id(t)] = (t, t.reshape(-1).numpy())
        return e[1]

    def joined_np(caps):
        """round_start's answer from NumPy views of the same tensors: the same booleans and the same 'prev_on equals on'."""
        cols, pv, on = [], [], []
        said = False
        for sem in caps:
            s = st.get(id(sem))
            if s is None or getattr(sem, "_cap", None) is None or getattr(sem, "_ee", None) is None \
                    or getattr(sem, "_robot", None) is None or getattr(sem, "_grip_ids", None) is None:
                return False, False
            cols += (_v(sem._grip), _v(s["on"]), _v(s["still"]), _v(s["latched"]))
            if pad_stop:
                ss = s.get("stop_set")
                if ss is None or s.get("stop") is None:
                    return False, False
                cols.append(_v(ss))
            if carry:
                p0, uc = s.get("prev_on"), s.get("ucarry")
                if p0 is None or uc is None or p0.shape != sem.on.shape or uc.shape != sem.on.shape:
                    return False, False
                cols.append(_v(uc))
                pv.append(_v(p0))
                on.append(_v(sem.on))
                said = said or bool(s.get("uc_said"))
        if cols and bool(_np.concatenate(cols).any()):
            return False, False
        return True, (not carry) or (not said and bool(_np.array_equal(_np.concatenate(pv), _np.concatenate(on))))

    from . import steplight2 as _SL2

    joined_np = _SL2.joined(st, pad_stop, carry, joined_np)

    def joined(caps):
        if not J["on"] or J["off"]:
            return round_start(caps)
        JS["tests"] += 1
        try:
            got = joined_np(caps)
        except Exception as exc:  # noqa: BLE001 - another kind of tensor: the test before, from now on
            J["off"] = True
            STATE["notes"].append(f"joined test by views off ({type(exc).__name__}: {exc})"[:200])
            return round_start(caps)
        if len(J["views"]) > 8 * max(1, len(caps)) * 8:
            J["views"].clear()
        if shadow:
            want = round_start(caps)
            JS["compared"] += 1
            if want != got:
                JS["mismatches"] += 1
            return want
        JS["kept"] += 1
        return got

    def round_start(caps):
        """One test for all caps at the first cap of a write: idle()'s conditions with every cap's flags joined (the same booleans,
        asked once), and idle_apply()'s 'prev_on follows on' compared for all at once.  All idle: no lab drive runs in this write,
        so nothing these read changes before the last cap is reached."""
        cols = ([], [], [], [], [], [])
        pv, on = [], []
        said = False
        for sem in caps:
            s = st.get(id(sem))
            if s is None or getattr(sem, "_cap", None) is None or getattr(sem, "_ee", None) is None \
                    or getattr(sem, "_robot", None) is None or getattr(sem, "_grip_ids", None) is None:
                return False, False
            cols[0].append(sem._grip.reshape(-1))
            cols[1].append(s["on"].reshape(-1))
            cols[2].append(s["still"].reshape(-1))
            cols[3].append(s["latched"].reshape(-1))
            if pad_stop:
                ss = s.get("stop_set")
                if ss is None or s.get("stop") is None:
                    return False, False
                cols[4].append(ss.reshape(-1))
            if carry:
                p0, uc = s.get("prev_on"), s.get("ucarry")
                if p0 is None or uc is None or p0.shape != sem.on.shape or uc.shape != sem.on.shape:
                    return False, False
                cols[5].append(uc.reshape(-1))
                pv.append(p0.reshape(-1))
                on.append(sem.on.to(dev).reshape(-1))
                said = said or bool(s.get("uc_said"))
        for c in cols:
            if c and bool(torch.cat(c).any()):
                return False, False
        return True, (not carry) or (not said and torch.equal(torch.cat(pv), torch.cat(on)))

    def copy(s):
        import torch

        return {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in s.items()}

    def drive(sem):
        STATE["calls"] += 1
        s = st.get(id(sem))
        if s is None:
            STATE["full"] += 1
            return drive0(sem)
        if not shadow:
            caps = caps_cell.cell_contents
            at = R["at"]
            if caps and sem is caps[0]:
                R["at"] = 0
                R["all"], R["sync"] = joined(caps)
            elif 0 <= at < len(caps) - 1 and sem is caps[at + 1]:
                R["at"] = at + 1
            else:                                            # not the lab's walk through its caps: each cap is asked by itself
                R["at"], R["all"] = -1, False
            if R["all"]:
                STATE["fast"] += 1
                STATE["kept"] += 1
                return idle_apply(sem, s, R["sync"])
        if shadow:                                           # the joined test of a write, checked against each cap's own
            caps = caps_cell.cell_contents
            at = R["at"]
            if caps and sem is caps[0]:
                R["at"] = 0
                R["all"], R["sync"] = joined(caps)
            elif 0 <= at < len(caps) - 1 and sem is caps[at + 1]:
                R["at"] = at + 1
            else:
                R["at"], R["all"] = -1, False
            if R["all"]:
                STATE["joined"] = STATE.get("joined", 0) + 1
                wrong = not idle(sem, s) or (R["sync"] and carry and (bool(s.get("uc_said")) or not torch.equal(s["prev_on"], sem.on.to(dev))))
                if wrong:
                    STATE["mismatches"] += 1
                    if STATE["first_mismatch"] is None:
                        STATE["first_mismatch"] = {"cap": str(getattr(sem.cfg, "cap", "?")), "keys": ["joined test"], "writes": 0}
        if not idle(sem, s):
            STATE["full"] += 1
            return drive0(sem)
        if not shadow and ONE:                               # a cap that is idle by its own test while another cap is held takes
            STATE["fast"] += 1                               # the short form too (before: the lab's drive AND the comparison, for all 97 other
            STATE["kept"] += 1                               # caps at every step a hand held one: 0.12 s a step instead of 0.03; 222 000 of
            return idle_apply(sem, s)                        # these comparisons on 12-22, no difference)
        mine = copy(s)
        w0 = STATE["_writes"]
        out = drive0(sem)                                    # the lab's own result is the one kept
        idle_apply(sem, mine)
        STATE["compared"] += 1
        STATE["writes_in_idle"] += STATE["_writes"] - w0
        bad = [k for k in set(mine) | set(s) if not _same(mine.get(k), s.get(k))]
        if bad or STATE["_writes"] != w0:
            STATE["mismatches"] += 1
            if STATE["first_mismatch"] is None:
                STATE["first_mismatch"] = {"cap": str(getattr(sem.cfg, "cap", "?")), "keys": sorted(bad), "writes": STATE["_writes"] - w0}
        return out

    drive._host2_fast = True
    cells["drive"].cell_contents = drive
    if shadow:                                               # count simulator writes made while an idle call runs
        STATE.setdefault("_writes", 0)
        for sem in list(cells["caps"].cell_contents):
            for obj, meth in ((getattr(sem, "_cap", None), "write_root_link_velocity_to_sim_index"),
                              (getattr(sem, "_robot", None), "write_joint_position_limit_to_sim_index")):
                f0 = getattr(obj, meth, None) if obj is not None else None
                if f0 is None or getattr(f0, "_host2_count", False):
                    continue

                def counted(*a, _f=f0, **kw):
                    STATE["_writes"] += 1
                    return _f(*a, **kw)

                counted._host2_count = True
                try:
                    setattr(obj, meth, counted)
                except (AttributeError, TypeError):          # noqa: PERF203
                    STATE["notes"].append(f"write counter not set on {type(obj).__name__}.{meth}")
    STATE.setdefault("_writes", 0)
    STATE["installed"] += 1
    return {"cap_hold": "shadow" if shadow else "fast", "caps": len(cells["caps"].cell_contents) if "caps" in cells else None,
            "pad_stop": pad_stop, "unscrew_carry": carry}


# ---- the lab's reach memo, kept between hosts -------------------------------------------------------------------------------------
# The lab's scene_builder keeps a process-wide memo of one pure computation (row 576: _STORAGE_TOP_LIFT_MEMO - for a storage place, an
# item type and a base pose, the lift height at which the lab arm's reach chain closes; the key holds every number and constant that
# goes in).  A new host starts with it empty and fills it during its first episode: measured 12-19, about half of the 240 - 330 s the
# first "where is every container" read of an episode takes is this search.  Here the memo is loaded from / saved to a file, so a
# host starts with what earlier hosts worked out.  Same keys, same values, nothing recomputed differently; the file name carries a
# hash of the lab files the value depends on, so another build never reads it.
_REACH = {"loaded": 0, "saved": 0, "path": None, "thread": None, "memo": None}


def _reach_file(sb):
    import hashlib

    from rua import where as WH

    h = hashlib.sha1()
    d = os.path.dirname(os.path.abspath(sb.__file__))
    for f in ("scene_builder.py", "reach.py", "perf_profile.py", "stations.py", "crosswalk.py", "skills.py"):
        try:
            with open(os.path.join(d, f), "rb") as fh:
                h.update(f.encode() + b"\0" + fh.read())
        except OSError:
            h.update(f.encode() + b"\0missing")
    base = os.environ.get("HOST2_CACHE_DIR") or str(WH.CACHE / "host2")
    return os.path.join(base, f"storage_top_lift_{h.hexdigest()[:16]}.pkl")


def _reach_read(path):
    import pickle

    try:
        with open(path, "rb") as fh:
            d = pickle.load(fh)  # noqa: S301 - our own cache file
        return d if isinstance(d, dict) else {}
    except Exception:  # noqa: BLE001 - no file yet / half-written: start empty
        return {}


def _reach_save():
    import pickle

    memo, path = _REACH["memo"], _REACH["path"]
    if memo is None or path is None:
        return 0
    for _ in range(5):
        try:
            mine = dict(memo)
            break
        except RuntimeError:  # the simulator's thread added an entry meanwhile
            continue
    else:
        return 0
    if len(mine) == _REACH["saved"]:
        return 0
    both = _reach_read(path)
    both.update(mine)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(both, fh, protocol=4)
    os.replace(tmp, path)
    _REACH["saved"] = len(mine)
    return len(both)


def install_reach_memo() -> dict:
    import sys
    import threading
    import time

    sb = next((m for n, m in list(sys.modules.items()) if n.endswith("chemlab_embodied.scene_builder")), None)
    memo = getattr(sb, "_STORAGE_TOP_LIFT_MEMO", None)
    if not isinstance(memo, dict):
        return {"reach_memo": "this build has no reach memo"}
    if _REACH["memo"] is not memo:
        _REACH.update(memo=memo, path=_reach_file(sb), saved=0)
        n0 = len(memo)
        for k, v in _reach_read(_REACH["path"]).items():
            memo.setdefault(k, v)
        _REACH["loaded"] = len(memo) - n0
    if _REACH["thread"] is None:
        def loop():
            while True:
                time.sleep(20.0)
                try:
                    _reach_save()
                except Exception as exc:  # noqa: BLE001 - the cache is optional
                    STATE["notes"].append(f"reach memo not saved: {exc!r}"[:200])
                    return

        _REACH["thread"] = threading.Thread(target=loop, daemon=True, name="host2-reach-memo")
        _REACH["thread"].start()
    return {"reach_memo": {"file": _REACH["path"], "loaded": _REACH["loaded"], "entries": len(memo)}}


SCAN = {"calls": 0, "kept": 0, "compared": 0, "mismatches": 0, "on": True}
_REST = {"mod": None}
WHERE = {"calls": 0, "kept": 0, "compared": 0, "mismatches": 0, "on": False}
WHERE_FUNCS = ("bench_rack_wanted", "quant_wanted")


def _spec_key(scene, args):
    """What the two questions read of the scene's spec, by identity and size: the containers' table, the gold's place list and place
    set (a table that is replaced or changes size gets a new answer), and the positions asked about."""
    sp = scene.spec
    c, l, p = getattr(sp, "containers", None), getattr(sp, "place_locs", None), getattr(sp, "places", None)
    return (id(sp), id(c), -1 if c is None else len(c), id(l), -1 if l is None else len(l), id(p), -1 if p is None else len(p),
            tuple(frozenset(a) for a in args))


def _wanted_memo(f0):
    """f0(scene, ...) -> bool, a walk over scene.spec (every container's start place, every place the gold names): kept per scene."""
    shadow = os.environ.get("HOST2_FAST_SHADOW") == "1"

    def wanted(scene, *args):
        d = getattr(scene, "__dict__", None)
        if not WHERE["on"] or d is None or getattr(scene, "spec", None) is None:
            return f0(scene, *args)
        try:
            k = (f0.__name__,) + _spec_key(scene, args)
        except TypeError:
            return f0(scene, *args)
        memo = d.setdefault("_host2_wanted", {})
        WHERE["calls"] += 1
        if k in memo:
            if shadow:
                WHERE["compared"] += 1
                r = f0(scene, *args)
                if r != memo[k]:
                    WHERE["mismatches"] += 1
                return r
            WHERE["kept"] += 1
            return memo[k]
        r = memo[k] = f0(scene, *args)
        return r

    wanted.__doc__, wanted._host2_fast, wanted._host2_orig = f0.__doc__, True, f0
    return wanted


def install_where_memo() -> dict:
    """reset.  The start snapshot asks the lab where every container is; for each container the lab resolves every
    place position of the world (about 1000 targets), each of those re-reads the scene's holder plan, and the plan asks two
    questions of the task's spec every time: does the gold use the bench tube rack, does it use one of these quant-rack positions
    (layout2_places.bench_rack_wanted / quant_wanted - a walk over every container's start place and every place the gold names;
    a third of the snapshot's time, measured).  The spec is written once, when the scene is made from the task document
    (scene_builder.WorldSpec.from_trace / add_trace), and neither the build nor a host writes those tables afterwards, so the
    answer is kept on the scene object per question and position set; a new scene (every reset) asks again.  Proof mode
    HOST2_FAST_SHADOW=1: the lab's function runs every time and every kept answer is compared."""
    import sys

    lp = next((m for k, m in list(sys.modules.items()) if k.endswith("chemlab_embodied.layout2_places") and hasattr(m, WHERE_FUNCS[0])), None)
    if lp is None:
        return {"where_memo": "no layout2_places in this build"}
    done = 0
    for name in WHERE_FUNCS:
        f0 = getattr(lp, name, None)
        if f0 is None or getattr(f0, "_host2_fast", False):
            continue
        setattr(lp, name, _wanted_memo(f0))
        done += 1
    WHERE["on"] = True
    return {"where_memo": "kept per scene", "where_funcs": done}



def _rest_mod():
    """The lab's rest_skip module of this build (overlay part restskip), or None on a build without the part."""
    import sys

    for k, m in list(sys.modules.items()):
        if k.endswith("chemsim.rest_skip") and hasattr(m, "set_mode"):
            return m
    return None


def install_rest_skip(env) -> dict:
    """the lab layer's rest skip (rest_skip.py of the build: the slot rule and the cap rule leave out what is at rest
    and untouched; the reasoning is there).  The host only sets the mode - on, off by the setting, proof mode with
    HOST2_FAST_SHADOW=1 (nothing skipped, every kept answer compared with the lab's own code) - and puts the lab's wrapper on each
    cap's step."""
    from . import scene as _SC

    RS = _REST["mod"] = _rest_mod()
    if RS is None:
        return {"rest_skip": "this build has no rest skip (overlay part restskip)"}
    on = setting("rest_skip") != "0"
    mode = "off" if not on else ("shadow" if os.environ.get("HOST2_FAST_SHADOW") == "1" else "on")
    RS.set_mode(mode)
    out = {"rest_skip": mode}
    if on:
        out["rest_skip_caps"] = RS.install_caps(env, _SC.semantics_of(env, "ScrewCap"))
    return out



def install_slot_scan(env) -> dict:
    """The lab's slot rule asks, for every item of every instrument at every env step, which of the instrument's slots the item is
    near (SlotAttach._scan_slots: a pure function of the item's pose, the slot poses, the capture radii, the 'loose' and 'blocked'
    rows and the refused seats).  An item that has not moved against slots that have not moved gets the answer of the step before -
    asked of the lab's own function whenever one of those inputs differs by one bit.  Proof mode (HOST2_FAST_SHADOW=1): the lab's
    function runs every time and every kept answer is compared with it."""
    from . import scene as _SC

    sems = _SC.semantics_of(env, "SlotAttach")
    done = 0
    for cls in {type(x) for x in sems}:
        f0 = cls.__dict__.get("_scan_slots")
        if f0 is None or getattr(f0, "_host2_fast", False) or not hasattr(cls, "_all_slot_poses"):
            continue
        cls._scan_slots = _scan_memo(f0)
        done += 1
    SCAN["on"] = True
    return {"slot_scan": "kept for items at rest", "slot_rules": len(sems), "classes": done}


def _scan_memo(f0):
    import torch

    shadow = os.environ.get("HOST2_FAST_SHADOW") == "1"
    eq = torch.equal

    def _scan_slots(self, i, spec, pos, quat, loose):
        if not SCAN["on"]:
            return f0(self, i, spec, pos, quat, loose)
        SCAN["calls"] += 1
        d = self.__dict__
        pose = d["_scan_pose"] if "_scan_pose" in d else self._all_slot_poses()
        d["_scan_pose"] = pose                              # as the lab's function leaves it (one slot-pose read per rule step)
        m = d.get("_host2_scan")
        if m is None:
            m = d["_host2_scan"] = {"seen": None, "sp": None, "sq": None, "cap": None, "items": {}}
        if m["seen"] is not pose[0]:                        # new slot poses (a new rule step): the same as at the last scan?
            sp, sq = pose
            cap = self._capture
            if m["sp"] is None or not (eq(sp, m["sp"]) and eq(sq, m["sq"]) and eq(cap, m["cap"])):
                m["sp"], m["sq"], m["cap"] = sp.clone(), sq.clone(), cap.clone()
                m["items"].clear()
            m["seen"] = sp
        blocked = self._blocked[:, i]
        refused = sorted(x[2] for x in self._seat_refused if x[1] == i)
        o = m["items"].get(i)
        hit = o is not None and eq(pos, o[0]) and eq(quat, o[1]) and eq(loose, o[2]) and eq(blocked, o[3]) and refused == o[4]
        if hit and not shadow:
            SCAN["kept"] += 1
            return list(o[5])
        out = f0(self, i, spec, pos, quat, loose)
        if hit:
            SCAN["compared"] += 1
            if list(out) != list(o[5]):
                SCAN["mismatches"] += 1
        m["items"][i] = (pos.clone(), quat.clone(), loose.clone(), blocked.clone(), refused, tuple(out))
        return out

    _scan_slots._host2_fast = True
    _scan_slots._host2_orig = f0
    return _scan_slots


class Cadence:
    """Setting lab_every.  The lab's own loop runs at 60 Hz: once per physics step it writes every instrument's joint targets to the
    simulator and marks every sensor's reading as old.  A body's physics rate is higher (its controller needs it), and host2 ran
    those two for the whole scene at the body's rate.  With lab_every = N they run on every Nth physics step of an env step and on
    its last one (so the rules, which run after it, see what they always saw); on the other steps
      * an instrument whose joint drives live in the simulator (implicit drives) and that has no force to apply is not written:
        its targets stay in the simulator, a new target reaches it at the next written step (N - 1 physics steps at most);
      * the sensors are told the time at the next marked step (the summed time, one call).
    Every physics step still has: the lab's hold / clamp / cap parts, the rigid items' forces, the body's own write and read, an
    instrument with a force to apply or a drive computed outside the simulator, the assets' state read, and PhysX.
    'auto' = the lab's design rate: N = the physics steps in 1/60 s (round down, at least 1); '1' = every step, as before."""

    LAB_STEP_S = 1.0 / 60.0

    def __init__(self, env, dec: int):
        self.env, self.sc, self.dec = env, env.scene, max(1, int(dec))
        v = setting("lab_every")
        dt = float(env.physics_dt)
        try:
            n = int(self.LAB_STEP_S / dt + 1e-6) if v == "auto" else int(v)
        except ValueError:
            n = 1
        self.every = max(1, min(n, self.dec))
        self.flag = self.sc.__dict__.setdefault("_host2_light_step", {"on": False, "owed": 0.0})   # one per scene: its gates and
        #                                                    the sensors' owed time outlive an episode
        self.gated = 0
        self.steps = {"all": 0, "light": 0}
        self.sensors = bool(getattr(getattr(self.sc, "cfg", None), "lazy_sensor_update", False))   # computed at every step: left as they are
        if self.every > 1:
            self._gate()
        self.batch = None                                    # setting batch: rua/host2/fastpaths_rest.py
        if setting("batch") != "0":
            try:
                from . import fastpaths_rest as _FR

                self.batch = _FR.Batch(env)
            except Exception as exc:  # noqa: BLE001 - the scene's own loops stay
                self.batch = None
                STATE["notes"].append(f"batch not installed ({type(exc).__name__}: {exc})"[:300])

    def _gate(self):
        from . import scene
        from .idle import DriveSleep

        mode = setting("drive_sleep")
        for name, art in self.sc.articulations.items():
            acts = list(getattr(art, "actuators", {}).values())
            if getattr(art.__dict__.get("write_data_to_sim"), "_host2_gate", False):
                self.gated += 1
                continue
            if "write_data_to_sim" in art.__dict__ or not acts or not all(getattr(a, "is_implicit_model", False) for a in acts):
                continue
            drive = None
            if (mode in ("1", "strict") and os.environ.get("HOST2_FAST_SHADOW") != "1"
                    and name not in ("robot", scene.BODY_KEY) and str(getattr(self.env, "device", "")) == "cpu"
                    and getattr(art, "is_fixed_base", False) and getattr(art, "_has_implicit_actuators", False)
                    and not getattr(art, "_has_newton_actuators", False)):
                drive = DriveSleep(art, strict=mode == "strict")
            art.write_data_to_sim = self._gated(art, drive)
            self.gated += 1

    def _gated(self, art, drive=None):
        flag = self.flag

        def write_data_to_sim():
            if not (art._instantaneous_wrench_composer.active or art._permanent_wrench_composer.active):
                if flag["on"]:
                    return None
                if drive is not None and drive.ready():
                    return drive.write()
            if drive is not None:
                drive.previous = None
            return type(art).write_data_to_sim(art)

        write_data_to_sim._host2_gate = True
        return write_data_to_sim

    def whole(self, n: int) -> bool:
        """Is physics step n (counted from the scene's start) one where everything runs?"""
        i = n % self.dec
        return self.every <= 1 or i % self.every == 0 or i == self.dec - 1

    def write(self, whole: bool):
        self.steps["all" if whole else "light"] += 1
        if whole:
            return self.sc.write_data_to_sim()
        self.flag["on"] = True
        try:
            return self.sc.write_data_to_sim()
        finally:
            self.flag["on"] = False

    def update(self, dt: float, whole: bool):
        sc = self.sc
        flag = self.flag
        b = self.batch
        if b is not None:
            if not self.sensors:                            # sensors computed at every step: the scene's own loop, clocks batched
                return b.scene_update(dt)
            sensors = sc._sensors
            sc._sensors = {}
            try:
                b.scene_update(dt)                          # the assets' state read (rigid object clocks advanced once)
            finally:
                sc._sensors = sensors
            flag["owed"] += dt
            if whole or self.every <= 1:
                owed, flag["owed"] = flag["owed"], 0.0
                b.marks.mark(owed, sensors)                 # every lazy sensor told the time: one mark, applied when it is read
            return None
        if (self.every <= 1 or not self.sensors or whole) and flag["owed"] == 0.0:
            return sc.update(dt=dt)
        sensors = sc._sensors
        sc._sensors = {}
        try:
            sc.update(dt=dt)                                # the assets' state read
        finally:
            sc._sensors = sensors
        flag["owed"] += dt
        if whole or self.every <= 1 or not self.sensors:
            owed, flag["owed"] = flag["owed"], 0.0
            for x in sensors.values():
                x.update(owed, force_recompute=False)

    def info(self) -> dict:
        out = {"every": self.every, "of_env_step": self.dec, "instruments_gated": self.gated, "steps": dict(self.steps)}
        if self.batch is not None:
            out["batch"] = self.batch.info()
        return out


def install(env) -> dict:
    """Called when a body takes a scene over.  Each part is on or off by its setting; a part that cannot be installed leaves the
    lab's own path in place and says so."""
    out = {"settings": active()}
    if setting("reach_cache") != "0":
        try:
            out.update(install_reach_memo())
        except Exception as exc:  # noqa: BLE001
            out["reach_memo"] = f"not installed ({type(exc).__name__}: {exc})"[:300]
    if setting("idle_skip") != "0":
        try:
            out.update(install_cap_hold(env))
        except Exception as exc:  # noqa: BLE001 - never break a reset: the lab's own path stays
            out["cap_hold"] = f"not installed ({type(exc).__name__}: {exc})"[:300]
            STATE["notes"].append(out["cap_hold"])
        try:
            out.update(install_slot_scan(env))
        except Exception as exc:  # noqa: BLE001
            out["slot_scan"] = f"not installed ({type(exc).__name__}: {exc})"[:300]
    else:
        SCAN["on"] = False
    if setting("where_cache") != "0":
        try:
            out.update(install_where_memo())
        except Exception as exc:  # noqa: BLE001
            out["where_memo"] = f"not installed ({type(exc).__name__}: {exc})"[:300]
    else:
        WHERE["on"] = False
    if setting("rest_watch") != "0":
        try:
            from . import fastpaths_rest as _FR

            out.update(_FR.install_caprest_memo(env))
        except Exception as exc:  # noqa: BLE001 - the lab's own path stays
            out["caprest_memo"] = f"not installed ({type(exc).__name__}: {exc})"[:300]
            STATE["notes"].append(out["caprest_memo"])
    try:
        from . import capwrite as _CW

        out.update(_CW.install(env))
    except Exception as exc:  # noqa: BLE001 - the lab's own path stays
        out["cap_write"] = f"not installed ({type(exc).__name__}: {exc})"[:300]
        STATE["notes"].append(out["cap_write"])
    try:
        out.update(install_rest_skip(env))
    except Exception as exc:  # noqa: BLE001 - the lab's own path stays
        out["rest_skip"] = f"not installed ({type(exc).__name__}: {exc})"[:300]
        STATE["notes"].append(out["rest_skip"])
        try:
            _REST["mod"].set_mode("off")
        except Exception:  # noqa: BLE001
            pass
    if setting("rule_batch") != "0":
        try:
            from . import fastpaths_rules as _F4

            out.update(_F4.install(env))
        except Exception as exc:  # noqa: BLE001 - the lab's own path stays
            out["rule_batch"] = f"not installed ({type(exc).__name__}: {exc})"[:300]
            STATE["notes"].append(out["rule_batch"])
    else:
        try:
            from . import fastpaths_rules as _F4

            _F4.uninstall()
        except Exception:  # noqa: BLE001
            pass
    try:
        from . import fastpaths_perf6 as _F6     # the slot rules' hand reads (needs the rule_batch clock)

        out.update(_F6.install_slot_batch(env, setting("slot_batch")))
    except Exception as exc:  # noqa: BLE001 - the reads as before
        out["slot_batch"] = f"not installed ({type(exc).__name__}: {exc})"[:300]
        STATE["notes"].append(out["slot_batch"])
    try:
        from . import fastpaths_perf6 as _F6     # under the memo (installed first)

        if setting("snap_delta") != "0":
            out.update(_F6.install_snapshot_delta())
        else:
            _F6.uninstall_snapshot_delta()
    except Exception as exc:  # noqa: BLE001 - the lab's own snapshot stays
        out["snap_delta"] = f"not installed ({type(exc).__name__}: {exc})"[:300]
        STATE["notes"].append(out["snap_delta"])
    try:
        from . import fastpaths_rules as _F4

        if setting("snap_reuse") != "0":
            out.update(_F4.install_snapshot_memo())
        else:
            _F4.uninstall_snapshot_memo()
    except Exception as exc:  # noqa: BLE001 - the lab's own snapshot stays
        out["snap_reuse"] = f"not installed ({type(exc).__name__}: {exc})"[:300]
        STATE["notes"].append(out["snap_reuse"])
    try:
        from . import fastpaths_rules as _F4

        if setting("where_filter") != "0":
            out.update(_F4.install_where_filter())
            out.update(_F4.install_candidates())
        else:
            _F4.uninstall_where_filter()
            _F4.uninstall_candidates()
    except Exception as exc:  # noqa: BLE001 - the lab's own where() stays
        out["where_filter"] = f"not installed ({type(exc).__name__}: {exc})"[:300]
        STATE["notes"].append(out["where_filter"])
    try:
        from . import steplight as _SL

        out.update(_SL.install(env))
    except Exception as exc:  # noqa: BLE001 - the lab's own paths stay
        out["step_light"] = f"not installed ({type(exc).__name__}: {exc})"[:300]
        STATE["notes"].append(out["step_light"])
    try:
        from . import steplight2 as _SL2

        out.update(_SL2.install(env))
    except Exception as exc:  # noqa: BLE001 - the lab's own paths stay
        out["step_light2"] = f"not installed ({type(exc).__name__}: {exc})"[:300]
        STATE["notes"].append(out["step_light2"])
    try:
        from . import force_rest as _FR

        out.update(_FR.install())
    except Exception as exc:  # noqa: BLE001 - the lab's own paths stay
        out["force_rest"] = f"not installed ({type(exc).__name__}: {exc})"[:300]
        STATE["notes"].append(out["force_rest"])
    try:
        from . import session as _SES

        _SES.CapHand.HAND_MEMO = setting("idle_skip") != "0"
        _SES.CapHand.TURN_MEMO = setting("cap_turn_memo") != "0" and setting("idle_skip") != "0"
        _SES.CapHand.NEAR_M = max(0.0, float(setting("hand_read_near_m"))) if setting("idle_skip") != "0" else 0.0
    except Exception:  # noqa: BLE001
        pass
    return out


def body_settings(body_session) -> None:
    """A body session that works its grip questions out once per contact reading (class attribute CONTACT_MEMO) follows idle_skip."""
    cls = type(body_session)
    if hasattr(cls, "CONTACT_MEMO"):
        cls.CONTACT_MEMO = setting("idle_skip") != "0"


def report() -> dict:
    out = {k: v for k, v in STATE.items() if not k.startswith("_")}
    from . import idle

    out["idle"] = idle.report()
    from . import activity

    out["asset_sleep"] = activity.report()
    from . import capdefer

    out["cap_defer"] = capdefer.report()
    from . import capwrite

    out["cap_write"] = capwrite.report()
    from . import steplight

    out["step_light"] = steplight.report()
    from . import steplight2

    out["step_light2"] = steplight2.report()
    from . import force_rest

    out["force_rest"] = force_rest.report()
    out["slot_scan"] = dict(SCAN)
    if _REACH["memo"] is not None:
        out["reach_memo"] = {"loaded": _REACH["loaded"], "entries": len(_REACH["memo"]), "saved": _REACH["saved"]}
    out["where_memo"] = dict(WHERE)
    if _REST["mod"] is not None:
        out["rest_skip"] = _REST["mod"].report()
    try:
        from . import fastpaths_rest as _FR

        out["perf3"] = _FR.report()
    except Exception:  # noqa: BLE001
        pass
    try:
        from . import fastpaths_rules as _F4

        out["perf4"] = dict(_F4.report(), cap_touch_once=dict(STATE.get("_once") or {}))
    except Exception:  # noqa: BLE001
        pass
    try:
        from . import fastpaths_perf6 as _F6

        out["perf6"] = _F6.report()
    except Exception:  # noqa: BLE001
        pass
    try:
        from . import session as _SES5

        out["perf5_cap_turn"] = dict(_SES5.CapHand.TURN_STATS, on=_SES5.CapHand.TURN_MEMO)
    except Exception:  # noqa: BLE001
        pass
    return out
