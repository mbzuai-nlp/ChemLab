"""host2 entry: the RUA host with a body (RUA_BODY = one of bodies.NAMES) in the lab scene.

Started ONLY through rua/isaac_guard.sh (-> rua/isaac/launch.sh) with RH_ENV=rua/host2/env_host2.sh, which sources the launcher's
own env file unchanged and then names this file as the script run_frozen.py runs (see env_host2.sh for why).

How: rua/isaac/host.py - the body-neutral host core (12-19: the Franka's routes and session are parked in _parked/franka_panda_2f) -
is executed in this process up to its final ``RH.main()`` block (as rua/isaac/host_physsup.py does with host_phys.py): the
robot_harness host, the step-start machinery (rua/isaac/step_reset.py), the episode table, the HTTP handler and the body-neutral
routes are those objects.  Then:
  * rua.host2.scene.install(adapter): the body's articulation and contact reporting in every scene built, the body's physics rate;
  * the body's routes are added: /rua/next (12-19 whole task: the same episode goes on with the task's next step on the live scene,
    rua/host2/wholetask_host.py), /rua/close (the core's close + the whole task's step record), /rua/reset (a task's FIRST step only - 12-19: nothing of the gold runs before the episode;
    the body swapped in, TwoHandSession), /rua/act (two-handed contract), /rua/info, /rua/health, /rua/x/manual; /rua/gold_call
    stays refused (the core's answer).
Every other route (/rua/observe, /rua/check, /rua/close, /rua/truth, /rua/diagnostics, /rua/state_dump) is the core's own, on the
TwoHandSession.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
import uuid
from pathlib import Path

_HOST = Path(__file__).resolve().parents[1] / "isaac" / "host.py"
_REPO = _HOST.parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
BODY = os.environ.get("RUA_BODY", "")
from rua.host2 import bodies as BD  # noqa: E402

if BODY not in BD.NAMES:
    raise SystemExit(f"rua/host2/host.py: RUA_BODY must be one of {BD.NAMES} (got {BODY!r})")

_src = _HOST.read_text()
_cut = _src.rindex("\ntry:\n    RH.main()")
G = {"__name__": "rua_host_for_host2", "__file__": str(_HOST)}
exec(compile(_src[:_cut], str(_HOST), "exec"), G)          # noqa: S102 - our own repo file, read-only
RH, HostErr, EP, RUA_LOCK = G["RH"], G["HostErr"], G["EP"], G["RUA_LOCK"]
SR, IDX, A = G["SR"], G["IDX"], G["A"]
log = G["log"]

from rua.bodies._twohand import contract as TC  # noqa: E402
from rua.host2 import manual as MAN  # noqa: E402
from rua.host2.session import CH  # noqa: E402
from rua.host2 import scene as SC  # noqa: E402
from rua.host2.session import FRANKA_ASSUMPTIONS, TwoHandSession  # noqa: E402
from rua.episode import EpisodeOver  # noqa: E402
from rua.host2 import wholetask_host as WT  # noqa: E402

AD = BD.get(BODY)
SC.install(AD)
SETTLE_S = 0.5                      # the body stands this long after the swap before the episode starts (physics)
OUT = G["OUT"]


def _station_of(inner, row, fr):
    st = SC.stations(inner)
    if SC._ROOM.active() is not None:                 # room scene: the body starts at the station asked for (room_start)
        s = SC.room_start(inner)
        if s in st:
            return s
    s = row.get("station")
    if s in st:
        return s
    return min(st, key=lambda k: abs(fr[0] - st[k]["origin_xy"][0]) + abs(fr[1] - st[k]["origin_xy"][1])) if st else None


def swap_in(inner, row):
    """(main thread) the scene's Franka parked off the lab floor, every GraspAttach off for the episode (scene.ga_off: the body holds
    by contact alone), the body's session made and the body put at the station's robot line (u of the Franka's base)."""
    t0 = time.time()
    fr = SC.franka_base(inner)
    station = _station_of(inner, row, fr)
    log(f"host2 swap: Franka base {[round(c, 3) for c in fr[:3]]}, station {station}")
    u = SC.station_u(inner, station, fr)
    stations = SC.stations(inner)
    o0 = SC.env_origin(inner)
    objs = SC.objects(inner, station_x=stations[station]["origin_xy"][0])
    ga_saved = SC.ga_off(inner)
    try:
        parked = SC.park_franka(inner)
        proxy = SC.SimProxy(inner)
        bs, info = _swap_body(inner, proxy, station, stations, o0, objs, u, fr, parked, t0)
    except BaseException:
        SC.ga_restore(ga_saved)
        raise
    info["graspattach_off"] = len(ga_saved)
    return bs, proxy, station, info, ga_saved


FIRST_STEP_N = 1                    # 12-19: an episode starts at a task's first step (gold call 1) only


def first_step_of(task):
    """The index row of a task's first step (n == FIRST_STEP_N), or None."""
    return next((s for s in IDX.load() if s.get("task") == task and s.get("n") == FIRST_STEP_N), None)


def _swap_body(inner, proxy, station, stations, o0, objs, u, fr, parked, t0):
    art = inner.env.scene[SC.BODY_KEY]
    path = art.cfg.prim_path.replace("env_.*", f"env_{int(getattr(inner, 'env_index', 0))}")
    log(f"host2 swap: {len(objs)} objects with contact reporting (left out: {str(SC.STATE.get('objects_why'))[:1500]}); making the {AD.name} session")
    bs = AD.make_session(proxy, art, path, stations=stations, objects=objs, station=station, floor_z=o0[2], log=log)
    st = stations[station]
    x, y = AD.frame_from_front(st["origin_xy"][0], st["origin_xy"][1], u, AD.v_default, st["facing_yaw"], st["direction_xy"])
    t1 = time.time()
    AD.place(bs, x, y, o0[2], st["facing_yaw"], station)
    AD.hold(bs, int(round(SETTLE_S / AD.physics_dt)))
    log(f"host2 swap: body placed at {round(x, 3)}, {round(y, 3)} ({station} u {u:.3f}); session {t1 - t0:.1f} s, place + settle {time.time() - t1:.1f} s")
    info = {"body": AD.name, "station": station, "u_m": round(u, 4), "v_m": AD.v_default, "frame_xy": [round(x, 4), round(y, 4)],
            "franka_base_was": [round(c, 4) for c in fr[:3]], "franka_parked_at": parked, "objects_with_contact": len(objs),
            "rate": SC.STATE.get("rate"), "spawn": {k: {kk: (vv if kk != "hold" else "added") for kk, vv in v.items()} for k, v in SC.STATE["spawn"].items()}}
    return bs, info


def r_reset(req):
    with RUA_LOCK:
        if EP["id"] is not None:
            raise HostErr("BUSY", f"episode {EP['id']} ({(EP['step'] or {}).get('id')}) is open; close it first")
        sid = req.get("step_task")
        step = IDX.find(sid) if sid else None
        if step is None:
            raise HostErr("UNKNOWN_STEP_TASK", f"{sid!r} is not in {IDX.OUT_DEFAULT}")
        split = req.get("split") or step["split"]
        if split != step["split"]:
            raise HostErr("SPLIT_VIOLATION", f"{sid} is a {step['split']} step, requested as {split}")
        if step["verb_class"] not in A.RUA_CLASSES:
            raise HostErr("UNKNOWN_STEP_TASK", f"{sid}: class {step['verb_class']} has no read-out on this host")
        if step.get("n") != FIRST_STEP_N:
            first = first_step_of(step.get("task"))
            raise HostErr("NOT_FIRST_STEP", f"{sid} is step {step.get('n')} of task {step.get('task')}; this host starts an episode only at "
                          f"a task's first step (step {FIRST_STEP_N}, before any of the task has run): "
                          + (f"that is {first['id']}." if first else "this task has no first step in the index."))
        ep = uuid.uuid4().hex[:12]
        ep_dir = OUT / "rua_episodes" / ep
        ep_dir.mkdir(parents=True, exist_ok=True)
        snap = req.get("snapshot")
        if snap not in SR.SNAP_MODES:
            raise HostErr("CONTRACT", f"snapshot must be one of {SR.SNAP_MODES}")
        try:
            r = SR.reset_to_step(step, out_dir=str(ep_dir)) if snap is None else SR.reset_to_step(step, out_dir=str(ep_dir), snapshot=snap)
        except SR.ResetError as exc:
            G["_record"]({"ep": ep, "step_task": sid, "error": exc.code, "message": exc.message, "body": AD.name, "t": time.strftime("%H:%M:%S")})
            raise HostErr(exc.code, exc.message) from None
        row = WT.step_row(step, r["captured"], log=log)
        t_swap = time.time()
        try:
            bs, proxy, station, swap, ga_saved = RH.Q.submit(swap_in, r["inner"], row, timeout=1800.0)
            swap["wall_s"] = round(time.time() - t_swap, 2)
            sess = TwoHandSession(r["inner"], step_task=row, split=split, episode_dir=str(ep_dir), queue=RH.Q, adapter=AD, body_ses=bs,
                                  proxy=proxy, station=station, ga_saved=ga_saved)
        except Exception as exc:  # noqa: BLE001
            try:
                SR.release(None, r["gold"], wait_s=600.0)
            except Exception:  # noqa: BLE001
                pass
            msg = f"body session not built after the reset: {type(exc).__name__}: {exc}"[:600]
            log(msg + "\n" + traceback.format_exc()[-2500:])
            G["_record"]({"ep": ep, "step_task": sid, "error": "SCENE_BUILD_FAILED", "message": msg, "body": AD.name, "t": time.strftime("%H:%M:%S")})
            raise HostErr("SCENE_BUILD_FAILED", msg) from None
        r["reset"]["swap"] = swap
        r["reset"]["speed"] = _speed(proxy)                    # the speed settings of this episode, in its record
        EP.update(id=ep, sess=sess, gold=r["gold"], step=row, split=split, t_last=time.time(), reset=r["reset"], t0=time.time())
        (ep_dir / "reset.json").write_text(json.dumps({"step": {k: v for k, v in step.items() if k != "ckpt"}, "reset": r["reset"],
                                                       "captured": r["captured"]}, indent=1, default=str))
        log(f"reset {sid} ep={ep} ({AD.name}) held call {step['n']} after {r['reset']['wall_s']} s; swap {swap}")
        EP["wt"] = WT.new_record(ep, step, AD.name, r["reset"], str(ep_dir))
        WT.begin_step(EP["wt"], row, sess)
        return _start_reply(ep, sid, row, sess, split, reset=r["reset"])


def _start_reply(ep, sid, row, sess, split, **extra):
    """What a step's start gives the caller - the same for a reset (step 1) and for the next step of a whole task (/rua/next)."""
    st = sess.state()
    try:
        facts = sess.facts()
    except Exception as exc:  # noqa: BLE001
        facts = f"- (facts not available: {type(exc).__name__})"
    nxt = WT.next_step_of(row, IDX.load())
    out = {"ep": ep, "step_task": sid, "facts": facts, "verb_class": row["verb_class"], "instruction": row["instruction"], "split": split,
           "state": st, "cameras": {}, "body": AD.name, "held_at_start": {}, "n": row.get("n"), "last_step": nxt is None,
           "next_step": None if nxt is None else nxt["id"]}
    out.update(extra)
    return out


def r_next(req):
    """12-19 (whole task): the open episode goes on with its task's next index step on the scene as it is - no reset, no replay,
    nothing moved by the host.  The step now open ends (if it has not) and is judged by its own skill pack; its record joins the
    episode's steps; the gold's held call returns OK to the text world (the verdict is recorded, not enforced: rua.isaac.step_reset.
    advance) and the next call is held; a new TwoHandSession of the same body on the same scene serves that step.  At the task's last
    step: TASK_FINISHED (the step stays open; /rua/close judges it and ends the episode)."""
    with RUA_LOCK:
        s = G["_need_ep"](req)
        wt = EP.get("wt")
        if EP.get("kind") == "verb" or not wt or wt.get("ep") != EP["id"]:
            raise HostErr("CONTRACT", "/rua/next is for an episode this host started with /rua/reset")
        if wt.get("stopped"):
            raise HostErr("TASK_STOPPED", f"the task cannot go on: {wt['stopped'].get('code')}: {wt['stopped'].get('message')}"[:600])
        cur = EP["step"]
        nxt = WT.next_step_of(cur, IDX.load())
        if nxt is None:
            raise HostErr("TASK_FINISHED", f"{cur['id']} is the last step of task {cur.get('task')} in the index; /rua/close judges it and "
                                           "ends the episode")
        if nxt["split"] != EP["split"]:
            raise HostErr("SPLIT_VIOLATION", f"{nxt['id']} is a {nxt['split']} step; this episode is {EP['split']}")
        if nxt["verb_class"] not in A.RUA_CLASSES:
            raise HostErr("UNKNOWN_STEP_TASK", f"{nxt['id']}: class {nxt['verb_class']} has no read-out on this host")
        out = s.close()                                    # (idempotent) judged by the step's own pack; its clean-up ran
        WT.end_step(wt, s, out, "next")
        WT.write(wt)
        try:
            adv = SR.advance(nxt)
        except SR.ResetError as exc:
            wt["stopped"] = {"at": nxt["id"], "code": exc.code, "message": exc.message, "sub": getattr(exc, "sub", None)}
            WT.write(wt)
            log(f"next {nxt['id']} ep={EP['id']}: {exc.code}: {exc.message[:300]}")
            raise HostErr(exc.code, exc.message) from None
        row = WT.step_row(nxt, adv["captured"], log=log)
        sub = Path(wt["dir"]) / f"step_{int(nxt['n']):03d}_{nxt['verb_class']}"
        try:
            ga_saved = RH.Q.submit(SC.ga_off, s.inner, timeout=600.0)
            sess = TwoHandSession(s.inner, step_task=row, split=EP["split"], episode_dir=str(sub), queue=RH.Q, adapter=AD, body_ses=s.bs,
                                  proxy=s.proxy, station=s.station, ga_saved=ga_saved)
        except Exception as exc:  # noqa: BLE001
            msg = f"next step's session not built: {type(exc).__name__}: {exc}"[:600]
            log(msg + "\n" + traceback.format_exc()[-2500:])
            wt["stopped"] = {"at": nxt["id"], "code": "SCENE_BUILD_FAILED", "message": msg}
            WT.write(wt)
            raise HostErr("SCENE_BUILD_FAILED", msg) from None
        EP.update(sess=sess, step=row, t_last=time.time())
        WT.begin_step(wt, row, sess, between=adv["between"], advance_wall_s=adv["wall_s"])
        WT.write(wt)
        log(f"next {nxt['id']} ep={EP['id']} ({AD.name}): held call {nxt['n']} after {adv['wall_s']} s; between {adv['between']}")
        return _start_reply(EP["id"], nxt["id"], row, sess, EP["split"], advance={"wall_s": adv["wall_s"], "between": adv["between"]},
                            steps_done=WT.summary(wt))


def r_close(req):
    """The core's close (the open step judged, the gold released) plus the whole task's record: every step of the episode.
    12-20: a lab-task episode (/rua/labtask/open) is closed by its own routes (rua/host2/labtask/host_side.py)."""
    if LT.is_labtask(req):
        return LT.r_close(req)
    with RUA_LOCK:
        s = G["_need_ep"](req)
        wt = EP.get("wt") if (EP.get("wt") or {}).get("ep") == EP["id"] else None
        out = G["_close"]()
        EP.pop("wt", None)
        if wt is not None:
            if wt.get("cur") is not None:
                WT.end_step(wt, s, out, "closed")
            wt["closed"] = time.strftime("%Y-%m-%d %H:%M:%S")
            WT.write(wt)
            G["_record"](WT.episode_row(wt))
            out["steps"] = WT.summary(wt)
            out["task_finished"] = bool(wt["steps"]) and not wt.get("stopped") and WT.next_step_of(wt["steps"][-1], IDX.load()) is None
        return out


def r_act(req):
    s = G["_need_ep"](req)
    try:
        return s.act(req.get("action"))
    except TC.ContractError as exc:
        raise HostErr("CONTRACT", str(exc)) from None
    except EpisodeOver as exc:
        raise HostErr("EPISODE_OVER", str(exc)) from None


_H0 = G["r_health"]


def _speed(proxy=None):
    """The speed settings in force (rua/host2/fastpaths.py, SPEED.md) and, for an episode, what was installed in its scene."""
    from rua.host2 import fastpaths as FP

    out = FP.active()
    if proxy is not None:
        out["installed"] = {k: v for k, v in (getattr(proxy, "fast", None) or {}).items() if k != "settings"}
    return out


def r_health(_req=None):
    out = _H0()
    out.update(body=AD.name, host="host2", speed=_speed(), hand_parts=os.environ.get("HOST2_HAND_PARTS", "0"), parts_told=os.environ.get("HOST2_PARTS_TOLD", "0"), right_leaf=os.environ.get("HOST2_RIGHT_LEAF", "0"), other_leaf=os.environ.get("HOST2_OTHER_LEAF", "0"), collar=os.environ.get("HOST2_AUTOSORB_COLLAR", "0"),
               gc_sampler=os.environ.get("HOST2_GC_SAMPLER", "0"), ika_knobs=os.environ.get("HOST2_IKA_KNOBS", "0"), atr_sample=os.environ.get("HOST2_ATR_SAMPLE", "0"), room_inventory=os.environ.get("HOST2_ROOM_INVENTORY"),      # (null = not set) the plan has to say the same: fleet.other_lab
               covers=",".join(w for w in (__import__("rua.host2.cover_repairs", fromlist=["setting"]).setting(), "parr_4591:vent" if os.environ.get("HOST2_PARR_VENT", "0") == "1" else "", "rigaku_miniflex600:door" if os.environ.get("HOST2_XRD_DOOR", "0") == "2" else "") if w),      # HOST2_COVER_REPAIR, the same way
               lids=__import__("rua.host2.lid_holds", fromlist=["setting"]).setting())      # the lids that are on (HOST2_FTIR_LID ...)      # 12-22: the driver expands the task the same way (labtask/expand.py)
    return out


def r_info(_req=None):
    sp = AD.spec
    return {"contract": "twohand", "body": AD.name, "controls": list(TC.CONTROLS), "xyz_bounds": sp.xyz_bounds, "frame_origin": sp.frame_origin,
            "spec": {"fingertips": list(sp.fingertips), "posture": sp.posture, "shapes": sp.shapes, "base_v_range_m": sp.base_v_range_m,
                     "press_force_range_n": sp.press_force_range_n, "actuate_symbolic": sp.actuate_symbolic},
            "physics": SC.STATE.get("rate"), "speed": _speed(), "caps": {"max_primitives": A.MAX_PRIMITIVES, "step_wall_s": A.STEP_WALL_S},
            "cameras": {}, "frames_in_host": False, "franka_assumptions": FRANKA_ASSUMPTIONS}


def r_manual(req):
    return {"body": AD.name, **MAN.serve(AD.name, req.get("verb_class"), req.get("form") or "full", info=r_info())}      # form: "short" | "full"


def r_keys(req):
    """Train steps only (as /rua/diagnostics): the keys of the step's instrument panel as the scene's press rule plans them (gesture
    point and push axis), in the body's action frame now, and the u of each on the station line.  For checking runs without a
    perception stack (run_milestones.py); a model episode reads the panel through the step facts / perception."""
    s = G["_need_ep"](req)
    if EP["split"] != "train":
        raise HostErr("SPLIT_VIOLATION", "/rua/x/keys is for train steps only")
    w = getattr(s, "watch", None)
    if w is None:
        raise HostErr("CONTRACT", "this step has no panel (no press watch)")

    def f():
        import numpy as np

        o0 = np.array(SC.env_origin(s.inner))
        out = {}
        for k in w.targets:
            gp = w.plan(k)
            if gp is None:
                continue
            m = gp.meta
            pw = np.array(m["point_w"], float) + o0
            out[k] = {"xyz": [round(float(c), 4) for c in AD.to_action(s.bs, pw)],
                      "axis": [round(float(c), 4) for c in AD.dir_to_action(s.bs, m["axis_w"])],
                      "u_m": round(SC.station_u(s.inner, s.station, pw), 4), "kind": m.get("kind"), "joint": m.get("joint")}
        return {"instrument": w.iid, "station": s.station, "named": list(w.keys), "keys": out}
    return s._main(f)


def _world_box(a, path, stage, cache, env_i=0):
    """An asset's world box (lo, hi): its USD bounds, moved by how far the simulated body has gone from its USD pose.  The USD
    transform of a simulated rigid body is not written back from physics (Fabric), so the USD bounds alone are those of where the
    item was spawned (round 3: the H2 pick target read 16 m away while the scene's where() put it on bench_pad:P3)."""
    import numpy as np
    from pxr import Usd, UsdGeom

    prim = stage.GetPrimAtPath(path)
    bb = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    lo, hi = np.array(bb.GetMin(), float), np.array(bb.GetMax(), float)
    d = getattr(a, "data", None)
    P = getattr(d, "root_pos_w", None) if d is not None else None
    if P is not None:
        P = P.torch if hasattr(P, "torch") else P
        try:
            p = np.array([float(v) for v in P[env_i][:3]])
        except Exception:  # noqa: BLE001
            return lo, hi
        o = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation(), float)
        lo, hi = lo + (p - o), hi + (p - o)
    return lo, hi


def r_item(req):
    """Train steps only (as /rua/x/keys): a scene item's world bounding box in the body's action frame now (centre, size) - for the
    smoke checks without a perception stack."""
    s = G["_need_ep"](req)
    if EP["split"] != "train":
        raise HostErr("SPLIT_VIOLATION", "/rua/x/item is for train steps only")
    name = req.get("name")

    def f():
        import numpy as np
        from pxr import Usd, UsdGeom

        sn = CH.scene_name(s.inner, name) or name
        if sn not in s.inner.env.scene.keys():
            raise HostErr("CONTRACT", f"no scene item {name!r}")
        a = s.inner.env.scene[sn]
        path = a.cfg.prim_path.replace("env_.*", f"env_{int(getattr(s.inner, 'env_index', 0))}")
        stage = s.inner.env.sim.stage
        lo, hi = _world_box(a, path, stage, UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]), int(getattr(s.inner, 'env_index', 0)))
        c = AD.to_action(s.bs, 0.5 * (lo + hi))
        return {"name": sn, "center": [round(float(v), 4) for v in c], "size": [round(float(v), 4) for v in (hi - lo)],
                "u_m": round(SC.station_u(s.inner, s.station, 0.5 * (lo + hi)), 4), "station": s.station}
    return s._main(f)


def r_stand_test(req):
    """Train steps only, diagnosis: the body re-placed at the station spot ("here") or at its park spot ("park", far from every
    asset) and held `steps` physics steps, with or without the env's per-env-step post hooks (post=false: physics only); returns
    the chassis pose before / after.  Leaves the body where it ends."""
    s = G["_need_ep"](req)
    if EP["split"] != "train":
        raise HostErr("SPLIT_VIOLATION", "/rua/x/stand_test is for train steps only")
    where, post, n = req.get("where", "here"), bool(req.get("post", True)), int(req.get("steps", 300))

    def f():
        import numpy as np

        st = SC.stations(s.inner)[s.station]
        if where == "park":
            x, y = SC.STATE["park_body"][0], SC.STATE["park_body"][1]
        else:
            x, y = AD.frame_from_front(st["origin_xy"][0], st["origin_xy"][1], float(req.get("u_m", 0.0)), AD.v_default, st["facing_yaw"], st["direction_xy"])
        AD.place(s.bs, x, y, SC.env_origin(s.inner)[2], st["facing_yaw"], s.station)
        b0 = AD.observe(s.bs).get("base") or {}
        keep = s.proxy._post
        if not post:
            s.proxy._post = lambda: None
        raw = bool(req.get("raw"))
        keep_step = s.proxy.step
        if raw:                          # only the body is written / updated around the physics step (not the env's whole scene)
            body = s.inner.env.scene[SC.BODY_KEY]

            def _raw_step(render=False):
                body.write_data_to_sim()
                s.inner.env.sim.step(render=False)
                body.update(AD.physics_dt)
            s.proxy.step = _raw_step
        from isaaclab_physx.physics import PhysxManager
        from pxr import Usd, UsdPhysics

        art = s.inner.env.scene[SC.BODY_KEY]
        stage = s.inner.env.sim.stage
        links = [p.GetPath().pathString for p in Usd.PrimRange(stage.GetPrimAtPath(art.cfg.prim_path.replace("env_.*", "env_0")))
                 if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        cv = PhysxManager.get_physics_sim_view().create_rigid_contact_view(links)
        peak = np.zeros(len(links))
        first = {}
        try:
            for k in range(0, n, 10):
                AD.hold(s.bs, 10)
                fn = cv.get_net_contact_forces(AD.physics_dt)
                fn = np.asarray(fn.torch if hasattr(fn, "torch") else fn).reshape(len(links), 3)
                m = np.linalg.norm(fn, axis=1)
                peak = np.maximum(peak, m)
                for i in np.nonzero(m > 1.0)[0]:
                    first.setdefault(links[i].rsplit("/", 1)[-1], [k + 10, round(float(m[i]), 1)])
        finally:
            s.proxy._post = keep
            s.proxy.step = keep_step
        o = AD.observe(s.bs)
        top = np.argsort(-peak)[:10]
        return {"where": where, "post": post, "raw": raw, "steps": n, "xy": [x, y], "before": b0.get("pose_world"), "after": (o.get("base") or {}).get("pose_world"),
                "balance": o.get("balance"), "peak_link_force_n": [[links[i].rsplit("/", 1)[-1], round(float(peak[i]), 1)] for i in top],
                "first_contact_step": dict(sorted(first.items(), key=lambda kv: kv[1][0])[:12])}
    return s._main(f)


def r_physdump(req):
    """Train steps only, diagnosis: the physics material bound to the body's wheel / caster colliders and to the lab floor under the
    body, their friction numbers, and the PhysX scene attributes."""
    s = G["_need_ep"](req)

    def f():
        from pxr import Usd, UsdPhysics, UsdShade

        stage = s.inner.env.sim.stage

        def mat_of(prim):
            b = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")[0]
            if not b:
                return None
            m = b.GetPrim()
            g = lambda n: (m.GetAttribute(n).Get() if m.GetAttribute(n) else None)  # noqa: E731
            return {"path": str(m.GetPath()), "static": g("physics:staticFriction"), "dynamic": g("physics:dynamicFriction"),
                    "combine": g("physxMaterial:frictionCombineMode")}
        out = {"wheels": {}, "floor": [], "scene": {}}
        art = s.inner.env.scene[SC.BODY_KEY]
        from rua.host2.diag import artdump as AD_
        out["art"] = AD_.dump(art)
        out["carb"] = AD_.carb_physics()
        out["usd"] = AD_.usd_wheels(stage, art.cfg.prim_path.replace("env_.*", "env_0"))
        root = stage.GetPrimAtPath(art.cfg.prim_path.replace("env_.*", "env_0"))
        for p in Usd.PrimRange(root):
            if p.HasAPI(UsdPhysics.CollisionAPI) and ("Wheel" in str(p.GetPath()) or "Caster" in str(p.GetPath())):
                out["wheels"][str(p.GetPath()).rsplit("/", 2)[-2]] = mat_of(p)
                if len(out["wheels"]) > 6:
                    break
        for p in stage.Traverse():
            n = p.GetName().lower()
            if p.HasAPI(UsdPhysics.CollisionAPI) and ("floor" in n or "ground" in n or "floor" in str(p.GetPath()).lower()):
                out["floor"].append([str(p.GetPath()), mat_of(p)])
                if len(out["floor"]) > 5:
                    break
        for p in stage.Traverse():
            if p.IsA(UsdPhysics.Scene):
                out["scene"][str(p.GetPath())] = {a.GetName(): str(a.Get()) for a in p.GetAttributes() if a.HasAuthoredValue()}
                out["scene_default_material"] = mat_of(p)
        return out
    return s._main(f)


def r_rest_drift(req):
    """Train steps only: the lab scene at rest with the body idle (all targets held, the env's per-step hooks on) for seconds s; the
    largest change of the movable items (rigid objects) and the instruments (articulations: root pose and joints) within
    scene.STATION_BAND_M of the station line - position mm, rotation deg, joint (rad or m).  A fact, nothing is corrected."""
    s = G["_need_ep"](req)
    if EP["split"] != "train":
        raise HostErr("SPLIT_VIOLATION", "/rua/x/rest_drift is for train steps only")
    secs = float(req.get("seconds", 5.0))

    def f():
        import numpy as np
        import torch

        def _a(x):
            x = x.torch if hasattr(x, "torch") else x
            return np.asarray(x.detach().cpu() if hasattr(x, "detach") else x, float)

        sc = s.inner.env.scene
        x0 = SC.stations(s.inner)[s.station]["origin_xy"][0]
        objs, arts = {}, {}
        with torch.inference_mode():
            for n in sc.rigid_objects.keys() if hasattr(sc, "rigid_objects") else []:
                p = _a(sc[n].data.root_link_pose_w)[0]
                if abs(p[0] - x0) <= SC.STATION_BAND_M:
                    objs[n] = p.copy()
            for n in sc.articulations.keys():
                if n in (SC.BODY_KEY, "robot"):
                    continue
                a = sc[n]
                p = _a(a.data.root_link_pose_w)[0]
                if abs(p[0] - x0) <= SC.STATION_BAND_M:
                    arts[n] = (p.copy(), _a(a.data.joint_pos)[0].copy())
        AD.hold(s.bs, int(round(secs / AD.physics_dt)))

        def ang(q0, q1):
            d = abs(float(np.dot(q0, q1)) / (np.linalg.norm(q0) * np.linalg.norm(q1)))
            return float(np.degrees(2 * np.arccos(min(1.0, d))))
        rows = []
        with torch.inference_mode():
            for n, p0 in objs.items():
                p1 = _a(sc[n].data.root_link_pose_w)[0]
                rows.append({"name": n, "kind": "item", "mm": round(float(np.linalg.norm(p1[:3] - p0[:3])) * 1e3, 2), "deg": round(ang(p0[3:], p1[3:]), 3)})
            for n, (p0, q0) in arts.items():
                a = sc[n]
                p1, q1 = _a(a.data.root_link_pose_w)[0], _a(a.data.joint_pos)[0]
                j = int(np.argmax(np.abs(q1 - q0))) if len(q0) else None
                rows.append({"name": n, "kind": "instrument", "mm": round(float(np.linalg.norm(p1[:3] - p0[:3])) * 1e3, 2), "deg": round(ang(p0[3:], p1[3:]), 3),
                             "joint": None if j is None else a.joint_names[j], "joint_change": None if j is None else round(float(abs(q1[j] - q0[j])), 5)})
        rows.sort(key=lambda r: -(r["mm"] + r["deg"]))
        return {"seconds": secs, "physics_dt_s": AD.physics_dt, "decimation": s.proxy.dec, "items": len(objs), "instruments": len(arts),
                "max_item_mm": max([r["mm"] for r in rows if r["kind"] == "item"], default=None),
                "max_item_deg": max([r["deg"] for r in rows if r["kind"] == "item"], default=None),
                "max_instrument_mm": max([r["mm"] for r in rows if r["kind"] == "instrument"], default=None),
                "max_instrument_joint_change": max([r["joint_change"] or 0 for r in rows if r["kind"] == "instrument"], default=None),
                "top": rows[:10]}
    return s._main(f)


def r_items(req):
    """Train steps only: the movable items standing on the bench top in front of the body's station (their world box in the action
    frame, u on the line), nearest to the body first - for choosing a pick item within reach in the smoke checks."""
    s = G["_need_ep"](req)
    if EP["split"] != "train":
        raise HostErr("SPLIT_VIOLATION", "/rua/x/items is for train steps only")

    def f():
        import numpy as np
        from pxr import Usd, UsdGeom

        st = SC.stations(s.inner)[s.station]
        stage = s.inner.env.sim.stage
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
        out = []
        for n, (a, _p) in SC.objects(s.inner, station_x=st["origin_xy"][0]).items():
            path = a.cfg.prim_path.replace("env_.*", f"env_{int(getattr(s.inner, 'env_index', 0))}")
            lo, hi = _world_box(a, path, stage, cache, int(getattr(s.inner, 'env_index', 0)))
            c = AD.to_action(s.bs, 0.5 * (lo + hi))
            out.append({"name": n, "center": [round(float(v), 4) for v in c], "size": [round(float(v), 4) for v in (hi - lo)],
                        "bottom_z": round(float(lo[2]), 4), "u_m": round(SC.station_u(s.inner, s.station, 0.5 * (lo + hi)), 4),
                        "where": s.inner.where(n)[1]})
        out.sort(key=lambda r: abs(r["center"][1]) + abs(r["center"][0]))
        return {"station": s.station, "items": out}
    return s._main(f)


def r_pick_check(req):
    """Train steps only: the scene's pick rule (rua/skills/pick/judge.check_pick: where() == robot:gripper, moved_mm, in_the_way) for a
    named item of the smoke check; mark=true records its start position."""
    s = G["_need_ep"](req)
    if EP["split"] != "train":
        raise HostErr("SPLIT_VIOLATION", "/rua/x/pick_check is for train steps only")
    name = req.get("name")

    def f():
        from rua.skills.pick import judge as PJ

        pre = s.__dict__.setdefault("_pick_pre", {})
        if req.get("mark"):
            pre[name] = [float(c) for c in s.inner.pose(name)[0]]
            return {"marked": name, "pos": pre[name]}
        own0 = s.own
        s.own = name
        try:
            ctx = dict(s.ctx, container=name, pre_pos={name: pre.get(name)} if pre.get(name) else {})
            ctx["tcp_world"] = list(map(float, AD.grasp_w(s.bs, s._hand_near()) - s._o0()))
            v = s.shape_cmd.get(s._hand_near())
            ctx["closed_cmd"] = bool(v is not None and v < 0.0)
            r = PJ.check_pick(s.inner, ctx)
            r["held_by_body"] = {h: AD.holding(s.bs, h) for h in AD.hands(s.bs)}
            return r
        finally:
            s.own = own0
    return s._main(f)


def r_probe(req):
    """Train steps only: the Franka's and the body's root poses, and the largest net contact forces on the body's links (a contact view
    over every link of the body, made at this call) - for finding what the body meets in the scene."""
    s = G["_need_ep"](req)
    if EP["split"] != "train":
        raise HostErr("SPLIT_VIOLATION", "/rua/x/probe is for train steps only")

    def f():
        import numpy as np
        import torch
        from isaaclab_physx.physics import PhysxManager
        from pxr import Usd, UsdPhysics

        inner = s.inner
        out = {"franka_root": [round(c, 4) for c in SC.franka_base(inner)]}
        art = inner.env.scene[SC.BODY_KEY]
        with torch.inference_mode():
            P = art.data.root_link_pose_w
            P = P.torch if hasattr(P, "torch") else P
            out["body_root"] = [round(float(c), 4) for c in P[0]]
        path = art.cfg.prim_path.replace("env_.*", "env_0")
        stage = inner.env.sim.stage
        links = [p.GetPath().pathString for p in Usd.PrimRange(stage.GetPrimAtPath(path)) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        try:
            cv = PhysxManager.get_physics_sim_view().create_rigid_contact_view(links)
            fn = cv.get_net_contact_forces(AD.physics_dt)
            fn = np.asarray(fn.torch if hasattr(fn, "torch") else fn).reshape(len(links), 3)
            sp = [str(x) for x in cv.sensor_paths]
            n = np.linalg.norm(fn, axis=1)
            top = np.argsort(-n)[:8]
            out["link_forces_n"] = [[sp[i].rsplit("/", 1)[-1], round(float(n[i]), 2)] for i in top]
        except Exception as exc:  # noqa: BLE001
            out["link_forces_error"] = f"{type(exc).__name__}: {exc}"[:300]
        return out
    return s._main(f)


def r_tips(req):
    """Train steps only: the fingertip points the scene's rules read for this body (bodies.fingertip_w), in the action frame and in the
    env frame, per hand and press finger; where the adapter has one (fingertip_palm_w), also the older palm-based point and the distance."""
    s = G["_need_ep"](req)
    if EP["split"] != "train":
        raise HostErr("SPLIT_VIOLATION", "/rua/x/tips is for train steps only")

    def f():
        import numpy as np

        o0 = np.array(SC.env_origin(s.inner))
        out = {}
        for h in AD.hands(s.bs):
            out[h] = {}
            for fg in AD.spec.fingertips:
                p = np.asarray(AD.fingertip_w(s.bs, h, fg), float)
                row = {"action": [round(float(c), 4) for c in AD.to_action(s.bs, p)], "env": [round(float(c), 4) for c in p - o0]}
                q = AD.fingertip_palm_w(s.bs, h, fg)
                if q is not None:
                    row["palm_based_off_mm"] = round(float(np.linalg.norm(np.asarray(q, float) - p)) * 1000, 2)
                out[h][fg] = row
        return {"body": AD.name, "tips": out, "hits": s._hits(top=8, skip_floor=True)}
    return s._main(f)


RUN_BODY = {}                        # 12-19 whole task from the chemlab shell: id(inner) -> (body session, proxy, station) of the run


def make_verb_session(row, sub, split):
    """rua/host2/verb_host.py: a TwoHandSession for one robot verb of a chemlab whole-task run on the RUNNING scene (no reset).  The
    body is swapped in at the run's first verb (swap_in, as a reset's swap) and kept; a later verb starts where the body stands."""
    inner = RH.HOST.ex
    if inner is None:
        raise RuntimeError("no scene is running")
    held = RUN_BODY.get(id(inner))
    if held is None:
        bs, proxy, station, swap, ga_saved = RH.Q.submit(swap_in, inner, row, timeout=1800.0)
        RUN_BODY.clear()
        RUN_BODY[id(inner)] = (bs, proxy, station)
        log(f"verb session: {AD.name} swapped into the running scene: {swap}")
    else:
        bs, proxy, station = held
        ga_saved = RH.Q.submit(SC.ga_off, inner, timeout=600.0)
    sess = TwoHandSession(inner, step_task=row, split=split, episode_dir=str(sub), queue=RH.Q, adapter=AD, body_ses=bs, proxy=proxy,
                          station=station, ga_saved=ga_saved)
    _orig_cleanup = sess._cleanup

    def _cleanup_keep_station():
        try:
            _orig_cleanup()
        finally:
            RUN_BODY[id(inner)] = (bs, proxy, sess.station)
    sess._cleanup = _cleanup_keep_station
    return sess


from rua.host2 import verb_host as _VH  # noqa: E402

_VH.HOOK = {"make": make_verb_session, "url": f"http://127.0.0.1:{RH.my.port}"}
if SC._ROOM.active() is not None:      # 12-20 room scene: the lab-task session's scene port (rua/host2/room/port.py)
    from rua.host2.labtask import scene_port as _SPORT  # noqa: E402
    from rua.host2.room import port as _RPORT  # noqa: E402

    from rua.host2.labtask import phase_timer as _PT  # noqa: E402

    _TimedSession = _PT.timed(TwoHandSession)      # 12-20 round 2: the same session, its main-thread jobs timed (record 'timing')

    def _room_verb_session(inner, row, sub, bs, proxy, station, ga_saved):
        return _TimedSession(inner, step_task=row, split="train", episode_dir=str(sub), queue=RH.Q, adapter=AD, body_ses=bs, proxy=proxy,
                              station=station, ga_saved=ga_saved)
    _SPORT.PORT = _RPORT.RoomPort(SR=SR, IDX=IDX, Q=RH.Q, swap_in=swap_in, make_session=_room_verb_session, SC=SC, log=log, out_dir=str(OUT))
# 12-20 lab-level tasks: a whole lab task on the room scene, verb after verb, no step index (rua/host2/labtask/host_side.py; the room
# scene serves it through rua/host2/labtask/scene_port.PORT)
from rua.host2.labtask import host_side as _LTH  # noqa: E402

LT = _LTH.LabTaskRoutes(EP, RUA_LOCK, HostErr, out_dir=OUT, body=AD.name, record=G["_record"], log=log)
G["ROUTES_POST"].update(LT.routes())
G["ROUTES_GET"].update({"/rua/health": r_health, "/rua/info": r_info})
G["ROUTES_POST"].update({"/rua/next": r_next, "/rua/close": r_close, "/rua/x/tips": r_tips, "/rua/reset": r_reset, "/rua/act": r_act, "/rua/x/manual": r_manual, "/rua/x/keys": r_keys, "/rua/x/probe": r_probe, "/rua/x/item": r_item, "/rua/x/stand_test": r_stand_test, "/rua/x/physdump": r_physdump, "/rua/x/rest_drift": r_rest_drift, "/rua/x/items": r_items, "/rua/x/pick_check": r_pick_check})
if os.environ.get("HOST2_TRUE_WORDS", "0") == "1":      # a wall of a fridge leaves the simulator by the fridge's name, not as "collision_4/geo"
    from rua.bodies._twohand.worldcontact import said as _said  # noqa: E402

    G["ROUTES_POST"].update({k: (lambda req, f=f: _said(f(req))) for k, f in list(G["ROUTES_POST"].items())})
(OUT / "rua_host2.json").write_text(json.dumps({"pid": os.getpid(), "port": RH.my.port, "body": AD.name, "snapshot": RH.SNAP,
                                                "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
# 12-21 camera pictures for the model: the simulator only reports poses (rua/host2/vision; off unless HOST2_VISION_DIR is set)
from rua.host2.vision import route as _VIS  # noqa: E402

_VIS.install(G, AD, SC, log)
from rua.host2 import reward_route as _RWR  # noqa: E402

_RWR.install(G, AD, SC, log)                  # 12-22 the training signal of the open verb (POST /rua/x/reward, rua/rl_lab/CONTRACT.md)
from rua.host2 import watchdog as _WD  # noqa: E402

_WD.install(G, log, out=OUT)                  # 12-22: a job or a physics step that does not end is said, and ends the process at its limit
log(f"host2 routes on: body {AD.name}")

try:
    RH.main()
except BaseException:  # noqa: BLE001
    RH.log("FATAL\n" + traceback.format_exc())
    raise
finally:
    RH.B.simulation_app.close()
