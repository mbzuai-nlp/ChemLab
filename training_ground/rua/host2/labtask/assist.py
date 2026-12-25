"""The helper of a lab-task episode (rua/rl_lab/CONTRACT.md section 4, on_fail = assist): after a verb the robot failed (or one
that is not asked of it) the scene is put into that verb's FINISHED state, at rest, as the text world will record it, and the task goes on.
An assisted verb is never a success: it counts as failed / not asked in every record and score.

What each verb class leaves behind (specs = the lab task's verbs, expand.py):
  door (storage unit)     every leaf of the unit at the asked angle (0 = shut), the joints written at rest with their drive targets
  door (instrument part)  the gesture's joint (sash, oven door, lid ...) at the gesture's target, its rows of the instrument's joint
                          mirror told that value (as after a hand moved it: gestures._run_once), so nothing drives it back
  valve                   the handwheel at the closed stop / the lab's open position (skills/valve/state.set_start)
  place                   the item, cap and riders with it, at the target's own rest pose, taken by the slot rule of that place
  uncap / recap           ScrewCap's own open / close; an open cap on its cap-pad cell of the station
  pick                    the item in the robot's hand (hand_over, the driver's default; give): the body's folder has recorded grips per kind
                          of item (rua/bodies/<body>/grips.json) - hand, finger angles and drive targets, the item upright in it - set once;
                          it counts only when half a second later the body's own hold rule says that hand holds it and nothing else
                          moved.  Nothing is attached to a hand: it can be lost again.  No grip for that kind, none that holds, a body
                          without grips, or hand_over off: the item stays where it stood and the helper has it
  base                    the body at the station
  press, pipette, pour, swirl, scrape   nothing to move here: the text world commits, its instrument calls are mirrored afterwards
Always: what the failed attempt moved and the verb does not name goes back where it stood before the verb (items, caps, doors: the
snapshot taken when the verb opened), and the body stands at the verb's station with empty, clear hands - unless the hands still hold
the item the text world says they hold and the verb was not about that item's pick / place (keep): then only the arms are tucked.
An item the text world has in the hand and no hand holds any more (dropped on a walk or in a failed pour, a start in the middle of a
carry) is handed over like that of a failed pick.

Most of the scene side is the lab build's own code for exactly this (its assisted probe runs: chemlab_embodied/god_assist.py - seat pose,
stack rise, joint holds - and mya4_setup - slot holds), called here; no hand or robot is named (HandBody only).
A list of specs is reduced to its net effect first (last place / cap / angle of each thing), so a long stretch of the task is one call."""
from __future__ import annotations

import functools
import itertools
import json
import math
import os
import time
from pathlib import Path

POS_TOL_M, ROT_TOL_DEG = 0.002, 3.0      # moved by more than this = disturbed
STANDOFF_M = (0.0, 0.05, 0.10, 0.15, 0.20)   # the body stands this much further back when at the station's own standoff it touches something
PART_TOL = 0.01                          # a door-like joint moved by more than this (rad or m) = disturbed
PART_WORDS = ("door", "sash", "lid", "drawer", "cover")
NEAR_M = 2.5                             # only things this near the body's station can have been moved by it
SETTLE_S = 0.4                           # still time after the last write
KEEP_TILT_DEG = 30.0                     # a held item leaning more than this in the hand is not kept
GIVE_TILT_DEG = 10.0                     # an item set into the hand upright that leans more than this half a second later is not in a good grip
GIVE_UPRIGHT_DEG = 0.4                               # a tube is set upright in the hand to this
GIVE_SLID_MM = 3.0                       # HOST2_GIVE_CENTRED: an item that moved more than this, and more than a quarter of its width, in the hand from the place its recorded grip has it is not gripped in the middle
                                         #     (22 hand-overs of an open 2 ml vial, 12-23: of the 3 that closed below 13 mm it finds 2 (3.7 and 10.9 mm; missed: 2.7 mm), of the 19 others 1 (3.1 mm); with it 16 hand-overs, 5 taken again, 1 of 16 closed below 13 mm at the end)
GIVE_TRIES = 3                           # ... then the same grip is tried again, this often in all
GIVE_AGAIN_S = 0.25                      # ... looked at once more this long after a neighbour was put back
PRESS_PART = {("mt_xpr204e", "key_door_left"): "door_left_joint", ("mt_xpr204e", "key_door_right"): "door_right_joint"}      # a key that drives a part: each press opens or shuts it
COMMIT_ONLY = ("press", "pipette", "pour", "swirl", "scrape", "knob", "regulator", "connect", "disconnect", "part")


def _t(v):
    v = v.torch if hasattr(v, "torch") else v
    return v.detach().cpu() if hasattr(v, "detach") else v


# ------------------------------------------------------------------------------------------------ reduce a stretch of verbs
def _reg_set(spec, out) -> bool:
    """HOST2_REG_SET=1: the knob of a regulator follows like a valve's wheel: out["regs"] = {cylinder: up?} (skills/regulator/state.py)."""
    if os.environ.get("HOST2_REG_SET", "0") != "1":
        return False
    from rua.skills.regulator import state as RS

    w = RS.wanted(spec)
    if w is not None:
        out.setdefault("regs", {})[w[0]] = w[1]
    return w is not None


def net(specs) -> dict:
    """The last state each thing of ``specs`` ends in: {items: {cid: target}, caps: {cid: 'on' | 'off'}, doors: {(unit, joint): spec},
    valves: {cid: open?}, station, held: the item the last verbs leave in the (helper's) hand, own: every item named}."""
    out = {"items": {}, "caps": {}, "doors": {}, "valves": {}, "station": None, "held": None, "own": [], "commit_only": 0, "lines": {}}
    for s in specs:
        cls, item, tgt = s.get("verb_class"), s.get("item"), s.get("target")
        if cls == "knob" and (s.get("gesture") or {}).get("capability") == "collar.set":      # the helper leaves a collar at the asked angle as it leaves a lid (host2/collar.py)
            cls = "door"
        for n in (item, s.get("held")):
            if n and cls not in ("door", "press", "base") and n not in out["own"]:
                out["own"].append(n)
        st = (s.get("stations") or [s.get("station")])[-1] or s.get("station")
        out["station"] = st or out["station"]
        if cls == "pick":
            out["held"] = item
        elif cls == "place":
            out["items"][item] = (s.get("plan") or {}).get("to") or tgt
            out["held"] = None if out["held"] in (None, item) else out["held"]
        elif cls in ("uncap", "recap"):
            out["caps"][item] = "on" if cls == "recap" else "off"
        elif cls == "door":
            g = s.get("gesture") or {}
            out["doors"][(s.get("instrument"), g.get("joint"))] = s
        elif cls == "valve":
            args = [str(a).lower() for a in s.get("args") or []]
            out["valves"][item or (args or [None])[0]] = "open" in ([str(tgt).lower()] + args[1:])
        elif cls == "press" and (s.get("instrument"), (s.get("gesture") or {}).get("key")) in PRESS_PART:
            # the draft shield's doors were left shut after the helper's own key presses: every place on the balance's pan (k 54 of the ester task) began with the pan shut in
            k = (s["instrument"], PRESS_PART[(s["instrument"], s["gesture"]["key"])])
            out["doors"][k] = {"instrument": k[0], "gesture": {"joint": k[1], "presses": ((out["doors"].get(k) or {}).get("gesture") or {}).get("presses", 0) + 1}}
        elif cls == "regulator" and _reg_set(s, out):
            pass
        elif cls in COMMIT_ONLY:
            out["commit_only"] += 1
            if cls in ("connect", "disconnect"):     # the gas lines' tube ends follow (room/plug2.set_lines)
                for a in (s.get("args") or [])[:2 if cls == "connect" else 1]:
                    out["lines"][str(a)] = cls == "connect"
    return out


# ------------------------------------------------------------------------------------------------ the scene now (main thread)
def _parts(inner):
    """(key, articulation, [joint ids], [names]) of every door-like part of the scene, the robots left out."""
    out = []
    sc = inner.env.scene
    for k in sc.articulations.keys():
        if "robot" in k:
            continue
        a = sc[k]
        ids = [i for i, j in enumerate(a.joint_names) if any(w in j for w in PART_WORDS)]
        if ids:
            out.append((k, a, ids, [a.joint_names[i] for i in ids]))
    return out


def snapshot(port) -> dict:
    """Before a verb: where every movable thing and every door-like part stands, and which screw caps are on."""
    inner = port._inner()
    e = int(getattr(inner, "env_index", 0))
    sc = inner.env.scene
    snap = {"poses": {}, "parts": {}, "t": time.time()}
    try:
        snap["xy"] = [float(c) for c in _body_xy(port)]                 # where the body stood: what it takes away from here is put back from another station too (put_back)
    except Exception:  # noqa: BLE001 - no body yet
        pass
    for n in sc.rigid_objects.keys():
        try:
            snap["poses"][n] = [float(c) for c in _t(sc[n].data.root_link_pose_w)[e]]
        except Exception:  # noqa: BLE001 - a body without a pose is not put back
            pass
    for k, a, ids, names in _parts(inner):
        q = _t(a.data.joint_pos)[e]
        snap["parts"][k] = {j: float(q[i]) for i, j in zip(ids, names)}
    if "1" in (os.environ.get(CAP_BACK, "0"), os.environ.get(BACK_OPENED, "0")):
        snap["caps_on"] = caps_on(inner)
    return snap


CAP_BACK = "HOST2_CAP_BACK_ON"
BACK_OPENED = "HOST2_BACK_OPENED"


def caps_on(inner) -> dict:
    """{container: its screw cap is on}: every container of the scene that has a cap body of its own."""
    e, out = int(getattr(inner, "env_index", 0)), {}
    for cid, n in (getattr(inner.scene, "containers", None) or {}).items():
        try:
            sc = inner.P(f"{n}/ScrewCap")
            if sc is not None and f"{n}_cap" in inner.env.scene.keys():
                out[cid] = bool(sc.on[e])
        except Exception:  # noqa: BLE001 - no screw cap on this one
            pass
    return out


def caps_due(inner, snap, named) -> list:
    """HOST2_CAP_BACK_ON=1 (found by an earlier check; default 0 = as before): the caps that were on before the verb, are off now and that no uncap or recap of the
    stretch names (``named``): a failed pick or a knock pulled them off.  Before, such a vessel went on without its cap: 9 of 3,115 steps of run4, two of them "Uncap .." that can only fail."""
    if os.environ.get(CAP_BACK, "0") != "1" or not (snap or {}).get("caps_on"):
        return []
    now = caps_on(inner)
    return [c for c, on in snap["caps_on"].items() if on and now.get(c) is False and c not in named]


def opened_first(inner, snap, near) -> list:
    """HOST2_BACK_OPENED=1 (default 0 = as before): a cap that lay open when the verb began, counts on now and goes back to where it lay (put_back) is opened first.
    Before, it was written beside its vessel while its joint still held the two together: a cuvette went 10 to 2,642 mm (7 of 7), a light bottle or vial 5 to 9 mm (9 of 9), opened first 0.0 mm (20 of 20)."""
    if os.environ.get(BACK_OPENED, "0") != "1" or not (snap or {}).get("caps_on"):
        return []
    from types import SimpleNamespace

    e, now, out = int(getattr(inner, "env_index", 0)), caps_on(inner), []
    for c, was in snap["caps_on"].items():
        n = inner.scene.containers[c]
        p0 = snap["poses"].get(f"{n}_cap")
        if was or not now.get(c) or p0 is None or min(math.hypot(p0[0] - x, p0[1] - y) for x, y in near) > NEAR_M:
            continue
        inner.P(f"{n}/ScrewCap").set_value(SimpleNamespace(value={"action": "open"}, env_ids=[e]))
        out.append(c)
    if out:
        inner.hold(float(inner.dt))                    # applied at the rule's next step
    return out


def disturbed(port, snap, held=()) -> list:
    """What stands elsewhere than at the snapshot: door-like parts, and items within the body's reach that went sideways or tilted (the
    held ones and what rides on them not counted; a pack that settles in its rack by itself neither)."""
    now, (x0, y0) = snapshot(port), _body_xy(port)
    out = [f"{k}:{j}" for k, js in snap["parts"].items() for j, v in js.items() if abs(now["parts"].get(k, {}).get(j, v) - v) > PART_TOL]
    for n, p in snap["poses"].items():
        q = now["poses"].get(n)
        if q is None or math.hypot(p[0] - x0, p[1] - y0) > NEAR_M or any(n == h or n.startswith(h + "_") for h in held):
            continue
        if math.hypot(q[0] - p[0], q[1] - p[1]) > POS_TOL_M or (_angle_deg(p[3:], q[3:]) > ROT_TOL_DEG and not n.endswith("_cap")):
            out.append(n)
    return out


def _angle_deg(q0, q1):
    d = abs(sum(a * b for a, b in zip(q0, q1)))
    return math.degrees(2.0 * math.acos(max(-1.0, min(1.0, d))))


class _Hold:
    """inner.hold for the time of the helper's work: the body holds still (as in a verb's session: session._bridge_hold)."""

    def __init__(self, port):
        self.inner = port._inner()
        self.ad, self.bs, self.proxy = port.SC.STATE["adapter"], port.body[0], port.body[1]

    def __enter__(self):
        ad, bs, proxy, inner = self.ad, self.bs, self.proxy, self.inner
        dt = float(getattr(inner, "dt", 0.0) or proxy.dec * float(ad.physics_dt))

        def hold(seconds):
            ad.hold(bs, max(1, int(float(seconds) / dt)) * int(proxy.dec))
        self.was = inner.__dict__.get("hold")
        inner.__dict__["hold"] = hold
        self.hooks = proxy.on_env_step
        proxy.on_env_step = None                 # the last verb's session is closed: its watches do not count these steps
        return self

    def __exit__(self, *exc):
        if self.was is None:
            self.inner.__dict__.pop("hold", None)
        else:
            self.inner.__dict__["hold"] = self.was
        self.proxy.on_env_step = self.hooks
        return False


def _god():
    """The build's assisted-run code: its pose helpers as methods of an object with no run attached."""
    from matterix_tasks.chemlab_embodied import god_assist as GA
    from matterix_tasks.chemlab_embodied import mya4_setup as M4

    return GA, object.__new__(GA.Probe), M4


# ------------------------------------------------------------------------------------------------ the parts
DOOR_OFF, DOOR_STILL_S = 0.05, 0.4               # rad or m a door the helper set may stand off its value at the end; how long it is watched after it was set once more
DOORS_FIRST = "HOST2_DOORS_FIRST"                # not set = 0.  A try that ended with the door ajar: the body was set down in the leaf, the two pushed each other apart (leaf 0.9 rad/s,
LEAF_NOW = "HOST2_LEAF_NOW"           # 1 = a door the helper has just set counts where it stands now when the body looks for its place
#                                                  the body off its place), then the door was set beside it and did not stay; the text world refused the command.  1: the door first, then the body;
#                                                  a door that has moved all the same when the hands are up is set once more, then with the arms tucked.  0: as before


def doors_off(inner, doors) -> list:
    """The doors the helper set that do not stand at their value now ("now" is written into each)."""
    out = []
    for d in doors.values():
        if d.get("ok"):
            q = _t(d["_art"].data.joint_pos)[int(getattr(inner, "env_index", 0))]
            d["now"] = [round(float(q[i]), 4) for i in d["_ids"]]
            if any(abs(float(q[i]) - v) > DOOR_OFF for i, v in zip(d["_ids"], d["_vals"])):
                out.append(d)
    return out


def doors_again(port, doors, out) -> None:
    """A door that moved after it was set: once more at its value and at rest, the hands as they are; still not: with the arms tucked (nothing in the hands)."""
    inner = port._inner()
    for how in ("hands as they are", "arms tucked"):
        off = doors_off(inner, doors)
        if not off or (how == "arms tucked" and hands_hold(port)):
            return
        if how == "arms tucked":
            if os.environ.get("HOST2_WALK_ROOM", "0") == "1":        # a body whose empty hands go where there is room looks at the leaf where it shall stand,
                for d in off:                                        # not where the arm has pushed it (lab 2's fridge: 0.25 rad off, 2 of 2)
                    _write_joints(inner, d["_art"], d["_ids"], d["_vals"])
                inner.env.sim.physics_sim_view.update_articulations_kinematic()      # its pose without a step: a step pushes it out again
            _walk_pose(port)
            out["arrival"] = "tucked"
        for d in off:
            d.setdefault("set_again", []).append([how, d["now"]])
            _write_joints(inner, d["_art"], d["_ids"], d["_vals"])
        inner.hold(DOOR_STILL_S)


def _write_joints(inner, art, ids, vals):
    """Joint positions at rest, with the same value as the drive target (as port._start_doors)."""
    import torch

    dev = _t(art.data.joint_pos).device
    pos = torch.tensor([vals], dtype=torch.float32, device=dev)
    env = torch.arange(1, device=dev)
    with torch.inference_mode():
        art.write_joint_position_to_sim_index(position=pos, joint_ids=ids, env_ids=env)
        art.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(pos), joint_ids=ids, env_ids=env)
        if hasattr(art, "set_joint_position_target_index"):
            art.set_joint_position_target_index(target=pos, joint_ids=ids)
        elif hasattr(art, "set_joint_position_target"):
            art.set_joint_position_target(pos, joint_ids=ids)


def _mirror_told(inner, key, joint, v):
    """The joint mirror's rows of a part that was moved by hand (gestures._run_once): last_sent = the part's value, nothing drives back."""
    try:
        rows = inner.attach_gestures().runner._mirror_rows(key, joint)
    except Exception:  # noqa: BLE001 - no bridged row: nothing to tell
        return 0
    for _sem, r in rows:
        r["last_sent"] = [v] * len(r.get("last_sent") or [None])
        r["q_prev"] = None
        if "ramp_hold" in r:
            r["ramp_hold"] = [v] * len(r["ramp_hold"])
    return len(rows)


def _in_limits(art, i, v):
    """v inside the joint's own range; a leaf that opens the other way (range 0 .. -x) gets -v."""
    try:
        lo, hi = (float(c) for c in _t(art.data.joint_pos_limits)[0, i])
    except Exception:  # noqa: BLE001
        return v
    if v > 0 and hi <= 1e-6 and lo < 0:
        v = -v
    return min(hi, max(lo, v))


def set_door(port, spec) -> dict:
    inner = port._inner()
    g = spec.get("gesture") or {}
    name, joint, target = spec.get("instrument"), g.get("joint"), g.get("target")
    art = port._articulation(name)
    if art is None:
        return {"ok": False, "why_not": f"{name}: no articulation in the scene"}
    a, key = art
    names = list(a.joint_names)
    if joint is None:                                 # a storage unit's door: every leaf
        part = str(g.get("part") or "door")
        js = [j for j in names if part in j]
    else:
        js = [joint] if joint in names else []
    if not js:
        return {"ok": False, "why_not": f"{key}: no joint for {joint or g.get('part')}"}
    if target is None:
        target = 0.0 if spec.get("target") in ("shut", "close", "closed") else math.pi / 2
    ids = [names.index(j) for j in js]
    if g.get("presses"):                              # a door driven by its key: every press turns "shut" into "fully open" and back; an even number leaves it as it is
        now = float(_t(a.data.joint_pos)[0, ids[0]])
        target = now if g["presses"] % 2 == 0 else (0.0 if abs(now) > 0.005 else 10.0)
    vals = [_in_limits(a, i, float(target)) for i in ids]
    _write_joints(inner, a, ids, vals)
    for j, v in zip(js, vals):
        _mirror_told(inner, key, j, v)
    return {"ok": True, "unit": key, "joints": dict(zip(js, [round(v, 4) for v in vals])), "_ids": ids, "_vals": vals, "_art": a}


def _loc(port, target):
    """A lab-task place name or world location -> the world location the scene's targets take."""
    return dict(target) if isinstance(target, dict) else port._location(port._inner(), target)


def nearer(port, cid, t, p) -> tuple:
    """(a row of set_spots.json whose setting is on): the helper sets this thing down this much nearer to the front of the station than the middle of its place, well inside the
    place's tolerance, as a person does who has to take it off again: at the middle of the balance's pan a 91 mm bottle leaves no hand room between its two sides."""
    from . import stands as SD

    here, at = json.loads(Path(__file__).with_name("set_spots.json").read_text())["spots"], getattr(t, "key", None)
    e = next((e for e in here if SD._env_on(e) and SD.fnmatchcase(str(cid), e["item"]) and SD.fnmatchcase(str(at), e["place"])), None)
    st = port.SC.stations(port._inner()).get(getattr(t, "station", None)) if e else None
    if st is None:
        return p
    from rua.skills.place.facts import place_tolerance

    tol = place_tolerance(t.kind, 0.03, getattr(t, "item_rot_w", None) is not None, (getattr(t, "grasp", None) or {}).get("seat_tol_m"))
    d, yaw = min(float(e["nearer_m"]), 0.5 * float(tol)), float(st["facing_yaw"])                    # never further than half of what the place's judge allows
    return (float(p[0]) - d * math.cos(yaw), float(p[1]) - d * math.sin(yaw), *p[2:])


def set_items(port, items: dict, settle_s=SETTLE_S) -> dict:
    """{cid: target} -> every item written at its target's rest pose and settled there (god_assist.Probe._set_into, all at once)."""
    inner = port._inner()
    GA, P, M4 = _god()
    from matterix_tasks.chemlab_embodied import crosswalk as X
    from matterix_tasks.chemlab_embodied.reach import qapply

    e = int(getattr(inner, "env_index", 0))
    out, jobs, off = {}, [], False
    now = getattr(inner.scene, "current_locs", None)
    for target in items.values():                       # a seat on another container: from where that one stands at the end of this
        on = (_loc(port, target) or {}).get("on") if isinstance(_loc(port, target), dict) else None              # stretch, else now
        if on and isinstance(now, dict):
            if on in items:
                now[on] = _loc(port, items[on])
            elif hasattr(port, "_locate"):
                port._locate(inner, on)
    own = {(getattr(inner.scene, "containers", None) or {}).get(c) for c in items}      # 12-22: what has a target of its own does not ride along on
    for cid, target in items.items():                  # what it stood on (the reflux tube, long back on its shelf, was written onto the flask again)
        n = (getattr(inner.scene, "containers", None) or {}).get(cid)
        loc = _loc(port, target)
        t = inner.scene.target(loc, cid) if n is not None and isinstance(loc, dict) else None
        why = port.no_body(cid) if n is None and hasattr(port, "no_body") else None      # 12-22 (rooms): its type has no asset (an instrument's own part)
        if why:
            out[cid] = {"ok": True, "text_only": why}
            continue
        if n is None or t is None:
            out[cid] = {"ok": False, "why_not": f"{'no body in the scene' if n is None else 'no place in the scene for ' + str(target)}"}
            continue
        p0, q0 = inner.pose(n)
        try:
            riders = [r for r in M4._riders(inner, n, p0) if r[0] != f"{n}_cap" and r[0] not in own]
        except Exception:  # noqa: BLE001
            riders = []
        det = M4._detach(inner, n) + [k for r in riders for k in M4._detach(inner, r[0], keep=n)]
        off = bool(det or P._holds_off(inner, n)) or off
        p, q = P._seat_pose(inner, n, t)
        p = nearer(port, cid, t, p)
        cap, cap_off, sc = f"{n}_cap", None, inner.P(f"{n}/ScrewCap")
        if sc is not None and cap in inner.env.scene.keys() and bool(sc.on[e]):
            spec = X.asset_spec(inner.scene.assets[n])
            seat = spec.get("cap_seat_m") or (0.0, 0.0, spec["height_m"])
            cap_off = qapply(q, (float(seat[0]), float(seat[1]), float(seat[2]) - float(spec.get("base_offset_m", 0.0))))
        jobs.append({"cid": cid, "n": n, "t": t, "loc": loc, "p": p, "q": q, "cap": cap, "cap_off": cap_off, "riders": riders, "p0": p0, "q0": tuple(float(c) for c in q0), "det": det,
                     "under": None, "tries": []})
    if off:
        inner.hold(0.05)
    for j in jobs:
        u = P._under_rise(inner, j["n"], j["p"])
        j["under"], j["base"] = u, float(u["rise_m"]) if u else 0.0

    def write(j, lift):
        pp = (j["p"][0], j["p"][1], j["p"][2] + j["base"] + lift)
        GA._write_pose(inner, j["n"], pp, j["q"])
        if j["cap_off"] is not None:
            GA._write_pose(inner, j["cap"], tuple(a + b for a, b in zip(pp, j["cap_off"])), j["q"])
        for name, pr, qr in j["riders"]:
            if os.environ.get("HOST2_SET_JOINED", "0") == "1":
                GA._write_pose(inner, name, *goes_along(pp, j["q"], j["p0"], j["q0"], pr, qr))
                continue
            GA._write_pose(inner, name, tuple(pp[i] + pr[i] - float(j["p0"][i]) for i in range(3)), tuple(float(c) for c in qr))
        j["at"] = pp
    todo = list(jobs)
    for lift in GA.LIFTS_M:                            # the lowest write the physics does not push out of a body (row 4128)
        for j in todo:
            write(j, lift)
        if todo:
            inner.hold(float(inner.dt))
        again = []
        for j in todo:
            vx, vy, vz = (float(c) for c in _t(inner.env.scene[j["n"]].data.root_link_lin_vel_w)[e])
            _v, w = GA._vel(inner, j["n"])
            kick = math.hypot(vx, vy) > GA.KICK_V_M_S or vz > GA.KICK_V_M_S or w > GA.KICK_W_RAD_S
            j["tries"].append([round((j["base"] + lift) * 1e3, 1), kick])
            if kick:
                again.append(j)
        todo = again
        if not todo:
            break
    inner.hold(settle_s)
    for j in jobs:
        try:
            seat = M4._seat(inner, j["n"], j["at"])
            if getattr(j["t"], "kind", None) == "clamp" and j["t"].scene_obj in inner.env.scene.keys():
                inner._dclamp_hold_start(j["t"].scene_obj, j["n"])
        except Exception as exc:  # noqa: BLE001
            seat = f"{type(exc).__name__}: {exc}"[:200]
        # a write that was pushed each time may still have ended in the place (a slot's hold took it): verify() reads where it stands
        out[j["cid"]] = {"ok": True, "to": j["t"].key, "slot": seat, "tries": j["tries"], "_loc": j["loc"],
                         **({"pushed": "every write at the place was pushed out of a body"} if j in todo else {})}
    return out


CAP_FAR_M = 0.9      # an open cap further from its container than this lies at another bench


def cap_along(port, row) -> dict:
    """Before a recap (HOST2_CAP_ALONG=0 turns it off): the open cap lies at another bench than its container (the helper laid it down where the container
    stood when a stretch of its work ended, at an instrument say; the container has gone on since): it is laid beside the container, as whoever carries an open
    tube away takes its cap along.  A cap within CAP_FAR_M stays where it lies."""
    if os.environ.get("HOST2_CAP_ALONG", "1") != "1" or row.get("verb_class") != "recap":
        return {}

    def job():
        import torch

        with torch.inference_mode():
            return set_caps(port, {row["item"]: "off"}, along=True).get(row["item"]) or {}
    try:
        return port.Q.submit(job, timeout=600.0)
    except Exception as exc:  # noqa: BLE001 - the verb begins with the cap where it lies
        return {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}


def cap_no_way(port, row, sess) -> dict:
    """HOST2_CAP_NO_WAY=1, a training's recap (host_side.r_verb "trains"; exams never): the open cap lies where no hand can take it (cap_spot.no_way): laid at a free place before the verb begins, where there is
    none (a hood full of pads) at the helper's usual one beside the container.
    -> {} (it can be taken, or not asked) | {"no_way": why, "cap_at" / "cap_room": where it lies now, "still": why it cannot be taken there either}."""
    from . import cap_spot as CS

    if (os.environ.get(CS.NO_WAY) or "0").strip() != "1" or row.get("verb_class") != "recap":
        return {}

    def job():
        import torch

        with torch.inference_mode():
            why = CS.no_way(sess, row["item"])
            if not why:
                return {}
            r = set_caps(port, {row["item"]: "off"}, along="anew").get(row["item"]) or {}
            still = CS.no_way(sess, row["item"])
            return {**{k: r[k] for k in ("cap_at", "cap_room", "why_not") if k in r}, "no_way": why, **({"still": still} if still else {})}
    try:
        return port.Q.submit(job, timeout=600.0)
    except Exception as exc:  # noqa: BLE001 - the verb begins with the cap where it lies
        return {"error": f"no_way: {type(exc).__name__}: {str(exc)[:200]}"}


JAWS_FIRST = "HOST2_JAWS_FIRST"      # default 0: set_caps waits for a clamp's jaws BEFORE it opens the caps.  Opened first, the loose lids of the three cuvettes lay in their
#                                      mouths for the whole wait (a tube in the bench clamp, opened in the same go): the lid's rule read them as on again and switched their guide joint on, the lids
#                                      were then laid 48 to 68 mm beside the cells with that joint on, and all three cells flew out of the drawer (start at verb 234 of the sensitiser, 6 of 6)


def set_caps(port, caps: dict, along=False) -> dict:
    """{cid: 'on' | 'off'}: ScrewCap's own close / open (god_assist.Probe._cap); an open cap goes onto its cell of the station's cap pad,
    or, where the room has no cap pad near the container, onto the surface the container stands on, beside it (_beside).  along: only open caps that lie
    at another bench than their container are laid down anew (cap_along).  HOST2_CAP_FREE_SPOT=1 (cap_spot.py): beside it means the nearest place with room for a hand,
    and a cap the helper laid that has become crowded since is one to be laid anew too.  along="anew": these open caps, at a free place, else beside it (cap_no_way)."""
    from types import SimpleNamespace

    from . import cap_spot as CS

    inner = port._inner()
    GA, _P, _M4 = _god()
    e = int(getattr(inner, "env_index", 0))
    out, off, shut = {}, [], []
    first, opening = os.environ.get(JAWS_FIRST, "0") == "1", []
    for cid, want in caps.items():
        n = (getattr(inner.scene, "containers", None) or {}).get(cid)
        sc = inner.P(f"{n}/ScrewCap") if n is not None else None
        if n is None:
            why = port.no_body(cid) if hasattr(port, "no_body") else None
            out[cid] = {"ok": True, "text_only": why} if why else {"ok": False, "why_not": "not in the scene"}
            continue
        if sc is None or f"{n}_cap" not in inner.env.scene.keys():      # its stopper is no body of its own (rooms: quartz cuvettes): nothing to move
            out[cid] = {"ok": True, "text_only": "no cap body in this scene"}
            continue
        was = bool(sc.on[e])
        out[cid] = {"ok": True, "was": "on" if was else "off"}
        if along == "anew":
            if not was:
                off.append((cid, n))
            continue
        if along:
            far = 0.0 if was else math.dist([float(c) for c in inner.pose(n)[0]][:2], [float(c) for c in inner.pose(f"{n}_cap")[0]][:2])
            if far > CAP_FAR_M:
                out[cid]["along_m"] = round(far, 2)
                off.append((cid, n))
            elif CS.on() and not was and CS.crowded(port, n):
                out[cid]["crowded"] = True
                off.append((cid, n))
            elif not was and CS.astray(port, n) == "on the floor":
                out[cid]["astray"] = "on the floor"
                off.append((cid, n))
            continue
        if (want == "on") == was:                      # as asked already: an open cap stays where it lies
            lost = CS.astray(port, n) if want == "off" else None
            if lost:                                   # HOST2_CAP_LAID=1: put back with the vessel it lay loose on the mouth
                out[cid]["astray"] = lost
                off.append((cid, n))
            continue
        if want == "on":                               # the cap goes onto the neck first: closed from beside it, its thread joint pulls the
            shut.append((cid, n, *inner.pose(n)))      # container over (a vial turned at 14 rad/s)
            sp, sq = sc.seat_pose_w()
            GA._write_pose(inner, f"{n}_cap", (float(sp[e][0]), float(sp[e][1]), float(sp[e][2]) + 0.0005), tuple(float(c) for c in sq[e]))
        if want == "off" and first:
            opening.append(sc)
        else:
            sc.set_value(SimpleNamespace(value={"action": "close" if want == "on" else "open"}, env_ids=[e]))
        if want == "off":
            off.append((cid, n))
    if opening:                                        # the caps stay on until the jaws stand still, then come off and go to their places at once
        _jaws_shut(inner, [n for _cid, n in off])
        for sc in opening:
            sc.set_value(SimpleNamespace(value={"action": "open"}, env_ids=[e]))
    if caps and not along:
        inner.hold(float(inner.dt))                    # applied at the rule's next step
    for cid, n, p0, q0 in shut:                        # should it have been pushed all the same: it stands where it stood
        p1, q1 = inner.pose(n)
        d, a = math.dist([float(c) for c in p0], [float(c) for c in p1]), _angle_deg([float(c) for c in q0], [float(c) for c in q1])
        if d > POS_TOL_M or a > ROT_TOL_DEG:
            out[cid]["pushed"] = [round(d * 1e3, 1), round(a, 1)]
            GA._write_pose(inner, n, tuple(float(c) for c in p0), tuple(float(c) for c in q0))
            inner.hold(float(inner.dt))
    if not opening:
        _jaws_shut(inner, [n for _cid, n in off])
    todo = []
    for cid, n in off:
        spots, why = [], None
        try:
            loc = inner.where(n)[0] or port._loc_now(inner, cid)
            t = inner.scene.target(loc, cid) if loc and not loc.get("robot") else None
            pad = inner.scene.cap_target(t.station, n, near=t)
            spots = [((pad.rest_w[0], pad.rest_w[1], pad.rest_w[2] + 0.002), pad.key)]
        except Exception as exc:  # noqa: BLE001 - no cap pad near it in this room
            why = f"{type(exc).__name__}: {exc}"[:160]
        if along == "anew":
            spots = []
        if not spots:
            free = None
            if CS.on() or along == "anew":
                try:
                    free, no = CS.find(port, n, cid, CS.planned(inner, todo))
                except Exception as exc:  # noqa: BLE001 - the places as before
                    no = f"{type(exc).__name__}: {exc}"[:160]
                out[cid]["cap_room"] = free[1] if free else {"none": no}
                if not free and out[cid].get("crowded"):   # no better place than the one it has: it stays
                    continue
            spots = ([free] if free else []) + (_beside(port, n, taken=CS.planned(inner, todo)) if CS.caps_apart() else _beside(port, n))      # HOST2_CAPS_APART: not where another cap of this go comes to lie
        if not spots:
            out[cid].update(ok=False, why_not=f"no free place for the cap beside it ({why})")
            continue
        yaw = _yaw(inner.pose(n)[1])
        todo.append({"cid": cid, "cap": f"{n}_cap", "spots": spots, "q": (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)), "i": 0, "tries": 0})
    while todo:                                        # each cap at its next spot, low first; kept where it comes to rest there
        for r in todo:
            (x, y, z), _key = r["spots"][r["i"]]
            r["at"] = (x, y, z + (0.0, 0.003)[r["tries"] % 2])
            GA._write_pose(inner, r["cap"], r["at"], r["q"])
            r["tries"] += 1
        inner.hold(0.15)
        again = []
        for r in todo:
            p, q = inner.pose(r["cap"])
            _v, w = GA._vel(inner, r["cap"])
            if math.dist([float(c) for c in p], r["at"]) < 0.02 and float(inner.tilt_deg(q)) < 20.0 and w < GA.KICK_W_RAD_S:
                out[r["cid"]]["cap_at"] = r["spots"][r["i"]][1]
                if CS.on():
                    CS.laid(inner, r["cap"])
                continue
            r["i"] += 1 if r["tries"] % 2 == 0 else 0
            if r["i"] < len(r["spots"]):
                again.append(r)
            else:
                out[r["cid"]].update(ok=False, why_not=f"the cap did not come to rest at any of {len(r['spots'])} places beside it")
        todo = again
    return out


def _jaws_shut(inner, names, limit_s=4.0) -> float:
    """Waits until the jaws of the clamps that close on these containers stand still; -> seconds waited.  12-22: a tube set into the hood's clamp and opened in one go had its
    cap laid 36 mm beside it, between jaws that still had 35 mm to go: they pushed the cap onto the tube's own place, and the exam's verb began with the tube lying over the clamp."""
    own = {c.get("name") for c in (inner.__dict__.get("dclamps") or {}).values() if c.get("obj") in names and c.get("closing")}
    t, still, was = 0.0, 0, None
    while own and t < limit_s and still < 2:
        now = [float(v) for a in sorted(own) for v in _t(inner.env.scene[a].data.joint_pos)[int(getattr(inner, "env_index", 0))]]
        still = still + 1 if was is not None and max(abs(x - y) for x, y in zip(now, was)) < 2e-4 else 0
        was = now
        inner.hold(0.1)
        t += 0.1
    return t


def _yaw(q):
    x, y, z, w = (float(c) for c in q)
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _radius(inner, n):
    from matterix_tasks.chemlab_embodied import crosswalk as X

    try:
        return float(X.asset_spec(inner.scene.assets[n])["radius_m"])
    except Exception:  # noqa: BLE001 - not a container of the scene's table
        return None


def _flat(x, y, z_top, r, depth=0.45):
    """The height of the flat, still surface under a disc of radius r around (x, y), looking down from z_top; None: nothing there, an
    edge, a step, or a movable thing lies in the way."""
    import carb
    import omni.physx

    q = omni.physx.get_physx_scene_query_interface()
    zs = []
    for dx, dy in ((0, 0), (r, 0), (-r, 0), (0, r), (0, -r)):
        h = q.raycast_closest(carb.Float3(x + dx, y + dy, z_top), carb.Float3(0.0, 0.0, -1.0), depth)
        if not h or not h.get("hit"):
            return None
        zs.append(float(h["position"][2]))
    return sum(zs) / len(zs) if max(zs) - min(zs) < 0.003 else None


def _hand_room(x, y, z, rc, up=0.20, side_m=0.040, low_m=0.015, facing=None, palm_room=None) -> bool:
    """Whether a hand coming down from above gets at a cap of radius rc lying at (x, y) on a surface at z (world frame): a thumb on one side
    and the fingers on the other, on some line through its middle (a digit is about 20 mm thick and comes down 15 .. 20 mm beside the cap;
    round a wide cap the two fingers stand 57 mm apart).  Looked at from `up` above: what stands or hangs there is in the way.
    palm_room: the palm's room is asked too (None: as HOST2_CAP_PALM_ROOM says)."""
    import carb
    import omni.physx

    q = omni.physx.get_physx_scene_query_interface()

    def low(px, py):
        h = q.raycast_closest(carb.Float3(px, py, z + up), carb.Float3(0.0, 0.0, -1.0), up + 0.05)
        return not h or not h.get("hit") or float(h["position"][2]) < z + low_m

    def free(k, half):
        c, s = math.cos(k * math.pi / 6), math.sin(k * math.pi / 6)
        return all(low(x + c * r - s * t, y + s * r + c * t) for r in (rc + 0.012, rc + side_m) for t in (-half, 0.0, half))

    wide = 0.036 if rc > 0.022 else 0.018
    if facing is None or not (os.environ.get("HOST2_CAP_PALM_ROOM", "0") == "1" if palm_room is None else palm_room):
        return any(free(k, wide) and free(k + 6, 0.018) for k in range(12))
    from rua.host2 import bodies as BD, scene as SCN
    wide, sides, rows = getattr(SCN.STATE.get("adapter"), "cap_room", BD.HandBody.cap_room)(rc)      # the hand is the body's (the numbers of the first one: HandBody.cap_room)

    def palm(k, side):                                 # the palm and the wrist over the cap and before it; the arm comes from the body's side or from beside
        a = k * math.pi / 6
        if math.cos(a - facing) < 0.25:
            return False
        c, s = math.cos(a), math.sin(a)
        for rr, tt, high in rows:
            for r in rr:
                for t in (side * v for v in tt):
                    h = q.raycast_closest(carb.Float3(x + c * r - s * t, y + s * r + c * t, z + 0.30), carb.Float3(0.0, 0.0, -1.0), 0.30)
                    if h and h.get("hit") and float(h["position"][2]) > z + high:
                        return False
        return True

    return any(free(k, wide) and free(k + 6, 0.018) and any(palm(k, side) for side in sides) for k in range(12))


def _walled(x0, y0, z, x, y, r0) -> bool:
    """Whether something fixed (a hood's or a cabinet's side wall) stands between a container at (x0, y0) and a spot (x, y): looked along the line at height z (world frame).
    a bottle beside the hood's side wall had its cap laid on the bench OUTSIDE the hood."""
    import carb
    import omni.physx

    d = math.hypot(x - x0, y - y0)
    ux, uy, a = (x - x0) / d, (y - y0) / d, r0 + 0.004
    if d <= a:
        return False
    h = omni.physx.get_physx_scene_query_interface().raycast_closest(carb.Float3(x0 + ux * a, y0 + uy * a, z), carb.Float3(ux, uy, 0.0), d - a)
    return bool(h and h.get("hit") and "/RigidObjects_" not in str(h.get("rigidBody") or h.get("collision") or ""))


def _before_body(st, x, y, deep_m=0.48, side_m=0.60) -> bool:
    """Whether a spot (world) lies before the body's place at this station, no deeper than an arm gets onto a bench (0.8 m from the body's middle)."""
    if not st.get("origin_xy"):
        return True
    a = float(st.get("facing_yaw") or 0.0)
    dx, dy = x - float(st["origin_xy"][0]), y - float(st["origin_xy"][1])
    return dx * math.cos(a) + dy * math.sin(a) <= deep_m and abs(-dx * math.sin(a) + dy * math.cos(a)) <= side_m


def _beside(port, n, clear_m=0.012, taken=()) -> list:
    """Free spots for a container's cap: on the surface it stands on or the bench next to that (a vial in a block, a bottle on a balance
    pan): beside it along the bench, in front of it (toward the body), behind it; the nearest first.  [((x, y, z), name)]."""
    from matterix_tasks.chemlab_embodied import crosswalk as X

    from . import cap_spot

    inner = port._inner()
    spec = X.asset_spec(inner.scene.assets[n])
    p, _q = inner.pose(n)
    x0, y0, z0 = float(p[0]), float(p[1]), float(p[2]) - float(spec.get("base_offset_m", 0.0))
    try:
        rc = float(X.asset_spec(spec["cap"])["radius_m"])
    except Exception:  # noqa: BLE001
        rc = max(0.012, 0.8 * float(spec.get("radius_m", 0.02)))
    r0, top = float(spec.get("radius_m", 0.03)), z0 + float(spec.get("height_m", 0.1))
    st = port.SC.stations(inner).get(cap_spot.station_of(port, n)) or {}
    ax, ay = st.get("direction_xy") or (0.0, 1.0)
    yaw = float(st.get("facing_yaw") or 0.0)
    fx, fy = -math.cos(yaw), -math.sin(yaw)            # from the bench toward the body
    o = [float(c) for c in port.SC.env_origin(inner)]
    others = []
    for k in inner.env.scene.rigid_objects.keys():
        if k in (n, f"{n}_cap") or k.startswith("pad_"):
            continue
        try:
            q = inner.pose(k)[0]
        except Exception:  # noqa: BLE001
            continue
        d = math.hypot(float(q[0]) - x0, float(q[1]) - y0)
        if d < 0.7 and abs(float(q[2]) - z0) < 0.35:
            others.append((float(q[0]), float(q[1]), _radius(inner, k) or 0.02))
    others += [(x, y, r + 0.03) for x, y, r in taken]                  # HOST2_CAPS_APART: the caps of the same go, with room for a finger between
    out = []
    h = 0.7071
    for back, gap in [(b, g) for b in (False, True) for g in (0.03, 0.05, 0.08, 0.12, 0.17, 0.23, 0.30)]:      # behind it only when nothing else is free: the hand has to come
        d = r0 + rc + gap                                                                                      # over the open container there (waste bottle, sample tubes)
        for name, ux, uy in (("beside it", ax, ay), ("beside it", -ax, -ay), ("in front of it", fx, fy), ("in front of it", (ax + fx) * h, (ay + fy) * h),
                             ("in front of it", (fx - ax) * h, (fy - ay) * h), ("behind it", -fx, -fy)):
            if (name == "behind it") != back:
                continue
            x, y = x0 + ux * d, y0 + uy * d
            if not all(math.hypot(x - a, y - b) >= r + rc + clear_m for a, b, r in others):
                continue
            z = _flat(x + o[0], y + o[1], top + o[2], rc + 0.004)
            if z is not None and z - o[2] <= z0 + 0.03:
                out.append(((x, y, z - o[2] + 0.002), f"{name}, {d * 1e3:.0f} mm" + (f", {(z0 - z + o[2]) * 1e3:.0f} mm lower" if z0 - z + o[2] > 0.01 else "")))
    # a cap laid 4 mm beside a fixed bottle (lab 2, water_ic) or between a tube and a 22 mm step could not be taken up again by any hand:
    # the spots with room for a hand first, the nearest of them first; none: the nearest as before
    room = {id(s): _hand_room(s[0][0] + o[0], s[0][1] + o[1], s[0][2] + o[2] - 0.002, rc, facing=yaw) for s in out}
    # a spot behind a hood's side wall, or deeper than an arm gets, is no place for a cap a hand has to take up again.  None of the spots round the container good (a full
    # hood): the free spots of that surface before the body, the nearest to the container first
    wall = {id(s): _walled(x0 + o[0], y0 + o[1], z0 + o[2] + 0.15, s[0][0] + o[0], s[0][1] + o[1], r0) for s in out}
    near = {id(s): _before_body(st, s[0][0] + o[0], s[0][1] + o[1]) for s in out}
    if st.get("origin_xy") and not any(room[id(s)] and near[id(s)] and not wall[id(s)] for s in out):
        ox, oy, more = float(st["origin_xy"][0]), float(st["origin_xy"][1]), []
        for i in range(20):
            for j in range(-22, 23):
                f, a = 0.10 + 0.02 * i, 0.02 * j
                more.append((ox - f * fx - a * fy - o[0], oy - f * fy + a * fx - o[1]))
        more.sort(key=lambda q: math.hypot(q[0] - x0, q[1] - y0))
        for x, y, all_round in [(x, y, w) for w in (0.045, 0.004) for x, y in more]:           # first where there is room on every side of it
            if math.hypot(x - x0, y - y0) < r0 + rc + max(0.03, all_round) or not all(math.hypot(x - a, y - b) >= r + rc + max(clear_m, all_round) for a, b, r in others):
                continue
            z = _flat(x + o[0], y + o[1], top + o[2], rc + all_round)
            if z is None or not -0.10 <= z - o[2] - z0 <= 0.03 or not _hand_room(x + o[0], y + o[1], z, rc, facing=yaw) or _walled(x0 + o[0], y0 + o[1], z0 + o[2] + 0.15, x + o[0], y + o[1], r0):
                continue
            return [((x, y, z - o[2] + 0.002), f"{math.hypot(x - x0, y - y0) * 1e3:.0f} mm from it, on the same surface")] + sorted(out, key=lambda s: (wall[id(s)], not near[id(s)], not room[id(s)]))[:11]
    return sorted(out, key=lambda s: (wall[id(s)], not near[id(s)], not room[id(s)]))[:12]


def _body_xy(port):
    """World x, y of the station the body stands at."""
    SC, inner = port.SC, port._inner()
    o = SC.stations(inner)[port.body[2]]["origin_xy"]
    e = SC.env_origin(inner)
    return float(o[0]) + float(e[0]), float(o[1]) + float(e[1])


def put_back(port, snap, own_items=(), own_parts=()) -> dict:
    """What moved since the snapshot and is not the verb's own goes back where it stood (items and caps at rest, door-like parts)."""
    if not snap:
        return {"items": [], "parts": []}
    inner = port._inner()
    GA, _P, M4 = _god()
    e = int(getattr(inner, "env_index", 0))
    sc = inner.env.scene
    o0 = [float(c) for c in sc.env_origins[e]]
    own = set(own_items)
    items, parts = [], []
    near = [_body_xy(port)] + ([snap["xy"]] if snap.get("xy") else [])    # 12-22: the helper may have moved the body on already; the tool of a failed pipetting stayed on the floor (ester k 94)
    names = [n for n in snap["poses"] if n not in own and n in sc.rigid_objects.keys()]
    opened = opened_first(inner, {**snap, "poses": {n: snap["poses"][n] for n in names}}, near)
    for n in names:
        p0 = snap["poses"][n]
        if min(math.hypot(p0[0] - x, p0[1] - y) for x, y in near) > NEAR_M:                # out of the body's reach at these stations: not its doing
            continue
        p1 = [float(c) for c in _t(sc[n].data.root_link_pose_w)[e]]
        d, a = math.dist(p0[:3], p1[:3]), _angle_deg(p0[3:], p1[3:])
        if d <= POS_TOL_M and a <= ROT_TOL_DEG:
            continue
        if n.endswith("_cap"):                         # a cap that is on turns with its neck rule: only one that went somewhere counts
            if d <= POS_TOL_M:
                continue
        M4._detach(inner, n)
        GA._write_pose(inner, n, tuple(p0[i] - o0[i] for i in range(3)), tuple(p0[3:]))
        items.append({"item": n, "mm": round(d * 1e3, 1), "deg": round(a, 1)})
    if items:
        inner.hold(float(inner.dt))
        for r in items:
            p0 = snap["poses"][r["item"]]
            try:
                M4._seat(inner, r["item"], tuple(p0[i] - o0[i] for i in range(3)))
            except Exception:  # noqa: BLE001 - stands on a surface, not in a slot
                pass
    own_p = set(own_parts)
    for k, a, ids, js in _parts(inner):
        was = snap["parts"].get(k) or {}
        q = _t(a.data.joint_pos)[e]
        todo = [(i, j, was[j]) for i, j in zip(ids, js) if j in was and (k, j) not in own_p and abs(float(q[i]) - was[j]) > PART_TOL]
        if todo:
            _write_joints(inner, a, [i for i, _j, _v in todo], [v for _i, _j, v in todo])
            for i, j, v in todo:
                _mirror_told(inner, k, j, v)
                parts.append({"part": f"{k}:{j}", "was": round(v, 4), "found": round(float(q[i]), 4)})
    return {"items": items, "parts": parts, **({"opened_first": opened} if opened else {})}


# ------------------------------------------------------------------------------------------------ the body
def _near(inner, xy, r=NEAR_M) -> dict:
    """{name: pose in the world} of every movable body within r of a point."""
    e, sc, out = int(getattr(inner, "env_index", 0)), inner.env.scene, {}
    for n in sc.rigid_objects.keys():
        try:
            p = [float(c) for c in _t(sc[n].data.root_link_pose_w)[e]]
        except Exception:  # noqa: BLE001
            continue
        if math.hypot(p[0] - xy[0], p[1] - xy[1]) <= r:
            out[n] = p
    return out


def _in_hand_paths(port) -> tuple:
    """HOST2_OWN_CAP=1 (room/route.own_things: the same for the walk) with HOST2_SET_INTO=1: what the hands hold, its cap and what sits on it do not stand in the way of the helper's own set-down
    (a capped tube brought to its place was "a thing a joint moves": the robot was set 0.10 to 0.15 m too far back at 6 of 6 such places, 0 of 12 others)."""
    if os.environ.get("HOST2_OWN_CAP", "0") != "1":
        return ()
    inner, h = port._inner(), hands_hold(port)
    sc = inner.env.scene
    names = {m for n in h for m in (n, f"{n}_cap")} | set(_riding(inner, h))
    return tuple(str(sc[n].cfg.prim_path).replace("env_.*", "env_0") for n in sorted(names) if n in sc.rigid_objects.keys())


def _free_backs(port, st, backs, u) -> tuple:
    """setdown.free_backs for the body in the pose it is set down in (arms in); anything that cannot be asked: the distances as they are."""
    from rua.host2.room import setdown as SDN

    from . import stand_clear as SCL

    SC, inner = port.SC, port._inner()
    ad, bs, f = SC.STATE["adapter"], port.body[0], float(st["facing_yaw"])
    at = lambda dv: ad.frame_from_front(st["origin_xy"][0], st["origin_xy"][1], u, ad.v_default + dv, f, st["direction_xy"])  # noqa: E731
    try:
        floor = SCL._floor(port, st, f, *at(0.0))
        return SDN.free_backs(SDN.room_of(bs), getattr(ad, "footprint_m", lambda _s: None)(bs), f, at, tuple(backs), lambda dv: floor(0.0, dv), lambda dv: SCL._shapes_free(port, *at(dv), f),
                              _in_hand_paths(port))
    except Exception as e:  # noqa: BLE001 - then as before
        print(f"[host2] setdown (stand): {type(e).__name__}: {e}", flush=True)
        return tuple(backs), []


def goes_along(p, q, p0, q0, pr, qr) -> tuple:
    """HOST2_SET_JOINED=1: where a thing that sits in another one goes when that one is set from (p0, q0) to (p, q): along as one piece, turned as it is turned.  Before, the
    reflux tube kept the tilt and the offset it had in the hand while its flask was set upright: it stood askew in the neck and the two threw each other out of the ring (campaign, command 38:
    all 8 writes, 3 of 3 simulators; with this the first write stands).  Quaternions x y z w, as reach.qmul.  -> (place, quaternion)"""
    from matterix_tasks.chemlab_embodied.reach import qapply, qmul

    q, q0, qr = (tuple(float(c) for c in x) for x in (q, q0, qr))
    turn = qmul(q, (-q0[0], -q0[1], -q0[2], q0[3]))
    off = qapply(turn, tuple(float(pr[i]) - float(p0[i]) for i in range(3)))
    return tuple(float(p[i]) + off[i] for i in range(3)), qmul(turn, qr)


ASIDE_U_M = tuple(round(side * 0.01 * i, 2) for i in range(1, 41) for side in (-1, 1))     # along the line, the nearest first
ASIDE_IN_M = tuple(round(0.05 * i, 2) for i in range(0, 15))                              # further back: the last straight leg of a walk (route.py sets the body down clear of the door and brings it in)
ASIDE_ROUND_M = 0.15                                           # what stands this far round the body's rectangle is held against its shapes too: the arms stand out of it
ASIDE_BESIDE_M = (0.02, 0.01, 0.0)                               # the room asked for to either side; the next only where no place of the line has it


def walk_aside(port, station) -> tuple | None:
    """HOST2_WALK_ASIDE=1: where an automatic walk ends when a part of the station that is open hangs into the middle of its line (lab 2's fridge door at the wrist, the
    diffractometer's leaf and the gas chromatograph's oven door at the chest: the walk stopped against it: all 13 of 2019 walks of the training that did not arrive): the nearest place on the
    line where the body, as it holds itself now, stands clear of it and comes straight in clear of it (its own shapes, stand_clear._shapes_free), with ASIDE_BESIDE_M to either side.  None: the middle of the line, as always:
    nothing jointed is near, the real shapes pass each other, no place is free, or nobody can say."""
    if os.environ.get("HOST2_WALK_ASIDE", "0") != "1":
        return None
    from rua.host2.room import setdown as SDN

    from . import stand_clear as SCL

    SC, inner = port.SC, port._inner()
    ad, bs, st = SC.STATE["adapter"], port.body[0], SC.stations(inner).get(station)
    room, fp = SDN.room_of(bs), getattr(ad, "footprint_m", lambda _s: None)(bs)
    if st is None or room is None or fp is None:
        return None
    f, v = float(st["facing_yaw"]), float(ad.v_default)
    at = lambda u, dv: ad.frame_from_front(st["origin_xy"][0], st["origin_xy"][1], u, v + dv, f, st["direction_xy"])  # noqa: E731
    way = (fp[0] - max(ASIDE_IN_M), *fp[1:])                       # the outline drawn out along the last leg
    if not SDN.meets(room, at(0.0, 0.0), f, way):
        return None
    seen = {}

    def clear(u):
        k = round(u, 3)
        if k not in seen:
            seen[k] = all(SCL._shapes_free(port, *at(k, dv), f, ASIDE_ROUND_M) for dv in ASIDE_IN_M)
        return seen[k]
    for m in ASIDE_BESIDE_M:                                       # room to either side (lab 4's fridge door passed the shapes by less than 1 mm on paper, the wrist met it 6 of 6)
        u = next((u for u in (0.0, *ASIDE_U_M) if clear(u) and clear(u - m) and clear(u + m)), None)
        if u is not None:
            return (u, v) if u else None
    return None


def stand(port, station, backs=STANDOFF_M, u=0.0) -> dict:
    """The body at the station's line (u 0, its own standoff, further back when it would touch something standing there), arms in the
    carry pose, hands empty (as at an episode's start).  backs: how much further back, tried in this order, and u: how far along the line (stand_clear.py)."""
    SC, inner = port.SC, port._inner()
    ad, bs = SC.STATE["adapter"], port.body[0]
    table = SC.stations(inner)
    st = table.get(station)
    if st is None:
        return {"ok": False, "why_not": f"no station {station!r}"}
    GA, _P, _M4 = _god()
    o0 = [float(c) for c in SC.env_origin(inner)]
    inside = []
    if os.environ.get("HOST2_SET_INTO", "0") == "1":     # never into an open leaf, a drawer, a lid (the walk asks the same: room/setdown.py)
        backs, inside = _free_backs(port, st, backs, float(u))
        if not backs:
            return {"ok": False, "station": station, "why_not": f"no place free to stand at {station}: in the way {', '.join(p.rsplit('/', 1)[-1] for p in inside[:4])}"}
    port.body[2] = station
    inner.station = station
    own = {m for n in hands_hold(port) for m in (n, f"{n}_cap")}     # what a hand held falls when the body goes to its new place: not something the body touched (it was, and the robot stood 20 cm back)
    own |= _riding(inner, hands_hold(port))              # nor what sits on it (a reflux tube on its flask)
    was = {n: p for n, p in _near(inner, _body_xy(port)).items() if n not in own}
    out = {"ok": True, "station": station, **({"set_back_from": [p.rsplit("/", 1)[-1] for p in inside]} if inside else {})}
    for dv in backs:
        x, y = ad.frame_from_front(st["origin_xy"][0], st["origin_xy"][1], float(u), ad.v_default + dv, st["facing_yaw"], st["direction_xy"])
        ad.place(bs, x, y, o0[2], st["facing_yaw"], station)
        inner.hold(2 * float(inner.dt))
        now = _near(inner, _body_xy(port), NEAR_M + 0.5)
        moved = [n for n, p in was.items() if n in now and (math.dist(p[:3], now[n][:3]) > POS_TOL_M or _angle_deg(p[3:], now[n][3:]) > ROT_TOL_DEG)]
        for n in moved:
            GA._write_pose(inner, n, tuple(was[n][i] - o0[i] for i in range(3)), tuple(was[n][3:]))
        if not moved:
            break
        out.setdefault("touched", {})[f"{dv:.2f}"] = moved[:6]
    out["back_m"] = dv
    return out


def hands_hold(port) -> list:
    ad, bs = port.SC.STATE["adapter"], port.body[0]
    out = []
    for h in ad.hands(bs):
        o = ad.holding(bs, h) or ad.gripped(bs, h)
        if o and o not in out:
            out.append(o)
    return out


def keep(port, item, station, moves_base) -> dict:
    """The item the text world has in the hand and a hand still holds: the arms tucked by the body's own control (and, for a base verb,
    the body's own base control run to the station).  -> {'ok': still held, upright enough}."""
    SC, inner = port.SC, port._inner()
    ad, bs = SC.STATE["adapter"], port.body[0]
    n = (getattr(inner.scene, "containers", None) or {}).get(item, item)
    rec = {"item": item, "controls": []}
    if n not in hands_hold(port):
        return dict(rec, ok=False, why_not="no hand holds it")
    acts = [{"control": "walk_pose"}] + ([{"control": "base", "station": station, "u_m": 0.0, "v_m": ad.v_default}] if moves_base else [])
    for a in acts:
        o = _walk_pose(port) if a["control"] == "walk_pose" else ad.act(bs, dict(a))["outcome"]
        rec["controls"].append([a["control"], o.get("status"), o.get("reason")])
        if o.get("status") != "reached" or n not in hands_hold(port):
            return dict(rec, ok=False, why_not=f"{a['control']}: {o.get('status')} {o.get('reason') or ''}, held {hands_hold(port)}")
    if moves_base:
        port.body[2], inner.station = station, station
    tilt = float(inner.tilt_deg(inner.pose(n)[1]))
    return dict(rec, ok=tilt <= KEEP_TILT_DEG, tilt_deg=round(tilt, 1), **({} if tilt <= KEEP_TILT_DEG else {"why_not": "leans in the hand"}))


def _walk_pose(port) -> dict:
    """The body upright with its arms in the pose a walk asks for (what a hand grips goes with that hand), set, not driven; by the body's
    own tuck where a body has no such function.  On the simulator's thread, in inference mode."""
    from rua.host2.room import carry as CY

    inner = port._inner()
    ad, bs = port.SC.STATE["adapter"], port.body[0]
    f = getattr(ad, "walk_pose", None)
    if f is None:                                      # by its own controls: tuck, else upright first with the hands where they are
        o = ad.act(bs, {"control": "tuck"})["outcome"]
        if o.get("status") != "reached":
            ad.act(bs, {"control": "posture", "lean_deg": 0.0, "turn_deg": 0.0, "keep_hands": True})
            o = ad.act(bs, {"control": "tuck"})["outcome"]
        return o

    def carry(name, palm0, palm1):
        plan = CY.movers(inner.env, [name])
        return CY.move(plan, palm0, palm1) if plan else []
    return f(bs, carry)


def walk_pose(port):
    """_walk_pose as one job; None for a port with no simulator."""
    if getattr(port, "Q", None) is None or getattr(port, "r", None) is None:
        return None

    def job():
        import torch

        with torch.inference_mode():
            return _walk_pose(port)
    return port.Q.submit(job, timeout=600.0)


def ready_pose(port) -> dict:
    """Where the hands wait at the station for a hand step (HandBody.ready_pose): in front, above bench height, an
    item held brought up with its hand; lower where something is in the way.  A body without it, or HOST2_ARRIVE=tucked: as the walk left
    them.  On the simulator's thread, in inference mode.  -> {arrival: 'ready' | 'carry' | 'tucked', ...}"""
    from rua.host2.room import carry as CY

    f = getattr(port.SC.STATE["adapter"], "ready_pose", None)
    if f is None or os.environ.get("HOST2_ARRIVE") == "tucked":
        return {"arrival": "tucked"}
    inner, snap = port._inner(), snapshot(port)

    def carry(name, palm0, palm1):
        plan = CY.movers(inner.env, [name])
        return CY.move(plan, palm0, palm1) if plan else []

    def moved(held):                                   # HOST2_GLASS_SCREWED=1: what sits on the held item (a reflux tube on its flask) came up with it
        return disturbed(port, snap, list(CY.movers(inner.env, held) or held) if os.environ.get("HOST2_GLASS_SCREWED") == "1" else held)
    return f(port.body[0], carry, lambda name: [float(c) for c in inner.pose(name)[0]], lambda: put_back(port, snap), moved)


def arrive(port) -> dict:
    """ready_pose as one job (after a placed walk); lost: what a hand held before it and none holds after it.  {} for a port with no simulator."""
    if hasattr(port, "arrive"):                       # the stand-in
        return port.arrive()
    if getattr(port, "Q", None) is None or getattr(port, "r", None) is None:
        return {}

    def job():
        import torch

        with torch.inference_mode(), _Hold(port):      # what a try pushed is put back with the body holding still, the grip's drives on
            had = hands_hold(port)
            r = ready_pose(port)
            lost = [n for n in had if n not in hands_hold(port)] if had else []
            return dict(r, **({"lost": lost} if lost else {}))
    return port.Q.submit(job, timeout=600.0)


def pushed(port, snap, station) -> list:
    """After a placed walk: the things near the station that no longer stand where they stood before it (what a hand holds left out) are
    put back at rest -> their names."""
    if not snap or getattr(port, "Q", None) is None:
        return []

    def job():
        import torch

        inner = port._inner()
        port.body[2] = station if station in port.SC.stations(inner) else port.body[2]
        held = hands_hold(port)
        own = set(held) | {f"{n}_cap" for n in held}
        with torch.inference_mode(), _Hold(port):
            r = put_back(port, dict(snap, parts={}), own_items=own | _riding(inner, held))
        return [i["item"] for i in r["items"]]
    return port.Q.submit(job, timeout=600.0)


def _riding(inner, held) -> set:
    """What rides on the held things (caps, slot occupants): moved with them over a walk (room/carry.py)."""
    from rua.host2.room import carry as CY

    try:
        return set(CY.movers(inner.env, list(held)) or {})
    except Exception:  # noqa: BLE001
        return set()


# ------------------------------------------------------------------------------------------------ an item into the hand (the second piece)
@functools.lru_cache(maxsize=None)
def grips(body) -> dict:
    """rua/bodies/<body>/grips.json, {} when that body has none: {'grips': [{id, kinds, cap: on | off | any, hand, shape, item_in_palm,
    joints, targets, evidence}, ...], 'hand_first': {what: hand}}; what, looked up in this order: 'ITEM|off' or 'ITEM|on' (its cap),
    'KIND|off' or 'KIND|on', ITEM, KIND."""
    p = Path(__file__).resolve().parents[2] / "bodies" / str(body) / "grips.json"
    return json.loads(p.read_text()) if p.is_file() else {}


def _env_on(e) -> bool:
    """12-23: a grip that names a setting ("env": "HOST2_X") counts only while that setting is on; unset or 0 = the table as it was."""
    return not e.get("env") or os.environ.get(str(e["env"]), "0").strip() not in ("", "0")


def grips_for(body, kind, cap_on, item=None, at=None, fitted=False, to=None, act=None) -> list:
    """The recorded grips of that kind of item with its cap as it is; first the hand that reached, in runs judged OK, where such an item goes.  A grip may name the places ("at": shell
    patterns) an item is taken from with it: then it is the first one there and no grip anywhere else (a crucible out of the desiccator goes to the balance's pan).
    fitted: glass sits on it (a reflux tube screwed on its flask, room/fitted.py): only the grips recorded so ("fitted": true), and those only then.
    to: where the task sets the item down next, when that is known: a grip that names such places ("to": shell patterns) is the first one for them and no grip for any other.
    act: what the task does next with the item held, when that asks for a hold of its own (syringe_plunger.next_act): a grip that names it ("acts") is the first one then and no grip else."""
    from fnmatch import fnmatchcase

    lib = grips(body)
    cap = "on" if cap_on else "off"
    out = [g for g in lib.get("grips") or [] if kind in g["kinds"] and _env_on(g) and bool(g.get("fitted")) == bool(fitted) and g.get("cap", "any") in ("any", cap) and (not g.get("at") or any(fnmatchcase(str(at), p) for p in g["at"]))
           and (not g.get("to") or any(fnmatchcase(str(to), p) for p in g["to"])) and (not g.get("acts") or act in g["acts"])]
    first = lib.get("hand_first") or {}
    hand = next((first[k] for k in (f"{item}|{cap}", f"{kind}|{cap}", item, kind) if k in first), None)
    return sorted(out, key=lambda g: (not (g.get("at") or g.get("to") or g.get("acts")), bool(hand) and g["hand"] != hand))


def _centred() -> bool:
    """HOST2_GIVE_CENTRED=1 (default 0 = as before): one hand-over of an open 2 ml vial in ten closes beside the vial's middle; the vial then turns in the fingers on the first
    walk and 6 of 24 vials whose fingers had closed below 13.0 mm fell out on the second (0 of 47 of the others; records of 12-22 and 12-23); but with this on 2 of 24 were still lost on the second walk, gripped at 13.1 and 15.3 mm: no measurable gain, not the whole cause.  So: a thing that has slid in the closing fingers is handed over again (at most GIVE_TRIES times a grip), then the next grip."""
    return os.environ.get("HOST2_GIVE_CENTRED", "0") == "1"


def _wide_mm(inner, n) -> float:
    try:
        from matterix_tasks.chemlab_embodied import crosswalk as X

        return 2e3 * float(X.asset_spec(inner.scene.assets[n])["radius_m"])
    except Exception:  # noqa: BLE001 - no spec: a small thing
        return 0.0


def slid_mm(port, n, g) -> float | None:
    """How far the item n has moved in the hand from where the recorded grip g has it; None when the body cannot say where its palm is."""
    inner, ad, bs = port._inner(), port.SC.STATE["adapter"], port.body[0]
    palm = getattr(ad, "palm_now", None)
    if palm is None or not g:
        return None
    p, R = palm(bs, g["hand"])
    x = [float(c) for c in _t(inner.env.scene[n].data.root_link_pose_w)[int(getattr(inner, "env_index", 0))]][:3]
    d = [x[i] - float(p[i]) for i in range(3)]
    return 1e3 * math.dist([sum(float(R[k][i]) * d[k] for k in range(3)) for i in range(3)], [float(c) for c in g["item_in_palm"]["p"]])


def give(port, item, lost=()) -> dict:
    """The item set into one of the body's hands by a recorded grip (module doc, pick), the body standing at its station with empty hands;
    lost: [(grip, why)] that held it just now and lost it again, not tried once more.  -> {ok, hand, grip, tilt_deg} | {ok: False, why_not}:
    then everything stands where it stood before."""
    from rua.host2.room import carry as CY, fitted as FI

    inner = port._inner()
    ad, bs = port.SC.STATE["adapter"], port.body[0]
    n = (getattr(inner.scene, "containers", None) or {}).get(item)
    kind = getattr((getattr(getattr(inner, "world", None), "containers", None) or {}).get(item), "type_id", None)
    if n is None or getattr(ad, "take", None) is None:
        return {"ok": False, "why_not": "no body of that name in this scene" if n is None else "this body has no recorded grips"}
    from .stands import key_of

    try:
        at = key_of(inner.where(n)[0])
    except Exception:  # noqa: BLE001 - a scene that cannot tell where an item stands: the grips for anywhere
        at = None
    from rua.skills import _next_place as NP

    asked, nx = [], port.__dict__.get("next_for") and port.next_for(item) if NP.on(NP.GRIP) and hasattr(port, "__dict__") else None      # where the task sets it down next
    from rua.host2 import syringe_plunger as SPL                        # a syringe that is emptied next is held so that its plunger is free
    act = SPL.next_act(port, item, n)
    own = grips_for(getattr(ad, "name", None), kind, inner.cap_on(n) is not False, item, at, **({"to": nx["place"]} if nx else {}), **({"act": act} if act else {}), fitted=FI.on(inner) and bool(set(CY.movers(inner.env, [n]) or ()) - {n, f"{n}_cap"}))
    if not own:
        return {"ok": False, "kind": kind, "why_not": f"no grip recorded for {kind}"}
    own = [g for g in own if g.get("id") not in dict(lost)]
    if nx:
        first = [g for g in own if g.get("acts")]
        own = itertools.chain(first, NP.in_order(port, item, nx, [g for g in own if not g.get("acts")], asked, port.__dict__.get("next_task")))          # a grip that is clear there first; asked when it is its turn
    fits = {"next_place": nx["place"], "asked": asked} if nx else {}
    if _centred():
        own, again = (g for g in own for _k in range(GIVE_TRIES)), set()          # once more only after a grip beside the middle
    snap, tried = snapshot(port), [why for _grip, why in lost]
    _GA, _P, M4 = _god()
    e = int(getattr(inner, "env_index", 0))
    last = None
    for g in own:
        same, last = last is g, g
        if _centred() and same and id(g) not in again:
            continue
        if ad.holding(bs, g["hand"]) or ad.gripped(bs, g["hand"]):
            tried.append(f"{g['hand']}: not empty")
            continue
        plan = CY.movers(inner.env, [n])               # with its cap, when that is on
        M4._detach(inner, n)

        def write(root):
            CY.move(plan, [float(c) for c in _t(inner.env.scene[n].data.root_link_pose_w)[e]], root)

        def watch():
            """The contact sensing covers the item and this station (it may have been made for another one)."""
            if len(port.body) < 5:                     # no verb was opened yet (a start in the middle of a carry): port.session's fifth entry
                port.body.append(None)
            if n in ad.watched_objects(bs) and port.body[4] == port.body[2]:
                return False
            port._rewatch(inner)
            return True
        try:
            r = ad.take(bs, n, g, write, watch)
        except Exception as exc:  # noqa: BLE001 - the item then stays with the helper, as before there were grips
            r = {"why_not": f"{type(exc).__name__}: {exc}"[:200]}
        bad, back = r.get("why_not"), None
        for _k in range(5 if not bad and r.get("holding") == n and _slender(inner, n) and getattr(ad, "straighten", None) is not None else 0):       # a tube hangs upright in the hand
            if not GIVE_UPRIGHT_DEG < float(inner.tilt_deg(inner.pose(n)[1])) <= GIVE_TILT_DEG:
                break
            try:
                u = ad.straighten(bs, n, g["hand"], [float(c) for c in _t(inner.env.scene[n].data.root_link_pose_w)[e]], write)
            except Exception:  # noqa: BLE001 - it stays as the grip had it
                break
            if not u.get("ok"):
                break
            r["holding"] = u.get("holding")
            if r["holding"] != n:
                break
        if not bad:
            tilt = float(inner.tilt_deg(inner.pose(n)[1]))
            gone = disturbed(port, snap, list(plan))       # what sits on the item (a reflux tube on its flask) goes with it, as it was moved
            if gone and r.get("holding") == n and tilt <= GIVE_TILT_DEG:
                back = gone[:3]
                # what the item stood in gives way when it leaves (a reflux tube out of its flask's neck: the flask moves 2-3 mm).  That goes
                # back where it stood, as after every failed try; what a hand still pushes moves again and refuses the grip
                put_back(port, snap, own_items=set(plan))
                inner.hold(GIVE_AGAIN_S)
                r["holding"], tilt, gone = n if ad.holding(bs, g["hand"]) == n else None, float(inner.tilt_deg(inner.pose(n)[1])), disturbed(port, snap, list(plan))
            bad = f"the hand holds {r.get('holding') or 'nothing'}" if r.get("holding") != n else \
                f"leans {tilt:.0f} deg" if tilt > GIVE_TILT_DEG else f"moved {', '.join(gone[:3])}" if gone else None
        off = slid_mm(port, n, g) if not bad and _centred() else None
        if _centred():
            again.discard(id(g))
            if off is not None and off > max(GIVE_SLID_MM, 0.25 * _wide_mm(inner, n)):
                bad = f"slid {off:.0f} mm in the fingers"
                again.add(id(g))
        if not bad:
            return {"ok": True, "hand": g["hand"], "grip": g.get("id"), "kind": kind, "tilt_deg": round(tilt, 1), **fits, **({"neighbours_put_back": back} if back else {}), **({"tried": tried} if tried else {})}
        tried.append(f"{g['hand']} {g.get('id')}: {bad}")
        _take_back(port, snap, plan)
    return {"ok": False, "kind": kind, "why_not": "; ".join(tried)[:400], **fits}


def _slender(inner, n) -> bool:
    """A tube: at least six times as tall as it is thick (a bottle in the hand may lean a degree or two; a tube has a hole to go into)."""
    try:
        from matterix_tasks.chemlab_embodied import crosswalk as X

        s = X.asset_spec(inner.scene.assets[n])
        return float(s["height_m"]) >= 12.0 * float(s["radius_m"])
    except Exception:  # noqa: BLE001 - no spec: as before
        return False


def _take_back(port, snap, names):
    """Out of the hand again: the item (names: with its cap) and everything else where the snapshot has it, the arms tucked."""
    inner = port._inner()
    GA, _P, M4 = _god()
    o0 = [float(c) for c in inner.env.scene.env_origins[int(getattr(inner, "env_index", 0))]]

    def away():
        for n in names:
            p = snap["poses"][n]
            at = tuple(p[i] - o0[i] for i in range(3))
            GA._write_pose(inner, n, at, tuple(p[3:]))
            try:
                M4._seat(inner, n, at)
            except Exception:  # noqa: BLE001 - it stood on a surface, not in a slot
                pass
    away()
    _walk_pose(port)
    away()
    put_back(port, snap, own_items=set(names))


# ------------------------------------------------------------------------------------------------ the two entries of the host routes
def take_snapshot(port):
    """snapshot() on the simulator's main thread; None for a port with no simulator."""
    if getattr(port, "Q", None) is None or getattr(port, "r", None) is None:
        return None
    return port.Q.submit(lambda: snapshot(port), timeout=600.0)


def needle_start() -> bool:
    """HOST2_NEEDLE_START=1 (default 0): `robot fit-needle` / `remove-needle` that the text world did BEFORE the start command reach the scene.  The
    driver queues them with the instrument calls of that stretch (executor._push), and scene_port.apply_world_calls dropped them as calls of an instrument the scene
    does not have: an episode that began right at a draw stood there with a bare syringe (lab 4 PLGA k 94: the tip 123 mm over the water, no draw possible)."""
    return os.environ.get("HOST2_NEEDLE_START", "0") == "1" and os.environ.get("HOST2_NEEDLE_STEP", "0") == "1"


def assist(port, specs, snap=None, holding=None, mirror=(), hand_over=False) -> dict:
    """hand_over: an item the text world has in the hand and no hand holds is set into one (give).  mirror: the text world's lab time and
    instrument calls of that stretch [{calls, advance_s}, ...], in order, applied to the scene's world first (scene_port.mirror_into), so
    the build's joint mirror moves those parts while the scene settles."""
    f = getattr(port, "assist", None)
    if callable(f):                                    # a port with its own (the stand-in scene)
        return f(specs, snap=snap, holding=holding, mirror=list(mirror or []), hand_over=hand_over)

    def job():
        from . import scene_port as SP
        from . import told as TD

        person = []                                       # HOST2_NEEDLE_START: the lab's own needle steps before the start command, done once everything stands
        done, own, told = [], TD.Own(), TD.on()           # HOST2_PARTS_TOLD: own = parts the instrument itself moved after the last hand did
        world = getattr(port._inner(), "world", None)
        for m in mirror or []:
            own.after = m.get("after")                 # (HOST2_START_DOORS)
            if needle_start():
                person += [c for c in m.get("calls") or [] if c.get("robot_verb")]
                m = dict(m, calls=[c for c in m.get("calls") or [] if not c.get("robot_verb")])
            if world is not None:
                r = (TD.mirror_into(port, world, m.get("calls") or [], float(m.get("advance_s") or 0.0), tag="l6assist", own=own) if told else
                     SP.mirror_into(world, m.get("calls") or [], float(m.get("advance_s") or 0.0), tag="l6assist"))
                done.append(bool(r["changed_any"]))
                if done[-1] and callable(getattr(port, "retarget", None)):
                    port.retarget(r["own"] if told else r)      # 12-22: a lid the text world opened is held open by its own drive (room/port.py)
        settle = max(SETTLE_S, float(getattr(port, "MIRROR_SETTLE_S", 1.5))) if any(done) else SETTLE_S
        out = apply(port, TD.left_to_the_hand(specs, own) if own else specs, snap=snap, holding=holding, settle_s=settle, hand_over=hand_over)
        if own:
            out["by_the_instrument"] = sorted(f"{i}:{j}" for i, j in own)
        if person:                                       # in their order: a needle fitted and taken off again ends in the sharps box, as on the way with the hands
            out["person_steps"] = [port._person_step(port._inner(), world, c) for c in person]
        if mirror:
            out["mirrored"] = {"n": len(done), "changed": sum(done)}
        return out
    return port.Q.submit(job, timeout=3000.0)


# ------------------------------------------------------------------------------------------------ one call
def apply(port, specs, snap=None, holding=None, settle_s=SETTLE_S, hand_over=False) -> dict:
    """_apply() in torch's inference mode, as the build's rules step in a verb (their state tensors are inference tensors)."""
    import torch

    with torch.inference_mode():
        return _apply(port, specs, snap, holding, settle_s, hand_over)


def _apply(port, specs, snap, holding, settle_s, hand_over=False) -> dict:
    """(main thread) specs = one verb, or a stretch of the task; holding = the item the text world has in the hand before them (None:
    empty); hand_over: module doc, pick.  -> {done, how, why_not, held: the item in the robot's hand, handed: how it came there or why it
    did not, helper: the item now with the helper, put_back, ...}."""
    t0 = time.time()
    inner = port._inner()
    N = net(specs)
    from . import laid_first as LFI                                   # HOST2_LAID_FIRST
    from . import part_riders as PRI

    out = {"n_specs": len(specs), "station": N["station"] or port.body[2]}
    if os.environ.get("HOST2_CONTENT_MASS", "0") == "1":           # what the stretch's pours, pipettings and scrapes moved weighs in the other vessel now
        from rua.host2.room import content_mass as CMA

        out["weighs_g"] = CMA.passed(inner, specs, port.body[0])
    one = specs[0].get("verb_class") if len(specs) == 1 else None
    with _Hold(port):
        kept = None
        if holding and one is not None and one not in ("pick", "place"):
            kept = keep(port, holding, out["station"], one == "base")
            out["keep"] = kept
        first = os.environ.get(DOORS_FIRST, "0") == "1"
        ride, kept_in_hand = first and bool(N["doors"]) and PRI.on(), bool(kept and kept["ok"])      # HOST2_RIDERS_ALONG: what sits in a part goes along with it
        if ride and not kept_in_hand:
            PRI.step_back(port, out["station"], snap)
        laid = LFI.lay(port, specs) if first and LFI.on() and len(specs) > 1 else {}      # 12-24 (HOST2_LAID_FIRST): what lies in a part that was turned after it, laid as the part stood then
        on_links = PRI.joined(inner) if ride else {}
        doors = {k: set_door(port, s) for k, s in N["doors"].items()} if first else {}
        if ride:
            out["riders"] = PRI.go_along(port, doors, on_links)
            snap = PRI.without(snap, out["riders"])
        if doors and os.environ.get(LEAF_NOW, "0") == "1":      # one step, so that the leaf stands where its joint says before stand() below looks for the body's place: PhysX' own
            inner.hold(float(inner.dt))                         # poses and questions show the leaf as it was until a step has run (X-ray cabinet: 4 first starts of 4 with the body in the open leaf)
            for d in doors_off(inner, doors):
                _write_joints(inner, d["_art"], d["_ids"], d["_vals"])
        if not (kept and kept["ok"]):
            out["body"] = stand(port, out["station"])
            for d in doors_off(port._inner(), doors):          # the body touched it on its way down
                _write_joints(inner, d["_art"], d["_ids"], d["_vals"])
        own = set()
        for c in list(N["own"]) + ([holding] if holding else []):
            n = (getattr(inner.scene, "containers", None) or {}).get(c)
            if n is not None:
                own |= {n, f"{n}_cap"}
        if not first:
            doors = {k: set_door(port, s) for k, s in N["doors"].items()}
        own_parts = {(d["unit"], j) for d in doors.values() if d.get("ok") for j in d["joints"]}
        # the item of a failed pick, of a failed verb on it and one that fell out of the hand: back where it stood, unless placed below
        back = set() if (kept and kept["ok"]) else {n for n in own}
        out["put_back"] = put_back(port, snap, own_items=own - back, own_parts=own_parts)
        for cid, op in N["valves"].items():
            from rua.skills.valve import state as VS

            out.setdefault("valves", {})[cid] = VS.set_start(inner, cid, op)
        for cid, up in (N.get("regs") or {}).items():
            from rua.skills.regulator import state as RS

            out.setdefault("regs", {})[cid] = RS.set_start(inner, cid, up)
        if N["lines"]:                               # a tube end on each port the stretch leaves plugged, the others back on their pad
            try:
                from rua.host2.room import plug2 as _P2

                out["lines"] = _P2.set_lines(inner, N["lines"])
            except Exception as exc:  # noqa: BLE001
                out["lines"] = {"error": f"{type(exc).__name__}: {exc}"[:200]}
        items = {c: t for c, t in N["items"].items() if c and c not in laid}                  # HOST2_LAID_FIRST: laid already
        due = caps_due(inner, snap, N["caps"])
        if due:
            N["caps"].update({c: "on" for c in due})
            out["caps_back"] = due
        on = {c: v for c, v in N["caps"].items() if v == "on"}         # closed before it is carried, opened where it stands
        off = {c: v for c, v in N["caps"].items() if v == "off"}
        out["caps"] = set_caps(port, on) if on else {}
        if on and snap and os.environ.get(BACK_OPENED, "0") == "1":    # what the helper has just closed stays on, also when things go back once more below
            shut = {f"{inner.scene.containers[c]}_cap" for c in on if c in inner.scene.containers}
            snap = {**snap, "poses": {n: p for n, p in snap["poses"].items() if n not in shut}}
        out["items"] = {**laid, **(set_items(port, items, settle_s=0.1) if items else {})}      # HOST2_LAID_FIRST
        if off:
            out["caps"].update(set_caps(port, off))
        inner.hold(settle_s)
        kept_ok = bool(kept and kept["ok"])
        helper = N["held"] or (holding if holding and holding not in N["items"] and not kept_ok else None)
        stands = (out.get("body") or kept or {}).get("ok")
        lost = []                                      # grips that held the item and lost it when the arms went to the ready posture
        while stands:
            if helper and hand_over:
                out["handed"] = give(port, helper, lost)
            r = ready_pose(port)
            out.update(arrival=r.pop("arrival"), arrival_hands=r)
            h = out.get("handed") or {}
            has = holding if kept_ok else helper if h.get("ok") else None
            if has is None or (getattr(inner.scene, "containers", None) or {}).get(has) in hands_hold(port):
                break
            if kept_ok:                                # still in the hand after the verb, lost now: as one that fell in the verb
                kept_ok, helper = False, holding
            else:
                lost.append((h["grip"], f"{h['hand']} {h['grip']}: lost on the way to the ready posture"))
            _walk_pose(port)
            put_back(port, snap)                       # where it stood when the verb opened; then the next grip
        if first and stands:
            doors_again(port, doors, out)
        for d in doors_off(inner, doors):              # a leaf the settling body or an item pushed: said, not hidden
            d.update(ok=False, why_not=f"the part did not stay: {d['now']}")
        for d in doors.values():
            for k in ("_ids", "_vals", "_art"):
                d.pop(k, None)
        out["doors"] = {f"{u}:{j or 'door'}": d for (u, j), d in doors.items()}
    if len(port.body) > 4 and (items or laid or out["caps"] or out["put_back"]["items"]):      # HOST2_LAID_FIRST: laid
        port.body[4] = None                            # other things stand at the station now: the body's contact sensing (which things its
        #                                                hands feel, by name) is made again before the next verb (room/port.py session);
        #                                                else a hand holding what the helper brought there would count as empty
    given = bool((out.get("handed") or {}).get("ok"))
    out.update(verify(port, N, out, helper if given else None))
    out["held"] = holding if kept_ok else helper if given else None
    out["helper"] = None if given else helper
    out["how"] = _how(N, out)
    out["wall_s"] = round(time.time() - t0, 2)
    return out


def verify(port, N, out, in_hand=None) -> dict:
    """The finished state read back: each placed item where it belongs and upright, each cap as asked, each part at its value; in_hand: the
    item set into a hand after that (a stretch of the task that ends in a carry)."""
    from . import laid_first as LFI                    # HOST2_LAID_FIRST

    inner = port._inner()
    bad = []
    for c, r in out["items"].items():
        loc = r.pop("_loc", None)
        if c == in_hand:
            r["where"] = "in the robot's hand"
            continue
        if r.get("ok") and r.get("laid_first") and not r.get("text_only"):      # HOST2_LAID_FIRST
            LFI.still_there(port, c, r)
        elif r.get("ok") and not r.get("text_only"):
            n = inner.scene.containers[c]
            got, text, nums = inner.where(n)
            r["where"] = text
            r["tilt_deg"] = nums.get("tilt_deg")
            if not got or any(got.get(k) != v for k, v in loc.items() if v is not None) or nums.get("nearest"):
                r.update(ok=False, why_not=f"stands at {text}" + (f" ({r['pushed']})" if r.get("pushed") else ""))
        if not r.get("ok"):
            bad.append(f"{c}: {r.get('why_not')}")
    for c, r in out["caps"].items():
        n = (getattr(inner.scene, "containers", None) or {}).get(c)
        on = inner.cap_on(n) if n is not None else None
        r["on"] = None if on is None else bool(on)
        if r.get("ok") and not r.get("text_only") and r["on"] is not (N["caps"][c] == "on"):
            r.update(ok=False, why_not=f"the cap is {'on' if on else 'off'}")
        if not r.get("ok"):
            bad.append(f"{c} cap: {r.get('why_not')}")
    for k, r in out["doors"].items():
        if not r.get("ok"):
            bad.append(f"{k}: {r.get('why_not')}")
    for k, r in (out.get("valves") or {}).items():
        if r.get("missing"):                           # no valve head in this scene: nothing to move
            r["text_only"] = r.get("why") or "no valve body in this scene"
        elif bool(r.get("open")) is not N["valves"][k]:
            bad.append(f"{k} valve: {r.get('why') or r}")
    for k, r in (out.get("regs") or {}).items():
        if r.get("missing"):
            r["text_only"] = r["why"]
        elif r["up"] is not N["regs"][k]:
            bad.append(f"{k} regulator: {r}")
    if out.get("body") and not out["body"].get("ok"):
        bad.append(out["body"].get("why_not"))
    return {"done": not bad, "why_not": "; ".join(str(b) for b in bad)[:800] or None}


def _how(N, out) -> str:
    p = []
    if N["items"]:
        p.append("placed " + ", ".join(f"{c} at {r.get('to')}" for c, r in out["items"].items()))
    if N["caps"]:
        p.append("caps " + ", ".join(f"{c} {v}" for c, v in N["caps"].items()))
    if out["doors"]:
        p.append("parts " + ", ".join(f"{k} {list((r.get('joints') or {}).values())}" for k, r in out["doors"].items()))
    if N["valves"]:
        p.append("valves " + ", ".join(f"{c} {'open' if v else 'closed'}" for c, v in N["valves"].items()))
    if N.get("regs"):
        p.append("regulators " + ", ".join(f"{c} {'up' if v else 'backed off'}" for c, v in N["regs"].items()))
    if out.get("helper"):
        p.append(f"{out['helper']} with the helper")
    if out.get("held"):
        h = out.get("handed") or {}
        p.append(f"{out['held']} " + (f"handed over into the {h.get('hand')} hand" if h.get("ok") else "kept in the hand"))
    b = out.get("put_back") or {}
    if b.get("items") or b.get("parts"):
        p.append(f"put back {len(b.get('items') or [])} items, {len(b.get('parts') or [])} parts")
    if N["commit_only"]:
        p.append(f"{N['commit_only']} verb(s) with no part to move here")
    p.append(f"body at {out['station']}")
    return "; ".join(p)
