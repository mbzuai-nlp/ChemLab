"""Pass / fail rules of the model-free physics check (rua/physcheck), stdlib only.  Each function turns the raw numbers of one host route
(rua/physcheck/sim.py) into output rows {test, scene, object, ..., verdict: pass|fail|warn|skip, why, thresholds}.

The thresholds (THR) are stated in every row.  Engineering basis: a real object left alone on a lab bench does not move at all (the
simulator's resting noise is ~0.03 mm, CONTRACT CR / round 1210_2158), so 2 mm / 2 deg over 5 s is generous; a body standing on a surface
has its lowest point on that surface (3 mm allows mesh tessellation and contact offset); a real drawer / door given a light push of
5 cm/s (0.2 rad/s) stops within a few centimetres (its runners / hinges have friction), so travelling more than half of the free-flight
distance means no friction or damping worth the name.
"""
from __future__ import annotations

import math

THR = {
    "settle_disp_mm": 2.0,        # body moved by itself over the hold
    "settle_peak_mm": 5.0,        # ... or at any instant of it
    "settle_rot_deg": 2.0,
    "rest_v_mm_s": 5.0,           # still moving at the end
    "rest_w_deg_s": 5.0,
    "sink_mm": 3.0,               # lowest point below the visible surface it stands on
    "hover_mm": 10.0,             # lowest point above the visible surface below it (warn only: racks / holders / lips)
    "sink_max_tilt_deg": 5.0,
    "spawn_pair_mm": 30.0,        # build: two free bodies spawned with centres closer than this (double-booked place)
    "build_fall_deg": 30.0,       # build: tilt grew by more than this between spawn and the reset's end (fell over)
    "build_drop_mm": 50.0,        # build: sank more than this between spawn and the reset's end
    "build_move_mm": 20.0,
    "slide_mu_min": 0.10,         # slide: kinetic friction below this (ice) fails; the measured mu_k is reported for every row        # build: moved more than this (warn: slots / resets may re-seat a body)     # sink / hover judged only for bodies standing within 5 deg of upright
    "joint_drift": 0.01,          # m or rad: a joint moved by itself (checks.JOINT_MOVE_TOL)
    "hold_tol_frac": 0.02,        # joint-hold: drift allowed after release, fraction of the range ...
    "hold_tol_min": 0.002,        # ... and at least this (m or rad)
    "coast_ratio": 0.5,           # nudge: travel / min(free-flight travel, room to the stop)
    "drop_final_pen_mm": 3.0,     # drop: rest bottom below the visible surface
    "drop_max_pen_mm": 5.0,       # drop: deepest point during the fall below the visible surface
    "drop_through_mm": 30.0,      # drop: rest bottom this far below = fell into / through the support
    "drop_shift_mm": 30.0,        # drop: came to rest this far from the drop point (bounced / rolled; warn)
    "slot_dz_mm": 5.0,            # slot: rest bottom this far above / below the slot's rest point
    "slot_xy_mm": 15.0,           # slot: came to rest this far from the slot centre (warn)
    "grip_slip_mm": 5.0,          # grip-hold: item moved in the hand frame
    "grip_fling_mm_s": 500.0,     # grip-hold: item speed peak while carried (a teleport carry should not throw it)
}


def _row(test, scene, obj, verdict, why, **kw):
    return dict({"test": test, "scene": scene, "object": obj, "verdict": verdict, "why": why}, **kw)


def _f(v):
    return None if v is None else float(v)


# ------------------------------------------------------------------------------------------------ build (spawn pose vs after reset)
def _is_cap_pair(a: str, b: str) -> bool:
    return a.startswith(b + "_") or b.startswith(a + "_")


def build_rows(scene: str, inv: dict) -> list:
    """From the inventory alone: (1) pairs of free bodies spawned at (nearly) the same point - a double-booked place; (2) bodies that
    fell / sank / moved between their spawn pose (USD, static) and the end of the reset (before the settle starts)."""
    rows = []
    B = [b for b in inv.get("bodies") or [] if b.get("spawn_pos")]
    lim = THR["spawn_pair_mm"] / 1000.0
    paired = set()
    for i in range(len(B)):
        for j in range(i + 1, len(B)):
            a, b = B[i], B[j]
            if _is_cap_pair(a["name"], b["name"]) or not (a.get("container") and b.get("container")):
                continue                            # props (pads, rings, needles in a tray, sheaths) sit close on purpose
            d = sum((a["spawn_pos"][k] - b["spawn_pos"][k]) ** 2 for k in range(3)) ** 0.5
            wa = min((a.get("size_m") or [1, 1])[:2]); wb = min((b.get("size_m") or [1, 1])[:2])
            # bodies overlap only when their centres are closer than half the narrower footprint (rack tubes at 18 mm pitch do not)
            if d < min(lim, 0.5 * min(wa, wb)):
                paired.update((a["name"], b["name"]))
                rows.append(_row("build_pair", scene, f"{a['name']}+{b['name']}", "fail",
                                 f"spawned {d * 1000:.1f} mm apart (< half the narrower footprint, max {THR['spawn_pair_mm']}): one place booked twice",
                                 spawn_a=a["spawn_pos"], spawn_b=b["spawn_pos"], dist_mm=round(d * 1000, 1),
                                 containers=[a.get("container"), b.get("container")], thresholds={"spawn_pair_mm": THR["spawn_pair_mm"]}))
    for b in B:
        p, s0 = b.get("pos"), b["spawn_pos"]
        if not p:
            continue
        d = sum((p[k] - s0[k]) ** 2 for k in range(3)) ** 0.5 * 1000
        dz = (p[2] - s0[2]) * 1000
        dt = (_f(b.get("tilt_deg")) or 0.0) - (_f(b.get("spawn_tilt_deg")) or 0.0)
        why, warn = [], []
        if dt > THR["build_fall_deg"] and b.get("seat"):
            warn.append(f"tilt {b.get('spawn_tilt_deg')} -> {b.get('tilt_deg')} deg: held by its seat {b['seat']} at the seat's own axis "
                        f"(mounted, not fallen)")
        elif dt > THR["build_fall_deg"] and dz >= -10.0:
            # a body that tips over lowers its origin (h/2 -> r); one re-posed by the scene onto an inclined mount does not
            warn.append(f"tilt {b.get('spawn_tilt_deg')} -> {b.get('tilt_deg')} deg with its origin {dz:+.0f} mm from the spawn height: "
                        f"set onto a mount / seat axis by the scene (e.g. an inclined outlet), not fallen")
        elif dt > THR["build_fall_deg"]:
            why.append(f"tilt {b.get('spawn_tilt_deg')} -> {b.get('tilt_deg')} deg during the build / reset (fell over)")
        if -dz > THR["build_drop_mm"]:
            why.append(f"{-dz:.0f} mm lower than spawned")
        if not why and not warn and d > THR["build_move_mm"]:
            warn.append(f"{d:.0f} mm from its spawn pose after the reset (a slot / reset may re-seat it)")
        if not why and not warn:
            continue
        rows.append(_row("build_move", scene, b["name"], "fail" if why else "warn", "; ".join(why + warn), container=b.get("container"),
                         spawn_pos=s0, pos=p, moved_mm=round(d, 1), dz_mm=round(dz, 1), spawn_tilt_deg=b.get("spawn_tilt_deg"),
                         tilt_deg=b.get("tilt_deg"), in_pair=b["name"] in paired, seat=b.get("seat"),
                         thresholds={k: THR[k] for k in ("build_fall_deg", "build_drop_mm", "build_move_mm")}))
    return rows


# ------------------------------------------------------------------------------------------------ settle
HUNG_D_MM = 3.0               # an item in a rack: within this of its recorded place's axis, and ...
HUNG_DZ_MM = 5.0              # ... this of its seat height (the slot test's tolerance)


def _hung(b: dict, rec: dict | None):
    """An item that stands in / hangs from a rack has free air below it by design: -> (True, why it is right or wrong at its seat), judged
    from the record read-out of the same scene ({record, scene, near}); (False, None) = not a rack item."""
    under = str(b.get("visible_under") or "").lower()
    if rec is None or not any(k in under for k in ("rack", "holder", "stand")):
        return False, None
    want, near = _norm_loc(rec.get("record")), rec.get("near") or {}
    if want and want == _norm_loc(rec.get("scene")):
        return True, None
    if want and want == _norm_loc(near.get("loc")) and (_f(near.get("d_mm")) or 0.0) <= HUNG_D_MM:
        dz = _f(near.get("dz_mm")) or 0.0
        return True, (None if abs(dz) <= HUNG_DZ_MM else f"hangs {dz:+.1f} mm from the seat height of {near.get('key')}")
    return False, None


def _ring_under(b: dict, allb: list, hover_mm: float):
    """DY-30: a round-bottom flask in a cork ring hangs over the ring's hole, so the ray straight down from its lowest point
    meets the shelf 25-27 mm lower.  A body that is not a container, centred within RING_XY_MM of the body and starting between the
    surface under the body and the body's lowest point, carries it: its name, else None."""
    p, bz = b.get("pos"), _f(b.get("bottom_z"))
    if not p or bz is None:
        return None
    for o in allb:
        if o is b or o.get("container") or not o.get("pos") or _f(o.get("bottom_z")) is None:
            continue
        if math.hypot(o["pos"][0] - p[0], o["pos"][1] - p[1]) * 1e3 > RING_XY_MM:
            continue
        gap = (bz - _f(o["bottom_z"])) * 1e3
        if -1.0 <= gap <= hover_mm + 1.0:
            return o.get("body")
    return None


RING_XY_MM = 10.0


def _spinning(b: dict, res: dict):
    """'articulation:link' if the body is tied by a fixed joint to a link of an articulation that has a joint with a non-zero velocity
    target in this hold, else None."""
    t = b.get("tied_to")
    if not t:
        return None
    if any(j.get("articulation") == t[0] and abs(_f(j.get("vel_target")) or 0.0) > 1e-6 for j in res.get("joints") or []):
        return f"{t[0]}:{t[1]}"
    return None


def settle_rows(scene: str, res: dict, driven_ok: bool = True, flat=None, rec=None) -> list:
    """flat: container ids whose text record puts them on a flat place (pad, shelf, drawer: {place, position}, not a ring / an
    instrument slot / on another vessel); only those are judged for sink / hover (None = every container).
    rec: the record read-out, so that an item in a rack is judged by its seat and not by the air under it."""
    rows = []
    recs = {c.get("container"): c for c in (rec or {}).get("containers") or []}
    common = {"seconds": res.get("seconds"), "env_steps": res.get("env_steps"), "substeps": res.get("substeps")}
    allb = res.get("bodies") or []
    for b in allb:
        why, warn = [], []
        disp, peak, rot = _f(b.get("disp_mm")) or 0.0, _f(b.get("peak_disp_mm")) or 0.0, _f(b.get("rot_deg")) or 0.0
        v, w = _f(b.get("v_mm_s")) or 0.0, _f(b.get("w_deg_s")) or 0.0
        if disp > THR["settle_disp_mm"]:
            why.append(f"moved {disp:.1f} mm (> {THR['settle_disp_mm']})")
        elif peak > THR["settle_peak_mm"]:
            why.append(f"moved up to {peak:.1f} mm during the hold (> {THR['settle_peak_mm']})")
        if rot > THR["settle_rot_deg"]:
            why.append(f"turned {rot:.1f} deg (> {THR['settle_rot_deg']})")
        if v > THR["rest_v_mm_s"] or w > THR["rest_w_deg_s"]:
            if why or peak > THR["settle_peak_mm"]:
                why.append(f"not at rest: {v:.1f} mm/s, {w:.1f} deg/s")
            else:                                   # no net motion over the hold: one-sample solver jitter
                warn.append(f"jitter at the end: {v:.1f} mm/s, {w:.1f} deg/s with no net motion")
        sink = _f(b.get("sink_visible_mm"))
        tilt = _f(b.get("tilt_deg")) or 0.0
        judged = (bool(b.get("container")) and "GroundPlane" not in str(b.get("visible_under"))
                  and (flat is None or b.get("container") in flat)
                  and tilt <= THR["sink_max_tilt_deg"])     # bound corners of a tilted round body are not its lowest point
        if not judged:
            pass
        elif sink is not None and sink > THR["sink_mm"]:
            why.append(f"lowest point {sink:.1f} mm below the visible surface under it (> {THR['sink_mm']})")
        elif sink is not None and -sink > THR["hover_mm"]:
            hung, off = _hung(b, recs.get(b.get("container")))
            ring = None if hung else _ring_under(b, allb, -sink)
            if ring:
                pass                                 # DY-30: rests in a ring / holder the straight-down ray passes through
            elif not hung:
                warn.append(f"lowest point {-sink:.1f} mm above the visible surface under it")
            elif off:
                warn.append(off)
        code_moved = [r for r in b.get("writers") or b.get("pose_writers") or [] if "pose" in r.get("method", "") or "state" in r.get("method", "")]
        if code_moved and disp <= THR["settle_disp_mm"] and rot <= THR["settle_rot_deg"] and peak > THR["settle_peak_mm"]:
            # put back every step by a slot / pad (SlotAttach) and falling between the writes: no physical support under it
            why = [w for w in why if not w.startswith("moved up to")]
            warn.append(f"held only by scene code ({code_moved[0].get('caller')}): drops up to {peak:.1f} mm between its per-step pose "
                        f"writes (no physical support)")
        spun, note = _spinning(b, res), None
        if spun and disp <= THR["settle_disp_mm"] and peak <= THR["settle_peak_mm"]:
            # 12-15: tied by its mount to a link its drive turns: it turns with it, in place
            why = [x for x in why if not (x.startswith("turned") or x.startswith("not at rest"))]
            warn = [x for x in warn if not x.startswith("jitter")]
            note = f"turns with {spun} (mount joint; drive running)"
        verdict = "fail" if why else ("warn" if warn else "pass")
        rows.append(_row("settle", scene, b.get("body"), verdict, "; ".join(why + warn) or note or "still", container=b.get("container"),
                         disp_mm=disp, peak_disp_mm=peak, dz_mm=b.get("dz_mm"), rot_deg=rot, tilt_deg=b.get("tilt_deg"), v_mm_s=v, w_deg_s=w,
                         sink_visible_mm=sink, sink_collider_mm=b.get("sink_collider_mm"), visible_under=b.get("visible_under"),
                         collider_under=b.get("collider_under"), pose_writers=code_moved, quat=b.get("quat"), pos=b.get("pos"),
                         moved_by="scene code" if (why and code_moved) else ("physics" if why else None),
                         thresholds={k: THR[k] for k in ("settle_disp_mm", "settle_peak_mm", "settle_rot_deg", "rest_v_mm_s", "rest_w_deg_s",
                                                         "sink_mm", "hover_mm", "sink_max_tilt_deg")}, **common))
    for j in res.get("joints") or []:
        d = _f(j.get("drift")) or 0.0
        pk = _f(j.get("peak_drift")) or 0.0
        rt = _f(j.get("runtime"))
        moved = abs(d) > THR["joint_drift"] or pk > 2 * THR["joint_drift"]
        driven = (rt is not None and abs(_f(j["q"]) - rt) < abs(_f(j["q0"]) - rt) - THR["joint_drift"])
        vtg = _f(j.get("vel_target")) or 0.0
        if not moved:
            verdict, why = "pass", "still"
        elif abs(vtg) > 1e-6:
            # 12-15: a velocity-driven joint (the RV 10 spindle at the task's 120 rpm): turning is what its drive asks; the drift of a
            # wrapped angle over the hold says nothing
            verdict, why = "pass", f"turns at its drive's velocity target {vtg:+.3f} (instrument running)"
        elif driven and driven_ok:
            verdict, why = "pass", f"moved {d:+.4f} toward its runtime value {rt:.4f} (the instrument's own drive)"
        elif any("write_joint_position" in str(w.get("method")) for w in j.get("writers") or []):
            code = sorted({str(w.get("caller")) for w in j.get("writers") or [] if "write_joint_position" in str(w.get("method"))})
            verdict, why = "warn", f"moved {d:+.4f} by scene code ({', '.join(code)}): not a physics drift, check it is intended"
        elif abs(d) <= THR["joint_drift"]:
            verdict, why = "warn", f"transient: peak {pk:.4f}, back within {THR['joint_drift']} at the end ({d:+.4f})"
        else:
            verdict, why = "fail", f"moved {d:+.4f} by itself (peak {pk:.4f}; > {THR['joint_drift']})"
        rows.append(_row("settle_joint", scene, f"{j.get('articulation')}:{j.get('joint')}", verdict, why, q0=j.get("q0"), q=j.get("q"),
                         drift=d, peak_drift=pk, runtime=rt, state=j.get("state"), driven=driven, writers=j.get("writers"),
                         thresholds={"joint_drift": THR["joint_drift"]}, **common))
    return rows


# ------------------------------------------------------------------------------------------------ record
def _norm_loc(loc):
    if not loc:
        return None
    return tuple(sorted((k, str(v)) for k, v in loc.items() if k in ("place", "position", "instrument", "slot", "on", "robot") and v is not None))


def record_rows(scene: str, res: dict) -> list:
    rows = []
    for c in res.get("containers") or []:
        rec, now = _norm_loc(c.get("record")), _norm_loc(c.get("scene"))
        if c.get("error"):
            rows.append(_row("record", scene, c.get("container"), "skip", "read-out error: " + str(c["error"])[:120]))
            continue
        if rec is None:
            verdict, why = "skip", "no text record"
        elif rec == now:
            verdict, why = "pass", "scene and record agree"
        elif now is None:
            verdict, why = "fail", f"record {c.get('record')} but the scene reads no place (stands {c.get('scene_text')!r})"
        else:
            verdict, why = "fail", f"record {c.get('record')} but the scene reads {c.get('scene')}"
        if c.get("lying") and verdict != "pass":
            verdict, why = "fail", why + "; lying"
        elif c.get("lying"):
            # 12-15: the item lies where its record has it - electrodes / probes in their trays, KDL1 receivers on the angled arms, the
            # RV10 flask: lying is how that seat holds it (the same tilt on every build); whether it MOVED is the settle test's question
            why += f"; lies in its seat (tilt {c.get('tilt_deg')} deg)"
        if c.get("on_floor") and verdict == "fail":          # (low cabinet shelves are below the read-out's 0.30 m floor line)
            why += "; on the floor"
        rows.append(_row("record", scene, c.get("container"), verdict, why, record=c.get("record"), scene_loc=c.get("scene"),
                         scene_text=c.get("scene_text"), pos=c.get("pos"), tilt_deg=c.get("tilt_deg"), near=c.get("near"),
                         own_list=c.get("own_list")))
    off = set()
    for o in res.get("joints_off_runtime") or []:
        off.add((o.get("instrument"), o.get("joint")))
        rows.append(_row("record_joint", scene, f"{o.get('instrument')}:{o.get('joint')}", "fail",
                         f"joint {o.get('value')} but its runtime state asks {o.get('runtime')}", **{k: o.get(k) for k in ("value", "runtime", "state")}))
    for iid, js in sorted((res.get("part_joints") or {}).items()):        # every joint that was looked at leaves a row
        for j, e in sorted(js.items()):
            if (iid, j) in off:
                continue
            flag = next((k for k in ("ramping", "pending", "hand_set") if e.get(k)), None)
            if e.get("runtime") is None:
                v, why = "skip", "nothing to compare with: the record has no value for this part"
            elif flag:
                v, why = "skip", f"not compared ({flag})"
            else:
                v, why = "pass", "joint and record agree"
            rows.append(_row("record_joint", scene, f"{iid}:{j}", v, why, value=e.get("value"), runtime=e.get("runtime"), state=e.get("state")))
    return rows


# ------------------------------------------------------------------------------------------------ parts moved by the instrument
CYC = {"joint_frac": 0.02, "off_seat_mm": 5.0, "moved_mm": 2.0, "brushed_mm": 5.0, "thrown_mm_s": 1000.0, "spin_frac": 0.1, "far_m": 1.0}


def cycle_group(ps: list) -> dict:
    """{joint: target} of parts that move together: the first part's target, its geared partners where the gear puts them, the others (an
    instrument order) at their own targets; None = no target."""
    out = {}
    for p in ps:
        if p["joint"] in out:
            continue
        t = cycle_target(p)
        out[p["joint"]] = t
        for j, g in (p.get("geared") or {}).items():
            if t is not None and any(x["joint"] == j for x in ps):
                out[j] = g * t
    return out


def cycle_target(p: dict):
    """Where one cycle takes a part: the table value / travel end farther from where it stands; a quarter turn for an endless joint;
    300 rpm for a speed row (a common stirrer / mixer setting; the runtime's own unit through its scale)."""
    q = _f(p.get("q")) or 0.0
    if p.get("kind") == "velocity":
        return 31.416 if (_f(p.get("scale")) or 1.0) >= 0 else -31.416
    if p.get("values"):
        return max((float(v) for v in p["values"].values()), key=lambda v: abs(v - q))
    lo, hi = _f(p.get("lo")), _f(p.get("hi"))
    if lo is None or hi is None or hi - lo > 1e6:
        return q + 1.5708
    t = hi if abs(hi - q) >= abs(q - lo) else lo
    return t if abs(t - q) > 1e-6 else None


def cycle_rows(scene: str, res: dict, part: dict | None = None) -> list:
    """One out-and-back cycle of a part the instrument moves (sim.instrument_cycle): did the part reach its value and come back, did an item
    leave its seat, was anything else dragged or thrown, does the part overlap something it did not overlap before."""
    joints = sorted(res.get("moves") or {}) or sorted((part or {}).get("moves") or {})
    obj = f"{res.get('articulation') or (part or {}).get('articulation')}:{'+'.join(joints)}"
    if res.get("error"):
        return [_row("cycle_part", scene, obj, "skip", res["error"])]
    rows, bad, warn = [], [], []
    for j in joints:
        tgt, kind = _f(res["moves"][j]), res["kinds"].get(j)
        if kind == "velocity":
            dq, d0 = _f(res["out"]["dq"][j]) or 0.0, _f(res["back"]["dq"][j]) or 0.0
            if abs(dq - tgt) > CYC["spin_frac"] * abs(tgt):
                bad.append(f"{j} turns at {dq:.2f} of the {tgt:.2f} rad/s asked")
            if abs(d0) > CYC["spin_frac"] * abs(tgt):
                bad.append(f"{j} still turns at {d0:.2f} rad/s after the stop")
            continue
        lim = max(0.002, CYC["joint_frac"] * abs(tgt - _f(res["q_start"][j])))
        for ph, want in (("out", tgt), ("back", _f(res["q_start"][j]))):
            q = _f(res[ph]["q"][j])
            if abs(q - want) > lim:
                bad.append(f"{j} stands at {q:.4f} where {want:.4f} was asked ({ph})")
    for ph in ("out", "back"):
        ov = res[ph].get("new_overlaps") or []
        if ov:
            warn.append(f"{ph}: overlaps {res[ph].get('n_new_overlaps')} collider(s) it did not before, first {ov[0][1].split('env_0/')[-1]}")
    loads = [x for x in res.get("loads") or []]
    for x in loads:
        if x.get("error"):
            warn.append(f"not loaded: {str(x['error'])[:80]}")
    rows.append(_row("cycle_part", scene, obj, "fail" if bad else ("warn" if warn else "pass"), "; ".join(bad + warn) or "goes out and comes back",
                     moves=res.get("moves"), q_start=res.get("q_start"), out=res.get("out"), back=res.get("back"), ramp_speed=res.get("ramp_speed"),
                     kinds=res.get("kinds"), loads=loads, n_bodies=res.get("n_bodies"), moving_colliders=res.get("moving_colliders"),
                     notes={k: res[k] for k in ("overlap_error", "collider_error", "own_commands_cut") if res.get(k)}, thresholds=dict(CYC)))
    for b in res.get("bodies") or []:
        seat, end, pk = b.get("seat"), _f(b.get("end_disp_mm")) or 0.0, _f(b.get("peak_disp_mm")) or 0.0
        v, off, offe = _f(b.get("peak_v_mm_s")) or 0.0, _f(b.get("off_seat_peak_mm")), _f(b.get("off_seat_end_mm"))
        rot = _f(b.get("end_rot_deg")) or 0.0
        verdict, why = "pass", f"moved up to {pk:.1f} mm and is back"
        restless = (_f(b.get("idle_disp_mm")) or 0.0) > 0.5 or (_f(b.get("idle_rot_deg")) or 0.0) > 0.5 or (_f(b.get("idle_v_mm_s")) or 0.0) > 50.0
        if (_f(b.get("dist_m")) or 0.0) > CYC["far_m"]:
            verdict, why = "skip", f"{b.get('dist_m')} m from the part: not its doing (moved {end:.1f} mm, turned {rot:.1f} deg)"
        elif restless and not (seat is not None and offe > CYC["moved_mm"]):
            verdict, why = "skip", (f"already moving before the part did (in 1 s: {b.get('idle_disp_mm')} mm, {b.get('idle_rot_deg')} deg, "
                                    f"{b.get('idle_v_mm_s')} mm/s): not attributed")
        elif seat is not None:
            if off > CYC["off_seat_mm"] or offe > CYC["moved_mm"]:
                verdict, why = "fail", f"left its seat {seat}: up to {off:.1f} mm, {offe:.1f} mm at the end"
            else:
                why = f"stays on its seat {seat} (up to {off:.1f} mm)"
        elif v > CYC["thrown_mm_s"] and end > CYC["moved_mm"]:
            verdict, why = "fail", f"thrown: {v:.0f} mm/s, {end:.1f} mm away at the end"
        elif end > CYC["moved_mm"]:
            verdict, why = "fail", f"dragged {end:.1f} mm (up to {pk:.1f} mm, {v:.0f} mm/s)"
        elif (_f(b.get("end_rot_deg")) or 0.0) > THR["settle_rot_deg"]:
            verdict, why = "fail", f"turned {b.get('end_rot_deg')} deg"
        elif pk > CYC["brushed_mm"] and b.get("body") not in {x.get("body") for x in loads}:
            why = f"carried by the part: moved up to {pk:.1f} mm and came back"
        rows.append(_row("cycle_body", scene, f"{obj}>{b.get('body')}", verdict, why, **{k: v_ for k, v_ in b.items() if k != "body"}))
    return rows


# ------------------------------------------------------------------------------------------------ joint hold
MOTOR_ADOPT = 0.02            # m | rad: part drives (ADOPT_TOL): a motor-held part found farther off than this is held where it is, nearer it is driven back


def joint_rows(scene: str, res: dict) -> list:
    obj = f"{res.get('articulation')}:{res.get('joint')}"
    if res.get("error"):
        return [_row("joint_hold", scene, obj, "skip", res["error"])]
    lo, hi = _f(res["lo"]), _f(res["hi"])
    rng = hi - lo
    tol = max(THR["hold_tol_min"], THR["hold_tol_frac"] * rng)
    q_set, q1 = _f(res["q_set"]), _f(res.get("q_after_hold"))
    drift = q1 - q_set
    toward_start = abs(q1 - _f(res["q_start"])) < abs(q_set - _f(res["q_start"])) - tol
    tgt = _f(res.get("drive_target"))
    toward_drive = tgt is not None and abs(q1 - tgt) < abs(q_set - tgt) - tol
    stiff = (_f(res.get("stiffness")) or 0.0) > 0.0
    # a position TARGET written to the articulation only acts on a joint that has a drive (stiffness > 0); DoorFollow writes targets
    # for the whole freezer although only its door is driven
    writers = [w for w in res.get("hold_writers") or [] if "write_joint_position" in w.get("method", "") or "state" in w.get("method", "")
               or ("target" in w.get("method", "") and stiff)]
    if res.get("motor_held") and toward_start and abs(q_set - _f(res["q_start"])) <= MOTOR_ADOPT + 1e-6:
        hv, hwhy, hclass = "pass", f"motor-held part: a displacement of {abs(q_set - _f(res['q_start'])):.4f} (<= {MOTOR_ADOPT}) is taken back by its motor", "motor_holds"
    elif abs(drift) <= tol:
        hv, hwhy = "pass", f"stays (drift {drift:+.4f}, tol {tol:.4f})"
        hclass = "stays"
    elif writers and toward_start:
        hv, hwhy, hclass = "fail", f"put back by scene code ({writers[0]['caller']}): {q_set:.4f} -> {q1:.4f}", "snap_back_code"
    elif toward_drive or toward_start:
        hv, hwhy, hclass = "fail", f"pulled back by its drive (stiffness {res.get('stiffness')}, target {tgt}): {q_set:.4f} -> {q1:.4f}", "snap_back_drive"
    else:
        hv, hwhy, hclass = "fail", f"creeps {drift:+.4f} after release (tol {tol:.4f})", "creep"
    if res.get("geared_with"):
        hwhy += f"; set together with {', '.join(sorted(res['geared_with']))}"
    out = [_row("joint_hold", scene, obj, hv, hwhy, phase="hold", frac=res.get("frac"), geared_with=res.get("geared_with"),
                motor_held=res.get("motor_held"), mimic_error=res.get("mimic_error"), lo=lo, hi=hi, q_set=q_set, q_after=q1, drift=drift,
                peak=res.get("hold_peak"), hold_s=res.get("hold_s"), behaviour=hclass, stiffness=res.get("stiffness"),
                damping=res.get("damping"), friction=res.get("friction"), drive_target=tgt, writers=res.get("hold_writers"),
                thresholds={"tol": round(tol, 5)})]
    if res.get("nudge_v") is not None:
        free = _f(res.get("nudge_free_travel"))
        room = max(_f(res.get("nudge_room")) or 0.0, 1e-9)
        trav = _f(res.get("nudge_travel")) or 0.0
        ratio = trav / max(min(free, room), 1e-9)
        if writers and trav < tol:
            nv, nwhy = "warn", "held in place by scene code (not a free joint)"
        elif ratio > THR["coast_ratio"]:
            nv, nwhy = "fail", (f"coasts: {trav:.4f} of {min(free, room):.4f} free travel after a {abs(_f(res['nudge_v'])):.3f}/s push"
                                + (" (hit the end stop)" if res.get("at_stop") else ""))
        else:
            nv, nwhy = "pass", f"stops: {trav:.4f} after a {abs(_f(res['nudge_v'])):.3f}/s push (ratio {ratio:.2f})"
        out.append(_row("joint_nudge", scene, obj, nv, nwhy, phase="nudge", frac=res.get("frac"), nudge_v=res.get("nudge_v"), nudge_s=res.get("nudge_s"),
                        travel=trav, free_travel=free, room=room, ratio=round(ratio, 3), at_stop=res.get("at_stop"),
                        link_mass_kg=res.get("link_mass_kg"), impulse=res.get("impulse_Ns_or_Nms"), friction=res.get("friction"),
                        damping=res.get("damping"), writers=res.get("nudge_writers"), thresholds={"coast_ratio": THR["coast_ratio"]}))
    return out


# ------------------------------------------------------------------------------------------------ drop
def drop_rows(scene: str, res: dict, kind: str) -> list:
    obj = f"{res.get('body')}@{kind}"
    if res.get("error"):
        return [_row("drop", scene, obj, "skip", res["error"], support_kind=kind)]
    why, warn = [], []
    fp, mp = _f(res.get("final_pen_visible_mm")), _f(res.get("max_pen_visible_mm"))
    if fp is not None and fp > THR["drop_through_mm"]:
        why.append(f"fell {fp:.1f} mm into / through the surface")
    elif fp is not None and fp > THR["drop_final_pen_mm"]:
        why.append(f"rests {fp:.1f} mm below the visible surface (> {THR['drop_final_pen_mm']})")
    if mp is not None and mp > THR["drop_max_pen_mm"] and not why:
        why.append(f"passed {mp:.1f} mm below the visible surface during the fall (> {THR['drop_max_pen_mm']})")
    top = _f(res.get("top_z"))
    vt = _f(res.get("visible_top_z"))
    if top is not None and vt is not None and top < vt:
        why.append("its top ends below the visible surface (cannot be reached)")
    v, w = _f(res.get("v_mm_s")) or 0.0, _f(res.get("w_deg_s")) or 0.0
    if v > THR["rest_v_mm_s"] or w > THR["rest_w_deg_s"]:
        why.append(f"not at rest after {res.get('seconds')} s: {v:.1f} mm/s, {w:.1f} deg/s")
    sh = _f(res.get("final_xy_shift_mm")) or 0.0
    if sh > THR["drop_shift_mm"]:
        warn.append(f"came to rest {sh:.0f} mm from the drop point")
    pinned = [r for r in res.get("writers") or [] if "pose" in r.get("method", "")]
    if pinned:
        warn.append("scene code wrote its pose during the fall (a slot / pad captured it, its rest is that slot's pose): "
                    + ", ".join(sorted({r["caller"] for r in pinned}))[:120])
    verdict = "fail" if why else ("warn" if warn else "pass")
    return [_row("drop", scene, obj, verdict, "; ".join(why + warn) or "rests on the surface", support_kind=kind, body=res.get("body"),
                 captured_by=res.get("captured_by"), detached_from=res.get("detached_from"),
                 x=res.get("x"), y=res.get("y"), visible_top_z=vt, collider_top_z=res.get("collider_top_z"), slab_offset_mm=res.get("slab_offset_mm"),
                 visible_under=res.get("visible_under"), collider_under=res.get("collider_under"), final_pen_visible_mm=fp, max_pen_visible_mm=mp,
                 final_pen_collider_mm=res.get("final_pen_collider_mm"), tilt_deg=res.get("tilt_deg"), v_mm_s=v, w_deg_s=w, xy_shift_mm=sh,
                 height_m=res.get("height_m"), thresholds={k: THR[k] for k in ("drop_final_pen_mm", "drop_max_pen_mm", "drop_through_mm",
                                                                                "rest_v_mm_s", "rest_w_deg_s", "drop_shift_mm")})]


def surface_rows(scene: str, res: dict, kinds: dict) -> list:
    rows = []
    for p in res.get("points") or []:
        off = _f(p.get("slab_offset_mm"))
        rv = _f(p.get("rest_vs_visible_mm"))
        why = []
        if off is not None and off > THR["sink_mm"]:
            why.append(f"collider top {off:.1f} mm below the visible surface")
        if off is not None and -off > THR["sink_mm"]:
            why.append(f"collider top {-off:.1f} mm above the visible surface (things float)")
        unbuilt = "GroundPlane" in str(p.get("visible_under")) or "solid_floor" in str(p.get("collider_under"))
        if unbuilt:
            why = []
        verdict = "skip" if (off is None or unbuilt) else ("fail" if why else "pass")
        rows.append(_row("surface", scene, p.get("key"), verdict, "; ".join(why) or ("station not built / no surface" if verdict == "skip" else "surfaces agree"),
                         support_kind=kinds.get(p.get("key")), **{k: p.get(k) for k in ("x", "y", "z_rest", "visible_top_z", "collider_top_z",
                                                                                          "slab_offset_mm", "rest_vs_visible_mm", "visible_under",
                                                                                          "collider_under")},
                         thresholds={"sink_mm": THR["sink_mm"]}))
    return rows


# ------------------------------------------------------------------------------------------------ choices
PART_WORDS = ("door", "lid", "cover", "sash", "drawer", "tray", "shield", "hatch", "flap", "guard", "window", "hood")
NOT_PART = ("key", "button", "switch", "knob", "dial")


def is_part(joint: str) -> bool:
    low = joint.lower()
    return any(w in low for w in PART_WORDS) and not any(w in low for w in NOT_PART)


def support_kind(place: dict) -> str:
    """A label for the kind of surface a place is: bench / hood / storage pads, furniture shelf or drawer, instrument slot (balance pan,
    tray ...), holder seat."""
    key, kind = str(place.get("key") or ""), str(place.get("kind") or "")
    obj, st = str(place.get("scene_obj") or ""), str(place.get("station") or "")
    low = (key + " " + obj).lower()
    if "drawer" in low or ("freezer" in low and any(f":d{k}" in low for k in (1, 2, 3))):
        return "drawer_bottom"
    if kind == "storage":
        return "freezer" if "freezer" in low else ("cabinet_shelf" if "cabinet" in low else "shelf")
    if kind == "slot":
        for w, lab in (("pan", "balance_pan"), ("balance", "balance_pan"), ("xpr", "balance_pan"), ("xs", "balance_pan"), ("tray", "tray"),
                       ("rack", "rack"), ("plate", "hotplate")):
            if w in low:
                return lab
        return "instrument_slot"
    if kind in ("pad", "ring"):
        if "hood" in low or st == "fume_hood":
            return "hood_floor"
        if "tray" in low:
            return "tray"
        if "shelf" in low:
            return "shelf"
        return f"{st or 'bench'}_top"
    return kind or "other"


def nudge_speed(joint: dict) -> float:
    """Initial speed of the nudge: 0.05 m/s for a slide, 0.2 rad/s for a hinge (a range above 0.6 is taken as radians)."""
    t = str(joint.get("type") or "")
    if t:
        return 0.2 if "revolute" in t.lower() else 0.05
    rng = (joint.get("hi") or 0.0) - (joint.get("lo") or 0.0)
    return 0.2 if ("hinge" in joint["joint"].lower() or rng > 0.6) else 0.05


FURNITURE = ("bench_", "pad_", "cap_pad", "sheath_", "needle_", "rack", "stand", "holder", "tray", "ring_")


def drop_bodies(inv: dict, max_h: float = 0.12, max_w: float = 0.08) -> list:
    """Compact loose bodies the drop may use (vials, tubes, small bottles, loose caps): render height <= max_h, footprint <= max_w;
    the scene's containers first (smallest first), furniture props never."""
    out = []
    for b in inv.get("bodies") or []:
        s = b.get("size_m")
        n = b["name"]
        if not s or s[2] is None or s[2] > max_h or max(s[0], s[1]) > max_w or s[2] < 0.005:
            continue
        if any(n.startswith(f) or f in n for f in FURNITURE) or n.startswith("tool_"):
            continue                                # rack tools rest on a world-anchored dock joint (skills_tools._dock_joint_on)
        if any(o["name"] == n + "_cap" for o in inv.get("bodies") or []):
            continue                                # capped: a body-only teleport leaves the cap behind and the cap rule flings it
        if not b.get("container") and (n.endswith("_cap") or "_cap_" in n or n.startswith("cap_")):
            continue                                # caps are joint-held (cap_hold): a teleport diverges the solver
        out.append((0 if b.get("container") else 1, s[2], n))
    out.sort()
    return [n for *_, n in out]


def slot_rows(scene: str, res: dict, place: str) -> list:
    """A container of the slot's own family set down at the scene's own seat pose and let go (sim.seat_place), judged against that pose
    (position and axis), never against the vertical."""
    keep = {k: res.get(k) for k in ("body", "cid", "with_cap", "seat_pos", "seat_tilt_deg", "off_mm", "off_norm_mm", "axis_off_deg", "rot_off_deg",
                                     "v_mm_s", "w_deg_s", "peak_v_mm_s", "captured_by", "detached_from", "writers", "seat_from", "woken")}
    if res.get("error"):
        return [_row("slot", scene, place, "skip", res["error"], **keep)]
    off, axis = _f(res.get("off_norm_mm")) or 0.0, _f(res.get("axis_off_deg")) or 0.0
    v, w = _f(res.get("v_mm_s")) or 0.0, _f(res.get("w_deg_s")) or 0.0
    dz, lift = (res.get("off_mm") or [0, 0, 0])[2], _f(res.get("lift_mm")) or 2.0
    why, warn = [], []
    if off > THR["slot_dz_mm"]:
        why.append(f"ends {off:.1f} mm from its seat (dz {dz:+.1f} mm)")
    if axis > THR["sink_max_tilt_deg"]:
        why.append(f"axis {axis:.1f} deg off the seat axis")
    if v > THR["rest_v_mm_s"]:
        why.append(f"not at rest: {v:.1f} mm/s, {w:.1f} deg/s")
    elif w > THR["rest_w_deg_s"]:
        warn.append(f"turns in place: {w:.1f} deg/s")
    if not why and not res.get("captured_by") and abs(dz - lift) < 0.3:
        warn.append(f"did not come down the {lift:.0f} mm it was released above its seat (hovers or the seat is that much high)")
    ok = f"held by its latch {res['captured_by']}" if res.get("captured_by") else "stays in its seat by contact alone"
    return [_row("slot", scene, place, "fail" if why else ("warn" if warn else "pass"), "; ".join(why + warn) or ok, **keep)]


def grip_rows(scene: str, res: dict) -> list:
    obj = res.get("container")
    if res.get("error"):
        return [_row("grip_hold", scene, obj, "skip", res["error"])]
    if not res.get("pick_ok") or res.get("held_after_pick") is False and res.get("slip_mm") is None:
        return [_row("grip_hold", scene, obj, "skip", f"the scene's own pick did not hold it: {res.get('pick_code')} {res.get('pick_message', '')[:120]}",
                     pick_code=res.get("pick_code"), pick_raw=res.get("pick_raw"), pick_station=res.get("pick_station"))]
    why = []
    if not res.get("held_end"):
        why.append("dropped / no longer held after the base move and hold")
    sl = _f(res.get("slip_mm")) or 0.0
    if sl > THR["grip_slip_mm"]:
        why.append(f"slipped {sl:.1f} mm in the hand (peak {res.get('peak_slip_mm')})")
    pv = _f(res.get("peak_v_mm_s")) or 0.0
    if pv > THR["grip_fling_mm_s"]:
        why.append(f"flung: peak speed {pv:.0f} mm/s")
    w0, w1 = _f(res.get("finger_w0_mm")), _f(res.get("finger_w1_mm"))
    if w0 is not None and w1 is not None and w0 - w1 > 3.0:
        why.append(f"fingers closed {w0 - w1:.1f} mm further (squeezing through)")
    return [_row("grip_hold", scene, obj, "fail" if why else "pass", "; ".join(why) or "held still", body=res.get("body"),
                 pick_station=res.get("pick_station"), goto_to=res.get("goto_to"), slip_mm=sl, peak_slip_mm=res.get("peak_slip_mm"),
                 rot_in_hand_deg=res.get("rot_in_hand_deg"), peak_v_mm_s=pv, peak_w_deg_s=res.get("peak_w_deg_s"), held_end=res.get("held_end"),
                 finger_w0_mm=w0, finger_w1_mm=w1, hold_s=res.get("hold_s"), writers=res.get("writers"),
                 thresholds={k: THR[k] for k in ("grip_slip_mm", "grip_fling_mm_s")})]


def slide_rows(scene: str, res: dict) -> list:
    if res.get("error"):
        return [_row("slide", scene, res.get("body"), "skip", res["error"])]
    mu = _f(res.get("mu_k_decel")) if res.get("mu_k_decel") is not None else _f(res.get("mu_k"))
    if res.get("toppled"):
        v, why = "skip", f"toppled (peak tilt {res.get('peak_tilt_deg')} deg): no friction reading"
    elif not res.get("stopped"):
        v, why = "fail", f"still sliding at {res.get('end_v_mm_s')} mm/s after {res.get('substeps')} substeps (v0 {res.get('v0')} m/s)"
    elif mu is not None and mu < THR["slide_mu_min"]:
        v, why = "fail", f"mu_k {mu:.3f} (< {THR['slide_mu_min']}): stop distance {res.get('stop_mm')} mm from {res.get('v0')} m/s"
    else:
        v, why = "pass", f"mu_k {mu} (stop {res.get('stop_mm')} mm in {res.get('stop_s')} s from {res.get('v0')} m/s)"
    return [_row("slide", scene, res.get("body"), v, why, mu_k=mu, mu_k_stop=res.get("mu_k"), n_slide_samples=res.get("n_slide_samples"),
                 speed_trace=res.get("speed_trace"), stop_mm=res.get("stop_mm"), along_mm=res.get("along_mm"),
                 stop_s=res.get("stop_s"), v0=res.get("v0"), peak_tilt_deg=res.get("peak_tilt_deg"), detached_from=res.get("detached_from"),
                 rest_shift_mm=res.get("rest_shift_mm"), writers=res.get("writers"), thresholds={"slide_mu_min": THR["slide_mu_min"]})]


def handset_rows(scene: str, res: dict, frac=None, rng=None) -> list:
    """Hand-set then one verb: did the part / body stay where the hand left it, and what did the read-back say."""
    obj = f"{res.get('articulation')}:{res.get('joint')}" if res.get("articulation") else res.get("body")
    if res.get("error"):
        return [_row("handset", scene, obj, "skip", res["error"])]
    code = [w for w in res.get("writers") or [] if "write_joint_position" in w.get("method", "") or "pose" in w.get("method", "")]
    if res.get("articulation"):
        tol = max(THR["hold_tol_min"], THR["hold_tol_frac"] * (rng or 0.0))
        mv = _f(res.get("moved_by_verb")) or 0.0
        if abs(mv) <= tol:
            v, why = "pass", f"stays where the hand left it through the verb (moved {mv:+.4f}, tol {tol:.4f})"
        elif code:
            v, why = "fail", f"put back by scene code during the verb ({code[0].get('caller')}): {mv:+.4f}"
        else:
            v, why = "fail", f"moved {mv:+.4f} during the verb (physics / drive)"
    else:
        mm = _f(res.get("moved_by_verb_mm")) or 0.0
        dt = abs((_f(res.get("tilt_after")) or 0.0) - (_f(res.get("tilt_before_verb")) or 0.0))
        if mm <= THR["settle_disp_mm"] and dt <= THR["settle_rot_deg"]:
            v, why = "pass", f"stays where it was set down through the verb ({mm:.1f} mm, {dt:.1f} deg)"
        elif code:
            v, why = "fail", f"teleported by scene code during the verb ({code[0].get('caller')}): {mm:.1f} mm"
        else:
            v, why = "fail", f"moved {mm:.1f} mm during the verb"
    keep = {k: res.get(k) for k in ("verb", "verb_args", "verb_ok", "verb_code", "verb_message", "q_start", "q_set", "q_before_verb", "q_after",
                                     "moved_by_verb", "joint_state", "joint_state_key", "joint_state_iids", "facts", "pos_set", "pos_before_verb", "pos_after", "tilt_before_verb", "tilt_after", "moved_by_verb_mm",
                                     "body_state", "writers", "station_before", "station_after", "verb_error")}
    return [_row("handset", scene, obj, v, why, frac=frac, **keep)]


def flat_containers(rec: dict) -> set:
    """Container ids whose text record is a flat place (pad / shelf / drawer position, not a cork ring, not a slot, not on a vessel)."""
    out = set()
    for c in rec.get("containers") or []:
        loc = c.get("record") or {}
        if loc.get("place") and not loc.get("instrument") and not loc.get("on") and not str(loc.get("position", "")).startswith("R"):
            out.add(c.get("container"))
    return out
