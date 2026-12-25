"""uncap: reads whether the container's cap is off its thread, out of the hand and not on the floor, and whether the
container still stands where it stood, upright and out of the hand.

check(inner, ctx) -> the read-out {success, code, progress, ...} (rua.skills.check; collateral is added by
rua.isaac.checks.check).  Moved verbatim from rua/isaac/checks.py on 12-17."""
from __future__ import annotations

import math
import os

from rua.isaac.checks import TIP_KNOCK_DEG, _loc_key, scene_name
from rua.skills._in_hand import in_a_hand, not_resting, still_in_hand, where_now
from rua.skills import _on_its_own as OO
from rua.skills._spill import UNCAP as UNCAP_SPILL
from rua.skills._spill import spill

CAP_FLOOR_Z_M = 0.30          # a cap whose body is lower than this (world z) lies on the floor
# HOST2_CAP_ROUND_NECK=1, default 0: a cap that hangs round the neck, all of it under the rim, is on the mouth too.  An NMR tube's cap that tips over on the mouth ends upside down
# with the tube through it (the lab lets a cap pass through its own container): "lies on clamp_bench", 160 mm above that clamp, and a done uncap: 1 of run3's 53, 4 of run2's 134 from round 18 on.
# 2 (the project decides): 1 asked for the cap's middle within its own radius, and a tilted cap hangs with its middle beside the neck: of 6 done uncaps that ended so (run2 from
# round 18 on, run3; all NMR tubes) 1 misses 2, and an earlier version's trip had a cap across the rim (104 deg, 6.7 mm aside) read as off.  2 asks whether the neck reaches the cap as it lies.
ROUND_NECK = int(os.environ.get("HOST2_CAP_ROUND_NECK", "0") or 0)


def _cap_state(inner, n):
    cap = f"{n}_cap"
    pr = inner.P(f"{n}/ScrewCap")
    on = inner.cap_on(n)
    out = {"cap_on": on, "cap_body": cap}
    try:
        p, q = inner.pose(cap)
        out["cap_xyz"] = [round(float(c), 4) for c in p]
        out["cap_tilt_deg"] = round(float(inner.tilt_deg(q)), 1)
    except Exception:  # noqa: BLE001
        out["cap_xyz"] = None
    try:
        out["cap_gripped"] = bool(pr.held[getattr(inner, "env_index", 0)]) if pr is not None and hasattr(pr, "held") else None
    except Exception:  # noqa: BLE001
        out["cap_gripped"] = None
    try:
        out["cap_twist_deg"] = round(math.degrees(float(pr.twist[getattr(inner, "env_index", 0)])), 1) if pr is not None and hasattr(pr, "twist") else None
    except Exception:  # noqa: BLE001
        out["cap_twist_deg"] = None
    try:                                           # the thread model's own state (diagnostics of the read-out; facts, not a method)
        e = getattr(inner, "env_index", 0)
        out["thread_model"] = {"cls": f"{type(pr).__module__}.{type(pr).__name__}", "on": bool(pr.on[e]), "blocked": bool(pr._blocked[e]),
                               "grip": bool(pr._grip[e]), "last_yaw_deg": round(math.degrees(float(pr._last_yaw[e])), 2),
                               "ee": pr._ee is not None, "ee_frame": getattr(pr.cfg, "ee_frame", None),
                               "step_wrapped": getattr(pr.step, "__name__", "") != "step" or bool(getattr(pr, "_eb_r2750_step", False)),
                               "unscrew_deg": round(math.degrees(float(pr.cfg.unscrew_rad)), 1)}
    except Exception as exc:  # noqa: BLE001
        out["thread_model"] = f"{type(exc).__name__}: {exc}"[:200]
    return out


def turned_here(inner, n, ctx, what: str):
    """12-22: did this step's turns take the cap off (what = "opened") / put it on ("closed")?  A step that starts with the work already done
    (a recap whose cap was never off) must not count as done by the robot.  None: the start was not recorded or no thread model."""
    from .scene import thread_count

    t0, t1 = ctx.get("thread0"), thread_count(inner, n)
    return None if t0 is None or t1 is None else bool(t1[what] > t0[what])


def _container_kept(inner, n, ctx):
    loc, text, _ = where_now(inner, n, ctx)
    p, q = inner.pose(n)
    tilt = float(inner.tilt_deg(q))
    w0 = ctx.get("where0")
    return {"where": loc, "where_text": text, "tilt_deg": round(tilt, 1), "moved": _loc_key(loc) != _loc_key(w0) if w0 is not None else None,
            "held": still_in_hand(inner, n, ctx, names=(n,))}


def cap_on_mouth(inner, n):
    """12-22 (seen in a record of the project: the last grip opened with the cap just free, it lay tilted on the bottle's mouth, the hand was empty and the judge said OK):
    does the cap's body, off its thread, still lie over the container's opening?  True: its middle is nearer to the opening's axis than the mouth's radius plus the
    cap's (a cap closes over its mouth, so its own radius stands for the mouth's, which no scene names for every container), its lowest point is less than a cap's
    height over the rim and its highest point over the rim (one lying beside a container is all below it).  Bodies' own bounds; None: the scene cannot say."""
    import numpy as np

    from rua.skills import _reward as RW

    try:
        own, cap = RW.item_box(inner, n), RW.item_box(inner, f"{n}_cap")
        if own is None or cap is None:
            return None
        up = own[1][:, 2]
        rim = own[0] + up * own[2][2]
        d = cap[0] - rim
        along = float(d @ up)
        reach = float(np.abs(cap[1].T @ up) @ cap[2])                  # half of the cap's extent along the opening's axis, as it lies
        aside, radius = float(np.linalg.norm(d - along * up)), float(max(cap[2][0], cap[2][1]))
        if ROUND_NECK == 2 and aside > 1e-6:                            # the cap as a cylinder: how far it reaches toward the opening's axis as it is turned
            c = abs(float(cap[1][:, 2] @ (d - along * up))) / aside
            near = aside < min(radius, float(own[2][0]), float(own[2][1])) + radius * float(np.sqrt(max(0.0, 1.0 - c * c))) + c * float(cap[2][2])
            if near and -2.0 * max(radius, float(cap[2][2])) < along + reach and along - reach < 2.0 * float(cap[2][2]):
                return True
        if ROUND_NECK and aside < radius and -2.0 * float(cap[2][2]) < along + reach <= 0.0:      # nearer to the axis than its own radius and just under the rim: the neck goes through it
            return True
        return bool(aside < 2.0 * radius and along - reach < 2.0 * float(cap[2][2]) and along + reach > 0.0)
    except Exception:  # noqa: BLE001 - a scene without bounds for one of the two
        return None


def check_uncap(inner, ctx: dict) -> dict:
    """uncap: the container's cap is off its thread (the scene's ScrewCap model), the cap is out of the hand, not on the floor and not lying on the
    mouth any more, and the container stands where it stood, upright and not in the hand."""
    n = scene_name(inner, ctx["container"])
    cs = _cap_state(inner, n)
    kept = _container_kept(inner, n, ctx)
    cs["turned_off_here"] = turned_here(inner, n, ctx, "opened")
    from rua.isaac import observe as OB

    tcp = ctx.get("tcp_world")
    # 12-11 (part B, l4_aw_target_2/22): the thread model's grip flag stays set after a partial open while the cap rests on its pad
    # 12 cm under the hand - in the hand = physically at the hand (cap centre within 50 mm of the TCP) and gripped or fingers shut
    near = cs.get("cap_xyz") is not None and tcp is not None and math.dist(cs["cap_xyz"], tcp) < 0.05
    in_hand = near and (bool(cs.get("cap_gripped")) or float(OB.finger_width(inner)) < 0.035)
    if in_hand and ctx.get("cap_touch") is not None:       # HOST2_UNCAP_TOUCH: .. and it has touched the cap in the last 0.5 s, or holds a thing that may carry it
        in_hand = ctx["cap_touch"].has(ctx.get("tcp_hand"))
    if tcp is None:
        in_hand = bool(cs.get("cap_gripped"))
    # 12-22 (found by an earlier check): tcp is the hand NEAREST THE CONTAINER.  With one hand at the bottle and the cap carried off in the other, this passed
    in_hand = in_hand or in_a_hand(inner, cs["cap_body"])
    if ctx.get("cap_watch") is not None:                 # 12-23 (HOST2_HELD_STEADY_ALL): gripped or carried by a hand over the last 0.5 s, and nothing else
        in_hand = still_in_hand(inner, cs["cap_body"], ctx, key="cap_watch")
    on_floor = cs.get("cap_xyz") is not None and cs["cap_xyz"][2] < CAP_FLOOR_Z_M
    says = None
    if ctx.get("cap_rest") is not None and cs["cap_on"] is False and not in_hand and not on_floor:       # HOST2_CAP_RESTS: let go, but does it lie on anything?
        from .reward import height_over_support

        cs["cap_rest"] = rest = not_resting(inner, ctx["cap_rest"], cs["cap_body"], height_over_support(inner, cs["cap_body"]))
        if rest and rest.get("hand"):
            in_hand, says = True, f"the {rest['hand']} hand still touches the cap ({rest['n']:g} N) and there are {rest['air_mm']:.0f} mm of air under it: it does not lie on anything yet"
    sp = spill(inner, n, ctx) if UNCAP_SPILL else None       # HOST2_UNCAP_SPILL: what ran out since it is open stays out
    cs["cap_on_mouth"] = cap_on_mouth(inner, n) if cs["cap_on"] is False else None
    if cs["cap_on"] is None:
        code = "NO_CAP"
    elif cs["cap_on"]:
        code = "CAP_ON"
    elif on_floor:
        code = "CAP_DROPPED"
    elif in_hand:
        code = "CAP_IN_HAND"
    elif kept["tilt_deg"] > TIP_KNOCK_DEG:
        code = "TIPPED"
    elif kept["moved"] or kept["held"]:
        code = "CONTAINER_MOVED"
    elif cs["turned_off_here"] is False:
        code = "WAS_OFF"
    elif cs["cap_on_mouth"]:
        code = "CAP_ON_MOUTH"
    elif sp and sp["spills"]:
        code, says = "SPILLS", f"tilted {sp['tilt_max_deg']:.0f} deg since its cap is off, {sp['runs_out_ml']:g} of its {sp['holds_ml']:g} mL ran out"
    elif cs.get("cap_rest"):
        code = "CAP_MOVING"
    elif up := OO.held_up(inner, n):       # HOST2_ON_ITS_OWN: the container leans on a hand
        code, says = OO.CODE, OO.says(up)
    else:
        code = "OK"
    prog = 1.0 if code == "OK" else 0.0 if code == "WAS_OFF" else (0.66 if cs["cap_on"] is False else min(0.5, abs(float(cs.get("cap_twist_deg") or 0.0)) / 360.0))
    return dict({"success": code == "OK", "code": code, "progress": round(prog, 3), "container": ctx["container"], "cap_in_hand": in_hand,
                 "cap_on_floor": on_floor, **({"message": says} if says else {}), **({"spill": sp} if sp else {})}, **cs, **{"container_" + k: v for k, v in kept.items()})


def check(inner, ctx: dict):
    return check_uncap(inner, ctx)
