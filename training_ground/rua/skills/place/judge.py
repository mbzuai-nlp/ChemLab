"""place: reads where the item ended - out of the hand on the plan's target place (within that place's own tolerance), or still
held, dropped to the floor, toppled or set down elsewhere - and how close it came to the target.

check(inner, ctx) -> the read-out {success, code, progress, ...} (rua.skills.check; collateral is added by
rua.isaac.checks.check).  Moved verbatim from rua/isaac/checks.py on 12-17."""
from __future__ import annotations

import math

from rua.isaac.checks import FLOOR_Z_M, TOPPLE_DEG, _target_xyz, body_floor, scene_name, sync_part
from rua.skills import _on_its_own as OO
from rua.skills._in_hand import still_in_hand, where_now
from rua.skills._spill import spill


def _on_floor_place(inner, n, p) -> bool:
    """check_place's floor test: SYNC on -> body_floor (lowest point on the floor with the floor under it); off -> origin z < FLOOR_Z_M."""
    if sync_part() is not None:
        try:
            fs = body_floor(inner, n, p, inner.pose(n)[1])
            if fs.get("on_floor") is not None:
                return bool(fs["on_floor"])
        except Exception:  # noqa: BLE001 - the 12-12 rule
            pass
    return p[2] < FLOOR_Z_M


def check_place(inner, ctx: dict) -> dict:
    cid = ctx["container"]
    n = scene_name(inner, cid)
    want = (ctx.get("plan") or {}).get("to")
    loc, text, nums = where_now(inner, n, ctx)
    p = [float(c) for c in inner.pose(n)[0]]
    tgt = _target_xyz(inner, cid, want)
    d0 = ctx.get("place_d0")
    prog = 0.0
    if tgt is not None and d0:
        prog = max(0.0, min(1.0, 1.0 - math.dist(p, tgt) / d0))
    tilt = round(float(nums.get("tilt_deg", 0.0)), 1) if isinstance(nums, dict) and nums.get("tilt_deg") is not None else None
    if loc == {"robot": "gripper"}:
        code = "STILL_HELD"
    elif loc is not None and want is not None and all(loc.get(k) == want.get(k) for k in want):
        # 12-17 (the rule the model is told is the rule that judges): where() also names the NEAREST place for an item that
        # stands upright off every place's tolerance (up to 0.3 m away, nums['nearest']) - that is the lab record's fallback for a
        # pushed item, not "placed there": such an item is MISPLACED
        code = "MISPLACED" if isinstance(nums, dict) and nums.get("nearest") else "STILL_HELD" if still_in_hand(inner, n, ctx) else "OK"
    elif _on_floor_place(inner, n, p) or (loc or {}).get("place") == "floor":
        code = "DROPPED"                 # 12-12 (amendment CT): only a body that is on the floor fell; before: every where() None
    elif loc is None and tilt is not None and tilt > TOPPLE_DEG:
        code = "TOPPLED"                 # out of the hand, lying on its side on a surface (not the floor)
    else:
        code = "MISPLACED"               # out of the hand on a surface: off the target, or on it but not standing (tilt >= 15 deg)
    sp = spill(inner, n, ctx)            # 12-23: an open vessel tipped on the way here has lost what ran out, however well it stands now
    if code == "OK" and sp and sp["spills"]:
        code, prog = "SPILLS", 0.66
    if code == "OK":
        prog = 1.0
    clip = None
    if code == "OK":                     # (HOST2_XRD_STAGE=1 only): at the MiniFlex's stage "placed" = in its clip, as the step's facts say
        try:
            from rua.host2 import xrd_stage as _XG

            clip = _XG.in_clip(inner, n, want)
        except Exception:  # noqa: BLE001 - not readable: the rule above stands
            clip = None
        if clip is not None and not clip["in_clip"]:
            code, prog = "MISPLACED", 0.9
    seat = None
    if code == "OK" and clip is None:    # (HOST2_TRUE_SEATS=1 only): in the seat, on the pan, by the seat's own size, the numbers the step's facts give (rua/host2/true_seat.py)
        try:
            from rua.host2 import true_seat as _TS

            seat = _TS.check(inner, ctx, n, want)
        except Exception as exc:  # noqa: BLE001 - not readable: the rule above stands
            print(f"[rua] true_seat check: {exc!r}"[:300], flush=True)
        if seat is not None and not seat["in_seat"]:
            code, prog = "MISPLACED", 0.9
    up = None
    if code == "OK" and OO.ON:           # HOST2_ON_ITS_OWN: at its place, out of the fingers, and leaning on a hand
        up = OO.held_up(inner, n, turned=want is not None and getattr(inner.scene.target(dict(want), cid), "item_rot_w", None) is not None)
        if up:
            code, prog = OO.CODE, 0.9
    return {"success": code == "OK", "code": code, "progress": round(prog, 3), "container": cid, "want": want, "where": loc, "where_text": text,
            "dist_to_target_m": None if tgt is None else round(math.dist(p, tgt), 4), "pos": [round(c, 4) for c in p], "tilt_deg": tilt,
            "off_centre_mm": nums.get("off_centre_mm") if isinstance(nums, dict) else None,
            "within_tolerance": None if not isinstance(nums, dict) or loc is None else not nums.get("nearest"), **({"spill": sp} if sp else {}),
            **({"clip": clip} if clip else {}), **({"seat": seat} if seat else {}), **({"message": OO.says(up)} if up else {})}


def check(inner, ctx: dict):
    return check_place(inner, ctx)
