"""regulator: the adjusting knob's state NOW, read from the same joint the judge reads, and where the helper leaves it (HOST2_REG_SET=1; default 0).

A setting is a quarter turn of the knob up (pressure on) or back (backed off); the joint starts at 0 = backed off and cannot go below it.  The helper moved every part of a verb it did but
this one ("no part to move here"): after a "10 bar" that the helper did, or that failed, the later "0 bar" of the same regulator was asked with the knob at 0 to 15 deg, and 72 deg
back are not there: in the records 28 such steps were asked, 18 of them had no room, 0 of those 18 done; with room 3 of 10.

set_start(inner, cid, up) -> up: at least the lab's own quarter turn from backed off (a knob further up stays where it is); else backed off.  Written by the helper between verbs, never in one."""
from __future__ import annotations

import math
import os

from ..valve.judge import QUARTER_RAD

PART = "knob"


def on() -> bool:
    return os.environ.get("HOST2_REG_SET", "0") == "1"


def wanted(spec):
    """(cylinder, up?) of a regulator verb; None when it names no cylinder."""
    from ..valve.scene import valve_sense

    args = list(spec.get("args") or []) or [spec.get("item"), spec.get("target") or "0"]
    if args[0]:
        from . import pressure as PR                              # HOST2_REG_PRESSURE: the helper leaves the knob at the asked pressure

        PR._ASKED[args[0]] = PR.bar_of(args)
    return (args[0], valve_sense("regulator", [str(a) for a in args]) > 0) if args[0] else None


def _cvh():
    from matterix_tasks.chemlab_embodied import cyl_valve_head as CVH

    return CVH


def read(inner, cid) -> dict:
    """The knob of cylinder cid as the scene has it now; up: as far from backed off as a step has to turn it."""
    CVH = _cvh()
    v = CVH.joint_value(inner, cid, PART) if cid else None
    if v is None:
        return {"missing": True, "why": f"{cid} has no regulator knob in this scene"}
    return {"up": bool(v >= CVH.TURN_MIN_FRAC * QUARTER_RAD - 1e-3), "value_deg": round(math.degrees(v), 1)}


def set_start(inner, cid, up) -> dict:
    CVH = _cvh()
    now = read(inner, cid)
    if now.get("missing"):
        return now
    was = math.radians(now["value_deg"])
    goal = max(was, QUARTER_RAD) if up else 0.0
    if up:
        from . import pressure as PR

        set_ = PR.start_rad(cid, was, math.degrees(CVH.joint_value(inner, cid, "handwheel") or 0.0))
        goal = goal if set_ is None else set_
    if abs(goal - was) > math.radians(0.5):
        import torch

        art = inner.env.scene[CVH.art_name(cid)]
        ids, _ = art.find_joints([CVH.JOINTS[PART]])
        dev = inner.env.device
        e, q = torch.tensor([int(getattr(inner, "env_index", 0))], device=dev), torch.tensor([[goal]], dtype=torch.float32, device=dev)
        with torch.inference_mode():
            art.write_joint_position_to_sim_index(position=q, joint_ids=[ids[0]], env_ids=e)
            art.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), joint_ids=[ids[0]], env_ids=e)
    return dict(read(inner, cid), was_deg=now["value_deg"])
