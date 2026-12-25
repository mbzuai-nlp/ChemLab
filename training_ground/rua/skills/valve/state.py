"""valve: the cylinder valve's state NOW, read from the same joint the judge reads, and the valve's start position.

The valve is a real part of the lab build: every gas cylinder the world keeps on the cylinder stand or in the gas cabinet has its
valve head as an articulation ``valvehead_<cylinder id>`` (the lab's cyl_valve_head, row 3050) whose handwheel turns on
``handwheel_joint`` - revolute about the valve's axis, 0 .. 720 deg, 0 = the closed stop, positive = counter-clockwise seen from above
= opening, no spring.  judge.py reads how far that joint turned during a step; this file reads where it stands.

read(inner, cid)             -> {"open": bool, "joint": "handwheel_joint", "value_deg": ..., "closed_max_deg": ..., "body": ...}
                                or {"missing": True, "why": ...} when the scene has no valve head for that cylinder
set_start(inner, cid, open_) -> puts the handwheel where the world says the valve stands when an episode starts (a start state only,
                                written before the episode's first action; never a way to do a valve step)

Numbers (none new): a valve counts as closed within the judge's own SHUT_RAD of its closed stop (12-22; before, 18 deg = what a close
judged by its turning could leave); beyond that it is open.  The open start position is the lab's own open act: one quarter turn from the stop (scene_more CYL_TURN_RAD).
Nothing here names a hand or a body."""
from __future__ import annotations

import math

from .judge import QUARTER_RAD, READ_RAD

PART = "handwheel"


def _cvh():
    from matterix_tasks.chemlab_embodied import cyl_valve_head as CVH

    return CVH


def closed_max_rad() -> float:
    """What the room reads as shut (judge.READ_RAD, 5 deg); the step's own limit is that or, with HOST2_VALVE_SHUT4=1, one degree less."""
    return READ_RAD


def open_start_rad() -> float:
    """Where an open valve stands at an episode's start: the lab's own open act from the closed stop (one quarter turn)."""
    return QUARTER_RAD


def read(inner, cid: str) -> dict:
    """The valve of cylinder cid as the scene has it now (the judge's own joint reading)."""
    CVH = _cvh()
    v = CVH.joint_value(inner, cid, PART) if cid else None
    if v is None:
        return {"missing": True, "why": f"{cid} has no valve head ({CVH.art_name(str(cid))}) in this scene"}
    lim = closed_max_rad()
    return {"open": bool(v > lim), "joint": CVH.JOINTS[PART], "value_deg": round(math.degrees(v), 1),
            "closed_max_deg": round(math.degrees(lim), 1), "body": f"scene:{CVH.art_name(cid)}"}


def set_start(inner, cid: str, open_: bool) -> dict:
    """The handwheel written to the valve's start position (open: the lab's quarter turn; closed: the stop), at rest.  -> read()."""
    import torch

    CVH = _cvh()
    n = CVH.art_name(cid)
    if n not in inner.env.scene.keys():
        return {"missing": True, "why": f"{cid} has no valve head ({n}) in this scene"}
    art = inner.env.scene[n]
    ids, _ = art.find_joints([CVH.JOINTS[PART]])
    dev = inner.env.device
    e = torch.tensor([int(getattr(inner, "env_index", 0))], device=dev)
    q = torch.tensor([[open_start_rad() if open_ else 0.0]], dtype=torch.float32, device=dev)
    with torch.inference_mode():
        art.write_joint_position_to_sim_index(position=q, joint_ids=[ids[0]], env_ids=e)
        art.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), joint_ids=[ids[0]], env_ids=e)
    return dict(read(inner, cid), start_written="open" if open_ else "closed")
