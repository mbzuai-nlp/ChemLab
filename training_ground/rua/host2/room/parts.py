"""12-22: a vessel that is a part of an instrument (the Parr 4591 cylinder, the Mini Spray collection vessel, the Autosorb cell ...) in a room.

Such a vessel HAS a body in every scene of the build: it is a link of the instrument's own articulation (Parr 4591: link 'vessel' on vessel_joint,
bore r 12.7 mm x 50.8 mm = the 25 mL cylinder of the Parr 4590 series; the fixed head stays in the stand and the cylinder is lowered and slid forward
out from under it when the text world opens the lid, Parr 399M p. 6, the build's asset-1 row 379).  The build's tool planner works in it through its
parts index (chemlab_embodied/tool_part.py: opening, rim, floor, inner profile measured from the asset), and its work check measures the working
point against the opening from the articulation's pose NOW (tool_part.measured_base / within_opening).

What was wrong in a room: tool_part.part_holder places the part by the build's own LAYOUT of the station (stations_more.item_frame_more), and a room
moves the instrument to its room unit (room/place.py) without moving that layout.  So the planned holder stood where the build's bench would be
(lab 5: 36.3 m from the reactor), every stated work point with it, and the step's facts asked the scene for a body named like the container.
Here: the holder (and its target) of a part is put where the articulation stands now, by the build's own measurement (tool_part.opening_now).
Nothing is added to the scene, no rule or tolerance changes: the judge (skills_tools._work_check) already measured from the live pose.

install(inner)   once per open of a room (room/port.py); a scene without parts: nothing happens.
item(sess, cid)  the part as rua/skills/_facts.item gives a container (opening, axis, size), for the step's facts; None: cid is no part here.
"""
from __future__ import annotations

import dataclasses
import math

STATE = {"inner": None}
ENV = "HOST2_ROOM_PARTS"   # 1 (default; rua/rl_lab/host_up.sh) = as this file says; 0 = the lab as it was (a part's vessel planned in the build's own frame, no facts for it)


def on() -> bool:
    import os

    return os.environ.get(ENV, "1") != "0"


def _mods():
    from matterix_tasks.chemlab_embodied import occupant_follow as OF
    from matterix_tasks.chemlab_embodied import tool_part as TP

    return TP, OF


def _yaw(OF, q) -> float:
    R = OF._qmat([float(c) for c in q])
    return math.atan2(float(R[1][0]), float(R[0][0]))


def install(inner) -> dict:
    """tool_part.part_holder answers in the room's frame (the instrument where it stands now).  The wrap is made once per process and reads the
    executor of the room that is open now."""
    if not on():
        return {}
    TP, OF = _mods()
    STATE["inner"] = inner
    if not getattr(TP.part_holder, "_room_parts", False):
        orig = TP.part_holder

        def part_holder(scene, cid, loc, _o=orig):
            h, t = _o(scene, cid, loc)
            ex = STATE.get("inner")
            if h is None or ex is None or getattr(ex, "scene", None) is not scene:
                return h, t
            try:
                _rim, flo = TP.opening_now(ex, h)
                p, q = ex.pose(h.iid)
                yaw = _yaw(OF, q)
            except Exception:  # noqa: BLE001 - no articulation to read: the build's own answer stands
                return h, t
            flo, p = tuple(float(c) for c in flo), tuple(float(c) for c in p)
            return (dataclasses.replace(h, base_w=flo, yaw=yaw, inst_origin=p, inst_yaw=yaw), dataclasses.replace(t, rest_w=flo, yaw_w=yaw))
        part_holder._room_parts = True
        part_holder._orig = orig
        TP.part_holder = part_holder
    parts = {}
    for cid, c in (getattr(getattr(inner.scene, "spec", None), "containers", None) or {}).items():
        loc = (c or {}).get("location") or {}
        if cid in (getattr(inner.scene, "containers", None) or {}) or not loc.get("instrument"):
            continue
        try:
            h, why = TP.part_holder(inner.scene, cid, loc)
            parts[cid] = {"at": [round(float(x), 4) for x in h.base_w], "opening_r_mm": round(1e3 * h.open_r, 1)} if h is not None else {"no": str(why)[:120]}
        except Exception as exc:  # noqa: BLE001
            parts[cid] = {"error": f"{type(exc).__name__}: {exc}"[:160]}
    return parts


def holder(inner, cid):
    """The build's holder of cid when it is a part of an instrument of this scene (placed as the instrument stands now), else None."""
    TP, _OF = _mods()
    if cid is None or cid in (getattr(inner.scene, "containers", None) or {}):
        return None
    loc = ((getattr(inner.scene.spec, "containers", None) or {}).get(cid) or {}).get("location") or {}
    if not loc.get("instrument"):
        return None
    h, _t = TP.part_holder(inner.scene, cid, loc)
    return h


def item(sess, cid):
    """rua/skills/_facts.item for a part: the opening's rim centre ('top'), the floor point under it ('base'), the vessel's outer radius from the
    parts index (bbox of its meshes about the opening's axis).  'n' is not a scene body of its own (the instrument's link carries it)."""
    if not on():
        return None
    import numpy as np

    inner = sess.inner
    try:
        TP, _OF = _mods()
        h = holder(inner, cid)
    except Exception:  # noqa: BLE001 - not a scene of the build, or a name that is no container of it: the caller's own way
        return None
    if h is None:
        return None
    rim, flo = (np.array([float(c) for c in x]) for x in TP.opening_now(inner, h))
    row = TP._index().get(h.part) or {}
    bb, c0 = row.get("bbox_m"), (row.get("opening") or {}).get("centre_m")
    r = max(abs(float(bb[i][k]) - float(c0[k])) for i in (0, 1) for k in (0, 1)) if bb and c0 else float(h.open_r)
    eye = np.eye(3)
    return dict(n=f"{h.iid}:{h.wslot}", p=flo, R=eye, spec={}, axis=eye[:, 2], base=flo, top=rim, r=float(r), h=float(rim[2] - flo[2]), tilt=0.0, held=False, cap=None,
                where=(None, f"in {h.iid}", {"instrument": h.iid, "slot": h.wslot}), part=h.part, opening_r=float(h.open_r))
