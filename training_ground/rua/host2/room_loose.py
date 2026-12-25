"""HOST2_ROOM_LOOSE=1 (default 0): what stands loose in the room, but is no thing of the lab's own list, is called so.

The rooms' stages carry bottles, racks, boxes and notebooks of their own (/World/L6/Labware, /World/L6/Dressing: 759 + 84 bodies in lab 1, 4312 in the five labs, all of them free rigid bodies, none
kinematic; read from the stages, a record of the project).  The texts called every one "the room's bench, wall or shelf" and the answers "the bench or another fixed part of the room": a bottle 17 mm
beside the one to be taken was a wall.  Now "the room's loose bromobenzene_100ml".  No advice; the room's own benches, walls and shelves are called as before."""
from __future__ import annotations

import os
import re

ENV = "HOST2_ROOM_LOOSE"
_RX = re.compile(r"(?:^|/)(?:Labware|Dressing)/([A-Za-z0-9]\w*)")


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def said(name) -> str | None:
    """"the room's loose bromobenzene_100ml" of a name or path that has such a body in it (its cap is said as the bottle it is on); None: another thing, or the switch is off."""
    if not on():
        return None
    m = _RX.search(str(name or ""))
    return f"the room's loose {m.group(1).removesuffix('_cap')}" if m else None


def install() -> None:
    """clearance.body_label names what a ray meets by the scene key and the first part under it ("L6Room_l6_room/L6" for all of the room); with the switch such a body keeps its own name behind that, in the
    form the contacts' names have.  That file itself stays as it is (the code number covers it).  Once a process."""
    from rua.isaac import clearance as CL

    was = CL.body_label
    if getattr(was, "room_loose", False):
        return

    def body_label(path, collider=""):
        s = was(path, collider)
        if on() and s.startswith("L6Room"):
            m = _RX.search(str(path or "")) or _RX.search(str(collider or ""))
            if m:
                return f"{s.split('/')[0]}/L6/{m.group(0).strip('/')}"
        return s

    body_label.room_loose = True
    CL.body_label = body_label
