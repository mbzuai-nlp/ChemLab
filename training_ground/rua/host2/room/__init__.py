"""host2 room scene: a whole L6 lab room as the host's scene.

Setting (one env variable, host2 style; read here only):

    HOST2_SCENE   'lab' (default, unset = the zone-bench lab as before) | 'room:lab1' ... 'room:lab5' (an L6 lab room, physics-repaired 12-14)

What 'room:<lab>' does (rua/host2/scene.py calls into this package; nothing here names a robot):
  * tables.py  the room's own tables (station table, layout, colliders, inventory placement) and the stage's prim poses;
  * nav.py     the floor occupancy of the room and paths through its aisles for a body of a given radius; the body-level station
               table (where a body stands for each station, from the body's own standoff and frame, HandBody.frame_from_front);
  * place.py   the room in the scene: the whole room stage loaded into the env, the build's task scene placed into the room (its
               instruments / furniture / items on their room units), the room's copies of those deactivated; the room's own runtime
               rules (l6_runtime: rockers, motors, door seals, contact follow) connected to the simulation;
  * route.py   the base control through the aisles: a base to a room station is driven as the body's own base control along way-points
               of the path (each leg one base move of the body, with its contact stop and its own driver budget).
Room files are read-only (showcase_labs is never written).
"""
from __future__ import annotations

import os

from rua import where as WH

SETTING = "HOST2_SCENE"
L6 = str(WH.ROOMS)      # the text world's own setting (chemlab labtasks/level6.py)
LABS = {
    "lab1": {
        "lab": "lab1",
        "dir": f"{L6}/lab1v2phys",                       # physics-repaired stage + l6_runtime.py
        "stage": f"{L6}/lab1v2phys/lab1v2phys_l6.usda",
        "tables": f"{L6}/lab1v2",                         # layout.json, colliders.json, robot_stations.json, inventory_*.json
        "runtime": f"{L6}/lab1v2phys/l6_runtime.py",
        "inventory": f"{L6}/lab1v2/inventory_lab1v2.json",
    },
    # 12-22: labs 2-5.  "tables" = the folder of the station table and of the inventory file chemlab's level6.LABS names; "layout" (when
    # given) = the folder of layout.json / colliders.json / inventory_placement.json (lab 2's station table was made from the lab2v7 layout)
    "lab2": {
        "lab": "lab2",
        "dir": f"{L6}/lab2v7phys",
        "stage": f"{L6}/lab2v7phys/lab2v7phys_l6.usda",
        "tables": f"{L6}/lab2v4",
        "layout": f"{L6}/lab2v7",
        "runtime": f"{L6}/lab2v7phys/l6_runtime.py",
        "inventory": f"{L6}/lab2v4/inventory_lab2.json",
    },
    **{f"lab{n}": {
        "lab": f"lab{n}",
        "dir": f"{L6}/lab{n}phys",
        "stage": f"{L6}/lab{n}phys/lab{n}phys_l6.usda",
        "tables": f"{L6}/lab{n}",
        "runtime": f"{L6}/lab{n}phys/l6_runtime.py",
        "inventory": f"{L6}/lab{n}/inventory_lab{n}.json",
    } for n in (3, 4, 5)},
}
# 12-22: where a body stands for a unit whose station in the lab's own table is out of any arm's reach of it, though free floor beside it is not (floor map):
# {station: standing cell, heading it faces (rad)}.  lab 5: the round desiccator stands at the far edge of a deep bench; the table steps out along its nominal
# front, 1.55 m from it; behind it there is free floor 0.6 m away.  The table stands in the middle of the reactor bay's cylinder stand, 0.72 m beside the only
# cylinder there a task turns (cyl_n2_rb): no hand gets to its valve; free floor right in front of it.
LABS["lab5"]["stand"] = {"desiccator_a2": {"xy": [12.5, 7.775], "yaw": -1.570796}, "cylinder_rack_rb": {"xy": [20.1, 0.875], "yaw": -1.570796}}
# lab 3, the same desiccator: it stands 0.25 m from the NORTH edge of island bench A2 (1.5 m deep), the table's station is on the south side: measured there, the place
# P1-01 is 1.41 m ahead of the chassis front, a hand gets to 0.93.  Free floor on the north side (aisle A - B): the body stands there, as in lab 5.
# Only with the lid repair on (HOST2_LID_REPAIR=1): without it the lid is on, the helper does these verbs and the lab stays as it was.
LABS["lab3"]["stand_if"] = {"HOST2_LID_REPAIR": {"desiccator_a2": {"xy": [10.225, 4.425], "yaw": -1.570796}}}


def setting() -> str:
    return (os.environ.get(SETTING) or "lab").strip() or "lab"


def lab_of(value: str | None = None) -> dict | None:
    """The room entry of a scene setting value, or None for the zone lab.  Raises on an unknown value."""
    v = setting() if value is None else (value or "lab")
    if v == "lab":
        return None
    if not v.startswith("room:") or v[5:] not in LABS:
        raise ValueError(f"{SETTING}={v!r}: use 'lab' or one of {['room:' + k for k in LABS]}")
    return LABS[v[5:]]


def active() -> dict | None:
    return lab_of()
