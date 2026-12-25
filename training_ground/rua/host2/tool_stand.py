"""Which notch of the pipette stand each pipette hangs in.  Setting HOST2_TOOL_STAND; default 0 = the lab as before.

What was wrong.  A station's stand (Heathrow HS120026, 12 notches 30 deg apart, pipette axes 80 mm from its middle) carries three pipettes side by side toward the robot:
the 10 mL at +60 deg, the 1 mL at 0, the 20-200 uL at -60.  So the 1 mL hangs between two others, 80 mm from each (69 mm along the bench, the outer two 40 mm further back).
A hand from the front has the neighbours' handles at both sides of its fingers.  run2 + run3: the 1 mL standing there was never taken in 53 of 99 pipettings, the 10 mL, with
one side free, in 22 of 127; the 20-200 uL was the asked tool in 0 of 379.  Lab 1's near pipettings read one by one: 16 of 65 ended at the 1 mL between its neighbours.

What is changed: the home places, in the build's own ToolPlace of a station, before a scene is planned.  Stand, assets, the stand's place on the bench: as they are.  The 10 mL keeps
its notch (+60); the 20-200 uL hangs in the notch at the back (180), and the 1 mL
  1  at -60: 139 mm from both others
  2  at -30: 113 mm from the 10 mL, 155 mm from the 20-200 uL
Measured offline with this body's recorded pipette grips (12-23, the stands of seven recorded rooms of labs 1 to 5, both hands, 25 turns round the pipette, five standing places; the
grip, 20 mm up, 60 mm back and 65 mm drawn out of the notch): free room round the hand.  Stands where a hand has 15 mm or more: see the switch's row; -30 gives the 1 mL to
both hands more often than -60, where the stand itself is behind the left hand's fingers.
A stand that a room has turned round, or that stands close to a wall, may need other notches: the task's room file says so by zone (field "tool_notches", {zone: {pipette: deg}}),
looked up each time a scene is planned.
a room file with "tool_notches_alone": true has its own notches with the setting at 0 too (the room was laid out for them); every other room then keeps the build's.
The hook of a pipette's handle points away from the stand's middle, as the build hangs it.  What reads a home (the picture of the room, the scene's dock that holds a resting
tool and takes it back within 25 mm and 12 deg, the judge's 'back in the stand', the step's texts, the helper) asks this same ToolPlace, or the tool's own pose."""
from __future__ import annotations

import dataclasses
import math
import os

ENV = "HOST2_TOOL_STAND"
NOTCH_DEG = {"1": {"pipette": -60.0, "pipette200": 180.0}, "2": {"pipette": -30.0, "pipette200": 180.0}}      # the build: pipette 0, pipette10 +60, pipette200 -60 (tools.PIPETTE10_NOTCH_DEG ..)
STATE = {"done": None}
ROOM_ENV, OUT_M = "HOST2_NOTCH_ROOM", {"pipette10": 0.008}          # see roomy()
TOOTH_R_M, TOOTH_HALF_M, TOOTH_DEG = 0.0845, 0.011, 15.0             # the stand's asset: its teeth's middles lie so far from its middle, are so wide each side, stand so far beside a notch's middle line


def value(v=None) -> str:
    v = str(os.environ.get(ENV, "0") if v is None else v).strip()
    return v if v in NOTCH_DEG else "0"


def on(v=None) -> bool:
    return value(v) != "0"


def half_width(r_m) -> float:
    """how far the two teeth beside a notch stand from its middle line, r_m from the stand's middle (the notch is a wedge, its sides 15 deg from that line)"""
    return r_m * math.sin(math.radians(TOOTH_DEG)) - TOOTH_HALF_M


def roomy() -> bool:
    """HOST2_NOTCH_ROOM (default 0 = the lab as before): the 10 mL pipette hangs 8 mm further out in its own notch, 88 instead of 80 mm from the stand's middle.
    At 80 mm the teeth stand 9.7 mm from the notch's middle line; the 10 mL's shaft is 10.0 mm thick each side (1 mL 6.0, 20-200 uL 4.5): it was jammed between them, 0.1 to 0.3 mm deep, at the
    start of 18 of 18 takes measured.  At 88 mm they stand 11.8 mm from it.  Its handle (26 mm deep) lies on the teeth up to 96 mm from the middle: its middle stays over them."""
    return os.environ.get(ROOM_ENV, "0") == "1"


def outward(dock, middle, by) -> tuple:
    """a pipette's home (origin, R) `by` metres further from the stand's middle, in the same notch, the same height and turn"""
    (ox, oy, oz), R = dock
    k = 1.0 + by / math.hypot(ox - middle[0], oy - middle[1])
    return ((middle[0] + k * (ox - middle[0]), middle[1] + k * (oy - middle[1]), oz), R)


def further(tp):
    """the ToolPlace with the pipettes of OUT_M further out in the notches they hang in"""
    new = {k + "_dock": outward(getattr(tp, k + "_dock"), tp.stand_origin, by) for k, by in OUT_M.items() if getattr(tp, k + "_dock", None) is not None}
    return dataclasses.replace(tp, **new) if new else tp


def alone() -> bool:
    """does a room file that this process is told to use (HOST2_ROOM_INVENTORY) bring its own notches whatever the setting says?"""
    import json
    from pathlib import Path

    for x in str(os.environ.get("HOST2_ROOM_INVENTORY") or "").split(","):
        task, _, name = x.strip().partition("=")
        f = Path(__file__).resolve().parent / "room" / "inventories" / f"{task}.{name}.json"
        if name and f.is_file() and any(json.loads(f.read_text()).get(k) for k in ("tool_notches_alone", "tool_swap")):
            return True
    return False


def turned(dock, middle, deg) -> tuple:
    """a pipette's home (origin, R) in the notch `deg` round from the one toward the robot, by the build's own rule (tools.tool_place); its height stays.
    middle: the stand's origin.  R's columns: x_P along the rim, y_P (the hook's side) away from the stand's middle, z_P up."""
    (ox, oy, oz), _R = dock
    r = math.hypot(ox - middle[0], oy - middle[1])
    a = math.radians(deg)
    d = (-math.cos(a), -math.sin(a))
    return ((middle[0] + r * d[0], middle[1] + r * d[1], oz), ((d[1], d[0], 0.0), (-d[0], d[1], 0.0), (0.0, 0.0, 1.0)))


def moved(tp, notches):
    """the ToolPlace with the pipettes of `notches` in their new notches; a pipette the station has not is left out"""
    new = {}
    for kind, deg in notches.items():
        dock = getattr(tp, kind + "_dock", None)
        if dock is not None:
            new[kind + "_dock"] = turned(dock, tp.stand_origin, deg)
    return dataclasses.replace(tp, **new) if new else tp


def swapped(tp, pairs):
    """the ToolPlace with the tools of each pair in each other's place, by the task's room file (field "tool_swap", {zone: [[tool, tool], ..]}; no field: as before, whatever the
    setting).  Why: at the pump of lab 1 the 150 mm spatula stands in the middle of the build's narrow rack: of 427 poses of the left hand from ten standing places none was free, the best 9 mm inside
    the capillary holder and the spoon; at the rack's left edge, where the micro spatula stands, the same hand has 5 mm over the rack and 28 mm elsewhere.  Each keeps its own height and turn."""
    new = {}
    for a, b in pairs or ():
        da, db = getattr(tp, a + "_dock", None), getattr(tp, b + "_dock", None)
        if da is None or db is None:
            continue
        (ax, ay, az), ra = da
        (bx, by, bz), rb = db
        new[a + "_dock"], new[b + "_dock"] = ((bx, by, az), ra), ((ax, ay, bz), rb)
    return dataclasses.replace(tp, **new) if new else tp


def swap_of_room(station) -> list:
    from .room import carrier as C

    return ((C.STATE.get("inv") or {}).get("tool_swap") or {}).get(station) or []


def of_room(station, v=None) -> dict:
    """the notches of a zone's stand in the room now being opened: the value's own, with what the task's room file says for this zone in their place"""
    own = dict(NOTCH_DEG.get(value(v)) or {})
    from .room import carrier as C

    inv = C.STATE.get("inv") or {}
    if not own and not inv.get("tool_notches_alone"):
        return own
    said = ((inv.get("tool_notches") or {}).get(station)) or {}
    return {**own, **{k: float(d) for k, d in said.items() if k in ("pipette", "pipette10", "pipette200")}}


def install() -> dict:
    """The new homes in the build's tool_place of this process, before a scene is planned.  Once per process."""
    if STATE["done"] is None:
        from matterix_tasks.chemlab_embodied import tools as T

        v, f0 = value(), T.tool_place

        def tool_place(lay, cap_pad_u=None, _f=f0):
            tp = _f(lay, cap_pad_u=cap_pad_u)
            tp = None if tp is None else swapped(moved(tp, of_room(tp.station)), swap_of_room(tp.station))
            return further(tp) if tp is not None and roomy() else tp

        for k, w in vars(f0).items():                       # marks other files left on the function (tool_rack.py's) stay readable
            setattr(tool_place, k, w)
        tool_place._rua_tool_stand = v
        T.tool_place = tool_place
        STATE["done"] = {"value": v, "notch_deg": dict(NOTCH_DEG.get(v) or {}), "rooms_own": alone(), "further_out_m": dict(OUT_M) if roomy() else {}}
    return STATE["done"]
