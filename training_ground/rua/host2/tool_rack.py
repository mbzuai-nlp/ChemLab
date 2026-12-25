"""The rack the spatulas, the spoon and the tweezers of a station stand in.  Setting HOST2_TOOL_RACK=1; default 0 = the lab as before.

What was wrong.  The build stands a station's hand tools in ONE small tube rack, the Biotage 416301SP (148 x 108 x 58 mm, 48 holes of 13 mm at 18 mm pitch): the
200 mm spatula, the 150 mm spatula and the micro spatula in its back row 54 and 72 mm apart, the capillary holder 25 mm (hole to hole) beside the spatula, the 250 mm
tweezers 90 mm IN FRONT of the spatula (their top 196 mm over the rack, the spatulas' 95 mm), and the chemical spoon, whose 22 mm bowl goes into no 13 mm hole, leaning
on the rack's back 27 mm BEHIND the spatula.  That was laid out for a two-finger gripper that comes down from above.  A hand comes from the front, with a palm behind its
fingers: measured offline with this body's own thin-rod grips over 24 turns of the hand and three standing places (lab 1 work-up bench), the best
free room of hand and arm to everything else was: spatula -1 mm (left hand) and 10 mm (right), spoon 7 and 37 mm, 200 mm spatula 13 and 50 mm, micro spatula 19 and
27 mm; nearest thing always a neighbouring tool.  run2: 71 scrape tries of the model, 0 done (53 never had the tool).

What is changed, in the build's own numbers of this process, before a scene is planned (no file of the build, no file of rua/isaac):
  the rack    the tube rack the library already holds for 25-30 mm tubes: SP Bel-Art (SP Scienceware) No-Wire autoclavable test tube rack, 21 places (3 x 7), cat. no.
              18746-0004 (red; 18745-0004 white, 18747-0004 blue; Fisher 22288145), polypropylene, 245.9 x 103.9 x 63.8 mm (9.68 x 4.09 x 2.51 in): PUBLISHED (Fisher
              Scientific product page https://www.fishersci.com/shop/products/sp-scienceware-no-wire-autoclavable-test-tube-racks-8/22288145, as cited in Chemistry-Sim
              scripts/labware/racks.py, asset labware.belart_nowire_rack_30mm).  ESTIMATED there, because the maker does not publish them: hole pitch 34.27 x 32.63 mm
              (7 x 3 holes laid out evenly inside a 3 mm rim), hole 30.5 mm, tiers at 29-32 and 61-64 mm, 3 mm floor, mass 126 g.  The asset is used as it is.
  the layout  ESTIMATED (ours; a rack has no rule for which hole a spatula goes into): the four tools the tasks scrape with in the FRONT row and its neighbours, every
              third hole, 102.8 mm apart: micro spatula, 150 mm spatula, chemical spoon (its bowl passes a 30.5 mm hole: it stands IN the rack now); behind them, 65.3 mm
              further back and half way between (68.5 mm aside): the 200 mm spatula and the tweezers, and the capillary holder in the back row's middle hole.
              Offline, the same measure: spatula 37 and 50 mm, spoon 41 and 50 mm, 200 mm spatula 39 and 50 mm, micro spatula 49 and 44 mm.
  its place   the rack is 98 mm longer than the old one.  Where the task asks for a zone's tool set at a station, the room packs the set afterwards by its real
              footprint (rua/host2/room/spots.py), so with the longer foot a station can come out packed differently: measured by building the same room twice
              from the same code: lab 3 calcination nothing but the racks' tools moves; lab 5 mannitol the bench station's
              tool set stands 575 mm along the bench and its pads P1 to P4 87 to 213 mm deeper, up to 480 mm along.  For a zone no task asks tools from, the
              rack stands at the old one's centre, and where an instrument, a wall or a placement pad would be under or within 15 mm of its foot, or a task's
              spot within 40 mm, rack and tools slide along the bench by the least step of 10 mm that frees the whole foot (fit(), called from the zone's tool
              set in rua/host2/room/place.py; the pipette stand stays): lab 5 analysis 30 mm, storage 20 mm.
  by hand     12-23, solid hands, a record of the project.  Before the files were in the repo: lab 3 bench, 150 mm spatula out and back in its hole, left
              hand, no neighbour moved 5 of 6; lab 5 bench, spoon 4 of 4; whole scrape (calcination k 153) judged OK 1 of 2.  On the installed files with an earlier version's
              code: lab 5 spoon 3 of 3; lab 3 spatula 8 of 13 (the grip of the first tries 4 of 5; right hand with the middle finger folded 1 of 1, with it out the
              take is refused before touching: the finger would be inside the tweezers); no neighbour and no rack moved in any try.
  still so    a tool stands upright in its hole because the scene holds it while it rests (the build's dock: let go within 25 mm and 12 deg of its stand pose it
              goes back).  Once a hand lifts it, the 0.8 mm blade turns in a two-pad grip as soon as its end is off the hole's floor (7.7 deg in the first 2 mm) and
              leans 9 to 10 deg, as far as the 30.5 mm hole lets its shaft go; the losses by hand came after that.  A tool's end is free of the rack 61 mm over
              the hole's floor (the upper plate), the old rack's ring was about 33 mm up.

The names of the holes stay the build's ("4" the spatula, "8" the micro spatula, "1" the 200 mm one, "44" the tweezers, "14" the capillary holder, "25" a lift-out
tool, "29".."32" tweezers brought from another station): they are added to the rack's row in every loaded copy of the labware index, so no rule that names a hole
changes.  The spoon's place is tool_specs.SPOON_REST 'from_rack_m'; its height (the rack's floor instead of the bench top) is put right in the build's tool_place.
The step's facts measure hole, ring and neighbours with rays as before: no text is written here."""
from __future__ import annotations

import dataclasses
import math
import os

ENV = "HOST2_TOOL_RACK"
OLD, RACK = "labware.biotage_selekt_rack_416301sp", "labware.belart_nowire_rack_30mm"
COLS, ROWS = 7, 3
# hole name -> (column 1..7 along the rack, row: +1 the row nearest the robot, 0 the middle, -1 the back).  With the rack turned as the build turns it
# (tool_specs.SPATULA_REST yaw 90 deg) the rack's +y row is the one nearest the robot and its +x end is the micro spatula's end, as in the old rack.
HOLES = {"8": (7, 1), "4": (4, 1), "1": (6, -1), "14": (4, -1), "44": (2, -1), "25": (1, -1), "29": (2, 0), "30": (3, 0), "31": (5, 0), "32": (6, 0)}
SPOON = (1, 1)
STATE = {"done": None}


def on(value=None) -> bool:
    return str(os.environ.get(ENV, "0") if value is None else value) == "1"


def alone() -> bool:
    """does a room file that this process is told to use (HOST2_ROOM_INVENTORY) ask for this rack (field "tool_rack": 1) whatever the setting says?"""
    import json
    from pathlib import Path

    for x in str(os.environ.get("HOST2_ROOM_INVENTORY") or "").split(","):
        task, _, name = x.strip().partition("=")
        f = Path(__file__).resolve().parent / "room" / "inventories" / f"{task}.{name}.json"
        if name and f.is_file() and json.loads(f.read_text()).get("tool_rack"):
            return True
    return False


def here(zone=None) -> bool:
    """does this zone's rack stand in the room now being opened: by the setting (every zone), or by the room's own file (field "tool_rack": [zone, ..]).  zone None: any zone.
    Why the acetanilide room asks for it at the pump: the build's rack has a hole 11 mm across, the spatula's spoon is 9 mm; two fingertips on the 3.5 mm rod lean the tool 5 to 8 deg, the spoon
    comes up 7 to 13 mm beside the hole's middle, catches under the plate and is drawn out of the fingers (3 N on it).  And that rack stands right behind the funnel, the wrist 2 to 8 mm from it.
    Only there: at the bench the longer foot would push the tool set 0.55 m along, over the pads."""
    from .room import carrier as C

    zones = (C.STATE.get("inv") or {}).get("tool_rack") or []
    return on() or (bool(zones) if zone is None else zone in zones)


def grid(row) -> dict | None:
    """{x0, px, y: {+1, 0, -1}, z, like} of the rack's row of the labware index, from its own seats (the library's holes of columns 1, 3, 5, 7); None: not this rack."""
    seats = (row or {}).get("seats") or {}
    try:
        a1, a7, c1 = (seats[k]["pos"] for k in ("A1", "A7", "C1"))
    except (KeyError, TypeError):
        return None
    px = (float(a7[0]) - float(a1[0])) / (COLS - 1)
    if not (0.030 < px < 0.040 and float(c1[1]) > float(a1[1])):
        return None
    return {"x0": float(a1[0]), "px": px, "y": {1: float(c1[1]), 0: 0.5 * (float(c1[1]) + float(a1[1])), -1: float(a1[1])}, "z": float(a1[2]), "like": seats["A1"]}


def hole(g, col, row) -> list:
    return [round(g["x0"] + (col - 1) * g["px"], 5), round(g["y"][row], 5), g["z"]]


def into(index) -> bool:
    """the tools' holes in one copy of the labware index (the rack's row); True if they were put in now"""
    row = index.get(RACK) if isinstance(index, dict) else None
    g = grid(row)
    if g is None or all(k in row["seats"] for k in HOLES):
        return False
    row["seats"] = dict(row["seats"], **{k: dict(g["like"], pos=hole(g, c, r), fits=["hand_tool"], item_yaw_deg=0.0) for k, (c, r) in HOLES.items()})
    return True


def copies() -> list:
    """[(name, index)] every loaded copy of the labware index of this process (as rua/host2/paper.py finds them)"""
    out, said = [], []
    try:
        from matterix_tasks.chemlab_embodied import crosswalk as X

        out += [("json", X._json("chemsim_labware/labware_index.json")), ("crosswalk", X.labware_index())]
    except Exception as e:  # noqa: BLE001
        said.append(f"crosswalk: {type(e).__name__}: {e}")
    try:
        from matterix_tasks.chemlab_embodied import seat_on as SO

        out += [("seat_on", m) for m in list(getattr(SO, "_MERGED", {}).values())]
    except Exception as e:  # noqa: BLE001
        said.append(f"seat_on: {type(e).__name__}: {e}")
    try:
        from matterix_assets.equipment import chemsim_slots as CS
        from matterix_assets.labware import inventory_labware as IL

        out += [("slots", CS._load(CS.CHEMSIM_LABWARE_INDEX_PATH)), ("inventory", IL._index(os.path.join(IL.CHEMSIM_LABWARE_DIR, "labware_index.json")))]
    except Exception as e:  # noqa: BLE001 - no Isaac side in this process (a test)
        said.append(f"asset package: {type(e).__name__}: {e}")
    STATE["copies_not_found"] = said
    return out


def index() -> dict:
    """The rack, its holes and the spoon's place in the build's own numbers of this process, before a scene is planned.  Once per process; when the library has no such
    rack (or another grid than the one this was made for) NOTHING is changed and the answer says so."""
    if STATE["done"] is not None:
        return STATE["done"]
    from matterix_tasks.chemlab_embodied import crosswalk as X
    from matterix_tasks.chemlab_embodied import tools as T
    from matterix_tasks.chemlab_embodied.assets import tool_specs as TS

    g = grid(X.labware_index().get(RACK))
    if g is None or TS.SPATULA_REST.get("asset") != OLD or not isinstance(TS.SPOON_REST.get("from_rack_m"), tuple):
        STATE["done"] = {"not_done": f"the library's row of {RACK} or the build's tool rack is not what this was made for; the lab is as before"}
        return STATE["done"]
    n = sum(int(into(d)) for _name, d in copies())
    try:                                            # later copies (the asset package builds its index when asked): the holes go in as it is read
        from matterix_assets.layout import inventory as INV

        f0 = INV.chemsim_labware_index
        if not getattr(f0, "_rua_tool_rack", False):
            def chemsim_labware_index(_f=f0):
                d = _f()
                into(d)
                return d

            chemsim_labware_index._rua_tool_rack = True
            INV.chemsim_labware_index = chemsim_labware_index
    except Exception as e:  # noqa: BLE001
        STATE.setdefault("copies_not_found", []).append(f"inventory: {type(e).__name__}: {e}")
    sx, sy, _z = hole(g, *SPOON)
    was = TS.SPOON_REST["from_rack_m"]

    def numbers(new):                               # the build's numbers as the room now being opened wants them (rooms of one process may differ)
        TS.SPATULA_REST["asset"], TS.SPATULA_REST["_rua_tool_rack"] = (RACK, OLD) if new else (OLD, None)
        TS.SPOON_REST["from_rack_m"] = (round(-sy, 5), round(sx, 5)) if new else was      # (into the bench, along it) from the rack's middle: the hole's (x, y) turned by the rack's 90 deg

    numbers(on())
    f0 = T.tool_place
    if not getattr(f0, "_rua_tool_rack", False):
        def tool_place(lay, cap_pad_u=None, _f=f0, _floor=g["z"]):
            new = here(getattr(lay, "station", None))
            numbers(new)
            tp = _f(lay, cap_pad_u=cap_pad_u)
            sd = getattr(tp, "spoon_dock", None) if tp is not None and new else None
            if sd is not None:                      # the spoon stands on the rack's floor now, not on the bench top behind the rack
                (ox, oy, oz), R = sd
                tp = dataclasses.replace(tp, spoon_dock=((ox, oy, oz + _floor), R))
            return tp

        tool_place._rua_tool_rack = True
        T.tool_place = tool_place
        if not on():                                # the zones of one room differ: whoever asks the build for a zone's rack or for a hole of it gets that zone's (the build reads one constant)
            from matterix_tasks.chemlab_embodied import plugin_acts_spot as PS, skills_tools as SKT

            def of_zone(f, zone):
                def g_(x, *a, **k):
                    numbers(here(zone(x)))
                    return f(x, *a, **k)
                return g_

            SKT.tool_names = of_zone(SKT.tool_names, lambda st: st)                        # asked first in the build's loop over the stations, then the rack is made
            SKT.tweezers_dock, PS.dock = of_zone(SKT.tweezers_dock, lambda tp: tp.station), of_zone(PS.dock, lambda tp: tp.station)
    STATE["done"] = {"rack": RACK, "was": OLD, "index_copies": n, "holes": {k: hole(g, c, r) for k, (c, r) in HOLES.items()}, "spoon_hole": hole(g, *SPOON),
                     "spoon_from_rack_m": (round(-sy, 5), round(sx, 5)), "pitch_mm": [round(1e3 * g["px"], 2), round(1e3 * (g["y"][1] - g["y"][0]), 2)],
                     **({} if on() else {"only_in_rooms_that_ask": True}),
                     **({"copies_not_found": STATE["copies_not_found"]} if STATE.get("copies_not_found") else {})}
    return STATE["done"]


# ------------------------------------------------------------------------------------------------ the longer rack's place on a room's bench
FOOT_M = (0.2459, 0.1039)                  # the rack's foot, published (length along the bench, width)
OLD_FOOT_M = (0.148, 0.108)                # the Biotage rack's
SLIDE_M = [round(0.01 * i * s, 2) for i in range(0, 31) for s in ((1,) if i == 0 else (-1, 1))]      # along the bench: 0, -10, +10 .. +-300 mm
SPOT_CLEAR_M = 0.040                       # from the rack's foot to the middle of a task's own thing standing on the bench (a vial, a bottle)
FOOT_MARGIN_M, PAD_CLEAR_M = 0.015, 0.080  # free room round the foot; a placement pad's half width (75 mm) + 5 mm: no pad's square under the rack
SLID = {}                                   # {rack name: {"mm": shift along the bench, "why": ..}} of the scene built last (the host's log, moved_things.md)


def foot_points(c, along, across) -> list:
    """15 points of the foot of a rack standing at c: its middle line and its two long edges, every quarter of its length"""
    hl, hw = FOOT_M[0] / 2.0, FOOT_M[1] / 2.0
    return [c + a * hl * along + b * hw * across for a in (-1.0, -0.5, 0.0, 0.5, 1.0) for b in (-1.0, 0.0, 1.0)]


def pad_under(c, along, across, p) -> bool:
    """a placement pad (a square of 2 x PAD_CLEAR_M, its sides along the bench) with its middle at p reaches under the foot of a rack standing at c"""
    d = p[:2] - c[:2]
    return abs(float(d @ along[:2])) - FOOT_M[0] / 2.0 < PAD_CLEAR_M and abs(float(d @ across[:2])) - FOOT_M[1] / 2.0 < PAD_CLEAR_M


def foot_gap(c, along, across, p) -> float:
    """how far the point p is from the foot of a rack standing at c (0 inside it), in the bench's plane"""
    d = p[:2] - c[:2]
    return float(math.hypot(max(abs(float(d @ along[:2])) - FOOT_M[0] / 2.0, 0.0), max(abs(float(d @ across[:2])) - FOOT_M[1] / 2.0, 0.0)))


def slide(free, pads, spots, c, along, across):
    """The smallest shift along the bench at which the whole foot stands free (free(point): on the room's surface, clear of the room's things), no placement pad lies
    under it and no recorded spot of a task's own thing is nearer than SPOT_CLEAR_M.  -> the shift (m, + = along), 0.0 when it is free where the tool set was put;
    None: no such place within 0.3 m (the rack stays)."""
    for s in SLIDE_M:
        q = c + s * along
        if (all(free(p) for p in foot_points(q, along, across)) and not any(pad_under(q, along, across, o) for o in pads)
                and all(foot_gap(q, along, across, o) >= SPOT_CLEAR_M for o in spots)):
            return s
    return None


def fit(free, pads, spots, group, poses, Tz, d) -> dict | None:
    """Room placement (rua/host2/room/place.py, the zone's tool set): the rack is 98 mm longer than the one the tool set was laid out for; where its foot is not free
    beside the zone's instruments, pads or the task's things, the rack and what stands in it (not the pipette stand) slide along the bench.  pads: the middles of the
    pads placed before, spots: the recorded places of the task's own things (both at any height: only those at the bench's height count); group: {name: position in the
    build's frame} of the zone's tool set; poses: built.poses; Tz, d: the zone's transform and the tool set's shift.  -> {keys, shift (room frame, m), mm, why, feet}
    or None (nothing to do)."""
    import numpy as np

    rack = next((k for k in group if k.startswith("tool_rack_") and (poses.get(k) or {}).get("asset") == RACK), None)
    if rack is None:
        return None
    R = np.asarray(Tz.R, float)
    along, across = R @ np.array([0.0, 1.0, 0.0]), R @ np.array([1.0, 0.0, 0.0])           # build frame: the bench runs along y, x goes into it; the rack's long side lies along the bench
    c = np.asarray(Tz.p(group[rack]), float) + np.asarray(d, float)
    level = lambda L: [np.asarray(o, float) for o in L if abs(float(o[2]) - float(c[2])) < 0.06]
    pads, spots = level(pads), level(spots)
    s = slide(free, pads, spots, c, along, across)
    keys = [rack] + [k for k in group if str((poses.get(k) or {}).get("on", "")).startswith(rack + ":")]
    SLID[rack] = {"mm": None if s is None else round(1e3 * s), "at": [round(float(v), 3) for v in (c + (s or 0.0) * along)], "things": keys}
    if s != 0.0:                                                                            # what is in the way where the tool set was put
        SLID[rack]["at_0"] = {"foot_points_not_free": sum(not free(p) for p in foot_points(c, along, across)), "pads_under": [[round(float(v), 3) for v in o] for o in pads if pad_under(c, along, across, o)],
                              "spots_near": [[round(float(v), 3) for v in o] for o in spots if foot_gap(c, along, across, o) < SPOT_CLEAR_M]}
    if s is None:
        SLID[rack]["why"] = "no free place for the whole foot within 0.3 m along the bench: it stands where the old rack stood"
        return None
    feet = [c + s * along + a * along for a in (-0.085, 0.0, 0.085)]                       # what later pads keep their distance from
    if s == 0.0:
        return {"keys": [], "shift": np.zeros(3), "mm": 0, "why": "", "feet": feet}
    return {"keys": keys, "shift": s * along, "mm": round(1e3 * s), "why": f"; tool rack slid {1e3 * s:+.0f} mm along the bench (its foot is {1e3 * FOOT_M[0]:.0f} mm long)", "feet": feet}
