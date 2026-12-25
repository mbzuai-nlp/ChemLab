"""The ion chromatograph's finger recess at another width.  Setting HOST2_IC_RECESS_MM=<18 .. 20>; unset or 0, the default: the recess as an earlier check made
it (rua/host2/door_repairs.py, HOST2_DOOR_REPAIR=1: 17 mm from front to back behind the shut leaf).  Needs HOST2_DOOR_REPAIR=1; changes nothing else of it.

Why a number and not "the real one": the maker prints no size of the recess.  What the maker shows (S1, S2):
  how a person opens the door   no handle, no rib and no latch to press on the front.  The door is a deep shell; in its free side wall, right behind the front panel, at
                                half height and below, is a moulded recess for the fingers.  One pulls ("Pull open", "Open the ... compartment door": S2).  Two dark
                                catches sit at the top of the housing's opening (S1 pages 1 and 13); nothing is released by hand.
  the recess, read off S1       two photographs with the door open (page 1: the whole door; page 13: its side seen square on).  Scaled by the leaf's height (0.414 m in
                                the asset, itself an estimate):  height about 120 mm (0.29 of the door's), its top 0.49 of the door's height below the door's top;
                                from its rear rim to the door's outer front edge 20 .. 25 mm, of which the front panel's own edge strip takes about 8 mm (page 13);
                                room for a finger 14 .. 20 mm, most likely 15 .. 17.  ESTIMATED, +-3 mm: the photographs are oblique and retouched.
So 17 mm is inside what the photographs allow and is not shown to be too narrow.  A person's finger is 14 to 15 mm broad at its last joint (a published study's means,
read in a search listing only) and thinner than broad; the lab's finger is 17.7 mm thick (last link, the vendor's mesh) and does not pass 17.0.  This setting widens the
recess for that finger WITHIN the photographs' range (20 mm at most): a choice made for the lab's hand, not a correction of the asset, and to be called so.
Not changed: the recess's height (92 mm) and its place (its middle 47 % below the door's top; page 1 read by an earlier check: 63 %), the rib on the leaf (not on the real
instrument, no grip), mass, hinge, range.

S1  Thermo Fisher Scientific, brochure BR71858-EN "Dionex Integrion HPIC system", pages 1 and 13 (documents.thermofisher.com; copy: a record of the project)
S2  Dionex Integrion HPIC System Operator's Manual 22153-97003 rev. 06, figures 2 and 3, pages 187 to 217 (Chemistry-Sim/references/manuals/thermo_dionexintegrion)"""
from __future__ import annotations

import os

ENV = "HOST2_IC_RECESS_MM"
IID = "thermo_dionexintegrion"
JOINT = "main_door_joint"
LEAF_BACK_Y = -0.264          # base_link frame: the shut leaf's inner face (hinge at y -0.270, the leaf 12 mm thick)
AS_BUILT_MM = 17.0            # door_repairs: the cut ends at y -0.247
MOST_MM = 20.0                # the widest the photographs allow (S1)
STATE: dict = {"done": None}


def asked():
    """The width asked for in mm; None: nothing asked (unset, empty, 0, or no number)."""
    try:
        v = float(os.environ.get(ENV, "0") or 0.0)
    except ValueError:
        return None
    return v if v > 0.0 else None


def on() -> bool:
    return asked() is not None


def index() -> dict:
    """The door repair's own numbers for this instrument with the asked width, in this process only, before a scene is planned.  Called once (rua/host2/scene.py)."""
    from rua.host2 import door_repairs as DR

    v = asked()
    if v is None:
        return {"skipped": "nothing asked"}
    if STATE["done"] is not None:
        return dict(STATE["done"], again=True)
    if not DR.on():
        return {"skipped": f"{DR.ENV} is off: there is no recess to widen"}
    if not AS_BUILT_MM < v <= MOST_MM:
        return {"skipped": f"{v:g} mm is outside {AS_BUILT_MM:g} (as built) .. {MOST_MM:g} mm (the widest the maker's photographs allow)"}
    was = DR.REPAIRS[IID]
    cuts = []
    for link, at, lo, hi in was["cuts"]:
        if link == "left_shell":
            if abs(hi[1] - (LEAF_BACK_Y + AS_BUILT_MM / 1000.0)) > 1e-9:
                return {"skipped": f"the recess of {DR.__name__} is not the one this was written for (its back at y {hi[1]})"}
            hi = (hi[0], round(LEAF_BACK_Y + v / 1000.0, 6), hi[2])
        cuts.append((link, at, lo, hi))
    link, lo, hi, normal, room = was["pull"][JOINT]
    DR.REPAIRS[IID] = dict(was, cuts=tuple(cuts), pull=dict(was["pull"], **{JOINT: (link, lo, hi, normal, round(v / 1000.0, 6))}))
    STATE["done"] = {"recess_mm": v, "was_mm": AS_BUILT_MM, "back_y": round(LEAF_BACK_Y + v / 1000.0, 6)}
    return dict(STATE["done"])
