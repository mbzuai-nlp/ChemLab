"""Filter paper circles as bodies a hand takes and lays (12-23; what a person can do and the lab has no body for is a fault of
the lab; the circle lies on a watch glass, as people carry and weigh it).  Setting HOST2_FILTER_CIRCLE (default 0 = the lab as it was), together
with a room inventory that names circles (lab 1: HOST2_ROOM_INVENTORY=l6_lab1_acetanilide_campaign=paper, the same for host and driver).

What a person does: before a suction filtration a paper circle is laid flat on the perforated plate of the Buchner funnel.  The text world has `robot fit-paper
FUNNEL` (a paper out of the box at the station, no body: the build's box is one block, filter_paper_box.py, 'no finger reaches' a single circle lying flat).

The real things (all three are bodies the library already has, nothing new is drawn):
- the circle: Cytiva Whatman 1001-055, Grade 1, 55 mm across, 180 um thick, 87 g/m2 -> 0.2067 g (Grade 1 data sheet; chemsim_labware/whatman_grade1_filter_55mm/
  body.usda; its collider is 0.5 mm thick);
- the funnel: Haldenwanger 127C/1 for 55 mm papers, the plate 101.5 mm over its foot, inner radius 29.5 mm; the library's row already has the seat `paper` there;
- the watch glass: DURAN 60 mm (8.4 mm high, 7.7 g).  A circle lying flat on a bench cannot be taken (0.18 mm over the top); lying in the concave glass its rim
  stands near the glass's rim, and pressing one side down lifts the other.

What changes with the setting (host): the library row of the watch glass gets a seat `paper` (REST_Z_M over its foot, the height the circle comes to rest at in the
glass's collision bodies: MEASURED, see the constant), so a circle can start 'on' a watch glass and where() names it there; the type of the circle spawns the single
circle, not the box (rl_lab/host_up.sh sets the build's own EB_FILTER_PAPER_BOX=0 with it; a room hosts no paper box).  Nothing is held, moved or judged here: pick
and place are the lab's own verbs with their own judges (the place: the funnel's seat `paper`).
Driver (text world, only for an inventory with the fields): `text_world_add` = {id: {type, location[, graspable]}} containers the text world gets at the start; `text_world_holds`
= {id: [families]}: what may lie on that item (the text world's own rule for a holder item, `holds` + `carried_with_load`).  The text world's `fit-paper` is unchanged:
it still takes its paper out of the box at the station and needs no circle in the funnel (to make the lying circle the condition, the text world must change: upstream).

THE BODY (lab 1 started with the setting and the variant inventory, code copy 559aa9e68a14cda9): the start makes both circles, each lying on its
watch glass ('whatman_circle_1' on watch_glass_2, 'whatman_circle_2' on watch_glass_3: tilt 0, off the glass's middle by 0.0 mm).  The build's scene builder makes
the containers in the order of their names and asks a start 'on' another item before that item exists, so a circle must sort AFTER its glass: the ids were
'filter_circle_N' until 03:20 ('starts at watch_glass_2:top (not hosted)', no body).
NOT USABLE YET: no hand has taken a circle off the glass (0 of 6 by the fingers, 0 of 3 with the spatula; a record of the project sections 5 and 8).  The way
a person does it is tweezers: this hand holds the bench tweezers (3 of 6 tries: lifted 25 cm out of the rack and kept in the air, a 4th 15 cm; upstream.md section 12), but the build's tweezers
do not squeeze: by the build's own rule (tools.py, 'An item too low for the hand's pads ...') an item counts as held once it lies between the open tips, and only
an item narrower than the tips' 6 mm gap is taken so.  A 55 mm circle is not; a person nips its EDGE (across 0.2 mm).  That edge nip is the next repair (a hold
rule of its own: the project's word first), not made.  Until then the circle is the helper's work.  The text side works (the variant's reference answer 1.0 in the text world)."""
from __future__ import annotations

import os

ENV = "HOST2_FILTER_CIRCLE"
GLASS, CIRCLE, FUNNEL = "labware.duran_watch_glass_60mm", "labware.whatman_grade1_filter_55mm", "labware.haldenwanger_buchner_127c1_55mm"
SEAT = "paper"
REST_Z_M = 0.0085
"""The circle's origin over the watch glass's foot when it lies in the glass.  MEASURED 12-23 with the library's two bodies in a lab-2 dev simulator: it comes
to rest 8.49 mm over the foot, level within 1 deg: ON the glass's rim (the glass is 8.36 mm high and its inner radius at the rim, 27.51 mm, is the circle's own
27.5 mm), not down in the hollow."""
FITS = ["filter_paper"]                    # the circle's kind in the library row


def on(value=None) -> bool:
    return str(os.environ.get(ENV, "0") if value is None else value) == "1"


def seat() -> dict:
    return {"pos": [0.0, 0.0, REST_Z_M], "rot": [0.0, 0.0, 0.0, 1.0], "fits": list(FITS)}


def into(index) -> bool:
    """the seat in one copy of the labware index (its row of the watch glass); True if it was put in now"""
    row = index.get(GLASS) if isinstance(index, dict) else None
    if not isinstance(row, dict) or SEAT in (row.get("seats") or {}):
        return False
    row["seats"] = dict(row.get("seats") or {}, **{SEAT: seat()})
    return True


def index() -> dict:
    """The seat in every loaded copy of the labware index (tube_holder.apply's list of copies), in this process only; no file changes."""
    from matterix_tasks.chemlab_embodied import crosswalk as X

    n, said = 0, []
    for name, get in (("json", lambda: X._json("chemsim_labware/labware_index.json")), ("crosswalk", X.labware_index)):
        try:
            n += int(into(get()))
        except Exception as e:  # noqa: BLE001
            said.append(f"{name}: {type(e).__name__}: {e}")
    try:
        from matterix_tasks.chemlab_embodied import seat_on as SO

        for m in list(getattr(SO, "_MERGED", {}).values()):
            n += int(into(m))
    except Exception as e:  # noqa: BLE001
        said.append(f"seat_on: {type(e).__name__}: {e}")
    try:
        from matterix_assets.equipment import chemsim_slots as CS
        from matterix_assets.labware import inventory_labware as IL
        from matterix_assets.layout import inventory as INV

        n += int(into(CS._load(CS.CHEMSIM_LABWARE_INDEX_PATH))) + int(into(IL._index(os.path.join(IL.CHEMSIM_LABWARE_DIR, "labware_index.json"))))
        f0 = INV.chemsim_labware_index
        if not getattr(f0, "_paper_seat", False):
            def chemsim_labware_index(_f=f0):
                d = _f()
                into(d)
                return d

            chemsim_labware_index._paper_seat = True
            INV.chemsim_labware_index = chemsim_labware_index
    except Exception as e:  # noqa: BLE001 - no Isaac side in this process (the driver, a test)
        said.append(f"asset package: {type(e).__name__}: {e}")
    return {"rows": n, "seat": seat(), **({"not_done": said} if said else {})}


def world_start(inv, world) -> dict:
    """Driver: the inventory's `text_world_add` / `text_world_holds` in the text world, before the first command.  -> what was done ({} without the fields)."""
    out = {}
    if world is None or not isinstance(inv, dict):
        return out
    for cid, c in (inv.get("text_world_add") or {}).items():
        if cid in world.containers:
            continue
        world.new_container(cid, c["type"], dict(c["location"]))
        if c.get("graspable"):                           # the catalog's word is the two-finger gripper's ('no finger reaches' a circle lying flat); the inventory says so only
            world.containers[cid].info["graspable"] = True   # for a thing that lies where a hand can take it (the circle on its watch glass)
        out[cid] = [None, dict(c["location"])]
    for cid, fam in (inv.get("text_world_holds") or {}).items():
        c = world.containers.get(cid)
        if c is None:
            continue
        c.info["holds"] = tuple(dict.fromkeys(tuple(c.info.get("holds") or ()) + tuple(fam)))
        c.info["carried_with_load"] = True
        out[f"{cid}.holds"] = list(c.info["holds"])
    return out
