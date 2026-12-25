"""12-22 (rooms): a lab task's inventory for the room scene (rua/host2/room/inventories/<task>.json), generated.

    PYTHONPATH=<repo> python -m rua.host2.room.make_inventory --task l6_lab2_icp_calibration --lab lab2 \
        --carrier l4_icp_wastewater_1/1/base --verbs rua/host2/checks/room/lab2_icp_calibration_verbs.json [--add-instruments a,b] [--start start.json]

Reads the task's verb list (rua.host2.labtask.compile), the task's text world at its start (chemlab session, world seed 101; --start: a dump
of it made before, --dump writes it), the room's tables and the build's list of places (build_places.json).  Fields: room/port.py,
room/carrier.py (uses, spawn, add_instruments, tools), room/place.py (add, pads).  An item starts where the text world has it; one whose
start place the room has no body for (lab 4 and 5 have no glassware cabinet) starts on a free pad of the station its first pick is made at,
in the text world too (text_world_start, as lab 1's).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPAWN_IN = ("flammables_cabinet", "standards_cabinet", "fridge_4c", "consumables_cabinet", "reagent_shelf_a", "acids_cabinet", "bench_shelf")
TOOL_VERBS = ("pipette", "scrape")


def start_state(task: str, out_dir) -> dict:
    """{cid: {type, location, cap, family, masses}} of every container of the task's text world at the start, + cylinders, robot."""
    from robot_harness.core.paths import setup_chemlab

    setup_chemlab()
    from robot_harness.core.session import Session
    from rua.host2.labtask.executor import LabTaskExecutor, RecordRunner

    s = Session(task, str(out_dir), LabTaskExecutor(runner=RecordRunner()), budgets={"lab_s": None}, world_seed=101)
    s.start()
    w = s.world
    items = {c: {"type": x.type_id, "location": dict(x.location or {}), "cap": x.cap if x.closure else None, "family": x.family,
                 "masses": {k: float(v) for k, v in x.masses.items()}} for c, x in w.containers.items()}
    gas = getattr(w, "gas", None)
    cyl = {c: bool((g if isinstance(g, dict) else g.__dict__).get("valve_open")) for c, g in (getattr(gas, "cylinders", None) or {}).items()}
    at = {}
    if cyl:
        from chemlab.world.gas import network

        at = {c: {"type": str(g.type), "place": str((g.location or {}).get("place")), "position": str((g.location or {}).get("position"))}
              for c, g in network(w).cylinders.items()}
    return {"task": task, "items": items, "cylinders": cyl, "cylinders_at": at, "spot": getattr(w.robot, "spot", None)}


def verbs_of(doc):
    for c in doc["commands"]:
        for v in c["verbs"]:
            yield v


def key_of(loc: dict) -> str:
    if loc.get("instrument"):
        return f"{loc['instrument']}:{loc.get('slot')}"
    return f"{loc.get('place')}:{loc.get('position')}"


def make(task, lab, carrier, doc, start, more=()):
    from . import tables as T

    room = T.load(lab)
    bp = json.loads((HERE / "build_places.json").read_text())["places"]
    items = list(doc["totals"]["items"])
    vs = list(verbs_of(doc))
    stage = set(room.stage_children("Labware"))
    text = {c: start["items"].get(c) for c in items}
    used_keys = {str(v.get("target")) for v in vs if v["verb_class"] == "place"} | {key_of(e["location"]) for e in text.values() if e}

    def room_has(cid, loc):
        """The room (or a build body standing in it) has this start place."""
        if cid in stage or room.record(cid):
            return True
        if loc.get("instrument"):
            return True
        p = bp.get(loc.get("place"))
        return p is not None and (not p["storage"] or bool(room.unit_of_place(loc["place"])))

    tws, notes = {}, []
    busy = set(used_keys)
    for cid, e in text.items():                                       # start places the room has no body for
        if e is None or room_has(cid, e["location"]):
            continue
        st = next((v["station"] for v in vs if v["verb_class"] == "pick" and v.get("item") == cid), None)
        zone = next((z for z, s in (room.stations_tab.get("zone_pads") or {}).items() if s == st), None)
        pad = f"{zone}_pad" if zone and zone != "fume_hood" else "hood_pad"
        spot = next((f"{pad}:{p}" for p in (bp.get(pad) or {}).get("positions") or [] if f"{pad}:{p}" not in busy), None)
        if zone is None or spot is None:
            notes.append(f"{cid}: starts at {key_of(e['location'])}, which the room has no body for and no pad stands free at {st}: free bench there, found at the open (room/spots.py)")
            continue
        busy.add(spot)
        tws[cid] = dict(zip(("place", "position"), spot.split(":", 1)))
    loc_of = {c: (tws.get(c) or e["location"]) for c, e in text.items() if e}

    def buildable(cid, loc):
        """The build's own world has the place, with a body of it in this room."""
        if loc.get("instrument"):
            return True
        p = bp.get(loc.get("place"))
        return p is not None and str(loc.get("position")) in p["positions"] and (not p["storage"] or bool(room.unit_of_place(loc["place"])))

    mine = [p for p in bp if bp[p]["storage"] and room.unit_of_place(p) and any(k.startswith(p + ":") for k in used_keys)]
    order = [p for p in SPAWN_IN if p in mine] + [p for p in SPAWN_IN if p not in mine]        # a unit the task uses anyway comes first
    free = [(pl, pos) for pl in order if pl in bp and room.unit_of_place(pl) for pos in bp[pl]["positions"] if f"{pl}:{pos}" not in used_keys]
    free = [(pl, pos) for pl, pos in free if not any(k.startswith(pl + ":") and k.endswith(pos) for k in used_keys)]
    out_items, add, cylinders = {}, {}, {}
    for cid in items:
        e = text.get(cid)
        if e is None:
            out_items[cid] = None                                      # a gas cylinder: hosted with its valve head
            c = (start.get("cylinders_at") or {}).get(cid)
            if c:
                cylinders[cid] = c
            continue
        loc = loc_of[cid]
        out_items[cid] = {"type": e["type"], "location": loc, "cap": e["cap"], "family": e["family"], "masses": e["masses"]}
        a = {"type": e["type"], "location": loc, "cap": e["cap"], "family": e["family"], "l6_location": loc}
        if not buildable(cid, loc):                                    # the room's own spot: the build spawns it on a free shelf, the room layer
            if not free:                                               # puts it at the room's body of the same id / at its room spot
                notes.append(f"{cid}: no free build shelf to spawn from")
                continue
            pl, pos = free.pop(0)
            a["location"] = {"place": pl, "position": pos}
        add[cid] = a
    uses, seen = [], set()
    for cid, loc in loc_of.items():
        st = next((v["station"] for v in vs if v["verb_class"] in ("pick", "pour", "pipette", "scrape") and v.get("item") == cid), None)
        uses.append([cid, key_of(loc), st])
        seen.add((cid, key_of(loc), st))
    for v in vs:
        if v["verb_class"] == "place" and ":" in str(v.get("target")):
            u = (v["item"], str(v["target"]), v["station"])
            if u not in seen:
                seen.add(u)
                uses.append(list(u))
    zone_of = {s: z for z, s in (room.stations_tab.get("zone_pads") or {}).items()}
    tools = {}
    for v in vs:
        if v["verb_class"] in TOOL_VERBS and not str(v.get("target") or "").startswith("syringe"):       # a syringe is filled without a tool
            tools[v["station"]] = tools.get(v["station"], 0) + 1
    tool_st = {s: zone_of[s] for s in tools if s in zone_of}
    for s in [s for s in tool_st if s == "pads_fume_hood"]:                    # a hood's floor is small: only the foot whose tools the verbs take
        cl = {v["verb_class"] for v in vs if v["station"] == s and v["verb_class"] in TOOL_VERBS}
        if len(cl) == 1:
            tool_st[s] += ":stand" if cl == {"pipette"} else ":rack"
    spare = [z for z in ("storage", "bench", "analysis", "fume_hood") if z not in {t.split(":")[0] for t in tool_st.values()}]
    left = {}
    for s, n in sorted(((s, n) for s, n in tools.items() if s not in zone_of), key=lambda e: -e[1]):      # a tool set no zone of the task uses stands there
        hood = (room.items.get((room.stations.get(s) or {}).get("unit")) or {}).get("in_hood")
        if hood and "pads_fume_hood" in tool_st:
            continue                                                   # an instrument in the hood: the hood's own tool set
        if spare and (room.stations.get(s) or {}).get("kind") != "storage":
            tool_st[s] = spare.pop(0)
        else:
            left[s] = n
    if left:
        notes.append(f"tool verbs at stations with no tool set beside them: {left}")
    pads = []
    for _c, k, _s in uses:
        if k.split(":")[0].endswith("_pad") and k not in pads:
            pads.append(k)
    if all(c["place"] in ("cylinder_rack", "gas_cabinet_flammable") for c in cylinders.values()):       # the build has these by that name, else carrier.py hosts them all
        cylinders = {}
    return {"task": task, "carrier": carrier,
            "about": "Generated by rua/host2/room/make_inventory.py from the task's verb list, its text world at the start (world seed 101) and the room's "
                     "tables; the fields are explained there, in room/port.py, room/carrier.py and in lab 1's inventory.",
            "add_instruments": list(more), "spawn": "task", "items": out_items, "add": add, "bring": [], "start_station": doc.get("start_station") or "pads_bench",
            "valves_open_at_start": [c for c in items if (start.get("cylinders") or {}).get(c)], "pads": pads, "tools": tool_st, "uses": uses,
            "text_world_start": tws, "notes": notes, **({"cylinders": cylinders} if cylinders else {})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--lab", required=True)
    ap.add_argument("--carrier", required=True)
    ap.add_argument("--verbs", required=True)
    ap.add_argument("--add-instruments", default="")
    ap.add_argument("--start", help="JSON of start_state (made before)")
    ap.add_argument("--dump", help="write start_state here")
    ap.add_argument("--out")
    a = ap.parse_args()
    for k in ("verbs", "start", "dump", "out"):                       # the chemlab session changes the working directory
        if getattr(a, k):
            setattr(a, k, str(Path(getattr(a, k)).resolve()))
    if a.start and Path(a.start).is_file():
        start = json.loads(Path(a.start).read_text())
    else:
        start = start_state(a.task, Path(a.dump or a.verbs).with_suffix(".session"))
        if a.dump:
            Path(a.dump).write_text(json.dumps(start, default=str))
    inv = make(a.task, a.lab, a.carrier, json.loads(Path(a.verbs).read_text()), start, [x for x in a.add_instruments.split(",") if x])
    out = Path(a.out) if a.out else HERE / "inventories" / f"{a.task}.json"
    kept = json.loads(out.read_text()) if out.is_file() else {}
    inv.update({k: kept[k] for k in ("gold_changes", "same_unit", "stations") if kept.get(k)})       # written by hand: stay
    out.write_text(json.dumps(inv, indent=1))
    print(json.dumps({"written": str(out), "items": len(inv["items"]), "uses": len(inv["uses"]), "pads": inv["pads"], "tools": inv["tools"],
                      "text_world_start": inv["text_world_start"], "notes": inv["notes"]}))


if __name__ == "__main__":
    main()
