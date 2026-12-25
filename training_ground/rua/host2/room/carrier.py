"""12-22 (rooms): the carrier task's lab made the lab task's, from fields of the lab task's inventory (rua/host2/room/inventories/<task>.json).

A lab task runs in the scene of a CARRIER, a single task of the build whose scene hosts the instruments (room/port.py).  Lab 1's task found
a carrier that hosts everything.  For the other rooms four things may differ, each one a field of the inventory (absent: nothing changes):

  add_instruments  [iid, ...]  instruments the lab task touches that the carrier's lab lacks and the build hosts elsewhere: they join the
                   carrier task's instrument list and lab config when the host resolves the task, so the build hosts them as its own.
  uses             [[cid, "place:pos" | "iid:slot", station], ...]  every set-down and start place of the lab task (its verb list): what the
                   build otherwise reads from the carrier's recorded gold to decide which racks / tube holders / stands it spawns, and
                   what room/spots.py fits to the room.
  spawn            "task": only the lab task's containers become build bodies; every other container of the room is the room's own body
                   (the stock inside a replaced cabinet / fridge stays: place.deactivate_list keeps it, see keep_stock()).
  ice_bed          true: the build's packed ice (a pit for the round flask) in the ice bath's seat even if flat-bottomed vessels use that seat too.
  add[cid] of a container the carrier's world already has: it starts at add's location (world and spec).

begin(inv) before the carrier is reset, end() at close.  Nothing here names a lab, a task or a robot.
"""
from __future__ import annotations

import json
import math
import os

USES = "HOST2_ROOM_USES"        # JSON of the inventory's 'uses' (read by room/place.py and room/spots.py)
STATE = {"inv": None, "resolve": None}


def key_loc(key: str) -> dict:
    """'iid:slot' / 'place:pos' as a world location; which of the two it is, the caller's world decides (loc_in)."""
    head, _, rest = str(key).partition(":")
    return {"head": head, "rest": rest}


def loc_in(world, key: str):
    """The world location of a key in this chemlab world, None when that world has neither an instrument nor a place of the name."""
    k = key_loc(key)
    if k["head"] in (getattr(world, "bridges", None) or {}):
        return {"instrument": k["head"], "slot": k["rest"]}
    if k["head"] in (getattr(world, "places", None) or {}):
        return {"place": k["head"], "position": k["rest"]}
    return None


def begin(inv) -> dict:
    end()
    inv = inv or {}
    STATE["inv"] = inv
    os.environ[USES] = json.dumps(inv.get("uses") or [])
    more = list(inv.get("add_instruments") or [])
    out = {"uses": len(inv.get("uses") or []), "spawn": inv.get("spawn"), "add_instruments": more}
    if more:
        import chemlab.rl.tasks as RT

        orig, tid = RT.resolve, str(inv.get("carrier") or "").split("/")[0]

        def resolve(task_id, *a, _o=orig, **k):
            t = _o(task_id, *a, **k)
            return with_instruments(t, more) if task_id == tid else t
        STATE["resolve"] = (RT, orig)
        RT.resolve = resolve
    if inv.get("stations"):                                          # benches of the build its scenes leave out unless asked (prep: the spray dryer)
        from matterix_tasks.chemlab_embodied import integrated as INT
        from matterix_tasks.chemlab_embodied import stations_more as SM

        STATE["stations"] = [(m, a, getattr(m, a)) for m, a in ((INT, "HOSTED_INT"), (SM, "HOSTED_MORE"))]      # the scene's default / the runner's list
        for m, a, old in STATE["stations"]:
            setattr(m, a, tuple(dict.fromkeys(tuple(old) + tuple(inv["stations"]))))
        from matterix_tasks.chemlab_embodied import stations_prep as SP

        SP.register(tuple(x for x in inv["stations"] if x in SP.STATIONS_2))             # their own layouts (drawers, clamp); the build does it for prep only
        out["stations"] = list(inv["stations"])
    if inv.get("ice_bed"):                                            # 12-22: the packed ice that bears a round flask in the ice bath, also where a flat-bottomed
        from matterix_tasks.chemlab_embodied import ice_bed as IB    # vessel uses the same seat later (it stands on the ice, 12 mm up); the build leaves the ice out then

        STATE["ice"] = (IB, IB._types_at)
        IB._types_at = lambda scene, _o=IB._types_at: {k: (v & set(IB.BEDS)) or v for k, v in _o(scene).items()}
        out["ice_bed"] = True
    if inv.get("cylinders"):
        _host_cylinders(inv["cylinders"])
        out["cylinders"] = sorted(inv["cylinders"])
    return out


def _host_cylinders(cyl: dict) -> None:
    """The gas cylinders the lab task's verbs turn ('cylinders' of the inventory: {cid: {type, place, position}}) instead of the carrier world's:
    the build's own cylinder of that catalogue type with its valve head, on a seat of its stand; cylinder_T takes each to its place in the room.
    One kept in the gas cabinet stands in the build's own gas cabinet, on its seat (its doors are the build's; Parr: H2 there, N2 on a stand)."""
    from matterix_tasks.chemlab_embodied import scene_more as SMo

    Sc = SMo.EmbodiedSceneMore

    def world_cylinders(self):
        out = {}
        for n, (cid, c) in enumerate(sorted(cyl.items()), 1):
            if SMo.cylinder_parts(c["type"]):
                own = c["place"] == "gas_cabinet_flammable"
                out[cid] = (c["type"], c["position"] if own else f"C{n}")
                self.cylinder_place[cid] = c["place"] if own else "cylinder_rack"
        return out
    STATE["cyl"] = (Sc, Sc._world_cylinders)
    Sc._world_cylinders = world_cylinders


def seat_in_room(room, place, position):
    """xyz (env frame) of a seat of a storage unit of the room by the unit's own slot table; None: no such unit or slot."""
    from matterix_tasks.chemlab_embodied import crosswalk as X

    from . import place as P

    unit = room.unit_of_place(place)
    unit = unit if isinstance(unit, str) else None                       # a place spread over several units: no slot table
    path = f"/World/L6/Storage/{unit}"
    u = P.shifted(room.stage_poses([path])).get(path) if unit else None
    rows = X.storage_index().get("furniture." + unit.rsplit("_", 1)[0]) if unit else None
    sl = next((s for s in (rows or {}).get("slots", []) if s["name"] == position), None)
    return None if u is None or sl is None else P.T.between(((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)), u).p(sl["pos"])


def cylinder_T(room, scene) -> dict:
    """{cid: T}: each of the inventory's cylinders from the build's stand to the room's own cylinder of that id, else to its seat of the lab's stand."""
    from . import place as P

    out = {}
    for cid, c in ((STATE.get("inv") or {}).get("cylinders") or {}).items():
        if cid not in (getattr(scene, "cylinders", None) or {}):
            continue
        (p, yaw), path = scene.cylinder_pose(cid), f"/World/L6/Labware/{cid}"
        body, why = P.shifted(room.stage_poses([path])).get(path), f"{cid} -> the room's cylinder"
        if body is None and seat_in_room(room, c["place"], c["position"]) is not None:
            up = f"/World/L6/Storage/{room.unit_of_place(c['place'])}"
            body = seat_in_room(room, c["place"], c["position"]), room.stage_poses([up])[up][1]
            why = f"{cid} -> {room.unit_of_place(c['place'])}:{c['position']}"
        if body is not None:
            out[cid] = P.T.between((p, (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))), body, why)
    return out


def cylinders_out(room) -> list:
    """The room's own bodies of the inventory's cylinders (the build's stand there instead)."""
    have = set(room.stage_children("Labware"))
    return [f"/World/L6/Labware/{c}" for c in ((STATE.get("inv") or {}).get("cylinders") or {}) if c in have]


def end() -> None:
    r = STATE.pop("ice", None)
    if r is not None:
        r[0]._types_at = r[1]
    r = STATE.pop("cyl", None)
    if r is not None:
        r[0]._world_cylinders = r[1]
    for m, a, old in STATE.pop("stations", None) or []:
        setattr(m, a, old)
    r = STATE.pop("resolve", None)
    if r is not None:
        r[0].resolve = r[1]
    STATE["resolve"], STATE["inv"] = None, None
    os.environ.pop(USES, None)


def with_instruments(task: dict, more) -> dict:
    """The task with more instruments in its lab (a copy; the registered task is not touched)."""
    from chemlab.glab import load_config, single

    t = dict(task)
    new = [i for i in more if i not in (t.get("instruments") or [])]
    t["instruments"] = list(t.get("instruments") or []) + new
    lc = t.get("lab_config")
    if lc:
        def lab_config(_lc=lc):
            cfg = _lc()
            have = {e["id"] for e in cfg["instruments"]}
            cfg["instruments"] = list(cfg["instruments"]) + [e for e in single(new, load_config())["instruments"] if e["id"] not in have]
            return cfg
        t["lab_config"] = lab_config
    return t


def lab_spec(spec, world) -> dict:
    """The build's spec (WorldSpec) of the carrier's world made the lab task's: spawn, the start places of 'add', the places used."""
    from . import place as P

    inv = STATE.get("inv") or {}
    out = {}
    add = inv.get("add") or {}
    if inv.get("spawn") == "task":
        keep = set(inv.get("items") or {})
        gone = [c for c in spec.containers if c not in keep]
        for c in gone:
            spec.containers.pop(c)
        spec.spawn = set(spec.containers)
        out["not_spawned"] = len(gone)
    if inv.get("uses") is not None or inv.get("spawn"):
        for cid, a in add.items():
            c = spec.containers.get(cid)
            if c is None:
                continue
            c["location"] = dict(a["location"])
            if cid in world.containers:
                world.containers[cid].location = dict(a["location"])
            if spec.spawn is not None:
                spec.spawn.add(cid)
            if a.get("l6_location"):
                P.STATE.setdefault("l6_location", {})[cid] = dict(a["l6_location"])
            out.setdefault("placed", []).append(cid)
    spec._lab_world = world
    set_uses(spec, world)
    return out


def set_uses(spec, world) -> None:
    """spec.places / place_locs / place_items / slot_places from the lab task's own uses instead of the carrier's recorded gold."""
    uses = (STATE.get("inv") or {}).get("uses")
    if not uses:
        return
    places, items, slots = set(), [], []
    for cid, key, *_ in uses:
        loc = loc_in(world, key)
        if loc is None:
            continue                                     # a place only the room has (its records' spots): room/spots.py
        if "instrument" in loc:
            slots.append((cid, loc["instrument"], loc["slot"]))
        else:
            places.add(loc["place"])
            items.append((cid, loc))
    from matterix_tasks.chemlab_embodied import tube_holder as TH            # 12-22: the build gives a tube's storage place its single-tube holder only at the places its
    for _c, l in items:                                                      # own tasks use; the lab task's other places of the same store get one by the same rule (tubes only)
        if l["place"] in TH.STORAGE_PLACES and str(l.get("position")) not in TH.STORAGE_PLACES[l["place"]]:
            TH.STORAGE_PLACES[l["place"]] += (str(l["position"]),)
    cold_tubes(TH, items)
    from .. import tube_pair as _TP                                          # 12-23: HOST2_TUBE_PAIR=1: a stand pad that takes both tube sizes gets the two holders
    _TP.install(TH)
    spec.places, spec.place_locs = places, [dict(l) for _c, l in items]
    spec.place_items, spec.slot_places = items, slots


def cold_tubes(TH, items) -> None:
    """HOST2_TUBE_FRIDGE=1: a conical tube's place in a fridge gets the build's own single-tube holder (SP Bel-Art 18796-0000, as its places in the
    glassware cabinet have one): its foot is 4 mm wide, on the bare shelf it lies down (lab 4: tube_15ml_3 at fridge_4c:S1-03, the only such place of the ten tasks)."""
    if os.environ.get("HOST2_TUBE_FRIDGE", "0") != "1":
        return
    kinds = {c: str((v or {}).get("type")) for c, v in ((STATE.get("inv") or {}).get("items") or {}).items()}
    for c, l in items:
        place, pos = str(l["place"]), str(l.get("position"))
        if place.startswith("fridge_") and kinds.get(c) in TH.SEAT_FOR and pos not in TH.STORAGE_PLACES.get(place, ()):
            TH.STORAGE_PLACES[place] = TH.STORAGE_PLACES.get(place, ()) + (pos,)

    def plain(fn):
        """the planner names a holder after its place; a scene entry's name takes no hyphen ('s1-03')"""
        if fn is None or getattr(fn, "_plain", False):
            return fn

        def plan(scene, existing):
            from matterix_tasks.chemlab_embodied import holders as H

            out = fn(scene, existing)                    # (the planner keeps this very dict as its cache)
            for k in [k for k in out if "-" in k]:
                n = k.replace("-", "_")
                out[n] = out.pop(k)
                if k in H.LEVEL_SEATS:
                    H.LEVEL_SEATS[n] = H.LEVEL_SEATS.pop(k)
            return out
        plan._plain = True
        return plan
    TH.plan = plain(TH.plan)
    try:
        from matterix_tasks.chemlab_embodied import phys1214_spawn as PS     # it calls the planner it kept, not TH.plan
    except ImportError:
        return
    PS._TH_REAL = plain(getattr(PS, "_TH_REAL", None))


def wrap_add_trace(cls) -> None:
    """The host adds the carrier's recorded trace to the spec after from_world: the lab task's own uses are set again after it."""
    if getattr(cls.add_trace, "_room", False):
        return
    orig = cls.add_trace

    def add_trace(self, doc, _o=orig):
        inv = STATE.get("inv") or {}
        if not inv.get("uses"):
            return _o(self, doc)
        have = set(self.containers)
        r = _o(self, doc)
        if inv.get("spawn") == "task":                   # run-time containers of the carrier's gold are not the lab task's
            for c in [c for c in r.containers if c not in have]:
                r.containers.pop(c)
                r.spawn.discard(c)
        if getattr(self, "_lab_world", None) is not None:
            set_uses(r, self._lab_world)
        return r
    add_trace._room = True
    cls.add_trace = add_trace


def record_target(t, l6, room) -> None:
    """The start target of a container that stands at a place only the room has (a copy of the build shelf's it was spawned from), made true for
    the room: nothing of that shelf hangs over it on an open bench, and its tool verbs use the tool set the inventory puts at its station."""
    inv = STATE.get("inv") or {}
    if inv.get("spawn") != "task":
        return
    st = room.station_of_place((l6 or {}).get("place"))
    if (room.stations.get(st) or {}).get("kind") != "storage":
        t.headroom_m = None
    z = str((inv.get("tools") or {}).get(st) or "").split(":")[0]
    if z:
        t.station = z


def _cylinder_units(A) -> set:
    """Room units whose copy of the build brings its own gas cylinders (the build's gas cabinet)."""
    from matterix_tasks.chemlab_embodied import crosswalk as X

    sc, out = A.get("scene"), set()
    for cid in (getattr(sc, "cylinders", None) or {}):
        u = A["units"].get(X.furniture_id((getattr(sc, "cylinder_place", None) or {}).get(cid, "cylinder_rack")))
        if u is not None:
            out.add(u[0])
    return out


def fixtures_out(A, room, margin_m: float) -> list:
    """With spawn = 'task': the room's own fixtures (regulators) inside a cabinet whose copy brings its own cylinders; the cylinders they sit on
    go as well (keep_stock).  Left in, a regulator stands inside the valve head of the build's cylinder (lab 2: the first physics step never ended)."""
    from .tables import aabb_of

    if (STATE.get("inv") or {}).get("spawn") != "task":
        return []
    names = room.stage_children("Fixtures")
    poses = room.stage_poses([f"/World/L6/Fixtures/{n}" for n in names])
    out = []
    for u in sorted(_cylinder_units(A)):
        it = room.items.get(u)
        if it is not None:
            lo, hi = aabb_of(it["M"], it["bmin"], it["bmax"])
            out += [p for p, q in poses.items() if all(lo[i] - margin_m <= q[0][i] <= hi[i] + margin_m for i in range(3))]
    return out


def keep_stock(A, room, exact, inside, poses) -> list:
    """The room labware to take out of the units the build replaces.  With spawn = 'task' the build brings only the task's containers, so
    the room's own stock inside a storage unit stays (the build's furniture is the same model at the same pose: units_same); only what a
    task container that is no record of the room stands on goes, and everything in a cabinet whose copy brings its own gas cylinders.
    Without it: all of them (the build brings its carrier's stock)."""
    from .tables import aabb_of

    if (STATE.get("inv") or {}).get("spawn") != "task":
        return inside
    boxes, cyl = [], _cylinder_units(A)
    for _k, (unit, path, _T) in A["units"].items():
        it = room.items.get(unit)
        if it is not None and "/Storage/" in path and unit not in cyl:
            boxes.append(aabb_of(it["M"], it["bmin"], it["bmax"]))
    built, sc = A.get("built"), A.get("scene")
    taken = [tuple(built.poses[n]["pos"]) for n in (getattr(sc, "containers", None) or {}).values()
             if n not in exact and (built.poses.get(n) or {}).get("pos") is not None]
    out = []
    for p in inside:
        q = poses[p][0]
        stored = any(all(lo[i] - 0.05 <= q[i] <= hi[i] + 0.05 for i in range(3)) for lo, hi in boxes)
        if not stored or any(abs(q[0] - t[0]) < 0.06 and abs(q[1] - t[1]) < 0.06 and abs(q[2] - t[2]) < 0.12 for t in taken):
            out.append(p)
    return out
