"""One spot of the lab has one name for a vessel.  HOST2_ONE_PLACE = how near two names' spots must be, in mm (1: the form of the training of 12-23; 13); default 0 = nothing is changed.

place.apply puts the start place of a container of the lab task, which has the task's own name, at the pose where the room's body stands (start_targets).  The build's slot table may know that spot
under another name: lab 5's methanol bottle stands at flammables_cabinet:S3-03 = (13.5125, 13.656, 1.398), which is the table's S2-03, 0.007 mm beside it; the table's own S3-03 is the shelf
below.  where() takes the nearer of the two, so a bottle set down right was "at S2-03", MISPLACED, whenever it stood a hair in front of the middle (run2: 5 of 13 right placements).
With it the two names change places for this vessel: the spot is called as the task calls it, and the other name means the spot that the task's name had in the table.  So each name is one spot and
each spot has one name again, whichever of them is asked for.  (Lab 1: dodecane_100ml at flammables_cabinet:S3-04, S3-02 9.0 mm beside it; lab 3: bet_ref_alumina at standards_cabinet:S1-02,
S3-02 12.9 mm beside it.)  Only positions of the same piece of furniture, only that near; no tolerance, target of the task or judge changes."""
from __future__ import annotations

import copy
import math
import os

ENV = "HOST2_ONE_PLACE"         # 13 = half of the tightest slot pitch of all furniture (vial rack 26.4 mm)


def same_m() -> float:
    try:
        return max(0.0, float(os.environ.get(ENV) or 0.0)) * 1e-3
    except ValueError:
        return 0.0


def on() -> bool:
    return same_m() > 0.0


def positions(place) -> list:
    """The slot names of a piece of furniture in the build's storage index; [] for a pad, a rack or a place that only the room has."""
    from matterix_tasks.chemlab_embodied import crosswalk as X

    f = (getattr(X, "PLACE_FURNITURE", None) or {}).get(place)
    return [s["name"] for s in (X.storage_index().get(f[0]) or {}).get("slots", [])] if f else []


def one_name(scene, cid, names) -> list:
    """cid's start place t (named by the task) and another name u of the same furniture for the same spot: u gets the spot that t's name has in the build's table.  -> the names changed"""
    t, cache = (getattr(scene, "start_targets", None) or {}).get(cid), getattr(scene, "_target_cache", None)
    loc = getattr(t, "world_loc", None) or {}
    if t is None or not isinstance(cache, dict) or not loc.get("place") or loc.get("position") is None or loc.get("on"):
        return []
    done, k0, before = [], f"{loc['place']}:{loc['position']}|{cid}", set(cache)
    for pos in names:
        if str(pos) == str(loc["position"]):
            continue
        u = scene.target({"place": loc["place"], "position": pos}, cid)
        if u is None or getattr(u, "rest_w", None) is None or math.dist(u.rest_w, t.rest_w) >= same_m():
            continue
        kept = cache.pop(k0, None)
        try:
            own = scene.target({"place": loc["place"], "position": loc["position"]}, cid)      # where the table itself has the task's name
        finally:
            if kept is None:
                cache.pop(k0, None)
            else:
                cache[k0] = kept
        if own is None or math.dist(own.rest_w, t.rest_w) < same_m():
            continue
        v = copy.copy(own)
        v.key, v.world_loc = u.key, dict(u.world_loc)
        cache[f"{loc['place']}:{pos}|{cid}"] = v
        done.append(u.key)
    for k in [k for k in cache if k not in before and getattr(cache[k], "key", None) not in done]:
        cache.pop(k)                         # only looked at: made again when somebody asks
    return done


MOVED = "HOST2_ONE_PLACE_MOVED"  # the same for a place that the inventory moved (slot_shift), in mm; default 0 = nothing is changed


def moved_m() -> float:
    try:
        return max(0.0, float(os.environ.get(MOVED) or 0.0)) * 1e-3
    except ValueError:
        return 0.0


def moved_names(scene, inv, positions_=positions) -> dict:
    """HOST2_ONE_PLACE_MOVED: a place that the inventory's slot_shift put onto another name's spot (lab 4: fridge_4c:S1-03, the batch's place, moved from the lowest shelf up to
    S3-04; no vessel starts there, so one_name() never sees it).  Both names then lie equally near to a tube that stands right (0.012 mm each), and where() said S3-04 in 4 of
    11 whole answers (an earlier check's count): "not done", the tube back into the hand, 0.913.  With it the other name means the bare spot that the moved name had in the build's table, for every vessel that the
    lab task sets down there or takes from there.  A name that the task itself uses keeps its spot.  -> {vessel: [names that changed places]}"""
    near, inv, out = moved_m(), inv or {}, {}
    cache = getattr(scene, "_target_cache", None)
    if near <= 0.0 or not isinstance(cache, dict):
        return out
    uses = [u for u in (inv.get("uses") or []) if isinstance(u, (list, tuple)) and len(u) >= 2]
    asked = {str(u[1]) for u in uses} | {f"{(i.get('location') or {}).get('place')}:{(i.get('location') or {}).get('position')}"
                                             for i in (inv.get("items") or {}).values() if isinstance(i, dict)}
    for key, d in (inv.get("slot_shift") or {}).items():
        place, _, pos = key.partition(":")
        for cid in dict.fromkeys(str(u[0]) for u in uses if str(u[1]) == key):
            t = scene.target({"place": place, "position": pos}, cid)
            if t is None or getattr(t, "rest_w", None) is None:
                continue
            for q in positions_(place):
                name, before = f"{place}:{q}", set(cache)
                if str(q) == pos or name in asked:
                    continue
                u = scene.target({"place": place, "position": q}, cid)
                if u is None or getattr(u, "rest_w", None) is None or math.dist(u.rest_w, t.rest_w) >= near:
                    for k in [k for k in cache if k not in before]:
                        cache.pop(k)             # only looked at: made again when somebody asks
                    continue
                v = copy.copy(u)
                v.rest_w = tuple(float(a) - float(b) for a, b in zip(u.rest_w, d))
                cache[f"{name}|{cid}"] = v
                out.setdefault(cid, []).append(name)
    return out


def apply(scene) -> dict:
    """place.apply, once the targets are the room's -> {vessel: [names that changed places with its start place's]}"""
    out = {}
    if moved_m() > 0.0:
        from . import carrier as _Cr

        out = moved_names(scene, _Cr.STATE.get("inv"))
        print(f"[host2 room] one place, one name (moved places): {out}", flush=True)
    if not on():
        return out
    for cid, t in list((getattr(scene, "start_targets", None) or {}).items()):
        loc = getattr(t, "world_loc", None) or {}
        d = one_name(scene, cid, positions(loc.get("place")))
        if d:
            out[cid] = out.get(cid, []) + d
    print(f"[host2 room] one place, one name: {out}", flush=True)
    return out
