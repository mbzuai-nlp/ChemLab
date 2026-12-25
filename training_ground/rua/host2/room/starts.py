"""12-22: small changes of where a lab task's things start (off unless a seed is set).

Inventory field 'start_choices' = [[place, place, ...], ...]: groups of places ('place:position') at ONE station, any of which may hold the task's own glassware that starts there
(the pieces the inventory's text_world_start puts there).  A seed deals the pieces of a group anew among its places.  The gold and the commands name the pieces, never these places,
so nothing else of the task changes.  'start_swaps' (read with HOST2_VARY=2 only) = groups of wells or pads of the same kind that hold equal pieces, to which the gold never brings a piece
back (a piece brought back to the place it has in the room file would find another in it: the ICP's tubes, the NMR tubes).  Host and driver must use the same seed: the open request's 'start_seed' (host) and labtask/run.py (driver) call set_start_seed."""
from __future__ import annotations

import copy
import random

SEEDS = {}                       # {task id: seed}


def set_start_seed(task_id, seed=None):
    """seed None: the inventory as it is written."""
    SEEDS.pop(str(task_id), None)
    if seed is not None:
        SEEDS[str(task_id)] = int(seed)


def _key(loc):
    return f"{loc.get('place')}:{loc.get('position')}" if loc and loc.get("place") else None


def vary(inv: dict, seed) -> dict:
    """A copy of the inventory with its groups dealt anew; the same seed gives the same places.  Every field that names a start place follows."""
    from . import vary as VY

    inv, rnd = copy.deepcopy(inv), random.Random(int(seed))
    starts = inv.get("text_world_start") or {}
    swaps = (inv.get("start_swaps") or []) if VY.level() >= 2 else []         # HOST2_VARY=2: which of several equal pieces stands in which of their wells
    for g in swaps:
        starts.update({c: dict(e["location"]) for c, e in inv["items"].items() if _key((e or {}).get("location")) in g and c not in starts})
        inv["text_world_start"] = starts
    for group in list(inv.get("start_choices") or []) + list(swaps):
        who = sorted(c for c, l in starts.items() if _key(l) in group)
        for c, k in zip(who, rnd.sample(list(group), len(who))):
            old, new = _key(starts[c]), dict(zip(("place", "position"), k.split(":", 1)))
            starts[c] = dict(new)
            inv["items"][c]["location"] = dict(new)
            e = (inv.get("add") or {}).get(c)
            for f in ("location", "l6_location") if e else ():
                if _key(e.get(f)) == old:
                    e[f] = dict(new)
            for u in inv.get("uses") or []:
                if u[0] == c and u[1] == old:
                    u[1] = k
                    break                                        # the start row; a later put-down at the same place stays
        named = {u[1] for u in inv.get("uses") or []}
        if named and group not in swaps:                         # the pads a scene fits are the ones its uses name
            inv["pads"] = [p for p in dict.fromkeys(list(inv.get("pads") or []) + sorted(named & set(group))) if p in named or p not in group]
            inv["pads"] = [p for p in inv["pads"] if p.split(":")[0].endswith("_pad")]
    inv["start_seed"] = int(seed)
    return inv

