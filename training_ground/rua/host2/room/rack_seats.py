"""12-23: places of a room's pad that are holes of a rack the build already has (inventory field rack_seats, only in a room variant that names it; without one nothing here runs).

    "rack_seats": {"characterization_pad": {"holder": "char_asorb_cell", "with": "P2", "seats": {"P4": "A9", "P5": "D5"}}}

The build ties one place of the pad to one hole of the rack (lab 3: characterization_pad:P2 = hole A5 of the cells' rack); the variant names further holes of the same rack.  An item that starts or is set down
there gets the build's own seat target (rest, turn, approach, tolerance) like the one the build has; the rack stands where it stood.  Asked at every scene: the task open now decides, not the process."""
import json
import os
from pathlib import Path

STATE = {"done": None}


def _files() -> list:
    d = Path(__file__).resolve().parent / "inventories"
    return [d / f"{t.strip()}.{v.strip()}.json" for t, _, v in (r.partition("=") for r in (os.environ.get("HOST2_ROOM_INVENTORY") or "").split(",")) if t.strip() and v.strip()]


def on() -> bool:
    """True when a room variant named in HOST2_ROOM_INVENTORY has the field."""
    for f in _files():
        try:
            if json.loads(f.read_text()).get("rack_seats"):
                return True
        except (OSError, ValueError):
            pass
    return False


def of_task() -> dict:
    from . import carrier as C

    return dict((C.STATE.get("inv") or {}).get("rack_seats") or {})


def same_move(A: dict) -> None:
    """The further holes go into the room with their rack.  The room moves the places of a pad one by one (175 mm apart, the build has 170 and 160): P4 went 15 mm forward and 5 mm left of the rack, which goes
    with P2: a tube set down at the named P4 stood between two holes, leaning 2.5 to 4 deg, the one at P5 beside the rack.  A: place.py's anchors; the row's field "with" names the place the rack goes with."""
    for place, row in of_task().items():
        T0, own = (A.get("pad_T") or {}).get(f"{place}:{row['with']}"), A.setdefault("pad_T", {})
        for pos in row["seats"]:
            if T0 is not None:
                own[f"{place}:{pos}"] = T0
            else:
                own.pop(f"{place}:{pos}", None)


def add_seats(plan: dict, rows: dict) -> dict:
    """The build's holder plan with the room's further holes; a hole that is taken by another place of the pad, or a place that has a hole already, is refused by name."""
    for place, row in (rows or {}).items():
        h = (plan or {}).get(row["holder"])
        if h is None or h.get("place") != place:
            continue
        seats = dict(h["seats"])
        for pos, seat in row["seats"].items():
            if seats.get(pos, seat) != seat or any(s == seat and p != pos for p, s in seats.items()):
                raise ValueError(f"rack_seats: {place}:{pos} -> hole {seat} of {row['holder']}: taken ({seats})")
            seats[pos] = seat
        h["seats"] = seats
    return plan


def install() -> dict:
    """Once per process, before a scene is planned."""
    if STATE["done"] is None:
        from matterix_tasks.chemlab_embodied import holders as H

        M = H.HolderSceneMixin
        f0 = M._holder_plan

        def _holder_plan(self, _f=f0):
            out = _f(self)
            rows = of_task()
            return add_seats(out, rows) if rows and out else out

        for k, w in vars(f0).items():
            setattr(_holder_plan, k, w)
        M._holder_plan = _holder_plan
        STATE["done"] = {"files": [f.name for f in _files()]}
    return STATE["done"]
