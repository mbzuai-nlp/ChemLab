"""What sits in a part goes with it.  Setting HOST2_PART_RIDERS=1; default 0 = as before.

A door / lid step moves one part of an instrument.  Some parts carry things: the NanoAssemblr's rotating block holds the cartridge (later the syringes
too) and is turned up with them in it: 'Rotate the rotating block upwards so that the underside of the cartridge is visible' (operating instructions
NIN1134 AA, section 6.3.5 step 4 and its photograph; the cartridge 'snaps into place magnetically', 6.3.4).  The lab holds such a thing in its slot on
the moving link (the build's OccupantFollow) and it turns with the block, but the rule for the other containers (rua/isaac/checks.collateral) compares
its place in the room before and after: a block turned up 77 deg by hand was judged KNOCKED (the cartridge 'moved 71 mm, tilted 77 deg', hand trial
12-23 00:50, a record of the project) and the reward listed the cartridge as knocked over.  The right motion was punished.

Here: what the lab holds in a slot on the link that the step's joint moves (or on a link below it) when the step begins is a rider.  While the lab
still holds it in that slot it is left out of that comparison; one that has come out of its slot is compared like every other container, from where it
was when the step began.  The step's facts say so in one line.  Nothing else of the rule changes, and no step without a rider changes.

find(inner, iid, joint) -> {scene name: slot};  begin(inner, ctx, iid, joint) at the step's start;  settle(inner, ctx) before a read-out;
line(inner, ctx) for the facts."""
from __future__ import annotations

import os

ENV = "HOST2_PART_RIDERS"


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def below(iid, joint) -> set:
    """The links the joint moves: its child link and every link jointed to one of them."""
    from matterix_tasks.chemlab_embodied import gestures as G

    joints, _links = G._urdf(iid)
    out = {c for c, j in (joints or {}).items() if j.get("name") == joint}
    more = set(out)
    while more:
        more = {c for c, j in joints.items() if j.get("parent") in out} - out
        out |= more
    return out


def seated(inner) -> dict:
    """{scene name: (instrument, link, slot)} of what the lab holds in a slot on a moving link now."""
    of, out = getattr(inner, "_occ", None), {}
    for n, j in (getattr(of, "joints", None) or {}).items():
        if j and j.get("on"):
            s = of.slots[j["slot"]]
            out[n] = (str(s.get("iid")), str(s.get("link")), str((s.get("slot") or {}).get("name")))
    return out


def find(inner, iid, joint) -> dict:
    links = below(iid, joint)
    return {n: s[2] for n, s in seated(inner).items() if s[0] == iid and s[1] in links} if links else {}


def begin(inner, ctx, iid, joint) -> dict:
    """The step's riders into ctx['riders'] (with their entries of the comparison's baseline), and out of the baseline while they sit."""
    if not on() or not iid or not joint:
        return {}
    r, base = find(inner, iid, joint), ctx.get("collateral")
    if r and isinstance(base, dict):
        ctx["riders"] = {n: {"slot": s, "base": {k: base[k] for k in (n, f"{n}_cap") if k in base}} for n, s in r.items()}
        settle(inner, ctx)
    return r


def settle(inner, ctx) -> list:
    """Before a read-out: a rider still held in its slot is not in the comparison, one that came out of it is (again). -> those that came out."""
    riders, base = ctx.get("riders") or {}, ctx.get("collateral")
    if not riders or not isinstance(base, dict):
        return []
    now, gone = seated(inner), []
    for n, r in riders.items():
        if n in now and now[n][2] == r["slot"]:
            for k in r["base"]:
                base.pop(k, None)
        else:
            base.update(r["base"])
            gone.append(n)
    return gone


def line(inner, ctx) -> str | None:
    riders = (ctx or {}).get("riders") or {}
    if not riders:
        return None
    cid = getattr(getattr(inner, "scene", None), "cid_of", None) or {}
    names = sorted(str(cid.get(n, n)) for n in riders)
    one = len(names) == 1
    return (f"{' and '.join(names)} {'sits' if one else 'sit'} in this part and {'goes' if one else 'go'} with it: while {'it stays' if one else 'they stay'} in "
            f"{'its' if one else 'their'} place on the part {'it is' if one else 'they are'} not counted as moved or knocked over; one that comes out of its place is.")
