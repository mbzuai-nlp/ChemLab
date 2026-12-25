"""HOST2_ALL_NAMES=1: a name that the step itself uses has an answer, and the list of stations is whole.

What was wrong (exam 12-23).  "Pipette 9 mL from parr_4591_vessel ..": locate('parr_4591_vessel') said "nothing in this lab has that name; use the names of the instruction", which is that name.  A
vessel that is a part of an instrument has no scene body of its own name, only a link of the instrument.  The same for the ends of a tube (connect cyl_n2_rb:outlet parr_4591_vessel:gas_in).  And
base(station) with a name that is none listed the first ten of 65 stations and was cut off: five turns of Parr k 133 went into reading the rest.
What it does.  locate() of such a vessel measures its link; of a port, the port point the plug judge reads; of an end that has no body in this scene, says so.  The refused walk's line names every
station.  Facts the lab has, as the cameras see them (a thing no camera sees stays "no camera sees it now").  0 = as before."""
from __future__ import annotations

import os
import re

ENV = "HOST2_ALL_NAMES"
PORT_R_M = 0.006          # the seen patch of a port: about the bore's own size (1/8 in. fitting: bore 6 mm, 15 mm outside)


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def _vessel(s, idx, cid):
    """A container that is a part of an instrument: (the instrument's scene name, the body indices of its links), or None."""
    from rua.host2.room import parts as RP

    try:
        h = RP.holder(s.inner, cid)
    except Exception:  # noqa: BLE001 - no such container, or no scene of the build
        return None
    if h is None or h.iid not in idx.big:
        return None
    links = {str(b).split(":", 1)[-1] for b in getattr(h, "own_boxes", None) or ()}
    return h.iid, [i for i in idx.big[h.iid] if idx.bodies[i].rstrip("/").rsplit("/", 1)[-1] in links]


def _port(s, name):
    """A port of this scene, {"P", "n"}; {"why"} for an end of this step that has no body; None: no port of that name."""
    from rua.isaac import plugin_rua as PR

    plug = getattr(s, "plug", None)
    try:
        ports = list(getattr(plug, "ports", None) or []) or PR.all_ports(s.inner)
    except Exception:  # noqa: BLE001 - a scene without tubes
        ports = []
    if name in ports:
        try:
            P, n = plug.port(name) if plug is not None else PR._PAS().port_pose(s.inner, name)
            return {"P": [float(c) for c in P], "n": [float(c) for c in n]}
        except Exception:  # noqa: BLE001 - its place cannot be read
            return {"why": "it is a tube connection whose place is not measured in this scene"}
    args = [str(a) for a in (s.step or {}).get("args") or []] + list(getattr(plug, "args", None) or [])
    if ":" in name and name in args:
        return {"why": "this end has no body in this scene: there is nothing to see and nothing to join there"}
    return None


def target(s, idx, name, part, owner, again):
    """What names.one() found no name for: a target as names.one gives it, or None.  again(name) asks names.one for another name."""
    from .names import _o0

    v = _vessel(s, idx, owner)
    if v is not None:
        iid, ids = v
        if part:                                                         # "lid of parr_4591_vessel": the instrument's
            return again(f"{part} of {iid}")
        return {"name": owner, "kind": f"vessel, a part of {iid}", "bodies": ids, "axis": [0.0, 0.0, 1.0]} if ids else None
    p = _port(s, owner) if not part else None
    if p is None:
        return None
    if p.get("why"):
        return {"name": owner, "why": p["why"]}
    return {"name": owner, "kind": "port (where a seated nut's front face sits)", "out": p["n"], "disc": {"c": [a + float(b) for a, b in zip(p["P"], _o0(s))], "n": p["n"], "r": PORT_R_M}}


def stations(message) -> str:
    """The body's refusal of a walk to a name that is no station ("no station 'x' (stations: ['a', 'b', ..])"), with every station and without the list's own marks."""
    head, _, rest = str(message).partition(" (stations: ")
    k = re.findall(r"'([^']+)'", rest)
    return f"{head[:80]}; the {len(k)} stations: {', '.join(k)}" if k else str(message)[:260]
