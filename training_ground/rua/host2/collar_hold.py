"""A tight collar holds its sample tube in the analysis port (12-23; "a tight collar holds the cell, a loose one lets it
go: that is what a collar is for").  Setting HOST2_AUTOSORB_HOLD=1 (default 0 = as before); it needs the collars themselves (HOST2_AUTOSORB_COLLAR, any
value: rua/host2/collar.py, whose note "the hold of the tube does not ask where the collar stands" this closes).

Before: the lab holds a tube that hangs at a port by a fixed joint (the build's occupant_follow: "the seat that holds it in the real instrument") and takes
that joint off the moment a hand counts as holding the tube - also under a collar that reads 0 = tight.  With hands that are solid bodies a tube therefore
came loose at the first touch of two fingers, before the grip had settled, and fell into the Dewar; a person's tube cannot do that: the O-ring under the
screwed-on sleeve clamps the stem (SOP 2.6 / 3.2.2.2: the sleeve is screwed tight by hand, and unscrewed before the tube is taken out).

Here, only for the tubes at the three analysis ports of the gas sorption analyser:
  * while the port's collar reads less than FREE_TURNS the port keeps the tube, a hand on it or not: fingers can close on a tube that does not move;
  * from FREE_TURNS on it is as before: the tube stays up while no hand holds it (the O-ring's friction, the build's own assumption) and comes away with
    the hand that holds it;
  * a tube a hand holds in a port's seat (the build's own seat test) while the collar is screwed down past FREE_TURNS is clamped from then on.
FREE_TURNS is an ESTIMATE: an O-ring of 2.5 mm cord is squeezed by about a fifth (0.5 mm), the collar's thread of 1.5 mm a turn (collar.py's estimate)
gives that back after a third of a turn; half a turn is taken.  The judged readings stay on their sides of it: tight (0) holds, unscrewed (one turn) frees.
NOT modelled: a collar screwed tight on an EMPTY port does not keep a stem from going in (the build seats a tube there once the hand lets go, as before);
the pull that breaks the clamp (the build's own: a tube found 30 mm from its joint is let go).

No judge, tolerance, amount or text of a step changes except the collar's own facts line (collar.facts, one sentence).  One wrap around the build's rule
'a hand holds it' (OccupantFollow._held), made once per process when the instrument is spawned, as glass_repairs.clip_release does."""
from __future__ import annotations

import math
import os

from rua.host2 import collar as CL

ENV = "HOST2_AUTOSORB_HOLD"
FREE_TURNS = 0.5
FREE_RAD = 2 * math.pi * FREE_TURNS
_IDX: dict = {}


def on() -> bool:
    return os.environ.get(ENV, "0") == "1" and CL.on()


def clamps(angle_rad) -> bool:
    """Does a collar at this reading clamp a stem that is in its port?"""
    return float(angle_rad) < FREE_RAD


def port_of(slot_name) -> int | None:
    """The port (0, 1, 2) of one of the analyser's slot names ('analysis0' .. the build's hang slot, 'tube_1' .. the lab's place); None for any other."""
    s = str(slot_name or "")
    if s in CL.SLOTS:
        return CL.SLOTS[s]
    for n in CL.NUTS:
        if s in (f"analysis{n}", f"slot_analysis{n}"):
            return n
    return None


def _port(s) -> int | None:
    return port_of((s.get("slot") or {}).get("name")) if s.get("iid") == CL.IID else None


def _angle(follow, s, n) -> float:
    """The reading of collar n now (rad), from the instrument's own joint."""
    from matterix_tasks.chemlab_embodied import occupant_follow as OF

    art = s["art"]
    key = (id(art), n)
    if key not in _IDX:
        _IDX[key] = list(art.joint_names).index(CL.joint(n))
    return float(OF._t(art.data.joint_pos)[follow.e, _IDX[key]])


def keeps(follow, name, angle=None) -> bool:
    """Does a port keep the tube `name`, which a hand holds?  (`angle`: how a collar's reading is taken; the tests pass their own.)"""
    angle = angle or _angle
    j = (follow.joints or {}).get(name)
    if j and j.get("on"):                                   # it hangs at a place: kept when that place is a port whose collar clamps
        s = follow.slots[j["slot"]]
        n = _port(s)
        return n is not None and clamps(angle(follow, s, n))
    for s in follow.slots:                                  # in the hand: clamped when it is in the seat of a free port whose collar has been screwed down
        n = _port(s)
        if n is None or s.get("occupant") is not None or not clamps(angle(follow, s, n)):
            continue
        if name not in follow.__dict__.setdefault("_collar_seen_free", {}).get(n, ()):
            continue                                        # (it was not in this seat while the collar was still free: no stem under a tight collar)
        if follow._seat(s, name, False)[0]:
            follow._was_held.discard(name)                  # the joint where the tube is: the hand brought it, no pose is written
            return True
    return False


def _note(follow, name, angle=None) -> None:
    """Remember a held tube that is in a port's seat while that port's collar is free (so that screwing the collar down can clamp it)."""
    angle = angle or _angle
    seen = follow.__dict__.setdefault("_collar_seen_free", {})
    for s in follow.slots:
        n = _port(s)
        if n is None or s.get("occupant") is not None:
            continue
        if not clamps(angle(follow, s, n)) and follow._seat(s, name, False)[0]:
            seen.setdefault(n, set()).add(name)
        elif not clamps(angle(follow, s, n)):
            seen.get(n, set()).discard(name)


def wrap(C) -> bool:
    """`keeps` put before the holder's rule 'a hand holds it' (C._held), once."""
    if getattr(C._held, "_collar_hold", False):
        return False
    orig = C._held

    def _held(self, name, _o=orig):
        h = bool(_o(self, name))
        if not h or not on() or not self.__dict__.get("_collar_ports", True):
            return h
        try:
            if "_collar_ports" not in self.__dict__:
                self._collar_ports = any(_port(s) is not None for s in self.slots)
                if not self._collar_ports:
                    return h
            if keeps(self, name):
                return False
            if not ((self.joints or {}).get(name) or {}).get("on"):
                _note(self, name)
            return h
        except Exception as exc:  # noqa: BLE001 - the build's answer stands
            if not self.__dict__.get("_collar_hold_said"):
                self._collar_hold_said = True
                print(f"[host2] collar hold: no answer for {name} ({type(exc).__name__}: {str(exc)[:160]}); the build's rule stands", flush=True)
            return h

    _held._collar_hold = True
    C._held = _held
    return True


def install() -> bool:
    if not on():
        return False
    from matterix_tasks.chemlab_embodied import occupant_follow as OF

    new = wrap(OF.OccupantFollow)
    if new:
        print(f"[host2] collar hold on: a collar of {CL.IID} under {FREE_TURNS:g} turn ({FREE_RAD:.4f} rad) keeps its tube in the port, a hand on it or not", flush=True)
    return new


def facts_line() -> str:
    return (f" While it reads less than {FREE_RAD:.4f} rad (half a turn) it clamps the tube that is in its port: the tube does not come out; from there on the tube "
            f"is free and comes away with the hand that holds it.") if on() else ""
