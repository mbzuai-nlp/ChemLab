"""HOST2_SEAT_LIFT=1, default 0: a thing that a hand is lifting out of a holding seat is not written back onto the seat while that hand still touches it.

The lab's slot rule (SlotAttach.step) lets a seated thing go when a hand grips it (thumb and one more finger, 0.3 N each).  At every later step at which the grip does not read,
the seat takes the thing back at once if it is still less than 5 mm beside and 10 mm above its place, tilted less than 10 deg and slower than 0.3 m/s: its pose is written, upright,
speed zero.  No force does this and no hand can hold against it.  In run3's logs the rule did so up to 21 times in one pick at the reaction block (vial leaning 4 deg in the
fingers, written upright, gripped, leaning again), and it undid raises of up to 5.9 mm.
What a person sees: a vial that slips a little in the fingers leans in its hole; it does not jump upright.

With the switch: from the step on at which a hand takes a thing off its seat, the seat waits until no finger has touched the thing for REST_STEPS steps of the rule (the number of
steps the rule itself asks for at rest on an open surface).  Then the lab's own rule decides, unchanged.  Once the thing has left the seat's reach this ends: setting it down,
there or elsewhere, is as before.  Nothing is held, moved or judged here."""
import os

REST_STEPS = 3
MARGIN_M = 0.02                          # the rule looks for a thing up to capture_m + 0.02 m along the seat's axis (attachments.SlotAttach.step)
STATS = dict(taken_off=0, waited_steps=0, let_go=0, left=0)


def on() -> bool:
    return os.environ.get("HOST2_SEAT_LIFT", "0") == "1"


def finger_touch(body, sides, name) -> bool:
    """does a finger (or another sensed part of the hand) press on the thing?  Read finger by finger: thumb and index press against each other and their sum is near zero."""
    for s in sides:
        try:
            if max(body._finger_on(s, name).values(), default=0.0) >= _least(body) or name in body.touching(s):
                return True
        except (AttributeError, ValueError, KeyError):
            continue
    return False


def _least(body) -> float:
    import sys

    return float(getattr(getattr(sys.modules.get(type(body).__module__), "S", None), "HOLD_FINGER_N", 0.3))


class SeatLift:
    """one a slot rule and session; called with the rule's held flags of this step (after the hands' grips are in), gives them back with 'held' set where the seat has to wait"""

    def __init__(self, sa, names, env, touch):
        self.sa, self.names, self.e, self.touch = sa, names, env, touch
        self.off = {}                                    # index of the thing -> [slot, where it was, steps without a finger]

    def _at(self, i):
        p = self.sa._objects[i].data.root_link_pos_w
        p = p.torch if hasattr(p, "torch") else p
        return [float(x) for x in p[self.e, :3]]

    def __call__(self, h, grips):
        sa, e = self.sa, self.e
        if not self.off and not grips:
            return h
        att = sa.attached[e].tolist()
        for i, n in enumerate(self.names):
            if i < len(att) and att[i] >= 0 and n in grips and sa._holds[att[i]] and i not in self.off:
                self.off[i] = [att[i], self._at(i), 0]
                STATS["taken_off"] += 1
        for i in list(self.off):
            k, at, quiet = self.off[i]
            if att[i] >= 0:                              # seated: just being let go, or locked by the instrument, or given to a seat by a write
                if self.names[i] not in grips:
                    del self.off[i]
                continue
            d = sum((a - b) ** 2 for a, b in zip(self._at(i), at)) ** 0.5
            if d > float(sa._capture[k]) + MARGIN_M:
                del self.off[i]
                STATS["left"] += 1
                continue
            if self.names[i] in grips or self.touch(self.names[i]):
                quiet = 0
            else:
                quiet += 1
            if quiet >= REST_STEPS:
                del self.off[i]
                STATS["let_go"] += 1
                continue
            self.off[i][2] = quiet
            if not bool(h[e, i]):
                h = h.clone()
                h[e, i] = True
                STATS["waited_steps"] += 1
        return h


def hook(session, sa, names, env):
    """the thing session._bridge_slots calls behind the grips, or None (switch off, or a rule without a holding seat)"""
    if not on() or not any(getattr(sa, "_holds", None) or []):
        return None
    return SeatLift(sa, names, env, lambda n: finger_touch(session.bs, session.ad.hands(session.bs), n))
