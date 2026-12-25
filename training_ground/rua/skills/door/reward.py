"""door / lid / sash: how far the joint has come from its start value to the asked one, and before it moves what has been reached on the way there
(the shape shared by all classes: rua/skills/_reward.py).  All of it is measured on the part, for any hand and any way of doing it:

  way    0 .. 0.17   the nearest hand's way to a face of the part a push on which takes it toward the asked value, on the side one can push from
                     (swing.py: the back of a grip bar, the inner side of a leaf that stands ajar, the outer side when it is to be shut, under a ledge ..).
                     In front of a shut leaf that is the way round to such a face, not the leaf itself.  A door its latch holds: the button that frees it.
  room   0 .. 0.05   the share of the part's way that the robot's body leaves free, gained since the start (nothing to gain: it goes to `way`)
  at it  0 .. 0.08   a finger is in front of such a face, close to it (or the hand already drives the part)
  push   0 .. 0.10   what the hands' contacts do toward the asked value over what the joint's friction takes; pressing the other way is worth nothing
  moved  0.40 .. 0.90 the joint's own way, from its first per mille on, kept whatever the hand does next; + 0 .. 0.05 for the four above while it is not there yet

Setting RUA_DOOR_PHI=1222a gives the shape of 12-22 morning (_reward.joint_phi: hand at the grip 0.25, any touch of the part 0.35)."""
from __future__ import annotations

import os

from rua.skills import _reward as RW
from rua.skills.door import swing as SW

WAY, ROOM, AT, PUSH = 0.17, 0.05, 0.08, 0.10
HANDS = WAY + ROOM + AT + PUSH                # 0.40: all that can be reached before the part moves
TO, AFTER = 0.90, 0.05
FIRST = 0.005                                 # share of the joint's way after which it has moved (0.4 deg of a cabinet door, 2 mm of a sash): friction keeps it there
PAD_M, NEAR_M = 0.01, 0.04                    # a fingertip this far from a face lies on it (its own half thickness) .. is no longer at it
FREE_NM, FREE_N = 0.5, 1.0                    # a part with less friction than this: this much push is all it takes


def part_of(inner, ctx, r):
    """The moving part's geometry, read once per verb; None when the asset gives none."""
    m = ctx["mem"]
    if "swing" not in m:
        try:
            m["swing"] = SW.load(inner, r.get("instrument"), r.get("joint"), ctx.get("lookups") or RW.contextlib.nullcontext)
        except Exception:  # noqa: BLE001 - no description of the part: the plain distance to its grip is used
            m["swing"] = None
    return m["swing"]


def latched(inner, ctx, r):
    """The button that frees the door while its latch holds it (latch.py): ({c, n, ..} of its face, share 0..1 of the way that frees it), else None."""
    lt = getattr(ctx.get("body"), "door_latch", None)
    if lt is None or getattr(lt, "state", None) != "latched" or abs(float(r.get("goal") or 0.0)) < 1e-6:
        return None
    from rua.host2.vision import names as N
    from rua.skills.door import latch as L

    m = ctx["mem"]
    if "latch_face" not in m:
        f = N.key_faces(ctx["body"], r["instrument"])[lt.row["button"][:-6]]
        m["latch_face"] = {"c": f["c"], "n": f["n"], "ax": RW.np.array([f["u"], f["v"]]), "h": RW.np.array([f["hu"], f["hv"]]), "edges": [(f["c"], f["c"])],
                           "room": 1.0, "box": -1}
    q = L._t(lt.art.data.joint_pos)[0]
    return m["latch_face"], RW.clip((float(q[lt.b]) - lt.lo) / max(1e-9, (lt.hi - lt.lo) * L.BUTTON_DOWN))


def hands_part(inner, ctx, r, part, v, goal) -> tuple:
    """(0 .. HANDS, terms): what has been reached before the part moves."""
    sign = 1.0 if goal >= v else -1.0
    lt = latched(inner, ctx, r)
    fs = [lt[0]] if lt else SW.faces(part, v, sign)
    root, links = RW.part_links(inner, ctx, r["instrument"], r["joint"])
    mine = [c for c in ctx["touches"]() if SW.on_part(c.get("prim"), root, links)]
    e, f = SW.pushes(part, mine, sign)
    push = lt[1] if lt else RW.clip(e / max(part.friction, FREE_N if part.slide else FREE_NM))
    hits = ctx["body_hits"] if "body_hits" in ctx else SW.body_hits(ctx["body"]) if ctx.get("body") is not None else None
    room, _at, met = SW.free_way(part, v, goal, hits)
    room0 = RW.start(ctx, "room0", 1.0 if room is None else room)
    w_room = ROOM * (1.0 - room0)
    got = w_room * RW.clip(((1.0 if room is None else room) - room0) / max(1e-6, 1.0 - room0)) if w_room > 1e-6 else 0.0
    if fs:
        near, d = RW.reach(ctx, "latch" if lt else "side", lambda h: max(0.0, SW.nearest([h.p, *h.tips.values()], fs)[0] - PAD_M))
        at = max([RW.clip((NEAR_M - dd) / (NEAR_M - PAD_M)) for h in ctx["hands"] for dd, front in [SW.nearest([h.p, *h.tips.values()], fs)] if front] or [0.0])
    else:                                      # nothing on it can be pushed that way yet: the way to its grip or free edge
        b = RW.grip_box(inner, ctx, r["instrument"], r["joint"], v)
        near, d = RW.reach(ctx, "grip", (lambda h: RW.box_dist(h.p, *b)) if b is not None else (lambda h: None))
        at = 0.0
    at = max(at, push)
    return ((WAY + ROOM - w_room) * near + got + AT * at + PUSH * push,
            dict(hand_m=d, touch_n=f, at_it=at, push=push, room=room, latched=int(bool(lt)), met_body=int(met is not None)))


@RW.judged("door")
def phi(inner, ctx, r):
    v, v0, goal = r.get("value"), r.get("start"), r.get("goal")
    if v is None or goal is None:
        return RW.missing()
    part = part_of(inner, ctx, r) if os.environ.get("RUA_DOOR_PHI", "") != "1222a" else None
    if part is None:
        return RW.joint_phi(inner, ctx, r)
    hand, terms = hands_part(inner, ctx, r, part, float(v), float(goal))
    v0 = RW.start(ctx, "v0", v if v0 is None else v0)
    frac = 1.0 - abs(v - goal) / max(abs(goal - v0), RW.SPAN_MIN)
    if r.get("at_least") and (v - goal) * goal > 0.0:          # (HOST2_DOOR_WIDER, the judge's key): asked open and open wider counts, so nothing is lost by it
        frac = 1.0
    if r.get("began_open"):                     # 12-22: asked open and open when the step began: moving it back is no gain, only the judge's end is
        p = hand
    elif frac > 0.0:
        on = min(1.0, frac / FIRST)
        p = hand + (HANDS + (TO - HANDS) * RW.clip(frac) + AFTER * hand / HANDS - hand) * on
    else:
        p = hand * RW.clip(1.0 + frac)
    stage = "move" if frac > FIRST else "push" if terms["push"] > 0.0 else "at_it" if terms["at_it"] > 0.0 else "reach"
    return RW.out(p, stage, value=v, goal=goal, travel=frac, **{k: x for k, x in terms.items() if x is not None})
