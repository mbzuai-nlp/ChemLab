"""HOST2_SHAPE_KEEPS_PLACE=1: hand(h, shape) keeps the place the hand was sent to.

What was wrong (1063 picks of the trained model).  Every shape closes at another point of the hand: tip 28 mm further out and 27 mm to the side of the open hand's.  In 745 of the 1063 the
first closing was in another shape than the hand had come in: two digits met the thing in 91 of 311 (same shape: 157 of 190, the move having arrived), and the lift after it, an xyz of the NEW shape
by then, swung the shut hand 45 mm sideways through the vial.  The fingers going into the new shape beside the thing threw it over 98 times more; and a move that stopped short because the 177 mm
wide open hand had no room at the thing was followed by a closing where it had stopped.  A person who wants two fingertips on a vial does not close them beside it: hand and arm are one motion.
What it does.  For an empty hand and the shapes that close (SHAPES): the place is the xyz its last move was sent to, while it still stands where that move ended (else where its grip point is).
When the shape asked for closes elsewhere, or the move had stopped short of the place: does the hand have room there in that shape, open (HandBody.openings, the check of move() itself)?  No: as
before.  Yes: near a thing it goes back along its fingers (the side on which the open hand is open), the fingers take the shape, move()'s own planner brings its grip point to the place, and it closes
or opens as asked.  One call, one outcome ("kept": what was done).  0 = as before."""
from __future__ import annotations

import math
import os

from . import no_room_why as NR

ENV = "HOST2_SHAPE_KEEPS_PLACE"
LEAVING = "then moves"          # the note of a hand action that opens the hand for the move after it (move(.., shape=..), the HOST2_MOVE_OPEN): the place it leaves is not kept
SHAPES = ("power", "pinch", "tip", "nip", "tripod")
SAME_M = 0.004                 # a move ends "reached" within this
STOOD_M = 0.005                # the hand has not been moved since (by the other arm's torso, by a push)
FAR_M = 0.12                   # a move that stopped further than this from its goal did not nearly get there: another way in, not another shape
SHORT_M = 0.015                # back at the place less well than this: not closed there
BACK_M, BACK_MIN_M = 0.10, 0.03           # the open fingers reach 92 mm past the grip point: this far back they are clear of what stood at it
UP_M = 0.04
# 12-23 (found by an earlier check): HOST2_BACK_ROOM=1 (default 0): how far back, where something else stands behind.  At the analysis pads a vial stands 180 mm on the robot's side of the asked one: 106 mm back the thumb of the still
# open hand hangs 2 mm from it by the robot's model; run4 knocked it over in 4 calls.  Less is far enough for a thin thing: (wide up to (m), by how much less (m)), least room in the model 10 mm
ROOM_BEHIND_M, LESS_BACK = 0.010, ((0.020, (0.0, 0.02, 0.04)), (0.035, (0.0, 0.02)), (9.0, (0.0,)))
NEAR_M = 0.10                  # something within this of the grip point: the fingers do not change their shape there
SPEED = {"back": 0.25, "to": 0.15}
TRIED_MM = {"pinch": (40, 55, 75, 100, 126), "power": (60, 90, 120, 150, 177), "tip": (20, 30, 40, 50), "nip": (20, 28, 37, 46)}


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


WORDS = ("hand() keeps the place all the same: when the shape asked for closes elsewhere than the hand's last one, the arm draws the empty hand back along its fingers, the fingers take the shape, "
         "and the arm brings the new shape's grip point to where the hand had been sent; then it closes or opens as asked.")


def words(text: str, old: str) -> str:
    """A body's short manual with the sentence that holds in the place of `old`."""
    return text.replace(old, WORDS) if on() else text


def _hand(sess, h) -> dict:
    return (sess.ad.observe(sess.bs).get("hands") or {}).get(h) or {}


def _offs(sess, h) -> dict:
    """{shape: its grip point from the point the body's move places, in this hand's frame}: the very points the model's positions are of."""
    from rua.skills import _facts as AF
    C = AF.closing(sess)
    return {s: C.of_hand(p, h) for s, p in (AF.shape_points(sess) or {}).items()} if C is not None else {}


def _off(offs, h, v) -> list | None:
    """The grip point of the shape this hand has now; of joints set one by one ('custom'): where its pads are now, as the state says it."""
    from . import hand_words as HW
    return offs.get(v.get("shape")) or HW.offset(offs, h, v)


def remember(sess, a, out, was) -> None:
    """After every action: where which hand was sent (was = its state before the call)."""
    from . import hand_words as HW
    c, mem = a.get("control"), sess.__dict__.setdefault("_sent_to", {})
    if c == "base":
        mem.clear()
    if c != "move":
        if a.get("hand") and c != "hand":                               # (a hand that only opened or closed is where it was: place() looks)
            mem.pop(a["hand"], None)
        return
    h, off, q = a["hand"], _off(_offs(sess, a["hand"]), a["hand"], was or {}), HW.orientation(a, (was or {}).get("quat_xyzw")) or (was or {}).get("quat_xyzw")
    mem.pop(h, None)
    v = _hand(sess, h)
    if off is None or q is None or out.get("status") not in ("reached", "stopped") or v.get("shape") != was.get("shape"):
        return
    at = HW.shift(v["xyz"], v["quat_xyzw"], off)
    p = HW.shift(a["xyz"], q, off)
    mem[h] = {"p": p, "q": list(q), "at": at, "short": math.dist(p, at), "why": out.get("reason") if out.get("status") == "stopped" else None}


def room(sess, h, clear) -> None:
    """What move() has found out about its goal by itself (session._opens_here): {shape: the openings with room there}."""
    m = sess.__dict__.get("_sent_to", {}).get(h)
    if m is not None and clear is not None:
        m["clear"] = dict(clear)


def place(sess, h, v, offs=None) -> dict | None:
    """{"p", "q", "short", "why", "clear"}: where this hand's grip point is meant to be; None: its shape has no such point."""
    from . import hand_words as HW
    offs = offs or _offs(sess, h)
    off = _off(offs, h, v)
    if off is None or not v.get("quat_xyzw"):
        return None
    at = HW.shift(v["xyz"], v["quat_xyzw"], off)
    m = sess.__dict__.get("_sent_to", {}).get(h)
    if m is not None and math.dist(m["at"], at) <= STOOD_M and m["short"] <= FAR_M:
        return dict(m, at=at)
    return {"p": at, "q": list(v["quat_xyzw"]), "at": at, "short": 0.0, "why": None}


def points(sess, h, v) -> dict | None:
    """{shape: where it would close if it were asked for now} (session._at_grip_of): at the place, where it has room there as far as is known."""
    offs = _offs(sess, h)
    pl = place(sess, h, v, offs)
    if pl is None:
        return None
    return {s: pl["p"] for s in offs if s in SHAPES and (pl["short"] <= SAME_M or (pl.get("clear") or {}).get(s))}


def _near(sess, p, r=NEAR_M) -> bool:
    """Is anything but the robot within r of p (action frame)?  True also when it cannot be asked."""
    try:
        import numpy as np
        from omni.physx import get_physx_scene_query_interface
        from rua.isaac import observe as OB
        from . import scene as SC

        def world():
            T = np.asarray(OB.T_world_base(sess.inner), float)
            return T[:3, :3] @ np.asarray(p, float) + T[:3, 3] + np.asarray(OB.env_origin(sess.inner), float)
        w, roots, hit = sess._in_body_frame(world), list(SC.STATE["spawn"]), []
        get_physx_scene_query_interface().overlap_sphere(float(r), tuple(float(c) for c in w), lambda x: hit.append(1) or True
                                                         if not any(str(x.rigid_body or x.collision).startswith(q) for q in roots) else True, False)
        return bool(hit)
    except Exception:  # noqa: BLE001 - then the longer way
        return True


def _room_here(sess, h, v, S, want) -> bool:
    """Whether the hand, its palm where it is, can take the shape S as far open as asked."""
    from . import hand_words as HW
    r = sess.ad.openings(sess.bs, h, {S: (v["xyz"], HW.rot(v["quat_xyzw"]))}, {S: (max(1, round(1e3 * want)),)})      # that very opening, not a smaller one
    return bool((r or {}).get(S))


def bar(step) -> bool:
    """HOST2_BAR_NARROW=1 (found by mirror; default 0): the step closes a hand on a part's own grip (a door's bar), not on a thing that stands free.  With the widest opening there is room for the thumb came in
    behind the free edge of a leaf whose neighbour stood open, the pinch ended at 50 mm on bar and edge together and slipped off after 4 deg (2 of 2 by hand; run4: 31 of 39 such pulls); from 40 mm: 12 mm on the bar, 69 deg."""
    return os.environ.get("HOST2_BAR_NARROW", "0") == "1" and (step or {}).get("verb_class") == "door"


def bar_wide(sess) -> float:
    """How thick (m) that grip is: the middle one of the three sizes of the box the step's facts call its grip; 0: not known.  (12-23: the furnace's bar is 32 mm, the others up to 16: from 40 mm there
    were 4 mm to each side.  gestures.handle_box names a post of it, 18 mm.)"""
    try:
        from rua.skills import _facts as F
        g = sess.step["gesture"]
        return 2.0 * sorted(float(x) for x in F.part_geometry(sess, sess.step["instrument"], g["joint"], unit=g.get("unit"))["grip"]["h"])[1]
    except Exception:  # noqa: BLE001 - a step whose grip has no box
        return 0.0


BAR_ROOM_M = 0.020          # the smallest opening is taken among those this much wider than the bar


def width(clear, wide, want, narrow=False, bar_m=0.0) -> float | None:
    """The opening (m) to come with: closing on a thing `wide` across (want None) the largest there is room for that goes round it (narrow: the smallest; each of them was asked with what is there in place, so it
    goes round it); else what was asked, or as much of it as there is room for."""
    ok = [o for o in clear or () if (o >= wide + 0.004 if want is None else o <= want + 0.004)]
    if not ok or want is not None:
        return None if not ok else min(want, max(ok))
    return min((o for o in ok if o >= bar_m + BAR_ROOM_M - 1e-6), default=max(ok)) if narrow else max(ok)


def hand(sess, a, plain) -> dict | None:
    """The whole call; None: nothing to make up for (or no room there): as before.  plain(action) -> outcome: one motion of the body as ever (session._act_main's inside)."""
    from rua.bodies._twohand import contract as TC
    from . import hand_words as HW
    h, S = a["hand"], a.get("shape")
    if S not in SHAPES or a.get("value") is None:
        return None
    v, offs = _hand(sess, h), _offs(sess, h)
    if v.get("holding") or v.get("gripped") or S not in offs:
        return None
    if a.get("note") == LEAVING:
        return _leave(sess, a, plain, v, offs)
    pl = place(sess, h, v, offs)
    if pl is None:
        return None
    s0, there = v["shape"], HW.shift(v["xyz"], v["quat_xyzw"], offs[S])       # where it would close, the palm where it is
    beside = math.dist(there, pl["p"])
    if beside <= SAME_M or (S == s0 and float(a["value"]) > -1.0 + 1e-9):          # (more or less open in the shape it has: where it stands)
        return None
    raw = HW.shift(pl["p"], pl["q"], offs[S], -1.0)
    clear = (pl.get("clear") or {}).get(S)
    if not clear:
        r = sess.ad.openings(sess.bs, h, {S: (raw, HW.rot(pl["q"]))}, TRIED_MM if S in TRIED_MM and _tab(sess, S) <= 1e-3 * max(TRIED_MM[S]) + 0.004 else None)
        clear = (r or {}).get(S)
    want, wide = TC.aperture_m(sess.spec, S, a["value"]), float(sess._thing_wide() or 0.0)
    narrow = want is None and bar(getattr(sess, "step", None))
    o = width(clear, wide, want, narrow, bar_wide(sess) if narrow else 0.0)
    did, was, sim0 = [], sess._item_now(), sess.sim_s
    if o is None:                                                      # no room there, or the arm does not get there in this shape
        k = dict(place=pl["p"], beside_mm=round(1e3 * beside, 1), shape=S, stuck="no_room" if clear is not None else "no_reach", room_mm=round(1e3 * max(clear or [0.0])))
        if clear is not None and not clear and NR.on() and S in TRIED_MM:      # HOST2_NO_ROOM_WHY: what stands in the way there, from which height above it has room
            k["in_way"] = NR.of(sess, h, S, raw, HW.rot(pl["q"]), pl["p"], TRIED_MM[S], wide)
        # nothing stands within 12 mm of where it would close from here: the fingers going into the shape beside the thing only pushed it over (switch 0: 9 of 21 replays of the trained model's first closing at a vial; staying: 0 of 21)
        # an opening is refused only where the hand has no room for it where it stands (15:47: at a tool rack 100 mm short of its goal it was, with free air round it)
        if clear is not None and beside > SHORT_M and (not _room_here(sess, h, v, S, want) if want is not None else not sess._near_point(lambda: there, 0.036)):
            return _one(sess, dict(control="hand", hand=h, shape=s0, holding=None, status="stopped", reason="no_room", steps=0, measured_opening_m=round(float(v.get("opening_m") or 0.0), 4),
                                   fingers_stopped={}, not_closed=True), did, was, sim0, dict(k, there=there, closing=want is None), True)
        return _one(sess, plain(a), did, was, sim0, k, True)

    do, q0 = _doer(sess, h, plain, did), v["quat_xyzw"]
    if _near(sess, pl["at"]):
        if _back(sess, h, v, do, wide) < BACK_MIN_M:                   # shut in: the fingers change where they are, as before
            return _one(sess, plain(a), did, was, sim0, dict(place=pl["p"], beside_mm=round(1e3 * beside, 1), stuck="shut_in"), True)
    take = dict(control="hand", shape=S, value=round(min(1.0, max(-0.99, 2.0 * o / _tab(sess, S) - 1.0)), 3))
    if do(**take).get("status") != "reached":                          # a finger met something (the thumb of a level hand under the bench's edge): 40 mm higher, once more
        x1 = _hand(sess, h)["xyz"]
        do(control="move", xyz=[x1[0], x1[1], round(x1[2] + UP_M, 4)], quat_xyzw=q0, use="whole", speed_m_s=SPEED["back"])
        do(**take)
    m = do(control="move", xyz=raw, quat_xyzw=pl["q"], use="whole", speed_m_s=SPEED["to"])
    v1 = _hand(sess, h)
    short = math.dist(HW.shift(v1["xyz"], v1["quat_xyzw"], offs[S]), pl["p"])
    sess.__dict__.setdefault("_sent_to", {})[h] = dict(pl, at=HW.shift(v1["xyz"], v1["quat_xyzw"], offs[S]), short=short)
    kept = dict(place=pl["p"], beside_mm=round(1e3 * beside, 1), short_mm=round(1e3 * short, 1), came_open_mm=round(1e3 * o), room_mm=round(1e3 * max(clear)), **({"narrow": True} if narrow else {}))
    if short > SHORT_M and want is None:                               # not there: a hand that shuts beside the thing pushes it over
        out = dict(m, control="hand", hand=h, shape=S, holding=None, status="stopped", reason="not_there", why=m.get("reason"), measured_opening_m=round(float(v1.get("opening_m") or 0.0), 4),
                   fingers_stopped={}, not_closed=True)
        return _one(sess, out, did, was, sim0, kept)
    if want is not None:                                               # opened as asked, or as far as there is room
        out = dict(m, control="hand", hand=h, shape=S, holding=None, commanded_opening_m=round(want, 4), measured_opening_m=round(float(v1.get("opening_m") or 0.0), 4), fingers_stopped={})
        return _one(sess, out, did, was, sim0, kept)
    gap = sess._in_the_gap(h, a)
    out = plain(a)
    if gap and out.get("status") == "reached":
        out["in_gap"] = gap
    return _one(sess, out, did, was, sim0, kept, True)


def _doer(sess, h, plain, did):
    """One inner motion of hand h, written into did."""
    def do(**k):
        out = plain(sess.ad.validate_action(dict(k, hand=h)))
        did.append({"control": k["control"], "status": out.get("status"), "reason": out.get("reason"), "knocked": out.get("knocked") or [], "steps": int(out.get("steps") or 0),
                    "hit": out.get("hit_peak"), "left_hand": out.get("left_hand")})
        return out
    return do


def _back(sess, h, v, do, wide) -> float:
    """The open hand back along its fingers, else up: how far it came (m)."""
    from . import hand_words as HW
    q0, x0, gone = v["quat_xyzw"], [float(c) for c in v["xyz"]], 0.0
    f = [row[0] for row in HW.rot(q0)]                                 # the way its fingers point
    for use, d in (("arm", f), ("whole", f), ("arm", [0.0, 0.0, -1.0])):
        far = _how_far(sess, h, x0, q0, d, wide)
        do(control="move", xyz=[round(c - far * e, 4) for c, e in zip(x0, d)], quat_xyzw=q0, use=use, speed_m_s=SPEED["back"])
        gone = math.dist(_hand(sess, h)["xyz"], x0)
        if gone >= BACK_MIN_M:
            break
    return gone


def _how_far(sess, h, x0, q0, d, wide) -> float:
    """How far back (m) along d.  HOST2_BACK_ROOM=1: the farthest of LESS_BACK's distances on the way to which the hand as it is now has ROOM_BEHIND_M to everything there; none: the one with the most
    room, if it has any (by hand, 21:33: 5 mm at 66 mm, 1 at 86, -9 at 106: the whole way pushed the neighbour 14 to 18 mm, 66 mm left it alone); nothing to ask: as before."""
    from . import hand_words as HW
    full = float(getattr(getattr(sess, "ad", None), "BACK_M", BACK_M)) + min(0.03, 0.5 * wide)      # a hand with longer fingers says how far its own reach
    if os.environ.get("HOST2_BACK_ROOM", "0") != "1" or wide <= 0.0 or getattr(sess.ad, "gap_at", None) is None:      # (0: a step that names no width)
        return full
    tries = next(t for w, t in LESS_BACK if wide <= w)
    if len(tries) < 2:
        return full
    least, had = 9.0, []
    for less in reversed(tries):                          # the nearest first: what is tight on the way counts for all that lie behind it
        g = sess.ad.gap_at(sess.bs, h, [c - (full - less) * e for c, e in zip(x0, d)], HW.rot(q0))
        least = min(least, -9.0 if g is None else float(g))
        had.append((min(least, ROOM_BEHIND_M), full - less))
    room, back = max(had)
    return back if room > 0.0 else full


def _leave(sess, a, plain, v, offs) -> dict | None:
    """The hand goes elsewhere next: near a thing it is drawn back and takes the shape there; it neither comes back to the place it leaves nor is refused for want of room at it.  None: as before (free air, the same shape)."""
    from . import hand_words as HW
    h, did, was, sim0 = a["hand"], [], sess._item_now(), sess.sim_s
    off = _off(offs, h, v)
    if a["shape"] == v.get("shape") or off is None or not _near(sess, HW.shift(v["xyz"], v["quat_xyzw"], off)):
        return None
    gone = _back(sess, h, v, _doer(sess, h, plain, did), float(sess._thing_wide() or 0.0))
    return _one(sess, plain(a), did, was, sim0, {"left_mm": round(1e3 * gone)}, True)


def _tab(sess, S) -> float:
    return float(sess.spec.shapes[S]["aperture_max_m"])


def _one(sess, out, did, was, sim0, kept, more=False) -> dict:
    """The outcome of the last motion (more: it is not in did) with what the whole call did."""
    import numpy as np
    out["steps"] = (int(out.get("steps") or 0) if more else 0) + sum(d["steps"] for d in did)
    out["sim_s"] = round(sess.sim_s - sim0, 3)
    now = sess._item_now() if was is not None else None
    out.pop("item", None)
    if now is not None and not (was["held"] and now["held"]):
        out["item"] = {"name": now["name"], "moved_mm": round(1e3 * float(np.linalg.norm(np.array(now["p"]) - np.array(was["p"]))), 1), "tilt_deg": round(now["tilt"], 1),
                       "tilt0_deg": round(was["tilt"], 1), "held": bool(now["held"] or was["held"])}
    kn = list(dict.fromkeys(k for d in did for k in d["knocked"])) + [k for k in out.get("knocked") or [] if not any(k in d["knocked"] for d in did)]
    if kn:
        out["knocked"] = kn
    lost = {h: n for d in did for h, n in (d["left_hand"] or {}).items()} | (out.get("left_hand") or {})      # HOST2_HELD_LOSS: what the other hand lost during an inner motion was recorded and never said
    if lost:
        out["left_hand"] = lost
    hits = [x for x in [out.get("hit_peak")] + [d["hit"] for d in did] if x and x.get("force_n") is not None]
    if hits:
        out["hit_peak"] = max(hits, key=lambda x: x["force_n"])
    out["kept"] = dict(kept, did=[" ".join(str(x) for x in (d["control"], d["status"], d["reason"]) if x) for d in did])
    return out


def say(out) -> str:
    """The words of the reply (step_session.say): what the arm did for the place, how near it came."""
    k = out.get("kept")
    if not k:
        return ""
    if "left_mm" in k:
        return f"; the arm drew the hand {k['left_mm']} mm back first, the fingers took the shape there" if k["left_mm"] else ""
    xyz = "[" + ", ".join(f"{float(c):.3f}" for c in k["place"]) + "]"
    if k.get("there"):
        there = "[" + ", ".join(f"{float(c):.3f}" for c in k["there"]) + "]"
        return f"; the fingers did not move: the hand has " + (f"no room at {xyz} in the shape {k['shape']}, however far open" + NR.words(k.get("in_way"), out) if not k["room_mm"] else f"room at {xyz} in the shape {k['shape']} for no more than {k['room_mm']} mm of opening") + (f", and where it stands {k['shape']} closes at {there}, on nothing" if k.get("closing") else "")
    if k.get("stuck"):
        return (f"; the grip point of this shape was {k['beside_mm']:.0f} mm beside {xyz} and " + {"no_room": "the hand has no room there in this shape" + (f" open more than {k['room_mm']} mm" if k.get("room_mm") else NR.words(k.get("in_way"), out)), "no_reach": "the arm does not bring it there in this shape", "shut_in": "the arm had no way back to change the shape"}[k["stuck"]]
                + ": the fingers moved where the hand stood")
    s = f"; the arm drew the hand back, the fingers took the shape and its grip point " + (f"is at {xyz}" if k["short_mm"] <= 1e3 * SAME_M else f"came to {k['short_mm']:.0f} mm from {xyz}")
    if k.get("narrow"):                                                # from which opening it closed on a door's bar
        s += f"; it came there open {k['came_open_mm']} mm" + (f" (there is room for {k['room_mm']} mm)" if k["room_mm"] > k["came_open_mm"] + 4 else "")
    if out.get("not_closed"):
        s += (f" ({out['why'].replace('_', ' ')})" if out.get("why") else "") + ", so it did not close"
    elif out.get("commanded_opening_m") and 1e3 * out["commanded_opening_m"] > k["room_mm"] + 4:
        s += f"; there is room for {k['room_mm']} mm of opening there"
    return s
