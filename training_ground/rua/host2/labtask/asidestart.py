"""A place that begins with its thing standing on a free spot nearby, in no hand (training only, off unless the driver asks: the stage "aside" of the class place, nearstart.py).

Why: a thing often comes to its place in a grip with which the hand cannot stand there: the step's facts then name no pose of that hand at the place, nor beside or above it.  Run2 (from round 36)
and run3: 108 places began so, 5 were done; the hand carried the thing there all the same and opened.  A person sets it down and takes it another way.  The policy came to that second half (the
thing stands, the hand is free) in 18 tries, most by accident, and 5 were done; it is hardly ever seen.  Here the step begins there.  Setting it down first stays the model's to find: tries that
begin as every place does are asked beside these.

Only the start differs: nothing is said to the model beyond its usual lines, no grip and no way is named or chosen for it, the judge and its tolerance are the same.  The spot is one where the hand
could have set the thing down itself, held as it was (move()'s own check, skills/_clear_turn.py): the model can come to the same state from the usual start.

Far, with the reason in the record, when: the facts name a pose at the place (or beside, above it), the thing lies at its place or is in no hand, no free spot is found that the hand gets to, the
thing does not stay where it was set, or anything else moved.  Then everything is as it was before."""
from __future__ import annotations

import math
import time

import numpy as np

from . import assist as A

STAGE = "aside"
STAGES = (STAGE,)
NOT_CLEAR, CLEAR = "at exactly that point", "stands clear"      # the words of skills/_facts.py hand_at (tests/test_place_aside_1223.py holds them together)
ROOMS_M = (0.08, 0.045)       # free all round it where it stands, the wider first (assist._beside asks 0.045 of a cap's spot)
GAP_M = 0.10                  # edge to edge from the place it goes to: the way there stays open
APART_M = 0.08                # the spots that are put to the body's check lie this far from each other
ASKED = 8                     # so many of them at most
LOW_M, HIGH_M = 0.25, 0.05    # the surface: this much under and over the place's own height
STAYS_M, STAYS_DEG = 0.006, 2.0


def no_pose(text) -> bool:
    """Do the facts say that the hand which holds the thing stands clear nowhere at the place: neither there, turned, beside it, nor above it?"""
    return bool(text) and NOT_CLEAR in text and CLEAR not in text


def told(sess, cid) -> tuple:
    """(the facts' own sentence about that hand at the place or None, the thing (facts.item), the place's rest point); nothing moves, and what the sentence leaves for later lines is taken back."""
    from rua.skills import _facts as F
    from rua.skills.place.facts import lies_at, place_tolerance

    to = (sess.ctx.get("plan") or {}).get("to")
    t = sess.inner.scene.target(dict(to), cid) if to else None
    if t is None or lies_at(t):
        return None, None, None
    d, rest = F.item(sess, cid), np.asarray([float(c) for c in t.rest_w], float)
    tg = getattr(getattr(sess, "tongs", None), "TX", None)
    from rua.host2 import true_seat as TS                                       # (HOST2_TRUE_SEATS=1 only)
    side = lambda: 0.0 if tg is not None or F._stage_clip_lines(cid, to) else F.open_side(      # noqa: E731 - as facts.place asks it
        sess, t, cid, d, rest, TS.tighten(sess.inner, d["n"], t, place_tolerance(t.kind, float(d["spec"].get("radius_m") or 0.03), getattr(t, "item_rot_w", None) is not None,
                                                                                 (getattr(t, "grasp", None) or {}).get("seat_tol_m")), 0.025, 15.0, to, tg)[0])
    try:
        return F.hand_at(sess, d, rest, side), d, rest
    finally:
        sess.ctx.pop("place_turn", None)


def framed(sess, ask):
    """ask() with the facts speaking of THIS robot's frame, as the host reads them (seen in lab 5).  A start runs before that: outside it the hand looked at stood 2.8 m up in empty air,
    was found clear there, and no thing was ever set aside where the facts name no pose.  Points and rests stay the room's; only what the facts call the action frame changes."""
    f = getattr(sess, "_in_body_frame", None)
    return f(ask) if f is not None else ask()


def grid(origin, yaw):
    """Points (x, y) before the body at a station, in the origin's frame: 0.10 to 0.48 m onto the bench, 0.44 m to either side, every 2 cm."""
    c, s = math.cos(yaw), math.sin(yaw)
    return [(origin[0] + f * c - a * s, origin[1] + f * s + a * c) for f in (0.10 + 0.02 * i for i in range(20)) for a in (0.02 * j for j in range(-22, 23))]


def pick_spots(points, goal, r, others, height) -> list:
    """[(x, y, z)] of the points where the thing (radius r) can stand, the nearest to its place first, APART_M from each other, those with the wider room before the others.
    others: [(x, y, radius)] of the things there; height(x, y, radius) -> z of a flat free surface under that disc, or None."""
    out = []
    near = sorted((q for q in points if math.dist(q, goal[:2]) >= 2 * r + GAP_M), key=lambda q: math.dist(q, goal[:2]))
    for room in ROOMS_M:
        for x, y in near:
            if any(math.dist((x, y), q[:2]) < APART_M for q in out) or any(math.dist((x, y), o[:2]) < o[2] + r + room for o in others):
                continue
            z = height(x, y, r + room)
            if z is not None and -LOW_M <= z - goal[2] <= HIGH_M:
                out.append((x, y, z))
    return out


def spots(port, n, d, rest) -> list:
    """pick_spots() of the station the body stands at (env frame, the thing's foot)."""
    inner = port._inner()
    st = port.SC.stations(inner).get(port.body[2]) or {}
    if not st.get("origin_xy"):
        return []
    o = [float(c) for c in port.SC.env_origin(inner)]
    others = []
    for k in inner.env.scene.rigid_objects.keys():
        if k in (n, f"{n}_cap") or k.startswith("pad_"):
            continue
        try:
            p = inner.pose(k)[0]
        except Exception:  # noqa: BLE001 - no pose of its own
            continue
        if abs(float(p[2]) - float(rest[2])) < 0.35:
            others.append((float(p[0]), float(p[1]), A._radius(inner, k) or 0.02))

    def height(x, y, r):
        z = A._flat(x + o[0], y + o[1], float(rest[2]) + o[2] + float(d["h"]) + 0.12, r, depth=float(d["h"]) + 0.12 + LOW_M + 0.02)
        return None if z is None else z - o[2]
    at = [float(c) for c in st["origin_xy"]]
    return pick_spots(grid((at[0] - o[0], at[1] - o[1]), float(st.get("facing_yaw") or 0.0)), [float(c) for c in rest], float(d["r"]) or 0.02, others, height)


def set_down(inner, n, foot, base_m) -> tuple:
    """The thing written upright with its foot at `foot` (what sits on it and its cap go along), let go of by every hold of the scene.  -> (its place, the names that went along)."""
    GA, P, M4 = A._god()
    p0, q0 = ([float(c) for c in x] for x in inner.pose(n))
    along = [r[0] for r in M4._riders(inner, n, p0)] + ([f"{n}_cap"] if f"{n}_cap" in inner.env.scene.keys() and inner.cap_on(n) else [])
    was = {k: inner.pose(k) for k in along}
    if [*M4._detach(inner, n), *P._holds_off(inner, n)]:
        inner.hold(0.05)
    yaw = A._yaw(q0)
    q = (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
    for lift in GA.LIFTS_M:                                # as assist.set_items: the lowest write the physics does not push out of a body
        p = (foot[0], foot[1], foot[2] + base_m + 0.001 + lift)
        GA._write_pose(inner, n, p, q)
        for k, (pr, qr) in was.items():
            GA._write_pose(inner, k, *A.goes_along(p, q, p0, q0, [float(c) for c in pr], [float(c) for c in qr]))
        inner.hold(float(inner.dt))
        vx, vy, vz = (float(c) for c in A._t(inner.env.scene[n].data.root_link_lin_vel_w)[int(getattr(inner, "env_index", 0))])
        if math.hypot(vx, vy) <= GA.KICK_V_M_S and vz <= GA.KICK_V_M_S and float(GA._vel(inner, n)[1]) <= GA.KICK_W_RAD_S:
            break
    return p, along


def begin(port, row, level, sess) -> dict:
    """On the simulator's thread, in inference mode, after the verb's contact sensing was made and before its facts and state are read (nearstart.begin calls it)."""
    from rua.skills import _clear_turn as CT

    from . import heldstart as HS

    t0, rec, was = time.time(), {"start": "far", "asked": level}, None

    def far(why):
        if was is not None:
            was.back()
            if was.lost:
                why = f"{why}; not back in the hand: {was.lost}"
            _tell(sess)
        return dict(rec, why_not=why, s=round(time.time() - t0, 2))
    try:
        if sess is None or row.get("verb_class") != "place":
            return far("not a place")
        ad, bs, inner = port.SC.STATE["adapter"], port.body[0], port._inner()
        cid = (sess.ctx or {}).get("container")
        n = (getattr(inner.scene, "containers", None) or {}).get(cid)
        hands = [h for h in ad.hands(bs) if n is not None and n in (ad.holding(bs, h), ad.gripped(bs, h))]
        if len(hands) != 1:
            return far(f"in {len(hands)} hands")
        text, d, rest = framed(sess, lambda: told(sess, cid))
        if text is None:
            return far("the facts say nothing about the hand at this place")
        if not no_pose(text):
            return far("the facts name a pose of the hand at the place")
        here = spots(port, n, d, rest)
        rec["spots"] = len(here)
        spot = next((s for s in here[:ASKED] if (CT.ask_body(inner, bs, ad, n, hands[0], s) or [{}])[-1].get("free")), None)
        if spot is None:
            return far(f"no free spot the hand gets to ({len(here)} looked at)")
        was = HS.Before(port, sess)
        with A._Hold(port):
            A._walk_pose(port)                             # the arms away from the spot first
            p, along = set_down(inner, n, spot, float(d["spec"].get("base_offset_m") or 0.0))
            HS.Go(port, sess, None).act("hand", hand=hands[0], shape="open")
            arrival = A.ready_pose(port).get("arrival")
            inner.hold(0.4)
            now, q = inner.pose(n)
            off, lean = math.dist([float(c) for c in now][:2], p[:2]), float(inner.tilt_deg(q))
            if n in A.hands_hold(port):
                return far("it is still in the hand")
            if off > STAYS_M or lean > STAYS_DEG or abs(float(now[2]) - spot[2] - float(d["spec"].get("base_offset_m") or 0.0)) > 0.01:
                return far(f"it does not stand where it was set: {1e3 * off:.0f} mm off, tilt {lean:.0f} deg")
            gone = A.disturbed(port, was.snap, held=[n, f"{n}_cap", *along])
            if gone:
                return far(f"moved {gone[:3]}")
        _tell(sess, n, [float(c) for c in now])
        return dict(rec, start=STAGE, hand=hands[0], spot=[round(float(c), 3) for c in spot], from_place_mm=round(1e3 * math.dist(spot[:2], [float(c) for c in rest[:2]])), arrival=arrival,
                    s=round(time.time() - t0, 2))
    except Exception as exc:  # noqa: BLE001 - a start must never cost a verb: it then begins as usual
        import traceback

        trace = traceback.format_exc()[-700:]
        try:
            return dict(far(f"{type(exc).__name__}: {exc}"[:200]), trace=trace)
        except Exception:  # noqa: BLE001 - nothing had been moved
            return dict(rec, why_not=f"{type(exc).__name__}: {exc}"[:200], trace=trace)


def _tell(sess, n=None, p=None) -> None:
    """The step counts from where the thing stands now (n, p: it was set down there; none: from the usual start again): the judge's way to go and the start of the training's signal."""
    from rua.isaac import checks as CH

    ctx = sess.ctx
    ctx.pop("place_turn", None)
    if n is None:
        n = next(iter(ctx.get("pre_pos") or {}), None)
        p = [float(c) for c in sess.inner.pose(n)[0]] if n else None
    if n:
        ctx["pre_pos"] = {n: p}
        goal = CH._target_xyz(sess.inner, ctx.get("container"), (ctx.get("plan") or {}).get("to"))
        if goal is not None:
            ctx["place_d0"] = max(1e-3, math.dist(p, goal))
    if hasattr(sess, "_reward_at"):
        sess._reward_at("start")
