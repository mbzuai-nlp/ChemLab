"""HOST2_LET_FALL=1: a thing that a hand carries through a step that is about something else is let fall: the step is not done, also when the thing comes to rest flat or upright.

What was wrong.  The lab judges what a hand held at the verb's start by how it ends (rua/isaac/checks.py held_verdict): on the floor, tipped by more than 30 deg or still moving = DROPPED; upright and
at rest on something = "set down", no charge.  A flat thing always ends upright: the X-ray sample holder let fall in a door step, 3 of 3 judged OK, a microfluidic cartridge let fall
147 mm onto the bench in a step that shuts the block, OK and no word of it (lab 4); the same cartridge on the floor: DROPPED, as it should be.
What it does.  At every call's end the place of such a thing in its hand is kept.  Once the hand has it no more, how far it came down is measured from where it would be if that hand still had it
(never higher than where it was): a hand that carries it down to the bench and opens there gives 0.  More than DOWN_MM = fallen: listed with the lab's own entry (dropped), code DROPPED, by its name, at
every reading and at the verdict.  Taken up again and held at the end: no charge, as the lab has it.  The first facts say the same in one line.
DOWN_MM is the lab's own: the height by which a thing may miss its place and still count as standing there (25 mm, where()'s seat rule).  0 = as before.  Only tighter: it takes a done away, never gives one.

(11:55: where do the judges of the acetanilide and PLGA campaigns part from a chemist?): HOST2_SET_DOWN=1; default 0 = as before.  The same for the thing a place step puts down.
What was wrong.  The lab asks where the thing stands at the end, not how it came there: a conical flask with 13 mL let go 90 to 110 mm over the ice bath and a beaker the same way counted as placed (the
exam of run4's end, acetanilide), a bottle of acetic acid 58 mm over its shelf, vials 30 to 90 mm over their pads.  Glass is set down.  Others set the same flask and beaker down there from 0 to 20 mm.
What it asks.  Let go at most DOWN_MM over what it comes to stand on, measured as above; further: DROPPED.  Taken up again and set down: placed.  Only a thing that stands by itself (the asset's own word)
at a place where nothing leads it down: a pad, a ring, a shelf or drawer, a seat with an open top, a balance's pan, a hot plate.  Not a tube, not a well, a port or a holder (what is put in
there slides in), not a place where the thing rests turned, not a step worked with tweezers or tongs.
Where the step's own facts say that the hand, holding it as it does, does not get there (ctx["place_turn"]["stop"]), as long as it is that hold: DOWN_MM over the height at which the same line says it does
stand clear; where it names none, not asked: the flask in the ice bath, held low on its side as the helper gives it, cannot come lower than 90 mm over its seat at any turn (by hand); another hold can (3 of
11 in the records), but the step begins with this one.  Records (run4, run5, the exam): with that word somewhere in the step 22 of 67 counted things fell, without it 4 of 2,832: the rule as it stands
catches those 4 and lets the 22 through.

(run6, round 1): a training try can begin with a mishap (labtask/mishapstart.py): the helper lets the thing go and lays it on its side, or, where that does not come about (a watch glass
does not lie on its side), sets it back into the hand, all after the session's first look.  What was remembered then was the start's own letting go: two watch glasses carried down onto the balance's pan were
charged with 85 and 86 mm (slots 7 and 8; made again in the simulator: 87 mm, and OK without that start), and 10 of 23 tries that began with a fallen thing were told at once that it had been let go 45 to 545
mm up.  HOST2_FALL_ANEW=1: anew() after the start: the memory begins with what the hands have when the try begins."""
from __future__ import annotations

import math
import os

ENV = "HOST2_LET_FALL"
SET = "HOST2_SET_DOWN"
ANEW = "HOST2_FALL_ANEW"
DOWN_MM = 25.0
FREE = ("pad", "ring", "storage", "seat")                   # the scene's kinds of place where a thing comes down with nothing round it to lead it (scene_builder.Target.kind); a "slot" is an instrument's


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def set_on() -> bool:
    return os.environ.get(SET, "0") == "1"


def place_rule() -> str:
    """One sentence for the place step's card and for its short rule (rua/host2/manual.py)."""
    return (f" A thing that stands by itself is set down on a pad, a shelf, a pan or a hot plate: let go more than {DOWN_MM:.0f} mm over what it comes to stand on, it has been let fall "
            "(DROPPED), also when it ends upright at its place. Where the facts say that the hand, holding it as it does, does not get there, that is counted from the height at which they say it stands clear; "
            "where they name no such height, it is not asked.") if set_on() else ""


LIFT_M = 0.010                                              # taken up again: this much higher or lower than where it came to rest
ASIDE_M = 0.050                                             # or this much beside it: at another place (the lab's own tolerance of a place)
SAME_HOLD_M = 0.010                                         # the thing lies in the hand as it did at the step's start (as _now.py's _place_hand_at has it)


def rot(q, v):
    """v turned by q = (x, y, z, w); turned back with (-x, -y, -z, w)."""
    x, y, z, w = (float(c) for c in q)
    vx, vy, vz = (float(c) for c in v)
    tx, ty, tz = 2.0 * (y * vz - z * vy), 2.0 * (z * vx - x * vz), 2.0 * (x * vy - y * vx)
    return (vx + w * tx + (y * tz - z * ty), vy + w * ty + (z * tx - x * tz), vz + w * tz + (x * ty - y * tx))


def down_mm(at0, hand0, q0, hand1, q1, at1) -> float:
    """How far a thing came down on its own.  Pure.  at0 / hand0 / q0: the thing's origin, the hand's point and its turn when the hand last had it; hand1 / q1: that hand at the end of the call in which it
    was lost; at1: the thing at rest.  From the lower of where it was and where that hand would have it."""
    off = rot((-q0[0], -q0[1], -q0[2], q0[3]), [float(a) - float(b) for a, b in zip(at0, hand0)])
    would = float(hand1[2]) + rot(q1, off)[2]
    return 1e3 * (min(float(at0[2]), would) - float(at1[2]))


def carried(ctx) -> list:
    """The bystanders that were in a hand when the verb began (the lab's own baseline; the verb's own thing is not in it)."""
    return [n for n, a in ((ctx or {}).get("collateral") or {}).items() if isinstance(a, dict) and a.get("loc") == {"robot": "gripper"} and not str(n).endswith("_cap")]


def free_fall(inner, n, t, to) -> bool:
    """Does thing n, let go over target t, come down with nothing to lead it, onto a foot it stands on by itself?"""
    from matterix_tasks.chemlab_embodied import crosswalk as X

    from .true_seat import DISCS, _slot
    if t is None or getattr(t, "item_rot_w", None) is not None or not (getattr(t, "kind", None) in FREE or _slot(to) in DISCS):
        return False
    a = (getattr(inner.scene, "assets", None) or {}).get(n)
    if not a:
        return False
    try:
        if X.asset_spec(a).get("stands_upright") is False:
            return False
    except KeyError:                                        # an asset without a spec of its own (the LabUtopia conical flask): a container of a place step without a holder stands
        pass
    from rua.skills.place.facts import seat_of
    return seat_of(inner, n, t) is None


def own(sess):
    """The scene's name of the thing this place step puts down where it comes down freely; None: another step, another kind of place or thing, or the setting is off.  Read once."""
    ctx = sess.ctx or {}
    if not set_on() or (getattr(sess, "step", None) or {}).get("verb_class") != "place" or not ctx.get("container"):
        return None
    if "set_down" not in ctx:
        n = None
        try:
            from rua.isaac.checks import scene_name
            to = (ctx.get("plan") or {}).get("to")
            if to and getattr(sess, "tongs", None) is None and getattr(sess, "boat", None) is None:
                m = scene_name(sess.inner, ctx["container"])
                n = m if free_fall(sess.inner, m, sess.inner.scene.target(dict(to), ctx["container"]), to) else None
        except Exception as exc:  # noqa: BLE001 - not readable: the lab's rule alone
            print(f"[rua] set_down: {exc!r}"[:300], flush=True)
        ctx["set_down"] = n
    return ctx["set_down"]


def _names(sess) -> list:
    n = own(sess)
    return (carried(sess.ctx) if on() else []) + ([n] if n else [])


def _hands(sess) -> dict:
    return {h: ([float(c) for c in v["xyz"]], [float(c) for c in v["quat_xyzw"]]) for h, v in (sess.ad.observe(sess.bs).get("hands") or {}).items() if v.get("xyz") is not None and v.get("quat_xyzw") is not None}


def _at(sess, n) -> list:
    """The thing's origin.  HOST2_SET_DOWN=1: in the frame observe() gives the hands in.  Without it as before, by _facts.at(), which outside the building of the facts reads the frame from the scene's own
    robot base, 100 m off in a whole-lab room (12-24 13:39: the flask at [44.5, -92.6], its hand at [0.22, -0.25]).  Its height is right; the least turn of the hand at the letting go moves `would` by that
    lever: a turn one way hides a fall (28 mm read as 25 or 26), the other way charges the hand's own way down in that call.  It is the reading of HOST2_LET_FALL too: with this switch both read right."""
    if not set_on():
        from rua.skills import _facts as AF
        return [float(c) for c in AF.at(sess, sess.inner.pose(n)[0])]
    return [float(c) for c in sess.ad.to_action(sess.bs, [float(a) + float(b) for a, b in zip(sess.inner.pose(n)[0], sess._o0())])]


def _in_hand(sess, names, mem) -> dict:
    """{thing: hand} of these names now: what a hand holds or grips, or what the lab itself calls "in the robot gripper" (a carried thing that also touches something is in the hand all the same)."""
    from . import held_loss as HL
    has = {HL.bare(n): h for h, n in [*HL.in_hands(sess).items(), *HL.grips(sess).items()]}
    for n in names:
        if n not in has and mem.get(n) and "gone" not in mem[n] and sess.inner.where(n)[0] == {"robot": "gripper"}:
            has[n] = mem[n]["hand"]
    return has


def may_mm(sess, n, m) -> float:
    """How far n may come down on its own.  More than DOWN_MM only for the place step's own thing where the step's facts say that this hand, with this hold, does not get to the place: from the height at which
    they say it stands clear; none named: any height.  m: the thing's entry in look()'s memory."""
    told = (sess.ctx or {}).get("place_turn") or {}
    if n != own(sess) or not told.get("stop") or told.get("hand") != m["hand"] or math.dist(m["hold"], m["first"]) >= SAME_HOLD_M:
        return DOWN_MM
    return DOWN_MM + 1e3 * float(told["up_m"]) if told.get("up_m") is not None else math.inf


def _owed(sess, n, m, at):
    """HOST2_SET_DOWN=1 (found by an earlier check): a fallen thing that a hand grips where it lies and lets go again was not taken up: the fall stays until it is LIFT_M higher or lower or ASIDE_M beside.  -> (mm, where it came to rest) | None"""
    if not set_on() or not m:
        return None
    owed, here = m.get("owed"), [float(c) for c in sess.inner.pose(n)[0]]                       # in the room: a drive of the robot moves nothing
    if "gone" in m:
        d = down_mm(m["at"], *m["from"], *m["gone"], at)
        if math.isfinite(d) and d > may_mm(sess, n, m):
            owed = (round(d), here)
    return owed if owed and abs(here[2] - owed[1][2]) < LIFT_M and math.dist(here[:2], owed[1][:2]) < ASIDE_M else None    # up or down (14:12: carried in one move to a lower place), or to another place


def look(sess) -> None:
    """At the verb's start and at the end of every call: a thing in a hand: its place there; a thing that a hand had and has no more: where that hand is now (once)."""
    names = _names(sess)
    if not names:
        return
    mem = sess.ctx.setdefault("let_fall", {})
    has = _in_hand(sess, names, mem)
    if not any(n in has or (mem.get(n) and "gone" not in mem[n]) for n in names):
        return
    H = _hands(sess)
    for n in names:
        m = mem.get(n)
        if n in has and has[n] in H:
            at, (xyz, q) = _at(sess, n), H[has[n]]
            hold = rot((-q[0], -q[1], -q[2], q[3]), [a - b for a, b in zip(at, xyz)])          # the thing's origin seen from the hand
            owed = _owed(sess, n, m, at)
            mem[n] = {"hand": has[n], "at": at, "from": H[has[n]], "hold": hold, "first": (m or {}).get("first") or hold, **({"owed": owed} if owed else {})}
        elif m and "gone" not in m and m["hand"] in H:
            m["gone"] = H[m["hand"]]


def see(sess) -> None:
    """look() for the session: a failure never reaches the call (the lab's own rule stays)."""
    try:
        look(sess)
    except Exception:  # noqa: BLE001
        pass


def anew(sess) -> None:
    """HOST2_FALL_ANEW=1: the start of a training try is made (labtask/host_side.py _near): nothing that it did itself is remembered."""
    if os.environ.get(ANEW, "0") != "1" or not isinstance(getattr(sess, "ctx", None), dict):
        return
    sess.ctx.pop("let_fall", None)
    see(sess)


def fallen(sess) -> dict:
    """{thing: how many mm it fell} of what the hands carried at the start and do not have now; only what came down more than DOWN_MM."""
    look(sess)                                              # (it may have slipped out after the last call, in the hold before the verdict)
    out = {}
    for n, m in ((sess.ctx or {}).get("let_fall") or {}).items():
        if "gone" in m:
            d = down_mm(m["at"], *m["from"], *m["gone"], _at(sess, n))
            if math.isfinite(d) and d > may_mm(sess, n, m):
                out[n] = round(d)
            elif m.get("owed"):
                out[n] = m["owed"][0]
    return out


def fell_mm(sess, n):
    """How far the place step's own thing n was let fall onto what it stands on (more than DOWN_MM), for the live line; None: not, or not asked."""
    if own(sess) != n:
        return None
    try:
        return fallen(sess).get(n)
    except Exception:  # noqa: BLE001 - a line of facts
        return None


def judge(sess, r):
    """The lab's read-out with the falls in it, in the lab's own words (checks.check): nothing is ever taken off its list."""
    return _carried_fell(sess, _own_fell(sess, r))


def _own_fell(sess, r):
    """A place that is done, with the thing let fall onto it: not done (HOST2_SET_DOWN)."""
    if not isinstance(r, dict) or not (r.get("success") or r.get("own_success")) or not own(sess):
        return r
    try:
        d = fallen(sess).get(own(sess))
    except Exception as exc:  # noqa: BLE001 - the lab's verdict as it is
        return dict(r, set_down_error=f"{type(exc).__name__}: {exc}"[:200])
    if d is None:
        return r
    out = dict(r, own_success=False, own_code="DROPPED", fell_mm=d, progress=min(0.9, float(r.get("progress") or 0.9)),
               message=f"{sess.ctx['container']} stands at its place, but it was let go {d} mm over it and fell there")
    if r.get("success"):
        out["success"], out["code"] = False, "DROPPED"
    return out


def _carried_fell(sess, r):
    if not on() or not isinstance(r, dict) or not carried(sess.ctx):
        return r
    try:
        down = fallen(sess)
        cid = getattr(sess.inner.scene, "cid_of", None) or {}
        seen = {e.get("container") for e in r.get("collateral") or []}
        new = []
        for n, d in down.items():
            if n == own(sess):                              # the step's own thing: _own_fell has judged it
                continue
            if cid.get(n, n) in seen:
                continue
            loc, text, _nums = sess.inner.where(n)
            if loc == {"robot": "gripper"}:                 # the lab says it is in a hand: held, no charge
                continue
            new.append({"container": cid.get(n, n), "was": "in the robot gripper", "now": text, "tilt_deg": round(float(sess.inner.tilt_deg(sess.inner.pose(n)[1])), 1), "fell_mm": d, "dropped": True,
                        "attributed": f"in the hand at the start; let go: it fell {d} mm"})
    except Exception as exc:  # noqa: BLE001 - the lab's verdict as it is
        r["let_fall_error"] = f"{type(exc).__name__}: {exc}"[:200]
        return r
    if new:
        was = r.get("collateral") or []
        r["collateral"] = was + new
        r["dropped"] = list(r.get("dropped") or []) + [e["container"] for e in new]
        if r.get("success"):
            r["success"], r["code"] = False, "DROPPED"
        else:
            r["knocked_too"] = True
    return r


def facts(sess, ctx, lines):
    """One line more for a step that begins with another thing in a hand."""
    if not on() or lines is None:
        return lines
    try:
        from . import held_loss as HL
        c = ctx if (ctx or {}).get("collateral") else sess.ctx
        names, cid = carried(c), getattr(sess.inner.scene, "cid_of", None) or {}
        by = {HL.bare(n): h for h, n in HL.in_hands(sess).items()}
        return list(lines) + [f"{cid.get(n, n)} is in the {by[n]} hand and is not what this step works on. It counts with the step all the same: at the end it is still in a hand, or it stands or lies as it should "
                              f"where a hand set it down, let go at most {DOWN_MM:.0f} mm over what is under it. Fallen further, tipped over or on the floor: the step is not done (DROPPED)." for n in names if n in by]
    except Exception:  # noqa: BLE001 - a line of facts
        return lines
