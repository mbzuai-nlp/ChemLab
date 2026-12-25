"""HOST2_NOT_OPENED=1 (default 0): a call that lost a thing says when the hand did not open.

A hand carries a tool into its stand, or a tube into its clamp; what stands there now bears it, the lab reads "in no hand" and the call said "reached; the left hand no longer holds tool_pipette10_analysis,
which it held when this call began", the state "holding nothing", the target line "in its stand".  The fingers are still closed round it.  The next steps of the room can read it as held again, with nothing
done in between.  Counted over run5 and run6 to round 6: 10 placements and tool returns stood done with a hand that was never opened and were ended by done(): 6 counted and 4 did not (run6
slots 7 and 16, TOOL_NOT_RETURNED; slot 41, STILL_HELD; run5 slot 46, TOPPLED).
Now that sentence goes on: "; this call did not open that hand, its fingers are to 3 mm as far apart as when they held it (37 mm)".  Measured on the host: the hand's opening before and after the call, no more
than STILL_MM apart (session.TOOL_STILL_M: the fingers have not moved).  Not said of a hand that closed further, as one does whose thing has fallen out, nor of a thing that now lies more than
SAME_MM from where that hand would have it (18:08: 7 of 17 such calls of run6, tubes and small caps that slid out and lie 60 mm and more away: true, and of no use).  No verdict, no reading of the lab is touched.
(run6 round 22, slot 59, a pipette back in its stand): the stand drew the tool in and pushed the shut fingers from 25 to 59 mm apart, they closed again and pulled it 4.5 mm out; nothing
was said, for the fingers had moved.  So also what the hand was last TOLD counts (session.shape_cmd: -1 = close until the fingers stop): told to close, never told to open, and no nearer together than
when it held the thing: "; this call did not open that hand: it was last told to close, its fingers are 59 mm apart (25 mm when they held it)".  Value 2 asks the same.

HOST2_NOT_OPENED=2 (17:25: "a person has let go only when the fingers are open"; for the third change): 1, and the verdict.  A place, pipette, scrape, uncap, recap or swirl that would count is
not done while a thing it had in a hand is still between fingers that have not opened since: the hand's opening is within STILL_MM of what it was then and the thing is no more than SAME_MM from where that hand,
as it stands now, would have it if it still held it as at the beginning of the call that lost it (a clamp or a stand draws a thing up to its tolerance into its place; a cap that fell out of shut fingers, a
hand drawn away from what stands there: farther) and a finger of that hand touches it now.  The touch: the opening alone cannot tell a held thing from fingers shut on nothing: those read
0 to 36 mm in power, 0 to 27 in pinch, 9 to 10 in tip, 0 to 6 in nip (closing.py's own arcs), a held NMR tube 2, a pipette 37.  A body that cannot say what its fingers touch: the lab's verdict stays.
The code is the one the step has for a thing in the hand.  It only ever takes a counted step away.  The same sentence stands in the step's rule (rule()) and, while it is so, behind the [target] line (line())."""
from __future__ import annotations

import math
import os

ENV = "HOST2_NOT_OPENED"
STILL_MM = 3.0
SAME_MM = 40.0                                     # run6 slot 41: the clamp drew the tube 17 mm in; the widest stand takes a tool within 25 mm, a clamp a tube within 40
CODES = {"place": "STILL_HELD", "pipette": "TOOL_NOT_RETURNED", "scrape": "TOOL_NOT_RETURNED", "uncap": "CAP_IN_HAND", "recap": "STILL_HELD", "swirl": "STILL_HELD"}


def on() -> bool:
    return os.environ.get(ENV, "0") in ("1", "2")


def judged() -> bool:
    return os.environ.get(ENV, "0") == "2"


def code_of(verb_class, thing) -> str:
    return "CONTAINER_MOVED" if verb_class == "uncap" and not str(thing).endswith("_cap") else CODES[verb_class]      # uncap's own word for a container that is in a hand at the end


def rule(verb_class) -> str:
    """One sentence for the step's rule; "" below 2."""
    return f" Out of the hand means that the hand has opened: a thing still between fingers that have not opened since they held it, and touched by one of them, is in the hand ({CODES[verb_class]})." if judged() and verb_class in CODES else ""


def told_shut(sess, h) -> bool:
    """the last order this hand had was to close until its fingers stop; asked of a hand that held a thing as the call began, so no order in this step at all (the helper, or the step before, gave it the
    thing: an earlier check) is that too; an order without an opening, one joint by joint (fingers()), or nothing known: no"""
    v, told = (getattr(sess, "shape_cmd", None) or {}).get(h), getattr(sess, "hand_told", None)
    if (told or {}).get(h) == "fingers":
        return False
    return float(v) <= -1.0 if v is not None else told is not None and h not in told


def before(sess, had) -> dict:
    """{hand: its opening in mm} of the hands that hold a thing as the call begins; value 2: and how each lies in its hand (sess.ctx)"""
    if not on():
        return {}
    if had and getattr(sess, "ctx", None) is not None:
        sess.ctx["not_opened_hold"] = {h: hold for h, n in had.items() if (hold := _hold(sess, h, n)) is not None}
    wide = {h: w for h in had or {} if (w := _wide(sess, h)) is not None}
    if wide and getattr(sess, "ctx", None) is not None:
        sess.ctx["not_opened_wide"] = wide
    return wide


def regrips(out) -> bool:
    """A turn in more grips than one opened and closed the hand by itself."""
    return int((out or {}).get("grips") or 0) > 1


def after(sess, gone, wide0, out=None) -> dict:
    """{hand: mm} of the hands that lost their thing in this call and whose fingers stand where they stood; {hand: [mm then, mm now]} where they were pushed apart and the hand is still told to close"""
    if regrips(out):
        return {}
    was = (getattr(sess, "ctx", None) or {}).get("not_opened_hold") or {}
    res = {}
    for h in gone or {} if wide0 else ():
        w = _wide(sess, h) if h in wide0 else None
        if w is None or _away(sess, h, gone[h], was.get(h)):
            continue
        if abs(w - wide0[h]) <= STILL_MM:
            res[h] = round(w)
        elif w > wide0[h] and told_shut(sess, h):
            res[h] = [round(wide0[h]), round(w)]
    return res


def keep(sess, gone, still, out=None) -> None:
    """Value 2, at the end of a call: remember how the thing lies to the hand that did not open; forget a hand that has opened, or holds a thing, since."""
    if not judged() or sess.ctx is None:
        return
    mem = sess.ctx.setdefault("not_opened", {})
    if regrips(out):                                    # it opened by itself on the way, whatever it was told: only its opening counts from here
        for m in mem.values():
            m["shut"] = False
    for h in [h for h, m in mem.items() if h not in (still or {}) and not _as_then(sess, h, m)]:
        del mem[h]
    holds = sess.ctx.get("not_opened_hold") or {}
    for h in still or {}:
        if h in holds:
            mem[h] = {"thing": gone[h], "mm": _wide(sess, h), "hold": holds[h], "shut": told_shut(sess, h), "held_mm": (sess.ctx.get("not_opened_wide") or {}).get(h)}


def between(sess) -> dict:
    """{hand: {"thing", "mm"}} now: the hands that have not opened since they held a thing, with that thing still between their fingers"""
    out = {}
    for h, m in ((sess.ctx or {}).get("not_opened") or {}).items() if judged() else ():
        at = _hold(sess, h, m["thing"]) if _as_then(sess, h, m) else None
        if at is not None and 1e3 * math.dist(at, m["hold"]) <= SAME_MM and _touched(sess, h, m["thing"]):
            out[h] = {"thing": m["thing"], "mm": round(_wide(sess, h))}
    return out


def judge(sess, r):
    """The lab's read-out: a step that would count, with its thing still between closed fingers, does not."""
    v = (sess.step or {}).get("verb_class") if judged() else None
    if v not in CODES or not isinstance(r, dict) or not (r.get("success") or r.get("own_success")):
        return r
    try:
        b = between(sess)
    except Exception as exc:  # noqa: BLE001 - the lab's verdict as it is
        return dict(r, not_opened_error=f"{type(exc).__name__}: {exc}"[:200])
    if not b:
        return r
    h, m = next(iter(b.items()))
    out = dict(r, own_success=False, own_code=code_of(v, m["thing"]), not_opened=b, progress=min(0.9, float(r.get("progress") or 0.9)), message=f"the {h} hand has not opened since it held {m['thing']}, which is still between its fingers and touched by them")
    if "tool_docked" in r and m["thing"] == r.get("tool"):
        out.update(tool_held=True, tool_docked=False)
    if r.get("success"):
        out["success"], out["code"] = False, code_of(v, m["thing"])
    return out


def add(sess, now) -> None:
    """The host's reading behind the [target] line: not of a thing the line has in a hand already"""
    b = {h: m for h, m in between(sess).items() if m["thing"] not in (sess.ad.gripped(sess.bs, h), sess.ad.holding(sess.bs, h))}
    if b:
        now["not_opened"] = b


def line(now, called=str) -> str:
    """Behind the [target] line while it is so (value 2; the host puts now["not_opened"])"""
    return "".join(f"; the {h} hand has not opened since it held {called(m['thing'])}, which is still between its fingers ({m['mm']} mm apart) and touched by them" for h, m in ((now or {}).get("not_opened") or {}).items())


def _away(sess, h, thing, was) -> bool:
    """it lies farther from where that hand had it than a stand or a clamp draws a thing into its place; not known: no"""
    at = None if was is None else _hold(sess, h, thing)
    return at is not None and 1e3 * math.dist(at, was) > SAME_MM


def _as_then(sess, h, m) -> bool:
    w = _wide(sess, h)
    if w is None:
        return False
    return abs(w - m["mm"]) <= STILL_MM or bool(m.get("shut") and m.get("held_mm") is not None and told_shut(sess, h) and w >= m["held_mm"] - STILL_MM)


def _touched(sess, h, thing) -> bool:
    from . import seat_lift as SL
    if SL.finger_touch(sess.bs, (h,), thing):
        return True
    try:
        on = sess.bs.touching(h)                                 # the second body: {digit: the thing it presses on most}
        return isinstance(on, dict) and thing in on.values()
    except Exception:  # noqa: BLE001 - a body that cannot say
        return False


def _hold(sess, h, thing):
    """the thing's origin seen from the hand (its point and its turn), m; None: cannot be read"""
    from . import let_fall as LF
    try:
        at = sess.ad.to_action(sess.bs, [float(a) + float(b) for a, b in zip(sess.inner.pose(thing)[0], sess._o0())])      # the frame observe() gives the hands in
        xyz, q = LF._hands(sess)[h]
        return LF.rot((-q[0], -q[1], -q[2], q[3]), [float(a) - float(b) for a, b in zip(at, xyz)])
    except Exception:  # noqa: BLE001 - a thing the lab does not place, a body that does not say
        return None


def words(out, hand) -> str:
    mm = (out.get("not_opened") or {}).get(hand)
    if isinstance(mm, (list, tuple)):
        return f"; this call did not open that hand: it was last told to close, its fingers are {mm[1]} mm apart ({mm[0]} mm when they held it)"
    return "" if mm is None else f"; this call did not open that hand, its fingers are to {STILL_MM:.0f} mm as far apart as when they held it ({mm} mm)"


def _wide(sess, h):
    try:
        return 1e3 * float(sess.ad.opening(sess.bs, h))
    except Exception:  # noqa: BLE001 - a body without that reading: the sentence as before
        return None
