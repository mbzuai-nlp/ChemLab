"""HOST2_LEFT_BEHIND=1 (default 0): the line of a move says that the thing its fingers gripped when it began did not come with the hand; the line of a
pick's closing on a thing that still stands says which digits are on it, how much of its weight the hand carries, and how often a lift from such a grip left it behind.

A closing on a thing that still stands ends "its fingers grip X, which something else still carries"; 129 of the 329 straight lifts right after it (run3) left X where it was or let it fall,
and the lift's own line did not say so: held_loss.py (HOST2_HELD_LOSS) speaks of what a hand HELD, with nothing else under it."""
from __future__ import annotations

import math
import os

ENV, WENT_M = "HOST2_LEFT_BEHIND", 0.020            # a hand that went less far has not left it


LEGS = "HOST2_LEGS_SAID"


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def legs_on() -> bool:
    """HOST2_LEGS_SAID=1 (12-25 an earlier check for the project; default 0 = as before; needs HOST2_LEFT_BEHIND=1): "X did not come with it" is said of every move it is true of.
    What was wrong (question round on an earlier version, 14 lost carries of an NMR tube's cap: 13 of the caps lay at their clamp still, 1 to 52 mm from where they had been gripped; 10 of the 14 answers did not say
    it).  (1) 9 of the 10: a carry onto the mouth is played in parts (rua/skills/recap/above.py) and only the last part's answer was handed on: its first part had found it.  (2) 1 of the 10: the hand
    had risen 18 mm, less than WENT_M.  Now: the parts' findings about things go into the whole move's answer, a hand has left a thing from ALONG_M on, and the line says how far the thing is now from
    where it was when the call began.  Not when in the call it was left: nobody measures that."""
    return os.environ.get(LEGS, "0") == "1"


def _bare(n) -> str:
    return str(n).removesuffix("_cap")


def _grip(sess, h):
    n = sess.ad.gripped(sess.bs, h)
    return str(n) if n else None


ALONG_M = 0.015


def _to(sess, n, at) -> list | None:
    """HOST2_ONE_WORD: from the hand's grip point to the thing.  A cap lifted 200 mm by a hand that pressed on it from one side only at the lift's end "did not come with it", and stood on
    the bottle's mouth, where the next move had carried it, in the same feedback (run4 slot24 k267; 1 of 99 such lines)."""
    from . import one_word as OW
    if not OW.on():
        return None
    try:
        return [float(c) - g for c, g in zip(sess.inner.pose(n)[0], at)]
    except Exception:  # noqa: BLE001 - no reading: said by the grip alone, as before
        return None


def _pair(sess, h):
    """HOST2_ONE_WORD: the vessel whose glass and cap this hand has between thumb and fingers (cap_and_glass.py).  The [state] says so, the policy lifts, and in run4 the vessel came
    along in 1 of 12 such lifts: of the other 11 no line said that it had stayed (slot20 k148: six turns of circles drawn with an empty hand)."""
    from . import cap_and_glass as CG
    from . import one_word as OW
    return CG.each_on(sess, h).get("one_piece") if OW.on() else None


def before(sess, a) -> dict | None:
    """{"thing", "at"}: what the hand that is about to move grips without holding it alone, and where the hand is."""
    if not on() or a.get("control") != "move" or a.get("hand") not in ("left", "right"):
        return None
    try:
        n = _grip(sess, a["hand"])
        if n is None and not sess.ad.holding(sess.bs, a["hand"]):
            n = _pair(sess, a["hand"])
        if n is None or sess.ad.holding(sess.bs, a["hand"]):                              # (held alone: held_loss.py)
            return None
        at = [float(c) for c in sess.ad.grasp_w(sess.bs, a["hand"])]
        was = {"thing": n, "at": at, "to": _to(sess, n, at)}
        if legs_on():
            was["p"] = _place(sess, n)
        return was
    except Exception:  # noqa: BLE001 - a fact for the feedback line, never the end of a motion
        return None


def _place(sess, n) -> list | None:
    try:
        return [float(c) for c in sess.inner.pose(n)[0]]
    except Exception:  # noqa: BLE001 - a thing without a place of its own
        return None


def moved_mm(sess, was) -> int | None:
    """How far the thing left behind is now from where it was when the call began (before()); None: not known, or without the setting."""
    p = (was or {}).get("p") if legs_on() else None
    now = _place(sess, was["thing"]) if p else None
    return None if now is None else round(1e3 * math.dist(p, now))


def began(sess, a) -> dict | None:
    """{"thing", "p"}: what the hand of this move has between its fingers as the whole move begins, held alone or not, and where that is (for a move that is played in parts)."""
    if not legs_on() or a.get("hand") not in ("left", "right"):
        return None
    try:
        n = _grip(sess, a["hand"]) or sess.ad.holding(sess.bs, a["hand"])
        return {"thing": str(n), "p": _place(sess, n)} if n else None
    except Exception:  # noqa: BLE001 - a fact for the feedback line, never the end of a motion
        return None


def after(sess, a, was) -> str | None:
    """The thing that is in no hand now, the hand having gone on."""
    if was is None:
        return None
    try:
        at = [float(c) for c in sess.ad.grasp_w(sess.bs, a["hand"])]
        if math.dist(was["at"], at) < (ALONG_M if legs_on() else WENT_M):
            return None
        if was.get("to") and (now := _to(sess, was["thing"], at)) and math.dist(was["to"], now) < ALONG_M:      # between the digits or on them, gripped by the rule or not: it came along
            return None
        has = {_bare(n) for h in sess.ad.hands(sess.bs) for n in (_grip(sess, h), sess.ad.holding(sess.bs, h), _pair(sess, h)) if n}
        return None if _bare(was["thing"]) in has else was["thing"]
    except Exception:  # noqa: BLE001
        return None


def say(a, out, thing=str) -> str:
    n = out.get("left_behind")
    mm = out.get("left_mm")                                    # (HOST2_LEGS_SAID)
    far = "" if mm is None else ": it is where it was then" if mm < 1 else f": it is {mm} mm from where it was then"
    if n and out.get("left_late"):                             # it came along in the first part of the move and not in a later one
        return f"; {thing(n)} came along part of the way and is not between the {a.get('hand')} hand's fingers any more" + ("" if mm is None else f": it is {mm} mm from where it was when this call began")
    return f"; {thing(n)}, which the {a.get('hand')} hand's fingers {'had between them' if 'one_word' in out else 'gripped'} when this call began, did not come with it{far}" if n else ""


# straight lifts (30 mm or more) as the first call after such a grip, 1,052 of the trained model's picks (run2 from round 30, pair test, exams, run3): {digits on it: (left behind, of)}.
# The force of the second digit says little: left behind 60 % of the time below 0.3 N, 43 % at 5 to 10 N.
LEFT = {2: (312, 636), 3: (84, 416)}


def _counted(sess) -> bool:
    """the counts "in earlier runs" (here, grip_slant.py, grip_narrow.py) are of the first body's lifts.  A body whose hand they are not says so (LIFTS_COUNTED = False in
    rua/bodies/<body>/closing.py): then what the digits do now is told, no count."""
    from rua.skills import _facts as F

    return bool(getattr(F.closing(sess), "LIFTS_COUNTED", True))


def grip(sess, a, out) -> dict | None:
    """{"thing", "on": [digits], "share"} for a pick's closing whose thing something else still carries."""
    if not on() or a.get("control") != "hand" or (sess.step or {}).get("verb_class") != "pick" or out.get("holding"):
        return None
    try:
        n = _grip(sess, a["hand"])
        if n is None:
            return None
        d = [k for k, v in (out.get("stopped_on") or {}).items() if v and _bare(v) == _bare(n)]
        g = {"thing": n, "on": d, "share": round(min(1.0, max(0.0, float(sess.bs.lifted_share(_bare(n))))), 2), "counted": a.get("value") == -1 and "thumb" in d and _counted(sess)}
        try:                                                         # HOST2_GRIP_SLANT: how far off level the digits press on it
            from . import grip_slant as _GS

            s = _GS.of(sess, n, d, out)
        except Exception:  # noqa: BLE001 - without that number, as before
            s = None
        try:                                                         # HOST2_GRIP_NARROW: digits much closer together than the thing is wide
            from . import grip_narrow as _GN

            w = _GN.of(sess, out, _bare(n)) if g["counted"] and len(d) >= 2 and _bare(n) == _bare((sess.ctx or {}).get("container")) else None
        except Exception:  # noqa: BLE001 - without that number, as before
            w = None
        o = None
        if os.environ.get("HOST2_GRIP_WIDE", "0") == "1":              # digits much wider apart than the thing is wide: it is held by an end or a corner
            try:
                from . import grip_wide as _GW

                o = _GW.of(sess, out, _bare(n)) if g["counted"] and len(d) >= 2 and _bare(n) == _bare((sess.ctx or {}).get("container")) else None
            except Exception:  # noqa: BLE001 - without that number, as before
                o = None
        try:                                                         # HOST2_GRIP_ORDER: the count of a thing this wide in this hold, not of all things
            from rua.skills import _grip_order as _GO

            c = _GO.own(sess, a, _bare(n)) if g["counted"] and len(d) >= 2 else None
        except Exception:  # noqa: BLE001 - without that number, as before
            c = None
        return {**g, **({"slant": s} if s else {}), **({"narrow": w} if w else {}), **({"wide": o} if o else {}), **({} if c is None else {"own": c})}
    except Exception:  # noqa: BLE001 - a fact for the feedback line
        return None


def grip_words(out, weight=True) -> str:
    """weight=False (HOST2_ONE_WORD): the hand's own words before it have said how much of the weight it carries."""
    g = out.get("grip")
    if not g:
        return ""
    s = f" ({', '.join(g['on'])} on it)" if g["on"] else ""
    n = LEFT.get(len(g["on"])) if g.get("counted") else None          # (counted for closings to the end with the thumb on it: an earlier check)
    if g.get("wide"):                                                # HOST2_GRIP_WIDE: these are lost in any hold; one count, not two
        from . import grip_wide as _GW

        n, more = None, _GW.words(g["wide"])
    elif "own" in g and not g.get("narrow"):                           # HOST2_GRIP_ORDER: one count, of this thing's width and this hold; where there is none, no count of all things together but of a steep grip
        from rua.skills import _grip_order as _GO

        n, more = None, _GO.reply(g["own"], g.get("slant"), len(g["on"]))
    elif g.get("narrow"):                                              # HOST2_GRIP_NARROW: these are lost at any angle; one count, not two
        from . import grip_narrow as _GN

        n, more = None, _GN.words(g["narrow"])
    elif g.get("slant"):                                             # HOST2_GRIP_SLANT: the count for grips pressed like this one, in place of the one for all
        from . import grip_slant as _GS

        n, more = None, _GS.words(g["slant"], len(g["on"]), g.get("counted"))
    else:
        more = ""
    w = "all of its weight now, and something else still presses on it" if g["share"] >= 0.9 else f"{100 * g['share']:.0f} % of its weight now"
    return s + (f": the hand has {w}" if weight else "") + (f"; in earlier runs {n[0]} of {n[1]} straight lifts from a grip with {len(g['on'])} digits on the thing left it behind" if n else "") + more
