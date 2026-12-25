"""HOST2_PLUNGER_HAND (asked for by an earlier check; stricter only; default 0 = as before).

What was wrong.  The lab took a draw and a release with the hand anywhere on the pipette.  The thumb works the plunger from the handle (its button stands on the handle's top); a hand on the bare shaft
below it reaches no button.  Counted draws and releases with the grip point below the handle: run5 18 of 192 (15 of them 190 to 198 mm over the tip, where the helper gave the 10 mL pipette into the hand), run6 7 of 451 (237 to 275 mm over the
tip's end, the 10 mL handle begins at 280); a 1 mL pipette none.
What counts now (1).  actuate(.., 'draw' | 'release') of a pipette in a hand whose grip point is below the handle's lower end is refused: the thumb is not pressed, nothing is drawn or let out, and the
answer says where the hand is and where the handle begins, the numbers the step's text has for the holds.  A hand beside the pipette, no tool, another tool: as before.  Nothing is looser."""
from __future__ import annotations

import os

SLACK_M = 0.002          # the grip point is told to the millimetre


def on() -> bool:
    return os.environ.get("HOST2_PLUNGER_HAND", "0") == "1"


def handle_from(tool_) -> float | None:
    """The height of the handle's lower end over the pipette's end, m; None: a tool without one"""
    p = ((getattr(tool_, "spec", None) or {}).get("parts") or {}).get("handle")
    if p is None:
        return None
    kind, c, s = p
    return float(c[2]) - 0.5 * float(s[1] if kind == "cyl" else s[2])


def grip_over_end(sess, tu, hand) -> float:
    """How far over the pipette's end, along it, the hand's grip point is, m"""
    from rua.host2 import scene as SC

    o0 = SC.env_origin(sess.inner)
    _grip, end, axis, _q = tu.tool_now()
    g = [float(a) - float(b) for a, b in zip(sess.ad.grasp_w(sess.bs, hand), o0)]
    n = sum(float(c) ** 2 for c in axis) ** 0.5
    return sum((a - float(b)) * float(c) for a, b, c in zip(g, end, axis)) / n


def with_it(sess, name) -> list:
    """The hands that have this tool as the lab counts it (host2/session.py held): held, or gripped while something else still carries it (12-24: its tip rested on the glass it was no longer
    "held", and this rule looked away)."""
    has = [h for h in sess.ad.hands(sess.bs) if sess.ad.holding(sess.bs, h) == name]
    return has or [h for h in sess.ad.hands(sess.bs) if sess.ad.gripped(sess.bs, h) == name]


def refusal(sess, tu, a) -> dict | None:
    """What actuate answers when the hand that holds the pipette is not on its handle; None: it goes on as before."""
    if not on() or getattr(tu, "verb", None) != "pipette" or getattr(tu, "error", None) or a.get("tool") != getattr(tu, "name", None):
        return None
    try:
        low = handle_from(tu.tool)
        has = with_it(sess, tu.name)
        if low is None or not has:
            return None
        if a["hand"] not in has:                                 # the lab counts a tool in ANY hand: a draw asked of the empty hand went past this rule
            return {"control": "actuate", "status": "refused", "reason": "NOT_IN_THAT_HAND", "steps": 0,
                    "message": f"{tu.name} is in the {has[0]} hand, not in the {a['hand']} hand: nothing was {'drawn' if a.get('action') == 'draw' else 'let out'}"}
        at = grip_over_end(sess, tu, a["hand"])
    except Exception as exc:  # noqa: BLE001 - a scene that cannot say: as before, but it is written down
        print(f"[plunger] {type(exc).__name__}: {exc}"[:200], flush=True)
        return None
    if at >= low - SLACK_M:
        return None
    did = "drawn" if a.get("action") == "draw" else "let out"
    return {"control": "actuate", "status": "refused", "reason": "HAND_NOT_ON_THE_HANDLE", "steps": 0,
            "message": f"the {a['hand']} hand holds {tu.name} {1e3 * at:.0f} mm above the tip's end, on its shaft; its handle, from where the thumb reaches the plunger, begins {1e3 * low:.0f} mm above it: nothing was {did}"}
