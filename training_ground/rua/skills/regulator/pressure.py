"""(12-24 noon: is the reading judged, or only the movement?): HOST2_REG_PRESSURE; default 0 = as before.

What was wrong.  "Set the regulator of cyl_h2_1 to 10bar" was done after 72 deg of the knob: 36 of run5's 36 done ones ended at 78 to 109 deg = 0.4 to 0.6 bar, not one over 0.7.  "To 0bar" was done after
72 deg back: 26 of 44 still stood 6 to 25 deg off the stop.  The next steps charge the vessel through that regulator.
What is asked now, by the reading.
  a pressure   the outlet stands within half a mark (0.25 bar) of the asked one, true value (the band; reg_gauge.proposed_done_needle).  The maker prints no accuracy; marks every 0.5 bar and
               5 turns = 10 bar are the asset contract's (reg_gauge.py E1, E4): 10 bar = the knob at 1755 to 1800 deg, 2 bar = 315 to 405.
  0 bar        the knob is backed off to its stop, within the 5 deg the valve's own wheel has (valve/judge.py SHUT_RAD), however far it had to turn; the maker's words: anti clockwise all the way to stop.
1: 0 bar only; a pressure stays at 72 deg (14:15: by hand a regrip gains 130 to 290 deg an answer, 10 bar is 1755).  2: a pressure too where the gauge can show it, i.e. with the cylinder's valve off its
seat; with the valve shut both gauges stand at 0 and the step stays as it was (lab 5 sets the regulator before it opens the valve: the order is the project's).  3: with the valve shut too: then the setting counts, the pressure this knob gives once the valve is open.
Where it is looser than before: "to 0bar" begun with the knob between 5 and 77 deg asked 72 deg that were not there; now it asks the way to the stop.  Begun at the stop it stays as it was."""
from __future__ import annotations

import math
import os
import re

ENV = "HOST2_REG_PRESSURE"
MODE = int(os.environ.get(ENV, "0") or 0)
STOP_DEG = 5.0                              # the knob is backed off this near its stop: the band a shut valve has
_ASKED: dict = {}                           # {cylinder: bar} of the last regulator verb the helper was asked for (state.set_start writes the joint)


def bar_of(args) -> float | None:
    """The pressure a regulator verb asks: ["cyl_h2_1", "10bar"] -> 10.0; words for backing off -> 0.0; None: no number."""
    for x in [str(a).strip().lower() for a in list(args or [])[1:]]:
        if m := re.match(r"([0-9]+(?:\.[0-9]+)?)\s*(?:bar)?$", x):
            return float(m.group(1))
        if x in ("off", "back", "backoff"):
            return 0.0
    return None


def goal(asked, valve_deg, mode=None) -> dict | None:
    """Where the knob has to stand (deg) for the asked pressure: {"lo", "hi", "at"}; None: this step stays as it was."""
    from rua.host2 import reg_gauge as RG

    mode = MODE if mode is None else mode
    if not mode or asked is None:
        return None
    if asked <= 0.0:
        return {"lo": 0.0, "hi": STOP_DEG, "at": 0.0}
    if mode < 2 or mode < 3 and not valve_deg > RG.SHUT_DEG:
        return None
    if asked > RG.OUT_MAX_BAR + RG.NEEDLE_TOL_BAR:
        return None                         # more than this regulator gives: as before
    t = RG.NEEDLE_TOL_BAR
    return {"lo": RG.knob_deg_for(asked - t), "hi": RG.knob_deg_for(min(asked + t, RG.OUT_MAX_BAR)), "at": RG.knob_deg_for(asked)}


def _now(inner, cid):
    from matterix_tasks.chemlab_embodied import cyl_valve_head as CVH

    k, v = CVH.joint_value(inner, cid, "knob"), CVH.joint_value(inner, cid, "handwheel")
    return None if k is None or v is None else (math.degrees(k), math.degrees(v))


def here(inner, ctx) -> dict | None:
    """The goal of the step that runs, with where the knob stood when it began; None: as before.  Whether the valve is open is looked at now: a hand may open it in this step."""
    if not MODE or (ctx or {}).get("reg_bar") is None or (ctx or {}).get("joint0") is None or (n := _now(inner, ctx.get("cylinder"))) is None:
        return None
    g, v0 = goal(ctx["reg_bar"], n[1]), math.degrees(ctx["joint0"])
    if g is None or (ctx["reg_bar"] <= 0.0 and v0 <= STOP_DEG):          # backed off already when the step began: as before
        return None
    up = 1 if v0 < g["lo"] else -1
    return dict(g, v0=v0, now=n[0], valve=n[1], up=up, need=max(1.0, g["lo"] - v0 if up > 0 else v0 - g["hi"]))


def judge(inner, ctx, r) -> dict:
    """The valve pack's read-out of the knob, with the asked reading in place of the 72 deg."""
    h = here(inner, ctx) if r.get("part") == "knob" and r.get("code") != "NO_PART" else None
    if h is None:
        return r
    from rua.host2 import reg_gauge as RG

    a, v = float(ctx["reg_bar"]), h["now"]
    ok = h["lo"] - 1e-6 <= v <= h["hi"] + 1e-6
    turned = (v - h["v0"]) * h["up"]
    past = not ok and (v > h["hi"] if h["up"] > 0 else v < h["lo"])
    code = "OK" if ok else "WRONG_WAY" if turned < -5.0 else "TURNED_PAST" if past else "TURN_SHORT"
    gives = min(RG.OUT_MAX_BAR, v * RG.BAR_PER_DEG)
    out = dict(r, success=ok, code=code, sense=h["up"], need_deg=round(h["need"], 1), asked_bar=a, set_bar=round(gives, 2), outlet_bar=round(RG.outlet_bar(v, h["valve"]), 2), goal_deg=[round(h["lo"]), round(h["hi"])],
               progress=1.0 if ok else round(max(0.0, min(0.999, turned / h["need"])) if not past else 0.9, 3))
    out.pop("message", None)
    if not ok:
        out["message"] = (f"the knob stands {v:.0f} deg from its stop; backed off is {STOP_DEG:g} deg or less" if a <= 0.0 else
                          f"the regulator is set to {gives:.2f} bar; asked {a:g} bar, within {RG.NEEDLE_TOL_BAR:g} bar")
    return out


def asked_words(inner, ctx) -> str | None:
    """What the step asks, in place of "at least 72 deg"; None: the sentence as it was."""
    if (h := here(inner, ctx)) is None:
        return None
    from rua.host2 import reg_gauge as RG

    if ctx["reg_bar"] <= 0.0:
        return f"Asked: backed off, the knob within {STOP_DEG:g} deg of its counter-clockwise stop (0 deg)"
    shut = "" if h["valve"] > RG.SHUT_DEG else "; the cylinder's valve is shut, so the outlet gauge stays at 0 until it is opened, and the knob's own setting counts"
    return (f"Asked: the outlet pressure set to {ctx['reg_bar']:g} bar, within {RG.NEEDLE_TOL_BAR:g} bar: the knob between {h['lo']:.0f} and {h['hi']:.0f} deg "
            f"(one whole turn clockwise is {360.0 * RG.BAR_PER_DEG:g} bar more){shut}")


def rule() -> str | None:
    """The success rule's words, in place of the 72 deg."""
    if not MODE:
        return None
    from rua.host2 import reg_gauge as RG

    if MODE < 2:
        return (f"Success: a regulator set to 0 bar has its knob backed off to within {STOP_DEG:g} deg of its counter-clockwise stop; one set to a pressure has had its knob turned at least 72 deg "
                "clockwise seen from the front since the step began (TURN_SHORT; WRONG_WAY: more than 5 deg the other way; NO_PART: the cylinder has no such part in this scene).")
    s = (f"Success: a regulator set to 0 bar has its knob backed off to within {STOP_DEG:g} deg of its counter-clockwise stop; one set to a pressure gives that pressure within {RG.NEEDLE_TOL_BAR:g} bar "
         "(TURN_SHORT, TURNED_PAST; WRONG_WAY: more than 5 deg the other way; NO_PART: the cylinder has no such part in this scene).")
    return s if MODE > 2 else s + (" While the cylinder's valve is shut the gauges show nothing: there a pressure is done when the knob has turned at least 72 deg clockwise "
                                        "seen from the front since the step began.")


def start_rad(cid, was, valve_deg) -> float | None:
    """Where the helper leaves the knob for a pressure it was asked to set (state.set_start); None: a quarter turn, as before."""
    a = _ASKED.get(cid)
    g = goal(a, valve_deg) if a else None
    return None if g is None else math.radians(g["at"])
