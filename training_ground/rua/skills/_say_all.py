"""HOST2_SAY_ALL=1 (default 0: every line as before): three lines of the start facts said more than was measured, or less.  One switch; read by the simulator (the third also by the driver's text).
1 "nothing within 400 mm in any direction": eight thin lines at one height.  In 3 of 9 first messages with a way-in line the same message named a nearer thing that stood between them (a tool stand 152 mm off).
  Now the nearest thing in each eighth of the circle, over the thing's height; the words say so.
2 "On its way there the leaf does not meet the robot's body": arms and hands are left out of that (door/swing.py body_hits) and nothing said it.  Now it is said whether they stand in its way.
3 [target] of a place held as now the hand cannot get to: "it stands clear with the base centre 45 mm higher: once the right hand is at [..]", without the facts' "(no way to it was found ..)".  The hand was
  sent there, did not start, and opened where it was (icp k 18: on the floor).  Now the line has it.
Measured facts only: no advice, no judge."""
from __future__ import annotations

import math
import os

import numpy as np

STEP_DEG = 2.5                # between two lines: 17 mm apart at 400 mm
LEVEL_M = 0.030               # at most so far between two heights ..
LEVELS = 9                    # .. and no more heights than this
FOOT_M = 0.020                # not under this height over a thing's foot (what it stands on has rims and lips); of a flat thing a quarter of its height
NO_WAY = " (no way to it was found from where that hand was as the step began)"


def on() -> bool:
    return os.environ.get("HOST2_SAY_ALL", "0") == "1"


def further_on() -> bool:
    """HOST2_SAY_FURTHER=1 (12-25 an earlier check for the project; default 0 = as before; needs HOST2_SAY_ALL=1): the free-space line also names what stands behind or over the nearest thing of an eighth.
    What was wrong: each eighth names one thing, the nearest at any height.  A pair of tweezers stands in the tool rack behind the jar of a recap (Parr k 33): the rack is a little nearer, low, so the rack
    was named and the tweezers never; the hand that turned the cap met them in 18 calls of 4 tries.
    The rule, for every thing and room: whatever a level line meets FIRST (nothing before it at that height), within HAND_M of the wall, and that the line does not name yet."""
    return os.environ.get("HOST2_SAY_FURTHER", "0") == "1"


HAND_M = 0.140                # so far a hand's part stands out from the thing it holds: the longer of the two robots' (H2 spec.THUMB_OUT_OPEN_POWER_M); the G1-D's middle finger met those tweezers 100 mm from the jar's wall

CAP_ON_MM = 20.0              # a cap and its vessel this near each other in one eighth are one thing (a cap on its bottle: 13 mm nearer than the bottle at the 100 mL ones, 14 mm farther at the standards)


def further(near, side) -> list:
    """Pure.  near: {direction: {body: mm}} of all that a line met first in that eighth; side: what the line names, [(direction, (mm, body) | None)].  -> [(direction, (mm, body))], each thing once, where it is nearest."""
    from rua.host2.manual import agent_facts
    said = [(n, agent_facts(r[1]), r[0]) for n, r in side if r is not None]
    own = lambda who: who.removesuffix("_cap")                                                    # noqa: E731
    out = []
    for mm, n, body in sorted((mm, n, body) for n, b in near.items() for body, mm in b.items() if mm <= 1e3 * HAND_M):
        who = agent_facts(body)
        if any(who == w or m == n and own(who) == own(w) and abs(d - mm) <= CAP_ON_MM for m, w, d in said):
            continue
        said.append((n, who, mm))
        out.append((n, (mm, body)))
    return out


def further_words(rows) -> str:
    """'; behind or over these, at a height where nothing stands before it: +x 81 mm (tool_tweezers_fume_hood)'; '' when there is nothing"""
    from rua.host2.manual import agent_facts
    return "; behind or over these, at a height where nothing stands before it: " + ", ".join(f"{n} {mm:.0f} mm ({agent_facts(b)})" for n, (mm, b) in rows) if rows else ""


def heights(lo, hi) -> list:
    """0..1 on the way from a thing's foot to its top (points lo, hi): where the level lines go out."""
    h = float(np.linalg.norm(np.asarray(hi, float) - np.asarray(lo, float)))
    if h < 1e-6:
        return [0.0]
    a = min(FOOT_M / h, 0.25)
    b = 1.0 - min(0.005 / h, 0.25)
    n = max(2, min(LEVELS, 1 + math.ceil((b - a) * h / LEVEL_M)))
    return [a + (b - a) * i / (n - 1) for i in range(n)]


def around(inner, T_world_base, top_w, mid_w, r, skip_names, near=None) -> tuple:
    """([(direction, (mm, body) | None)] as rua/isaac/clearance.py measure gives them under "side", but the nearest thing of each whole eighth of the circle at every one of the heights; how far over the
    thing's lower end the lowest is (m)).  near (a dict; further_on()): filled with {direction: {body: mm}}, every body that is the first on a line."""
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB

    o, Rb = np.asarray(OB.env_origin(inner), float), np.asarray(T_world_base, float)[:3, :3]
    top, mid, skip = np.asarray(top_w, float), np.asarray(mid_w, float), CL._skip(inner, skip_names)
    lo = 2.0 * mid - top                                           # the middle told is the middle of what is free: of a tube in a rack the part over the rack
    at, half = heights(lo, top), 0.5 * 45.0
    out = []
    for name, deg in CL.DIRS:
        best = None
        for k in range(int(round(45.0 / STEP_DEG))):
            a = math.radians(deg - half + (k + 0.5) * STEP_DEG)
            d = Rb @ np.array([math.cos(a), math.sin(a), 0.0])
            d[2] = 0.0
            d /= np.linalg.norm(d) or 1.0
            for t in at:
                if near is None and best is not None and best[0] <= 0.0:  # it starts inside a wall: nothing is nearer, and PhysX refuses a ray of length 0 with an error line
                    break
                reach = CL.SIDE_REACH_M if best is None else best[0]
                h = CL.first_other(CL._rays(lo + t * (top - lo) + d * (float(r) + CL.START_GAP_M) + o, d, reach if near is None else max(reach, HAND_M)), skip)
                if near is not None and h is not None:
                    b = near.setdefault(name, {})
                    b[h[1]] = min(b.get(h[1], 1e9), round(h[0] * 1e3, 0))
                if h is not None and (best is None or h[0] < best[0]):
                    best = h
        out.append((name, None if best is None else (round(best[0] * 1e3, 0), best[1])))
    return out, at[0] * float(np.linalg.norm(top - lo))


def level_words(foot_m, mid_h_mm, half_m) -> str:
    """what the brackets of the line say: which part of the circle and of the height was looked at"""
    lo = None if mid_h_mm is None else float(mid_h_mm) + 1e3 * (float(foot_m) - float(half_m))
    return "the nearest thing in each eighth of the circle, " + ("over its height" if lo is None else f"at every height from {lo:.0f} mm above its base to its top")


# ------------------------------------------------------------------------------------------------- a door's leaf and the robot's arms
def limb(link: str) -> str:
    """'left_hand_thumb_2_link' -> 'the left hand'; 'right_elbow_link' -> 'the right arm'"""
    side = next((s for s in ("left", "right") if s in link), "")
    return f"the {side} {'hand' if 'hand' in link else 'arm'}".replace("  ", " ")


def limbs_line(part, v, goal, hits, skip, body_free=True) -> str:
    """' Of the arms and hands, where they are now, it would meet ..' for behind the sentence about the robot's body; '' when it cannot be asked.  hits: swing.body_hits with nothing left out; skip: what the sentence before leaves out."""
    from rua.skills.door import swing as SW

    if hits is None:
        return ""
    met = {}
    for side in ("left", "right"):
        share, at, what = SW.free_way(part, v, goal, lambda c, R, h, s=side: [n for n in hits(c, R, h) if s in n and any(w in n for w in skip)])
        if share is None:
            return ""
        if share < 1.0:
            met[side] = (float(at), str(what))
    if not met:
        return " Nor does it meet the arms and hands where they are now." if body_free else " The arms and hands, where they are now, are not in its way."
    say = [f"{limb(w)}" + (" at once" if abs(a - v) < 1e-6 else f" once it has come to {1e3 * a:.0f} mm" if part.slide else f" once the leaf has turned to {math.degrees(a):.0f} deg") for a, w in (met[s] for s in ("left", "right") if s in met)]
    return " Of the arms and hands, where they are now, it would meet " + " and ".join(say) + "."
