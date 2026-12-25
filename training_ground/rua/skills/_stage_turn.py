"""HOST2_STAGE_TURN=1 (default 0 = the words as before): the X-ray stage's channel takes the sample plate only with its long side along it, and the text says so in the hand's numbers.

run3 + run4, lab 3, k 235: 0 of 10 placings.  The start facts asked the hand's turn as it was handed over and 15 deg steps from it (20, 5, .. -70, -85, -101 deg) and said "no turn stands clear"; the only turn
that lets the plate in (-91 deg) was never asked and nowhere named.  Run3's six went in 20 deg askew and ended 20 mm short, run4's four with the turn they came with.  In the lab's own collision shapes the
right hand laid across stands clear at the seat from the lab's own standing place with the door at 69 deg, when it holds the plate 12 mm or more behind its middle; held at the middle (as it is handed over)
the first finger is 4 mm inside the end of the rail there, and clear from 8 mm before it on (xrdhold.py).

Said: the hand's turn with the long side along the channel, its place at the seat when it stands clear there, else how far before the seat it does and what stops it; and in the [target] line how far the long side
is turned off the channel.  The turn comes from the stage as it stands and the plate as it lies in the hand; facts, no judge, no motion, no robot named."""
from __future__ import annotations

import os

ENV = "HOST2_STAGE_TURN"
IN_M = -0.002            # at the seat: a hand less than 2 mm inside something there stops less than 2 mm before it (3 mm short is allowed)
BEFORE_M = (0.004, 0.006, 0.008, 0.010, 0.012, 0.015, 0.020, 0.030, 0.045)
SKEW_DEG = 2.0           # 1 mm of play on each side of a plate 50 mm long
OUT_MM = 33             # xrd_stage.OUT_M


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def off_deg(long_yaw, channel_yaw) -> float:
    """How far (deg, -90 .. 90) the plate's long side must be turned about the vertical to lie along the channel; its two ends are alike.  Angles in rad."""
    import math

    return (math.degrees(channel_yaw - long_yaw) + 90.0) % 180.0 - 90.0


def skew(inner, n) -> float:
    import math

    from rua.host2 import xrd_stage as XS

    R = XS._R(inner.pose(n)[1])
    return off_deg(math.atan2(R[1, 0], R[0, 0]), XS.channel_yaw(inner))


def find(gap, would, turns, way) -> dict | None:
    """{turn, short_m, gap_m, off, free, part, thing} of the turn at which the hand gets nearest to the seat: gap(turn, off) = its air (m; None: no pose) with the plate off (x, y) before its seat; way: the
    channel's direction (x, y); would(turn, off) = move()'s own answer there.  short_m 0: at the seat itself; gap_m: the air at the seat.  None: at no turn clear anywhere on the way in."""
    best = None
    for t in turns:
        g0 = gap(t, (0.0, 0.0))
        for s in (0.0,) + BEFORE_M:
            if best is not None and s >= best["short_m"]:
                break
            o = (-s * way[0], -s * way[1])
            g = g0 if s == 0.0 else gap(t, o)
            if g is not None and g >= (IN_M if s == 0.0 else 0.0):
                best = {"turn": t, "short_m": s, "gap_m": g0, "off": o}
                break
        if best is not None and best["short_m"] == 0.0:
            break
    if best is None:
        return None
    r = would(best["turn"], (0.0, 0.0)) if best["short_m"] else {}
    return dict(best, free=bool(would(best["turn"], best["off"]).get("free")), part=r.get("part"), thing=r.get("thing"))


def at_stage(sess, d, goal_w) -> str | None:
    """The place's line at this stage (_facts.py asks it before hand_at); None: nothing held, the setting off, nothing clear on the way in: hand_at's own words."""
    import numpy as np

    from . import _facts as F

    h = F.hand_of(sess, d) if on() else None
    if h is None or d.get("base") is None:
        return None
    return said(sess, d, h, np.asarray(F.model_xyz(sess, h), float) - np.asarray(F.at(sess, d["base"]), float), goal_w)


def said(sess, d, h, v, goal_w) -> str | None:
    """hand_at's line for this stage, or None (then its own words); the [target] line is told the same."""
    import numpy as np

    from rua.host2 import xrd_stage as XS
    from rua.host2.room.carry import q2R
    from rua.skills import _reward as RW

    from . import _clear_turn as CT, _facts as F, _tenths as TE

    ad, bs, inner, n = sess.ad, sess.bs, sess.inner, d["n"]
    if getattr(ad, "_least_gap", None) is None or getattr(ad, "would", None) is None:
        return None
    org = np.asarray([float(c) for c in inner.env.scene.env_origins[int(getattr(inner, "env_index", 0))]], float)
    at = lambda p: np.asarray(bs.to_action(np.asarray(p, float) + org), float)      # noqa: E731
    p, q = inner.pose(n)
    up = q2R(q)[:, 2]
    foot = np.asarray([float(c) for c in p], float) - up * float(RW.base_offset(inner, n) or 0.0)
    a, b, g, yaw = at(foot), at(foot + 0.1 * up), at(goal_w), XS.channel_yaw(inner)
    way = (at(np.asarray(goal_w, float) + [np.cos(yaw), np.sin(yaw), 0.0]) - g)[:2]
    ph, Rh = bs.hand_pose(h)
    goal = lambda t, o: CT.hand_goal(ph, Rh, a, b - a, g + np.array([o[0], o[1], 0.0]), t)                     # noqa: E731
    t0 = skew(inner, n)
    r = find(lambda t, o: ad._least_gap(bs, h, *goal(t, o), (n, f"{n}_cap")), lambda t, o: ad.would(bs, h, *goal(t, o)), sorted((t0, t0 - 180.0 if t0 > 0 else t0 + 180.0), key=abs), way)
    pose = F.turned_pose(sess, d, h, v, r["turn"], fine=True) if r else None
    if pose is None:
        return None
    ypr = [round(float(c), 1) + 0.0 for c in pose[0]]
    xyz = F.r3([float(x) + float(y) for x, y in zip(pose[1], np.asarray(TE.fine(sess, goal_w), float) + [r["off"][0], r["off"][1], 0.0])])
    if r["short_m"] == 0.0:
        F._turn_told(sess, h, ypr)
        return seated(h, ypr, xyz) + ("" if r["free"] else " The hand stands clear there, but no way to it was found from where it is now.")
    from rua.host2 import one_word as OW

    part = f"the {OW.part_on_host(r['part'])}" if r.get("part") else "a part of it"
    why = f"{part} would be {max(1.0, -1e3 * r['gap_m']):.0f} mm inside {r.get('thing') or 'the stage'}" if r["gap_m"] is not None else "out of the arm's reach"
    rest = before(h, ypr, xyz, r["short_m"], r["free"])
    F._turn_stopped(sess, h, v, goal_w, why, rest)
    return f"Its base centre at exactly that point, upright in the {h} hand as it is held now: {why}{rest}."


def seated(h, ypr, xyz) -> str:
    return (f"It stands upright with the {h} hand at yaw_deg {ypr[0]}, pitch_deg {ypr[1]}, roll_deg {ypr[2]}; turned so, its base centre is there when that hand's xyz is {xyz}. "
            "Its long side lies along the stage's channel then; turned otherwise it does not go in between the rails.")


def before(h, ypr, xyz, short_m, free) -> str:
    return (f", with its long side along the stage's channel (that hand at yaw_deg {ypr[0]}, pitch_deg {ypr[1]}, roll_deg {ypr[2]}; turned otherwise it does not go in between the rails). Turned so the hand stands "
            f"clear up to {1e3 * short_m:.0f} mm before that point: its xyz is then {xyz}" + ("" if free else " (no way to it was found from where it is now)")
            + f"; in its place the {OUT_MM} mm of the plate nearest to the robot lie in front of the rails, free on top, at the end and at both long edges")


def skew_word(inner, n) -> str:
    """For the [target] line near the stage: its long side against the channel, when it is off by more than the play there is."""
    s = skew(inner, n)
    return f"; its long side is {abs(s):.0f} deg off the channel's" if abs(s) > SKEW_DEG else ""
