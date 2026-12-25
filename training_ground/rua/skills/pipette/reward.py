"""pipette (scrape: the same tool rule).  What has to happen, in the order it can only happen in, each on a state that is measured:
the tool is taken (0 .. 0.4): a hand's mouth comes to it (0 .. 0.16, half of it over the last 12 cm), it stands between two digits (0.2), is touched from
two sides (0.24), is in the hand (0.3), is out of its stand (0.4 at OUT_M from its place there);
every planned stroke the same share of 0.4 .. 0.85: its working point over the opening of the source, in it down to the depth the draw needs, loaded
(half of the stroke), over the opening of the target, at the depth of a release, delivered;
then the tool goes back to its stand (0.85 .. 0.95).
Which hand, where along the tool it holds and which way round it goes is nowhere in it.  A load lost elsewhere: the verb is lost, half.  The syringe draw
(no strokes, a plunger pulled in a clamp) has a hand's way to the plunger and the judge's own count."""
from __future__ import annotations

import math
import os

import numpy as np

from rua.skills import _reward as RW

from . import level as LV

REACH, BETWEEN, OPPOSED, HELD, OUT = 0.16, 0.20, 0.24, 0.30, 0.40          # what each stage of the taking ends at
OUT_M = 0.06              # the tool this far from its place in the stand = out of it (it is taken back within 25 mm)
DONE = 0.85               # all strokes delivered
OVER_M = 0.03             # the way down into an opening is counted from this much above the rim
HOLD_FROM, HOLD_TO = 0.4, 1.1          # the part of a tool a hand can hold, on the way from its working point (0) to the place it is made to be held at (1)
SLACK_M = 0.004           # beside an opening by this much still counts as over it


def work_target(inner, ph):
    """Where the tool's working point has to be for phase ph: its planned point, moved along with the container it belongs to."""
    p = [float(c) for c in ph.W]
    n = (getattr(inner.scene, "containers", None) or {}).get(ph.holder.cid)
    if n is None or getattr(ph.holder, "part", None):
        return p
    b = RW.base_point(inner, n)
    d = [p[k] - float(ph.holder.base_w[k]) for k in range(3)]
    try:                                                                    # 12-22 (lab2): a tube leans in its rack, its mouth up to 18 mm beside its foot
        from rua.skills._facts import lean
        u = lean(inner.pose(n)[1])
    except Exception:  # noqa: BLE001 - no pose to read: as if upright
        u = (0.0, 0.0, 1.0)
    return [float(b[k]) + (d[k] if k < 2 else 0.0) + float(u[k]) * d[2] for k in range(3)]


def opening(t, ph, g) -> tuple:
    """(z of the rim, radius the working point may be off the axis there) of the vessel phase ph works in, its work point now at g; (None, None) for a
    vessel whose inside is not known (then the straight way to g is measured)."""
    try:
        inn = t.T.interior(ph.holder.type_id)
        return g[2] - float(ph.W[2]) + float(ph.holder.base_w[2]) + float(inn.top), float(inn.mouth_r()) + SLACK_M
    except Exception:  # noqa: BLE001 - a flat target, a part of an instrument
        return None, None


WALL_M = 0.01             # HOST2_PHI_PIPETTE / _SCRAPE: the way up over a vessel's rim counts from this far outside its wall on
LEAN_FREE, LEAN_NONE = 5.0, 35.0       # deg: a loaded pipette leaning up to here has the whole of its way to the release, from here on nothing of it
LOOSE, DOCKED_M = 0.30, 0.025          # a tool out of the hand and out of its stand after its last stroke: this much less than in the hand; the stand takes it from here on


def wall_r(t, ph, g, z) -> float | None:
    """The inner radius of the vessel phase ph works in at the height z (its work point now at g): beside the opening and within this the working point is inside; None: not known."""
    try:
        return float(t.T.interior(ph.holder.type_id).r_in(z - (g[2] - float(ph.W[2]) + float(ph.holder.base_w[2]))))
    except Exception:  # noqa: BLE001
        return None


def over_the_rim(side, z, rim, wall) -> float:
    """Pure.  Metres the working point has still to be raised before it can come over a vessel it stands beside, below its rim."""
    return max(0.0, rim - z) * RW.clip((side - wall) / WALL_M)


def upright_share(lean_deg) -> float:
    """Pure.  1 up to LEAN_FREE, 0 from LEAN_NONE on."""
    return RW.clip((LEAN_NONE - float(lean_deg)) / (LEAN_NONE - LEAN_FREE))


def way_in(work, g, came, rim, r_open, wall=None) -> tuple:
    """(share 0..1 of the way of the working point to g, metres beside the opening's axis, metres above g): over the opening first (0 .. 0.6), then down in
    it (0.6 .. 1).  came = where this way begins (the point before it)."""
    side, side0 = math.dist(work[:2], g[:2]), math.dist(came[:2], g[:2])
    if rim is None:
        d0 = max(0.05, math.dist(came, g))
        return RW.way(math.dist(work, g), d0), side, work[2] - g[2]
    off = max(0.0, side - r_open)
    if wall is not None:                                                  # (the detour over the rim: tool_phi)
        off += over_the_rim(side, work[2], rim, max(wall, r_open))
    over = 0.7 * RW.way(off, max(0.05, side0 - r_open)) + 0.3 * RW.fine(off, 0.06)
    top = rim + OVER_M
    down = RW.clip((top - work[2]) / max(0.01, top - g[2])) if off <= 0.0 else 0.0
    return 0.6 * over + 0.4 * down, side, work[2] - g[2]


def stem(inner, t, grip, work):
    """The part of the tool a hand can hold, as a thin box (centre, axes, half sizes): from HOLD_FROM of the way tip -> held place to a little past that place,
    as thick as the tool is there.  (The bound of the whole tool is as wide as its widest part: a hand open round the shaft would stand inside it.)"""
    u, w = np.asarray(grip, float) - np.asarray(work, float), getattr(getattr(t, "tool", None), "grip_width_m", None)
    long_m = float(np.linalg.norm(u))
    if long_m < 0.02 or not w:
        return RW.item_box(inner, t.name)
    z = u / long_m
    x = np.cross(z, [1.0, 0.0, 0.0] if abs(z[0]) < 0.9 else [0.0, 1.0, 0.0])
    x = x / float(np.linalg.norm(x))
    to = held_to(t, long_m)
    return (np.asarray(work, float) + 0.5 * (HOLD_FROM + to) * u, np.stack([x, np.cross(z, x), z], axis=1),
            np.array([0.5 * float(w), 0.5 * float(w), 0.5 * (to - HOLD_FROM) * long_m]))


def held_to(t, long_m) -> float:
    """12-22: up to where a hand can hold a tool, in parts of the way tip -> held place: a little past that place (a pipette has its plunger there); a spatula goes on
    as a flat blade, and that is held as well (gripped there, 24 mm past the held place, `between` said 0.6).  Pure."""
    spec = getattr(getattr(t, "tool", None), "spec", None) or {}
    b = (spec.get("parts") or {}).get("blade")
    return HOLD_TO if not b or not spec.get("spoon_m") else max(HOLD_TO, (float(b[1][0]) + 0.5 * float(b[2][0]) - float(spec["spoon_m"][0])) / long_m)


def taking(inner, ctx, t, held, grip, work) -> tuple:
    """(what the hands and the tool are worth until its first stroke, terms)."""
    b = stem(inner, t, grip, work)
    near_, d = RW.reach(ctx, "tool", (lambda h: RW.box_dist(h.mouth, *b)) if b is not None else RW.mouth_dist(inner, t.name))
    mid = max([RW.between(h, b) for h in ctx["hands"]] or [0.0])
    opposed = RW.clip(2.0 * RW.touch_item(ctx, t.name, centre=None if b is None else b[0])[0] - 1.0)
    terms = dict(hand_m=d, between=mid)
    if held or RW.in_hand(ctx, t.name) is not None:
        return HELD, terms
    return REACH * 0.5 * (near_ + RW.fine(9.9 if d is None else d)) + (BETWEEN - REACH) * mid + (OPPOSED - BETWEEN) * opposed, terms


def tool_phi(inner, ctx, r, detours=False, lean=False):
    """detours: HOST2_PHI_PIPETTE / HOST2_PHI_SCRAPE=1 (default 0), three states that were paid like a way on and were none:
    - beside a vessel, below its rim: the way goes up over the rim first (before: the distance across alone; empty and 10 .. 100 mm beside, below the rim, .47 of phi, 18 of 55 tries done; farther and above it .35, 20 of 30);
    - a loaded pipette that leans (lean): over 15 deg 0 of 15 tries done at .69, 5 .. 15 deg 8 of 30, upright 68 of 120 at .67: its way to the release counts by how upright it is;
    - after the last stroke, out of the hand and out of its stand: .85 .. .93 as in the hand, 0 of 5 done: taking it up again paid nothing and lifting it away from the stand cost."""
    t = ctx.get("tooluse")
    if t is None or getattr(t, "error", None):
        return RW.missing()
    if not hasattr(t, "tool_now"):                         # the syringe draw (rua/isaac/syringe_rua.py)
        disc = t.disc_now()
        c = [float(v) for v in (disc[0] if isinstance(disc, tuple) else disc)][:3]
        near_, d = RW.reach(ctx, "disc", lambda h: math.dist(h.p, c))
        return RW.out(0.25 * near_ + 0.7 * float(r.get("progress") or 0.0), "draw", hand_m=d)
    grip, work, _axis, _R = t.tool_now()
    work = [float(c) for c in work]
    at0 = RW.start(ctx, "work_at0", work)                              # its working point when the verb began (the tool in its stand)
    held = bool(r.get("tool_held"))
    n, done, loaded = int(t.strokes), int(t.done_strokes), bool(t.loaded)
    out_m = 1e-3 * float(r.get("tool_off_dock_mm") or 0.0)
    take, terms = taking(inner, ctx, t, held, grip, work)
    terms.update(tool_held=held, strokes_done=done, strokes=n, loaded=loaded, off_stand_mm=r.get("tool_off_dock_mm"))
    lost = 0.5 if t.spilled or (loaded and not held) else 1.0
    if detours and done >= n and not held and out_m > DOCKED_M:
        return RW.out((DONE - LOOSE + take) * lost, "return", **terms)
    if done >= n:                                          # all delivered: only the way back to the stand is left
        return RW.out((DONE + 0.1 * RW.near(out_m, 0.3)) * lost, "return", **terms)
    if not held:
        return RW.out((take + (DONE - OUT) * done / n * (0.5 if done else 1.0)) * lost, "take", **terms)
    if not (done or loaded):
        take += (OUT - HELD) * RW.clip(max(out_m, math.dist(work, at0)) / OUT_M)
    else:
        take = OUT
    ph, s = t.phase(done, "release" if loaded else "draw"), 0.0
    if ph is not None:
        g = work_target(inner, ph)
        # the way to this point begins at the point before it (the source for a release, the last target for the next draw), never where the tool
        # happened to be at the first look: carried away in the same turn and back it earned 0.2 for nothing, brought to the source in one turn nothing
        pre = t.phase(done, "draw") if loaded else (t.phase(done - 1, "release") if done else None)
        w, side, up = way_in(work, g, at0 if pre is None else work_target(inner, pre), *opening(t, ph, g), **({"wall": wall_r(t, ph, g, work[2])} if detours else {}))
        if detours and lean and loaded:
            u = np.asarray(grip, float) - np.asarray(work, float)
            w *= upright_share(math.degrees(math.acos(RW.clip(float(u[2]) / max(1e-9, float(np.linalg.norm(u))), -1.0))))
        s = (0.5 if loaded else 0.05 * LV.share(t)) + 0.45 * w          # HOST2_DRAW_LEVEL: a load that is begun
        terms.update(work_side_m=side, work_up_m=up)
    return RW.out((take + (DONE - OUT) * (done + s) / n) * lost, "deliver" if loaded else "draw", **terms)


@RW.judged("pipette")
def phi(inner, ctx, r):
    return tool_phi(inner, ctx, r, detours=os.environ.get("HOST2_PHI_PIPETTE", "0") == "1", lean=True)
