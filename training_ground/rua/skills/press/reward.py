"""press: a fingertip (or the tip of a held press tool) comes to the key (0 .. 0.6: half of it for the way from where it started, half for the last
FINE_M, 12-22: the lost tries stayed 1 .. 10 cm beside the key with 0.5 of phi in hand), touches the panel there (0.7), the key goes down
(0.7 .. 0.95 of the travel or time the judge asks); a key that was pressed stays pressed.  Several keys: the mean.  Another key of the
panel pressed: the verb cannot succeed any more, half."""
from __future__ import annotations

import math

from rua.skills import _reward as RW

FINE_M = 0.06             # the last stretch before the key, measured on its own scale
DOWN_FRAC = 0.5           # the panel's own rule: a key joint counts as down from half its travel (PanelInput, gestures._press_post)


def _tips(ctx):
    """[(who, point)]: every fingertip of every hand, and the tip of a press tool a hand holds."""
    t = [((h.name, f), p) for h in ctx["hands"] for f, p in h.tips.items()]
    tool = ctx.get("tool_tip")
    tool = tool() if callable(tool) else tool
    return t + ([(("tool", ""), tool)] if tool is not None else [])


@RW.judged("press")
def phi(inner, ctx, r):
    w = ctx["press_watch"]
    tips = _tips(ctx)
    ps, dmin, force, travel = [], None, 0.0, 0.0
    for k in w.keys:
        gp = w.plan(k)
        if gp is None or gp.meta.get("point_w") is None:
            ps.append(0.0)
            continue
        pt = gp.meta["point_w"]
        ds = [(math.dist(p, pt), who, p) for who, p in tips]
        near_ = max([0.5 * RW.near(d, RW.start(ctx, ("d0", k, who), d)) + 0.5 * RW.near(d, FINE_M) for d, who, _p in ds] or [0.0])
        if ds:
            dmin = min(ds)[0] if dmin is None else min(dmin, min(ds)[0])
        hold = float((w.holds or {}).get(k) or 0.0)
        if k in w.met or (k == w.key and (w.best or {}).get("pressed")):                    # the judge has it down
            ps.append(0.95 if hold <= 0.0 else 0.85 + 0.1 * RW.clip(w.dwell.get(k, 0.0) / (w.HOLD_FRAC * hold)))
            continue
        p = 0.6 * near_
        if ds and min(ds)[0] <= w.GATE_M and k not in getattr(w, "resting", ()):          # at the key: what the panel feels there, by the judge's own reading (a key still down from the step before: nothing yet)
            post = w._post(gp, tuple(float(c) for c in min(ds)[2]))
            f = float(post.get("touch_force_n") or 0.0)
            fr = post.get("key_travel_frac")
            fr = (post.get("rocker") or {}).get("travel_frac") if fr is None else fr
            force, travel = max(force, f), max(travel, float(fr or 0.0))
            if f > 0.0 or (fr or 0.0) > 0.02 or touches_panel(inner, ctx, w.iid):
                p = max(p, 0.6 * near_ + 0.1)
            p = p + (0.95 - p) * 0.9 * RW.clip(float(fr or 0.0) / DOWN_FRAC)
        ps.append(p)
    p = sum(ps) / max(1, len(ps))
    if r.get("other_keys_pressed"):
        p *= 0.5
    return RW.out(p, "press" if force > 0.0 or travel > 0.02 else "reach", tip_m=dmin, touch_n=force, travel=travel,
                  keys_down=len(w.met), keys=len(w.keys))


def touches_panel(inner, ctx, iid) -> bool:
    """A hand's link is in contact with the instrument (keys that report no force of their own)."""
    try:
        art = inner.attach_gestures().runner._art(iid)
        root = str(art.cfg.prim_path).split("/env_", 1)[-1].split("/", 1)[-1]
    except Exception:  # noqa: BLE001
        return False
    return any(str(c.get("prim") or "").startswith(root + "/") for c in ctx["touches"]())
