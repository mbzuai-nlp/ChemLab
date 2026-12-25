"""disconnect: for every tube end that sat on the named ports: a hand comes to the tube (0 .. 0.2), has it (0.3), draws it out along the port
over the distance that frees it (0.3 .. 0.6), brings it back to its rest place (0.6 .. 0.85), lets it go there (1).  The mean over them."""
from __future__ import annotations

from rua.skills import _reward as RW
from rua.skills.connect.reward import tube_dist


@RW.judged("disconnect")
def phi(inner, ctx, r):
    plug, rows = ctx.get("plug"), r.get("unseated") or {}
    if plug is None or not rows:
        return RW.missing()
    need = 1e3 * float(plug.PAS.UNSEAT_M)
    vals, dmin, out_mm, home = [], None, None, None
    for n, s in rows.items():
        near_, d = RW.reach(ctx, n, tube_dist(plug, n))
        dmin = d if dmin is None or (d is not None and d < dmin) else dmin
        o, off = float(s.get("out_mm") or 0.0), float(s.get("home_off_mm") or 0.0)
        off0 = RW.start(ctx, ("home0", n), off)
        if s["held"]:
            v = 0.3 + 0.3 * RW.clip(o / need)
            if v >= 0.6:
                v += 0.25 * RW.way(off, off0)
        elif s["seated_now"]:
            v = 0.25 if RW.touch_item(ctx, n)[0] > 0.0 else 0.2 * near_
        else:
            v = 0.6 + 0.25 * RW.way(off, off0) if RW.standing(inner, n) != "floor" else 0.2
            v = 1.0 if off <= 20.0 else 0.8 * v                       # plugin_rua.HOME_TOL_M
        vals.append(v)
        out_mm, home = max(out_mm or 0.0, o), max(home or 0.0, off)
    held = any(s["held"] for s in rows.values())
    return RW.out(0.95 * sum(vals) / len(vals), "draw" if held else "reach", hand_m=dmin, out_mm=out_mm, off_home_mm=home)
