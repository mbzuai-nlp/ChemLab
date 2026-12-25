"""base: the hands (and arms) come inside the body's own standing outline - the state in which it may walk (0 .. 0.35 from where they were;
already inside at the start: 0.1, less when a hand goes out) - and the body comes nearer to the station's line (0.35 .. 0.95).  At the
station with what it held at the start still in the hand = the judge's success; what it held let go: a third."""
from __future__ import annotations

import math

from rua.skills import _reward as RW

OUT_M = 0.10              # overhang from which hands that were inside at the start count as fully out


def overhang(sess) -> float | None:
    """How far (m) the farthest hand point lies outside the body's own standing outline (HandBody.footprint_m), 0 = all inside."""
    ad, bs = sess.ad, sess.bs
    x0, y0, yaw = ad.base_xy_yaw(bs)
    xl, xh, yl, yh = ad.footprint_m(bs)
    c, s, far = math.cos(yaw), math.sin(yaw), 0.0
    for p in ad.hand_points_w(bs):
        dx, dy = float(p[0]) - x0, float(p[1]) - y0
        x, y = c * dx + s * dy, -s * dx + c * dy
        far = max(far, math.hypot(max(xl - x, x - xh, 0.0), max(yl - y, y - yh, 0.0)))
    return far


def to_station(sess, name) -> float | None:
    """Distance (m) of the body from the nearest point of the station's own line, or None for a station the body does not know."""
    st = (getattr(sess.bs, "stations", None) or {}).get(name)
    if not st:
        return None
    x, y, _yaw = sess.ad.base_xy_yaw(sess.bs)
    o, d = [float(v) for v in st["origin_xy"]], [float(v) for v in st["direction_xy"]]
    lo, hi = (float(v) for v in (st.get("u_range") or (0.0, 0.0)))
    u = max(lo, min(hi, (x - o[0]) * d[0] + (y - o[1]) * d[1]))
    return math.hypot(x - o[0] - u * d[0], y - o[1] - u * d[1])


@RW.judged("base")
def phi(inner, ctx, r):
    s = ctx.get("body")
    o = overhang(s) if s is not None else ctx.get("overhang_m")
    d = to_station(s, r.get("want")) if s is not None else ctx.get("to_station_m")
    p = 0.0
    if o is not None:
        o0 = RW.start(ctx, "out0", o)
        p = 0.35 * RW.near(o, o0) if o0 > 0.02 else 0.1 * RW.near(o, OUT_M)
    if d is not None:
        d0 = RW.start(ctx, "station0", d)
        p = RW.moved(p, RW.way(d, d0), 0.35, 0.95) if d < d0 else p
    if r.get("held_at_start") and not r.get("still_held"):
        p *= 0.3
    return RW.out(p, "walk" if d is not None and d < RW.start(ctx, "station0", d) else "arms_in", arms_out_m=o, to_station_m=d,
                  still_held=r.get("still_held") if r.get("held_at_start") else None)
