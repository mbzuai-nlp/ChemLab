"""HOST2_FROM_U=1: the next vessel of a pipetting is out of the arm's reach from where the wheels stand: from which places of the wheels along this station does the hand with the
pipette, turned as now, get over it and into it.

A person draws, takes a step to the side and lets out.  run3 and run4: in 20 of 170 pipettings the text said of the receiver, the tool loaded, "out of the arm's reach by 437 mm" and no more; 16 of the 20
then moved the wheels to a place of their own choosing, 3 were done (of the other 150: 38).  k 72 of the ester has no way from any one place of the wheels and wide ones with a step (offline); PLGA
k 53 is won by hand only with a step of 0.2 m.  Asked in the robot's own model (rua/bodies/<body>/startway.py: arm, trunk and tool against the room as it is now), the wheels every STEP_M along the station's line, the nearer first; told in
base()'s own number.  A fact of reach: which place to take is not said, no judge knows of it.  Not asked: a vessel at another station (HOST2_FAR_U tells that one), the walk itself."""
from __future__ import annotations

import importlib
import os
import sys
import time

import numpy as np

SETTING = "HOST2_FROM_U"
STEP_M, FAR_M, ASK_S = 0.1, 1.2, 2.5
SIDE_M, SIDE_BEST_M = 0.7, 0.2      # farther beside the robot than the first no hand gets over anything; a hand works best so far to its own side
NEAR_M, ACROSS_M = 0.003, 0.001      # so deep the tool's balls (coarser than the tool) may be in a thing: down into the vessel, level over it (host2/labtask/startway.py)
AGAIN = 4                       # turns after which a "from nowhere" is asked again: a roof may be open now
REACH = "out of the arm's reach"


def on() -> bool:
    return os.environ.get(SETTING, "0") == "1"


def places(sess, tu, cid) -> tuple:
    """([where the tool's end goes, env frame: level over the vessel cid, 10 mm over its rim, in its place], the names of the vessels it may touch) of the first stroke not yet done that has it."""
    from rua.host2.labtask import startway as SW

    k = next(i for i, p in enumerate(SW.pairs(tu, sess.inner)) if cid in p[:2])
    a, b, g, ra, h, rb = SW.pairs(tu, sess.inner)[k]
    way = sess.reward_mem.get("way_clear")                                                 # HOST2_WAY_CLEAR: so much higher the way across is named
    up = 1e-3 * (way[3]["up_mm"] or 0) if way is not None and way[3] and way[0][2:] == (a, b) else 0.0
    p, rim = (g, ra) if cid == a else (h, rb)
    return [(float(p[0]), float(p[1]), max(ra, rb) + SW.RIM_M + up), (float(p[0]), float(p[1]), rim + SW.RIM_M), tuple(float(c) for c in p)], [cid]


def roots(bs):
    """(u of the wheels now, {u: (R, p) of the robot there as base() without v_m sets it})."""
    st, (u0, v0, _yaw) = bs.stations[bs.station], bs._station_coords(bs.station)
    a, d = float(st["facing_yaw"]), np.append(np.asarray(st["direction_xy"], float)[:2], 0.0)
    f = np.array([np.cos(a), np.sin(a), 0.0])
    R = np.array([[f[0], -f[1], 0.0], [f[1], f[0], 0.0], [0.0, 0.0, 1.0]])
    v = float(getattr(getattr(sys.modules.get(type(bs).__module__), "S", None), "BASE_V_DEFAULT_M", v0))
    lo, hi = st.get("u_range") or (-np.inf, np.inf)                                        # (most stations name none: base() then takes any)
    us = [round(round(u0 / STEP_M) * STEP_M + k * STEP_M, 3) + 0.0 for k in range(-int(FAR_M / STEP_M), int(FAR_M / STEP_M) + 1)]
    p0 = np.asarray(bs.root_p, float)
    return u0, {u: (R, p0 + (u - u0) * d - (v - v0) * f) for u in us if lo - 1e-6 <= u <= hi + 1e-6}


def ask(sess, tu, side, g, tip, cid) -> dict:
    """{"now": u, "from": [lo, hi] | None, "met": {"from", "thing"} | None, "station", "s"}: the stretch of the station's line from which the hand `side`, holding the tool as it does (g, tip: its grip point
    and the tool's end, action frame) and turned as now, takes the tool's end over the vessel and into it: asked from where the vessel is SIDE_BEST_M to that hand's side outward, as far as the time goes.
    From None: from none asked in time; met: from there it is in reach, but this thing is in the way (of the arm, the hand or the tool)."""
    from rua.isaac import observe as OB
    from rua.skills import _tool_words as TW

    t0, bs, inner = time.perf_counter(), sess.bs, sess.inner
    BW = importlib.import_module(type(bs).__module__.rsplit(".", 1)[0] + ".startway")
    tips, may = places(sess, tu, cid)
    o0, off = np.asarray(OB.env_origin(inner), float), TW.to_world(sess, tuple(float(c) for c in g)) - TW.to_world(sess, tuple(float(c) for c in tip))
    prim = lambda v: v if isinstance(v, str) else v[1]      # noqa: E731
    tool, leave = [prim(bs.objects[tu.name])], [prim(bs.objects[n]) for n in (inner.scene.containers.get(c) for c in may) if n in bs.objects]
    p, Rp = (np.asarray(x, float) for x in bs.hand_pose(side))                               # the palm link's turn, action frame -> the hand's own frame, world (nearstart.frame_of)
    Rh, ph = np.asarray(bs.RA, float) @ Rp @ np.asarray(bs.M[side], float).T, np.asarray(bs.RA, float) @ p + np.asarray(bs.oA, float)
    way = [(o0 + np.asarray(p, float) + off, ACROSS_M if i == 0 else NEAR_M) for i, p in enumerate(tips)]
    u0, at = roots(bs)
    beside = {u: float((R.T @ (way[-1][0] - q))[1]) for u, (R, q) in at.items()}             # the hand's place there, to the robot's left
    best = SIDE_BEST_M if side == "left" else -SIDE_BEST_M
    good, why, shut = [], {}, set()
    for u in sorted((u for u in at if abs(beside[u]) <= SIDE_M), key=lambda u: abs(beside[u] - best)):
        s_ = beside[u] > best
        if s_ in shut and good:
            continue
        if time.perf_counter() - t0 > ASK_S:
            break
        R, q = at[u]
        why[u] = BW.Way(bs, side, tool, root=(f"u {u:g}", R, q), took=(Rh, ph), leave=leave).walk([(Rh, way)])[0][0]
        if not why[u]:
            good.append(u)
        elif good:
            shut.add(s_)                                                                    # this end of the stretch is found
            if len(shut) == 2:
                break
    if good:                                                                                # one stretch: the places next to each other round the first one found
        run = {good[0]}
        while (more := {u for u in good if any(abs(u - x) < STEP_M + 0.01 for x in run)} - run):
            run |= more
        good = sorted(run)
    met = {u: w.split(" too deep in ")[1] for u, w in why.items() if " too deep in " in w} if not good else {}      # in reach there, but this is in the way (k 72: the balance's shut roof)
    first = next(iter(met.values()), None)
    us = [u for u, t in met.items() if t == first]
    return {"now": round(float(u0), 2), "from": [min(good), max(good)] if good else None, "met": {"from": [min(us), max(us)], "thing": first} if us else None, "station": bs.station,
            "why": {u: w for u, w in why.items() if w}, "s": round(time.perf_counter() - t0, 2)}


def of(sess, tu, side, g, tip, cid) -> dict | None:
    """ask(), kept as long as the wheels, the hand's turn and the vessel are as they were.  None: off, or the scene cannot say."""
    if not on() or getattr(tu, "verb", None) != "pipette":
        return None
    try:
        bs = sess.bs
        key = (tu.name, side, cid, bs.station, *(round(float(c), 1) for c in (*bs.root_p[:2], *np.asarray(bs.hand_pose(side)[1], float).ravel())))
        was, n = sess.reward_mem.get("from_u"), int(sess.reward_mem.get("from_u_n", 0)) + 1
        sess.reward_mem["from_u_n"] = n
        if was is None or was[0] != key or not was[1]["from"] and n - was[2] >= AGAIN:
            was = sess.reward_mem["from_u"] = (key, ask(sess, tu, side, g, tip, cid), n)
        return was[1]
    except Exception as exc:  # noqa: BLE001 - a fact for a line, never the end of a turn
        print(f"[from_u] {type(exc).__name__}: {exc}"[:200], flush=True)
        return None


def words(r) -> str:
    """'with the wheels at u_m -1.1 to -0.7 of pads_bench (now 0) this hand, turned as now, gets over it and into it' (or: '.. it is in reach of this hand, turned as now, but door_top is in the way'); '' where
    nothing is known."""
    q = r and (r.get("from") or (r.get("met") or {}).get("from"))
    if not q:
        return ""
    s = f"with the wheels at u_m {q[0] + 0.0:g}{'' if q[0] == q[1] else f' to {q[1] + 0.0:g}'} of {r['station']} (now {r['now'] + 0.0:g}) "
    return s + ("this hand, turned as now, gets over it and into it" if r.get("from") else f"it is in reach of this hand, turned as now, but {r['met']['thing']} is in the way")


def add(sess, tu, side, d, n) -> None:
    """The [target] line: n (the next place) gets from_u where the hand's place over the vessel, or in it, is out of reach."""
    c, room = (n.get("cross") or {}).get("no") or {}, ((n.get("room") or {}).get("why") or {})
    if not on() or n.get("far") or not n.get("in") or not (any(REACH in str(w) for w in c.values()) or room and room.get("why") not in ("goal_inside", "in_the_way")):
        return
    from rua.skills import _facts as F

    n["from_u"] = of(sess, tu, side, F.model_xyz(sess, side), d["at"], n["in"])
