"""The base control through the room's aisles (HOST2_SCENE=room:<lab>), body-neutral: only HandBody methods are used.

A base to a station of the room: the shortest path for the body's radius (nav.Occupancy.path) from where the body stands to the
station's approach point (nav.stations_for_body: the nearest standoff at which the body fits on the floor), pulled straight; then
  * 12-20: a body with a path follower (HandBody.follow) drives the whole path in one continuous motion (no stop at way-points; its
    own speed limits, contact and stall rules), then the asked base control from the approach point of the asked u_m; else
  * every way-point but the last is one base move of the body's own base control to a way-point line made for it (the body stands
    on the way-point, facing the next leg); the body's own driver, contact stop and budget (e.g. BASE_TIMEOUT_S) apply to each leg;
  * the last move is the base control the caller asked for (station, u_m, v_m, yaw_deg), from the last way-point.
The first move that does not end 'reached' ends the walk (its outcome is returned, with the legs so far).  Nothing is teleported.

HOST2_WALK_PLACE=1 (for training; default 0 = everything above): a body that offers place_base is not driven through
the aisles.  When the room has a path for it (the same plan) it is placed at the approach point of the asked position, facing the
station, and what its hands hold - with the caps and slot occupants the lab keeps on those things - is moved by the same rigid
motion (carry.py); then the asked base control runs from there as always (driven, with the body's own contact stop: the move in
to the bench).  No path, a held thing the scene cannot move, or a body without place_base: the driven walk.
A walk the lab-task driver makes itself (12-22, rua/rl_lab/CONTRACT.md section 2a; labtask/host_side.py r_walk sets walk_whole on the
body's session for that one control) is placed at the asked position itself: the move in to the bench is not driven either.

The way-point lines are added to the body's station table for the move and taken out again; the body's own station is the asked
station after a walk that reached it, else None (it stands between stations).
"""
from __future__ import annotations

import math
import time

VIA = "_aisle_"
V_VIA = None            # standoff of a way-point line: the Spec's largest (no backing out to a lane between legs; module doc)


def _yaw_to(a, b):
    return math.atan2(b[1] - a[1], b[0] - a[0])


def via_line(adapter, w, yaw):
    """A station line on which the body's frame, at u 0 and the Spec's largest standoff, stands exactly on point w facing yaw."""
    v = float(adapter.spec.base_v_range_m[1])
    d = (math.sin(yaw), -math.cos(yaw))
    x0, y0 = adapter.frame_from_front(0.0, 0.0, 0.0, v, yaw, d)
    return {"origin_xy": (float(w[0]) - x0, float(w[1]) - y0), "direction_xy": d, "facing_yaw": yaw}, v


def plan(occ, radius, here_xy, goal_xy):
    return occ.path(here_xy, goal_xy, radius)


FINAL_LEG_M = 0.5      # ours: the straight last leg of a followed path, along the station's normal (> the follower's 0.45 m look-ahead)


def place_on() -> bool:
    import os

    return os.environ.get("HOST2_WALK_PLACE", "0") == "1"


def own_outline(adapter, ses, footprint):
    """The body's outline measured link by link (measure_radius own: with what hangs below a link counted at that link too, as measured first, an arm that
    holds a small bottle was 0.62 m out to its side instead of 0.33), never less than the body's own numbers.
    -> (radius for paths, outline, the farthest link), (None, None, None) when it cannot be measured or is no narrower than footprint."""
    from .. import scene as SC

    if footprint is None:
        return None, None, None
    try:
        m = measure_radius(adapter, ses, own=True)
        b, f0 = m["box_body_m"], getattr(adapter, "footprint_m", lambda _s: None)(ses)
    except Exception as e:  # noqa: BLE001 - then as measured first
        print(f"[host2] own_outline: {type(e).__name__}: {e}", flush=True)
        return None, None, None
    fp = tuple(b) if f0 is None else (min(f0[0], b[0]), max(f0[1], b[1]), min(f0[2], b[2]), max(f0[3], b[3]))
    if not b[0] < b[1] or not any(abs(x) < abs(y) - 1e-3 for x, y in zip(fp, footprint)):
        return None, None, None
    return math.ceil(100.0 * (max(-fp[2], fp[3]) + SC.PATH_MARGIN_M)) / 100.0, fp, str(m["farthest_link"])


def own_things(plan_c) -> tuple:
    """HOST2_OWN_CAP=1: the paths of what comes along with the body (carry.movers: what its hands hold, the caps on it, what sits in it):
    nothing of it stands in the body's way.  0: () as before: the cap of the tube in the robot's own hand was a thing a joint moves, so the body was set
    down 0.66 m from the bench instead of 0.33 m (medians; 32 of 222 placed base moves with something held, training of 22 Dec), or not placed at all: driven,
    with a turn 2 cm in front of the bench, a corner of the chassis into the cabinet (the balance's stand, 162 N)."""
    import os

    if os.environ.get("HOST2_OWN_CAP", "0") != "1":
        return ()
    return tuple(str(a.cfg.prim_path).replace("env_.*", "env_0") for a in plan_c.values() if getattr(getattr(a, "cfg", None), "prim_path", None))


def _between(adapter, ses, st, u, v, env) -> bool:
    """HOST2_WALK_BETWEEN=1 (campaign, reagent cabinet -> balance with the cabinet left open): the body's outline box stands in an open leaf at every
    standoff, its real shapes do not at the asked place itself (3 cm between leaf and chassis): is that place free, with 20 mm to either side and 10 mm behind?  Then the
    placed walk ends there at once; without it the walk was driven and pushed the leaf (220 N)."""
    import os

    if os.environ.get("HOST2_WALK_BETWEEN", "0") != "1" or env is None:
        return False
    from types import SimpleNamespace as NS

    from .. import scene as SC
    from ..labtask import stand_clear as SCL

    port = NS(SC=SC, body=[ses], _inner=lambda: NS(env=env, env_index=int(getattr(ses, "env_index", 0) or 0)))
    at = lambda du, dv: adapter.frame_from_front(*st["origin_xy"], u + du, v + dv, st["facing_yaw"], st["direction_xy"])  # noqa: E731
    return all(SCL._shapes_free(port, *at(du, dv), float(st["facing_yaw"])) for du, dv in ((0.0, 0.0), (0.0, 0.01), (-0.02, 0.0), (0.02, 0.0)))


def _lost_there(adapter, ses, held) -> dict:
    """HOST2_SET_DOWN_LOST=1 (default 0): what the hands held and hold no more once the base is set down and has settled, for the walk's record (the pose is written there, and a written pose can cost a grip
    its friction).  Nothing moves and nothing is judged by it."""
    import os

    gone = [str(o) for h, o in held.items() if o and adapter.gripped(ses, h) != o] if os.environ.get("HOST2_SET_DOWN_LOST", "0") == "1" else []
    return {"lost_at_set_down": gone} if gone else {}


def _placed(adapter, ses, a, *, occ, radius, table, to_room, act, footprint, env, t0):
    """HOST2_WALK_PLACE (module doc).  -> the act result, or None = the driven walk."""
    from . import carry as CY
    from . import nav as N
    from . import setdown as SD

    name = a["station"]
    st = table[name]
    x, y, _yaw = adapter.base_xy_yaw(ses)
    here = to_room((x, y))
    o_room = to_room(st["origin_xy"])
    off = (st["origin_xy"][0] - o_room[0], st["origin_xy"][1] - o_room[1])
    u = float(a.get("u_m") or 0.0)
    room = SD.room_of(ses)
    held = {h: adapter.gripped(ses, h) for h in (getattr(adapter, "HANDS", ()) or ())}
    plan_c = CY.movers(env, [o for o in held.values() if o])
    if plan_c is None:
        return None
    mine, between = own_things(plan_c), []

    def spot(rad, fp, last):
        """Where a body this wide is set down and the way there: (goal, standoff, what it was set back from, path), or None.  last: with the station's own
        approach point when it fits nowhere on the line, and a way for its outline when there is none for its disc."""
        inside, (goal, gv) = [], N.approach_at(occ, adapter, dict(st, origin_xy=o_room), u, rad, fp)
        if goal is None:
            if not last:
                return None
            goal, gv = to_room(st["approach_xy"]), st.get("approach_v_m")
        if gv is not None:                                    # (setdown.py): never into an open door leaf; asked further back: there at once
            try:
                goal1, gv1, inside = SD.place_at(room, occ, adapter, dict(st, origin_xy=o_room, env_minus_room=off), u, fp, rad, goal, gv, a.get("v_m"), mine)
            except Exception as e:  # noqa: BLE001 - then as before
                print(f"[host2] setdown: {type(e).__name__}: {e}", flush=True)
                goal1, gv1 = goal, gv
            if goal1 is None:
                if not last or not _between(adapter, ses, st, u, float(a.get("v_m") or adapter.v_default), env):
                    return None
                between[:], goal1, gv1 = [True], goal, gv         # set down at the asked place itself (whole, below)
            goal, gv = goal1, gv1
        p = plan(occ, rad, here, goal)
        if not p.get("ok") and last and fp is not None:       # 12-22 (rooms): no way for the body's disc; its outline may still go through (nav.path_outline)
            p = occ.path_outline(here, goal, fp)
        return (goal, gv, inside, p) if p.get("ok") else None
    got, own = spot(radius, footprint, False), None
    if got is None:                                           # 12-22: measured link by link the body is narrower (own_outline): asked before the
        r1, fp1, own = own_outline(adapter, ses, footprint)   # outline's search, which takes 20 s when there is no way
        got = spot(r1, fp1, True) if fp1 is not None else spot(radius, footprint, True)
        if got is not None and fp1 is not None:
            radius, footprint = r1, fp1
    if got is None:
        return None
    goal, gv, inside, p = got
    route = {"planned": True, "placed": True, "path_m": p.get("length_m"), "radius_m": round(radius, 4), "approach_v_m": gv, "u_m": u,
             "footprint_m": None if footprint is None else [round(v, 4) for v in footprint], "moved_with": sorted(plan_c), "legs": [], **({"outline": True} if p.get("outline") else {}),
             **({"set_back_from": [str(n).rsplit("/", 1)[-1] for n in inside]} if inside else {}), **({"own_boxes": own} if own else {})}
    whole = getattr(ses, "walk_whole", False)
    if whole and footprint is not None:                       # (it is set down at the asked place itself)
        q = adapter.frame_from_front(*st["origin_xy"], u, float(a.get("v_m") or adapter.v_default), st["facing_yaw"], st["direction_xy"])
        try:
            whole = not SD.meets(room, q, st["facing_yaw"], footprint, mine)
        except Exception as e:  # noqa: BLE001 - then as before
            print(f"[host2] setdown: {type(e).__name__}: {e}", flush=True)
    if between:
        whole, route["between"] = True, route.pop("set_back_from", [])
    if whole:
        r = adapter.place_base(ses, a, act, lambda root0, root1, _held: CY.move(plan_c, root0, root1))
        o = r["outcome"]
        route.update(_lost_there(adapter, ses, held))
        route["legs"].append({"to": name, "status": o.get("status"), "reason": o.get("reason"), "steps": o.get("steps"), "mode": "place"})
        o["route"] = dict(route, whole=True, steps_total=int(o.get("steps") or 0), wall_s=round(time.time() - t0, 2))
        return r
    app_env = (goal[0] + off[0], goal[1] + off[1])
    ln, v = via_line(adapter, app_env, st["facing_yaw"])
    k = f"{VIA}place"
    ses.stations[k] = ln
    try:
        r = adapter.place_base(ses, {"control": "base", "station": k, "u_m": 0.0, "v_m": v}, act,
                               lambda root0, root1, _held: CY.move(plan_c, root0, root1))
    finally:
        ses.stations.pop(k, None)
        if getattr(ses, "station", None) == k:
            ses.station = None
    o = r["outcome"]
    route.update(_lost_there(adapter, ses, held))
    route["legs"].append({"to_room": [round(c, 3) for c in goal], "status": o.get("status"), "reason": o.get("reason"), "steps": o.get("steps"),
                          "mode": "place" if o.get("placed") else "refused"})
    if o.get("status") != "reached":
        o["route"] = dict(route, stopped_at_leg=0, wall_s=round(time.time() - t0, 2))
        o["station"] = getattr(ses, "station", None) if o.get("reason") == "SET_INTO" else None      # (HOST2_SET_INTO: put back, it stands where it stood)
        return r
    steps = int(o.get("steps") or 0)
    r = act(ses, a)
    o = r["outcome"]
    route["legs"].append({"to": name, "status": o.get("status"), "reason": o.get("reason"), "steps": o.get("steps")})
    o["route"] = dict(route, steps_total=steps + int(o.get("steps") or 0), wall_s=round(time.time() - t0, 2))
    return r


NO_WAY_M = 1.0         # ours: a station this near is the body's own straight move, as before


def no_way_on() -> bool:
    """HOST2_NO_WAY=1: a placed walk for which the room has no way is measured again with each link's own box, then refused; 0: driven in a
    straight line to the station, through what stands between (lab 5, 12-22: into bench A2, 4657 N)."""
    import os

    return os.environ.get("HOST2_NO_WAY", "0") == "1"


def _no_way(adapter, ses, a, *, occ, radius, table, to_room, act, footprint, env, t0):
    """The room had no way for the body as it was measured.  -> the act result (placed after a closer measure, or refused), None = as before."""
    from . import nav as N
    from .. import scene as SC

    st = table[a["station"]]
    x, y, _yaw = adapter.base_xy_yaw(ses)
    here, o_room = to_room((x, y)), to_room(st["origin_xy"])
    if math.dist(here, to_room(st["approach_xy"])) <= NO_WAY_M or getattr(ses, "station", None) == a["station"]:
        return None

    def way(rad, fp):
        goal, _gv = N.approach_at(occ, adapter, dict(st, origin_xy=o_room), float(a.get("u_m") or 0.0), rad, fp)
        goal = goal or to_room(st["approach_xy"])
        p = plan(occ, rad, here, goal)
        return bool(p.get("ok") or (fp is not None and occ.path_outline(here, goal, fp).get("ok")))
    if way(radius, footprint):
        return None                                          # the way is there; it was not placed for another reason: driven, as before
    m = measure_radius(adapter, ses, own=True)
    b, f0 = m["box_body_m"], getattr(adapter, "footprint_m", lambda _s: None)(ses)
    fp = tuple(b) if f0 is None else (min(f0[0], b[0]), max(f0[1], b[1]), min(f0[2], b[2]), max(f0[3], b[3]))
    r = max(-fp[2], fp[3]) + SC.PATH_MARGIN_M
    if footprint is not None and way(r, fp):
        out = _placed(adapter, ses, a, occ=occ, radius=r, table=table, to_room=to_room, act=act, footprint=fp, env=env, t0=t0)
        if out is not None:
            out["outcome"].setdefault("route", {})["own_boxes"] = m["farthest_link"]
            return out
    msg = (f"no way through the room to {a['station']} for the body as it stands: it reaches {fp[1]:.2f} m ahead, {-fp[0]:.2f} m behind, {fp[3]:.2f} m "
           f"to the left and {-fp[2]:.2f} m to the right of its middle ({str(m['farthest_link']).replace('_link', '')} is farthest out"
           + (f"; carried: {', '.join(map(str, m['carried']))}" if m["carried"] else "") + "); it has not moved")
    o = ses._outcome("base", "refused", 0, reason="NO_WAY", message=msg)
    o["route"] = {"planned": False, "why": "no way", "radius_m": round(r, 4), "footprint_m": [round(float(v), 4) for v in fp], "wall_s": round(time.time() - t0, 2)}
    return {"outcome": o, "state": ses.observe()}


def walk(adapter, ses, a, *, occ, radius, table, to_room, act, footprint=None, env=None):
    """Drive the body to station a['station'] of the room through the aisles.  table: the body-level station table in the env frame
    (scene.stations); to_room(xy) -> room-frame xy; act(ses, action) -> the body's own act result.  -> act result (outcome merged).
    12-20: the walk ends at the approach point of the asked position u_m on the line (nav.approach_at, oriented footprint when given);
    a body with a path follower (adapter.follow) drives the whole path continuously, else one base move per way-point."""
    from . import nav as N

    name = a["station"]
    st = table.get(name)
    t0 = time.time()
    if st is None or st.get("approach_xy") is None:
        return act(ses, a)                                  # the body's own answer (UNKNOWN_STATION / its straight move)
    if place_on() and env is not None and getattr(adapter, "place_base", None) is not None:
        r = _placed(adapter, ses, a, occ=occ, radius=radius, table=table, to_room=to_room, act=act, footprint=footprint, env=env, t0=t0)
        if r is not None:
            return r
        if no_way_on():
            r = _no_way(adapter, ses, a, occ=occ, radius=radius, table=table, to_room=to_room, act=act, footprint=footprint, env=env, t0=t0)
            if r is not None:
                return r
    x, y, _yaw = adapter.base_xy_yaw(ses)
    backed = back_out(adapter, ses, occ=occ, radius=radius, table=table, to_room=to_room, act=act, footprint=footprint, goal_station=name)
    if backed is not None and backed.get("stop") is not None:
        return backed["stop"]
    if backed is not None:
        x, y, _yaw = adapter.base_xy_yaw(ses)
    here = to_room((x, y))
    o_room = to_room(st["origin_xy"])
    off = (st["origin_xy"][0] - o_room[0], st["origin_xy"][1] - o_room[1])          # room frame -> env frame
    u = float(a.get("u_m") or 0.0)
    goal, gv = N.approach_at(occ, adapter, dict(st, origin_xy=o_room), u, radius, footprint)
    if goal is None:
        goal, gv = to_room(st["approach_xy"]), st.get("approach_v_m")
    app_env = (goal[0] + off[0], goal[1] + off[1])
    p = plan(occ, radius, here, goal)
    route = {"planned": p.get("ok"), "path_m": p.get("length_m"), "points_room": p.get("points"), "why": p.get("why"),
             "radius_m": round(radius, 4), "footprint_m": None if footprint is None else [round(v, 4) for v in footprint],
             "approach_v_m": gv, "u_m": u, "legs": [] if backed is None else [backed["leg"]]}
    if not p.get("ok") or len(p["points"]) <= 2:
        r = act(ses, a)
        r["outcome"]["route"] = dict(route, direct=True, wall_s=round(time.time() - t0, 2))
        return r
    pts = [(q[0] + off[0], q[1] + off[1]) for q in p["points"][1:-1]] + [app_env]
    follow = getattr(adapter, "follow", None)
    if follow is not None:
        # 12-21 round 3: the path's last leg runs straight along the station's normal (from a point FINAL_LEG_M behind the approach
        # point), so the body arrives facing the station and its own move in needs no turn there (a turn beside a stool, ws_gc)
        f = (math.cos(st["facing_yaw"]), math.sin(st["facing_yaw"]))
        pre = (goal[0] - FINAL_LEG_M * f[0], goal[1] - FINAL_LEG_M * f[1])
        prev = p["points"][-2] if len(p["points"]) >= 2 else here
        if occ.clearance(pre) >= radius and occ.segment_free(pre, goal, radius) and occ.segment_free(prev, pre, radius) \
                and math.dist(prev, goal) > 1e-3:
            pts = pts[:-1] + [(pre[0] + off[0], pre[1] + off[1]), app_env]
            route["final_leg_m"] = FINAL_LEG_M
    if follow is not None:
        f = follow(ses, [(x, y)] + pts)
        route["follow"] = f
        route["legs"].append({"to_room": [round(c, 3) for c in goal], "status": f["status"], "reason": f["reason"], "steps": f["steps"],
                              "mode": "follow"})
        if f["status"] != "reached":
            ses.station = None
            o = ses._outcome("base", "stopped", f["steps"], reason=f["reason"], message=f["message"],
                             **{k: v for k, v in f.items() if k.startswith("contact")})
            o["route"] = dict(route, stopped_at_leg=0, wall_s=round(time.time() - t0, 2))
            o["station"] = None
            return {"outcome": o, "state": ses.observe()}
        ses.station = None
        r = act(ses, a)
        o = r["outcome"]
        route["legs"].append({"to": name, "status": o.get("status"), "reason": o.get("reason"), "steps": o.get("steps")})
        o["route"] = dict(route, steps_total=int(f["steps"]) + int(o.get("steps") or 0), wall_s=round(time.time() - t0, 2))
        return r
    stations = ses.stations
    added = []
    steps = 0
    try:
        for i, w in enumerate(pts[:-1]):
            if math.dist(w, (x, y)) < 0.02 and i == 0:
                continue
            nxt = pts[i + 1]
            ln, v = via_line(adapter, w, _yaw_to(w, nxt))
            k = f"{VIA}{i}"
            stations[k] = ln
            added.append(k)
            r = act(ses, {"control": "base", "station": k, "u_m": 0.0, "v_m": v})
            o = r["outcome"]
            steps += int(o.get("steps") or 0)
            route["legs"].append({"to_room": [round(c, 3) for c in to_room(w)], "status": o.get("status"), "reason": o.get("reason"),
                                  "steps": o.get("steps")})
            if o.get("status") != "reached":
                o["route"] = dict(route, stopped_at_leg=i, wall_s=round(time.time() - t0, 2))
                o["station"] = None
                return r
        # the last way-point is the approach point: the asked base control from there (the body's own straight approach)
        ln, v = via_line(adapter, pts[-1], st["facing_yaw"])
        k = f"{VIA}{len(pts) - 1}"
        stations[k] = ln
        added.append(k)
        r = act(ses, {"control": "base", "station": k, "u_m": 0.0, "v_m": v})
        o = r["outcome"]
        steps += int(o.get("steps") or 0)
        route["legs"].append({"to_room": [round(c, 3) for c in to_room(pts[-1])], "status": o.get("status"), "reason": o.get("reason"),
                              "steps": o.get("steps")})
        if o.get("status") != "reached":
            o["route"] = dict(route, stopped_at_leg=len(pts) - 1, wall_s=round(time.time() - t0, 2))
            o["station"] = None
            return r
        r = act(ses, a)
        o = r["outcome"]
        steps += int(o.get("steps") or 0)
        route["legs"].append({"to": name, "status": o.get("status"), "reason": o.get("reason"), "steps": o.get("steps")})
        o["route"] = dict(route, steps_total=steps, wall_s=round(time.time() - t0, 2))
        return r
    finally:
        for k in added:
            stations.pop(k, None)
        if getattr(ses, "station", None) in added:
            ses.station = None


def back_out(adapter, ses, *, occ, radius, table, to_room, act, footprint=None, goal_station=None):
    """12-21 round 3 (R5): the first motion out of a station is straight back along its normal (the body's own base move on the line it
    stands at, same u, to the standoff at which the body - its walking footprint - is free on the floor: nav.approach_at), so the
    turn that follows happens clear of the station's furniture.  None when the body stands at no room station (or already that far
    back); else {"leg": ..., "stop": act result when the move did not end at the line}."""
    from . import nav as N

    cur = getattr(ses, "station", None)
    st0 = table.get(cur) if cur else None
    if st0 is None or cur == goal_station or st0.get("origin_xy") is None:
        return None
    x, y, _yaw = adapter.base_xy_yaw(ses)
    o_env = st0["origin_xy"]
    d = st0["direction_xy"]
    f = (math.cos(st0["facing_yaw"]), math.sin(st0["facing_yaw"]))
    fx = adapter.frame_from_front(o_env[0], o_env[1], 0.0, 0.0, st0["facing_yaw"], d)          # the frame at standoff 0, u 0
    rel = (x - fx[0], y - fx[1])
    u = rel[0] * d[0] + rel[1] * d[1]
    v = -(rel[0] * f[0] + rel[1] * f[1])
    lo, hi = (st0.get("u_range") or (-1e9, 1e9))[:2]
    u = min(max(u, float(lo)), float(hi))
    _app, vb = N.approach_at(occ, adapter, dict(st0, origin_xy=to_room(o_env)), u, radius, footprint)
    if vb is None or vb <= v + 0.02:
        return None
    r = act(ses, {"control": "base", "station": cur, "u_m": round(u, 4), "v_m": round(float(vb), 4)})
    o = r["outcome"]
    leg = {"back_out": cur, "u_m": round(u, 4), "from_v_m": round(v, 4), "to_v_m": round(float(vb), 4), "status": o.get("status"),
           "reason": o.get("reason"), "steps": o.get("steps")}
    if o.get("status") != "reached":
        o["route"] = {"legs": [leg], "stopped_at_leg": "back_out"}
        o["station"] = None
        return {"leg": leg, "stop": r}
    return {"leg": leg, "stop": None}


def body_pose_w(path):
    """World pose (x y z qx qy qz qw) of one rigid body now, read from the physics engine by its prim path; None if it is no rigid body."""
    import numpy as np
    from isaaclab_physx.physics import PhysxManager

    try:
        T = PhysxManager.get_physics_sim_view().create_rigid_body_view([path]).get_transforms()
    except Exception:  # noqa: BLE001
        return None
    T = T.detach().cpu().numpy() if hasattr(T, "detach") else (T.numpy() if hasattr(T, "numpy") else np.asarray(T))
    T = np.asarray(T, float).reshape(-1, 7)
    return T[0] if len(T) else None


def own_box(bc, p):
    """(lo, hi) of what belongs to link p itself, in its frame: the links below it in the body's tree are left out.  None: nothing to see."""
    import numpy as np
    from pxr import UsdPhysics

    pts = []

    def take(q):
        for c in q.GetFilteredChildren(_all_prims()):
            if c.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            if any(d.HasAPI(UsdPhysics.RigidBodyAPI) for d in c.GetFilteredChildren(_all_prims())):
                take(c)
                continue
            r = bc.ComputeRelativeBound(c, p).ComputeAlignedRange()
            if not r.IsEmpty():
                pts.append(np.array(r.GetMin(), float))
                pts.append(np.array(r.GetMax(), float))
    take(p)
    return (np.min(pts, axis=0), np.max(pts, axis=0)) if pts else None


def _all_prims():
    from pxr import Usd

    return Usd.TraverseInstanceProxies()


def measure_radius(adapter, ses, own=False) -> dict:
    """The body's planar radius as it stands now (arms as they are; a walk starts tucked): the largest horizontal distance from the
    body's frame origin of any corner of any link's box (the link prim's own USD bounds, moved to the link's simulated pose).  Measured
    on the body in the scene, from no robot-specific number.
    12-22 own: each link's own box.  A link's USD bound holds the links below it in the tree too, as they stood when the body
    was built (arm stretched out): an upper arm that leans outward counted 0.31 m more than the arm is wide."""
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics

    from isaaclab.sim.utils.stage import get_current_stage

    art, path = adapter.body_art(ses), adapter.body_path(ses)
    st = get_current_stage()
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
    P = art.data.body_link_pose_w
    P = P.torch if hasattr(P, "torch") else P
    P = P.detach().cpu().numpy()[0] if hasattr(P, "detach") else np.asarray(P)[0]
    names = list(art.body_names)
    x, y, _yaw = adapter.base_xy_yaw(ses)
    best, which, n = 0.0, None, 0
    ext = [1e9, -1e9, 1e9, -1e9]                 # body-frame box of every link box corner (x_lo, x_hi, y_lo, y_hi), 12-20
    cy_, sy_ = math.cos(_yaw), math.sin(_yaw)
    from .place import q2R

    for p in Usd.PrimRange(st.GetPrimAtPath(path)):
        if not p.HasAPI(UsdPhysics.RigidBodyAPI) or p.GetName() not in names:
            continue
        b = own_box(bc, p) if own else bc.ComputeUntransformedBound(p).ComputeAlignedRange()
        if b is None or (not own and b.IsEmpty()):
            continue
        lo, hi = b if own else (np.array(b.GetMin(), float), np.array(b.GetMax(), float))
        pose = P[names.index(p.GetName())]
        R = q2R(pose[3:7])
        for cx in (lo[0], hi[0]):
            for cy in (lo[1], hi[1]):
                for cz in (lo[2], hi[2]):
                    w = R @ np.array([cx, cy, cz]) + pose[:3]
                    d = math.hypot(w[0] - x, w[1] - y)
                    bx, by = cy_ * (w[0] - x) + sy_ * (w[1] - y), -sy_ * (w[0] - x) + cy_ * (w[1] - y)
                    ext = [min(ext[0], bx), max(ext[1], bx), min(ext[2], by), max(ext[3], by)]
                    if d > best:
                        best, which = d, p.GetName()
        n += 1
    carried = []                                  # 12-21 round 3 (R5): an item held in a hand moves with the body: its box counts
    for hand in getattr(adapter, "HANDS", ()) or ():
        try:
            o = adapter.gripped(ses, hand)
            pth = (getattr(ses, "objects", {}) or {}).get(o) if o else None
        except Exception:  # noqa: BLE001
            pth = None
        if not pth:
            continue
        q = st.GetPrimAtPath(pth.replace("env_.*", "env_0"))
        if not q or not q.IsValid():
            continue
        r = bc.ComputeUntransformedBound(q).ComputeAlignedRange()
        if r.IsEmpty():
            continue
        lo, hi = np.array(r.GetMin(), float), np.array(r.GetMax(), float)
        # the item's box at its SIMULATED pose, as the links above.  Its USD pose stays where the item stood when the scene
        # was built: a vial carried to the next bench made a body 12 m long, no path fitted and the walk was driven into a cabinet
        pw = body_pose_w(pth.replace("env_.*", "env_0"))
        if pw is None:
            continue
        Rw = q2R(pw[3:7])
        for cx in (lo[0], hi[0]):
            for cy in (lo[1], hi[1]):
                for cz in (lo[2], hi[2]):
                    w = Rw @ np.array([cx, cy, cz]) + pw[:3]
                    bx, by = cy_ * (w[0] - x) + sy_ * (w[1] - y), -sy_ * (w[0] - x) + cy_ * (w[1] - y)
                    ext = [min(ext[0], bx), max(ext[1], bx), min(ext[2], by), max(ext[3], by)]
                    best = max(best, math.hypot(w[0] - x, w[1] - y))
        carried.append(o)
    return {"radius_m": round(float(best), 4), "farthest_link": which, "links": n, "box_body_m": [round(float(v), 4) for v in ext],
            "carried": carried}
