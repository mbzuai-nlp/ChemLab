"""the start of one training try, varied (HOST2_VARY >= 1; what, why and the limits: rua/host2/room/vary.py).  Nothing the verb needs is changed: what a try begins from is measured
after it (facts, state, pictures, the reward's first reading, the helper's snapshot), so all of it says where things are now.

things(port, key, row)         what stands free on one of the task's pads near the robot, off the middle of its place and turned.  Left alone: cupboards, fridges and the lab's tables, what a hand holds, what stands in a rack, a holder, an
                               instrument, what carries another thing, what a hand has put down itself (it stands off the middle already), what leans.
stand(port, row, stood, key)   the robot beside the end of its walk, the empty hands a little elsewhere.  A place where the body would not stand free, or from which a point of the step that a hand
                               reaches from today's place is out of reach, is not taken.
Both on the simulator's thread, in inference mode.  A thing that does not stay where it was set, or moves another, goes back.  An error leaves the start as it is and is told in the record."""
from __future__ import annotations

import contextlib
import math
import time

from ..room import vary as V

NEAR_M = 1.0                     # of the robot's place
MIDDLE_M = 0.003                 # nearer to the middle than this: set there by the lab
LEAN_DEG = 3.0
IN_IT_M = 0.006                  # something this near on a side: it stands in a rack or a holder
SETTLE_S = 0.15
SMALL = ("door", "valve", "regulator", "pipette", "scrape")      # steps with a point the reach check does not know (a handle's way, the tool's own stand): the robot at most PROVEN_M beside its place
RAYS, HEIGHTS = 72, 3             # 12-24: 36 let a pipette shaft slip between two of them at 0.1 m
_MINE = {}                       # {body name: (x, y)} where this module set a thing: it may be set anew


def _phys():
    import carb
    import omni.physx

    return carb, omni.physx.get_physx_scene_query_interface()


def _capped(inner, n) -> bool:
    """Its own cap sits on it (a cap that lies beside its open bottle is a thing like any other: an earlier check)."""
    sc = inner.P(f"{n}/ScrewCap")
    return f"{n}_cap" in inner.env.scene.rigid_objects.keys() and sc is not None and bool(sc.on[int(getattr(inner, "env_index", 0))])


def own_place(place) -> bool:
    """The task's own working places are its pads (hood_pad, bench_pad, ..).  A cupboard, a fridge, a table of the lab with its waste bottle are everybody's: what stands there stays."""
    return str(place or "").endswith("_pad")


def _asked_place(port, row) -> dict | None:
    """The empty place this step sets its thing down on, as a neighbour that must keep its room: without it a neighbour could be drawn nearer to a place that is empty now (12-24, offline: more than 5 mm
    nearer in 29 of 280 draws of lab 2, 68 of 380 of lab 4, 44 of 320 of lab 5)."""
    if not row or row.get("verb_class") != "place" or not row.get("item"):
        return None
    from matterix_tasks.chemlab_embodied import crosswalk as X

    inner = port._inner()
    try:
        n = inner.scene.containers[row["item"]]
        loc = port._location(inner, row.get("target"))
        t = inner.scene.target(loc, row["item"]) if isinstance(loc, dict) else None
        if t is None or isinstance(t, (list, tuple)):
            return None
        spec = X.asset_spec(inner.scene.assets[n])
        x, y, z = [float(v) for v in t.rest_w[:3]]
    except Exception:  # noqa: BLE001 - a target with no place of its own
        return None
    return {"cid": None, "n": "(the place of this step)", "x": x, "y": y, "px": x, "py": y, "at": (x, y), "z": z - float(spec.get("base_offset_m", 0.0)), "r": float(spec.get("radius_m", 0.03)),
            "h": float(spec.get("height_m", 0.1)), "cap": False}


def _standing(port) -> list:
    """What may be set anew: [{cid, n, x, y (the middle of its place), px, py, z (its foot), r, h, tol, q}]."""
    from matterix_tasks.chemlab_embodied import crosswalk as X

    from rua.skills.place.facts import place_tolerance, seat_of

    from . import assist as AS

    inner = port._inner()
    held, out = set(AS.hands_hold(port)), []
    bx, by = AS._body_xy(port)
    o = [float(c) for c in port.SC.env_origin(inner)]
    for cid, n in (getattr(inner.scene, "containers", None) or {}).items():
        if n in held or n not in inner.env.scene.rigid_objects.keys():
            continue
        p, q = inner.pose(n)
        x, y = float(p[0]), float(p[1])
        if math.hypot(x + o[0] - bx, y + o[1] - by) > NEAR_M or float(inner.tilt_deg(q)) > LEAN_DEG:
            continue
        loc = inner.where(n)[0]
        if not loc or loc.get("robot") or loc.get("on") or loc.get("instrument") or not own_place(loc.get("place")):
            continue
        t = inner.scene.target(dict(loc), cid)
        if t is None or isinstance(t, (list, tuple)) or getattr(t, "kind", None) not in ("pad", "storage") or getattr(t, "item_rot_w", None) is not None or seat_of(inner, n, t) is not None:
            continue
        spec = X.asset_spec(inner.scene.assets[n])
        r, foot = float(spec.get("radius_m", 0.03)), float(p[2]) - float(spec.get("base_offset_m", 0.0))
        mx, my = float(t.rest_w[0]), float(t.rest_w[1])
        if math.hypot(x - mx, y - my) > MIDDLE_M and math.dist(_MINE.get(n, (9e9, 9e9)), (x, y)) > MIDDLE_M:
            continue                                                     # a hand has put it there
        out.append({"cid": cid, "n": n, "x": mx, "y": my, "px": x, "py": y, "z": foot, "r": r, "h": float(spec.get("height_m", 0.1)), "tol": place_tolerance(t.kind, r), "q": q, "p": p, "cap": _capped(inner, n)})
    return out


def _room_of(port, j, all_):
    """(dx, dy) -> {neighbour: free room in m from the thing's wall, with its foot there} | None: its foot would not stand flat.  Other movable things: as round as their radius, where they stand now
    (`at` of all_); everything else: looked along RAYS lines at HEIGHTS heights in the lab's own shapes."""
    carb, q = _phys()
    inner = port._inner()
    o, own = [float(c) for c in port.SC.env_origin(inner)], str(port.SC.STATE["adapter"].body_path(port.body[0])).rstrip("/") + "/"
    others = {k["n"]: k for k in all_ if k["n"] != j["n"]}
    parts = lambda k: (k["n"], f"{k['n']}_cap") if k["cap"] else (k["n"],)  # noqa: E731
    mine = lambda e: any(e.endswith("_" + m) or e == m for m in parts(j))  # noqa: E731

    def flat(x, y):
        for k in range(9):
            a, rr = k * math.pi / 4, 0.0 if k == 8 else j["r"] + 0.002
            zs = []

            def rep(h):
                e = str(h.rigid_body or h.collision).rsplit("/", 1)[-1]
                if not mine(e) and not str(h.collision).startswith(own):
                    zs.append(float(h.position[2]))
                return True
            q.raycast_all(carb.Float3(x + rr * math.cos(a), y + rr * math.sin(a), j["z"] + o[2] + 0.02), carb.Float3(0.0, 0.0, -1.0), 0.05, rep)
            if not zs or abs(max(zs) - j["z"] - o[2]) > 0.003:
                return False
        return True

    def room(dx, dy):
        x, y = j["x"] + o[0] + dx, j["y"] + o[1] + dy
        if not flat(x, y):
            return None
        out = {}
        for n, k in others.items():
            if abs(k["z"] - j["z"]) < max(j["h"], k["h"]):
                g = math.hypot(k["at"][0] - x + o[0], k["at"][1] - y + o[1]) - k["r"] - j["r"]
                if g < 2 * V.COMFORT_M:
                    out[n] = g
        names = [m for k in others.values() for m in parts(k)]
        for i in range(HEIGHTS):
            z = j["z"] + o[2] + 0.012 + (j["h"] - 0.018) * i / (HEIGHTS - 1)
            for k in range(RAYS):
                a = 2.0 * math.pi * k / RAYS
                c, s = math.cos(a), math.sin(a)

                def rep(h):                                              # all along the line, not the first alone: the thing itself still stands where the last try left it and hid what is behind it
                    e, w = str(h.rigid_body or h.collision).rsplit("/", 1)[-1], str(h.collision)
                    if not (mine(e) or w.startswith(own) or any(e.endswith("_" + m) or e == m for m in names)):
                        out[w] = min(out.get(w, 9.0), float(h.distance) + 0.002)
                    return True
                q.raycast_all(carb.Float3(x + (j["r"] + 0.002) * c, y + (j["r"] + 0.002) * s, z), carb.Float3(c, s, 0.0), 1.5 * V.COMFORT_M, rep)
        return out
    return room


def things(port, key, row=None) -> dict:
    """-> {"set": {cid: [mm along x, mm along y, degrees]}, "left": how many had no room elsewhere, ...}"""
    from . import assist as AS

    t0 = time.time()
    inner = port._inner()
    GA, _P, M4 = AS._god()
    J, out, left = _standing(port), {}, 0
    to = _asked_place(port, row)
    A = J + ([to] if to else [])
    for j in J:
        j["at"] = (j["px"], j["py"])
    snap, jobs, free = AS.snapshot(port), [], []
    for j in J:                                                          # which of them may be set anew
        today = _room_of(port, j, A)(0.0, 0.0)
        if today is None or min(today.values(), default=1.0) < IN_IT_M:
            continue
        try:
            riders = [r for r in M4._riders(inner, j["n"], j["p"]) if not (j["cap"] and r[0] == f"{j['n']}_cap")]
        except Exception:  # noqa: BLE001
            riders = []
        if not riders:
            free.append(j)
    for j in free:                                                       # today's room is the one between the middles, not the one the last try left (12-24: with that the bottles crept together, 84 mm for 93)
        j["at"] = (j["x"], j["y"])
    rooms = {j["n"]: _room_of(port, j, A) for j in free}
    today = {n: r(0.0, 0.0) for n, r in rooms.items()}
    for j in free:
        rnd = V.rng(key, j["cid"])
        near = min([math.hypot(k["x"] - j["x"], k["y"] - j["y"]) for k in A if k is not j and abs(k["z"] - j["z"]) < 0.05] or [1.0])      # its own place stays the nearest one of its shelf
        dx, dy = (0.0, 0.0) if today[j["n"]] is None else V.off_middle(rnd, min(V.OFF_M, 0.5 * j["tol"], 0.4 * near), rooms[j["n"]], today=today[j["n"]])
        if not (dx or dy):
            left += 1
        jobs.append(dict(j, dx=dx, dy=dy, turn=rnd.uniform(-V.TURN_DEG, V.TURN_DEG)))
        j["at"] = (j["x"] + dx, j["y"] + dy)
    if not jobs:
        return {"set": {}, "left": left, "s": round(time.time() - t0, 2)}

    def write(j, x, y, turn):
        w = math.radians(turn) / 2
        q0 = tuple(float(c) for c in j["q"])
        from matterix_tasks.chemlab_embodied.reach import qmul

        q1 = qmul((0.0, 0.0, math.sin(w), math.cos(w)), q0)
        p0, p1 = tuple(float(c) for c in j["p"]), (x, y, float(j["p"][2]) + 0.0005)
        c, cap = f"{j['n']}_cap", None
        if j["cap"]:
            pc, qc = inner.pose(c)
            cap = AS.goes_along(p1, q1, p0, q0, pc, qc)
        GA._write_pose(inner, j["n"], p1, q1)
        if cap is not None:
            GA._write_pose(inner, c, *cap)
    with AS._Hold(port):
        for j in jobs:
            write(j, j["x"] + j["dx"], j["y"] + j["dy"], j["turn"])
        inner.hold(SETTLE_S)
        ours = {m for j in jobs for m in ((j["n"], f"{j['n']}_cap") if j["cap"] else (j["n"],))}
        bad = [j for j in jobs if math.hypot(float(inner.pose(j["n"])[0][0]) - j["x"] - j["dx"], float(inner.pose(j["n"])[0][1]) - j["y"] - j["dy"]) > 0.002 or float(inner.tilt_deg(inner.pose(j["n"])[1])) > LEAN_DEG]
        ours |= _carried_names(port)                                     # a full litre in the hand settles by itself while the things settle: nobody pushed it (acetanilide step 111: 5 of 10 undone)
        pushed = [n for n in AS.disturbed(port, dict(snap, poses={n: p for n, p in snap["poses"].items() if n not in ours}))]
        if bad or pushed:                                                # all as it was: which of them did it is not worth a second try
            r = AS.put_back(port, snap)
            inner.hold(SETTLE_S)
            return {"set": {}, "undone": {"did_not_stay": [j["cid"] for j in bad][:4], "moved_others": pushed[:4], "put_back": len(r["items"])}, "s": round(time.time() - t0, 2)}
    for j in jobs:
        _MINE[j["n"]] = (j["x"] + j["dx"], j["y"] + j["dy"])
        out[j["cid"]] = [round(1e3 * j["dx"], 1), round(1e3 * j["dy"], 1), round(j["turn"], 1)]
    if len(port.body) > 4:
        port.body[4] = None                                              # as after the helper: the contact sensing is made again for the verb
    return {"set": out, "left": left, "s": round(time.time() - t0, 2)}


# ------------------------------------------------------------------------------------------------ the robot
@contextlib.contextmanager
def hands_at(ad, x, y, z):
    """The body's ready posture (HandBody.ready_pose) with its hands waiting at x ahead, y aside, from the height z down; everything it checks it checks as always."""
    was = {k: ad.__dict__.get(k) for k in ("READY_XY_M", "READY_Z_M", "READY_BENT_XY_M", "_ready")}
    try:
        ad.READY_XY_M = ((x, y), *type(ad).READY_XY_M)
        ad.READY_Z_M = (z, *[v for v in type(ad).READY_Z_M if v < z - 0.02])
        if was["_ready"] is not None:
            ad._ready = {}                                               # a body that keeps its postures by height only
        yield
    finally:
        for k, v in was.items():
            if v is None:
                ad.__dict__.pop(k, None)
            else:
                setattr(ad, k, v)


def _points(port, row) -> list:
    """World points of the step a hand goes to: its thing, its target, what it is drawn from, the grip of its part."""
    inner = port._inner()
    o, P = [float(c) for c in port.SC.env_origin(inner)], []
    plan = row.get("plan") or {}
    for c in {row.get("item"), row.get("target"), plan.get("source"), plan.get("container"), plan.get("target"), *(row.get("args") or [])}:
        n = (getattr(inner.scene, "containers", None) or {}).get(c) if isinstance(c, str) else None
        try:
            if n is not None:
                P.append([float(v) + w for v, w in zip(inner.pose(n)[0], o)])
            elif c and row.get("verb_class") == "place":
                loc = port._location(inner, c)
                t = inner.scene.target(loc, row.get("item")) if isinstance(loc, dict) else None
                if t is not None and not isinstance(t, (list, tuple)):
                    P.append([float(v) + w for v, w in zip(t.rest_w, o)])
        except Exception:  # noqa: BLE001 - a name with no place of its own
            pass
    return P


def _carried_names(port) -> set:
    """The bodies the hands hold, their caps and what rides on them (a condenser in a flask's neck)."""
    from . import assist as AS, stand_clear as SC_

    inner = port._inner()
    h = SC_.carried(inner, AS.hands_hold(port))
    return {m for n in h for m in (n, f"{n}_cap")} | set(AS._riding(inner, h) if h else ())


def _in_hand(port) -> tuple:
    """The prim paths of what the hands hold, its cap and what rides on it: they go along with the body (as assist._in_hand_paths)."""
    sc, names = port._inner().env.scene, _carried_names(port)
    return tuple(str(sc[n].cfg.prim_path).replace("env_.*", "env_0").rstrip("/") + "/" for n in sorted(names) if n in sc.rigid_objects.keys())


def _free(port, x, y, f, mine) -> bool:
    """stand_clear._shapes_free, but what the robot carries itself is no obstacle (12-23: with a bottle in the hand no place but today's was ever found free: the fingers, a few centimetres on, met their own bottle)."""
    from . import stand_clear as SC_

    if SC_._shapes_free(port, x, y, f):
        return True
    met = SC_._shapes_free.met
    return bool(met and mine) and all(isinstance(m, (list, tuple)) and (str(m[0]) + "/").startswith(mine) for m in met)


def stand(port, row, stood, key) -> dict:
    """-> {"beside_mm", "back_mm", "hands": [x, y, z]} against the place where the verb would have begun."""
    from . import assist as AS, stand_clear as SC_

    t0 = time.time()
    inner, ad, bs = port._inner(), port.SC.STATE["adapter"], port.body[0]
    station = port.body[2]
    st = port.SC.stations(inner).get(station)
    if st is None or getattr(ad, "ready_pose", None) is None or not hasattr(ad, "READY_XY_M"):
        return {"why_not": "no station, or a body without a ready posture"}
    rnd, (left, back, turn) = V.rng(key, "stand"), SC_._where(port, st)
    if abs(turn) > math.radians(2.0):
        return {"why_not": "the robot stands turned"}
    proven = bool(stood and stood.get("u_m") is not None) or row.get("verb_class") in SMALL
    f, d = float(st["facing_yaw"]), st["direction_xy"]
    sg = -math.sin(f) * float(d[0]) + math.cos(f) * float(d[1])          # which way along the line is the robot's left
    pts, ok = _points(port, row), None
    if pts:
        import numpy as np

        reach = SC_._reach(ad, bs, inner)
        x0, y0, _yaw = ad.base_xy_yaw(bs)
        A = np.asarray(pts, float) - [float(x0), float(y0), 0.0]
        A = np.stack([A[:, 0] * math.cos(f) + A[:, 1] * math.sin(f), -A[:, 0] * math.sin(f) + A[:, 1] * math.cos(f), A[:, 2]], 1)
        ok = None if reach is None else (lambda b, a, was=np.asarray(reach(A)): bool((~was | np.asarray(reach(A + [a, -b, 0.0]))).all()))
    hx, hy, hz = rnd.uniform(*V.HAND_X_M), rnd.uniform(*V.HAND_Y_M), rnd.uniform(*V.HAND_Z_M)
    out, go = {"hands": [round(hx, 3), round(hy, 3), round(hz, 3)]}, (0.0, 0.0)
    mine, had, snap, base0 = _in_hand(port), list(AS.hands_hold(port)), AS.snapshot(port), [float(q) for q in ad.base_xy_yaw(bs)]
    for _ in range(6):
        b, a = (rnd.uniform(-V.PROVEN_M, V.PROVEN_M), rnd.uniform(0.0, V.PROVEN_M)) if proven else (rnd.uniform(-V.U_M, V.U_M), rnd.uniform(0.0, V.BACK_M))
        if ok is not None and not ok(b, a):
            continue
        v = float(ad.v_default) + back + a
        x, y = ad.frame_from_front(st["origin_xy"][0], st["origin_xy"][1], sg * (left + b), v, f, d)
        if _free(port, x, y, f, mine):
            go = (b, a)
            break
    keep = SC_._BESIDE.get(station)
    with hands_at(ad, hx, hy, hz):
        r = _go(port, station, st, sg * (left + go[0]), float(ad.v_default) + back + go[1], bool(go[0] or go[1]))
    r.update(_as_today(port, had, r, snap, base0, station))
    SC_._BESIDE.pop(station, None) if keep is None else SC_._BESIDE.__setitem__(station, keep)      # where the verb would have begun counts for the next one, not the few centimetres of this start
    now = SC_._where(port, st)
    return dict(out, beside_mm=round(1e3 * (now[0] - left), 1), back_mm=round(1e3 * (now[1] - back), 1), **({"proven": True} if proven else {}), **r, s=round(time.time() - t0, 2))


def _as_today(port, had, r, snap, base0, station) -> dict:
    """A varied start that went wrong becomes the start as without variation: the robot exactly where the verb would have begun, everything put back, the thing handed over there.  Two ways to go wrong:
    the hand no longer has what it held (sensitiser step 304: a 5 mm NMR tube lay on the floor), or the body touched something and stands 50 or 100 mm further back for it (PLGA step 181, 9 of 11)."""
    from . import assist as AS

    lost = [n for n in had if n not in AS.hands_hold(port)]
    if not lost and not r.get("touched"):
        return {}
    inner, ad, bs = port._inner(), port.SC.STATE["adapter"], port.body[0]
    with AS._Hold(port):
        ad.place(bs, base0[0], base0[1], float(port.SC.env_origin(inner)[2]), base0[2], station)
        inner.hold(2 * float(inner.dt))
        AS.put_back(port, snap)
        AS.ready_pose(port)
    names = {m: c for c, m in (getattr(inner.scene, "containers", None) or {}).items()}
    for n in [n for n in had if n not in AS.hands_hold(port)]:
        AS.give(port, names.get(n, n))
    return {"as_today": "lost" if lost else "touched", "lost": [names.get(n, n) for n in lost], "back_in_hand": all(n in AS.hands_hold(port) for n in had)}


def _go(port, station, st, u, v, moves) -> dict:
    """The body at (u, v) of the line as a walk sets it there, then the ready posture; what a hand holds goes along (as stand_clear.stand_at, but also for a few centimetres)."""
    from . import assist as AS, stand_clear as SC_

    inner, ad, bs = port._inner(), port.SC.STATE["adapter"], port.body[0]
    out = {}
    with AS._Hold(port):
        had = SC_.carried(inner, AS.hands_hold(port))
        if moves and not had:
            b = AS.stand(port, station, backs=tuple(round(v - float(ad.v_default) + q, 3) for q in (0.0, 0.05, 0.10)), u=u)
            out.update({k: b[k] for k in ("why_not", "touched") if b.get(k)})
        elif moves:
            AS._walk_pose(port)
            bs.walk_whole = True
            try:
                o = ad.act(bs, {"control": "base", "station": station, "u_m": u, "v_m": v})["outcome"]
            finally:
                bs.walk_whole = False
            if o.get("status") != "reached":
                out["why_not"] = (o.get("message") or o.get("reason") or "")[:160]
        r = AS.ready_pose(port)
        out["arrival"] = r.get("arrival")
        for n in [n for n in had if n not in AS.hands_hold(port)]:
            item = next((c for c, m in (getattr(inner.scene, "containers", None) or {}).items() if m == n), n)
            out.setdefault("again", []).append({"item": item, **{k: q for k, q in AS.give(port, item).items() if k in ("ok", "hand", "grip", "why_not")}})
    return out


def _job(port, f):
    if V.level() < 1 or getattr(port, "Q", None) is None or not getattr(port, "body", None):
        return None

    def job():
        import torch

        with torch.inference_mode():
            return f()
    try:
        return port.Q.submit(job, timeout=600.0)
    except Exception as exc:  # noqa: BLE001 - a start must never cost a verb: it then begins as it is
        return {"error": f"{type(exc).__name__}: {exc}"[:240]}


def key_of(lt, row, trains=True) -> str:
    """A training's try: another start each time; an exam's (HOST2_VARY_EXAM=1): the same one for every policy that is asked."""
    if not trains:
        return f"exam|{lt['task']}|{row.get('k')}"
    seed = (lt.get("open_info") or {}).get("start_seed")
    return f"{lt['ep'] if seed is None else seed}|{lt['task']}|{row.get('k')}|{lt['k']}"


def begin_things(port, key, row=None):
    return _job(port, lambda: things(port, key, row))


def begin_stand(port, row, stood, key):
    return None if row.get("verb_class") == "base" else _job(port, lambda: stand(port, row, stood, key))
