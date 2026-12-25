"""Where the robot stands when a pipetting or a pour begins (setting HOST2_START_REACH, default 0 = as before; asked by stand_clear.py after the measured places of stands.json).

The walk ends at the middle of the station's front line, whatever comes next.  For a dozen pipettings of the exam of 12-23 no hand gets from there to the tool; by hand they were all done, from a
place further along the same bench.  A person walks to where the arm reaches everything the step needs; so does the walk of the training, which is placed: with the setting on such a verb begins
at the place nearest to the middle of the line from which one hand finds a way to ALL the points of the step -
  pipette  the tool in its stand (with 2: and out of it at its open side, and in again), and with the same grip, the tool upright, its end over the opening and in the liquid of the source, over and in the target;
  pour     the vessel in the hand over the receiver's mouth and tipped about its lip as far as its own liquid needs (heldpour.py's own ways), its lip low and to the side first.
Where the present place serves, it stays.  Where no place serves the whole step: the nearest from which the tool can be taken; none: as before.  The check is the body's own
(rua/bodies/<body>/startreach.py: its joints, its own trunk and balance, the room as it stands; first the rule by which the facts name the hands that get there); a body without that file, a vessel
whose inside is not known: nothing is done.  The lab's real shapes must leave the body room there.  Only the place where the body stands: nothing is said of how the step is done, the facts tell
the place as always, and the robot may be driven in the step as before.  No judge, no verb, no thing of the lab is changed.
What was found once is kept in rua/bodies/<body>/start_reach.json and looked at first (3 s in place of 10 to 40); it is checked again every time.

place(port, row, station, st) -> {"stays": .. } | {"u_m": .., "v_m": ..} | {} with what was asked and how long it took; begin(...) does it (stand_clear.stand_at)."""
from __future__ import annotations

import importlib
import math
import os
import time
import types

import numpy as np

from . import start_reach_caps as CAPS, start_reach_place as PLACE

SETTING = "HOST2_START_REACH"                              # 1 on, 0 off; "look": only looked, nothing is moved (a check of the rule on a running lab)
#                                                            2 (or "look2"): the pipette also has to come out of its stand and in again (not shown by hand yet)
CLASSES = ("pipette", "pour")
STEP_M, FAR_M = 0.05, 0.80                                 # places along the line, this far to either side of its middle
ON = 3                                                     # so many steps beyond the first place that serves are looked at too
ROOM_DEG, PER_M = 100, 40.0                                # more swing than this is not better: the nearer place; and a place so much further on has to have so much more
BACKS_M = (0.0, 0.04, 0.10)                                # and this much further back than a walk stops, when none of the line serves
TURNS_DEG = tuple(range(-180, 180, 20))                    # the upright tool turned about the upright axis
TAKE_DEG = tuple(range(-120, 121, 15))                     # the level hand that takes the tool, turned about the upright axis
OUT_M = 0.065                                              # so far a tool is drawn out of its stand's ring before it goes up (done by hand: k 4 to 7 of the sensitiser's day)
LOWER_M = (0.0, -0.05, 0.04)                               # its place on the tool: the held place the facts name, and this much higher
LIP_M = 0.10                                                # a pour's lip this far over the receiver's mouth at the most (by hand 50 to 90 mm)
LIMIT_S, ALL_S = 30.0, 45.0                                             # of looking, for each question and for all (all points, then the tool alone; a pour: low and to the side, then from higher, then any way)


def mode(setting=SETTING) -> str:
    v = (os.environ.get(setting) or "0").strip()
    return "" if v in ("", "0") else v


def body_side(name):
    try:
        return importlib.import_module(f"rua.bodies.{name}.startreach")
    except ImportError:
        return None


def rz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# ------------------------------------------------------------------------------------------------ what a step needs
def _plan(port, row):
    """[tool plan of every load], as tool_rua.ToolUse makes them; None: no pipette (a syringe), or no plan."""
    from rua.isaac import tool_rua as TU
    from rua.skills.pipette import scene as PS

    STL, T = TU._mods()
    inner, full = port._inner(), dict(row.get("plan") or {})
    full["source"] = full.get("source") or full.get("container") or row.get("item")
    full["container"], full["target"] = full.get("container") or full["source"], full.get("target") or row.get("target")
    for k, c in (("source_at", full["source"]), ("target_at", full["target"])):        # where each stands now, as the verb's own session has it (room/port.py)
        at = None if full.get(k) or not c or not hasattr(port, "_loc_now") else port._loc_now(inner, c)
        full.update({k: at} if at else {})
    world = getattr(inner, "world", None)
    if world is not None and not full.get("fills"):
        full["fills"] = {c: T.fill_of_world(world, c) for c in (full.get("source"), full.get("container"), full.get("target")) if c and c in getattr(world, "containers", {})}
    if T.is_syringe((inner.scene.spec.containers.get(full.get("target")) or {}).get("type")):
        return None
    undo = _own_tool_set(inner, full)
    try:
        return _planned(inner, full, world, STL, T, PS)
    finally:
        if undo is not None:
            undo()


def _own_tool_set(inner, full):
    """As room/port.py's of that name (this is on the simulator's thread already): a vessel in an instrument whose inventory names another zone's pipettes."""
    try:
        from rua.host2.room import carrier as C

        at = full.get("source_at") if isinstance(full.get("source_at"), dict) else {}
        z = ((C.STATE.get("inv") or {}).get("tool_set_of") or {}).get(at.get("instrument"))
        t = inner.scene.target(dict(at), full.get("source")) if z else None
    except Exception:  # noqa: BLE001 - no room: the build's own rule
        return None
    if t is None:
        return None
    old, t.station = t.station, z
    return lambda: setattr(t, "station", old)


def _planned(inner, full, world, STL, T, PS):
    with PS.scene_doors(inner):
        tp = T.plan_tool(inner.scene, "pipette", full, world=world, fills=full.get("fills"), need_ik=False)
        if not tp.ok:
            return None
        plans, n = [tp], int(tp.strokes)
        if n > 1:                                          # the last load is drawn from the lowest level
            last = T.plan_tool(inner.scene, "pipette", full, world=world, fills=T.stroke_fills("pipette", full, dict(full.get("fills") or {}), n - 1, n), need_ik=False, tool=tp.tool)
            plans += [last] if last.ok else []
    name = STL.tool_names(tp.phases[0].station)[T.tool_key(tp.tool)]
    return types.SimpleNamespace(T=T, tool=tp.tool, plans=plans, name=name) if name in inner.env.scene.keys() else None


def _pipette(port, row, body, NS):
    """[[(hand, says(root), test(root))], [...]]: one per free hand, for the whole verb and for the tool alone; a text = not asked."""
    from rua.skills.pipette import reward as PR

    inner, ad, bs = port._inner(), port.SC.STATE["adapter"], port.body[0]
    t = _plan(port, row)
    if t is None:
        return "no pipette plan"
    kind = NS.KIND.match(t.name)
    side = NS.body_side(getattr(ad, "name", None))
    grips = (side.table().get("tools") or {}).get(kind.group(1) if kind else t.name) or [] if side else []
    o = np.array([float(c) for c in port.SC.env_origin(inner)])
    held = [h for h in ad.hands(bs) if ad.gripped(bs, h) == t.name or ad.holding(bs, h) == t.name]
    if held or not inner.docked.get(t.name, True):
        return "the tool is not in its stand"
    q = [float(c) for c in inner.env.scene[t.name].data.root_link_pose_w[int(getattr(inner, "env_index", 0))]]
    Rt, pt = side.KM.quat_to_mat(q[3:]), np.array(q[:3])
    p, R = inner._tool_pose(t.name)
    work = o + np.array([float(c) for c in t.T.add(p, t.T.mat_vec(R, t.tool.work_local))])
    grip = o + np.array([float(c) for c in t.T.add(p, t.T.mat_vec(R, t.tool.tcp_local))])
    from rua.skills._clear_turn import upright
    U = upright(grip - work)
    points = []
    for tp in t.plans:
        for ph in tp.phases:
            g = np.array([float(c) for c in PR.work_target(inner, ph)])
            rim = PR.opening(t, ph, [float(c) for c in g])[0]
            if rim is not None:
                points.append((f"over {ph.holder.cid}", o + np.array([g[0], g[1], float(rim) + 0.010])))
            points.append((f"in {ph.holder.cid}", o + g))
    seen, pts = set(), []
    for w, x in points:
        k = (w, *np.round(x, 3))
        if k not in seen:
            seen.add(k)
            pts.append((w, x))
    held_at = [("the tool", grip)] + [(w, x + np.array([0.0, 0.0, float(np.linalg.norm(grip - work))])) for w, x in pts]
    from rua.skills import _stand as ST
    ring, out, only = ST.ring(inner, t.name) if mode().endswith("2") else None, [], []
    e = (ring or {}).get("open")
    for h in ad.hands(bs):
        if ad.gripped(bs, h) or ad.holding(bs, h):
            continue
        def says(root, h=h):
            return _said(port, root, h, held_at)
        ways = []
        for how in getattr(body, "PINCHES", ((),)):          # (a body whose hand takes a tool in more ways than one names them; the same one to every point)
            for dh in getattr(body, "LOWER_M", LOWER_M):     # a level hand, its pinch round the tool at the held place, or some lower / higher on it: the same height in every vessel
                x = grip + np.array([0.0, 0.0, dh])
                fingers, take = body.pinches(bs, h, x, TAKE_DEG, *how)
                ways.append(([(fingers, take)], [(w, body.pinches(bs, h, y + np.array([0.0, 0.0, dh]), TURNS_DEG, *how)[1]) for w, y in held_at[1:]]))
        by = {}
        for g, fingers, poses in body.tool_grips(bs, h, grips, Rt, pt):      # and as this body's recorded grips take it
            by.setdefault(id(g), []).append((fingers, poses))
        for tries in by.values():
            R0, p0 = tries[0][1][0]
            ways.append((tries, [(w, [(rz(a) @ U @ R0, x + rz(a) @ U @ (p0 - work)) for a in TURNS_DEG]) for w, x in pts]))

        out.append((h, says, _Way(body, bs, h, ways)))
        only.append((h, lambda root, h=h: _said(port, root, h, held_at[:1]), _Way(body, bs, h, ways, out[-1][2].hands, False, (), out[-1][2].told)))
    if not out:
        return "no free hand"
    drawn = [[(h, says, test.drawn(e, ST.LIFT_M)) for h, says, test in r] for r in (out, only)] if e is not None else []
    return [*drawn, out, only]                              # every point of the verb from one place, the tool out of its stand and in again too; when there is none, the tool at least; then the same without the stand's way


class _Way:
    """Whether a hand gets the tool out of its stand and (carry) with the same grip to every other point of the verb."""

    def __init__(self, body, bs, h, ways, hands=None, carry=True, by=(), told=None):
        self.body, self.bs, self.h, self.ways, self.hands, self.carry, self.by = body, bs, h, ways, {} if hands is None else hands, carry, by
        self.told = {} if told is None else told             # {(place, way, which of its questions): answer}: what the ranks have in common is worked out once

    def drawn(self, e, lift):
        """The same, and the hand that took the tool, turned as it is, also gets it OUT_M out of its stand, towards e (world), and from there back in, `lift` higher (rua/skills/_stand.py)."""
        out, up = OUT_M * np.asarray(e, float), np.array([0.0, 0.0, lift])
        return _Way(self.body, self.bs, self.h, self.ways, self.hands, self.carry, (("drawn out of its stand", out), ("brought back", out + up), ("in over its place", up)), self.told)

    def tell(self, root, what, fingers, poses):
        k = (root[0], *what)
        if k not in self.told:
            self.told[k] = self.body.any_way(self.hand(root, fingers), poses)
        return self.told[k]

    def knows(self, root) -> bool:
        """Every way of taking the tool was asked from this place before: asking again takes no time worth counting."""
        for n, (tries, _carry) in enumerate(self.ways):
            for m in range(len(tries)):
                if (root[0], n, m, "") not in self.told:
                    return False
                if self.told[(root[0], n, m, "")][0]:
                    break
        return True

    def hand(self, root, fingers):
        k = (root[0], tuple(sorted(fingers.items())))
        if k not in self.hands:
            self.hands[k] = self.body.Hand(self.bs, self.h, root, fingers)
        return self.hands[k]

    def __call__(self, root) -> str:
        whys = []
        for n, (tries, carry) in enumerate(self.ways):
            why = "no pose"
            for m, (fingers, poses) in enumerate(tries):     # the tool in its stand first: out of reach from most places, and that is known without a picture of the room
                good, why = self.tell(root, (n, m, ""), fingers, poses)
                for w, by in self.by if good else ():        # only the turns that got that far
                    some, why = self.tell(root, (n, m, w), fingers, [(poses[i][0], poses[i][1] + by) for i in good])
                    good, why = [good[i] for i in some], why and f"{w}: {why}"
                    if not good:
                        break
                if good:
                    break
            if why:
                whys.append(f"the tool: {why}")
                continue
            for w, poses in carry if self.carry else ():
                good, why = self.tell(root, (n, "to", w), tries[0][0], poses)
                if not good:
                    whys.append(f"{w}: {why}")
                    break
            else:
                return ""
        return "; ".join(dict.fromkeys(whys))


def ways_there(port, root, x, h) -> list | None:
    """The ways in which the facts of a verb would say that this hand gets to x (world) with the wheels at that place: skills/_facts.py reach_ways, from a place where the robot does not stand yet.
    None: a body without a reach table."""
    from rua.skills import _facts as AF

    ad, bs = port.SC.STATE["adapter"], port.body[0]
    sess = types.SimpleNamespace(inner=port._inner(), ad=ad, bs=bs, spec=ad.spec)
    tab, g, d0, sg = AF.reach_table(sess), AF.grip_point(sess), AF.lowered(sess)[0], 1.0 if h == "left" else -1.0
    if tab is None:
        return None
    p, out = np.asarray(bs.to_action(np.asarray(x, float) - (root[2] - bs.root_p)), float), []      # the robot further on = the thing further back
    for k, _n in AF.WAYS:
        v, lo = (AF.reach_grip(tab, k, sg * p[1], p[2] + d0, g, w) for w in ("max_x_m", "min_x_m"))
        if v is not None and v >= p[0] and not (lo is not None and p[0] < lo - 0.02) and (w := AF.way_here(sess, h, k, [float(c) for c in p], g)):
            out.append(w)
    return out


def _said(port, root, h, points) -> str:
    """'' when the facts would say of every one of the points [(what, held place)] that this hand gets there (joints alone)."""
    for w, x in points:
        if ways_there(port, root, x, h) == []:
            return f"{w}: the {h} hand does not get there"
    return ""


def _pour(port, row, body, NS):
    from matterix_tasks.chemlab_embodied import pour_check as PC
    from rua.isaac import checks as CH

    from rua.bodies._twohand import heldroom as HR

    from . import heldpour as HP, heldstart as HS

    inner, ad, bs = port._inner(), port.SC.STATE["adapter"], port.body[0]
    plan = row.get("plan") or {}
    src, tgt = plan.get("container") or row.get("item"), plan.get("target") or row.get("target")
    sn, tn = CH.scene_name(inner, src), CH.scene_name(inner, tgt)
    h = next((s for s in ad.hands(bs) if sn in (ad.holding(bs, s), ad.gripped(bs, s))), None)
    if h is None:
        return "the vessel is not in a hand"
    side = NS.body_side(getattr(ad, "name", None))

    def hand(s):
        v = ad.observe(bs)["hands"][s]
        return bs.RA @ side.KM.quat_to_mat(v["quat_xyzw"]), bs.RA @ np.array(v["xyz"], float) + bs.oA
    go = types.SimpleNamespace(port=port, inner=inner, bs=bs, ad=ad, body=side, hand=hand, sess=types.SimpleNamespace(inner=inner, bs=bs, ad=ad))
    H = HP.Held(go, types.SimpleNamespace(src=sn, tgt=tn), h)
    if not H.known:
        return "the vessel's or the receiver's inside is not known"
    v0 = PC.fill_ml(inner, plan, getattr(inner, "world", None), sn, src)[0]
    v0 = float(plan["src_fill_ml_before"]) if v0 is None and plan.get("src_fill_ml_before") is not None else v0
    if v0 is None:
        return "the fill is not known"
    ak = PC.asked_of(plan, row.get("args"), v0, getattr(inner, "world", None), src)
    want = ak.get("asked_ml")
    runs = math.degrees(PC.tilt_for(H.pr, v0 * 1e-6, min(1e-7, 0.1e-6 * v0))[0])
    done = math.degrees(PC.tilt_for(H.pr, v0 * 1e-6, float(want) * 1e-6 if want is not None and want < 0.98 * v0 else None)[0])
    last = min(150.0, done + HP.PAST_DEG)
    F = HS.onto(H.vessel()[1][:, 2], HP.UP) @ H.vessel()[1]
    out, sg = [], 1.0 if h == "left" else -1.0
    ways = H.ways(runs)
    if not ways:
        return "no place for a vessel of that shape"
    of = tuple(NS._paths(inner, sn, f"{sn}_cap", tn, f"{tn}_cap"))
    fingers, palm = body.fingers_now(bs, h), body.palm_of(bs, h)
    # the palm link in the hand frame: Held speaks of the hand's frame, startreach of the palm link
    ranks = []
    low = [w for w in ways if w[1] <= LIP_M]
    side_, any_ = zip(HP.HEADINGS, HP.TURNS)                 # towards the hand's own side or away from it, the vessel held as it is, its lip low over the mouth as every pour by hand was;
    for (heads, turns), some in ((side_, low), (side_, [w for w in ways if w not in low]), (any_, ways)):      # from higher up, or another way round, only when that serves from nowhere
        if not some:
            continue
        motions, names = [], []
        for (t0, above, centre) in some:
            for hd in heads:
                a = math.radians(sg * hd)
                way = bs.RA @ np.array([math.cos(a), math.sin(a), 0.0])
                at = H.rim + np.array([0.0, 0.0, above])
                for spin in turns:
                    turn = HS.rot_z(spin) @ F
                    motions.append([palm(*H.hand_at(turn, way, 0.0, HP.over(H), True))] + [palm(*H.hand_at(turn, way, t0 + x * (last - t0), at, centre)) for x in HP.STEPS])
                    names.append((round(t0), round(1e3 * above), hd, spin))

        found = [None, None]

        def test(root, motions=motions, names=names, found=found):
            i, why = body.along(body.Hand(bs, h, root, fingers, of=of, **({"held": True} if HR.on() else {})), motions)           # HOST2_START_HELD: the vessel too
            found[:] = [None, None] if i is None else [names[i], motions[i]]
            return "" if i is not None else why
        test.way = found
        test.tilt = (round(runs), round(last))
        ranks.append([(h, lambda root: "", test)])
    return ranks


# ------------------------------------------------------------------------------------------------ the place
def spots(v_def, backs=BACKS_M) -> list:
    """[(u, v)] in the order they are looked at: along the line, the nearest to its middle first."""
    us = sorted((round(STEP_M * i, 3) for i in range(-int(round(FAR_M / STEP_M)), int(round(FAR_M / STEP_M)) + 1)), key=lambda u: (abs(u), -u))
    return [(u, round(v_def + b, 3)) for b in backs for u in us]


def place(port, row, station, st, shown=False) -> dict:
    """shown: only the place of the body's list from which this step was done by hand ("hand"), the check made again; nothing is looked for."""
    from . import assist as AS, nearstart as NS, stand_clear as SC_

    t0 = time.time()
    inner, ad, bs = port._inner(), port.SC.STATE["adapter"], port.body[0]
    body = body_side(getattr(ad, "name", None))
    if body is None or row.get("verb_class") not in CLASSES + CAPS.CLASSES + PLACE.CLASSES or not hasattr(body, "cap_grips") and row["verb_class"] in CAPS.CLASSES:
        return {}
    out = {"for": row["verb_class"]}
    found = found_before(body.places() if hasattr(body, "places") else {}, key(row, station), row.get("task"))
    if shown and not (found or {}).get("hand"):
        return dict(out, not_asked="no place shown by hand")
    tests = {"pipette": _pipette, "pour": _pour, "place": PLACE.ranks}.get(row["verb_class"], CAPS.ranks)(port, row, body, NS)
    if isinstance(tests, str):
        return dict(out, not_asked=tests)
    f, d, vd = float(st["facing_yaw"]), st["direction_xy"], float(ad.v_default)
    left, back, _turn = SC_._where(port, st)
    now = (left * (-math.sin(f) * float(d[0]) + math.cos(f) * float(d[1])), vd + back)
    o, room = [float(c) for c in port.SC.env_origin(inner)], {}

    def root(u, v):
        """The wheels there, the body turned to the station as a walk leaves it."""
        if (u, v) == now:
            return "here", bs.root_R.copy(), bs.root_p.copy()
        x, y = ad.frame_from_front(st["origin_xy"][0], st["origin_xy"][1], u, v, f, d)
        r = rz(math.degrees(f)) @ bs.RA.T
        return f"u {u:g} v {v:.2f}", r @ bs.root_R, np.array([x + o[0], y + o[1], float(bs.oA[2])]) + r @ (bs.root_p - bs.oA)

    def free(q):
        """How far back from q the body can be set down so that it then stands free at q, None: not at all.  0 = there itself, its arms in as a walk brings it; else its hands come up there first
        (hanging fingers are as low as a bench's edge) and it steps in.  With something in a hand: as it is held.  All the places at that distance at once: the arms are put in and out once."""
        if q not in room:
            row = [q] if known else [p for p in line if p[1] == q[1]]
            at = lambda p: ad.frame_from_front(st["origin_xy"][0], st["origin_xy"][1], *p, f, d)      # noqa: E731
            ok = lambda p: bool(SC_._shapes_free(port, *at(p), f))      # noqa: E731
            if AS.hands_hold(port):
                room.update((p, 0.0 if ok(p) else None) for p in row)
            else:
                with AS._Hold(port):
                    AS._walk_pose(port)
                    into = {p: next((b for b in BACKS_M if ok((p[0], round(p[1] + b, 3)))), None) for p in row}
                    AS.ready_pose(port)
                    room.update((p, b if b == 0.0 or b is not None and ok(p) else None) for p, b in into.items())
        return room[q]
    line = [q for q in spots(vd, getattr(body, "BACKS_M", BACKS_M)) if math.hypot(q[0] - now[0], q[1] - now[1]) >= 0.03]
    ranks, on = tests if isinstance(tests[0], list) else [tests], CAPS.ON if row["verb_class"] in CAPS.CLASSES else ON
    if shown:
        line, ranks = [], ranks[:found["rank"] + 1]
    none, known = bool(found and found.get("none")), found if found and found.get("rank", len(ranks)) < len(ranks) else None       # none: looked for before, from no place
    until = lambda: min(time.time() + LIMIT_S, t0 + ALL_S)      # noqa: E731
    for i, ways in enumerate(ranks):                         # what every place is asked for; the next one only when the one before serves from nowhere
        r = search(ways, now, [] if none or known and i <= known["rank"] else line, root, free, until(), on)
        if known and i == known["rank"] and r.get("no_place"):       # found before: asked again here, the search only when it does not serve now
            q = (float(known["u_m"]), float(known["v_m"]))
            r = r if free(q) is None else search(ways, now, [q], root, free, until(), on=0)
            if "u_m" in r:
                r["known"] = True
            else:
                known = None
                r = search(ways, now, line, root, free, until(), on)
        out = {**out, **r, "rank": i, "why_from_here": out.get("why_from_here") or r["why_from_here"], "asked": out.get("asked", 0) + r["asked"]}
        if r.get("stays") or "u_m" in r:
            break
    if "u_m" in out or out.get("stays"):
        out.pop("no_place", None)
    if out.get("stays") and (not out["rank"] or row["verb_class"] not in CAPS.CLASSES):
        out.pop("why_from_here")
    elif "u_m" in out and free((out["u_m"], out["v_m"])):
        out["from_back_m"] = free((out["u_m"], out["v_m"]))
    return dict(out, was=[round(c, 3) for c in now], s=round(time.time() - t0, 2))


def key(row, station) -> str:
    """The name of a step in the body's list of places found before (rua/bodies/<body>/start_reach.json): the lab, what is used, from where, into what (a cap: on what, and where that stands)."""
    plan = row.get("plan") or {}
    to = plan.get("at_text") if row["verb_class"] in CAPS.CLASSES else plan.get("target") or row.get("target")
    return "|".join(str(x) for x in ("".join(str(row.get("task") or "").split("_")[1:2]), row["verb_class"], station, plan.get("source") or plan.get("container") or row.get("item"), to))


def found_before(places, name, task):
    """The row of a step in the list of places found before.  A room variant (HOST2_ROOM_INVENTORY=<task>=<variant>) sets the same step's things elsewhere: a row that names its "room" ("" = the room as
    it is built) holds in that room alone, and a variant's own row has it in the name ("lab5.reactor|pipette|.."), looked at first."""
    v = dict(x.split("=", 1) for x in str(os.environ.get("HOST2_ROOM_INVENTORY") or "").split(",") if "=" in x).get(str(task), "")
    lab, _, rest = name.partition("|")
    r = (places.get(f"{lab}.{v}|{rest}") if v else None) or places.get(name)
    return None if r and r.get("room", v) != v else r


def search(tests, now, line, root, free, until, on=ON) -> dict:
    """tests: [(hand, says(root), test(root))] -> '' or what is wrong; now, line: places (u, v), the present one and the others in the order they are wanted.
    free(q): None = the body does not stand free there.  {"stays"} | {"u_m", "v_m"} | {"no_place"}: the present place when one hand finds its way from there; else, from the first place that serves on, as far as `on` steps further out in the same
    direction, those that serve the most hands, and of these the second: not the very edge of what the arm reaches; of tests that tell how much room there is
    (.room: a cap's swing) the one with the most.  Pure but for the callables."""
    seen, asked, room = {}, 0, {}

    def hands(q, every=False):
        nonlocal asked
        got, why = seen.setdefault(q, ({}, {}))
        for h, says, test in tests:
            if got and not every:
                break
            if h in got or h in why:
                continue
            w = says(root(*q))
            if not w:
                asked += 1
                w = test(root(*q))
            if w:
                why[h] = w[:300]
            else:
                got[h] = list(way[0]) if (way := getattr(test, "way", None)) and way[0] else None
                room[q] = max(room.get(q, 0), getattr(test, "room", 0))
        return got

    def said(q, **kw):
        got = seen[q][0]
        return dict(kw, hands=list(got), asked=asked, why_from_here=dict(seen[now][1]), **({"way": w} if (w := next(iter(got.values()), None)) else {}))
    if hands(now):
        return said(now, stays=True)
    late = {}
    for q in line:
        if time.time() > until and not all(k(root(*q)) if (k := getattr(t, "knows", None)) else False for _h, _s, t in tests):
            late = {"out_of_time": True}                     # what an earlier question worked out for this place still counts
            continue
        if not hands(q) or free(q) is None:
            continue
        more = [q]
        for i in range(1, on + 1):
            n = (round(q[0] + math.copysign(STEP_M * i, q[0] if q[0] else 1.0), 3), q[1])
            if not hands(n, True) or free(n) is None:
                if not room[q]:
                    break
                continue
            more.append(n)
        n = {p: len(hands(p, True)) for p in more}
        best = max(more, key=lambda p: min(room[p], ROOM_DEG) - PER_M * abs(p[0] - now[0])) if room[q] else [p for p in more if n[p] == max(n.values())][:2][-1]
        return said(best, u_m=best[0], v_m=best[1], line={f"{p[0]:g}": room[p] or c for p, c in n.items()})
    return said(now, no_place=True, **late)


def drawn_meets(path, own, there, f, here, room_m) -> bool:
    """A thing of the room that is drawn as one mesh (a whole bench with the open space under its top) is not the box round it: the wheels stand under a bench top where nothing is.  Each of the
    body's own shapes that met that box is taken as a box, moved to the place, and held against the thing itself.  True: it is met there, or it is no such thing."""
    import carb
    from omni.physx import get_physx_interface, get_physx_scene_query_interface
    from pxr import Usd, UsdGeom

    from isaaclab.sim.utils.stage import get_current_stage
    from rua.host2.labtask import stand_clear as SC_
    from rua.skills.door import swing as SW

    stage, q = get_current_stage(), get_physx_scene_query_interface()
    if stage.GetPrimAtPath(path).GetTypeName() != "Mesh":
        return True
    boxes, xc, go = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"]), UsdGeom.XformCache(), rz(math.degrees(f - float(here[2])))
    for col, link in sorted(own):
        p, b = stage.GetPrimAtPath(col), stage.GetPrimAtPath(link)
        now = get_physx_interface().get_rigidbody_transformation(link)
        if not (p and p.IsValid() and b and b.IsValid() and now.get("ret_val")):
            return True
        r, M, B, P = boxes.ComputeUntransformedBound(p).ComputeAlignedRange(), np.array(xc.GetLocalToWorldTransform(p), float), np.array(xc.GetLocalToWorldTransform(b), float), np.eye(4)
        B[:3, :3] /= np.linalg.norm(B[:3, :3], axis=1, keepdims=True)
        P[:3, :3], P[3, :3] = SC_._q2R(now["rotation"]).T, [float(v) for v in now["position"]]
        M = M @ np.linalg.inv(B) @ P                         # a link stands where the physics has it, not where the stage was built
        lo, hi, size = np.array(r.GetMin(), float), np.array(r.GetMax(), float), np.linalg.norm(M[:3, :3], axis=1)
        c, R = (np.append(0.5 * (lo + hi), 1.0) @ M)[:3], (M[:3, :3] / size[:, None]).T
        c, met = there + go @ (c - np.array([float(here[0]), float(here[1]), 0.0])), []

        def hit(h):
            met.append(str(h.collision) == path)
            return True
        w = SW.mat_quat(go @ R)
        q.overlap_box(carb.Float3(*[float(x) for x in 0.5 * (hi - lo) * size + room_m]), carb.Float3(*[float(x) for x in c]), carb.Float4(*[float(w[i]) for i in range(4)]), hit, False)
        if any(met):
            return True
    return False


def begin(port, row, station, st) -> dict | None:
    """Puts the body there.  None: the setting is off, or nothing to say about this verb (stand_clear.py's own rules go on)."""
    from . import stand_clear as SC_

    m = mode({**dict.fromkeys(CAPS.CLASSES, CAPS.SETTING), **dict.fromkeys(PLACE.CLASSES, PLACE.SETTING)}.get(row.get("verb_class"), SETTING))
    if not m or row.get("verb_class") not in CLASSES + CAPS.CLASSES + PLACE.CLASSES:
        return None
    SC_._shapes_free.again = drawn_meets
    try:
        return _begin(port, row, station, st, m, SC_)
    finally:
        SC_._shapes_free.again = None


def _begin(port, row, station, st, m, SC_) -> dict | None:
    try:
        r = place(port, row, station, st, shown=m == "1" and row["verb_class"] in CAPS.CLASSES)
    except Exception:  # noqa: BLE001 - the verb begins as before
        import traceback
        print("[host2] start reach: " + traceback.format_exc()[-1500:], flush=True)
        return None
    if not r:
        return None
    print(f"[host2] start reach {row.get('k')} {row.get('item')} -> {row.get('target')}: {r}", flush=True)
    if m.startswith("look") or r.get("not_asked") or r.get("no_place"):
        return None
    if r.get("stays"):
        return {"start_reach": r}
    back = r.get("from_back_m") or 0.0
    out = SC_.stand_at(port, station, st, r["u_m"], round(r["v_m"] + back, 3), {"start_reach": r})
    if back:                                                 # the hands are up there now: the rest of the way with the arms as they are
        from . import assist as AS
        f, d, o = float(st["facing_yaw"]), st["direction_xy"], [float(c) for c in port.SC.env_origin(port._inner())]
        x, y = port.SC.STATE["adapter"].frame_from_front(st["origin_xy"][0], st["origin_xy"][1], r["u_m"], r["v_m"], f, d)
        out["stepped_in"] = out.get("arrival") == "ready" and SC_._shapes_free(port, x, y, f)
        if out["stepped_in"]:
            with AS._Hold(port):
                ad = port.SC.STATE["adapter"]
                body_side(ad.name).step_in(port.body[0], ad.root_pose(x, y, o[2], f) if hasattr(ad, "root_pose") else (x, y, o[2], f), station)
                port._inner().hold(4 * float(port._inner().dt))
            SC_._BESIDE[station] = r["u_m"] * (-math.sin(f) * float(d[0]) + math.cos(f) * float(d[1]))
    return out
