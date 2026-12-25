"""A scrape (spatula) step's facts: the tool, its strokes and their work points measured from the containers as they stand now, and
the space around each container worked in (builder in the pipette pack).

Moved here from rua/isaac/step_facts.py (skill packs); the wording of every line is unchanged.  Called through
rua.skills.step_facts(name, sess, ctx, args) by rua.isaac.step_facts.step_facts; None = no facts for this step.
"""

from __future__ import annotations

import math
import os

import numpy as np

from rua.skills import _flat as FL
from rua.skills import _tool_hold as TH
from rua.skills.pipette.facts import _tool_step
from rua.skills.scrape import bowl as BW

NEAR_M = 0.15            # other tools of the stand within this (level) of the tool are named, the nearest four
RING_M = 0.012           # something round the rod within this is the ring it stands in
SAME_M = 0.002           # two loads' places whose heights differ by less than this are one place
LEAN_SAID_DEG = 1.0      # a vessel that leans more than this is said to lean (HOST2_LEAN_FACT)
SIDE_M = 0.25            # what stands beside a vessel at the height of the hand is named up to this distance


def step_facts(sess, ctx, args):
    if getattr(sess, "tooluse", None) is None:
        return None
    return _tool_step(sess)


def short_facts(sess, ctx, args):
    """12-22: the same step for a two-handed body of the training ground: short lines, action frame only.  12-22: its own lines, no longer the pipette's:
    each place once and not once per load (ten loads were 9,000 characters), the shape of the tool a hand can hold, the hole it stands in."""
    tu = getattr(sess, "tooluse", None)
    if tu is None:
        return None
    from rua.skills import _facts as F

    if getattr(tu, "error", None):
        return F.tool(sess, ctx, args)
    end, h = "the spoon's centre", F.holder(sess, tu.name)
    n, places = int(tu.strokes), _places(sess, tu, F)
    L = []
    F.safe(L, _tool_line, sess, tu, F, h)
    if not h:                                       # HOST2_TOOL_HOLD: what closes on it
        F.safe(L, TH.closes, sess, tu)
    if not h and tu.docked0:
        F.safe(L, _stand_line, sess, tu, F)
        F.safe(L, TH.clear, sess, tu)
    F.safe(L, _far_line, sess, tu, places, h)
    L.append(f"The step needs {n} load{'s' if n != 1 else ''} from {tu.src} to {tu.dst}. actuate(hand, '{tu.name}', 'draw') fills the spoon, 'release' empties it: 0.5 s each with the arm "
             f"still, only with the tool in that hand and {end} in these places (a load released anywhere else is spilled: the step fails):")
    L += [_place_line(p, n, end) + _hand_there(sess, tu, F, p, h) for p in places] or ["The places of its loads are not known in this scene."]
    if BW.on():
        L.append(BW.fact())
    no = [k + 1 for k, tp in enumerate(tu.plans) if tp is None]
    if no:
        L.append(f"The level in {tu.src} is out of this tool's reach{loads_words(no, n)}.")
    F.safe(L, _reach_line, sess, tu, F, places, h)
    from rua.skills import _cold as CR
    seen = list(dict.fromkeys(p["cid"] for p in places))
    if CR.on():                                     # (HOST2_COLD_READ; the vial on the balance's pan, its roof shut)
        try:
            g, w = (np.asarray(v, float) for v in tu.tool_now()[:2])
            shut_, line = CR.roofs(sess, tu.name, tu.tool, float(np.linalg.norm(g - w)), [(p["cid"], p["c"] + np.array([0.0, 0.0, p["rim"] - 0.5 * (p["z0"] + p["z1"]) + 0.010])) for p in places])
            L += [line] if line else []
            places = [p for p in places if p["cid"] not in shut_]
        except Exception as exc:  # noqa: BLE001 - a fact, never the end of a verb's opening
            print(f"[rua] roofs: not asked: {exc!r}"[:200], flush=True)
    F.safe(L, _beside_line, sess, tu, F, places)
    F.safe(L, _above_line, sess, tu, F, places)
    L.append(f"At the end the tool is back in its stand and out of the hand (the stand takes it when it is let go within 25 mm and 12 deg of {'its place there' if h and os.environ.get('HOST2_TRUE_WORDS', '0') == '1' else 'where it stands' + (' now' if tu.docked0 and not h else '')}), "
             "nothing spilled, no other container knocked.")
    if CR.on():
        for c in seen:
            F.once(L, lambda c=c: F.container_place(sess, F.item(sess, c)))
    return L


# ------------------------------------------------------------------------------------------------------------ the tool and its stand
def spans(spec) -> dict:
    """{part: (from, to, across, thick)} along the tool from the middle of its spoon towards its other end, m.  Pure."""
    x0, out = float(spec["spoon_m"][0]), {}
    for k, (kind, c, s) in spec["parts"].items():
        half, wide, thick = (float(s[0]), 2.0 * float(s[0]), float(s[1])) if kind == "cyl" else (0.5 * float(s[0]), float(s[1]), float(s[2]))
        out[k] = (float(c[0]) - half - x0, float(c[0]) + half - x0, wide, thick)
    return out


def shape_words(spec, faces="") -> str:
    """'the rod, 3 mm across, to 151 mm, then a flat blade, 5 mm wide and 0.6 mm thick, to its end at 196 mm'.  Pure."""
    p = spans(spec)
    s, rod, blade = "", p.get("rod"), p.get("blade")
    if rod:
        s = f"the rod, {1e3 * rod[2]:.3g} mm across, to {1e3 * rod[1]:.0f} mm"
    if blade:
        s += f"{', then ' if s else ''}a flat blade, {1e3 * blade[2]:.0f} mm wide and {1e3 * blade[3]:.1f} mm thick, to its end at {1e3 * blade[1]:.0f} mm" + (f" (its flat sides face {faces})" if faces else "")
    elif rod:
        s += " (its end)"
    return s


def _pose(tu):
    p, R = tu.inner._tool_pose(tu.name)
    return np.asarray(p, float), np.asarray(R, float)


def _tool_line(sess, tu, F, h) -> str:
    spec, (p, R) = tu.tool.spec, _pose(tu)
    grip, work, axis, _q = tu.tool_now()
    up = float(axis[2])
    span = spans(spec)
    long_ = max(b for _a, b, _w, _t in span.values()) - min(a for a, _b, _w, _t in span.values())
    f = F.way(sess, R[:, 2])
    faces = f"{F.in_words(f)} and {F.in_words([-c for c in f])}" if up > 0.98 else ""
    where = f"is in the {h} hand" if h else "stands in its stand" if tu.docked0 else "lies out of its stand"
    s = (f"The tool: {tu.name}, a {'spoon' if 'blade' not in span else 'spatula'}, {1e3 * long_:.0f} mm long, {1e3 * float(spec['mass_kg']):.0f} g; it {where}"
         + (", upright" if up > 0.98 else f", pointing along {F.way(sess, axis)}") + f". The spoon's centre is at {F.at(sess, work)}. From there along it: {shape_words(spec, faces)}")
    return s + f". Its held place, where a hand is planned to hold it, is at {F.at(sess, grip)}."


def _stand_line(sess, tu, F) -> str | None:
    """The hole the tool stands in (level rays from its axis every 2 mm) and the other tools near it, with how high they reach."""
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB

    inner = sess.inner
    grip, work, _a, _q = (np.asarray(v, float) for v in tu.tool_now()[:4])
    o, sk = np.asarray(OB.env_origin(inner), float), CL._skip(inner, [tu.name])
    dirs = [np.array([math.cos(a), math.sin(a), 0.0]) for a in (math.radians(15.0 * k) for k in range(24))]
    u, zs, wide, who = grip - work, [], [], {}
    for s in np.arange(0.01, float(np.linalg.norm(u)), 0.002):
        c = work + u / float(np.linalg.norm(u)) * s
        hit = [CL.first_other(CL._rays(c + o, d, RING_M), sk) for d in dirs]
        hits = [x for x in hit if x is not None]
        if all(any(x is not None for x in hit[6 * i:6 * i + 6]) for i in range(4)):        # something on each of its four sides: round it
            zs.append(F.at(sess, c)[2])
            wide.append(2.0 * min(x[0] for x in hits))
            for x in hits:
                k = x[1].split("/")[0].removeprefix("Prop_")
                who[k] = who.get(k, 0) + 1
    L = []
    if zs:
        L.append(f"it stands in a hole of {max(who, key=who.get)}: a ring {1e3 * min(wide):.0f} mm across is round the rod from z {min(zs):.3f} to {max(zs):.3f}, the spoon "
                 f"({2e3 * float(tu.tool.spec['spoon_r_m']):.0f} mm wide) is below it, and it comes out upward only")
    near = []
    for n in getattr(inner, "tool_list", None) or []:
        if n == tu.name or n not in inner.scene.tool_objs:
            continue
        spec = tu.T.TOOLS[inner.scene.tool_objs[n][1]].spec
        p, R = inner._tool_pose(n)
        d = F.at(sess, p)
        top = max((F.at(sess, tu.T.add(p, tu.T.mat_vec(R, q)))[2] for q in corners(spec)), default=d[2])
        a = F.at(sess, work)
        v = [d[0] - a[0], d[1] - a[1], 0.0]
        m = math.hypot(v[0], v[1])
        if 1e-3 < m < NEAR_M:
            near.append((m, f"{n} {1e3 * m:.0f} mm {F.in_words([v[0] / m, v[1] / m, 0.0])} (its top at z {top:.3f})"))
    if near:
        L.append("near it stand " + ", ".join(t for _m, t in sorted(near)[:4]))
    s = "; ".join(L)
    return (s[0].upper() + s[1:] + ".") if s else None


def corners(spec) -> list:
    """The corner points of a tool's parts in its own frame.  Pure."""
    out = []
    for kind, c, s in (spec.get("parts") or {}).values():
        h = (float(s[0]), float(s[0]), 0.5 * float(s[1])) if kind == "cyl" else tuple(0.5 * float(v) for v in s)
        out += [(float(c[0]) + i * h[0], float(c[1]) + j * h[1], float(c[2]) + k * h[2]) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]
    return out


# ------------------------------------------------------------------------------------------------------------ the places of the loads
def _places(sess, tu, F) -> list:
    """The places the spoon's centre has to be in, each once with the loads it is for: {kind, cid, loads, z0, z1, r_mm, x, y, rim, inside, c (env frame)}."""
    from matterix_tasks.chemlab_embodied import crosswalk as X
    from matterix_tasks.chemlab_embodied import skills_tools as STL

    rows = []
    for k, tp in enumerate(tu.plans):
        for ph in (tp.phases if tp is not None else ()):
            hold, obj = ph.holder, sess.inner.scene.containers.get(ph.holder.cid)
            own = None                                          # HOST2_LEAN_FACT: (the foot, the way up) of the vessel along its own axis
            if obj is not None:
                p, _q = sess.inner.pose(obj)
                b_off = float(X.asset_spec(sess.inner.scene.assets[obj]).get("base_offset_m", 0.0))
                base = np.array([float(p[0]), float(p[1]), float(p[2]) - b_off])
                if lean_fact():
                    u = np.asarray(F.lean(_q), float)
                    own = (np.array([float(v) for v in p]) - b_off * u, u)
            else:
                base = np.asarray([float(c) for c in hold.base_w])
            inn, (lo, hi), scoop = tu.T.interior(hold.type_id), STL.WORK_TOL[ph.name], ph.name == "scoop"
            top = base[2] + inn.top
            ref = (base[2] + (inn.floor if ph.level_z is None else float(ph.level_z) - float(hold.base_w[2]))) if scoop else top
            z0, z1 = F.above_floor(ref - hi, ref - lo, base[2] + inn.floor, tu.tool.spec) if scoop else (ref - hi, ref - lo)
            mouth = min(inn.box) if inn.box else inn.mouth_r()
            r = (min(inn.box) if inn.box else inn.r_in(min(max(0.5 * (z0 + z1) - base[2], inn.floor), inn.top))) if scoop else mouth + 0.002
            c = np.array([base[0], base[1], 0.5 * (z0 + z1)])
            leans = {}
            if own is not None and not inn.box:                 # (a boat or a plate with a box inside: the lab measures from its foot at any lean)
                c, z0, z1, top, r, leans = leaning(base, *own, inn.top, lo, hi, z0, z1, r, scoop)
            from rua.skills import _rare as RA
            if not scoop and RA.says():                         # a shallow vessel, see over_the_floor
                low = F.over_the_floor(z0, z1, base[2] + inn.floor, tu.tool.spec)[0]
                if low > z0 + 1e-6:
                    c, z0, leans = c + np.array([0.0, 0.0, 0.5 * (low - z0)]), low, dict(leans, floor_mm=1e3 * (low - base[2] - inn.floor))
            a = F.at(sess, c)
            up = a[2] - c[2]                                    # the action frame's z against the env's
            rows.append({"kind": "draw" if scoop else "release", "cid": hold.cid, "loads": [k + 1], "z0": z0 + up, "z1": z1 + up, "r_mm": 1e3 * r, "x": a[0], "y": a[1], "rim": top + up,
                         "inside": f"{2e3 * inn.box[0]:.0f} x {2e3 * inn.box[1]:.0f}" if inn.box else f"{2e3 * mouth:.0f}", "c": c, "band": (lo, hi), "flat": FL.no_inside(sess, obj, inn), **leans})
    return grouped(rows)


def lean_fact() -> bool:
    """(HOST2_LEAN_FACT=1; 0 = as before): a load's place is given on the axis of the vessel as it stands, where the spoon has to be, not over its foot."""
    return (os.environ.get("HOST2_LEAN_FACT") or "0") not in ("0", "")


def leaning(base, foot, u, h, lo, hi, z0, z1, r, scoop) -> tuple:
    """(c, z0, z1, rim z, r, {lean_deg, rim_off_mm}) of a load's place in a vessel whose axis points along u from its foot (all env frame, m), its rim h along it.
    As the lab's own check has it (bet2_recv._recv over skills_tools._work_check): a release counts in the vessel's own frame, hi below to -lo above its rim along its axis; a draw in the
    world's frame round the foot AND in the vessel's own: the middle between the two axes at that height, half their distance off the radius.  A gas sorption cell of 308 mm leans up to
    2 deg in its stand: its mouth is 10 mm beside its foot, as far as the whole window (calcination k 246, 12-23: two loads fell beside it).  Pure."""
    say = {"lean_deg": math.degrees(math.acos(min(1.0, float(u[2])))), "rim_off_mm": 1e3 * h * math.hypot(float(u[0]), float(u[1]))}
    top = float(foot[2] + u[2] * h)
    if not scoop:
        return foot + u * (h - 0.5 * (lo + hi)), float(foot[2] + u[2] * (h - hi)), float(foot[2] + u[2] * (h - lo)), top, r, say
    mid = 0.5 * (z0 + z1)
    q = foot + u * ((mid - foot[2]) / u[2])
    return np.array([0.5 * (base[0] + q[0]), 0.5 * (base[1] + q[1]), mid]), z0, z1, top, r - 0.5 * math.hypot(q[0] - base[0], q[1] - base[1]), say


def grouped(rows) -> list:
    """Loads with the same place are said once: the heights they all accept.  Pure."""
    out = []
    for w in rows:
        o = next((q for q in out if q["kind"] == w["kind"] and q["cid"] == w["cid"] and abs(q["z0"] - w["z0"]) < SAME_M and abs(q["z1"] - w["z1"]) < SAME_M
                  and math.hypot(q["x"] - w["x"], q["y"] - w["y"]) < SAME_M), None)
        if o is None:
            out.append(dict(w))
        else:
            o["loads"] = o["loads"] + w["loads"]
            o["z0"], o["z1"] = max(o["z0"], w["z0"]), min(o["z1"], w["z1"])
    return out


def loads_words(k, n) -> str:
    """'' for the only load or all of them, 'load 3', 'loads 1 to 4, 7'.  Pure."""
    if len(k) >= n:
        return ""
    runs = []
    for i in sorted(k):
        if runs and i == runs[-1][1] + 1:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    return (" (load " if len(k) == 1 else " (loads ") + ", ".join(str(a) if a == b else f"{a} to {b}" for a, b in runs) + ")"


def _place_line(p, n, end) -> str:
    what = "at the top of the solid" if p["kind"] == "draw" else (f"from {1e3 * p['band'][1]:.0f} mm below its rim" if p.get("floor_mm") is None else f"from {p['floor_mm']:.1f} mm above its floor (half a spoon)") + f" to {-1e3 * p['band'][0]:.0f} mm above {'it' if p.get('floor_mm') is None else 'its rim'}"
    return (f"{p['kind']}{loads_words(p['loads'], n)}: {end} in {p['cid']}, {what}: z {p['z0']:.3f} to {p['z1']:.3f}, within {p['r_mm']:.0f} mm of its axis at x {p['x']:.3f}, y {p['y']:.3f}. "
            f"Its rim is at z {p['rim']:.3f}" + (f", its narrowest inside {p['inside']} mm across." if not p.get("flat") else FL.no_inside_words(p["cid"], p["flat"], p["r_mm"]))
            + (f" It leans {p['lean_deg']:.1f} deg: the middle of its rim is {p['rim_off_mm']:.0f} mm beside its foot." if p.get("lean_deg", 0.0) > LEAN_SAID_DEG else ""))


def _hand_there(sess, tu, F, p, h) -> str:
    """HOST2_RARE_FACTS: with the spatula in the hand, upright: the same place as that hand's own xyz.  Without it the spoon's heights were given to the hand (lab 3 k 146, 16:29: the
    hand sent to z 0.935, 134 mm too low, the load lost; the same message asked again: 4 of 5 so, 0 of 5 right; with this line 0 of 5 so, 3 of 5 right, 2 only drew)."""
    if not h or os.environ.get("HOST2_RARE_FACTS", "0") != "1":
        return ""
    try:
        _g, work, axis, _q = tu.tool_now()[:4]
        a, w = F.model_xyz(sess, h), F.at(sess, work)
        if a is None or float(axis[2]) < 0.98 or math.hypot(p["x"], p["y"]) > 1.5:
            return ""
        d = [float(a[i]) - float(w[i]) for i in range(3)]
        return f" The {h} hand, turned as now, is then at x {p['x'] + d[0]:.3f}, y {p['y'] + d[1]:.3f}, z {p['z0'] + d[2]:.3f} to {p['z1'] + d[2]:.3f}."
    except Exception:  # noqa: BLE001 - a fact for the text, never the end of it
        return ""


# ------------------------------------------------------------------------------------------------------------ the hand's reach and what is beside it
def _reach_line(sess, tu, F, places, h) -> str | None:
    """Which hands get, and in which ways, to the tool now and to where they hold it with the spoon in each place."""
    grip, work, _a, _q = (np.asarray(v, float) for v in tu.tool_now()[:4])
    long_m = float(np.linalg.norm(grip - work))
    pts = ([] if h else [("the stand", grip)])
    for p in places:
        if p["cid"] not in [w for w, _p in pts]:
            pts.append((p["cid"], p["c"] + np.array([0.0, 0.0, long_m])))
    got = {}
    for w, p in pts:
        r = F.reach_ways(sess, p)
        if r is None:
            return None
        for hand, ways in r[0].items():
            for k in ways:
                got.setdefault((hand, k), []).append(w)
    return reach_words(got, [w for w, _p in pts])


def reach_words(got, names) -> str:
    """'right hand palm down or palm left: all of them; left hand fingers down: the stand, a'.  Pure."""
    by = {}
    for (hand, k), w in got.items():
        by.setdefault((hand, tuple(w)), []).append(k)
    rows = [f"{hand} hand {' or '.join(k)}: {'all of them' if len(w) == len(names) and len(names) > 1 else ', '.join(w)}" for (hand, w), k in sorted(by.items(), key=lambda t: (-len(t[0][1]), t[0][0]))]
    none = [w for w in names if not any(w in v for v in got.values())]
    s = (f"From where the robot stands these get with the upright tool to {', '.join(names)} (joints alone, nothing in the way counted; palm left, right or down = with the fingers forward): "
         + "; ".join(rows)) if rows else ""
    return (s + ("; " if s else "") + (f"no hand gets to {', '.join(none)} from here" if none else "")).rstrip("; ") + "."


def _beside_line(sess, tu, F, places) -> str | None:
    """What stands beside each vessel at the height of the hand that holds the tool there."""
    from rua.host2.manual import agent_facts
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB

    grip, work, _a, _q = (np.asarray(v, float) for v in tu.tool_now()[:4])
    z, T, said, seen = np.array([0.0, 0.0, float(np.linalg.norm(grip - work))]), OB.T_world_base(sess.inner), [], []
    for p in ([{"cid": "its stand", "c": work}] if tu.docked0 and not F.holder(sess, tu.name) else []) + places:
        if p["cid"] in seen:
            continue
        seen.append(p["cid"])
        q = p["c"] + z
        names = {"+x": "forward", "-x": "back", "+y": "left", "-y": "right"}
        m = CL.measure(sess.inner, T, q, np.array([0.0, 0.0, 1.0]), 0.0, q, skip_names=(tu.name, p["cid"], f"{p['cid']}_cap"))
        near = [(d[0], f"{d[0]:.0f} mm {'-'.join(names.get(k[i:i + 2], '') for i in range(0, len(k), 2)) or k} ({agent_facts(d[1])})") for k, d in m["side"] if d is not None and d[0] < 1e3 * SIDE_M]
        up = m["up_c"]
        said.append(f"over {p['cid']} " + (", ".join(t for _d, t in sorted(near)[:3]) if near else f"nothing within {1e3 * SIDE_M:.0f} mm") + (f", {up[0]:.0f} mm above ({agent_facts(up[1])})" if up is not None else ""))
    return (f"Beside the tool's held place, {1e3 * float(z[2]):.0f} mm above the spoon: " + "; ".join(said) + ".") if said else None


def _far_line(sess, tu, places, h) -> str | None:
    """(HOST2_COLD_READ; the 34): the tool in its stand and the vessels that are at another station, and at which (a pipetting's _tool_words.far_line)."""
    from rua.skills import _cold as CR, _now as N, _tool_words as TW

    if not CR.on():
        return None
    said = []
    for n, p in dict([] if h else [(tu.name, np.asarray(tu.tool_now()[0], float))], **{p["cid"]: p["c"] for p in places}).items():
        far = TW.far_of(sess, p)
        if far:
            said.append(f"{n} is {far['m']} m from the robot" + (f", at the station {far['at']}{TW.FU.words(far)}" if far["at"] else ""))
    return "; ".join(said) + f": a move goes no farther than {N.FAR_M:g} m from where the robot stands." if said else None


def _above_line(sess, tu, F, places) -> str | None:
    """An edge over the way in from the front (a hood's sash, a shelf), where there is one: the hand and the arm behind it go in under it."""
    from rua.host2.manual import agent_facts

    grip, work, _a, _q = (np.asarray(v, float) for v in tu.tool_now()[:4])
    z, said = np.array([0.0, 0.0, float(np.linalg.norm(grip - work))]), {}
    for p in places:
        for side, n, c, a, b in F.way_in(sess, p["c"] + z, (tu.name,)):
            if side == "above it":
                said.setdefault((n, round(c, 2)), (a, b, []))[2].append(p["cid"])
    return ("Over the way in from the front: " + "; ".join(f"{agent_facts(n)} from z {c:.2f} on, at x {a:.2f} to {b:.2f} (to {', '.join(dict.fromkeys(w))})"
                                                          for (n, c), (a, b, w) in said.items()) + ".") if said else None
