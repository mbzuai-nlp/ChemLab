"""Where the lab's helper lays an open cap (HOST2_CAP_FREE_SPOT=1, 0 = assist._beside as before).

Before, the cap went to the first of a few fixed distances beside the container, 30 mm from its wall: a finger just fits in between.  In run2, 70 of 310 recaps began with two or more things
within 60 mm of the cap (on the balance inside its draft shield, between a tube and the clamp's jaw, between two bottles); a hand gripped 29 of those 70 caps and 144 of the 240 others.

Now: the nearest place round the container, looked for in the scene as it is, where
  * the cap lies flat, on the bench or shelf the container stands on or the one next to it (a tube on a balance pan, a vial in a block: the bench beside), not on the machine the container
    stands in, not on a pad that is another thing's place,
  * the open fingers have room: first on every side of the cap, else on one line through it; and the palm and the wrist over it (assist._hand_room),
  * it is beside the container or before it, not behind it, and no fixed wall is between,
  * one hand reaches both it and the container's mouth from where the robot stands for that recap (stands.json, else the middle of the station's line), by the body's own reach table.
Nothing is known here of any item or station by name.  The cap lies as before: top up.  No such place: the old one, and the helper's record says so (cap_room).

At the start of a recap: a cap the helper laid down and nobody has moved since, round which it has become crowded (things were set down there), is laid anew the same way.  A cap that the robot
itself laid down stays where it is, whatever room it has."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

SWITCH, NO_WAY, NO_WAY_UP = "HOST2_CAP_FREE_SPOT", "HOST2_CAP_NO_WAY", "HOST2_CAP_NO_WAY_UP"
BEHIND = "HOST2_CAP_BEHIND"      # 1 (0): nothing beside or before it serves: the places behind it are asked the same questions (flat, room for the hand, one hand reaches it and the mouth).
# 0: then the old rule lays the cap (assist._beside), which looks straight behind only and does not ask the reach: in the hood of lab 4's sensitiser task 227 mm behind its bottle, 0.86 m from the robot
ALL_ROUND_M = 0.045              # an open finger beside the cap: 20 mm thick, 15 .. 20 mm from its wall
LOW_M = 0.008                    # a pad's edge (5 mm) is no obstacle for a finger tip
FLAT_M = 0.003
FAR_M = 0.35
DOWN_M, UP_M = 0.25, 0.03        # the bench beside a balance's pan is 0.11 m under it
STILL_M = 0.005


def on() -> bool:
    return os.environ.get(SWITCH, "0").strip() not in ("", "0")


def astray(port, n) -> str | None:
    """HOST2_CAP_LAID=1: an open cap that lies where nobody lays one: "on the mouth" of its own vessel (loose), "on the floor", or "on its side".  None: it lies well, or the switch is 0.

    A hand that has turned a cap off and still holds it when the verb is judged (CAP_IN_HAND: 19 of run3's first 90 own uncaps, 7 of the 26 of the exam's other tasks) leaves the helper two things to do:
    what moved goes back where it stood, and that was the thread, and the cap is to be off, which it was.  So it lay loose on the mouth, and nobody said so: the next hand took "the tube" by a cap that
    held nothing, the cap rode along until it fell, on the floor (plga k 321 to 325) or on the opening of the tube's own holder, where neither hand nor helper got the tube in (k 112 to 124).
    A recap whose cap lies on the floor begins with it beside the vessel, as one whose cap lies at another bench (assist.cap_along)."""
    if (os.environ.get("HOST2_CAP_LAID") or "0").strip() in ("", "0"):
        return None
    from matterix_tasks.chemlab_embodied import crosswalk as X

    inner = port._inner()
    spec = X.asset_spec(inner.scene.assets[n])
    p, c = [float(v) for v in inner.pose(n)[0]], [float(v) for v in inner.pose(f"{n}_cap")[0]]
    if p[2] - c[2] > DOWN_M + UP_M:
        return "on the floor"
    if math.dist(p[:2], c[:2]) < float(spec.get("radius_m", 0.02)) + 0.005 and c[2] - p[2] > 0.5 * float(spec.get("height_m", 0.1)) - float(spec.get("base_offset_m", 0.0)):
        return "on the mouth"
    return "on its side" if 20.0 < float(inner.tilt_deg(inner.pose(f"{n}_cap")[1])) < 160.0 else None


def _ray(x, y, z0, depth):
    import carb
    import omni.physx

    h = omni.physx.get_physx_scene_query_interface().raycast_closest(carb.Float3(x, y, z0), carb.Float3(0.0, 0.0, -1.0), depth)
    return (float(h["position"][2]), str(h.get("rigidBody") or h.get("collision") or "")) if h and h.get("hit") else None


def _disc(x, y, r, n=8):
    return [(x + r * math.cos(2 * math.pi * k / n), y + r * math.sin(2 * math.pi * k / n)) for k in range(n)]


def lies(x, y, z_top, rc, unit=None, own_pad=None, depth=0.60):
    """The height of the flat surface under a cap of radius rc at (x, y), None: nothing, a step, a machine (unit: the one the container stands in) or another thing's pad."""
    hits = [_ray(px, py, z_top, depth) for px, py in [(x, y)] + _disc(x, y, 0.6 * rc) + _disc(x, y, rc + 0.004)]
    if any(h is None for h in hits) or max(h[0] for h in hits) - min(h[0] for h in hits) > FLAT_M:
        return None
    for _z, body in hits:
        end = body.rsplit("/", 1)[-1]
        if (unit and unit in body and "pad_" not in body) or ("pad_" in end and own_pad is not None and end != own_pad):
            return None
    return sum(h[0] for h in hits) / len(hits)


def round_free(x, y, z, rc, up=0.20) -> bool:
    """Nothing higher than a pad's edge on any side, from the cap's wall to ALL_ROUND_M from it, looked at from `up` above."""
    for r in (rc + 0.012, rc + 0.028, rc + ALL_ROUND_M):
        for px, py in _disc(x, y, r, 16):
            h = _ray(px, py, z + up, up)
            if h is not None and h[0] > z + LOW_M:
                return False
    return True


SLIM_ENV, SLIM_GAP_M, CAP_TALL_M = "HOST2_CAP_SLIM", 0.010, 0.05


def things(port, n) -> list:
    """HOST2_CAP_SLIM=1 (default 0): what stands or lies about, by its pose and its size, not by rays: [((x, y), (x, y) of its two ends, lowest z, highest z, radius)], world.

    The rays of lies() go down 11 to 22 mm apart, those of round_free() 14 mm: a 12.5 mm cuvette under a bottle's cap stays between them in 26 to 37 of 100 places, a 5 mm tube in 91 (a record of the project
    miss.py).  Seen in run4's lab 4 (4 cuvettes in 3 of 12 simulators, the lid's own log line right behind the helper's laying, and the next verb's picture: a blue cap where the cuvette stood, the cuvette on its
    side beside it): the caps of the rose bengal bottles were laid on closed cuvettes.  They lay there for 30 steps, and the picks of them began with 3 mL run out."""
    from matterix_tasks.chemlab_embodied import crosswalk as X

    if (os.environ.get(SLIM_ENV) or "0").strip() != "1":
        return []
    inner, out = port._inner(), []
    o = [float(c) for c in port.SC.env_origin(inner)]
    for k in inner.env.scene.rigid_objects.keys():
        if k in (n, f"{n}_cap") or k.startswith("pad_"):
            continue
        try:
            s = X.asset_spec(inner.scene.assets[k])
            r, h, b = float(s["radius_m"]), float(s["height_m"]), float(s.get("base_offset_m", 0.0))
            p, (qx, qy, qz, qw) = [float(c) for c in inner.pose(k)[0]], [float(c) for c in inner.pose(k)[1]]
        except Exception:  # noqa: BLE001 - no vessel of the scene's table (a tool, a loose cap): the rays alone, as before
            continue
        ax = (2 * (qx * qz + qw * qy), 2 * (qy * qz - qw * qx), 1 - 2 * (qx * qx + qy * qy))
        ends = [[p[i] + o[i] + v * ax[i] for i in range(3)] for v in (-b, h - b)]
        out.append((tuple(ends[0][:2]), tuple(ends[1][:2]), min(e[2] for e in ends) - r * math.hypot(ax[0], ax[1]), max(e[2] for e in ends) + r * math.hypot(ax[0], ax[1]), r))
    return out


def gap(x, y, z, about) -> float:
    """How far (x, y) is from the wall of the nearest of things() that is higher than a pad's edge there and not above a cap lying at height z (m)."""
    best = math.inf
    for (x0, y0), (x1, y1), lo, hi, r in about:
        if hi < z + LOW_M or lo > z + CAP_TALL_M:
            continue
        dx, dy = x1 - x0, y1 - y0
        d2 = dx * dx + dy * dy
        f = max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / d2)) if d2 > 1e-12 else 0.0
        best = min(best, math.hypot(x - x0 - f * dx, y - y0 - f * dy) - r)
    return best


def reach_of(body):
    p = Path(__file__).resolve().parents[2] / "bodies" / str(body) / "reach_table.json"
    return json.loads(p.read_text()) if p.is_file() else None


def one_hand(tab, stands, cap, mouth) -> bool:
    """Whether some hand gets, palm down, to the cap and to the container's mouth from one of the stands ((x, y, yaw) of the action frame, world); the joints alone.  No table: not asked."""
    if tab is None or not stands:
        return True
    from rua.skills._facts import reach_x

    for x0, y0, yaw in stands:
        c, s = math.cos(yaw), math.sin(yaw)
        own = [((p[0] - x0) * c + (p[1] - y0) * s, -(p[0] - x0) * s + (p[1] - y0) * c, p[2]) for p in (cap, mouth)]
        for side in (1.0, -1.0):
            lo_hi = [(reach_x(tab, "palm_down", side * y, z, "min_x_m"), reach_x(tab, "palm_down", side * y, z)) for _x, y, z in own]
            if all(hi is not None and (lo is None or lo <= p[0]) and p[0] <= hi for p, (lo, hi) in zip(own, lo_hi)):
                return True
    return False


def stands_of(port, st, item, loc):
    """Where the robot stands when the recap of this container begins: the proven places of this body for it, else the middle of the station's line."""
    from . import stands as SD

    ad = port.SC.STATE["adapter"]
    try:                                                      # a row may belong to one station (lab 5's hood_pad stands at the reactor or in the hood)
        at = next((k for k, s_ in port.SC.stations(port._inner()).items() if s_ is st or list(s_.get("origin_xy") or ()) == list(st["origin_xy"])), None)
    except Exception:  # noqa: BLE001 - no list of stations: asked as before, without one
        at = None
    e = SD.find(getattr(ad, "name", None), "recap", item, SD.key_of(loc), getattr(port, "task", None) or (getattr(port, "lab_task", None) if from_stand() else None), at)
    uv = [tuple(float(c) for c in e[h]) for h in ("left", "right") if e and h in e] or [(0.0, float(getattr(ad, "v_default", 0.06)))]
    yaw = float(st.get("facing_yaw") or 0.0)
    return [(*ad.frame_from_front(st["origin_xy"][0], st["origin_xy"][1], u, v, yaw, st["direction_xy"]), yaw) for u, v in uv]


FROM_STAND = "HOST2_CAP_FROM_STAND"


def from_stand() -> bool:
    """HOST2_CAP_FROM_STAND=1 (0): what lies before the robot is asked from where this recap begins (stands_of), not only from the MIDDLE of the station's line.  And stands_of finds the rows
    of stands.json that are kept to a task (no port had a .task: they were never found here).  Lab 5's hood_pad:P2 at the reactor stands 0.53 m aside of the middle, its robot 0.40 m: 23 of 23 flat places
    were turned away, all within one hand's reach, and the helper laid the cap by the old rule 8 mm from the reactor; with it one is named 105 mm beside the jar, uncap there by hand 3 of 3.
    A room whose file names "from_stand" in its cap_rules has it at 0 too (cap_box.room_rule)."""
    from .cap_box import room_rule

    return (os.environ.get(FROM_STAND) or "0").strip() == "1" or room_rule("from_stand")


def before_stand(stands, x, y, deep_m=0.80, side_m=0.60) -> bool:
    """Whether a place lies before a robot at one of the stands, as deep as an arm gets onto a bench (0.80 m from the body's middle, as assist._before_body) and 0.60 m to either side."""
    if not from_stand():
        return False
    for x0, y0, yaw in stands:
        c, s = math.cos(yaw), math.sin(yaw)
        if 0.0 <= (x - x0) * c + (y - y0) * s <= deep_m and abs((y - y0) * c - (x - x0) * s) <= side_m:
            return True
    return False


def station_of(port, n):
    """The station whose robot line container n stands before.  HOST2_CAP_OWN_STATION=1 (0: the one the robot is at): when an episode begins in the middle of a task, the helper takes off all
    caps that are off by then in one go, with the robot at the first verb's station: for a container at another station every place lay too deep for that robot (60 of the 116 caps laid in run4's first
    round, all five labs), so its cap went where the old rule puts it (acid_2pct: 16 mm beside the next bottle).  The robot's own station while the container stands before it, else that of
    the zone its place belongs to, else the one it lies least aside of."""
    now = port.body[2]
    if (os.environ.get("HOST2_CAP_OWN_STATION") or "0").strip() in ("", "0"):
        return now
    inner = port._inner()
    p, o = inner.pose(n)[0], [float(c) for c in port.SC.env_origin(inner)]
    try:
        cid = next((c for c, m in inner.scene.containers.items() if m == n), n)
        zone = getattr(inner.scene.target(inner.where(n)[0], cid), "station", None)
    except Exception:  # noqa: BLE001 - it stands at no place of the room's lists
        zone = None
    return before(port.SC.stations(inner), float(p[0]) + o[0], float(p[1]) + o[1], now, zone)


def before(stations, x, y, now=None, zone=None):
    """The station before which (x, y) (world) lies: `now` if it does, else `zone` if that does, else the one it lies least aside of; none: `now`."""
    rows = []
    for s, st in stations.items():
        if not st.get("origin_xy"):
            continue
        a = float(st.get("facing_yaw") or 0.0)
        dx, dy = x - float(st["origin_xy"][0]), y - float(st["origin_xy"][1])
        deep, aside = dx * math.cos(a) + dy * math.sin(a), abs(-dx * math.sin(a) + dy * math.cos(a))
        if 0.0 <= deep <= 0.60 and aside <= 0.60:
            rows.append((s != now, s != zone, round(math.hypot(aside, deep - 0.30), 3), "alias_of" in st, s))
    return min(rows)[-1] if rows else now


def caps_apart() -> bool:
    """HOST2_CAPS_APART=1 (0): two caps laid in one go never get the same place, by find() and by the old rule (assist._beside) alike.  Lab 5's reactor room, verbs 1 to 34 in one go: methanol's
    cap was promised a place 39 mm from styrene's, each cap 40 mm wide: they threw each other off, "did not come to rest at any of 3 places", 5 of 5; one cap a go was right every time.
    A room whose file names "apart" in its cap_rules has it at 0 too (cap_box.room_rule)."""
    from .cap_box import room_rule

    return (os.environ.get("HOST2_CAPS_APART") or "0").strip() == "1" or room_rule("apart")


def planned(inner, todo) -> list:
    """The places (x, y, radius) already chosen for the other caps of the same go: they are not there yet, no ray meets them (HOST2_CAP_OWN_STATION=1 or HOST2_CAPS_APART=1)."""
    from matterix_tasks.chemlab_embodied import crosswalk as X

    if (os.environ.get("HOST2_CAP_OWN_STATION") or "0").strip() in ("", "0") and not caps_apart():
        return []
    out = []
    for r in todo:
        try:
            rc = float(X.asset_spec(X.asset_spec(inner.scene.assets[r["cap"].removesuffix("_cap")])["cap"])["radius_m"])
        except Exception:  # noqa: BLE001 - as find: a cap without a spec of its own
            rc = 0.02
        out.append((*r["spots"][0][0][:2], rc))
    return out


PLACES = "HOST2_CAP_PLACES"


def own_place(task, item) -> dict | None:
    """HOST2_CAP_PLACES=1 (default 0): the place a task names for the open cap of one of its vessels (cap_places.json: room x, y of one or more spots, the nearest thing's name, and how
    far over the vessel's foot the surface may be).  For a full bench: in the hood of acetanilide find() turned away every spot round the aniline bottle (234 of 234) and the waste bottle (221 of 221),
    and the old rule laid the caps 357 mm behind the one (0.96 m ahead: the hand ends at 0.90) and 632 mm from the other, at the hood's wall (the palm 8 mm inside it).  The stirrer's empty plate
    between them, 80 mm up, was never asked: UP_M is 30 mm."""
    if (os.environ.get(PLACES) or "0").strip() != "1" or not task:
        return None
    rows = json.loads((Path(__file__).resolve().parent / "cap_places.json").read_text())
    row = (rows.get(str(task)) or {}).get(str(item))
    return None if row and row.get("env") and (os.environ.get(str(row["env"])) or "0").strip() in ("", "0") else row      # (a row may hang on a setting of its own)


def find(port, n, item=None, taken=()) -> tuple:
    """-> (((x, y, z), name) in the scene's frame | None, why): the free place for container n's cap; why: how many places each question turned away."""
    from matterix_tasks.chemlab_embodied import crosswalk as X

    from . import assist as A

    inner = port._inner()
    spec = X.asset_spec(inner.scene.assets[n])
    p, _q = inner.pose(n)
    o = [float(c) for c in port.SC.env_origin(inner)]
    x0, y0, z0 = float(p[0]) + o[0], float(p[1]) + o[1], float(p[2]) - float(spec.get("base_offset_m", 0.0)) + o[2]
    try:
        rc = float(X.asset_spec(spec["cap"])["radius_m"])
    except Exception:  # noqa: BLE001
        rc = max(0.012, 0.8 * float(spec.get("radius_m", 0.02)))
    r0, h0 = float(spec.get("radius_m", 0.03)), float(spec.get("height_m", 0.1))
    st = port.SC.stations(inner).get(station_of(port, n)) or {}
    yaw = float(st.get("facing_yaw") or 0.0)
    fx, fy = math.cos(yaw), math.sin(yaw)                          # the way the robot looks
    try:
        loc = inner.where(n)[0] or {}
    except Exception:  # noqa: BLE001
        loc = {}
    unit = loc.get("instrument")
    under = _ray(x0 + r0 + 0.004, y0, z0 + 0.02, 0.10)            # beside its foot: its own pad, when it stands on one
    end = under[1].rsplit("/", 1)[-1] if under else ""
    own_pad = end if "pad_" in end else ""
    try:
        tab, stands = reach_of(getattr(port.SC.STATE["adapter"], "name", None)), stands_of(port, st, item, loc) if st.get("origin_xy") else []
    except Exception:  # noqa: BLE001 - a body without the table or the line: the place is looked for without that question
        tab, stands = None, []
    grid, behind, step = [], [], 0.015
    for i in range(int((r0 + rc + 0.03) / step), int(FAR_M / step) + 1):
        d = i * step
        for k in range(24):
            a = yaw + math.pi / 2 + k * math.pi / 12
            x, y = x0 + d * math.cos(a), y0 + d * math.sin(a)
            ahead = (x - x0) * fx + (y - y0) * fy
            if d >= r0 + rc + 0.03:                               # beside it or before it: behind it the arm would go over the open mouth
                (grid if ahead <= 0.02 else behind).append((round(d, 3), abs(ahead), x, y))
    own = own_place(getattr(port, "lab_task", None), item or n)
    if own:                                                       # HOST2_CAP_PLACES=1: the task's own place for this cap, asked the same questions; not good now: looked for as before
        q = [(round(math.hypot(x + o[0] - x0, y + o[1] - y0), 3), 0.0, x + o[0], y + o[1]) for x, y in own["at"]]
        at, _no = _best(port, A, (n, x0, y0, z0, r0, h0, rc), q, o, st, yaw, tab, stands, None if own.get("on_unit") else unit, own_pad, taken, float(own.get("up_m", UP_M)))      # (on_unit: on the machine it stands in)
        if at:
            return (at[0], at[1] + ", " + own["name"]), None
    at, no = _best(port, A, (n, x0, y0, z0, r0, h0, rc), sorted(grid), o, st, yaw, tab, stands, unit, own_pad, taken)
    if at is None and (os.environ.get(BEHIND) or "0").strip() == "1":
        at, late = _best(port, A, (n, x0, y0, z0, r0, h0, rc), sorted(behind), o, st, yaw, tab, stands, unit, own_pad, taken)
        no = dict(no, behind=late)
        at = at and (at[0], at[1] + ", behind it")
    return at, None if at else no


def _best(port, A, of, grid, o, st, yaw, tab, stands, unit, own_pad, taken, up=UP_M) -> tuple:
    """find's questions about the places of `grid`, nearest first: (((x, y, z), name) | None, how many places each question turned away)."""
    n, x0, y0, z0, r0, h0, rc = of
    no, rows, about = dict(looked=len(grid), not_flat=0, walled=0, deep=0, no_room=0, reach=0), [], things(port, n)
    for d, _a, x, y in grid:
        z = None if any(math.hypot(x - o[0] - a, y - o[1] - b) < rc + r + ALL_ROUND_M for a, b, r in taken) else lies(x, y, z0 + max(h0, 0.10), rc, unit, own_pad)
        if z is None or not -DOWN_M <= z - z0 <= up or gap(x, y, z, about) < rc + SLIM_GAP_M:
            no["not_flat"] += 1
        elif A._walled(x0, y0, z0 + 0.15, x, y, r0) and not (unit and _wall_is(unit, x0, y0, z0 + 0.15, x, y, r0)):
            no["walled"] += 1
        elif not (A._before_body(st, x, y) or before_stand(stands, x, y)):
            no["deep"] += 1
        else:
            rows.append((0 if z - z0 > -0.02 else 1, d, x, y, z))
    rows.sort()                                                    # the container's own surface before a lower one, then the nearest
    from . import cap_passes as CAP                                 # HOST2_CAP_HAND_PASSES: first where the open hand over the cap passes the container itself, then the nearest
    if CAP.on():
        rows = CAP.first(rows, (math.cos(yaw), math.sin(yaw)), (x0, y0, r0, z0 + h0), about)
    from . import cap_box as CB                                     # HOST2_CAP_HAND_BOX: and first where the hand over the cap meets no rack, tool or other vessel
    if CB.on():
        rows = CB.first(rows, (math.cos(yaw), math.sin(yaw)), n)
    for want in ("on every side", "on one line"):
        for _low, d, x, y, z in rows:
            if (want == "on every side" and (d < r0 + rc + ALL_ROUND_M or gap(x, y, z, about) < rc + ALL_ROUND_M or not round_free(x, y, z, rc))) or not A._hand_room(x, y, z, rc, facing=yaw, palm_room=True):
                no["no_room"] += want == "on one line"
                continue
            if not one_hand(tab, stands, (x, y, z + 0.03), (x0, y0, z0 + h0 + 0.02)):
                no["reach"] += want == "on one line"
                continue
            low = f", {(z0 - z) * 1e3:.0f} mm lower" if z0 - z > 0.01 else ""
            return ((x - o[0], y - o[1], z - o[2] + 0.002), f"{d * 1e3:.0f} mm from it{low}, room for the hand {want}"), no
    return None, no


def _wall_is(unit, x0, y0, z, x, y, r0) -> bool:
    """Whether the first fixed thing between container and spot belongs to the machine the container stands in (a balance's glass): the bench beside that machine is not behind a wall."""
    import carb
    import omni.physx

    d = math.hypot(x - x0, y - y0)
    ux, uy, a = (x - x0) / d, (y - y0) / d, r0 + 0.004
    h = omni.physx.get_physx_scene_query_interface().raycast_closest(carb.Float3(x0 + ux * a, y0 + uy * a, z), carb.Float3(ux, uy, 0.0), d - a)
    return bool(h and h.get("hit") and str(unit) in str(h.get("rigidBody") or h.get("collision") or ""))


def laid(inner, cap):
    """The helper has just let this cap come to rest: remembered, with where."""
    inner.__dict__.setdefault("_caps_laid", {})[cap] = [float(c) for c in inner.pose(cap)[0]]


def no_way(sess, cid) -> str | None:
    """HOST2_CAP_NO_WAY=1: why no hand can take this open cap where it lies: "no height" (the facts' own line, "Where the digits meet the loose cap": at no height in any of the ways of
    holding a hand), "it leans N deg" (on its side against something: no way of holding a hand is reckoned for it).  None: there is a way, a hand has it, it is on, or this body has no such reckoning.

    A cap that the policy's own hand laid down stays where it is (HOST2_CAP_FREE_SPOT), also in the 30 mm lower sill of the hood between two pads: 70 calls and 17 closings there, none with the cap
    (trip_next_f2, k 15).  In training nothing is learned from a start without an answer: the helper lays that cap at a free place first, and the verb's row says so (cap_along: no_way).
    HOST2_CAP_NO_WAY_UP=1 (0): also a cap that lies open side up ("open side up"): 7 of the 41 recaps of run3 that began with the cap lying somewhere; a hand can take it so, but in 0 of the 7 rooms does a
    single grip also have it over the mouth: it has to be turned over and laid down first."""
    from rua.skills import _facts as F, _levels as LV

    d, C = F.item(sess, cid), F.closing(sess)
    c = d.get("cap")
    if c is None or c["on"] or not hasattr(C, "meets") or F.holder(sess, f"{d['n']}_cap"):
        return None
    if abs(float(c["axis"][2])) < 0.94:
        if (os.environ.get("HOST2_HAND_POSE") or "0").strip() == "1":        # the first text then names the pose of a hand that takes it from its side (_cap_over.lying): the exam begins so too, and the training must have seen it
            from rua.skills import _cap_over as CO
            try:
                r = CO.lying(sess, d)
            except Exception:  # noqa: BLE001 - not to be asked: as without that switch
                r = None
            if r and "none" not in r:
                return None
        return f"it leans {math.degrees(math.acos(max(-1.0, min(1.0, float(c['axis'][2]))))):.0f} deg"
    if float(c["axis"][2]) < 0.0 and (os.environ.get(NO_WAY_UP) or "0").strip() == "1":
        return "open side up"
    k = LV._scene(sess, d)
    return None if k is None or LV.ways(C, k)[0] else "no height"


def crowded(port, n) -> bool:
    """Before a recap: the open cap lies where the helper laid it, and there is no room for a hand round it any more."""
    from matterix_tasks.chemlab_embodied import crosswalk as X

    from . import assist as A

    inner, cap = port._inner(), f"{n}_cap"
    was = (inner.__dict__.get("_caps_laid") or {}).get(cap)
    p, q = inner.pose(cap)
    if was is None or math.dist([float(c) for c in p], was) > STILL_M or float(inner.tilt_deg(q)) > 20.0:
        return False
    o = [float(c) for c in port.SC.env_origin(inner)]
    c = X.asset_spec(X.asset_spec(inner.scene.assets[n])["cap"])
    yaw = float((port.SC.stations(inner).get(station_of(port, n)) or {}).get("facing_yaw") or 0.0)
    return not A._hand_room(float(p[0]) + o[0], float(p[1]) + o[1], float(p[2]) + o[2] - float(c.get("base_offset_m", 0.0)), float(c["radius_m"]), facing=yaw, palm_room=True)
