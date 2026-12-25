"""The training signal of the open verb (rua/rl_lab/CONTRACT.md section 1): what the packs' reward.py files share.

    rua/skills/<class>/reward.py: phi(inner, ctx) -> {"phi": 0..1, "stage": str, "terms": {name: number}}

phi says how far the scene is on its way to what the verb asks.  It is read, never earned: a function of where the objects and the
hands are now (plus what the judge itself remembers of the verb: a key that was pressed, liquid that has left, strokes done), so the
sum of its changes over a verb is phi(end) - phi(start) and going back and forth earns nothing.  1 exactly when the judge says success
(`judged` below), at most GOAL_MET otherwise.
Shape of every class: a hand comes nearer (`reach`, from the start pose on, whichever hand) < touches < grips < the object itself moves
toward its end condition < the end condition.  What the object has already done counts whatever the hand does next.
Outcome only: positions, contacts, joint values, amounts.  No term names a hand, a grip, a direction of approach or a robot.

What phi may use beside the scene (`inner`) and the verb's start context (rua/skills/<class>/scene.py): ctx["hands"] = [Hand],
ctx["touches"]() = the hands' contacts with anything, ctx["readout"] = the judge's read-out now, ctx["mem"] = what the verb started from
(the distances phi is normalised by).  They are built from the body-neutral hand interface only (rua/host2/bodies.py HandBody).

signal(sess) (route /rua/x/reward) and at(what, sess, read-out) (the verb's start and verdict) run on the simulator's main thread and
change nothing: no physics step, and what the judge's own read-out would change is put back (`untouched`)."""
from __future__ import annotations

import contextlib
import copy
import importlib
import math
import os

import numpy as np

from rua.isaac import checks as CH

AT_START = 0.1            # share of the reach band a hand has at its start distance: moving away still lowers phi, moving nearer raises it
D_MIN_M = 0.05            # a start distance below this counts as this
GOAL_MET = 0.95           # most phi can be while the judge does not say success
SPAN_MIN = 0.05           # (m or rad) a joint that starts nearer to its goal than this is measured over this much
BLEND = 0.02              # fraction of an object's way over which "a hand is near it" hands over to "it has moved"
_NO = object()
HARM = os.environ.get("HOST2_PHI_HARM", "0") in ("1", "2")     # (default 0): what phi did not know, though the judge does: a neighbour thrown over (`judged`), what is
#                           already in when the vessel is lost (pour/reward.py), a holder beside its clip (place/reward.py)
HIGH = os.environ.get("HOST2_PHI_HARM", "0") == "2"       # (an earlier version): and a pour whose stream began higher over the rim than the judge allows (pour/reward.py)
NEIGHBOUR = 0.5           # HARM: with another container knocked over or pushed off its place the step cannot be done until that is put right (KNOCKED): half, as with a wrong key.
#                           66 tries of run2 read .95 with a neighbour lying there and got 1.2 .. 1.4 of 2; putting it right was worth nothing


RIGHTED = os.environ.get("HOST2_PHI_RIGHTED", "0") == "1"  # (default 0): the way of a fallen container back to standing is paid in steps (uncap/reward.py: `righting` below)


# ---------------------------------------------------------------- shapes
def clip(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, float(x)))


def near(d, d0) -> float:
    """1 at distance 0, AT_START at the start distance d0, toward 0 beyond it: falls strictly with d everywhere."""
    x, b = max(0.0, float(d)) / max(float(d0), D_MIN_M), AT_START
    return 1.0 - (1.0 - b) * x if x <= 1.0 else b * math.exp(-(1.0 - b) / b * (x - 1.0))


def way(d, d0) -> float:
    """Share of the start distance d0 already covered (0 at the start or farther, 1 there)."""
    return clip(1.0 - float(d) / max(float(d0), 1e-6))


def moved(before, frac, lo, hi) -> float:
    """before (what the hands alone are worth, <= lo) while the object has not moved; lo .. hi along its way: frac 0 .. 1."""
    f = clip(frac)
    return before + (lo + (hi - lo) * f - before) * min(1.0, f / BLEND)


def start(ctx, key, value) -> float:
    """The value of `key` when the verb began (phi is read once at the start: at())."""
    return ctx["mem"].setdefault(key, value)


def reach(ctx, key, dist) -> tuple:
    """(0..1, metres): the best hand's approach - every hand measured from its own start distance, so bringing either one nearer counts
    from the first centimetre."""
    best, dmin = 0.0, None
    for h in ctx["hands"]:
        d = dist(h)
        if d is None:
            continue
        best = max(best, near(d, start(ctx, ("d0", key, h.name), float(d))))
        dmin = float(d) if dmin is None else min(dmin, float(d))
    return best, dmin


def missing() -> dict:
    """The thing the verb works on is not in this scene, or its plan failed when the verb opened: nobody could do it (rl_lab/reward.py trains on no such verb)."""
    return {"phi": 0.0, "stage": "not_available", "terms": {}}


def out(phi, stage, **terms) -> dict:
    t = {}
    for k, v in terms.items():
        if isinstance(v, (bool, np.bool_)):
            t[k] = int(v)
        elif isinstance(v, (int, float, np.integer, np.floating)) and math.isfinite(float(v)):
            t[k] = round(float(v), 4)
    return {"phi": float(phi), "stage": stage, "terms": t}


def judged(cls):
    """Every pack's phi goes through this: 1 exactly when the judge says success, else 0 .. GOAL_MET."""
    def deco(fn):
        def phi(inner, ctx):
            ctx = dict(ctx)
            ctx.setdefault("mem", {})
            ctx.setdefault("hands", [])
            ctx.setdefault("touches", list)
            if "readout" not in ctx:
                ctx["readout"] = importlib.import_module(f"rua.skills.{cls}.judge").check(inner, ctx)
            r = ctx["readout"] or {}
            o = fn(inner, ctx, r)
            if HARM and r.get("collateral"):
                o["phi"] *= NEIGHBOUR
            o["phi"] = 1.0 if r.get("success") else round(clip(o["phi"], 0.0, GOAL_MET), 5)
            if r.get("success"):
                o["stage"] = "done"
            return o
        phi.__doc__, phi.__wrapped__ = fn.__doc__, fn
        return phi
    return deco


# ---------------------------------------------------------------- geometry
def quat_mat(q):
    """(x, y, z, w) -> 3x3."""
    x, y, z, w = (float(c) for c in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def box_dist(p, c, ax, h) -> float:
    """Distance (m) of point p from the middle of a box (centre c, axes = columns of ax, half sizes h): from the box shrunk by its
    smallest half size - the axis of a bottle, the mid-plane of a plate, the line of a bar.  0 = the point is where a hand that
    encloses the thing has it, whichever side it came from."""
    q = np.asarray(ax, float).T @ (np.asarray(p, float) - np.asarray(c, float))
    k = np.maximum(np.asarray(h, float) - float(np.min(h)), 0.0)
    return float(np.linalg.norm(np.maximum(np.abs(q) - k, 0.0)))


def item_box(inner, n):
    """(centre, axes, half sizes) of a scene item's bound at its pose now (env frame), or None."""
    L = CH._local_corners(inner, n)
    if not L:
        return None
    a = np.asarray(L, float)
    lo, hi = a.min(0), a.max(0)
    p, q = inner.pose(n)
    R = quat_mat(q)
    return np.array([float(c) for c in p]) + R @ (0.5 * (lo + hi)), R, 0.5 * (hi - lo)


def item_dist(inner, n):
    """h -> distance of the hand's grasp point from item n."""
    b = item_box(inner, n)
    if b is None:
        p = np.array([float(c) for c in inner.pose(n)[0]])
        return lambda h: float(np.linalg.norm(h.p - p))
    return lambda h: box_dist(h.p, *b)


def fine(d, span=0.12) -> float:
    """1 at distance 0, 0 from `span` on: the last centimetres of an approach, of which near() over a long way makes little."""
    return clip(1.0 - max(0.0, float(d)) / span)


def mouth_dist(inner, n):
    """h -> distance of the hand's mouth (where its fingers close) from item n, as item_dist."""
    b = item_box(inner, n)
    if b is None:
        p = np.array([float(c) for c in inner.pose(n)[0]])
        return lambda h: float(np.linalg.norm(h.mouth - p))
    return lambda h: box_dist(h.mouth, *b)


def between(h, box, slack=0.004, fade=0.04) -> float:
    """1 when the item (its box: item_box) stands between two digits of a hand that close towards each other: the straight line between their ends passes
    through it, neither end is inside it and the hand's mouth is in it; falls to 0 when that line passes `fade` beside it or the mouth is half of that outside.  Whatever the hand, its shape or its way of holding.  A
    hand that does not say which digits those are (HandBody.pairs_w): 0."""
    best = 0.0
    if box is None:
        return best
    r = float(np.min(box[2]))
    for a, b in h.pairs:
        if min(box_dist(a, *box), box_dist(b, *box)) < r - slack:
            continue
        k = max(8, int(min(1.0, float(np.linalg.norm(b - a))) / 0.006))      # (no hand is wider than 1 m: parts blown 10 km apart by the physics would ask for a million points)
        d = min(box_dist(a + (b - a) * (i / k), *box) for i in range(1, k))
        best = max(best, clip(1.0 - (d - r - slack) / fade))
    if best and h.mouth is not None:                       # the ends of the fingers come together at the mouth: a bottle on the line between two open ends, but 19 mm past the
        m = np.array(h.mouth, float)                       # mouth, was pushed over by the closing fingers (live)
        low = max(float(a[2] + b[2]) / 2.0 for a, b in h.pairs)          # palm down the digits reach on below the mouth: a cap on a bench is gripped with the mouth 12 .. 34 mm over its middle
        m[2] = min(m[2], max(float(box[0][2]), low))
        best *= clip(1.0 - (box_dist(m, *box) - r - slack) / (0.5 * fade))
    return best


def low_z(inner, n) -> float:
    """The lowest point (z) of an item's bound at its pose now: it rises only when the item has left what it stood on.  (Its origin, the
    middle of its base, also rises when the item is tipped over: 28 mm for a 56 mm bottle on its side.)"""
    p, q = inner.pose(n)
    z = CH.lowest_z(CH._local_corners(inner, n), p, q)
    return float(p[2]) if z is None else float(z)


def tilt_deg(inner, n) -> float:
    return float(inner.tilt_deg(inner.pose(n)[1]))


def base_point(inner, n):
    """The item's base centre (env frame) as the scene's location rule takes it: its origin less its base offset, straight down."""
    p = np.array([float(c) for c in inner.pose(n)[0]])
    return p - np.array([0.0, 0.0, base_offset(inner, n)])


def spec_of(inner, n) -> dict:
    try:
        from matterix_tasks.chemlab_embodied import crosswalk as X

        return X.asset_spec(inner.scene.assets[n]) or {}
    except Exception:  # noqa: BLE001 - an item without a catalogue entry
        return {}


def base_offset(inner, n) -> float:
    return float(spec_of(inner, n).get("base_offset_m") or 0.0)


def standing(inner, n) -> str:
    """'floor' | 'lying' | 'up' for an item out of the hand, by the lab's own rules (checks: TOPPLE_DEG, body_floor / FLOOR_Z_M)."""
    p, q = inner.pose(n)
    if float(p[2]) < CH.FLOOR_Z_M:
        on = None
        if CH.sync_part() is not None:
            try:
                on = CH.body_floor(inner, n, p, q).get("on_floor")
            except Exception:  # noqa: BLE001
                on = None
        if on or on is None:
            return "floor"
    return "lying" if float(inner.tilt_deg(q)) > CH.TOPPLE_DEG else "up"


# ---------------------------------------------------------------- the hands
class Hand:
    """One hand now: p = its grasp point, mouth = where a thing has to stand for the fingers to close on it (p unless the body says otherwise:
    HandBody.mouth_w), tips = {finger: point}, pairs = [(a, b)] the ends of the digits that close towards each other (env frame), holding / gripped =
    scene names or None, opening (m), force(item) = contact force (N) between this hand and a scene item."""
    __slots__ = ("name", "p", "tips", "holding", "gripped", "opening", "force", "mouth", "pairs")

    def __init__(self, name, p, tips=None, holding=None, gripped=None, opening=0.0, force=None, mouth=None, pairs=()):
        self.mouth = np.asarray(p if mouth is None else mouth, float)
        self.pairs = [(np.asarray(a, float), np.asarray(b, float)) for a, b in pairs]
        self.name, self.p, self.tips = name, np.asarray(p, float), {k: np.asarray(v, float) for k, v in (tips or {}).items()}
        self.holding, self.gripped, self.opening = holding, gripped, float(opening)
        self.force = force if force is not None else (lambda n: 0.0)


def in_hand(ctx, n):
    """The hand that has item n, or None: it holds it (the body's rule: pressed by its fingers and carried by nothing else), or grips it.  The grip rule
    asks only for a thumb and a finger that press, from wherever: pressed from one side (down on a bottle that lies, on top of a cap) is no grip here
, as far as the contact report says it."""
    return next((h for h in ctx["hands"] if h.holding == n or (h.gripped == n and opposed(ctx, n, hand=h.name) is not False)), None)


def righting(inner, ctx, n, tilt, also=()) -> float:
    """HOST2_PHI_RIGHTED: how far item n, which lies, is on its way back to standing: a hand comes to it (0 .. 0.3, half of it over the last 12 cm), has it - or one of `also`, a cap still
    on its thread - (0.5), turns it up (.. 0.85 where it no longer counts as fallen).  1, standing, is the caller's."""
    if any(in_hand(ctx, x) is not None for x in (n, *also)):
        return 0.5 + 0.35 * clip((90.0 - float(tilt)) / (90.0 - CH.TIP_KNOCK_DEG))
    near_, d = reach(ctx, "righting", mouth_dist(inner, n))
    return 0.15 * near_ + 0.15 * fine(9.9 if d is None else d)


SQUEEZE = 0.6             # two contacts whose forces are this far against each other (minus the cosine between them) hold a thing between them: with less, on
#                           the upper side of a lying bottle or on top of a cap, it slips out (friction 0.6 holds from -0.47 on)


def squeeze(fa, fb) -> float:
    """0 .. 1: how far two contact forces push against each other (1: from opposite sides, 0: side by side, or both from above)."""
    a, b = np.asarray(fa, float), np.asarray(fb, float)
    k = float(np.linalg.norm(a) * np.linalg.norm(b))
    return clip(-float(a @ b) / k / SQUEEZE) if k > 1e-9 else 0.0


def touch_item(ctx, *names, centre=None) -> tuple:
    """(share 0..1, newtons) of the hands' contact with any of the named scene items (an item and the cap on it): 0 = none; else 0.5 .. 1
    with how far one hand's contacts have it between them: their points on opposite sides of `centre` and, where the contact report gives the forces,
    these against each other (by the points alone two fingers pressed on top of a cap were "from opposite sides")."""
    f = max([float(h.force(n)) for h in ctx["hands"] for n in names] or [0.0])
    by = {}
    for c in ctx["touches"]():
        if c.get("item") in names and c.get("at") is not None:
            by.setdefault(c["hand"], []).append((np.asarray(c["at"], float), c.get("f")))
            f = max(f, float(c.get("n") or 0.0))
    if f <= 0.0 and not by:
        return 0.0, 0.0
    spread = 0.0
    for pts in by.values():
        if len(pts) > 1:
            m = np.mean([p for p, _f in pts], axis=0) if centre is None else np.asarray(centre, float)
            u = [((p - m)[:2] / max(1e-6, float(np.linalg.norm((p - m)[:2]))), w) for p, w in pts]
            spread = max(spread, max(min(0.5 * (1.0 - float(a @ b)), 1.0 if fa is None or fb is None else squeeze(fa, fb))
                                     for i, (a, fa) in enumerate(u) for b, fb in u[i + 1:]))
    return 0.5 + 0.5 * clip(spread), f


def opposed(ctx, *names, hand=None) -> bool | None:
    """Does one hand (this one) have the item between its contacts (squeeze > 0 for two of them)?  None: the contact report does not say (no forces)."""
    by, known = {}, False
    for c in ctx["touches"]():
        if c.get("item") in names and c.get("f") is not None and hand in (None, c["hand"]):
            by.setdefault(c["hand"], []).append(c["f"])
            known = True
    return any(squeeze(a, b) > 0.0 for fs in by.values() for i, a in enumerate(fs) for b in fs[i + 1:]) if known else None


def hands_of(sess) -> list:
    ad, bs, o0 = sess.ad, sess.bs, sess._o0()
    res = []
    for s in ad.hands(bs):
        res.append(Hand(s, np.asarray(ad.grasp_w(bs, s), float) - o0,
                        {f: np.asarray(ad.fingertip_w(bs, s, f), float) - o0 for f in sess.spec.fingertips},
                        ad.holding(bs, s), ad.gripped(bs, s), ad.opening(bs, s), lambda n, _s=s: float(ad.contact_n(bs, _s, n)),
                        mouth=np.asarray(ad.mouth_w(bs, s), float) - o0 if hasattr(ad, "mouth_w") else None,
                        pairs=[(np.asarray(a, float) - o0, np.asarray(b, float) - o0) for a, b in ad.pairs_w(bs, s)] if hasattr(ad, "pairs_w") else ()))
    return res


def item_prims(sess) -> dict:
    """{prim (path under the env): scene key} of the scene's rigid items (several frames share an item's prim: the item's own key)."""
    if sess.reward_mem.get("prims") is None:
        sess.reward_mem["prims"] = {str(o.cfg.prim_path).split("/env_", 1)[-1].split("/", 1)[-1]: k
                                    for k, o in sess.inner.env.scene.rigid_objects.items()}
    return sess.reward_mem["prims"]


def touches_of(sess):
    """() -> [{hand, item (scene key), prim (path under the env), n, at (env frame), link, f = the force on it (N, env axes)}] of the hands' links, from the contact report of the
    last physics step; read once."""
    memo = []

    def f():
        if not memo:
            link = {str(p).rsplit("/", 1)[-1]: s for s in sess.ad.hands(sess.bs) for p in sess.ad.hand_link_paths(sess.bs, s)}
            hits, prims = sess._hits(top=64, skip_floor=True), item_prims(sess)
            memo.append([{"hand": link[h["body_link"]], "item": prims.get(str(h.get("other_prim") or ""), h.get("other")),
                          "prim": h.get("other_prim"), "n": h.get("force_n"), "at": h.get("at_env"), "link": h.get("body_link"), "f": h.get("force_on_body")}
                         for h in (hits if isinstance(hits, list) else []) if h.get("body_link") in link])
        return memo[0]
    return f


# ---------------------------------------------------------------- an instrument's or a cupboard's joint (door / part / knob)
def handle(iid, joint) -> dict | None:
    """The box a hand goes to on a moving part: the grip the step facts name (rua/skills/_facts.grip_part); on a leaf nobody gave a grip
    (the GC oven's door) a strip along its free edge, on any other part the part itself.  {link, xyz, rpy, size}."""
    from matterix_tasks.chemlab_embodied import gestures as G
    from matterix_tasks.chemlab_embodied import st_geom as SG
    from rua.skills import _facts as F

    hb = F.grip_part(iid, joint)
    if hb is not None:
        return hb
    links = G._urdf(iid)[1]
    rows = [(ln, r) for ln in G.fixed_subtree(iid, joint) for r in links.get(ln, [])]
    if not rows:
        return G.handle_box(iid, joint)
    ln, r = max(rows, key=lambda t: t[1][2][0] * t[1][2][1] * t[1][2][2])
    xyz, rpy, size = [float(c) for c in r[0]], tuple(r[1]), [float(c) for c in r[2]]
    ji = G.joint_info(iid, joint) or {}
    fr = G.link_frames(iid, {}).get(ji.get("child"))
    if ji.get("type") != "prismatic" and fr is not None and max(size) > 0.06:
        m = G.box_world(iid, ln, xyz, rpy, size, {}, (0.0, 0.0, 0.0), 0.0)
        a = np.asarray(fr[1], float) @ np.asarray([float(c) for c in ji.get("axis") or (0, 0, 1)])
        k = min(range(3), key=lambda i: size[i])
        w = min((i for i in range(3) if i != k), key=lambda i: abs(float(np.asarray(m["ax"][i], float) @ a)))
        far = 1.0 if float((np.asarray(m["c"], float) - np.asarray(fr[0], float)) @ np.asarray(m["ax"][w], float)) >= 0.0 else -1.0
        strip = min(0.03, size[w])
        xyz = [c + float(e) * far * 0.5 * (size[w] - strip) for c, e in zip(xyz, np.asarray(SG.rpy_mat(*rpy), float)[:, w])]
        size[w] = strip
    return {"link": ln, "xyz": xyz, "rpy": rpy, "size": size}


def grip_box(inner, ctx, iid, joint, value):
    """{c, ax, h} (env frame) of the part's grip at joint value `value`, from the asset's own geometry (what the step facts state)."""
    from matterix_tasks.chemlab_embodied import gestures as G

    with ctx.get("lookups", contextlib.nullcontext)():
        hb = ctx["mem"].get("handle_box", _NO)
        if hb is _NO:
            hb = ctx["mem"]["handle_box"] = handle(iid, joint)
        if hb is None:
            return None
        pl = inner.attach_gestures().runner.placement(iid)
        b = G.box_world(iid, hb["link"], hb["xyz"], hb["rpy"], hb["size"], {joint: value}, pl.origin_w, pl.yaw_w)
    return np.asarray(b["c"], float), np.asarray(b["ax"], float).T, np.asarray(b["h"], float)     # box_world's ax = the columns, as rows


def part_links(inner, ctx, iid, joint) -> tuple:
    """(prim path of the articulation under the env, names of the links the joint moves)."""
    k = ctx["mem"].get("part_links", _NO)
    if k is _NO:
        from matterix_tasks.chemlab_embodied import gestures as G

        with ctx.get("lookups", contextlib.nullcontext)():
            ji = G.joint_info(iid, joint) or {}
        art = inner.attach_gestures().runner._art(iid)
        root = str(art.cfg.prim_path).split("/env_", 1)[-1].split("/", 1)[-1]
        k = ctx["mem"]["part_links"] = (root, tuple({ji.get("child"), *(ji.get("subtree") or ())} - {None}))
    return k


def touches_part(inner, ctx, iid, joint) -> float:
    """Newtons between any hand and the moving part (0.0 = not touched)."""
    root, links = part_links(inner, ctx, iid, joint)
    f = 0.0
    for c in ctx["touches"]():
        p = str(c.get("prim") or "")
        if p.startswith(root + "/") and any(x in links for x in p[len(root) + 1:].split("/")):
            f = max(f, float(c.get("n") or 0.0), 1e-3)
    return f


def joint_phi(inner, ctx, r) -> dict:
    """A door, lid, sash, tray or knob on its joint: a hand comes to the grip (0 .. 0.25), touches the moving part (0.35), then the joint's
    own way from its start value to the asked one (0.35 .. 0.95; past it or the wrong way counts back)."""
    iid, joint, v, v0, goal = r.get("instrument"), r.get("joint"), r.get("value"), r.get("start"), r.get("goal")
    if v is None or goal is None:
        return missing()
    b = grip_box(inner, ctx, iid, joint, v)
    near_, d = reach(ctx, "grip", (lambda h: box_dist(h.p, *b)) if b is not None else (lambda h: None))
    f = touches_part(inner, ctx, iid, joint)
    hand = 0.35 if f > 0.0 else 0.25 * near_
    v0 = start(ctx, "v0", v if v0 is None else v0)
    frac = 1.0 - abs(v - goal) / max(abs(goal - v0), SPAN_MIN)
    p = moved(hand, frac, 0.35, 0.95) if frac > 0.0 else hand * clip(1.0 + frac)
    return out(p, "move" if frac > BLEND else ("grip" if f > 0.0 else "reach"), hand_m=d, touch_n=f, value=v, goal=goal, travel=frac)


def turn_phi(inner, ctx, r) -> dict:
    """A gas cylinder's handwheel or regulator knob: a hand at its rim (0 .. 0.25), on it (0.35), then the turn made in the asked sense
    over the turn needed (0.35 .. 0.95)."""
    need, turned = r.get("need_deg"), r.get("turned_deg")
    if not need or turned is None:
        return missing()
    art = inner.env.scene["valvehead_" + str(r.get("cylinder"))]
    b = link_box(inner, art, r.get("joint"), ctx)
    near_, d = reach(ctx, "grip", lambda h: box_dist(h.p, *b))
    root = str(art.cfg.prim_path).split("/env_", 1)[-1].split("/", 1)[-1]
    link = ctx["mem"]["turn_link"]
    f = max([float(c.get("n") or 1e-3) for c in ctx["touches"]() if str(c.get("prim") or "").startswith(root + "/")
             and link in str(c["prim"]).split("/")] or [0.0])
    hand = 0.35 if f > 0.0 else 0.25 * near_
    frac = float(turned) * float(r.get("sense") or 1) / float(need)
    p = moved(hand, frac, 0.35, 0.95) if frac > 0.0 else hand * clip(1.0 + frac)
    return out(p, "move" if frac > BLEND else ("grip" if f > 0.0 else "reach"), hand_m=d, touch_n=f, turned_deg=turned, need_deg=need)


def link_box(inner, art, joint, ctx):
    """(centre, axes, half sizes) of the link a joint of `art` moves, at its pose now (env frame): the link's body pose from physics, its
    size from the stage once."""
    import torch

    e = int(getattr(inner, "env_index", 0))
    m = ctx["mem"]
    if "turn_box" not in m:
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = inner.env.sim.stage
        root = stage.GetPrimAtPath(str(art.cfg.prim_path).replace("env_.*", f"env_{e}"))
        body = next(p.GetRelationship("physics:body1").GetTargets()[0] for p in Usd.PrimRange(root)
                    if p.IsA(UsdPhysics.Joint) and p.GetName() == joint)
        prim = stage.GetPrimAtPath(body)
        bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeUntransformedBound(prim)
        rg = bb.ComputeAlignedRange()
        lo, hi = np.array(rg.GetMin(), float), np.array(rg.GetMax(), float)
        m["turn_link"], m["turn_box"] = prim.GetName(), (0.5 * (lo + hi), 0.5 * (hi - lo))
        m["turn_ix"] = list(art.body_names).index(prim.GetName())
    c, h = m["turn_box"]
    with torch.inference_mode():
        P = art.data.body_link_pose_w
        P = P.torch if hasattr(P, "torch") else P
        pose = [float(v) for v in P[e, m["turn_ix"]]]
    o0 = np.array([float(v) for v in inner.env.scene.env_origins[e]])
    R = quat_mat(pose[3:7])
    return np.array(pose[:3]) - o0 + R @ c, R, h


LIES_NEAR_M = 0.05


def lies_as_asked(inner, n, cid, to) -> bool:
    """HOST2_LIES_AS_ASKED=1 (PLGA k 98; 0 = as before): a thing that lies because its place asks it to lie (a syringe in the mixer's port) has not fallen over:
    let go there it lies within the topple rule's own angle (checks.TOPPLE_DEG) of the way the place asks for, its base within LIES_NEAR_M of its place.  Before, the event "fell over" cut the
    step's turns and the signal read "fallen" for a syringe the judge called done.  A place where things stand is not touched."""
    if os.environ.get("HOST2_LIES_AS_ASKED", "0") != "1" or not to:
        return False
    try:
        from rua.skills.place.facts import lies_at
        from rua.skills.place.reward import askew_deg
        t = inner.scene.target(dict(to), cid)
        return t is not None and lies_at(t) and askew_deg(inner, n, t) <= CH.TOPPLE_DEG and math.dist([float(c) for c in base_point(inner, n)], [float(c) for c in t.rest_w]) <= LIES_NEAR_M
    except Exception:  # noqa: BLE001 - a scene that cannot say: as before
        return False


# ---------------------------------------------------------------- harmful events (the lab's own rules, no threshold of our own)
def events_of(sess, r) -> list:
    """[{kind, item, ...}] of what has gone wrong since the verb began, by the lab's own read-outs: another container knocked over or
    pushed off its place (checks.collateral), the item held at the start let fall, the verb's own item on the floor or lying, a cap on the
    floor, liquid or a tool's load spilled, a key that was not asked for.  An event stays listed for the rest of the verb."""
    inner, seen, base = sess.inner, sess.reward_seen, sess.reward_mem
    now = []
    for e in r.get("collateral") or []:
        tipped = float(e.get("tilt_deg") or 0.0) > CH.TIP_KNOCK_DEG
        now.append({"kind": "dropped" if e.get("dropped") else ("knocked_over" if tipped else "pushed_away"), "item": e.get("container"),
                    "moved_mm": e.get("moved_mm"), "tilt_deg": e.get("tilt_deg")})
    cid = r.get("container") or r.get("source") or (sess.ctx or {}).get("container")
    n = CH.scene_name(inner, cid) if cid else None
    if n is not None and n in inner.env.scene.keys():
        st = "held" if inner.held(n) else standing(inner, n)
        if st == "lying" and lies_as_asked(inner, n, cid, ((sess.ctx or {}).get("plan") or {}).get("to")):
            st = "up"
        if st in ("floor", "lying") and base.setdefault("own_state0", st) != st:
            now.append({"kind": "dropped" if st == "floor" else "knocked_over", "item": cid, "own": True})
        base.setdefault("own_state0", st)
    if r.get("cap_on_floor"):
        now.append({"kind": "dropped", "item": r.get("cap_body"), "own": True})
    if r.get("code") == "SPILLED" or int(r.get("spilled") or 0) > 0 or (r.get("first_spill") and float(r.get("spilled_ml") or 0.0) > _drop_ml()):
        now.append({"kind": "spilled", "item": cid, "ml": r.get("spilled_ml"), "own": True})
    for k in r.get("other_keys_pressed") or []:
        now.append({"kind": "wrong_key", "item": k})
    for e in r.get("wrong_port") or []:
        now.append({"kind": "wrong_port", "item": str(e)})
    for e in now:
        seen.setdefault((e["kind"], str(e["item"])), {k: v for k, v in e.items() if v is not None})
    return list(seen.values())


def _drop_ml() -> float:
    from matterix_tasks.chemlab_embodied import pour_check as PC

    return float(PC.DROP_ML)                               # the pour rule's own "nothing was spilled"


# ---------------------------------------------------------------- the session side
@contextlib.contextmanager
def untouched(sess, full=False):
    """The judge's read-out leaves traces (the collateral tracker is stopped by its reader, a watch takes one more sample): inside this
    they are put back, so a verb read a hundred times is judged as one read once."""
    d = sess.inner.__dict__
    keep = {k: d.get(k, _NO) for k in ("_sync_collat", "_sync_moved_other", "_sync_held_facts", "step_hook")}
    plain = (dict, list, set, tuple, int, float, bool, str, type(None))
    ws = [getattr(sess, a, None) for a in ("watch", "tooluse", "boat", "tongs", "plug")]
    saved = [(w, {k: copy.copy(v) for k, v in w.__dict__.items() if type(v) in plain}) for w in ws if w is not None]
    snap = CH.snapshot
    tr, pre = d.get("_sync_collat"), (sess.ctx or {}).get("collateral") or {}
    if not full and tr is not None and tr.samples > 0:
        # the collateral rule charges only what the tracker saw touched, or what was in the hand at the start: only those are looked up
        # (where every item of the lab is costs a second after a move, this a few ms)
        keep_n = set(tr.touched) | {n for n, a in pre.items() if a.get("loc") == {"robot": "gripper"}}
        CH.snapshot = lambda inner, skip=(), track=True: snap(
            inner, skip=set(skip) | {n for n in (getattr(inner, "handled", None) or []) if n not in keep_n}, track=track)
    try:
        yield
    finally:
        CH.snapshot = snap
        for w, s in saved:
            w.__dict__.update(s)
        for k, v in keep.items():
            if v is _NO:
                d.pop(k, None)
            else:
                d[k] = v


def _lookups(sess):
    from rua.host2.labtask import scene_port as SP

    return lambda: SP.facts_context(SP.PORT, sess.step, sess)


def _signal(sess, r=None) -> dict:
    cls = sess.step.get("verb_class")
    if r is None:
        with untouched(sess):
            r = sess._readout()
    ctx = dict(sess.ctx, hands=hands_of(sess), touches=touches_of(sess), readout=r, mem=sess.reward_mem, lookups=_lookups(sess), body=sess)
    o = importlib.import_module(f"rua.skills.{cls}.reward").phi(sess.inner, ctx)
    s = {"n": sess.step.get("n"), "verb_class": cls, **o, "success": bool(r.get("success")), "code": r.get("code"),
         "events": events_of(sess, r)}
    try:                                                   # 12-22: where the verb's thing stands now, for the driver's [target] line (_now.py)
        from rua.skills import _now

        s["now"] = _now.measure(sess, r, o.get("terms"))
    except Exception as exc:  # noqa: BLE001 - the signal itself does not depend on it
        s["now_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    return s


def at(what, sess, readout=None):
    """The verb's own two moments: 'start' (what phi is measured from) and 'final' (the verdict, the body's bridges still on)."""
    if what == "start":
        sess.reward_mem, sess.reward_seen, sess.reward_end = dict((getattr(sess, "ctx", None) or {}).get("stood") or {}), {}, None       # stood: a swirl that begins in the hand (heldstart.py)
        sess.reward_start = _signal(sess)
    elif what == "final":
        sess.reward_end = _signal(sess, readout)


def signal(sess) -> dict:
    """The open verb's signal now; after its verdict the one read with it."""
    end = getattr(sess, "reward_end", None)
    return dict(end) if end is not None else _signal(sess)
