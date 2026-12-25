"""Where a thing goes next in this task, and whether the hand that holds it stands clear there.

Why.  1242 places the policy was asked for (run2 rounds 38-43, both morning exams, the STOP_ON_MISS pair): in 198 the start text said that the hand, the thing upright in it as it is
held, is not clear at the place, turned about the upright axis either: 28 done, of the 1044 others 901.  88 of the 198 grips came from the helper, 110 from the policy's own pick, which was
never told where the thing goes.  In steps that were clear in another try: 317 of 395 done when clear, 13 of 130 when not.

Two settings, both default 0:
  HOST2_GRIP_FITS_NEXT=1   the helper (labtask/assist.py give) asks its recorded grips for the thing's next place before it hands it over, and hands over one that is clear there
  HOST2_NEXT_PLACE_FACT=1  facts: the pick says where the thing goes next, and once a hand holds it, whether that hand would be clear there; the place says which numbers are the thing's foot
                           and which the hand's

One test: the text's own (_facts.room_there: move()'s inverse kinematics and its look at the room), asked with the wheels where that place's verb begins (HandBody.as_if; nothing moves)."""
from __future__ import annotations

import functools
import json
import math
import os
import re
import time
from pathlib import Path
from types import SimpleNamespace

GRIP, FACT = "HOST2_GRIP_FITS_NEXT", "HOST2_NEXT_PLACE_FACT"
ASK_S = 60.0                       # wall; then the grips that were not asked keep their order
WAYS = 2                           # of a held thing: that many poses which stand clear are put to move()'s own check with its way (quick)
HELD_ASKS, HELD_M = 3, 0.010      # the held thing (_now.py) is asked this many times a verb at most, anew only when it has moved this far in the hand
ANSWERS = {}                       # the helper's answers so far in this simulator (in_order): the same step of the next episode asks nobody
FITS, NEARLY, NOT = 2, 1, 0        # the hand is clear there | clear only some way above the point, or no way to it was found from its carrying pose | not clear


def on(env) -> bool:
    return os.environ.get(env, "0") == "1"


@functools.lru_cache(maxsize=None)
def _verbs(file) -> tuple:
    d = json.loads(Path(file).read_text())
    return tuple(v for c in d["commands"] for v in c.get("verbs") or [])


def verbs_of(task) -> tuple:
    """The task's own list of verbs (the one the training counts by: of the room variant and the doors this simulator was started with), () when it has none."""
    try:
        from rua.rl_lab import fleet

        return _verbs(str(fleet.verbs_file(task, dict(os.environ)))) if task in fleet.VERBS else ()
    except Exception as exc:  # noqa: BLE001 - a task without a list
        print(f"[rua] next place: no verb list for {task}: {type(exc).__name__}: {exc}"[:300], flush=True)
        return ()


def part_of(v) -> str:
    """The moving part that a press or a door verb of the list works: key_door_left -> door_left, joint_sample_lid -> sample_lid, door -> door."""
    g = v.get("gesture") or {}
    n = str(g.get("part") or g.get("key") or v.get("item") or "")
    return re.sub(r"^(key|joint)_|_joint$", "", n)


def opened_by(unit, verbs) -> dict:
    """{part: how far a door verb opens or shuts it (rad or m), None = a key was pressed for it once (it goes to its other end)}: what these verbs do to the instrument `unit`."""
    out = {}
    for x in verbs:
        if x.get("verb_class") not in ("press", "door") or unit not in (x.get("instrument"), x.get("station")):
            continue
        p, to = part_of(x), x.get("target")
        if x["verb_class"] == "door" and isinstance(to, (int, float)):
            out[p] = float(to)
        elif p in out and out[p] is None:             # the same key twice: as it was
            del out[p]
        elif p:
            out[p] = None
    return out


def next_in(verbs, k, item) -> dict | None:
    """The verb behind the k-th (1 = the first) that sets `item` down, {k, place, station, moved: the instrument there when a key or a door of it is worked before, parts: opened_by()'s}; None: none, or it is taken up once more before that (then somebody else set it down), or k is no
    number of the list."""
    if not isinstance(k, int) or not 0 <= k <= len(verbs):
        return None
    for i, v in enumerate(verbs[k:], k + 1):
        if v.get("item") != item:
            continue
        if v.get("verb_class") == "pick":
            return None
        if v.get("verb_class") == "place" and v.get("target"):
            unit = str(v["target"]).split(":")[0]
            parts = opened_by(unit, verbs[k:i - 1])
            return {"k": i, "place": v["target"], "station": v.get("station"), **({"moved": unit, "parts": parts} if parts else {})}
    return None


def same(task, spec, say=None) -> bool:
    """The step's number k is that of this list: the same verb of the same thing stands there.  Else a place would be told that belongs to another step.
    say: who takes the line about it (the stand-in host's file); None: the screen."""
    v, k = verbs_of(task), spec.get("k")
    ok = isinstance(k, int) and 1 <= k <= len(v) and all(v[k - 1].get(x) == spec.get(x) for x in ("verb_class", "item"))
    if not ok and v:
        (say or functools.partial(print, flush=True))(f"[rua] next place: step {k} of {task} ({spec.get('verb_class')} {spec.get('item')}) is not that of the list: nothing is said")
    return ok


def next_of(task, k, item) -> dict | None:
    return next_in(verbs_of(task), k, item)


def root_at(port, station, item, place, hand, task=None) -> tuple | None:
    """(x, y, yaw) of the action frame's origin (world) where the place's verb begins: the middle of the station's line at the body's own distance, or that place's proven stand
    (rua/bodies/<body>/stands.json)."""
    from rua.host2.labtask import stands as SD

    SC, inner = port.SC, port._inner()
    st, ad = SC.stations(inner).get(station), SC.STATE["adapter"]
    if st is None:
        return None
    name = getattr(ad, "name", None)
    e = SD.find(name, "place", item, place, task, station) or {}
    u, v = e.get(hand) or SD.walk(name, station, task) or (0.0, ad.v_default)
    x, y = ad.frame_from_front(st["origin_xy"][0], st["origin_xy"][1], float(u), float(v), st["facing_yaw"], st["direction_xy"])
    return float(x), float(y), float(st["facing_yaw"])


def doors_moved(sess, iid, parts, o) -> tuple:
    """({link: (R, p, t)}, names): how the steps before that place leave the instrument's doors: a point x of the link (world) goes to R (x - p) + p + t.  o: the env's origin in the world.
    12-24: the first version left the moving parts out; the balance's doors, open, still stand beside its pan, and it called a hold clear that met them there."""
    import numpy as np
    from matterix_tasks.chemlab_embodied import gestures as G

    from rua.skills import _facts as F
    from rua.skills.door.riders import below
    from rua.skills.door.swing import rot

    out, names = {}, []
    for j in [str(j) for j in sess.inner.env.scene[iid].joint_names]:
        n = re.sub(r"^joint_|_joint$", "", j)
        if n not in parts:
            continue
        g = F.part_geometry(sess, iid, j)
        v, lo, hi = (float(g[k] or 0.0) for k in ("v", "lo", "hi"))
        to = parts[n]
        if to is None:
            full = hi if abs(hi) >= abs(lo) else lo
            to = full if abs(v) < 0.5 * abs(full) else 0.0
        a, p = np.asarray(g["axis"], float), np.asarray(g["point"], float) + o
        T = (np.eye(3), p, a * (to - v)) if g["type"] == "prismatic" else (np.asarray(rot(a, to - v), float), p, np.zeros(3))
        out.update({ln: T for ln in {(G.joint_info(iid, j) or {}).get("child")} | below(iid, j) if ln})
        names.append(n)
    return out, names


class Few:
    """A body of which move()'s own check with its way (would, 1.5 s) is asked WAYS times and no more; everything else is the body's."""

    def __init__(self, ad):
        self.ad, self.left = ad, WAYS

    def __getattr__(self, name):
        return getattr(self.ad, name)

    def would(self, *a, **k):
        self.left -= 1
        return self.ad.would(*a, **k) if self.left >= 0 else {"free": False, "why": "not asked"}


def quick(sess, d, hand, rest, side) -> tuple:
    """12-24: room_there's answer at a fraction of its time, for the thing just picked up: the hand as it is by move()'s own check, its turns by the pose alone (stands_clear) and that check only for
    the first of them that stand clear; then beside the point in the same way.  Why: in the 8 rooms of try5 the whole question after each reply took 553 of the picks' 903 s."""
    from rua.skills import _clear_turn as CT
    from rua.skills import _facts as F

    ad = sess.ad
    turn, stops = F.clear_turn(sess, d, hand, rest, turns=(0,))
    if not stops:
        return turn, None, None
    sess.ad = Few(ad)
    b = CT.beside(sess.inner, sess.bs, sess.ad, d["n"], hand, rest, [(0.0, 0.0)], CT.TURNS_DEG[1:] + (CT.FINE_DEG if on("HOST2_PLACE_TURN_FINE") else ()) + (CT.FURTHER_DEG if on("HOST2_PLACE_HAND_AT") else ()))
    if b and b["free"]:
        return b["turn"], None, None
    sess.ad = Few(ad)
    aside = F.beside_there(sess, d, hand, rest, float(side()))
    sess.ad = Few(ad)                                      # for what is asked above the point
    return None, (stops[0], [b["turn"]] if b else []), aside


def ask(port, item, nx, hand, grip=None, task=None, at_point=True, beside=True, fast=False) -> dict | None:
    """Would this hand, with the thing in it (as it holds it now, or by the recorded grip `grip`), be clear at the thing's next place?  {"fits": FITS | NEARLY | NOT, "turn_deg", "beside", "why"};
    None: it cannot be asked (no such place in this room, a place where the thing lies, a body that does not answer).  On the simulator's thread; nothing moves.
    at_point / beside False: that half is not asked.  With the beside half also the way out over the point.  fast: both halves by quick()."""
    from rua.host2.room import carry as CY
    from rua.skills import _facts as F
    from rua.skills.place.facts import lies_at, place_tolerance

    inner, ad, bs = port._inner(), port.SC.STATE["adapter"], port.body[0]
    n = (getattr(inner.scene, "containers", None) or {}).get(item)
    if n is None or getattr(ad, "as_if", None) is None or not on("HOST2_PLACE_TURN"):
        return None
    loc = nx["place"] if isinstance(nx["place"], dict) else port._location(inner, nx["place"])
    t = inner.scene.target(dict(loc), item) if loc else None
    if t is None or lies_at(t):
        return None
    at = None if nx.get("here") else root_at(port, nx.get("station"), item, nx["place"], hand, task)
    if at is None and not nx.get("here"):
        return None
    rest, e = [float(c) for c in t.rest_w], int(getattr(inner, "env_index", 0))
    paths = {m: str(inner.env.scene[m].cfg.prim_path).replace("env_.*", f"env_{e}") for m in (CY.movers(inner.env, [n]) or {n: None})}
    sess = SimpleNamespace(inner=inner, ad=ad, bs=bs, tongs=None, step={}, ctx={}, spec=getattr(ad, "spec", None))
    doors, names = {}, []
    if nx.get("moved") and nx["moved"] in inner.env.scene.articulations.keys():
        import numpy as np

        root = str(inner.env.scene[nx["moved"]].cfg.prim_path).replace("env_.*", f"env_{e}")
        moved, names = doors_moved(sess, nx["moved"], nx["parts"], np.asarray([float(c) for c in inner.env.scene.env_origins[e]], float))
        doors = {root: moved} if moved else {}
    with ad.as_if(bs, inner, n, paths, at=at, grip=grip, doors=doors) as ok:
        if not ok:
            return {"fits": NOT, "why": "no arm pose for this grip"}
        d = F.item(sess, item)
        tol = place_tolerance(t.kind, float(d["spec"].get("radius_m") or 0.03), getattr(t, "item_rot_w", None) is not None, (getattr(t, "grasp", None) or {}).get("seat_tol_m"))
        side = lambda: 0.0 if furnace(nx["place"]) else F.open_side(sess, t, item, d, rest, tol)      # noqa: E731 - asked only when it is needed
        turn, stops, b = quick(sess, d, hand, rest, side) if fast else F.room_there(sess, d, hand, rest, side, at_point, beside)
        up = _above(sess, d, hand, rest) if stops and beside and not b else None
    more = {"doors": names} if names else {}
    if not stops:
        return {"fits": FITS, "turn_deg": turn, **more}
    if b:
        return {**more, "fits": FITS if b["free"] else NEARLY, "turn_deg": b["turn"], **({"beside": [round(float(c), 3) for c in b["off"]]} if any(b["off"]) else {"why": "the hand stands clear, but no way to it was found from where it is now"})}
    if up:
        return {**more, "fits": NEARLY, "above_mm": round(1e3 * up["off"][2]), "why": stops[0]}
    return {**more, "fits": NEARLY if stops[1] or stops[0].startswith("the hand stands clear") else NOT, "why": stops[0]}


def lies(item, nx) -> bool:
    """The thing lies at its next place (a syringe in its port), it does not stand upright there."""
    from rua.host2.labtask import scene_port as SP
    from rua.skills.place.facts import lies_at

    port = SP.get()
    loc = nx["place"] if isinstance(nx["place"], dict) else port._location(port._inner(), nx["place"])
    t = port._inner().scene.target(dict(loc), item) if loc else None
    return t is not None and lies_at(t)


def _above(sess, d, hand, rest):
    """Where the text ends when no turn is clear: some way above the point, turned as now (_facts.hand_at, the same heights).  Of the places the text called blocked, 26 of 68 with this way
    out were done, 2 of 130 without it, 898 of 1040 of the clear ones (the 1242 of run2 and before)."""
    from rua.skills import _clear_turn as CT

    return CT.beside(sess.inner, sess.bs, sess.ad, d["n"], hand, rest, [(0.0, 0.0, u) for u in CT.ABOVE_M], (0,))


def furnace(place) -> bool:
    """A furnace's hearth: the judge there takes a thing at its own spot only (_facts.place, tongs)."""
    return "hearth" in str(place)


def _key(port, item, nx, g, task) -> str:
    """What the answer for a recorded grip hangs on: the task, the thing, its next place and what the steps before do to its doors, the grip; asked where the robot stands now, that too."""
    at = [round(float(c), 2) for c in (*port.body[0].oA[:2], port.body[0].yaw)] if nx.get("here") else None
    return json.dumps([task, item, {k: v for k, v in nx.items() if k != "k"}, g.get("id"), g["hand"], at], sort_keys=True, default=str)


def in_order(port, item, nx, grips, rec=None, task=None):
    """The recorded grips, one that is clear at the next place first: yields them; a grip is asked only when it is its turn, for the exact point and, not clear there, beside it, before the next one is asked
    (758 tries with a clear hold, 715 done; clear beside the point is no worse than at it: so the first of today's order that is clear stays).
    None clear, or ASK_S gone: those that are nearly, then the others, in the order they came.  rec: a list that gets [grip id, answer] of every grip asked."""
    t0, order, rank = time.time(), {}, {}
    for i, g in enumerate(grips):
        order.setdefault((g.get("id"), g["hand"]), (i, g))
    for key, (_i, g) in order.items():
        if time.time() - t0 > ASK_S:
            break
        try:
            known = _key(port, item, nx, g, task)
            a = ANSWERS[known] if known in ANSWERS else ask(port, item, nx, g["hand"], g, task)
            if a is not None:
                ANSWERS[known] = a
        except Exception as exc:  # noqa: BLE001 - the helper then hands over as before
            a = {"error": f"{type(exc).__name__}: {exc}"[:200]}
        if rec is not None:
            rec.append([g.get("id"), a])
        if a is None:                                   # it cannot be asked here: as they came
            break
        rank[key] = a.get("fits", NOT)
        if rank[key] == FITS:
            yield g
    yield from (g for _f, _i, g in sorted(((-rank.get(k, NOT), i, g) for k, (i, g) in order.items() if rank.get(k, NOT) != FITS), key=lambda r: r[:2]))


def said(a, hand, nx) -> str:
    """The answer in the words of the place's own facts."""
    there = f"at {nx['place']}, where it goes next, upright in the {hand} hand as it is held now" + (f" (its {' and '.join(a['doors'])} as the steps before that one leave {'it' if len(a['doors']) == 1 else 'them'})" if a.get("doors") else "")
    off = f"{1e3 * math.hypot(*a['beside'][:2]):.0f} mm beside it" + (f" and {1e3 * a['beside'][2]:.0f} mm above it" if len(a["beside"]) > 2 and a["beside"][2] > 0.004 else "") if a.get("beside") else ""
    turned = f", turned about the upright axis by {a['turn_deg']} deg" if a.get("turn_deg") else ""
    if a["fits"] == FITS:
        return f"{there}, that hand would stand clear" + (f", not at the exact point but {off}" if off else "") + turned
    if off:
        return f"{there}, that hand would not stand clear at the exact point; {off} it would{turned}, but no way to it was found"
    if a.get("above_mm"):
        return f"{there}, that hand would not stand clear at the exact point: {a.get('why')}; with the thing {a['above_mm']} mm above it it would"
    if a["fits"] == NEARLY:
        return f"{there}, {a.get('why')}"
    return f"{there}, that hand would not stand clear: {a.get('why')}; turned about the upright axis by up to {180 if on('HOST2_PLACE_HAND_AT') else 90} deg it would not either"
