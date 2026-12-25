"""HOST2_LET_GO_ROOM=1 (default 0): the [target] line of a held thing's place says how far the hand that holds it can open there before a finger meets something.

Why.  A 2 mL vial into the GC sampler's pocket: 34 tries of run3 and run4 (to 20:20), 5 done; 25 of them let it go at the pocket with hand(.., 'open') (177 mm between thumb and fingers), in a gap of 36 mm to the
sampler's hub and 56 mm to its tower: index and middle stopped on the GC in 18, the vial lay beside the pocket or on the floor.  A vial let go over the same pocket without a hand stood 170 of 170.
Of all places of these runs 161 of 550 openings with that shape met something; no text says so before.  By hand, opened to 23 mm in the hand's own shape, 8 of 11 stood.
The body answers with its own look (rua/bodies/<body>/let_go.py: the hand's links against the room, no arm); held against those recorded openings it said right 21 of 22 times whether a finger
meets the GC.  Said only where the hand cannot open all the way; a fact, nothing about what to do."""
from __future__ import annotations

import importlib
import math
import os

ENV = "HOST2_LET_GO_ROOM"
OPEN_MM = 177                             # how far apart thumb and fingers are in the shape open: the first body's; another body says its own (let_go.OPEN_MM)
FLAT_MM = 30.0                            # a place that takes the thing further off than this is a flat one (a pad 47 to 69 mm; a rack 20, a pocket less): there it does not matter what a finger touches. run4, first
                                          # openings over a pad: a finger stopped on something 114 of 118 done, on nothing 394 of 433; and the rehearsal of next_g4 told it for a pad 3 times, twice passed over, 3 of 3 stood
SAME_M, SAME_DEG = 0.003, 3.0             # the hand's place told by less than this different: the same answer


def on() -> bool:
    return os.environ.get(ENV, "0") in ("1", "2")


def held_too() -> bool:
    """value 2: also the thing in the hand itself, where a digit is INSIDE it (a crucible held by its wall, the thumb in it: let go with the shape open, 177 mm, that thumb threw it over
    in 6 of 8 such openings of run3 and run4; held from outside 3 of 118).  About the hand and what it holds now, wherever it stands; nothing about a place."""
    return os.environ.get(ENV, "0") == "2"


def touch() -> bool:
    """(HOST2_LET_GO_TOUCH, default 0; needs HOST2_LET_GO_ROOM): the hand is at the place and has no room there to open so far that it is off the thing, or touches something as it is: told
    from which opening on it is off the thing, from which opening before that a finger meets something, and that the shape open meets something.  Before, nothing was told there ("not clear" at every opening): in the Ignite's clips the thumb stands at the
    instrument's wall and the index finger's root at the syringe beside them; the policy opened with the shape open 10 of 10 times, which struck instrument, syringe and tubes: 1 done."""
    return os.environ.get("HOST2_LET_GO_TOUCH", "0") in ("1", "2")


def own_line() -> bool:
    """HOST2_LET_GO_TOUCH=2: where the thing is at its place now, what an opening hand meets there is a line of its own, "[opening] ..", in the words of the calls, and no more the end of
    the [target] line.  an earlier check, an earlier version 04:34 to 04:53: the Ignite's clips, tube 0.7 to 2.6 mm beside the clip's axis, 5 of 5 then opened with 'open' although the end of a line of 900 letters said that the
    index finger meets the syringe there: 0 of 5 done."""
    return os.environ.get("HOST2_LET_GO_TOUCH", "0") == "2"


def loose() -> bool:
    """(HOST2_LET_GO_LOOSE, default 0; needs HOST2_LET_GO_ROOM): over a flat place, where nothing is said today (FLAT_MM), the same words where what an opening finger meets is another
    CONTAINER that stands loose beside it: that one goes over or off its place (KNOCKED).  Acetanilide k 48 (hood_pad:P3, pads 100 mm apart): the bottle stood within 1 mm of its place each time; run6's try and
    my three (slot 61) that opened with 'open' knocked a neighbour over, opened to 96 and 111 mm in the hand's own shape it stood still.  Only containers are looked at: a pad, a hot plate, a wall that a
    finger touches does no harm there (FLAT_MM's count)."""
    return on() and os.environ.get("HOST2_LET_GO_LOOSE", "0") == "1"


def containers(sess, but) -> list:
    """The names of the lab's loose containers and their caps, without the thing itself: those whose move is a knock (rua/isaac/checks.py: inner.handled)."""
    inner = sess.inner
    ids = [inner.scene.cid_of.get(n, n) for n in list(getattr(inner, "handled", []) or [])]
    return [m for n in ids if n != but for m in (n, f"{n}_cap")]


def body(sess):
    from rua.skills import _terms as TM
    try:
        return importlib.import_module(f"rua.bodies.{TM.body_of(sess)}.let_go")
    except Exception:  # noqa: BLE001 - a body without one: no such words
        return None


def add(sess, d) -> None:
    """d["place"]["opens"] = {"shape", "mm", "say" (the opening in the words of the calls), "all": all the way?, "open": the shape open too?, "met"} for a held thing whose hand's own place is told, or
    that is at its place now."""
    from rua.bodies._twohand import worldcontact as WC
    from rua.host2 import hand_words as HW
    from rua.skills import _facts as F

    p, h = d.get("place"), d.get("hand")
    if held_too() and h and d.get("held", True):
        _wall(sess, d)
    if not (on() and p and h and (d.get("held", True) or touch() and not d.get("by_cap"))) or p.get("hand_stop"):      # (12-25: the lab's held() says no while something else touches the thing too: a clip)
        return
    tol = p.get("tol_mm") or [10.0, 10.0]
    from rua.skills import _hang_reach as HR
    if HR.after() and (p.get("reach") or {}).get("what") == "clip":           # HOST2_CLIP_AFTER: told with the lab's 40 mm the clip passed for a flat pad: nothing said, opened to 97 mm (thumb and
        tol = [min(tol[0], p["reach"]["side"]), tol[1]]                       # index on the instrument), the tube struck: 1 of 10 of run6
    flat = tol[0] > FLAT_MM
    if flat and not loose():
        return
    there = p["side_mm"] <= tol[0] and abs(p["up_mm"]) <= tol[1]
    if not p.get("hand_at") and not there:
        return
    v, B, C = sess.ad.observe(sess.bs)["hands"][h] or {}, body(sess), F.closing(sess)
    shape, wide = v.get("shape"), v.get("opening_m")
    if B is None or C is None or not wide or shape in (None, "open"):
        return
    xyz = [float(c) for c in (p["hand_at"] if p.get("hand_at") else F.model_xyz(sess, h))]
    R = HW.rot_ypr(*p["hand_ypr"]) if p.get("hand_ypr") else HW.rot(v["quat_xyzw"])
    m, q = sess.reward_mem.get("let_go"), HW.quat(R)
    near = touch() and there and not p.get("hand_at") and not flat
    if m and m["k"] == (h, shape, flat, near) and math.dist(m["xyz"], xyz) <= SAME_M and abs(sum(a * b for a, b in zip(m["q"], q))) >= math.cos(math.radians(0.5 * SAME_DEG)):
        r = m["r"]
    else:
        pts = F.shape_points(sess)
        g = [a - sum(R[i][j] * float(C.of_hand(pts[shape], h)[j]) for j in range(3)) for i, a in enumerate(xyz)] if pts and shape in pts else None
        r = None if g is None else B.room(sess.bs, h, g, R, shape, float(wide), (d["name"], f"{d['name']}_cap"), **({"only": containers(sess, d["name"])} if flat else {"touching": True} if near else {}))
        sess.reward_mem["let_go"] = dict(k=(h, shape, flat, near), xyz=xyz, q=q, r=r)
    if near and r and r.get("off") and not r["open"] and (r.get("touch") or r["mm"] is not None and r["mm"] < r["off"]):
        called = lambda x: WC.said(sess.bs._name(x)) if x and hasattr(sess.bs, "_name") else None      # noqa: E731
        p["opens"] = dict(off=sess.ad.open_words(shape, [1e-3 * r["off"]]), touch=called((r.get("touch") or [None])[0]), way=[sess.ad.open_words(shape, [1e-3 * r["way"][0]]), called(r["way"][1])] if r.get("way") else None, met=called(r["open_met"]) or str(p.get("name") or "").split(":")[0] or None, now=True,
                          open_mm=getattr(B, "OPEN_MM", OPEN_MM), **({"line": 1, "calls": [_call(h, shape, sess.ad, mm) for mm in (r["off"], (r.get("way") or [None])[0]) if mm is not None]} if own_line() else {}))
        return
    if not r or r["mm"] is None or (r["open"] and r["mm"] >= r["most"]):
        return
    met = r["met"] or r["open_met"]
    p["opens"] = dict(shape=shape, mm=r["mm"], all=r["mm"] >= r["most"], open=bool(r["open"]), say=sess.ad.open_words(shape, [1e-3 * r["mm"]]),
                      met=(WC.said(sess.bs._name(met)) if met and hasattr(sess.bs, "_name") else None) or str(p.get("name") or "").split(":")[0] or None, now=there and not p.get("hand_at"), open_mm=getattr(B, "OPEN_MM", OPEN_MM),
                      **({"line": 1, "calls": [_call(h, shape, sess.ad, r["mm"])]} if own_line() and there and not p.get("hand_at") else {}))


def _call(h, shape, ad, mm) -> str:
    """hand('left', 'tip', -0.12) (22 mm): the opening as the call that makes it, out of the body's own words for it."""
    t = ad.open_words(shape, [1e-3 * mm])
    v = t[t.index("(value ") + 7:].split(")")[0] if "(value " in t else None
    return f"hand('{h}', '{shape}', {v}) ({mm:g} mm)" if v is not None else t


def _wall(sess, d) -> None:
    """d["wall"] = {"digit", "say" (the widest opening at which that digit is clear of the wall; None: none), "name"} where a digit of the hand is inside the vessel it holds."""
    from rua.skills import _facts as F

    h, B, it = d["hand"], body(sess), F.item(sess, d["name"])
    v = sess.ad.observe(sess.bs)["hands"][h] or {}
    if B is None or not hasattr(B, "held_room") or not it or not it.get("r") or not v.get("opening_m") or v.get("shape") in (None, "open"):
        return
    k = (d["name"], h, v["shape"], round(1e3 * float(v["opening_m"])), round(math.degrees(math.acos(max(-1.0, min(1.0, float(it["axis"][2])))))))
    m = sess.reward_mem.get("let_go_wall")
    if not m or m["k"] != k:
        a, b = ([float(x) for x in F.at(sess, it[q])] for q in ("base", "top"))
        digit = B.finger_inside(sess.bs, h, a, [y - x for x, y in zip(a, b)], float(it["r"]), math.dist(a, b))
        m = sess.reward_mem["let_go_wall"] = dict(k=k, r=B.held_room(sess.bs, h, v["shape"], float(v["opening_m"]), (d["name"],), digit) if digit else None)
    if m["r"]:
        d["wall"] = dict(digit=m["r"]["digit"], say=None if m["r"]["mm"] is None else sess.ad.open_words(v["shape"], [1e-3 * m["r"]["mm"]]), name=d["name"], hand=h)


def wall_text(d) -> str:
    w = d.get("wall")
    if not w:
        return ""
    s = f"; the {w['hand']} hand's {w['digit']} is inside {w['name']}"
    return s + (f": opened further than {w['say']} it meets the wall from inside" if w["say"] else ": at no wider opening is it clear of the wall")


def text(d) -> str:
    """The words at the end of the [target] line.  Pure."""
    return _room_text(d) + wall_text(d)


def _room_text(d) -> str:
    o = (d.get("place") or {}).get("opens")
    if not o or not d.get("hand") or o.get("line"):
        return ""
    from rua.host2.step_session import thing                  # (by the name every other line has: hood_pad:P2, not "pad_hood_pad_P2"; next_g4 23:46, lab 1 k 295)
    what = thing(o["met"]) if o["met"] else "what stands there"
    if o.get("off"):                                              # (HOST2_LET_GO_TOUCH)
        return (f"; the {d['hand']} hand stands against {thing(o['touch'])} there" if o.get("touch") else "") + f"; from {o['off']} on it is off {d['name']}" + (
            "" if not o.get("way") else f" (at {o['way'][0]} it is 1 mm nearer to {thing(o['touch'])} than now)" if o.get("touch") and o["way"][1] == o["touch"] else
            f", but at {o['way'][0]} already one of its fingers meets {thing(o['way'][1]) if o['way'][1] else 'what stands there'}") + f"; in the shape open ({o.get('open_mm', OPEN_MM)} mm) one of its fingers meets {what}"
    where = f"where the {d['hand']} hand is now" if o.get("now") else f"with the {d['hand']} hand there"
    if o["all"]:
        return f"; {where} its fingers have room for {o['say']}, all the way; in the shape open ({o.get('open_mm', OPEN_MM)} mm) one meets {what}"
    return f"; {where} its fingers have room up to {o['say']}; opened further" + ("" if o["open"] else f", or in the shape open ({o.get('open_mm', OPEN_MM)} mm),") + f" one meets {what}"


def line(d) -> str:
    """HOST2_LET_GO_TOUCH=2: "\n[opening] ..." behind the [target] line, or ''.  Pure."""
    o = (d.get("place") or {}).get("opens") if isinstance(d, dict) else None
    if not o or not o.get("line") or not d.get("hand"):
        return ""
    from rua.host2.step_session import thing
    what, h, c = thing(o["met"]) if o["met"] else "what stands there", d["hand"], o["calls"]
    wide = f"hand('{h}', 'open') ({o.get('open_mm', OPEN_MM)} mm)"
    s = f"\n[opening] {d['name']} is at its place, the {h} hand on it"
    if o.get("off"):
        s += (f" and against {thing(o['touch'])}" if o.get("touch") else "") + f": from {c[0]} on it is off {d['name']}"
        if o.get("way"):
            s += (f"; at {c[1]} it is 1 mm nearer to {thing(o['touch'])} than now" if o.get("touch") and o["way"][1] == o["touch"] else
                  f"; at {c[1]} already one of its fingers meets {thing(o['way'][1]) if o['way'][1] else 'what stands there'}")
        return s + f"; at {wide} one of its fingers meets {what}"
    if o["all"]:
        return s + f": its fingers have room for {c[0]}, all the way; at {wide} one meets {what}"
    return s + f": its fingers have room up to {c[0]}; opened further" + ("" if o["open"] else f", or at {wide},") + f" one meets {what}"
