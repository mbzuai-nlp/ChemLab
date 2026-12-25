"""A press step's facts: where each named panel key is now, which way it faces, its face, travel and neighbours, and the press tools of
the scene with what press() does with a held one.

Moved here from rua/isaac/step_facts.py (skill packs); the wording of every line is unchanged.  Called through
rua.skills.step_facts(name, sess, ctx, args) by rua.isaac.step_facts.step_facts; None = no facts for this step.
"""

from __future__ import annotations

import os

import numpy as np

from rua.isaac.step_facts import _frames
from rua.skills import _terms as TM

PRESS_TOOL_RULE = TM.terms()["press_tool_rule"]      # 12-19 (park): the default body's words (rua/bodies/<body>/terms.py)


def press_key_lines(iid, key, body=None) -> list:
    """A panel key's face, travel and nearest other key (the panel's articulated model: gestures._press_targets) and the closed
    fingertips' face.  Product geometry only (no scene read).  One source for the single-step facts (_press below) and the
    whole-task facts (robot_harness.executors.rua._press_facts), which said this first (12-09 WT-2).  body: whose words the last
    line uses (rua/skills/_terms.py; default rua.bodies.DEFAULT)."""
    from matterix_tasks.chemlab_embodied import gestures as G

    lines = []
    T = G._press_targets(iid) if iid else {}
    t = T.get(key) if isinstance(T, dict) else None
    if t is not None and t.get("lo") is not None:
        (iu, iv), ((u0, u1), (v0, v1)) = G._footprint_rect(t)
        cu, cv = (u0 + u1) / 2, (v0 + v1) / 2
        near = None
        for k2, o in T.items():
            if k2 == key or k2.startswith("_") or o.get("lo") is None:
                continue
            r2 = G._footprint_rect(o)
            if r2 is None or r2[0] != [iu, iv]:
                continue
            (a0, a1), (b0, b1) = r2[1]
            d = float(np.hypot((a0 + a1) / 2 - cu, (b0 + b1) / 2 - cv))
            gap = max(max(a0 - u1, u0 - a1), max(b0 - v1, v0 - b1))
            if near is None or d < near[1]:
                near = (k2, d, gap)
        tr = t.get("travel")
        lines.append("Key %s of %s: face %.1f x %.1f mm%s%s." % (
            key, iid, 1e3 * (u1 - u0), 1e3 * (v1 - v0), "" if tr is None else ", travel %.1f mm" % (1e3 * float(tr)),
            "" if near is None else "; nearest other key %s: centres %.1f mm apart, edge gap %.1f mm" % (near[0], 1e3 * near[1], 1e3 * near[2])))
    tb = G.TIP_BLOCK_M
    lines.append(TM.terms(body)["tip_face_line"] % (1e3 * tb[0], 1e3 * tb[1]))
    return lines


KEYS_LISTED = 3                       # so many of the panel's nearest other keys are listed with their places


def key_place_lines(sess, iid, keys) -> list:
    """12-22: each named key as it is in the scene now: the centre of its face and the way it faces, in the action frame (one
    source with the keys painted into the camera pictures: rua/host2/vision/names.key_faces = the panel map the press rule reads, at the
    instrument's present pose), its size, how it moves, and the nearest other keys with their places.  Facts, never a method."""
    from rua.host2.vision import names as N

    F = N.key_faces(sess, iid)
    lines = []
    for k in keys:
        f = F.get(k)
        if f is None:
            lines.append(f"Key {k} of {iid}: its place on the panel is not known in this scene.")
            continue
        _w, c, _d, n = _frames(sess, f["c"], f["n"])
        into = [round(0.0 - x, 3) for x in n]
        mv = ("a touch key: it does not move" if f.get("kind") == "zone" else
              "it moves %.1f mm into the panel" % (1e3 * float(f["travel"])) if f.get("travel") else "it moves into the panel")
        from rua.skills import _cold as CR                                                    # HOST2_COLD_READ: which way the two numbers lie
        ax = [f" along {'xyz'[int(np.argmax(np.abs(_frames(sess, f['c'], f[q])[3])))]}" if CR.on() and f.get(q) is not None else "" for q in ("u", "v")]
        lines.append(f"Key {k} of {iid}: the centre of its face is at {c}. A push into it goes along {into}; the face looks the opposite way. Its face "
                     f"is {2e3 * f['hu']:.1f}{' mm' + ax[0] if ax[0] else ''} x {2e3 * f['hv']:.1f} mm{ax[1]}; {mv}.")
        near = sorted((float(np.linalg.norm(o["c"] - f["c"])), q) for q, o in F.items() if q != k)[:KEYS_LISTED]
        if near:
            lines.append("The nearest other keys of that panel (pressing one of them too fails the step): "
                         + "; ".join(f"{q} at {_frames(sess, F[q]['c'])[1]} ({1e3 * d:.0f} mm away)" for d, q in near) + ".")
    return lines


def _press(sess, g, iid) -> list:
    """12-17 (manual an earlier check): a press step's facts in a single-step episode (it had none: the key's size, travel and neighbour and what
    press() does with a held press tool were told in a whole-task run only).  Facts, never a method.  12-22: where the key is and which
    way it faces (key_place_lines); the rocker rule's fingertip face only for a rocker key, the press-tool rule only when the scene has one."""
    keys = [k for k in (g.get("keys") or [g.get("key")]) if k]
    body = TM.body_of(sess)
    lines = []
    try:
        lines += key_place_lines(sess, iid, keys)
    except Exception as exc:  # noqa: BLE001 - then the product geometry as before
        lines.append(f"(where the key is now could not be read: {type(exc).__name__}: {str(exc)[:120]})")
        for k in keys:
            lines += press_key_lines(iid, k, body)[:-1]
    try:
        from matterix_tasks.chemlab_embodied import gestures as G

        T = G._press_targets(iid) if iid else {}
        if any((T.get(k) or {}).get("kind") == "rocker" for k in keys):
            lines.append(press_key_lines(iid, keys[0], body)[-1])
    except Exception:  # noqa: BLE001
        pass
    tools = sess._press_tools()
    for cid, name, e in tools:
        p, _q = sess.inner.pose(name)
        pw, pb = _frames(sess, [float(x) for x in p])
        sz = e.get("size_m") or []
        lines.append("Object of class press_tool: %s (%s%s%s); its body centre now: world %s, action frame %s." % (
            cid, e.get("name_en") or e.get("name") or "press tool",
            "" if len(sz) < 3 else ", %.0f mm long, %.2f mm across" % (1e3 * max(sz), 1e3 * min(sz)),
            "" if not e.get("press_tip_r_m") else ", tip radius %.2f mm" % (1e3 * float(e["press_tip_r_m"])), pw, pb))
    if tools:
        lines.append(TM.terms(body)["press_tool_rule"])
    return lines


def step_facts(sess, ctx, args):
    # 12-17 (single-step episodes)
    if not sess.step.get("gesture"):
        return None
    lines = _press(sess, sess.step["gesture"], sess.step.get("instrument"))
    return lines


def short_facts(sess, ctx, args):
    """12-22: the same step's facts as the model of a two-handed body reads them (rua/skills/_facts.py)."""
    from rua.skills import _facts as AF
    return AF.press(sess, ctx, args)


# ---------------------------------------------------------------- 12-22: which piece of the panel was met
def part_now(sess):
    """Something to report after a call of a press step (rua/host2/session.py act), else None."""
    return 0.0 if (sess.step or {}).get("verb_class") == "press" and (sess.step or {}).get("gesture") else None


def met(F, keys, p) -> str:
    """What of a panel (F = names.key_faces) lies at point p: a key, or the case and how far the asked key's centre is from there."""
    p, name = np.asarray(p, float), None
    for k, f in F.items():
        q = p - f["c"]
        if abs(float(q @ f["u"])) <= f["hu"] + 0.002 and abs(float(q @ f["v"])) <= f["hv"] + 0.002 and abs(float(q @ f["n"])) <= 0.012:
            name = k
            break
    ask = min((k for k in keys if k in F), key=lambda k: float(np.linalg.norm(p - F[k]["c"])), default=None)
    if name is not None:
        return f"its key {name}" + (", the asked one" if name in keys else ", not an asked one")
    return "its case" + ("" if ask is None else f", {1e3 * float(np.linalg.norm(p - F[ask]['c'])):.0f} mm from the centre of {ask}")


def after_call(sess, _v0, out) -> dict:
    """For the feedback line: which key, or how far beside it, the thing that ended the motion was met."""
    from rua.host2.vision import names as N

    iid, g = sess.step.get("instrument"), sess.step["gesture"]
    t = out.get("touched") or {}
    at, what = (out.get("contact_at"), out.get("contact_with")) if out.get("contact_at") is not None else (t.get("at"), t.get("object"))
    if at is None or str(what or "").split("/")[0] != str(iid):
        return {}
    p, F, keys = np.asarray(sess.ad.from_action(sess.bs, at), float) - np.asarray(sess._o0(), float), N.key_faces(sess, iid), [k for k in (g.get("keys") or [g.get("key")]) if k]
    who = met(F, keys, p)
    back = float(out.get("travel_m") or 0.0) if os.environ.get("HOST2_TRUE_WORDS", "0") == "1" and out.get("retracted") else None
    return {"contact_part": who + end_text(F, keys, who, _ends(sess, t.get("link") or out.get("contact_link")), back)}


def _ends(sess, link) -> list:
    """The ends of the fingers (env frame): of the one that touched when the link names it, else of all."""
    ad, o0 = sess.ad, np.asarray(sess._o0(), float)
    try:
        E = {(h, f): np.asarray(ad.fingertip_w(sess.bs, h, f), float) - o0 for h in ad.hands(sess.bs) for f in sess.spec.fingertips}
    except Exception:  # noqa: BLE001 - a body without finger ends: the line without them
        return []
    return [e for (_h, f), e in E.items() if f in str(link or "")] or list(E.values())


def end_text(F, keys, who, ends, back=None) -> str:
    """For a touch key (it does not move, so nothing else shows whether it was pressed): how far the END of the finger is from its face - a finger's side lying on it
    touches it too (an earlier check: "touched .. the asked one", then done(), and the key was not pressed).
    back (HOST2_TRUE_WORDS): how far (m) the press went before it drew back to where it began; the ends are read after that way back, so 71 of 71 keys of run3 that WERE
    pressed were told "29.9 mm in front of its face".  With it: how near the end came."""
    k = next((k for k in keys if k in F and who == f"its key {k}, the asked one"), None)
    if k is None or F[k].get("kind") != "zone" or not ends:
        return ""
    f = F[k]
    q = min((np.asarray(e, float) - f["c"] for e in ends), key=lambda d: float(np.linalg.norm(d)))
    off, beside = 1e3 * float(q @ f["n"]), 1e3 * max(0.0, abs(float(q @ f["u"])) - f["hu"], abs(float(q @ f["v"])) - f["hv"])
    if back is not None:
        off -= 1e3 * back
        return f" (the finger's end came to {max(0.0, off):.1f} mm from its face" + (f", {beside:.0f} mm beside it" if beside >= 1.0 else "") + ", and has drawn back since)"
    return f" (the finger's end is {abs(off):.1f} mm {'in front of' if off >= 0.0 else 'behind'} its face" + (f", {beside:.0f} mm beside it" if beside >= 1.0 else "") + ")"
