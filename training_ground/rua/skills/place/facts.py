"""A place step's facts: where the item is, the target's rest point, the scene's location rule with its tolerances, the target's
instrument slot or furniture, what stands around the target, the scene's hold rule, tool facts, and the read-out.

Moved here from rua/isaac/step_facts.py (skill packs); the wording of every line is unchanged.  Called through
rua.skills.step_facts(name, sess, ctx, args) by rua.isaac.step_facts.step_facts; None = no facts for this step.
"""

from __future__ import annotations

from rua.isaac import checks as CH
from rua.isaac import clearance as CL
from rua.isaac.step_facts import _boat_lines, _enclosure, _frames, _place_parts, _tongs_lines
from rua.skills.pick.facts import _hold_facts, _item_now


def lying_clause(RP, kind, asset) -> bool:
    """12-13 (wave 2): the place rule's lying alternative is stated only for an item the scene's rule gives one (rest_pose.lying_pose:
    an item with no stable upright stand). It was stated for every item on a pad: a vial that stands upright was laid flat on the
    text's word and the scene called it TOPPLED (l4_freeze_dry_1, round 1213_1814)."""
    try:
        return bool(RP.FLAG and kind == "pad" and asset and RP.lying_pose(asset) is not None)
    except Exception:  # noqa: BLE001
        return False


def place_tolerance(kind: str, radius_m: float, item_rot: bool = False, seat_tol_m=None) -> float:
    """executor.where()'s horizontal tolerance for a place target (Matterix chemlab_embodied/executor.py where(): pads
    max(0.01, 0.075 - r), storage 0.05, every other kind 0.04; a target with a rest orientation and a seat tolerance: 2 x that)."""
    tol = max(0.01, 0.075 - float(radius_m)) if kind == "pad" else (0.05 if kind == "storage" else 0.04)
    if item_rot and seat_tol_m:
        tol = float(seat_tol_m) * 2.0
    return tol


def seat_of(inner, n, t) -> dict | None:
    """The instrument's own seat (a hole, a port, a clamp, a joint) at target t for item n: how near the item has to be once the hand lets go for the seat to take hold of it, {"across",
    "along" (metres), "deg", "at": where its base is when seated (env frame), "off": how far that is from the place's own point}; None: the lab has none there (a surface, a rack, a pad).  12-22: an Autosorb tube let go 6 mm beside its port, well inside the 40 mm the texts
    named and the reward called the place (0.78), fell 325 mm."""
    import math

    from rua.host2 import scene as SC
    rest, best = [float(c) for c in t.rest_w], None
    e = int(getattr(inner, "env_index", 0))
    o = [float(c) for c in inner.env.scene.env_origins[e]]
    for sa in SC.semantics_of(inner.env, "SlotAttach"):
        if n not in list(sa.object_names):
            continue
        spec = sa.cfg.objects[n]
        for k, name in enumerate(sa.slot_names):
            if not sa._holds[k] or (spec.get("fits") is not None and name not in spec["fits"]):
                continue
            p, q = ([float(c) for c in v[e]] for v in sa.slot_pose_w(k))
            u = rest_axis_of(q)
            h = float(sa._anchor_offset(k, spec)) - float(spec.get("base_offset_m", 0.0))                       # the item's base from the slot's point, along the slot
            b = [p[i] - o[i] + u[i] * h for i in range(3)]
            d = math.dist(b, rest)
            if d < 0.03 and (best is None or d < best[0]):
                best = (d, [float(c) for c in sa._seat_tol[k]], b)
    if best is None:
        return None
    a, l, c = best[1]
    return {"across": a, "along": l, "deg": math.degrees(math.acos(max(-1.0, min(1.0, c)))), "at": best[2], "off": best[0]}


def rest_axis_of(q) -> list:
    """The z axis of a pose's orientation (xyzw)."""
    x, y, z, w = (float(c) for c in q)
    return [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)]


def rest_axis(t) -> list | None:
    """Which way the item's axis (base to top) points at a place with an orientation of its own (Target.item_rot_w, xyzw); None: a place without one, there it stands upright."""
    q = getattr(t, "item_rot_w", None)
    return None if q is None else rest_axis_of(q)


def lies_at(t) -> bool:
    """Does the item lie or slant at this place?  12-22: every place with an orientation of its own was told as "it does not stand upright there"; tube racks, an instrument's
    tube holders and the NMR rack have one and it is upright ([0, 0, 1]).  8 of the 9 places with that text failed (the tube carried 33 .. 71 deg askew, let go, fell); the
    same tube with the ordinary text was done in 3 turns.  0.98: the scene's own bound for "does not stand" (executor.py)."""
    a = rest_axis(t)
    return a is not None and a[2] < 0.98


def place_query_text(to: dict) -> str:
    """The truth query that names a place target: 'place:<instrument>:<slot>' for a slot inside an instrument, else
    'place:<place>[:<position>]' (12-13: an instrument slot printed 'place:None').  Pure."""
    to = to or {}
    if to.get("instrument"):
        return "place:%s:%s" % (to["instrument"], to.get("slot"))
    return "place:%s%s" % (to.get("place"), (":" + str(to["position"])) if to.get("position") is not None else "")


def _place(sess, cid, to) -> list:
    inner = sess.inner
    n = CH.scene_name(inner, cid)
    lines = [_item_now(sess, n, cid)]
    from matterix_tasks.chemlab_embodied import crosswalk as X

    sp = X.asset_spec(inner.scene.assets[n]) if n in inner.scene.assets else {"radius_m": 0.03, "base_offset_m": 0.0}
    t = None
    try:
        t = inner.scene.target(dict(to or {}), cid) if to else None
    except Exception:  # noqa: BLE001
        t = None
    if t is None:
        lines.append(f"The target {to} has no rest point in this scene.")
    else:
        rw, rb = _frames(sess, [float(c) for c in t.rest_w])
        item_rot = getattr(t, "item_rot_w", None) is not None
        tol = place_tolerance(t.kind, float(sp.get("radius_m") or 0.03), item_rot, (getattr(t, "grasp", None) or {}).get("seat_tol_m"))
        from rua.host2 import true_seat as _TS                          # (HOST2_TRUE_SEATS=1 only): a seat's own numbers, the judge's
        tol, high, lean = _TS.tighten(inner, n, t, tol, 0.025, 15.0, to, getattr(getattr(sess, "tongs", None), "TX", None))
        qtxt = place_query_text(to)
        lines.append(f"Target {t.key} (a {t.kind} place): {cid}'s base centre rests there at world {rw}, action frame {rb} "
                     f"(scene_graph(['{qtxt}']) gives the same point, measured again). {cid}'s body origin is "
                     f"{float(sp.get('base_offset_m') or 0.0) * 1e3:.0f} mm above its base.")
        rule = (f"{cid} counts as at that place (the scene's location rule, executor.where) when it is out of the hand, the horizontal "
                f"distance of its body origin from that point is under {tol * 1e3:.0f} mm, the height of its base (body origin z minus "
                f"{float(sp.get('base_offset_m') or 0.0) * 1e3:.0f} mm) is within {1e3 * high:.0f} mm of the point's, and ")
        if lies_at(t):
            rule += "its orientation is within 15 deg of the orientation it rests with at this place (it does not stand upright there)."
        elif item_rot:
            rule += "it is tilted less than 15 deg from upright."
        else:
            rule += f"it is tilted less than {lean:.0f} deg from upright"
            try:
                from matterix_tasks.chemlab_embodied import rest_pose as RP

                if lying_clause(RP, t.kind, inner.scene.assets.get(n)):
                    rule += (" (or, on a pad, lies within 15 deg of one of its catalogue's stable lying rest poses, measured at its "
                             "support point)")
            except Exception:  # noqa: BLE001
                pass
            rule += "."
        lines.append(rule + " Among several places that fit, the nearest counts.")
        try:                                                            # (HOST2_XRD_STAGE=1 only): the MiniFlex stage's clip, the judge's own words
            from rua.host2 import xrd_stage as _XG

            lines += _XG.rule_lines(cid, to)
        except Exception:  # noqa: BLE001
            pass
        if "clamp" in str(to.get("place", "")):
            lines.append("This place is a clamp: a container the clamp holds is at the clamp's place by the clamp's own record.")
    if isinstance(to, dict) and to.get("instrument"):                   # 12-13 (S5): the target is a slot inside an instrument
        try:
            lines += _enclosure(sess, to["instrument"], to.get("slot"), cid, rest=False)
        except Exception:  # noqa: BLE001
            pass
    elif isinstance(to, dict) and to.get("place"):
        lines += _place_parts(sess, to["place"])
    if t is not None and getattr(t, "rest_w", None) is not None:        # 12-13 (wave 2): what stands over / beside the target point
        lines += CL.safe(CL.point_lines, sess, f"the place {t.key} (for {cid} standing there)", t.rest_w,
                         CL.outer_radius(sp), float(sp.get("height_m") or 0.0), (n, f"{n}_cap"), cid)
    lines += _hold_facts(sess, n, cid)
    lines.append(f"Read-out: after 'done', {cid} is out of the hand and at {to} by the rule above.")
    return lines


def step_facts(sess, ctx, args):
    # 12-12 (EF-3a)
    if not ctx.get("container"):
        return None
    lines = _place(sess, ctx["container"], (ctx.get("plan") or {}).get("to")) + _boat_lines(sess) + _tongs_lines(sess)
    return lines


def short_facts(sess, ctx, args):
    """12-22: the same step's facts as the model of a two-handed body reads them (rua/skills/_facts.py)."""
    from rua.skills import _facts as AF
    return AF.place(sess, ctx, args)
