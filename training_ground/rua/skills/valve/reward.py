"""valve (and regulator): how far the wheel has turned in the asked sense over the turn the judge asks (a valve to be closed: over what is left to its closed stop), and before it turns what has been reached
: the nearest hand's way to it (0 .. 0.22), contact with it (0.05), the turning moment the hands' contacts put on it in the asked sense
over what its friction takes (0 .. 0.13; the other sense is worth nothing); then its own turn (0.40 .. 0.90 of phi, kept when the hand leaves, + 0 .. 0.05
for the three above while it is not there yet)."""
from __future__ import annotations

import numpy as np

from rua.skills import _reward as RW

WAY, TOUCH, MOMENT = 0.22, 0.05, 0.13
HANDS = WAY + TOUCH + MOMENT
TO, AFTER, FIRST = 0.90, 0.05, 0.01                  # FIRST: share of the asked turn after which it has turned (0.7 deg)
FREE_NM = 0.05                                       # a part whose friction is less, or not known: this moment is all it takes


def axis_of(inner, art, joint, ctx):
    """(a point on the wheel's axis, unit axis (its value grows right-handed about it), friction N m), env frame; None when the scene does not say."""
    m = ctx["mem"]
    c, R, _h = RW.link_box(inner, art, joint, ctx)
    if "turn_axis" not in m:
        try:
            from pxr import Usd, UsdPhysics

            root = inner.env.sim.stage.GetPrimAtPath(str(art.cfg.prim_path).replace("env_.*", f"env_{int(getattr(inner, 'env_index', 0))}"))
            j = next(p for p in Usd.PrimRange(root) if p.IsA(UsdPhysics.RevoluteJoint) and p.GetName() == joint)
            j = UsdPhysics.RevoluteJoint(j)
            q = j.GetLocalRot1Attr().Get()
            e = {"X": 0, "Y": 1, "Z": 2}[str(j.GetAxisAttr().Get())]
            m["turn_axis"] = RW.quat_mat([*(float(v) for v in q.GetImaginary()), float(q.GetReal())])[:, e]
            i = list(art.joint_names).index(joint)
            f = next((getattr(art.data, n) for n in ("joint_friction_coeff", "joint_friction") if getattr(art.data, n, None) is not None), None)
            m["turn_friction"] = 0.0 if f is None else float((f.torch if hasattr(f, "torch") else f)[0, i])
        except Exception:  # noqa: BLE001 - contact alone then stands for the moment
            m["turn_axis"] = None
    return None if m["turn_axis"] is None else (c, R @ m["turn_axis"], m["turn_friction"])


def turned(inner, ctx, r):
    need, got = r.get("need_deg"), r.get("turned_deg")
    if not need or got is None:
        return RW.missing()
    art = inner.env.scene["valvehead_" + str(r.get("cylinder"))]
    b = RW.link_box(inner, art, r.get("joint"), ctx)
    near, d = RW.reach(ctx, "grip", lambda h: RW.box_dist(h.p, *b))
    root = str(art.cfg.prim_path).split("/env_", 1)[-1].split("/", 1)[-1]
    mine = [c for c in ctx["touches"]() if str(c.get("prim") or "").startswith(root + "/") and ctx["mem"]["turn_link"] in str(c["prim"]).split("/")]
    f, sense, share = sum(float(c.get("n") or 0.0) for c in mine), float(r.get("sense") or 1), 0.0
    ax = axis_of(inner, art, r.get("joint"), ctx) if any(c.get("f") is not None for c in mine) else None
    if ax is not None:
        c0, a, fr = ax
        mo = sum(float(np.cross(np.asarray(c["at"], float) - c0, -np.asarray(c["f"], float)) @ a) for c in mine if c.get("f") is not None and c.get("at") is not None)
        share = RW.clip(mo * sense / max(fr, FREE_NM))
    hand = WAY * near + (TOUCH if mine else 0.0) + MOMENT * share
    frac = float(got) * sense / float(need)
    if frac > 0.0:
        p = hand + (HANDS + (TO - HANDS) * RW.clip(frac) + AFTER * hand / HANDS - hand) * min(1.0, frac / FIRST)
    else:
        p = hand * RW.clip(1.0 + frac)
    return RW.out(p, "move" if frac > FIRST else "push" if share > 0.0 else "grip" if mine else "reach", hand_m=d, touch_n=f, push=share, turned_deg=got, need_deg=need)


@RW.judged("valve")
def phi(inner, ctx, r):
    return turned(inner, ctx, r)
