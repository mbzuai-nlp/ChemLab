"""(in the pour, with this vessel's own numbers, not in every manual): HOST2_TWO_POINTS=1 (default 0): a pour whose vessel is in a hand by two finger ends only.

The body says what its shape is and what was counted (bodies/<body>/two_points.py; a body without it: nothing is said); here stand the weight and the lever of the vessel as the lab has them now: the empty body
and what is in it, the middle of mass along the vessel's own axis from the grip point.  Facts; no advice, no judge."""
from __future__ import annotations

import importlib
import os

import numpy as np


def load(sess, cid, d) -> tuple | None:
    """(weight in g with what is in it, how far (mm) its middle of mass lies from the hand's grip point along its own axis, above it (+) or below); None: the lab does not say."""
    from . import _facts as F

    h, inner = F.hand_of(sess, d), sess.inner
    c = (getattr(getattr(inner, "world", None), "containers", None) or {}).get(cid)
    m = float((d.get("spec") or {}).get("mass_kg") or 0.0)
    if h is None or c is None or m <= 0.0:
        return None
    com = np.asarray(F.at(sess, _com_w(inner, d)), float)
    base, top = np.asarray(F.at(sess, d["base"]), float), np.asarray(F.at(sess, d["top"]), float)
    ax, kg = (top - base) / max(float(np.linalg.norm(top - base)), 1e-9), float(c.contents_kg())
    up = float((com - base) @ ax)                                    # above the base, along the vessel's axis
    if kg > 0.0 and _body_kg(inner, d) < m + 0.5 * kg:               # the body is the empty one: what is in it stands as a column on its bottom (the lab's own way, payload._contents_com; an earlier check counted so)
        z = _contents_z(inner, d, c, kg)
        if z is None:
            return None
        up = (m * up + kg * z) / (m + kg)
    return 1e3 * (m + kg), 1e3 * (up - float((np.asarray(F.model_xyz(sess, h), float) - base) @ ax))


def _contents_z(inner, d, c, kg) -> float | None:
    """How high above the base the middle of what is in it lies, the vessel upright (by its inner profile)."""
    from matterix_tasks.chemlab_embodied import pour_check as PC

    pr, v = PC.profile(inner.scene.assets[d["n"]]), 0.0
    try:
        v = float(c.liquid_volume_m3())
    except Exception:  # noqa: BLE001 - a solid
        pass
    left, s = v if v > 0.0 else kg / 1000.0, 0.0
    if pr is None:
        return None
    all_ = left
    for (z, dz), rr in zip(pr["z"], pr["r"]):
        q = min(left, float(np.pi) * rr * rr * dz)
        s, left = s + q * z, left - q
        if left <= 0.0:
            break
    return s / max(all_ - left, 1e-12)


def _data(inner, d, what):
    p = getattr(inner.scene[d["n"]].data, what)
    p = p.torch if hasattr(p, "torch") else p
    return np.asarray(p.detach().cpu().numpy() if hasattr(p, "detach") else p, float)


def _body_kg(inner, d) -> float:
    return float(_data(inner, d, "body_mass").reshape(-1)[0])


def _com_w(inner, d):
    """The body's middle of mass as the simulator has it (env frame)."""
    from rua.isaac import observe as OB

    return _data(inner, d, "body_com_pos_w").reshape(-1, 3)[0] - np.asarray(OB.env_origin(inner), float)


def line(sess, cid, d) -> str | None:
    from . import _facts as F
    from . import _terms as TM

    try:
        B = importlib.import_module(f"rua.bodies.{TM.body_of(sess)}.two_points")
    except ImportError:
        return None
    if os.environ.get("HOST2_POUR_TWO_ENDS", "0") == "1":              # a line says the weight about that line itself: never two numbers for one thing
        return None
    h = F.hand_of(sess, d) if B.on() else None
    if h is None or not (s := B.words(((sess.ad.observe(sess.bs).get("hands") or {}).get(h) or {}).get("shape"))):
        return None
    got = load(sess, cid, d)
    return f"The hold on {cid}: {s}" + ("" if got is None else f" {cid} now: {got[0]:.0f} g with what is in it, the middle of its mass {abs(got[1]):.0f} mm {'above' if got[1] > 0 else 'below'} the hold.")
