"""HOST2_IN_MOUTH=1 (default 0): what stands IN the mouth of a vessel is named where the text tells the free space above it and its rim.

Acetanilide k 121, 123: a pipette into a flask in the Mya with its reflux tube on: "Above it: more than 600 mm".  The look upward is one line from the middle of the mouth and a ring of lines 60 mm out: the tube
is open, the line goes up through its bore, the ring passes outside of it.  The tube's top is 88 mm over that mouth; the tool, led to the flask's own rim, met it.  So for every open piece that stands in a mouth
(a tube, a funnel); a closed one (a stopper) is met by the line and was named before.  A fact from the poses and sizes the scene has, no advice; no judge, no move."""
from __future__ import annotations

import os

import numpy as np

OVER_M = 0.010                                       # a piece that ends less than this over the rim is no obstacle to name


def on() -> bool:
    return os.environ.get("HOST2_IN_MOUTH", "0") == "1"


def pieces(sess, n) -> list:
    """[(name, its top's middle (env frame), its widest radius (m))] of what stands in the mouth of the upright scene item n: its lower end inside the opening and under the rim, its top over it."""
    from matterix_tasks.chemlab_embodied import crosswalk as X

    from rua.isaac import observe as OB

    inner, out = sess.inner, []
    assets = inner.scene.assets

    def ends(m):
        p, q = inner.pose(m)
        sp, ax = X.asset_spec(assets[m]) or {}, np.asarray(OB.qmat([float(c) for c in q]))[:, 2]
        p, b, h = np.array([float(c) for c in p]), float(sp.get("base_offset_m") or 0.0), float(sp.get("height_m") or 0.0)
        return p - ax * b, p + ax * (h - b), sp, ax
    if n not in assets:
        return []
    lo, hi, sp, ax = ends(n)
    r = float(sp.get("opening_radius_m") or sp.get("body_radius_m") or sp.get("radius_m") or 0.0)
    if ax[2] < 0.9 or r <= 0.0:
        return []
    for m in dict.fromkeys((getattr(inner.scene, "containers", None) or {}).values()):
        if m == n or m not in assets:
            continue
        try:
            a, z, s, u = ends(m)
        except Exception:  # noqa: BLE001 - a piece without a pose of its own
            continue
        if abs(u[2]) > 0.7 and not inner.held(m) and lo[2] - 0.005 < a[2] < hi[2] + 0.002 and z[2] > hi[2] + OVER_M and np.hypot(*(a[:2] - hi[:2])) < r:
            out.append((m, z, max(float(s.get("radius_m") or 0.0), float(s.get("max_extent_m") or 0.0))))
    return sorted(out, key=lambda v: -float(v[1][2]))


def bore(sess, m) -> float | None:
    """How wide the piece m is open inside, at its narrowest (m), measured by level lines from its middle against its own body; None: closed somewhere, or nothing is known."""
    from matterix_tasks.chemlab_embodied import crosswalk as X

    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB

    try:
        inner = sess.inner
        p, q = inner.pose(m)
        R, sp, o = np.asarray(OB.qmat([float(c) for c in q])), X.asset_spec(inner.scene.assets[m]) or {}, np.asarray(OB.env_origin(inner), float)
        b, h, out = float(sp.get("base_offset_m") or 0.0), float(sp.get("height_m") or 0.0), []
        foot = np.array([float(c) for c in p]) - R[:, 2] * b
        for z in (0.010, 0.25 * h, 0.5 * h, 0.75 * h, h - 0.005):
            row = []
            for k in range(8):
                a = np.pi * k / 4.0
                got = [t for t in CL._rays(foot + R[:, 2] * z + o, R[:, 0] * np.cos(a) + R[:, 1] * np.sin(a), 0.06) if m in str(t[1])]
                row.append(min(float(t[0]) for t in got) if got else None)
            if all(v is not None for v in row):
                out.append(min(row[k] + row[k + 4] for k in range(4)))
        return min(out) if out and min(out) > 0.001 else None
    except Exception:  # noqa: BLE001 - a fact, never the end of a verb's opening
        return None


def _open(sess, m) -> str:
    w = bore(sess, m)
    return "" if w is None else f", open inside {1e3 * w:.0f} mm across at its narrowest"


def _cid(sess, m) -> str:
    return next((c for c, x in (getattr(sess.inner.scene, "containers", None) or {}).items() if x == m), m)


def above(sess, skip, free, up, top_w=None) -> str | None:
    """The words behind "Above it: " in place of `free`; None: as they were.  skip: the scene names of the thing itself first; up: what the line upward met (mm, body) or None;
    top_w: the vessel's top where the room is asked for (standing at a place it is not at yet); None: where it is."""
    from . import _facts as F

    if not on() or not skip:
        return None
    got = pieces(sess, skip[0])
    if not got:
        return None
    m, z, wide = got[0]
    if up is not None and m in str(up[1]):
        return None
    now = np.asarray(F.item(sess, _cid(sess, skip[0]))["top"], float)
    there = now if top_w is None else np.asarray(top_w, float)
    top, rim = F.at(sess, np.asarray(z, float) + (there - now))[2], F.at(sess, there)[2]                  # the piece goes with the vessel
    return f"{_cid(sess, m)}, which stands in its mouth, up to z {top:.3f} ({1e3 * (top - rim):.0f} mm over the mouth{f', {2e3 * wide:.0f} mm across at its widest' if wide else ''}{_open(sess, m)}); up through that one's middle {free}"


def tool(sess, obj, long_m) -> str:
    """Behind the rim of the vessel a tool's end goes into."""
    from . import _facts as F

    if not on() or obj is None:
        return ""
    got = pieces(sess, obj)
    if not got:
        return ""
    top = F.at(sess, got[0][1])[2]
    return f" {_cid(sess, got[0][0])} stands in that opening, up to z {top:.3f}{_open(sess, got[0][0])}" + (f": an upright tool's end is over it while the held place is above z {top + long_m:.3f}." if long_m > 0.05 else ".")
