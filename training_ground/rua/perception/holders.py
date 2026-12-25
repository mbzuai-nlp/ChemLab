"""B4: things held in a HOLDER with known seats (tube racks, single-tube holders, ...), found the way a person does it: you do not
recognise each tube; you see the RACK, you know its grid, you count to the slot, and you look whether something sticks out of it.

Why: uncapped clear tubes drawn white in a white rack are not found by the open-vocabulary detector (12-05/06: 0/5 scene camera, 1/15
wrist, every resolution), but the rack itself is (the "tube" query boxes the whole rack).  Without this module bind_object falls back
to the static map point, which is right only while the rack stands exactly where the layout put it and says nothing about whether
the slot is occupied.

Per call (HolderLocator.observe(holder, camera, T_world_base)):
  1. HOLDER POSE.  The detector (one budgeted /detect_masks call, query = the holder's class word, CLASS_WORDS) gives masks; the mask
     nearest the holder's PRIOR (the layout pose in the static place map; a moved rack is searched within PRIOR_GATE_M of it) whose
     depth points fit is taken.  Its depth points in the holder's height band (support + 6 mm .. support + product height + 4 mm,
     so the bench under it and the tubes sticking out are excluded) are fitted with the product's KNOWN footprint (the asset's box in
     its own frame, place map `holders[*]`, built from the frozen catalog): yaw by the minimum-area rectangle of the points (for an
     elongated product; the 90 / 180 deg ambiguity resolved by the footprint's long side and then by the prior), position per axis
     as the interval of origins that keeps every point inside the footprint, clamped to the prior (a partly seen holder keeps the
     prior along the axis it does not show: `ambiguity_m`, `partial`).  Residual = share of points outside the fitted footprint;
     poor fit (> MAX_OUTSIDE) or too few points -> refused, the static map pose is used and the result says so (`pose_source`).
     The best candidate is then grown: all depth points of the height band within the fitted footprint + GROW_M are refitted (a SAM
     mask often covers only part of a rack).  Hull edges along the image border (a rack cut by the image edge) do not set the yaw.
  2. SLOT POINTS = holder pose x seat table (catalog seat positions in the holder frame).
  3. OCCUPANCY from depth, per slot: free-space carving of the column a held item would fill above the holder's top (heights
     0.3-0.9 x the catalog stick-out, radius 0.6 x the item radius): a camera ray that passes a column point and ends behind it
     (observed depth > expected + 3 mm) is FREE evidence; a ray that stops before it on a surface inside the slot's cylinder is HIT
     evidence; a ray stopped by something else is occluded (no evidence); off-image samples give none.  occupied = hits >=
     OCC_FRAC of (hits + frees) with at least MIN_EVIDENCE samples, else unknown; OR point evidence: at least PTS_FRAC of the
     expected number of depth points (projected area of the item's part above the top) inside the slot's cylinder - an OPEN tube
     seen from above lets the carving rays down its mouth, but its rim and inner wall are points in the cylinder.  For an occupied slot the depth points inside the
     cylinder give the refined x-y (circle of the catalog item radius fitted to them) and the top height (98th percentile z).
  Every number says where it came from: pose_source 'holder_fit' | 'static_map'; xy_source 'depth_blob' | 'holder_fit' |
  'static_map'; top_source 'depth_blob' | None; occupancy_source 'depth' | None; holder_source 'detector' | None.

Inputs, and ONLY these (a reviewer can check this file: json, math, pathlib, numpy; the vision's own budgeted detector call):
frames + depth + K + T_w2c of the camera dict the program passes, the detector's masks, the static place map (layout prior + product
geometry + seat tables), T_world_base from obs['base'].  Never: simulator object poses, held flags, robot link values, checker fields.
Nothing here is keyed on a task's object names or a scene's coordinates: holders, seats and words come from the place map / catalog
class.
"""
from __future__ import annotations

import math
import time

import numpy as np

CLASS_WORDS = {"tube_rack": "rack", "tube_holder": "tube holder", "ergoclip_basket": "basket"}   # catalog class -> query
DEFAULT_WORD = "rack"
THRESHOLD = 0.15
PRIOR_GATE_M = 0.25            # a holder is searched within this x-y distance of its layout pose (a bumped / moved holder)
BAND_LO_M, BAND_HI_M = 0.006, 0.004
MIN_POINTS = 60
MAX_OUTSIDE = 0.10             # refuse a fit with more than this share of points outside the footprint (+ OUT_TOL_M)
OUT_TOL_M = 0.006
PARTIAL_M = 0.015              # an axis whose origin interval is wider than this is 'partial' (prior kept along it)
BORDER_PX = 4                  # pixels this close to the image edge do not define the holder's outline
GROW_M = 0.025                 # region growing margin around the fitted footprint (locate -> grow)
ELONGATED = 1.3                # footprint long / short side above this: yaw is observable from the outline
OCC_FRAC, MIN_EVIDENCE = 0.5, 6
MIN_EXPECT_PX = 4.0            # below this many expected pixels of an item above the top the slot reads unknown
PTS_MIN, PTS_FRAC = 8, 0.25    # point evidence: >= this many depth points in the slot cylinder, and this share of the expected count
FREE_EPS_M, HIT_PAD_M = 0.003, 0.006


def _T(T):
    T = np.asarray(T, float).reshape(4, 4)
    return T


def _r(v, n=4):
    return [round(float(x), n) for x in v]


def _rot(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def backproject(depth, K, T_world2cam, rows=None, cols=None):
    """World points (N, 3) of pixels with depth > 0 (uint16 mm), pixel centres at (r + 0.5, c + 0.5); -> (points, rows, cols)."""
    d = np.asarray(depth).reshape(np.asarray(depth).shape[:2])
    if rows is None:
        rows, cols = np.nonzero(d > 0)
    z = d[rows, cols].astype(np.float64) / 1000.0
    ok = z > 0
    rows, cols, z = rows[ok], cols[ok], z[ok]
    K = np.asarray(K, float)
    cam = np.stack([(cols + 0.5 - K[0, 2]) * z / K[0, 0], (rows + 0.5 - K[1, 2]) * z / K[1, 1], z], axis=1)
    E = _T(T_world2cam)
    return (cam - E[:3, 3]) @ E[:3, :3], rows, cols


def project(K, T_world2cam, pts):
    """World points (N, 3) -> (u, v, z_cam)."""
    E = _T(T_world2cam)
    c = np.asarray(pts, float) @ E[:3, :3].T + E[:3, 3]
    z = c[:, 2]
    K = np.asarray(K, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K[0, 0] * c[:, 0] / z + K[0, 2]
        v = K[1, 1] * c[:, 1] / z + K[1, 2]
    return u, v, z


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _hull(p):
    """Indices of the convex hull of 2-D points (monotone chain)."""
    idx = np.lexsort((p[:, 1], p[:, 0]))

    def half(order):
        h = []
        for i in order:
            while len(h) >= 2 and _cross(p[h[-1]] - p[h[-2]], p[i] - p[h[-2]]) <= 0:
                h.pop()
            h.append(i)
        return h
    lo, hi = half(idx), half(idx[::-1])
    return lo[:-1] + hi[:-1]


def min_area_yaw(xy, border=None):
    """Angle (rad, in [0, pi/2)) of the minimum-area rectangle around the points (rotating calipers on the hull).  Hull edges whose
    two ends are both `border` points (pixels at the image edge: the cut of a partly seen holder, not its outline) are skipped."""
    if len(xy) > 1500:
        sel = np.random.default_rng(0).choice(len(xy), 1500, replace=False)
        xy = xy[sel]
        border = None if border is None else border[sel]
    h = _hull(xy)
    if len(h) < 3:
        return None
    best, ang = float("inf"), None
    for k in range(len(h)):
        i, j = h[k], h[(k + 1) % len(h)]
        if border is not None and border[i] and border[j]:
            continue
        e = xy[j] - xy[i]
        if np.hypot(*e) < 1e-4:
            continue
        a = math.atan2(e[1], e[0]) % (math.pi / 2)
        q = xy @ _rot(a)
        area = np.ptp(q[:, 0]) * np.ptp(q[:, 1])
        if area < best:
            best, ang = area, a
    return ang


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class HolderLocator:
    """Holders of one static place map.  `vision`: the detector Perception (its budgeted detect_masks call is used)."""

    def __init__(self, place_map, vision=None):
        self.map = place_map or {}
        self.vision = vision
        self.holders = {k: v for k, v in (self.map.get("holders") or {}).items() if v.get("asset") and v.get("seats")}
        self.slot_of = {}                                       # place -> (holder, seat)
        for h, v in self.holders.items():
            for place, seat in (v.get("slots") or {}).items():
                self.slot_of[place] = (h, seat)

    # ---- product knowledge -------------------------------------------------------------------------------------------
    def word(self, holder):
        return CLASS_WORDS.get(self.holders[holder].get("class") or "", DEFAULT_WORD)

    def items(self, holder):
        """(radius, stick-out above the holder's top: min and max over what it holds) from the catalog; generic when unknown."""
        v = self.holders[holder]
        H = float(v["height_m"])
        seat_z = min(float(s[2]) for s in v["seats"].values())
        rs, sticks, heights = [], [], []
        for it in (v.get("holds") or {}).values():
            if it.get("height_m") and it.get("radius_m"):
                rs.append(float(it["radius_m"]))
                sticks.append(seat_z + float(it["height_m"]) - H)
                heights.append(float(it["height_m"]))
        if not rs:
            return 0.4 * self.pitch(holder), 0.02, 0.06, None
        return min(rs), max(0.01, min(sticks)), max(sticks), max(heights)

    def pitch(self, holder):
        s = np.array([p[:2] for p in self.holders[holder]["seats"].values()], float)
        if len(s) < 2:
            return 2 * float(self.holders[holder].get("bbox_local_max", [0.04])[0])
        d = np.hypot(*(s[:, None, :] - s[None, :, :]).transpose(2, 0, 1))
        d[d == 0] = np.inf
        return float(d.min())

    def prior(self, holder):
        v = self.holders[holder]
        return np.asarray(v["origin_xyz"], float), math.radians(float(v["yaw_deg"]))

    # ---- 1. holder pose ----------------------------------------------------------------------------------------------
    def fit(self, pts_world, holder, yaw_hint=None, xy_hint=None, border=None):
        """Footprint fit of world points of one holder detection -> pose dict (ok True/False, residual, ...).  yaw_hint / xy_hint:
        a previous fit's pose, used instead of the prior to break the 180 deg ambiguity and to clamp unobserved axes (grow())."""
        v = self.holders[holder]
        o0, yaw0 = self.prior(holder)
        o_map = o0.copy()
        if xy_hint is not None:
            o0 = o0.copy()
            o0[:2] = xy_hint
        if yaw_hint is not None:
            yaw0 = yaw_hint
        lo, hi = np.asarray(v["bbox_local_min"], float), np.asarray(v["bbox_local_max"], float)
        H = float(v["height_m"])
        z0 = o0[2]
        p = np.asarray(pts_world, float)
        band = (p[:, 2] > z0 + BAND_LO_M) & (p[:, 2] < z0 + H + BAND_HI_M)
        near = np.hypot(p[:, 0] - o_map[0], p[:, 1] - o_map[1]) < PRIOR_GATE_M + float(np.hypot(*(hi[:2] - lo[:2]))) / 2
        q = p[band & near]
        qb = None if border is None else np.asarray(border, bool)[band & near]
        out = {"holder": holder, "n_points": int(len(q)), "ok": False}
        if len(q) < MIN_POINTS:
            out["why"] = "too few depth points of the holder in its height band (%d < %d)" % (len(q), MIN_POINTS)
            return out
        xy = q[:, :2]
        Lx, Ly = hi[0] - lo[0], hi[1] - lo[1]
        if max(Lx, Ly) / max(1e-6, min(Lx, Ly)) >= ELONGATED:
            a = min_area_yaw(xy, qb)
            cands = ([] if a is None else [a + k * math.pi / 2 for k in range(4)]) + [yaw0, yaw0 + math.pi]
            scored = []
            for c in cands:
                loc = (xy - xy.mean(0)) @ _rot(c)            # world -> holder-frame axes (rotation by -c)
                ex, ey = np.ptp(np.percentile(loc[:, 0], [1, 99])), np.ptp(np.percentile(loc[:, 1], [1, 99]))
                over = max(0.0, ex - Lx) + max(0.0, ey - Ly)  # an extent larger than the product's side is impossible
                scored.append((round(over / 0.01), abs(_wrap(c - yaw0)) > math.radians(1.0) and a is None, abs(_wrap(c - yaw0)), c))
            scored.sort()
            yaw = scored[0][-1]
            yaw_source = "holder_fit" if a is not None else "static_map"
        else:
            yaw, yaw_source = yaw0, "static_map"
        o = o0.copy()
        amb = [0.0, 0.0]
        for _ in range(2):
            loc = (xy - o[:2]) @ _rot(yaw)                   # holder-frame coordinates of the points under the current origin
            prior_loc = (o0[:2] - o[:2]) @ _rot(yaw)
            shift = np.zeros(2)
            for ax in range(2):
                mn, mx = np.percentile(loc[:, ax], 1), np.percentile(loc[:, ax], 99)
                a_lo, a_hi = mx - hi[ax], mn - lo[ax]           # origin offsets that keep [mn, mx] inside [lo, hi]
                if a_lo > a_hi:                                 # seen wider than the product: centre it
                    shift[ax] = 0.5 * (a_lo + a_hi)
                    amb[ax] = 0.0
                else:
                    shift[ax] = min(max(prior_loc[ax], a_lo), a_hi)
                    amb[ax] = float(a_hi - a_lo)
            o[:2] = o[:2] + _rot(yaw) @ shift
        loc = (xy - o[:2]) @ _rot(yaw)
        dx = np.maximum(0, np.maximum(lo[0] - loc[:, 0], loc[:, 0] - hi[0]))
        dy = np.maximum(0, np.maximum(lo[1] - loc[:, 1], loc[:, 1] - hi[1]))
        outside = float(np.mean(np.hypot(dx, dy) > OUT_TOL_M))
        top = float(np.percentile(q[:, 2], 98))
        partial = [ax for ax in range(2) if amb[ax] > PARTIAL_M]
        out.update({"xyz": _r(o), "yaw_deg": round(math.degrees(_wrap(yaw)), 2), "yaw_source": yaw_source,
                    "outside_frac": round(outside, 3), "ambiguity_m": _r(amb), "partial_axes": ["xy"[a] for a in partial],
                    "top_z_seen": round(top, 4), "top_z_product": round(z0 + H, 4),
                    "shift_from_prior_m": round(float(np.hypot(*(o[:2] - o_map[:2]))), 4),
                    "yaw_from_prior_deg": round(math.degrees(_wrap(yaw - math.radians(float(v["yaw_deg"])))), 2)})
        if outside > MAX_OUTSIDE:
            out["why"] = "poor fit: %.0f %% of the points lie outside the product footprint" % (100 * outside)
            return out
        if top < z0 + H - 0.02:
            out["why"] = "the points do not reach the product's top (seen %.3f, product %.3f)" % (top, z0 + H)
            return out
        out["ok"] = True
        return out

    def grow(self, fit, holder, all_pts, border):
        """Region growing: a mask often covers only part of the holder (SAM splits a rack into pieces).  Refit on ALL depth points
        of the height band within the fitted footprint + GROW_M, twice; kept when the fit stays ok and is not more ambiguous."""
        v = self.holders[holder]
        lo, hi = np.asarray(v["bbox_local_min"], float), np.asarray(v["bbox_local_max"], float)
        cur = fit
        for _ in range(2):
            o, yaw = np.asarray(cur["xyz"], float), math.radians(cur["yaw_deg"])
            loc = (all_pts[:, :2] - o[:2]) @ _rot(yaw)
            m = (loc[:, 0] > lo[0] - GROW_M) & (loc[:, 0] < hi[0] + GROW_M) & (loc[:, 1] > lo[1] - GROW_M) & (loc[:, 1] < hi[1] + GROW_M)
            nf = self.fit(all_pts[m], holder, yaw_hint=yaw, xy_hint=o[:2], border=border[m])
            if not nf["ok"] or sum(nf["ambiguity_m"]) > sum(cur["ambiguity_m"]) + 0.002:
                break
            nf["grown"] = True
            cur = nf
        return cur

    def locate(self, holder, depth, K, T_world2cam, dets):
        """Holder pose from detections (each with a bool 'mask' and 'score'): the candidate whose fit is ok, least ambiguous and
        nearest the prior; then region growing on all depth points around it."""
        d = np.asarray(depth).reshape(np.asarray(depth).shape[:2])
        Hh, Ww = d.shape
        allp, rows, cols = backproject(d, K, T_world2cam)
        border = (rows < BORDER_PX) | (rows >= Hh - BORDER_PX) | (cols < BORDER_PX) | (cols >= Ww - BORDER_PX)
        pix = -np.ones((Hh, Ww), np.int64)
        pix[rows, cols] = np.arange(len(rows))
        o0, _ = self.prior(holder)
        v = self.holders[holder]
        reach = float(np.hypot(*(np.asarray(v["bbox_local_max"][:2]) - np.asarray(v["bbox_local_min"][:2])))) / 2
        cands = []
        for i, det in enumerate(dets or []):
            m = np.asarray(det.get("mask"), bool) if det.get("mask") is not None else None
            if m is None or not m.any():
                continue
            ix = pix[m]
            ix = ix[ix >= 0]
            if not len(ix):
                continue
            pts = allp[ix]
            if np.hypot(*(np.median(pts[:, :2], axis=0) - o0[:2])) > PRIOR_GATE_M + reach:
                continue                                        # cheap gate: this mask lies elsewhere in the room
            f = self.fit(pts, holder, border=border[ix])
            med = np.median(pts[:, :2], axis=0)
            f.update({"det": i, "score": round(float(det.get("score") or 0), 3), "label": det.get("label"),
                      "box": [int(x) for x in det.get("box", [])] if det.get("box") is not None else None,
                      "dist_prior_m": round(float(np.hypot(*(med - o0[:2]))), 3)})
            cands.append(f)
        good = [f for f in cands if f["ok"]]
        good.sort(key=lambda f: (f["outside_frac"] > 0.03, sum(f["ambiguity_m"]) > PARTIAL_M, f["shift_from_prior_m"], -f["score"]))
        if good:
            g = self.grow(good[0], holder, allp, border)
            for k in ("det", "score", "label", "box", "dist_prior_m"):
                g[k] = good[0].get(k)
            return dict(g, n_candidates=len(cands), rejected=[{k: f.get(k) for k in ("det", "score", "why", "n_points")}
                                                              for f in cands if not f["ok"]][:4])
        return {"holder": holder, "ok": False, "n_candidates": len(cands),
                "why": "no detection fits the holder's footprint" if cands else "no detection with depth",
                "rejected": [{k: f.get(k) for k in ("det", "score", "why", "n_points", "outside_frac")} for f in cands][:4]}

    # ---- 2. slot points + 3. occupancy ------------------------------------------------------------------------------
    def slot_points(self, holder, xyz, yaw):
        v = self.holders[holder]
        R = _rot(yaw)
        out = {}
        for place, seat in v["slots"].items():
            s = np.asarray(v["seats"][seat], float)
            w = np.asarray(xyz, float).copy()
            w[:2] = w[:2] + R @ s[:2]
            w[2] = w[2] + s[2]
            out[place] = (seat, w)
        return out

    def occupancy(self, holder, seat_world, top_z, depth, K, T_world2cam, pts_cache, item_r=None):
        """Free-space carving of the item column over one seat (module doc 3) + the blob of an occupied slot."""
        r_i, stick, stick_max, _ = self.items(holder)
        r_fit = float(item_r) if item_r else r_i
        pitch = self.pitch(holder)
        r_cyl = min(r_i + HIT_PAD_M, 0.5 * pitch)
        hs = top_z + stick * np.linspace(0.3, 0.9, 5)
        ring = [(0.0, 0.0)] + [(0.6 * r_i * math.cos(t), 0.6 * r_i * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
        S = np.array([[seat_world[0] + dx, seat_world[1] + dy, h] for h in hs for dx, dy in ring])
        u, v, z = project(K, T_world2cam, S)
        d = np.asarray(depth).reshape(np.asarray(depth).shape[:2])
        Hh, Ww = d.shape
        ok = np.isfinite(u) & np.isfinite(v) & (z > 0.05) & (u >= 0) & (u < Ww) & (v >= 0) & (v < Hh)
        n_in_img = int(ok.sum())
        hits = frees = occl = nodepth = 0
        rr, cc = v[ok].astype(int), u[ok].astype(int)
        dob = d[rr, cc].astype(float) / 1000.0
        zexp = z[ok]
        for k in range(len(rr)):
            if dob[k] <= 0:
                nodepth += 1
                continue
            if dob[k] > zexp[k] + FREE_EPS_M:
                frees += 1
                continue
            p, _, _ = backproject(depth, K, T_world2cam, np.array([rr[k]]), np.array([cc[k]]))
            if len(p) and np.hypot(p[0, 0] - seat_world[0], p[0, 1] - seat_world[1]) <= r_cyl and \
                    top_z + 0.002 < p[0, 2] < top_z + stick_max + 0.02:
                hits += 1
            else:
                occl += 1
        n = hits + frees
        res = {"evidence": {"hit": hits, "free": frees, "occluded": occl, "no_depth": nodepth, "off_image": int(len(S) - n_in_img)}}
        # point evidence: depth points standing inside the slot's cylinder above the holder's top.  Needed for OPEN tubes seen from
        # above: the rays through the column go down the tube's mouth (carving says free) but its rim and inner wall are there.
        P = pts_cache()
        m = (np.hypot(P[:, 0] - seat_world[0], P[:, 1] - seat_world[1]) <= r_cyl) & (P[:, 2] > top_z + 0.3 * stick) & \
            (P[:, 2] < top_z + stick_max + 0.02)
        B = P[m]
        uc, vc, zc = project(K, T_world2cam, np.array([[seat_world[0], seat_world[1], top_z + 0.6 * stick]]))
        cam_c = -_T(T_world2cam)[:3, :3].T @ _T(T_world2cam)[:3, 3]
        ray = np.array([seat_world[0], seat_world[1], top_z + 0.6 * stick]) - cam_c
        phi = math.atan2(-ray[2], float(np.hypot(ray[0], ray[1])))
        f = float(np.asarray(K, float)[0, 0])
        area = 2 * r_i * 0.7 * stick * abs(math.cos(phi)) + math.pi * r_i * r_i * abs(math.sin(phi))
        expect = (f / max(float(zc[0]), 0.05)) ** 2 * area if np.isfinite(zc[0]) and zc[0] > 0 else 0.0
        res["evidence"].update({"points": int(len(B)), "points_expected": round(expect, 1)})
        pts_occ = len(B) >= max(PTS_MIN, PTS_FRAC * expect)
        if expect < MIN_EXPECT_PX and not pts_occ:          # the item would cover only a pixel or two here: too far to tell
            res.update({"occupied": None, "confidence": 0.0, "why": "slot too small in this view (%.1f px expected)" % expect})
            return res
        if n < MIN_EVIDENCE and not pts_occ:
            res.update({"occupied": None, "confidence": 0.0,
                        "why": "slot not seen (%s)" % ("off the image" if n_in_img < MIN_EVIDENCE else "occluded")})
            return res
        frac = hits / n if n else 1.0
        res["occupied"] = bool(frac >= OCC_FRAC or pts_occ)
        if res["occupied"]:
            res["confidence"] = round(min(1.0, max(frac if n else 0.0, len(B) / max(1.0, expect))), 3)
        else:
            res["confidence"] = round(abs(frac - 0.5) * 2 * min(1.0, n / 20.0), 3)
        res["hit_frac"] = round(frac, 3) if n else None
        if res["occupied"]:
            res["blob_points"] = int(len(B))
            if len(B) >= 5:
                c = _circle_fixed_r(B[:, :2], r_fit, np.asarray(seat_world[:2], float))
                if np.hypot(*(c - seat_world[:2])) <= r_cyl:
                    res["xy"] = _r(c)
                res["top_z"] = round(float(np.percentile(B[:, 2], 98)), 4)
        return res

    # ---- the tool ---------------------------------------------------------------------------------------------------
    def observe(self, holder, camera, T_world_base, dets=None, items=None, only=None):
        """One holder in one camera -> {holder, pose: {xyz, yaw_deg, pose_source, fit}, slots: {place: {...}}} (world frame).
        dets: detections with masks (else one budgeted detector call with the holder's class word).  items: {place: (radius,
        height)} of what the text world says stands there (catalog sizes; refines the circle fit and the centre z).  only: places."""
        t0 = time.perf_counter()
        Tb = _T(T_world_base)
        T_w2c = _T(camera["T_w2c"]) if np.asarray(camera["T_w2c"]).size == 16 else np.vstack([np.asarray(camera["T_w2c"], float).reshape(3, 4), [0, 0, 0, 1]])
        Twc = T_w2c @ np.linalg.inv(Tb)                         # world -> camera
        depth, K = camera.get("depth"), np.asarray(camera["K"], float)
        res = {"holder": holder, "asset": self.holders[holder]["asset"], "word": self.word(holder)}
        if depth is None:
            res.update({"ok": False, "why": "no depth"})
            return res
        if dets is None:
            if self.vision is None:
                dets = []
            else:
                dets = self.vision.detect_masks(camera["rgb"], self.word(holder), threshold=THRESHOLD)
        fit = self.locate(holder, depth, K, Twc, dets)
        o0, yaw0 = self.prior(holder)
        if fit["ok"]:
            xyz, yaw, src = np.asarray(fit["xyz"], float), math.radians(fit["yaw_deg"]), "holder_fit"
        else:
            xyz, yaw, src = o0, yaw0, "static_map"
        top_z = xyz[2] + float(self.holders[holder]["height_m"])
        res["pose"] = {"xyz": _r(xyz), "yaw_deg": round(math.degrees(_wrap(yaw)), 2), "pose_source": src,
                       "holder_source": "detector" if fit["ok"] else None, "fit": fit}
        cache = {}

        def pts():
            if "p" not in cache:
                cache["p"] = backproject(depth, K, Twc)[0]
            return cache["p"]
        _, _, _, h_item = self.items(holder)
        slots = {}
        for place, (seat, w) in self.slot_points(holder, xyz, yaw).items():
            if only is not None and place not in only:
                continue
            ir, ih = (items or {}).get(place) or (None, None)
            ih = ih or h_item
            occ = self.occupancy(holder, w, top_z, depth, K, Twc, pts, item_r=ir)
            s = {"seat": seat, "slot_xyz": _r(w), "slot_source": src, "occupied": occ["occupied"],
                 "occupancy_source": "depth" if occ["occupied"] is not None else None, "confidence": occ["confidence"],
                 "evidence": occ["evidence"]}
            if occ.get("why"):
                s["why"] = occ["why"]
            if occ.get("xy") is not None:
                s["xyz"] = _r([occ["xy"][0], occ["xy"][1], w[2] + (0.5 * ih if ih else 0.0)])
                s["xy_source"] = "depth_blob"
            else:
                s["xyz"] = _r([w[0], w[1], w[2] + (0.5 * ih if ih else 0.0)])
                s["xy_source"] = src
            s["top_z"] = occ.get("top_z")
            s["top_source"] = "depth_blob" if occ.get("top_z") is not None else None
            slots[place] = s
        res["slots"] = slots
        res["ms"] = round((time.perf_counter() - t0) * 1e3, 1)
        res["ok"] = bool(fit["ok"])
        return res

    def slot_of_place(self, place):
        return self.slot_of.get(str(place))


def _circle_fixed_r(xy, r, c0, iters=15):
    """Centre of a circle of known radius r through the points (Gauss-Newton on |p - c| - r), started at c0."""
    c = np.asarray(c0, float).copy()
    for _ in range(iters):
        d = xy - c
        n = np.hypot(d[:, 0], d[:, 1])
        n[n < 1e-9] = 1e-9
        res = n - r
        J = -d / n[:, None]
        try:
            step = np.linalg.lstsq(J, -res, rcond=None)[0]
        except np.linalg.LinAlgError:
            break
        c = c + step
        if np.hypot(*step) < 1e-5:
            break
    return c
