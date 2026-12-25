"""locate.py - the picture program's measuring side: where a named thing is, as the body's cameras see it now.

A target is a thing with a known shape at its present place: {"name", "kind", and one of
    "bodies": [indices of the exported rigid bodies]      a container, a cap, a pad, an instrument (its own visible triangles)
    "box": {"c", "ax": [3 unit vectors], "h": [3 half sizes]}      a handle, a panel key, a hand wheel (world frame)
    "disc": {"c", "n", "r"}                                         a place on a surface (world frame)
  and "out" / "axis" / ... : directions of the shape (world frame), given back in the action frame.}
It is "seen" by a camera when rays from that camera reach points of its surface: inside the picture, first thing on the way.  The share
is the part of the surface facing the camera that is reached.  Its position is the fit of the known shape to the reached points, so it
carries the error of the depth reading: along the line of sight, ERR_M + ERR_PER_M x distance (one standard deviation, cut at two; the
same picture gives the same reading).  Below MIN_SHARE / MIN_POINTS it is not seen and nothing but that is said."""
from __future__ import annotations

import hashlib

import numpy as np

N_POINTS = 500                 # surface points tried per thing
MIN_SHARE, MIN_POINTS = 0.03, 6
ERR_M, ERR_PER_M = 0.0010, 0.0015
TOL_BODY_M, TOL_BOX_M = 0.004, 0.014      # how far before a surface point the first hit may lie (a handle's box is a little larger than its mesh)
SEEN_W, SEEN_H = 320, 240      # the picture seen() counts pixels in
SEEN_MIN_PX = 10
_BOX_F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])


def quat_rot(q):
    x, y, z, w = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def triangles_of(scene, bodies, poses):
    """(T, 3, 3) world triangles of rigid bodies at their poses."""
    out = []
    for b in bodies:
        key = ("tri", int(b))
        cache = scene.__dict__.setdefault("_body_tris", {})
        if key not in cache:
            cache[key] = scene.np_local[scene.np_tris[scene.np_face_body == int(b)]].astype(float)
        t = cache[key]
        if len(t):
            p = poses[int(b)]
            out.append(t @ quat_rot(p[3:7]).T + p[:3])
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


def box_triangles(box):
    c, ax, h = np.asarray(box["c"], float), np.asarray(box["ax"], float), np.asarray(box["h"], float)
    v = np.array([c + sum(s * h[k] * ax[k] for k, s in enumerate(sg)) for sg in
                  [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]])
    return v[_BOX_F]


def disc_points(disc, n=61):
    c, nn, r = np.asarray(disc["c"], float), np.asarray(disc["n"], float), float(disc["r"])
    a = np.cross(nn, [1.0, 0, 0]) if abs(nn[0]) < 0.9 else np.cross(nn, [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(nn, a)
    k = np.arange(n)
    rr, th = r * np.sqrt((k + 0.5) / n), k * 2.399963
    return c + np.outer(rr * np.cos(th), a) + np.outer(rr * np.sin(th), b) + nn * 0.0015, np.tile(nn, (n, 1))


def surface_points(tris, n, seed):
    """n points spread over triangles by area -> (points, unit normals)."""
    e1, e2 = tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    nr = np.cross(e1, e2)
    a = np.linalg.norm(nr, axis=1)
    ok = a > 1e-14
    if not ok.any():
        return np.zeros((0, 3)), np.zeros((0, 3))
    rng = np.random.default_rng(seed)
    i = rng.choice(np.nonzero(ok)[0], size=n, p=a[ok] / a[ok].sum())
    u, v = rng.random(n), rng.random(n)
    f = u + v > 1
    u[f], v[f] = 1 - u[f], 1 - v[f]
    return tris[i, 0] + u[:, None] * e1[i] + v[:, None] * e2[i], nr[i] / a[i][:, None]


class Rays:
    """first-hit ranges on the scene, and on one thing's own triangles."""

    def __init__(self, scene):
        import warp as wp
        from . import raycast as RC
        self.wp, self.RC, self.s = wp, RC, scene

    def scene(self, o, pts, near):
        wp, s = self.wp, self.s
        out = wp.zeros(len(pts), dtype=wp.float32, device=s.dev)
        wp.launch(self.RC.first_hit, dim=len(pts), inputs=[s.mesh_s.id, s.mesh_d.id, s.has_d, 1, wp.vec3(*map(float, o)),
                                                           wp.array(pts.astype(np.float32), dtype=wp.vec3, device=s.dev), float(near), out], device=s.dev)
        return out.numpy()

    def own(self, tris):
        wp, s = self.wp, self.s
        v = tris.reshape(-1, 3).astype(np.float32)
        m = wp.Mesh(points=wp.array(v, dtype=wp.vec3, device=s.dev), indices=wp.array(np.arange(len(v), dtype=np.int32), dtype=wp.int32, device=s.dev))

        def hit(o, pts, near):
            out = wp.zeros(len(pts), dtype=wp.float32, device=s.dev)
            wp.launch(self.RC.first_hit, dim=len(pts), inputs=[m.id, m.id, 1, 0, wp.vec3(*map(float, o)),
                                                               wp.array(pts.astype(np.float32), dtype=wp.vec3, device=s.dev), float(near), out], device=s.dev)
            return out.numpy()
        return hit


def in_picture(cam, pts):
    """bool per point: inside this camera's picture (and in front of it)."""
    R = quat_rot(cam["quat"])
    p = (pts - np.asarray(cam["pos"], float)) @ R                     # camera frame: x forward, y left, z up
    f = 0.5 * float(cam["w"]) / np.tan(np.radians(float(cam["hfov_deg"])) / 2.0)
    x = np.maximum(p[:, 0], 1e-6)
    return (p[:, 0] > float(cam.get("near", 0.02))) & (np.abs(p[:, 1] / x * f) < 0.5 * float(cam["w"])) & (np.abs(p[:, 2] / x * f) < 0.5 * float(cam["h"]))


def depth_error(seed_text, dist_m):
    """the depth reading's error (m) of one look, fixed by the look itself."""
    k = int.from_bytes(hashlib.sha1(seed_text.encode()).digest()[:8], "big")
    z = float(np.clip(np.random.default_rng(k).standard_normal(), -2.0, 2.0))
    return z * (ERR_M + ERR_PER_M * float(dist_m))


def measure(scene, rays, poses, cams, target, look):
    """One target -> {"name", "kind", "seen", "by": {camera: share}, "center", "shift", ...} in the world frame."""
    tris, tol = None, TOL_BODY_M
    if target.get("bodies"):
        tris = triangles_of(scene, target["bodies"], poses)
    elif target.get("box"):
        tris, tol = box_triangles(target["box"]), TOL_BOX_M
    out = {"name": target.get("name"), "kind": target.get("kind"), "seen": False, "by": {}}
    if target.get("disc"):
        pts, nr = disc_points(target["disc"])
        own = None
        tol = TOL_BOX_M
    else:
        if tris is None or not len(tris):
            return out
        pts, nr = surface_points(tris, N_POINTS, 7)
        own = rays.own(tris)
    best = None
    for c in cams:
        o = np.asarray(c["pos"], float)
        d = pts - o
        L = np.linalg.norm(d, axis=1)
        near = float(c.get("near", 0.02))
        front = (np.einsum("ij,ij->i", nr, d) < 0) if own is None else (own(o, pts, near) >= L - 0.0015)      # what an unhidden view would show
        if not front.any():
            continue
        vis = front & in_picture(c, pts)
        if vis.any():
            vis &= rays.scene(o, pts, near) >= L - tol
        share = float(vis.sum()) / float(front.sum())
        if vis.sum() >= MIN_POINTS and share >= MIN_SHARE:
            out["by"][c["name"]] = round(share, 2)
            if best is None or vis.sum() > best[0]:
                best = (int(vis.sum()), c["name"], d[vis], L[vis])
    if best is None:
        return out
    dirs = (best[2] / best[3][:, None]).mean(0)
    e = depth_error(f"{look}|{target.get('name')}|{best[1]}", float(best[3].mean()))
    out.update(seen=True, best=best[1], range_m=float(best[3].mean()), shift=(dirs * e).tolist(), tris=tris)
    return out


def _r(v, n=3):
    return [round(float(x), n) for x in v]


def report(m, target, frame):
    """measure()'s result in the action frame (frame = {"R": world -> action rows, "t"}), rounded to mm."""
    r = {"name": m["name"], "kind": m["kind"], "seen": m["seen"], "by": m["by"]}
    if not m["seen"]:
        return r
    R, t = np.asarray(frame["R"], float), np.asarray(frame["t"], float)
    sh = np.asarray(m["shift"], float)

    def pt(p):
        return _r(R @ (np.asarray(p, float) + sh) + t)
    if target.get("bodies"):
        v = (m["tris"].reshape(-1, 3) + sh) @ R.T + t
        lo, hi = v.min(0), v.max(0)
        r.update(xyz=_r(0.5 * (lo + hi)), size_m=_r(hi - lo), top_z=round(float(hi[2]), 3), bottom_z=round(float(lo[2]), 3))
    elif target.get("box"):
        b = target["box"]
        k = np.argsort(-np.asarray(b["h"], float), kind="stable")
        r.update(xyz=pt(b["c"]), size_m=[round(2 * float(b["h"][i]), 4) for i in k], long_dir=_r(R @ np.asarray(b["ax"][k[0]], float)))
    else:
        r.update(xyz=pt(target["disc"]["c"]))
    for f in ("out", "axis"):
        if target.get(f) is not None:
            r[f + "_dir"] = _r(R @ np.asarray(target[f], float))
    r.update(range_m=round(m["range_m"], 2), error_m=round(ERR_M + ERR_PER_M * m["range_m"], 4))
    return r


def seen_now(scene, poses, cams, names, near_xyz=None, within_m=2.5, limit=20, last=()):
    """names {body index: name} -> [{"name", "xyz", "by": {camera: share of the picture's pixels}}] nearest first (world frame); the names in
    `last` (tools in their racks) come after all others."""
    import warp as wp
    from . import raycast as RC
    px = {}
    for c in cams:
        w, h = SEEN_W, SEEN_H
        f = 0.5 * w / np.tan(np.radians(float(c["hfov_deg"])) / 2.0)
        im = wp.zeros((h, w), dtype=wp.int32, device=scene.dev)
        wp.launch(RC.which_body, dim=(h, w), inputs=[scene.mesh_s.id, scene.mesh_d.id, scene.face_body, scene.has_d, wp.vec3(*map(float, c["pos"])),
                                                     wp.quat(*map(float, c["quat"])), float(f), w, h, float(c.get("near", 0.02)), im], device=scene.dev)
        ids, n = np.unique(im.numpy(), return_counts=True)
        for b, k in zip(ids.tolist(), n.tolist()):
            if b >= 0 and names.get(b):
                q = px.setdefault(names[b], {})
                q.setdefault("bodies", set()).add(b)
                q.setdefault("px", {})
                q["px"][c["name"]] = q["px"].get(c["name"], 0) + k
    rows = []
    for nm, q in px.items():
        if max(q["px"].values()) < SEEN_MIN_PX:
            continue
        v = triangles_of(scene, sorted(q["bodies"]), poses).reshape(-1, 3)
        ctr = 0.5 * (v.min(0) + v.max(0))
        d = float(np.linalg.norm(ctr - np.asarray(near_xyz, float))) if near_xyz is not None else 0.0
        if d <= within_m:
            rows.append((d, nm, ctr, {k: n for k, n in q["px"].items() if n >= SEEN_MIN_PX}))
    rows.sort(key=lambda r: (r[1] in last, r[0]))
    return rows[:limit], len(rows)


def answer(scene, poses, req):
    """POST /locate."""
    cams, frame = req["cams"], req["frame"]
    look = hashlib.sha1(poses.tobytes()).hexdigest() if poses is not None else "0"
    out = {}
    with scene.lock:
        P = scene._pose(poses)
        P = scene.pose0 if P is None else P
        rays = Rays(scene)
        if req.get("zoom"):                                      # RUA_CLOSE_VIEW=1: the station's fixed cameras measure too
            from . import zoom as ZO
            cams = list(cams) + ZO.fixed_pair(scene, P, req["zoom"]) + ZO.third_camera(scene, P, req["zoom"], [], [])
        if req.get("targets"):
            out["targets"] = [report(measure(scene, rays, P, cams, t, look), t, frame) for t in req["targets"]]
        if req.get("names"):
            R, t = np.asarray(frame["R"], float), np.asarray(frame["t"], float)
            rows, n = seen_now(scene, P, cams, {int(k): v for k, v in req["names"].items()}, req.get("near_xyz"),
                               float(req.get("within_m") or 2.5), int(req.get("limit") or 20), set(req.get("last") or ()))
            out["seen"] = [{"name": nm, "xyz": _r(R @ c + t), "by": sorted(by)} for _d, nm, c, by in rows]
            out["seen_total"] = n
    return out
