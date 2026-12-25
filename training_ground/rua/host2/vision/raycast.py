"""raycast.py - the picture program (its own process, one per card, shared by the simulators on it).

    python -m rua.host2.vision.raycast GEOM.npz PORT          (CUDA_VISIBLE_DEVICES picks the card; a request may name another
                                                               exported file with "geom": it is loaded on first use;
                                                               GEOM.npz may be '-': nothing loaded at the start)

Loads the exported geometry (export.py) once: the static triangles in one Warp mesh, the triangles of rigid bodies in a second one
whose points are moved to the posted body poses and refitted for every request.  POST /render {"poses": base64 float32 (B,7) x y z
qx qy qz qw, "cams": [{"name", "pos": [3], "quat": [x y z w], "hfov_deg", "w", "h"}], "ss": 2} -> {"images": {name: base64 JPEG}}.
Camera frame: x forward, y left, z up.  Shading: the material's flat colour x (ambient + a head light + a little light from above);
no textures, no shadows.  GET /health.

12-22 (eyes): "marks" (rectangles in the world: panel keys, {"c", "u", "v" half vectors, "n" outward, "rgb"}) are painted on the pictures
in a flat colour with a dark edge where nothing stands in front of them.  POST /locate {"geom", "poses", "cams", "frame", "targets",
"names"?, "limit"?} measures named things with the same cameras (locate.py).

12-22 (speed): the trees of both meshes are built by surface area ("sah", once per file, 4 s) instead of Warp's default for a GPU ("lbvh"):
the same pictures bit by bit, 13 ms instead of 250 ms of the card for one request, the refit 5 ms instead of 23; the averaging of the samples
and the gamma curve run on the card too (125 ms of one core before).  The program had taken half of the card a policy server shares with it.
12-23: a /render with "zoom" (zoom.py: the named things of the step) also holds two cut-outs around them, "zoom" in the reply says of which camera."""
from __future__ import annotations

import base64
import io
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import warp as wp

wp.config.quiet = True
SKY = (0.80, 0.84, 0.88)
MARK_FRONT_M = 0.008          # a mark is painted when nothing stands more than this in front of it (its face may lie a little under the pad)
MARK_EDGE_M = 0.0012          # width of its dark edge
TREE = os.environ.get("RUA_EYES_TREE") or "sah"      # how the ray trees are built ("lbvh" = Warp's default, before 12-22 17:00)


@wp.kernel
def move_points(local: wp.array(dtype=wp.vec3), vbody: wp.array(dtype=wp.int32), pose: wp.array(dtype=wp.transform),
                out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    out[i] = wp.transform_point(pose[vbody[i]], local[i])


@wp.kernel
def shoot(mesh_s: wp.uint64, mesh_d: wp.uint64, col_s: wp.array(dtype=wp.vec3), col_d: wp.array(dtype=wp.vec3), has_d: int,
          pos: wp.vec3, rot: wp.quat, f: float, w: int, h: int, near: float, sky: wp.vec3, n_mark: int, mark: wp.array2d(dtype=wp.vec3),
          img: wp.array2d(dtype=wp.vec3)):
    i, j = wp.tid()
    u = (float(j) + 0.5 - float(w) * 0.5) / f
    v = (float(i) + 0.5 - float(h) * 0.5) / f
    d = wp.quat_rotate(rot, wp.normalize(wp.vec3(1.0, -u, -v)))
    o = pos + d * near
    t = float(1.0e6)
    c = sky
    n = wp.vec3(0.0, 0.0, 1.0)
    hit = int(0)
    q = wp.mesh_query_ray(mesh_s, o, d, t)
    if q.result:
        t = q.t
        n = q.normal
        c = col_s[q.face]
        hit = 1
    if has_d == 1:
        q2 = wp.mesh_query_ray(mesh_d, o, d, t)
        if q2.result:
            t = q2.t
            n = q2.normal
            c = col_d[q2.face]
            hit = 1
    if hit == 1:
        n = wp.normalize(n)
        facing = wp.abs(wp.dot(n, d))
        up = wp.max(wp.dot(n, wp.vec3(0.0, 0.0, 1.0)) * wp.sign(-wp.dot(n, d)), 0.0)
        fog = wp.exp(-t * 0.03)
        c = c * (0.30 + 0.50 * facing + 0.20 * up)
        c = c * fog + sky * (1.0 - fog)
    for k in range(n_mark):
        mn = mark[k, 3]
        dn = wp.dot(d, mn)
        if dn < -0.02:
            tm = wp.dot(mark[k, 0] - o, mn) / dn
            if tm > 0.0 and tm < t + MARK_FRONT_M:
                p = o + d * tm - mark[k, 0]
                mu = mark[k, 1]
                mv = mark[k, 2]
                lu = wp.length(mu)
                lv = wp.length(mv)
                a = wp.abs(wp.dot(p, mu)) / lu
                b = wp.abs(wp.dot(p, mv)) / lv
                if a <= lu and b <= lv:
                    c = mark[k, 4]
                    if a > lu - MARK_EDGE_M or b > lv - MARK_EDGE_M:
                        c = c * 0.15
                    t = tm
    img[i, j] = c


@wp.kernel
def develop(img: wp.array2d(dtype=wp.vec3), ss: int, out: wp.array3d(dtype=wp.uint8)):
    """ss x ss samples -> one pixel, clipped, gamma 2.2, 8 bit."""
    i, j = wp.tid()
    s = wp.vec3(0.0, 0.0, 0.0)
    for a in range(ss):
        for b in range(ss):
            s = s + img[i * ss + a, j * ss + b]
    s = s / float(ss * ss)
    for k in range(3):
        out[i, j, k] = wp.uint8(wp.pow(wp.clamp(s[k], 0.0, 1.0), 1.0 / 2.2) * 255.0)


@wp.kernel
def first_hit(mesh_s: wp.uint64, mesh_d: wp.uint64, has_d: int, use_s: int, o: wp.vec3, pts: wp.array(dtype=wp.vec3), near: float,
              out: wp.array(dtype=wp.float32)):
    """range from the camera to the first surface on the way to pts[i] (or a little beyond it); 1e6 = nothing there."""
    i = wp.tid()
    v = pts[i] - o
    ln = wp.length(v)
    d = v / ln
    t = float(1.0e6)
    reach = ln + 0.05
    if use_s == 1:
        q = wp.mesh_query_ray(mesh_s, o + d * near, d, reach)
        if q.result:
            t = q.t + near
    if has_d == 1:
        q2 = wp.mesh_query_ray(mesh_d, o + d * near, d, reach)
        if q2.result and q2.t + near < t:
            t = q2.t + near
    out[i] = t


@wp.kernel
def first_hit_from(mesh_s: wp.uint64, mesh_d: wp.uint64, has_d: int, eye: wp.array(dtype=wp.vec3), pts: wp.array(dtype=wp.vec3), n: int, near: float,
                   out: wp.array(dtype=wp.float32)):
    """first_hit for many places of the camera in one launch: out[k * n + i] = range from eye[k] to the first surface on the way to pts[i] (zoom.py)."""
    q = wp.tid()
    o = eye[q // n]
    v = pts[q % n] - o
    ln = wp.length(v)
    d = v / ln
    t = float(1.0e6)
    a = wp.mesh_query_ray(mesh_s, o + d * near, d, ln + 0.05)
    if a.result:
        t = a.t + near
    if has_d == 1:
        b = wp.mesh_query_ray(mesh_d, o + d * near, d, ln + 0.05)
        if b.result and b.t + near < t:
            t = b.t + near
    out[q] = t


@wp.kernel
def which_body(mesh_s: wp.uint64, mesh_d: wp.uint64, face_body: wp.array(dtype=wp.int32), has_d: int, pos: wp.vec3, rot: wp.quat, f: float,
               w: int, h: int, near: float, out: wp.array2d(dtype=wp.int32)):
    """the rigid body each pixel shows (-1 = the room itself, -2 = nothing)."""
    i, j = wp.tid()
    u = (float(j) + 0.5 - float(w) * 0.5) / f
    v = (float(i) + 0.5 - float(h) * 0.5) / f
    d = wp.quat_rotate(rot, wp.normalize(wp.vec3(1.0, -u, -v)))
    o = pos + d * near
    t = float(1.0e6)
    r = int(-2)
    q = wp.mesh_query_ray(mesh_s, o, d, t)
    if q.result:
        t = q.t
        r = -1
    if has_d == 1:
        q2 = wp.mesh_query_ray(mesh_d, o, d, t)
        if q2.result:
            r = face_body[q2.face]
    out[i, j] = r


KEEP = int(os.environ.get("EYES_KEEP") or 8)       # rooms loaded at once, about 1 GB of the card each (five labs: 5.6 GB in all)
NAMED = re.compile(r"geom_[0-9a-f]{12,}\.npz")


class Scene:
    def __init__(self, path, device="cuda:0"):
        t0 = time.perf_counter()
        g = np.load(path, allow_pickle=False)
        pts, vb, tris, fcol = g["pts"], g["vbody"], g["tris"], g["fcol"]
        self.bodies = [str(b) for b in g["bodies"]]
        self.path = str(path)
        self.pose0 = g["pose0"].astype(np.float32)
        self.dev = device
        dyn = vb[tris[:, 0]] >= 0
        self.n_static, self.n_dynamic = int((~dyn).sum()), int(dyn.sum())

        def sub(mask):
            t = tris[mask]
            used = np.unique(t)
            remap = np.zeros(len(pts), np.int32)
            remap[used] = np.arange(len(used), dtype=np.int32)
            return pts[used], vb[used], remap[t], fcol[mask].astype(np.float32) / 255.0
        ps, _, ts, cs = sub(~dyn)
        self.mesh_s = wp.Mesh(points=wp.array(ps, dtype=wp.vec3, device=device), indices=wp.array(ts.ravel(), dtype=wp.int32, device=device), bvh_constructor=TREE)
        self.col_s = wp.array(cs, dtype=wp.vec3, device=device)
        self.has_d = int(self.n_dynamic > 0)
        if self.has_d:
            pd, vbd, td, cd = sub(dyn)
            self.local = wp.array(pd, dtype=wp.vec3, device=device)
            self.vbody = wp.array(vbd, dtype=wp.int32, device=device)
            self.np_local, self.np_vbody, self.np_tris = pd, vbd, td      # locate.py: a named thing's own triangles
            self.np_face_body = vbd[td[:, 0]]
            self.face_body = wp.array(self.np_face_body, dtype=wp.int32, device=device)
            self.world = wp.zeros(len(pd), dtype=wp.vec3, device=device)
            self.col_d = wp.array(cd, dtype=wp.vec3, device=device)
            self._move(self.pose0)
            self.mesh_d = wp.Mesh(points=self.world, indices=wp.array(td.ravel(), dtype=wp.int32, device=device), bvh_constructor=TREE)
            self.built_at = self.pose0.copy()
        else:
            self.mesh_d, self.col_d = self.mesh_s, self.col_s
        self.lock = threading.Lock()
        self.load_s = round(time.perf_counter() - t0, 1)
        self.n = 0

    def _move(self, poses):
        tf = wp.array(np.ascontiguousarray(poses, np.float32), dtype=wp.transform, device=self.dev)
        wp.launch(move_points, dim=len(self.local), inputs=[self.local, self.vbody, tf, self.world], device=self.dev)

    def _pose(self, poses):
        """(lock held) the bodies at the posted poses."""
        if self.has_d and poses is not None:
            poses = np.asarray(poses, np.float32).reshape(-1, 7)
            if poses.shape != self.pose0.shape:
                raise ValueError(f"{poses.shape[0]} poses for {self.pose0.shape[0]} bodies")
            self._move(poses)
            self.mesh_d.refit()
        return poses

    def render(self, poses, cams, ss=2, marks=(), more=None):
        """-> {name: (h, w, 3) uint8}; more(poses) -> further cameras, chosen with the bodies at these poses (zoom.py)"""
        mk = np.zeros((max(1, len(marks)), 5, 3), np.float32)
        for k, m in enumerate(marks):
            mk[k] = [m["c"], m["u"], m["v"], m["n"], m["rgb"]]
        with self.lock:
            poses = self._pose(poses)
            if more is not None:
                cams = list(cams) + more(self.pose0 if poses is None else poses)
            mark = wp.array(mk, dtype=wp.vec3, device=self.dev)
            out = {}
            for c in cams:
                w, h = int(c["w"]) * ss, int(c["h"]) * ss
                f = (w / 2.0) / np.tan(np.radians(float(c["hfov_deg"])) / 2.0)
                img = wp.zeros((h, w), dtype=wp.vec3, device=self.dev)
                wp.launch(shoot, dim=(h, w), inputs=[self.mesh_s.id, self.mesh_d.id, self.col_s, self.col_d, self.has_d,
                                                     wp.vec3(*[float(x) for x in c["pos"]]), wp.quat(*[float(x) for x in c["quat"]]),
                                                     float(f), w, h, float(c.get("near", 0.02)), wp.vec3(*SKY), len(marks), mark, img],
                          device=self.dev)
                pic = wp.zeros((h // ss, w // ss, 3), dtype=wp.uint8, device=self.dev)
                wp.launch(develop, dim=(h // ss, w // ss), inputs=[img, ss, pic], device=self.dev)
                out[c["name"]] = pic
            out = {k: p.numpy() for k, p in out.items()}          # all cameras are on their way before the first one is waited for
            self.n += 1
            return out


def jpeg(a, quality=85):
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(a).save(b, format="JPEG", quality=quality)
    return b.getvalue()


def serve(path, port):
    scenes, order, glock, loading = {}, [], threading.Lock(), {}

    def scene_of(p):
        """The room of a request.  12-22 (robust): up to KEEP rooms stay loaded, the one not asked for longest goes; a room is known by the name of its file
        (route.py names it by its content), so the same room of two runs is loaded once; while one is loaded the others' pictures go on.  It was 3, first come
        first out: with the simulators of five labs on a card every picture loaded its room anew, 4 .. 11 s each, one after the other."""
        key = Path(str(p)).name if NAMED.fullmatch(Path(str(p)).name) else str(p)
        with glock:
            if key in scenes:
                order.remove(key)
                order.append(key)
                return scenes[key]
            lk = loading.setdefault(key, threading.Lock())
        with lk:
            with glock:
                if key in scenes:
                    return scenes[key]
            s = Scene(p)
            with glock:
                scenes[key] = s
                order.append(key)
                while len(order) > KEEP:
                    del scenes[order.pop(0)]
            return s
    scene = None if str(path) == "-" else scene_of(path)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(200, {"ok": True, "geom": str(path),
                             **({"bodies": len(scene.bodies), "static_triangles": scene.n_static, "dynamic_triangles": scene.n_dynamic,
                                 "load_s": scene.load_s} if scene else {}),
                             "requests": {p: sc.n for p, sc in scenes.items()}})

        def do_POST(self):
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
                poses = np.frombuffer(base64.b64decode(req["poses"]), np.float32) if req.get("poses") else None
                t0 = time.perf_counter()
                if self.path == "/locate":
                    from . import locate as LO
                    ans = LO.answer(scene_of(req.get("geom") or path), poses, req)
                    return self._send(200, dict(ans, wall_s=round(time.perf_counter() - t0, 4)))
                scene_, shown = scene_of(req.get("geom") or path), {}

                def zoom(P):                                                   # 12-23: cut-outs around the things the step names, from the cameras that show them best
                    from . import zoom as ZO
                    t2 = time.perf_counter()
                    cams, shown["views"], shown["fixed"] = ZO.views(scene_, P, {**req["zoom"], "marks": req.get("marks") or ()})
                    shown["choose_s"] = round(time.perf_counter() - t2, 4)
                    return cams
                imgs = scene_.render(poses, req["cams"], int(req.get("ss", 2)), req.get("marks") or (), *([zoom] if req.get("zoom") else []))
                t1 = time.perf_counter()
                self._send(200, {"images": {k: base64.b64encode(jpeg(v)).decode() for k, v in imgs.items()},
                                 "render_s": round(t1 - t0, 4), "encode_s": round(time.perf_counter() - t1, 4), **({"zoom": shown} if shown else {})})
            except Exception as exc:      # noqa: BLE001 - the caller gets the reason, the server stays up
                self._send(500, {"error": f"{type(exc).__name__}: {exc}"})

    srv = ThreadingHTTPServer(("127.0.0.1", int(port)), H)
    print(f"raycast: {path} on 127.0.0.1:{port}: " + (f"{scene.n_static} static + {scene.n_dynamic} body triangles, {len(scene.bodies)} bodies, "
          f"loaded in {scene.load_s} s" if scene else "nothing loaded yet"), flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    wp.init()
    serve(sys.argv[1], sys.argv[2])
