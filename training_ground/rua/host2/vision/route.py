"""route.py - runs INSIDE the simulator: POST /rua/vision/poses {"ep"} -> what the picture program needs for the body's cameras now.

Off unless HOST2_VISION_DIR names a folder (the geometry cache) and the acting body's pack has cameras.json.  On the first call of
an episode the stage's visible geometry is exported (export.py, a few seconds) under a key made from the stage's bodies, mesh sizes and
where its fixed things stand (geometry_key); simulators that built the same stage share one file.  Every call: the pose of every rigid body from PhysX (poses.py) and the
world pose of each camera = its link's pose x the mount in cameras.json.  Nothing in the scene is written.
12-22: the reply also holds "marks" (the panel keys near the body, painted into the pictures) and "frame" (world -> action frame of the
body now); {"find": [names]} adds "targets" (what the names stand for: names.py) and {"names": true} the table of body names, both for
the picture program's /locate (the driver's locate() / seen())."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np

from . import poses as P


def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz]


def qrot(q, v):
    u, w = np.array(q[:3], float), float(q[3])
    v = np.array(v, float)
    return v + 2 * np.cross(u, np.cross(u, v) + w * v)


def rpy_quat(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r / 2), np.sin(r / 2), np.cos(p / 2), np.sin(p / 2), np.cos(y / 2), np.sin(y / 2)
    return [sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy]


def camera_pose(link_pose, mount):
    """link pose (x y z qx qy qz qw) x mount {"xyz", "rpy"} -> (pos, quat xyzw) of the camera (x forward, y left, z up)."""
    p, q = np.array(link_pose[:3], float), [float(v) for v in link_pose[3:7]]
    return ([float(v) for v in p + qrot(q, mount.get("xyz") or (0, 0, 0))],
            [float(v) for v in qmul(q, rpy_quat(*(mount.get("rpy") or (0, 0, 0))))])


def cameras_of(body):
    f = Path(__file__).resolve().parents[2] / "bodies" / body / "cameras.json"
    return json.loads(f.read_text())["cameras"] if f.exists() else None


def geometry_key(g) -> str:
    """The name of a stage's geometry file.  Made from what the file holds that a picture needs: the bodies' names, the numbers of points and
    triangles, and where the fixed things stand - every static point and the start pose of every fixed body, in steps of 1 mm (and
    0.001 of a quaternion): a room in which only a pad has moved gets its own file.  Loose things are left out (they settle a little
    differently in every simulator, and their poses are sent with each picture), so simulators of one room share one file."""
    h = hashlib.sha1(("\n".join(str(b) for b in g["bodies"]) + f"|{len(g['pts'])}|{len(g['tris'])}").encode())
    mm = lambda a: np.floor(np.asarray(a, np.float64) * 1e3 + 0.537).astype(np.int64).tobytes()  # noqa: E731 - rounded; the edges off the half mm things stand on
    h.update(mm(np.asarray(g["pts"])[np.asarray(g["vbody"]) < 0]))
    if "fixed" in g:
        from ..room import vary as _VY           # HOST2_VARY=2: a pad that stands elsewhere by the episode's seed is named where the room file has it (its pose goes with each picture)

        p = _VY.poses_as_written([str(b) for b in g["bodies"]], g["pose0"])[np.asarray(g["fixed"]) > 0]
        if len(p):
            q = p[:, 3:] * np.where(p[np.arange(len(p)), 3 + np.abs(p[:, 3:]).argmax(1)] < 0, -1.0, 1.0)[:, None]        # q and -q are one turn
            h.update(mm(np.concatenate([p[:, :3], q], 1)))
    return h.hexdigest()[:16]


def install(G, AD, SC, log):
    cache = os.environ.get("HOST2_VISION_DIR")
    cams = cameras_of(AD.name)
    if not cache or not cams:
        return False
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    st = {"ep": None}

    def refresh(s, ep):
        from . import export as E
        t0 = time.perf_counter()
        tmp = cache / f".tmp_{os.getpid()}_{ep}.npz"
        info = E.export(str(tmp))
        g = np.load(tmp)
        bodies = [str(b) for b in g["bodies"]]
        path = cache / f"geom_{geometry_key(g)}.npz"
        if path.exists():
            tmp.unlink()
        else:
            os.replace(tmp, path)
        art = s.inner.env.scene.articulations[SC.BODY_KEY]
        root = re.compile(str(art.cfg.prim_path).replace("env_.*", "env_0") + "/")
        link = {b.rsplit("/", 1)[-1]: i for i, b in enumerate(bodies) if root.match(b)}
        missing = [c["link"] for c in cams if c["link"] not in link]
        if missing:
            raise RuntimeError(f"camera links {missing} are not rigid bodies of {art.cfg.prim_path}")
        st.update(ep=ep, idx=None, bodies=bodies, pose0=g["pose0"].astype(np.float32), path=str(path), link=link,
                  export={k: info[k] for k in ("triangles", "bodies", "wall_s")}, refresh_s=round(time.perf_counter() - t0, 1))
        log(f"vision: geometry {path.name} ({info['triangles']} triangles, {info['bodies']} bodies) in {st['refresh_s']} s")

    def named(s, req, poses, near_w):
        from . import names as N
        if st.get("idx") is None:
            st["idx"] = N.Index(s, st["bodies"])
        r = {"frame": N.frame(s, AD), "marks": N.marks(s, st["idx"], near_w)}
        if req.get("find"):
            r["targets"] = N.targets(s, st["idx"], list(req["find"])[:12])
        if req.get("names"):
            r["names"] = N.table(s, st["idx"], poses, near_w)
            r["parts"] = N.near_parts(s, st["idx"], near_w)
            r["last"] = sorted(st["idx"].other)
        return r

    def r_poses(req):
        s = G["_need_ep"](req)

        def f():
            ep = req.get("ep")
            if st["ep"] != ep:
                refresh(s, ep)
            t0 = time.perf_counter()
            poses, missing = P.read(st["bodies"], st["pose0"])
            out = []
            for c in (req.get("cams") or cams):          # "cams": a mount being tried (same fields as cameras.json), for setting one up
                if c["link"] not in st["link"]:
                    raise RuntimeError(f"camera link {c['link']!r} is not a rigid body of the acting body")
                pos, quat = camera_pose(poses[st["link"][c["link"]]], c)
                out.append({"name": c["name"], "pos": pos, "quat": quat, "hfov_deg": c["hfov_deg"], "w": c["w"], "h": c["h"],
                            "near": c.get("near", 0.02)})
            r = {"geom": st["path"], "poses": base64.b64encode(poses.tobytes()).decode(), "cams": out, "missing": missing}
            try:                                          # names, keys and the frame are an aid: the pictures come without them too
                r.update(named(s, req, poses, out[0]["pos"]))
            except Exception as exc:  # noqa: BLE001
                r["named_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            r["read_s"] = round(time.perf_counter() - t0, 4)
            return r
        return s._main(f)

    G["ROUTES_POST"]["/rua/vision/poses"] = r_poses
    log(f"vision: /rua/vision/poses on ({len(cams)} cameras of {AD.name}, cache {cache})")
    return True
