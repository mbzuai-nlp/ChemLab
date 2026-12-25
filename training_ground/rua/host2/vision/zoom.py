"""zoom.py (RUA_CLOSE_VIEW=1, read by the DRIVER: eyes.py): two pictures a turn, each cut out of a real camera's picture around the thing the
step names (a digital zoom).

Why: of 57 live turns of run3 the head and wrist cameras together showed the named thing clearly (30 % of its near side unhidden, 40 pixels or more) in about
two of five; pipette, pour and press 0 of 18: the arm stands before it, it lies outside the picture, or it is ten pixels wide.
Only cameras a lab can have: the robot's own (cameras.json "real": the head camera at its vendor's frame and field of view, a wrist camera in the
vendor's bracket for this hand) and two fixed 4K cameras a station (lab_cameras.json).  A cut-out has no more pixels than the camera has there.

things(instruction): the names of the step's things, the one that is moved or worked on first (the driver; names as names.py reads them).
views(scene, poses, req): the picture program: which two cameras show it best, and the cut-outs.  Which camera sees the thing is worked out with rays in the
simulator; a lab would need a detector or a model of the arm for it.
fixed_pair(...): where a station's two fixed cameras hang: chosen once, from the things that stand at the station, kept in a file."""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

import numpy as np

SLOT_SIDE_M, SLOT_DEEP_M = 0.03, 0.30      # walls this near stand round a slot; how far over its bottom its opening is looked for
CEILING_M, FASTEN_M, ROOM_M = 2.5, 0.2, 0.05      # the lowest ceiling; how near a thing must be for a camera to be fastened to it; how much room a camera needs
THIRD_SHARE = 0.3              # a standing thing no camera shows this much of gets the station's third camera
PAIR_M = 0.25                  # two things closer than this are shown in one cut-out
HAND_NEAR_M = 0.20             # a hand this near belongs into the cut-out
HELD_M = 0.03                  # a finger this near to the thing: it is in the hand (or at the hand)
MIN_PX, MAX_PX, STEP_PX = 256, 512, 32      # side of a cut-out (32 = one picture token of the model)
SMALL_PX = 80.0                # the size (pixels, its diagonal) under which the first thing of a common cut-out gets the second picture alone
OPEN_RAD = 1.75                # a door is opened this far at most when a station's cameras are chosen (100 deg)
CLEAR_PX = 48.0                # a thing this many pixels large counts full
SEEN_SHARE = 0.03              # locate.py MIN_SHARE
N_THING, N_HAND, N_STAND = 160, 40, 48      # sample points of a rigid body
HAND = re.compile(r"^(.*)/(left|right)_hand_[^/]*$")
_TWO = ((r"Uncap (\S+)$", ("cap of {0}",)), (r"Recap (\S+)$", ("cap of {0}", "{0}")), (r"Pick up (\S+)$", ("{0}",)), (r"Place (\S+) at (\S+)$", ("{0}", "{1}")), (r"Swirl (\S+)$", ("{0}",)),
        (r"(?:Open|Close) the valve of (\S+)$", ("valve of {0}",)), (r"(?:Open|Close) the vessel of (\S+?)(?: to .*)?$", ("{0}_vessel",)), (r"(?:Open|Close) the (.+?) of (\S+?)(?: to .*)?$", ("{0} of {1}",)),
        (r"Press the (\S+) key of (\S+)$", ("{0} of {1}",)), (r"Pipette .* from (\S+) into (\S+)$", ("{1}", "{0}")), (r"Pour .* from (\S+) .*into (\S+)$", ("{0}", "{1}")), (r"Pour .* from (\S+) into (\S+)$", ("{0}", "{1}")),
        (r"Set the regulator of (\S+?)(?: to .*)?$", ("regulator knob of {0}",)), (r"Connect (\S+) and (\S+)$", ("{0}", "{1}")), (r"Disconnect (\S+)$", ("{0}",)))
NOTE = ("== CAMERAS ==\nEach message ends with two pictures taken at that moment, each cut out around what this step names (a digital zoom), from the cameras that show it best: the "
        "robot's head camera, a camera on each wrist, two fixed cameras over the bench. The line before a picture says which camera, what is in the middle, how far away it is, and "
        "which directions of the action frame are right and up in the picture. Simple rendering: flat colours, no textures. The keys of instrument panels are painted as flat "
        "rectangles at their real places: the key(s) this step names in orange, the others in light blue. When no camera has the thing in sight, a camera's whole picture takes the place of a "
        "cut-out; its line says so. Only the newest pictures are sent.")


def note() -> str:
    """the message's words about the cameras"""
    return NOTE.replace("two fixed cameras over the bench", "two or three fixed cameras at the station") if os.environ.get("RUA_THIRD_CAMERA") == "1" else NOTE


def things(instruction) -> list:
    t = re.sub(r"[.\s]+$", "", str(instruction or "").strip().split("\n")[0])
    for pat, names in _TWO:
        m = re.match(pat, t)
        if m:
            return [n.format(*m.groups()) for n in names]
    return []


# ---------------------------------------------------------------------------------------------------- the driver
def real_cameras(body):
    """The robot's own cameras with their real mount and field of view (cameras.json "real"; a body without: its "cameras"), or None."""
    f = Path(__file__).resolve().parents[2] / "bodies" / str(body) / "cameras.json"
    if not body or not f.exists():
        return None
    d = json.loads(f.read_text())
    if os.environ.get("RUA_ROBOT_CAMERAS") == "own" and d.get("own"):      # 12-23 (default "kit" = the add-on cameras of "real"): the cameras the robot comes with, by its maker's calibration
        return d["own"]
    return d.get("real") or d["cameras"]


def request(reply, instruction, base) -> dict:
    """What /render needs for the cut-outs: the targets, the action frame, and the station's frame (from where the robot says it stands)."""
    b, F, t = base or {}, reply["frame"]["R"], reply["frame"]["t"]
    q = {**({"third": True} if os.environ.get("RUA_THIRD_CAMERA") == "1" else {}), "targets": reply.get("targets") or [], "frame": reply["frame"], "nearest": str(instruction or "").startswith("Pipette"), "names": reply.get("names") or {}, "parts": reply.get("parts") or []}
    if b.get("station") and b.get("u_m") is not None and b.get("v_m") is not None:
        a = math.atan2(F[0][1], F[0][0]) - math.radians(float(b.get("yaw_deg") or 0.0))          # the station's own forward, in the world
        o = [-sum(F[k][i] * t[k] for k in range(3)) for i in range(3)]
        q["station"] = {"name": str(b["station"]), "yaw": round(math.degrees(a), 1),
                        "at": [round(o[0] + float(b["v_m"]) * math.cos(a) - float(b["u_m"]) * math.sin(a), 3), round(o[1] + float(b["v_m"]) * math.sin(a) + float(b["u_m"]) * math.cos(a), 3), 0.0]}
    return q


def label(i) -> str:
    v = lambda q: "(" + ", ".join(f"{c:+.2f}" for c in q) + ")"  # noqa: E731
    if i.get("whole"):
        return (f"{i['camera']} camera, the whole picture ({' and '.join(i['of'])}: {'behind something' if i['inside'] else 'outside of it'}); right in the picture = {v(i['right'])}, up = {v(i['up'])}:")
    hid = [n for n, s in zip(i["of"], i["share"]) if s < SEEN_SHARE]
    return (f"{i['camera']} camera, cut out around {' and '.join(i['of'])}" + (f" and the {i['hand']} hand" if i.get("hand") else "") + f", {i['dist_m']:.2f} m away; right in the picture = {v(i['right'])}, "
            f"up = {v(i['up'])}; 100 mm there = {i['px_per_100mm']} pixels" + (f"; {' and '.join(hid)}: hidden from this camera" if hid else "") + ":")


# ---------------------------------------------------------------------------------------------------- the picture program
def _samples(scene, body, n):
    """(points, unit normals, area a point stands for) of one rigid body in its own frame, once per room."""
    from . import locate as LO
    kept = scene.__dict__.setdefault("_zoom_pts", {})
    if (body, n) not in kept:
        t = scene.np_local[scene.np_tris[scene.np_face_body == body]].astype(float)
        a = 0.5 * float(np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum()) if len(t) else 0.0
        p, nr = LO.surface_points(t, n, 7) if a > 0 else (np.zeros((0, 3)), np.zeros((0, 3)))
        kept[(body, n)] = (p, nr, np.full(len(p), a / max(1, len(p))))
    return kept[(body, n)]


def _placed(scene, poses, bodies, n):
    from . import locate as LO
    P, N, A = [np.zeros((0, 3))], [np.zeros((0, 3))], [np.zeros(0)]
    for b in bodies:
        p, nr, a = _samples(scene, int(b), n)
        R, t = LO.quat_rot(poses[int(b)][3:7]), np.asarray(poses[int(b)][:3], float)
        P.append(p @ R.T + t), N.append(nr @ R.T), A.append(a)
    return np.concatenate(P), np.concatenate(N), np.concatenate(A)


def points(scene, poses, target, n=N_THING):
    """the sample points of a target (locate.py's kinds): points, normals, weights, how far before a point the first hit may lie"""
    from . import locate as LO
    if target.get("bodies"):
        b = target["bodies"]
        return (*_placed(scene, poses, b, max(24, n // len(b))), LO.TOL_BODY_M)
    if target.get("box"):
        return (*LO.surface_points(LO.box_triangles(target["box"]), n, 7), np.ones(n), LO.TOL_BOX_M)
    p, nr = LO.disc_points(target["disc"])
    return p, 0.0 * nr, np.ones(len(p)), LO.TOL_BODY_M if target.get("slot") else LO.TOL_BOX_M                # a place or a port: in sight from wherever nothing stands before it (no side of it faces away)


def _opening(scene, poses, T, names=None) -> list:
    """The targets with the one marked "slot" (host, HOST2_GOAL_SLOT) moved up to where the slot opens: the highest level over its rest point (under whatever lies over
    it) at which walls stand round it in more than half of the directions; nothing counted of the robot and of the things this step names (nor their caps); once per room and place.
    The bottom of a rack's hole is behind the rack from everywhere; its opening is what a hand has to find.  A flat place stays where it is."""
    from . import locate as LO
    kept, out = scene.__dict__.setdefault("_zoom_open", {}), []
    for t in T:
        d = t.get("disc")
        if not t.get("slot") or not d:
            out.append(t)
            continue
        c = np.asarray(d["c"], float)
        k = (t.get("name"), *c.round(2))
        if k not in kept:
            P = np.array(poses, np.float32, copy=True)
            own = {f"cap of {q.get('name')}" for q in T}
            P[_hands(scene)[1] + [int(b) for q in T for b in q.get("bodies") or []] + [int(b) for b, n in (names or {}).items() if n in own], :3] += 100.0
            scene._pose(P)
            a, rays, kept[k] = np.arange(16) * math.pi / 8, LO.Rays(scene), 0.0
            up = c + [0, 0, 0.004]
            top = min(SLOT_DEEP_M, float(rays.scene(up, up[None] + [[0, 0, 1.0]], 0.001)[0]))
            for h in np.arange(0.0025, top, 0.0025)[::-1]:
                o = c + [0, 0, h]
                if float((rays.scene(o, o + SLOT_SIDE_M * np.stack([np.cos(a), np.sin(a), 0 * a], 1), 0.001) < SLOT_SIDE_M - 0.0005).mean()) > 0.5:
                    kept[k] = round(float(h) + 0.004, 4)
                    break
            scene._pose(poses)
        out.append({**t, "disc": {**d, "c": (c + [0, 0, kept[k]]).tolist()}})
    return out


def _box(p):
    lo, hi = p.min(0), p.max(0)
    return 0.5 * (lo + hi), 0.5 * float(np.linalg.norm(hi - lo))


def _look(pos, at):
    """camera axes (columns x forward, y left, z up) from pos toward at, upright"""
    x = np.asarray(at, float) - np.asarray(pos, float)
    x = x / np.linalg.norm(x)
    y = np.cross([0.0, 0.0, 1.0], x)
    k = np.linalg.norm(y)
    y = y / k if k > 1e-3 else np.array([0.0, 1.0, 0.0])
    return np.stack([x, y, np.cross(x, y)], 1)


def _quat(R):
    """rotation matrix -> x y z w"""
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return [float(v) for v in (x, y, z, w)]


def _seen(scene, eyes, near, P, N, tol):
    """bool (eyes, points): the surface faces the eye and nothing stands between"""
    from . import raycast as RC
    wp = RC.wp
    v3 = lambda a: wp.array(np.ascontiguousarray(a, np.float32), dtype=wp.vec3, device=scene.dev)  # noqa: E731
    hit = wp.zeros(len(eyes) * len(P), dtype=wp.float32, device=scene.dev)
    wp.launch(RC.first_hit_from, dim=len(eyes) * len(P), inputs=[scene.mesh_s.id, scene.mesh_d.id, scene.has_d, v3(eyes), v3(P), len(P), float(near), hit], device=scene.dev)
    V = P[None] - eyes[:, None]
    front = (np.einsum("ijk,jk->ij", V, N) < 0) | (np.abs(N).sum(1) == 0)
    return front, front & (hit.numpy().reshape(len(eyes), len(P)) >= np.linalg.norm(V, axis=2) - tol)


def _hands(scene):
    """({side: body indices}, all bodies of the robot): from the hands' link names; once per room"""
    if "_zoom_hands" not in scene.__dict__:
        h, root = {}, None
        for i, b in enumerate(scene.bodies):
            m = HAND.match(b)
            if m:
                h.setdefault(m.group(2), []).append(i)
                root = m.group(1)
        scene._zoom_hands = (h, [i for i, b in enumerate(scene.bodies) if root and b.startswith(root + "/")])
    return scene._zoom_hands


def lab_cameras():
    return json.loads((Path(__file__).resolve().parent / "lab_cameras.json").read_text())


def _in_storage(scene, poses, E):
    """bool per place: it lies inside a cupboard, a fridge or another closed store of this room (its box, without the doors): no camera hangs there"""
    out = np.zeros(len(E), bool)
    for i, b in enumerate(scene.bodies):
        if re.search(r"[/_]Storage[/_][^/]+/base_link$", b):
            p = _placed(scene, poses, [i], 4 * N_THING)[0]
            if len(p):
                out |= ((E > p.min(0) - 0.02) & (E < p.max(0) + 0.02)).all(1)
    return out


def _mount(scene, E) -> list:
    """per place what a camera there is fastened to: "ceiling" (a pole, nothing between it and the ceiling), "over" / "beside" (something within 0.2 m: a shelf, a wall, a
    housing), "" = nothing to hold it, or no room for it (5 cm free on every side)"""
    from . import locate as LO
    rays, a, out = LO.Rays(scene), np.arange(16) * math.pi / 8, []
    D = np.concatenate([np.stack([np.cos(a), np.sin(a), 0 * a], 1), [[0.0, 0.0, 6.0], [0.0, 0.0, -1.0]]])
    for e in np.asarray(E, float):
        h = rays.scene(e, e + D, 0.001)
        out.append("" if h.min() < ROOM_M else "ceiling" if e[2] + h[16] >= CEILING_M else "over" if h[16] <= FASTEN_M else "beside" if h[:16].min() <= FASTEN_M else "")
    return out


def _place_pair(scene, poses, st, req):
    """The pair of places that sees most of what stands at the station (the robot itself taken away), past an arm from either shoulder."""
    L = lab_cameras()
    a = math.radians(st["yaw"])
    F = np.array([[math.cos(a), math.sin(a), 0.0], [-math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
    o, G = np.asarray(st["at"], float), np.array([(x, y, z) for x in L["x"] for y in L["y"] for z in L["z"] if z >= (2.0 if x < 0.1 else 1.8) or x >= 0.9])
    P = np.array(poses, np.float32, copy=True)
    P[_hands(scene)[1], :3] += 100.0
    scene._pose(P)
    f = 0.5 * L["w"] / math.tan(math.radians(L["hfov_deg"]) / 2)
    by = {}
    for i, n in (req.get("names") or {}).items():
        by.setdefault(n, []).append(int(i))
    T = [{"name": n, "bodies": b} for n, b in by.items() if len(b) <= 6] + list(req.get("parts") or []) + [{"name": "key", "disc": {"c": m["c"], "n": m["n"], "r": 0.006}} for m in req.get("marks") or []]
    doors = [_opened(scene, P, t) for t in T if str(t["name"]).endswith(" of " + st["name"])]      # of each hinged part of a cupboard: its grip and leaf at several angles
    states = [(T, {}, True)] + [([q], dict([q["turned"]]), False) for d in doors for q in d]
    if any(doors):
        states.append((T, dict(d[-2]["turned"] for d in doors if d), True))      # what stands inside, the doors open
    if any(doors) or req.get("third"):
        G = G[~_in_storage(scene, P, o + G @ F)]
    if req.get("third"):                                            # RUA_THIRD_CAMERA=1: all of a station's fixed cameras hang where a lab can hang them
        G = G[np.array([bool(m) for m in _mount(scene, o + G @ F)], bool)]
    if not len(G):
        scene._pose(poses)
        return None
    aims = [L["aim"]] + (L.get("aims_door") or [] if any(doors) else [])      # a leaf opens toward the robot, out of a picture that looks at the bench; y = toward the camera's own side
    cam_R = np.array([_look(g, [a_[0], math.copysign(a_[1], g[1]), a_[2]]) for a_ in aims for g in G])
    G = np.concatenate([G] * len(aims))
    rows, kind = [], []
    for ts, turned, bench in states:
        P1 = P.copy()
        for i, X in turned.items():
            P1[i] = X
        if turned:
            scene._pose(P1)
        for t in ts:
            p, n, w, tol = points(scene, P1, t, N_STAND)
            if not len(p):
                continue
            c, r = _box(p)
            at = F @ (c - o)
            if bench and not (0.0 <= at[0] <= 1.0 and abs(at[1]) <= 0.7 and 0.3 <= at[2] <= 1.8) or r > 0.25:
                continue
            front, vis = _seen(scene, o + G @ F, 0.02, p, n, tol)
            d = at - G
            q = np.einsum("ijk,ij->ik", cam_R, d)
            inn = (q[:, 0] > 0) & (np.abs(q[:, 1]) * f < 0.5 * L["w"] * q[:, 0]) & (np.abs(q[:, 2]) * f < 0.5 * L["h"] * q[:, 0])
            D = np.linalg.norm(d, axis=1)
            s = np.clip((vis * w).sum(1) / np.maximum(1e-12, (front * w).sum(1)) / 0.5, 0, 1) * inn * ((2 * r * f / D >= 40) | (t["name"] == "key"))
            for side in (0.2, -0.2):                               # an arm on its way from this shoulder hides the thing from where the arm comes (a door's grip is pulled from any side: counted as it is)
                k = np.array([0.0, side, 1.35]) - at
                rows.append(s * np.clip(np.degrees(np.arccos(np.clip((-d @ k) / D / np.linalg.norm(k), -1, 1))) / 90.0, 0, 1) if bench else s)
                kind.append(bench)
    scene._pose(poses)
    if not rows:
        return None
    M = np.array(rows)
    if any(doors):                                                  # the grips together count as much as the things together (a cupboard holds thirty bottles and has two grips)
        k = np.array(kind)
        M = M * np.where(k, 1.0 / max(1, k.sum()), 1.0 / max(1, (~k).sum()))[:, None] * len(k) / 2
    best = max(((float(np.maximum(M[:, [i]], M).sum(0).max()), -i) for i in range(len(G))))
    i = -best[1]
    j = int(np.maximum(M[:, [i]], M).sum(0).argmax())
    out = [{"name": f"fixed {'left' if G[k][1] > 0 else 'right'}{' rear' if G[k][0] >= 0.9 else ' overhead'}", "at_station": G[k].tolist(), "pos": (o + G[k] @ F).round(4).tolist(),
            "quat": _quat(F.T @ cam_R[k]), "hfov_deg": L["hfov_deg"], "w": L["w"], "h": L["h"], "near": 0.02, "product": L["product"]} for k in (i, j)]
    if out[0]["name"] == out[1]["name"]:
        out[1]["name"] += " 2"
    if req.get("third"):
        out = [{**c, "mount": m} for c, m in zip(out, _mount(scene, [c["pos"] for c in out]))]
    return {"station": st, "things": len(rows) // 2, "sees": round(best[0] / 2, 1), "cameras": out}


def _opened(scene, poses, t, n=5) -> list:
    """The grip of a hinged part at n places between shut and open, each with its leaf turned along: targets with "turned": (body, its pose then).  Shut, the
    grip is in sight from the front; open, only from the hinge's side: the leaf itself hides it from everywhere else."""
    from . import locate as LO
    s, b = t.get("swing"), t.get("box")
    if not s or not b:
        return []
    c, a, p0 = np.asarray(b["c"], float), np.asarray(s["axis"], float), np.asarray(s["point"], float)
    best = None                                                     # the leaf: the body whose surface is nearest to the grip and that hangs at the hinge's line
    for i, name in enumerate(scene.bodies):
        d = np.asarray(poses[i][:3], float) - p0
        if name.rsplit("/", 1)[0] != name and float(np.linalg.norm(d - (d @ a) * a)) < 0.10 and float(np.linalg.norm(poses[i][:3] - c)) < 2.0:
            q = _placed(scene, poses, [i], N_THING)[0]
            if len(q) and (best is None or float(np.linalg.norm(q - c, axis=1).min()) < best[0]):
                best = (float(np.linalg.norm(q - c, axis=1).min()), i)
    if best is None or best[0] > 0.15:
        return []
    i, out = best[1], []
    x0 = float(s["by"][0])
    for x in np.linspace(x0, x0 + float(np.clip(s["by"][1] - x0, -OPEN_RAD, OPEN_RAD)), n):
        K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        R = np.eye(3) + math.sin(x) * K + (1 - math.cos(x)) * K @ K
        X = np.concatenate([p0 + R @ (np.asarray(poses[i][:3], float) - p0), _quat(R @ LO.quat_rot(np.asarray(poses[i][3:7], float)))]).astype(np.float32)
        out.append({"name": t["name"], "box": {"c": (p0 + R @ (c - p0)).tolist(), "ax": [(R @ np.asarray(v, float)).tolist() for v in b["ax"]], "h": b["h"]}, "turned": (i, X)})
    return out


def fixed_pair(scene, poses, req) -> list:
    """The two fixed cameras of the station the robot stands at: chosen at its first picture in this room, then the same for every program, simulator and run
    that uses this folder (fixed_<room>.json).  [] when nothing nameable stands at the station."""
    st = req.get("station")
    if not st:
        return []
    key = f"{st['name']}|{st['at'][0]:.1f},{st['at'][1]:.1f}|{round(st['yaw'] / 5.0) * 5 % 360}"
    kept = scene.__dict__.setdefault("_zoom_fixed", {})
    if key not in kept:
        f = Path(scene.path).with_name("fixed_" + Path(scene.path).stem.replace("geom_", "") + ".json") if getattr(scene, "path", None) else None
        read = lambda: json.loads(f.read_text()) if f is not None and f.exists() else {}  # noqa: E731
        all_ = read()
        if key not in all_:
            r = _place_pair(scene, poses, st, req) if req.get("names") else None      # without the table of names the choice waits for the next request
            if r is None:
                return []
            all_ = {**read(), key: r}
            if f is not None:
                tmp = f.with_suffix(f".{os.getpid()}.tmp")
                tmp.write_text(json.dumps(all_, indent=1))
                os.replace(tmp, f)
        kept[key] = all_[key]["cameras"]
    return kept[key]


def third_camera(scene, poses, req, T, cams) -> list:
    """The station's third fixed camera (request "third", RUA_THIRD_CAMERA=1): chosen the first time a named thing that stands still (a goal, a port, a grip, a valve) is in no
    camera's picture, for that thing, then kept beside the pair.  A place counts only where a camera can be fastened: at the ceiling (a pole, nothing in between), or within 0.2 m
    of a shelf, a wall or a housing; never inside a cupboard."""
    from . import locate as LO
    st = req.get("station")
    if not st or not req.get("third"):
        return []
    key = f"{st['name']}|{st['at'][0]:.1f},{st['at'][1]:.1f}|{round(st['yaw'] / 5.0) * 5 % 360}|third"
    kept, no = scene.__dict__.setdefault("_zoom_fixed", {}), scene.__dict__.setdefault("_zoom_no_third", set())
    if key in kept:
        return kept[key]
    f = Path(scene.path).with_name("fixed_" + Path(scene.path).stem.replace("geom_", "") + ".json") if getattr(scene, "path", None) else None
    read = lambda: json.loads(f.read_text()) if f is not None and f.exists() else {}  # noqa: E731
    all_ = read()
    if key in all_:
        kept[key] = all_[key]["cameras"]
        return kept[key]
    eyes = np.array([c["pos"] for c in cams], float)
    for t, p, n, w, tol in T:
        if t.get("kind") in ("item", "cap") or (key, t.get("name")) in no:
            continue
        shown = lambda E, C: [float((v * LO.in_picture(c, p) * w).sum() / max(1e-12, (fr * w).sum())) for c, fr, v in zip(C, *_seen(scene, E, 0.02, p, n, np.full(len(p), tol)))]  # noqa: E731, B023
        if max(shown(eyes, cams)) >= THIRD_SHARE:
            continue
        L = lab_cameras()
        a = math.radians(st["yaw"])
        F, o = np.array([[math.cos(a), math.sin(a), 0.0], [-math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]]), np.asarray(st["at"], float)
        G = np.array([(x, y, z) for x in L["x"] for y in L["y"] for z in L["z"] if z >= (2.0 if x < 0.1 else 1.8) or x >= 0.9])
        E, mid, r = o + G @ F, *_box(p)
        P = np.array(poses, np.float32, copy=True)
        P[_hands(scene)[1] + [int(b) for q in T if q[0].get("kind") in ("item", "cap") for b in q[0].get("bodies") or []], :3] += 100.0
        C = [{"name": "", "pos": e.tolist(), "quat": _quat(_look(e, mid)), "hfov_deg": L["hfov_deg"], "w": L["w"], "h": L["h"]} for e in E]
        now = np.array(shown(E, C))
        scene._pose(P)
        free = np.array(shown(E, C))
        inside, held = _in_storage(scene, P, E), [""] * len(E)
        for k in np.flatnonzero((free >= 0.5) & ~inside):
            held[k] = _mount(scene, E[k:k + 1])[0]
        scene._pose(poses)
        way = 0.0                                                   # an arm on its way from either shoulder, as for the pair
        for side in (0.2, -0.2):
            k, d = o + np.array([0.0, side, 1.35]) @ F - mid, E - mid
            way = way + 0.5 * np.clip(np.degrees(np.arccos(np.clip(d @ k / np.linalg.norm(d, axis=1) / np.linalg.norm(k), -1, 1))) / 90.0, 0, 1)
        fp = 0.5 * L["w"] / math.tan(math.radians(L["hfov_deg"]) / 2)
        s = np.array([bool(h) for h in held]) * np.where(free >= 0.5, 0.5 * free + 0.5 * now, 0.0) * (0.3 + 0.7 * way) * np.minimum(1.0, 2 * max(r, 0.01) * fp / np.linalg.norm(E - mid, axis=1) / CLEAR_PX)
        i = int(s.argmax())
        if s[i] <= 0.0:
            no.add((key, t.get("name")))
            continue
        name = f"third fixed {'left' if G[i][1] > 0 else 'right'}{' rear' if G[i][0] >= 0.9 else ' overhead'}"
        kept[key] = [{**C[i], "name": name, "at_station": G[i].tolist(), "mount": held[i], "near": 0.02, "product": L["product"]}]
        if f is not None:
            tmp = f.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps({**read(), key: {"station": st, "for": t.get("name"), "sees": round(float(free[i]), 2), "cameras": kept[key]}}, indent=1))
            os.replace(tmp, f)
        return kept[key]
    return []


def views(scene, poses, req) -> tuple:
    """(lock held, the bodies at `poses`) req = request() + {"robot": the robot's cameras now, "marks", "keep"?: name of the last first camera}
    -> ([camera of a cut-out, ...], [what it shows, ...], fixed cameras of this station): two, or none when no named thing has a place."""
    named = [t for t in req.get("targets") or [] if not t.get("why")][:2]
    if any(t.get("slot") for t in named):
        named = _opening(scene, poses, named, req.get("names"))
    T = [(t, *points(scene, poses, t)) for t in named]
    T = [t for t in T if len(t[1])]
    if not T:
        return [], [], 0
    fixed = fixed_pair(scene, poses, req)
    fixed = fixed + third_camera(scene, poses, req, T if fixed or req.get("no_pair") else [], [dict(c) for c in req.get("robot") or []] + fixed)      # chosen after the pair, which waits for the table of names (a station without nameable things has no pair)
    cams = [dict(c) for c in req.get("robot") or []] + fixed
    F = np.asarray(req["frame"]["R"], float)                    # rows: the action frame's x, y, z in the world
    hands = {s: _placed(scene, poses, b, N_HAND) for s, b in _hands(scene)[0].items()}

    def nearest(p):
        best = (9.9, None, None)
        for s, (q, _n, _a) in hands.items():
            if len(q):
                d = np.linalg.norm(q[:, None] - p[None, ::3], axis=2)
                k = np.unravel_index(int(d.argmin()), d.shape)
                best = min(best, (float(d[k]), s, q[k[0]]), key=lambda r: r[0])
        return best
    groups = [T]
    if len(T) == 2 and float(np.linalg.norm(_box(T[0][1])[0] - _box(T[1][1])[0])) > PAIR_M:      # far apart: the one the hands have to do with next first, the other one second
        a, b = nearest(T[0][1])[0], nearest(T[1][1])[0]
        groups = [[T[0]], [T[1]]] if (a <= b if req.get("nearest") else a > HELD_M) else [[T[1]], [T[0]]]
    outC, outI = [], []
    for g in (groups * 2)[:2]:
        if len(g) == 2 and outI and outI[0]["px_per_100mm"] * 20.0 * _box(T[0][1])[1] < SMALL_PX:      # both things in one picture leave the first one tiny (a 2 mL vial beside a litre bottle): the second picture is its own
            g = [T[0]]
        pts = np.concatenate([t[1] for t in g])
        mid, rad = _box(pts)
        thing = rad
        rad = min(rad, 0.10 if len(g) == 1 else 0.20)
        gap, side, at = nearest(pts)
        hp = hands[side] if side is not None and gap < HAND_NEAR_M else None
        if hp is not None:
            k = np.linalg.norm(hp[0] - at, axis=1) < 0.08          # the part of the hand at the thing
            hp = tuple(a[k] for a in hp)
            way = at - mid
            mid, rad = mid + 0.35 * way, max(rad, 0.5 * (rad + float(np.linalg.norm(way)))) + 0.015
        rad = max(0.05, rad + 0.01)
        sets = [(t[1], t[2], t[3], t[4]) for t in g] + ([(*hp, 0.004)] if hp is not None else [])
        pts, nrm = np.concatenate([s[0] for s in sets]), np.concatenate([s[1] for s in sets])
        tol = np.concatenate([np.full(len(s[0]), s[3]) for s in sets])
        cut = np.cumsum([0] + [len(s[0]) for s in sets])
        eyes = np.array([c["pos"] for c in cams], float)
        front, vis = _seen(scene, eyes, 0.02, pts, nrm, tol)
        best = None
        for k, c in enumerate(cams):
            from . import locate as LO
            if any(o["camera"] == c["name"] and o["of"] == [t[0].get("name") for t in g] for o in outI):
                continue
            q = LO.quat_rot(c["quat"]).T @ (mid - eyes[k])
            f = 0.5 * float(c["w"]) / math.tan(math.radians(float(c["hfov_deg"])) / 2)
            if q[0] < 0.03 or abs(q[1]) * f > 0.5 * c["w"] * q[0] or abs(q[2]) * f > 0.5 * c["h"] * q[0]:
                continue                                            # its middle is outside this camera's picture
            inn = LO.in_picture(c, pts) & vis[k]
            share = [float((inn[a:b] * s[2]).sum() / max(1e-12, (front[k, a:b] * s[2]).sum())) for a, b, s in zip(cut, cut[1:], sets)]
            D = float(np.linalg.norm(mid - eyes[k]))
            px = 2 * min(thing, 0.10) * f / D
            got = share[:len(g)]
            if outI and len(g) == 2 and outI[0]["of"] == [t[0].get("name") for t in g] and any(t[0].get("slot") for t in g):      # the second picture of the same two things: together with the first
                got = [max(a_, b_) for a_, b_ in zip(got, outI[0]["share"])]
            score = float(np.mean(got)) * min(1.0, px / CLEAR_PX) + (0.4 * share[-1] if hp is not None else 0.0) + (0.08 if not outI and c["name"] == req.get("keep") else 0.0) + 0.02 * min(1.0, px / CLEAR_PX)      # hidden from all: the nearest view
            if best is None or score > best[0]:
                best = (score, c, f, D, share, px)
        if best is None:
            continue
        _s, c, f, D, share, px = best
        whole = rad / math.sqrt(max(1e-6, D * D - rad * rad)) if D > 1.05 * rad else 1.0      # tangent of half the cut-out's angle
        n = int(np.clip(STEP_PX * round(2 * whole * f / STEP_PX), MIN_PX, MAX_PX))
        half = max(whole, 0.5 * n / f)                              # never more pixels than the camera has there
        R = _look(c["pos"], mid)
        outC.append({"name": f"zoom {len(outC) + 1}", "pos": list(c["pos"]), "quat": _quat(R), "hfov_deg": math.degrees(2 * math.atan(half)), "w": n, "h": n, "near": float(c.get("near", 0.02))})
        r2 = lambda v: [round(float(x), 2) + 0.0 for x in v]  # noqa: E731
        outI.append({"camera": c["name"], "of": [t[0].get("name") for t in g], "share": [round(s, 2) for s in share[:len(g)]], "hand": side if hp is not None else None, "hand_share": round(share[-1], 2) if hp is not None else 0.0, "dist_m": round(D, 2),
                     "right": r2(F @ -R[:, 1]), "up": r2(F @ R[:, 2]), "px_per_100mm": int(round(0.1 / D * 0.5 * n / half)), "px": n})
    keep = [k for k, o in enumerate(outI) if max(o["share"]) >= SEEN_SHARE or o["hand_share"] >= 0.1]      # a cut-out with neither the thing nor the hand in it shows a blank wall
    if len(keep) < 2:                                               # whole pictures fill up to two
        outC, outI = [dict(outC[k], name=f"zoom {n + 1}") for n, k in enumerate(keep)], [outI[k] for k in keep]
        mid = _box(np.concatenate([t[1] for t in T]))[0]
        far = lambda c: float(np.linalg.norm(np.asarray(c["pos"], float) - mid))  # noqa: E731
        for c in [c for c in cams if c["name"] == "head"][:1] + sorted(fixed, key=far) + sorted((c for c in cams if c["name"] != "head" and c not in fixed), key=far):
            if len(outC) == 2:
                break
            outC.append({**{k: c[k] for k in ("pos", "quat", "hfov_deg")}, "name": f"zoom {len(outC) + 1}", "w": MAX_PX, "h": int(MAX_PX * c["h"] / c["w"] / STEP_PX) * STEP_PX, "near": float(c.get("near", 0.02))})
            outI.append(_whole(c, T, F))
    return outC, outI, len(fixed)


def _whole(c, T, F) -> dict:
    from . import locate as LO
    R = LO.quat_rot(c["quat"])
    r2 = lambda v: [round(float(x), 2) + 0.0 for x in v]  # noqa: E731
    return {"camera": c["name"], "whole": True, "of": [t[0].get("name") for t in T], "inside": bool(any(LO.in_picture(c, t[1]).any() for t in T)), "share": [0.0] * len(T), "hand": None,
            "right": r2(F @ -R[:, 1]), "up": r2(F @ R[:, 2]), "px": MAX_PX}
