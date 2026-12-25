"""B1: the 'truth' scene graph (simulator poses in the X-Harness scene-graph schema, action frame).  Debug only, flagged.

Objects: the scene's containers (chemlab ids), the instruments, their panel keys (``<instrument>:<key>``, face point and press axis from
the gesture planner's key geometry) and their moving parts (``<instrument>:<part>``: the joint's child link).  An object is listed when
its centre is inside the named camera's frustum (no occlusion test).  Label match: the query (lower case) is a substring of the chemlab
id, the asset name, the labware kind or the key / part name - or the query is empty / '*'.
Every reply carries perception_mode 'truth'.  This is NOT perception: numbers made with it are plumbing numbers.
"""
from __future__ import annotations

import math

import numpy as np

from . import observe as OB


def _inside(cam: dict, p_world) -> bool:
    if not cam or "T_world2c" not in cam:
        return True
    T = np.asarray(cam["T_world2c"])
    pc = T[:3, :3] @ np.asarray(p_world, dtype=float) + T[:3, 3]
    if pc[2] <= 0.02:
        return False
    K = np.asarray(cam["K"])
    u = K[0, 0] * pc[0] / pc[2] + K[0, 2]
    v = K[1, 1] * pc[1] / pc[2] + K[1, 2]
    return 0 <= u <= cam["width"] and 0 <= v <= cam["height"]


OBJECT_KEYS = ("id", "label", "score", "xyz", "extent", "z_top", "yaw_deg", "major_m", "minor_m",
               "tilt_deg", "axis", "length_m")   # = rua.perception.base.OBJECT_KEYS (12-12 EF: + tilt_deg, axis, length_m)
PASS_KEYS = OBJECT_KEYS + ("kind",)      # 'kind' (container / instrument / key / part / place) only tells the formatter which
                                         # objects are points; rua.perception.truth.format_truth drops it too
ROUND_FOOTPRINT = 1.10                   # footprint long / short side under this: round (yaw = the body's own yaw, as before)


def _yaw_of(qb) -> float:
    return math.degrees(math.atan2(2 * (qb[3] * qb[2] + qb[0] * qb[1]), 1 - 2 * (qb[1] ** 2 + qb[2] ** 2)))


def body_geometry(p_w, q_w, spec: dict, Tbw) -> dict:
    """12-12 (EF-1): the scene-graph geometry of a rigid body AS IT LIES, in the detector's conventions (X-Harness
    object_scene_graph: xyz = centre, extent = axis-aligned box of the body in the action frame, z_top = its highest point, yaw_deg /
    major_m / minor_m = the principal direction and lengths of its footprint on the bench plane), plus tilt_deg (angle of the body's own
    axis from the vertical), axis (that axis, base -> top end, unit, action frame) and length_m (its size along that axis).

    spec: catalogue {radius_m, height_m, base_offset_m} (a cylinder of that radius and height whose base centre lies base_offset_m
    below the body origin along the body's own z), or with box_m = (sx, sy, sz) a box (base centre at the origin).  p_w, q_w: world pose
    (q x, y, z, w); Tbw: world -> action frame (4 x 4).  Pure numpy (unit-tested without Isaac)."""
    Tbw = np.asarray(Tbw, dtype=float)
    Rw = OB.qmat(q_w)
    Rb = Tbw[:3, :3] @ Rw                                   # body axes in the action frame
    a_w = Rw[:, 2]
    a_b = Rb[:, 2]
    box = spec.get("box_m")
    if box:
        sx, sy, sz = (float(c) for c in box)
        h = sz
        base_w = np.asarray(p_w, dtype=float)
    else:
        r = float(spec.get("radius_m") or 0.03)
        h = float(spec.get("height_m") or 0.08)
        base_w = np.asarray(p_w, dtype=float) - float(spec.get("base_offset_m") or 0.0) * a_w
    c_w = base_w + 0.5 * h * a_w
    c_b = Tbw[:3, :3] @ c_w + Tbw[:3, 3]
    if box:
        half = np.abs(Rb) @ np.array([sx / 2.0, sy / 2.0, sz / 2.0])
        loc = [np.array([ex * sx / 2, ey * sy / 2, ez * sz / 2]) for ex in (-1, 1) for ey in (-1, 1) for ez in (-1, 1)]
        pts = np.array([Rb @ v for v in loc])[:, :2]
    else:
        half = 0.5 * h * np.abs(a_b) + r * np.sqrt(np.clip(1.0 - a_b ** 2, 0.0, 1.0))
        u, v = Rb[:, 0], Rb[:, 1]
        ang = np.linspace(0.0, 2 * math.pi, 36, endpoint=False)
        ring = np.array([r * (math.cos(t) * u + math.sin(t) * v) for t in ang])
        pts = np.vstack([ring - 0.5 * h * a_b, ring + 0.5 * h * a_b])[:, :2]
    xy = pts - pts.mean(axis=0)
    vals, vecs = np.linalg.eigh(np.cov(xy.T))
    d = vecs[:, int(np.argmax(vals))]
    yaw = math.atan2(d[1], d[0])
    yaw = yaw - math.pi if yaw > math.pi / 2 else (yaw + math.pi if yaw <= -math.pi / 2 else yaw)
    uu = np.array([math.cos(yaw), math.sin(yaw)])
    along, across = xy @ uu, xy @ np.array([-uu[1], uu[0]])
    major, minor = float(along.max() - along.min()), float(across.max() - across.min())
    if major < ROUND_FOOTPRINT * max(minor, 1e-9):          # a round footprint has no principal direction: the body's own yaw
        yaw = math.radians(_yaw_of(OB.mat_quat(Rb)))
        uu = np.array([math.cos(yaw), math.sin(yaw)])
        along, across = xy @ uu, xy @ np.array([-uu[1], uu[0]])
        major, minor = float(along.max() - along.min()), float(across.max() - across.min())
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(a_w[2])))))
    return {"xyz": OB._r(c_b), "extent": [round(2.0 * float(x), 4) for x in half], "z_top": round(float(c_b[2] + half[2]), 4),
            "yaw_deg": round(math.degrees(yaw), 2), "major_m": round(major, 4), "minor_m": round(minor, 4),
            "tilt_deg": round(tilt, 1), "axis": [round(float(x), 3) for x in a_b], "length_m": round(float(h), 4)}


def shape_spec(asset: str, spec: dict) -> dict:
    """The catalogue shape of an asset for body_geometry: the LabUtopia box (size_m) when the asset is one, else the cylinder."""
    try:
        from matterix_tasks.chemlab_embodied import crosswalk as X

        u = X.labutopia_index().get(asset) if spec.get("source") == "labutopia" else None
    except Exception:  # noqa: BLE001
        u = None
    if u and u.get("size_m"):
        return dict(spec, box_m=[float(c) for c in u["size_m"]])
    return spec


def _session_container():
    """The container of the RUA verb whose /rua/truth call this is: rua.isaac.primitives.RuaSession.truth runs
    ``lambda: TruthSource(self.inner, ...).scene_graph(...)`` (on the owner thread, through its queue), so the session is the lambda's
    'self'.  Used only when TruthSource is not given ``container`` (EF-2; primitives.py may pass it directly).  None when not found."""
    import sys

    f = sys._getframe(1)
    for _ in range(12):
        if f is None:
            break
        s = f.f_locals.get("self")
        if s is not None and type(s).__name__ == "RuaSession":
            return (getattr(s, "ctx", None) or {}).get("container") or (getattr(s, "step", None) or {}).get("container")
        f = f.f_back
    return None


def cap_rule_label(st: dict) -> str:
    """'cap count 45 of 450 deg counter-clockwise seen from above (unscrewing); on the thread; gripped by the rule' (the
    cap_rule:<id> answer's label).  Pure."""
    return (f"cap count {float(st['cap_count_deg']):.0f} of {float(st['cap_needed_deg']):.0f} deg {st['cap_count_sense']}; "
            f"{'on' if st['cap_on'] else 'off'} the thread; {'gripped' if st.get('cap_gripped') else 'not gripped'} by the rule")


def place_query_loc(q: str, instruments=()) -> dict | None:
    """'place:<place>[:<position>]' -> the world location it names: {'instrument', 'slot'} when <place> is an instrument of the scene (12-13:
    a slot inside an instrument, the location form the lab records for it; before, such a query was read as a place and answered
    nothing), else {'place', 'position'}.  None when it is not a place query.  Pure."""
    parts = str(q).split(":")
    if parts[0] != "place" or len(parts) < 2 or not parts[1] or parts[1] == "None":
        return None
    if parts[1] in set(instruments or ()):
        return {"instrument": parts[1], "slot": ":".join(parts[2:]) if len(parts) > 2 else None}
    to = {"place": parts[1]}
    if len(parts) > 2:
        to["position"] = ":".join(parts[2:])
    return to


def same_loc(a: dict, b: dict) -> bool:
    """Two world locations name the same place (instrument + slot, or place + position; other keys ignored).  Pure."""
    if not isinstance(a, dict) or not isinstance(b, dict):
        return False
    if a.get("instrument") or b.get("instrument"):
        return a.get("instrument") == b.get("instrument") and str(a.get("slot")) == str(b.get("slot"))
    return a.get("place") == b.get("place") and str(a.get("position")) == str(b.get("position")) and a.get("place") is not None


def occupants(inner, loc: dict, skip=None) -> list:
    """Chemlab ids of the scene's containers that stand at loc now (the scene's location rule, executor.where), skip excluded."""
    out = []
    cid_of = getattr(inner.scene, "cid_of", {}) or {}
    for n in list(getattr(inner, "handled", []) or []):
        cid = cid_of.get(n, n)
        if skip is not None and cid == skip:
            continue
        try:
            w = inner.where(n)[0]
        except Exception:  # noqa: BLE001
            continue
        if same_loc(w, loc):
            out.append(str(cid))
    return out


class TruthSource:
    """oracle=False (always, for every program run): replies carry the detector schema only (PASS_KEYS).  oracle=True keeps the
    simulator state fields (held, root_xyz, tilt_deg, press_axis, joint, joint_value, limits, ...) for a human debugging the scene;
    it is never on during write / evolve / test (no route or config turns it on)."""

    def __init__(self, inner, oracle: bool = False, container: str | None = None):
        self.inner = inner
        self.oracle = bool(oracle)
        self._keys = {}
        # EF-2: the verb's own container (place targets are answered for it, held or not); the caller's RuaSession when not given
        self.container = container if container is not None else _session_container()

    def _match(self, queries, *names) -> list:
        qs = [str(q).strip().lower() for q in (queries or [])]
        if not qs or any(q in ("", "*") for q in qs):
            return ["*"]
        hay = [str(n).lower() for n in names if n]
        return [q for q in qs if any(q in h or h in q for h in hay)]

    def _Tbw(self):
        return OB.T_inv(OB.T_world_base(self.inner))

    def _to_world(self, p_base):
        T = OB.T_world_base(self.inner)
        return (T[:3, :3] @ np.asarray(p_base, dtype=float) + T[:3, 3]).tolist()

    def _to_base(self, p_world, q_world=None):
        Tbw = OB.T_inv(OB.T_world_base(self.inner))
        p = Tbw[:3, :3] @ np.asarray(p_world, dtype=float) + Tbw[:3, 3]
        q = None if q_world is None else OB.mat_quat(Tbw[:3, :3] @ OB.qmat(q_world))
        return p, q

    def _containers(self, queries, cam, out):
        from matterix_tasks.chemlab_embodied import crosswalk as X

        inner = self.inner
        for name in list(getattr(inner, "handled", []) or []):
            cid = inner.scene.cid_of.get(name, name)
            asset = inner.scene.assets.get(name, "")
            idx = X.labware_index().get(asset) or {}
            hit = self._match(queries, cid, asset, idx.get("kind"), idx.get("name"))
            try:
                spec = X.asset_spec(asset) if asset else {}
            except Exception:  # noqa: BLE001
                spec = {}
            self._cap(queries, cam, out, name, cid, spec)
            if not hit:
                continue
            p, q = inner.pose(name)
            pw = [float(c) for c in p]
            qw = [float(c) for c in q]
            # 12-12 (EF-1): the body as it lies (centre, axis-aligned extent, top, footprint, tilt, axis), not an upright cylinder
            g = body_geometry(pw, qw, shape_spec(asset, spec), self._Tbw())
            if not _inside(cam, self._to_world(g["xyz"])):
                continue
            out.append(dict({"id": cid, "label": hit[0] if hit[0] != "*" and not str(hit[0]).endswith("_cap") else cid, "score": 1.0}, **g,
                            kind=idx.get("kind"), asset=asset, held=bool(inner.held(name)), root_xyz=OB._r(self._to_base(pw)[0])))

    def _cap(self, queries, cam, out, name, cid, spec):
        """12-11 (round 1210_2158 part B): a container's separate cap body is an object of its own ('<cid>_cap'; the model could
        not see an unscrewed cap before - it is a body on the bench like any other)."""
        from matterix_tasks.chemlab_embodied import crosswalk as X

        inner = self.inner
        if not spec.get("cap") or f"{name}_cap" not in inner.env.scene.keys():
            return
        oid = f"{cid}_cap"
        if not self._match(queries, oid, "cap", "screw cap"):
            return
        try:
            cs = X.asset_spec(spec["cap"])
            p, q = inner.pose(f"{name}_cap")
        except Exception:  # noqa: BLE001
            return
        pw = [float(c) for c in p]
        cs = dict(cs, radius_m=float(cs.get("radius_m") or 0.02), height_m=float(cs.get("height_m") or 0.015))
        g = body_geometry(pw, [float(c) for c in q], cs, self._Tbw())          # EF-1: as it lies
        if not _inside(cam, self._to_world(g["xyz"])):
            return
        out.append(dict({"id": oid, "label": oid, "score": 1.0}, **g, kind="cap", asset=spec["cap"], held=False,
                        root_xyz=OB._r(self._to_base(pw)[0])))

    def _instruments(self, queries, cam, out):
        from matterix_tasks.chemlab_embodied import gestures as G

        inner = self.inner
        sc = inner.env.scene
        o = OB.env_origin(inner)
        for iid in sorted(getattr(inner.scene, "instruments", {}) or {}):
            try:
                art = sc[iid]
            except KeyError:
                continue
            pw = np.array([float(c) for c in OB._t(art.data.root_link_pos_w)[0]]) - o
            if self._match(queries, iid) and _inside(cam, pw):
                pb, _ = self._to_base(pw)
                out.append({"id": iid, "label": iid, "score": 1.0, "xyz": OB._r(pb), "extent": None, "z_top": None, "yaw_deg": None,
                            "major_m": None, "minor_m": None, "kind": "instrument"})
            # keys (the gesture planner's key geometry: face point + press axis, from the instrument's pose as it stands)
            try:
                targets = G._press_targets(iid)
            except Exception:  # noqa: BLE001
                targets = {}
            runner = inner.attach_gestures().runner
            for key in targets:
                if not self._match(queries, f"{iid}:{key}", key):
                    continue
                gp = self._key_plan(runner, iid, key)
                if gp is None:
                    continue
                pk = gp.meta.get("point_w")
                ax = gp.meta.get("axis_w")
                if pk is None or not _inside(cam, pk):
                    continue
                pb, _ = self._to_base(pk)
                Tbw = OB.T_inv(OB.T_world_base(inner))
                axb = (Tbw[:3, :3] @ np.asarray(ax, dtype=float)).tolist() if ax is not None else None
                fp = (gp.meta.get("footprint") or {})
                out.append({"id": f"{iid}:{key}", "label": key, "score": 1.0, "xyz": OB._r(pb), "press_axis": OB._r(axb or [0, 0, 0]),
                            "extent": None, "z_top": None, "yaw_deg": None, "major_m": fp.get("w_m"), "minor_m": fp.get("h_m"),
                            # EF-5: the panel's normal into the panel at the key (a depth camera's plane fit gives it too)
                            "axis": None if axb is None else [round(float(c), 3) for c in axb],
                            "kind": "key", "key_kind": gp.meta.get("kind")})
            # moving parts (joint child links), current joint value
            try:
                jn = list(art.joint_names)
                q = OB._t(art.data.joint_pos)[0]
                bn = list(art.body_names)
                BP = OB._t(art.data.body_link_pos_w)[0]
                for j, name in enumerate(jn):
                    ji = G.joint_info(iid, name) or {}
                    child = ji.get("child")
                    if child not in bn:
                        continue
                    part = name[:-6] if name.endswith("_joint") else name
                    if not self._match(queries, f"{iid}:{part}", part):
                        continue
                    pc = np.array([float(c) for c in BP[bn.index(child)]]) - o
                    if not _inside(cam, pc):
                        continue
                    pb, _ = self._to_base(pc)
                    out.append({"id": f"{iid}:{part}", "label": part, "score": 1.0, "xyz": OB._r(pb), "extent": None, "z_top": None,
                                "yaw_deg": None, "major_m": None, "minor_m": None, "kind": "part", "joint": name, "joint_type": ji.get("type"),
                                "joint_value": round(float(q[j]), 5),
                                "limits": ji.get("limit") or [ji.get("lower"), ji.get("upper")]})
            except Exception:  # noqa: BLE001
                pass

    def _cylinders(self, queries, cam, out):
        """12-11 (round 1210_2158 part B): a gas cylinder's valve handwheel and regulator knob as parts '<cid>:handwheel' /
        '<cid>:knob' whose yaw_deg is the part's turn about its own axis from its zero mark (the joint angle a camera reads off the
        part's marking; the valve / regulator episodes could not see how far the part had turned)."""
        inner = self.inner
        sc = inner.scene
        cyl = getattr(sc, "cylinders", {}) or {}
        if not cyl:
            return
        try:
            from matterix_tasks.chemlab_embodied import cyl_valve_head as CVH
            from matterix_tasks.chemlab_embodied import scene_more as SMO
        except Exception:  # noqa: BLE001
            return
        for cid in sorted(cyl):
            for part, key, jn in (("handwheel", "handwheel", "handwheel_joint"), ("knob", "knob", "regulator_knob_joint")):
                if not self._match(queries, f"{cid}:{part}", part, "valve" if part == "handwheel" else "regulator"):
                    continue
                try:
                    o_, yaw = sc.cylinder_pose(cid)
                    parts = SMO.cylinder_parts(cyl[cid][0])
                    c, s_ = math.cos(yaw), math.sin(yaw)
                    Rz = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
                    pw = np.asarray(o_, dtype=float) + Rz @ np.asarray(parts[key], dtype=float)
                    v = CVH.joint_value(inner, cid, part)
                except Exception:  # noqa: BLE001
                    continue
                if v is None or not _inside(cam, pw):
                    continue
                pb, _ = self._to_base(pw)
                out.append({"id": f"{cid}:{part}", "label": part, "score": 1.0, "xyz": OB._r(pb), "extent": None, "z_top": None,
                            "yaw_deg": round(math.degrees(float(v)), 1),     # the part's turn about its own axis from its zero mark
                            "major_m": float(CVH.DIAMETER_M[part]), "minor_m": None, "kind": "part", "joint": jn,
                            "joint_type": "revolute", "joint_value": round(float(v), 5),
                            "limits": [0.0, round(math.radians(720.0 if part == "handwheel" else 1800.0), 5)]})

    def _key_plan(self, runner, iid, key):
        k = (iid, key)
        if k not in self._keys:
            from matterix_tasks.chemlab_embodied import gestures as G

            try:
                self._keys[k] = G.plan("press", iid, key, lays=self.inner.scene.lays, pl=runner.placement(iid))
            except Exception:  # noqa: BLE001 - a key the planner cannot place
                self._keys[k] = None
        return self._keys[k]

    def _places(self, queries, out):
        """'place:<place>:<position>' queries: the rest point of that target for the verb's container (EF-2: the RuaSession's
        ctx container, held or not; else the held container), scene.target(...).rest_w = where the container's base centre rests
        when placed there, as truth.  No frustum filter (a target is a point, not a body)."""
        inner = self.inner
        cid = self.container                 # EF-2: the verb's container, held or not (a dropped item still has its target)
        if not cid:
            held = None
            try:
                held = inner.holding()
            except Exception:  # noqa: BLE001
                pass
            cid = inner.scene.cid_of.get(held, held) if held else None
        insts = set((getattr(inner.scene, "instruments", {}) or {}).keys())
        for q in queries or []:
            if not str(q).startswith("place:"):
                continue
            to = place_query_loc(str(q), insts)
            if to is None:
                continue
            try:
                t = inner.scene.target(dict(to), cid)
            except Exception:  # noqa: BLE001
                t = None
            if t is None:
                continue
            pb, _ = self._to_base([float(c) for c in t.rest_w])
            # scene.target(...).rest_w = where the container's BASE centre rests there (executor.where compares the body origin's x, y and
            # origin - base_offset_m in z with it); before 12-12 this said 'root frame', which is the same point only for base-anchored assets
            out.append({"id": str(q), "label": str(q), "score": 1.0, "xyz": OB._r(pb), "extent": None, "z_top": None, "yaw_deg": None,
                        "major_m": None, "minor_m": None, "kind": "place", "for": cid, "target_kind": t.kind,
                        "frame_of": "the container's base centre at rest", "world_loc": to,
                        "occupied_by": occupants(inner, to, skip=cid)})

    def _cap_rules(self, queries, out):
        """12-13: 'cap_rule:<container id>' -> the thread model's count of that container's cap as the rule holds it now (observe.
        cap_rule_state: cap_on, cap_count_deg, cap_needed_deg, cap_count_sense, cap_gripped), as a point at the cap's origin whose
        label states the count (the detector schema has no other free field; the oracle reply keeps the fields too)."""
        inner = self.inner
        for q in queries or []:
            if not str(q).startswith("cap_rule:"):
                continue
            cid = str(q).split(":", 1)[1]
            n = (getattr(inner.scene, "containers", {}) or {}).get(cid, cid)
            try:
                st = OB.cap_rule_state(inner, n)
                p, _q = inner.pose(f"{n}_cap")
            except Exception:  # noqa: BLE001 - no such container / no cap
                continue
            if st is None:
                continue
            pb, _ = self._to_base([float(c) for c in p])
            out.append(dict({"id": str(q), "label": cap_rule_label(st), "score": 1.0, "xyz": OB._r(pb), "extent": None, "z_top": None, "yaw_deg": None,
                             "major_m": None, "minor_m": None, "kind": "place"}, **{k: v for k, v in st.items() if k != "container"}))

    def _points(self, queries, cam, out):
        """12-10 (amendments PL, TL): the plug-in tube ends, the ports with a body and the hand tools, as POINT pairs (the detector schema
        has no axis): '<stub>' = the nut's front face centre, '<stub>:tube_end' = the free tube end (the axis runs between them);
        'port:<port>' = the port point (where a seated nut face sits), 'port:<port>:out' = 30 mm out along its outward direction;
        '<tool>:grip' = where the TCP is when the hand holds the tool, '<tool>:work' = its working point (tip end / spoon centre)."""
        inner = self.inner

        def add(oid, label, pw, kind):
            if not self._match(queries, oid, label) or not _inside(cam, pw):
                return
            pb, _ = self._to_base(pw)
            out.append({"id": oid, "label": label, "score": 1.0, "xyz": OB._r(pb), "extent": [0.0, 0.0, 0.0], "z_top": None,
                        "yaw_deg": None, "major_m": None, "minor_m": None, "kind": kind})
        homes = getattr(inner.scene, "stub_homes", {}) or {}
        if homes:
            try:
                from matterix_tasks.chemlab_embodied import plugin_acts_stub as PAS

                L = PAS.SPEC.STUB["tube_len_m"]
                for n in sorted(homes):
                    p, q = PAS._root_pose(inner, n)
                    z = PAS._mv(PAS._qmat(q), (0.0, 0.0, 1.0))
                    add(n, "tube end nut", list(p), "point")
                    add(f"{n}:tube_end", "free tube end", [p[i] + L * z[i] for i in range(3)], "point")
                from . import plugin_rua as PR

                for port in PR.all_ports(inner):
                    try:
                        P, nv = PAS.port_pose(inner, port)
                    except Exception:  # noqa: BLE001
                        continue
                    add(f"port:{port}", "port", list(P), "point")
                    add(f"port:{port}:out", "port outward", [P[i] + 0.03 * nv[i] for i in range(3)], "point")
            except Exception:  # noqa: BLE001 - a scene without plug-in parts
                pass
        tl = list(getattr(inner, "tool_list", []) or [])
        if tl:
            try:
                from matterix_tasks.chemlab_embodied import tools as T

                for n in tl:
                    tool = T.TOOLS[inner.scene.tool_objs[n][1]]
                    p, R = inner._tool_pose(n)
                    add(f"{n}:grip", f"{tool.name} grip", list(T.add(p, T.mat_vec(R, tool.tcp_local))), "point")
                    add(f"{n}:work", f"{tool.name} working point", list(T.add(p, T.mat_vec(R, tool.work_local))), "point")
            except Exception:  # noqa: BLE001
                pass

    def scene_graph(self, queries: list, camera: str = "scene", cameras: dict | None = None) -> dict:
        """{objects, relations, free_place_xyz, perception_mode: 'truth'}"""
        cams = cameras if cameras is not None else OB.camera_geometry(self.inner)
        cam = cams.get(camera) if camera else None
        if cam is not None and "error" in cam:
            cam = None
        objs = []
        self._containers(queries, cam, objs)
        self._instruments(queries, cam, objs)
        self._places(queries, objs)
        self._cap_rules(queries, objs)
        self._points(queries, cam, objs)
        self._cylinders(queries, cam, objs)
        if not self.oracle:
            objs = [{k: o.get(k) for k in PASS_KEYS} for o in objs]
        return {"objects": objs, "relations": [], "free_place_xyz": None, "perception_mode": "truth", "flagged": True, "camera": camera,
                "frustum_filter": cam is not None, "frame": "action (robot base)"}
