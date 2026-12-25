"""HOST2_NECK_COVER (default 0: nothing): the part of a screw-cap vessel's neck that its CLOSED cap covers does not meet the hands.

Why (lab 2, the copper and zinc standards, 247 recorded strokes of the uncap): a stroke that counts nothing is a finger of the turning hand pressing on the
BOTTLE itself with 1.7 to 12.5 N; the bottle then turns along with the hand.  With the neck as long as the real one (HOST2_CAP_HOME) that happens 2.5 times as often (16 of 128
strokes against 6 of 119) although the two forms differ only INSIDE the cap: the cap is written onto its seat every step and does not give way, so a finger tip that presses
on it stands a little inside its wall and reaches the neck behind.  No real finger touches what a closed cap covers.

Two forms.  "1", "kind" or "a,b": WHILE THE CAP IS ON (the form to train with, a hand must not go through an open bottle's neck): the covered pieces are
no colliders while the cap's rule has the cap on, or the cap stands over the mouth where that rule takes it, and plain colliders for everything, the hands too, when the cap is away (install(), a look at
every step of the cap's rule, a write only when that changes).  "always", "always:kind", "always:a,b": the plain test form: the covered pieces never meet the HANDS' links,
cap on or off (a filter written once, at the build).

What is done, at the build of the room, for the kinds named (1 = the eight kinds of cap_home.ROWS, or "kind" / "a,b"):
  * every collision piece of the body that reaches over the closed cap's rim (ROWS[kind]["seat"]) is cut there: the piece keeps what lies below, a new piece
    <name>_covered holds what lies above (same frame, same approximation, same offsets and material); a piece that lies wholly above is covered as it is;
  * "always" form only: the covered pieces get a collision filter against the links of the robot's HANDS (every rigid body with "_hand_" in its name), nothing else:
    tools, tips, other vessels, pads and the arm meet them as before.
Not changed: the drawn neck, the part of the neck below the rim, the cap, the cap's rule, mass, contents.  A piece that is not a plain stave (two layers of points) and crosses
the rim is left whole and named in the room's log.
The "always" form's limit, said plainly: its filter holds with the cap OFF as well: the fingers do not meet the upper part of an OPEN neck either.  A test form.
"""
from __future__ import annotations

import itertools
import os
import re

import numpy as np

from rua.host2 import cap_home as CH

ENV = "HOST2_NECK_COVER"
ALWAYS = "always"
EVERY = 6                   # steps of the cap's rule between two looks at where a cap that is OFF stands (the flag "on" is read every step)
_MISSING = object()
TOL_M = 1e-4
COVERED: dict = {}          # room ("/World/envs/env_0") -> [paths of the covered pieces]
HANDS: dict = {}            # room -> [paths of the hands' links]
DONE: dict = {}
_SAID: set = set()


def chosen() -> tuple:
    """The kinds the setting names: 1 = all of cap_home.ROWS; "kind" or "a,b" = only these; 0, nothing, or a name that is no kind of the table = none (said once)."""
    v = os.environ.get(ENV, "0").strip()
    if v in ("", "0"):
        return ()
    if v.startswith(ALWAYS):
        v = v[len(ALWAYS):].lstrip(":").strip() or "1"
    if v == "1":
        return tuple(CH.ROWS)
    ks = tuple(dict.fromkeys(k.strip() for k in v.split(",") if k.strip()))
    bad = [k for k in ks if k not in CH.ROWS]
    if bad or not ks:
        if v not in _SAID:
            _SAID.add(v)
            print(f"[host2] neck cover: {ENV}={v}: {bad} is no kind of the table {sorted(CH.ROWS)}: nothing done", flush=True)
        return ()
    return ks


def on() -> bool:
    return bool(chosen())


def by_state() -> bool:
    """The form that holds only while the cap is on (every value but the "always" ones)."""
    return on() and not os.environ.get(ENV, "0").strip().startswith(ALWAYS)


def cut(points, z):
    """Pure.  points (n x 3, the body's frame) of one piece, z the height of the cut.  -> ("below", None, None): nothing reaches over z; ("above", None, None): all of it lies
    over z; ("cut", lower, upper): a stave of two layers, both arrays in the ORDER of `points` (lower: the top layer brought down to z along its own edges, upper: the bottom
    layer brought up); ("whole", None, None): crosses z and is no plain stave."""
    P = np.array(points, float)
    lo, hi = float(P[:, 2].min()), float(P[:, 2].max())
    if hi <= z + TOL_M:
        return "below", None, None
    if lo >= z - TOL_M:
        return "above", None, None
    bot, top = np.abs(P[:, 2] - lo) < TOL_M, np.abs(P[:, 2] - hi) < TOL_M
    if not (bot | top).all() or bot.sum() != top.sum():
        return "whole", None, None
    ib, it = np.where(bot)[0], np.where(top)[0]
    D = np.hypot(P[it, None, 0] - P[None, ib, 0], P[it, None, 1] - P[None, ib, 1])      # top point x bottom point, seen from above
    if len(it) <= 6:                               # the stave's edges: the pairing with the least way in all (a leaning stave too)
        best = min(itertools.permutations(range(len(ib))), key=lambda q: sum(D[a, q[a]] for a in range(len(it))))
    else:                                          # many points: each top point with the nearest bottom point not yet taken
        best, used = [], set()
        for a in range(len(it)):
            j = next(int(j) for j in np.argsort(D[a]) if int(j) not in used)
            used.add(j)
            best.append(j)
    mate = {int(it[a]): int(ib[best[a]]) for a in range(len(it))}
    t = (z - lo) / (hi - lo)
    lower, upper = P.copy(), P.copy()
    for i, j in mate.items():
        c = P[j] + t * (P[i] - P[j])
        c[2] = z
        lower[i], upper[j] = c, c
    return "cut", lower, upper


def room_of(path) -> str:
    m = re.match(r"^(.*?/env_\d+)(/|$)", str(path))
    return m.group(1) if m else ""


def cover(stage, root, kind) -> dict:
    """The body at `root` (a kind of cap_home.ROWS): its collision pieces cut at the closed cap's rim; -> what was done, with the paths of the covered pieces."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt

    z = float(CH.ROWS[kind]["seat"])
    top = stage.GetPrimAtPath(root)
    inv = np.linalg.inv(np.array(UsdGeom.Xformable(top).ComputeLocalToWorldTransform(Usd.TimeCode.Default())))
    out = {"kind": kind, "rim_mm": round(1e3 * z, 1), "cut": 0, "above": 0, "whole": [], "covered": []}
    todo = []
    for p in Usd.PrimRange(top):
        if not p.IsA(UsdGeom.Mesh) or "PhysicsCollisionAPI" not in p.GetAppliedSchemas() or p.GetName().endswith("_covered"):
            continue
        pts = UsdGeom.Mesh(p).GetPointsAttr().Get()
        if pts is None or not len(pts):
            continue
        M = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())) @ inv       # the piece in the body's frame (row vectors)
        how, lower, upper = cut((np.c_[np.array(pts, float), np.ones(len(pts))] @ M)[:, :3], z)
        if how != "below":
            todo.append((p, M, how, lower, upper))
    for p, M, how, lower, upper in todo:
        if how == "whole":
            out["whole"].append(p.GetName())
            continue
        if how == "above":
            out["above"] += 1
            out["covered"].append(str(p.GetPath()))
            continue
        back = np.linalg.inv(M)
        loc = lambda Q: Vt.Vec3fArray([Gf.Vec3f(*[float(v) for v in q]) for q in (np.c_[Q, np.ones(len(Q))] @ back)[:, :3]])      # noqa: E731
        m = UsdGeom.Mesh(p)
        new = UsdGeom.Mesh.Define(stage, p.GetPath().GetParentPath().AppendChild(p.GetName() + "_covered"))
        q = new.GetPrim()
        for a in p.GetAttributes():                     # the same piece once more: frame, faces, approximation, offsets, purpose
            if a.HasAuthoredValue() and a.GetName() not in ("points", "extent"):
                q.CreateAttribute(a.GetName(), a.GetTypeName(), a.IsCustom(), a.GetVariability()).Set(a.Get())
        for s in p.GetAppliedSchemas():
            if s not in q.GetAppliedSchemas():
                q.AddAppliedSchema(s)
        for r in p.GetRelationships():
            if r.GetName() != "physics:filteredPairs" and r.GetTargets():
                q.CreateRelationship(r.GetName(), r.IsCustom()).SetTargets(r.GetTargets())
        new.GetPointsAttr().Set(loc(upper))
        m.GetPointsAttr().Set(loc(lower))
        for mesh, Q in ((m, lower), (new, upper)):
            L = np.array(loc(Q), float)
            if mesh is new or mesh.GetExtentAttr().HasAuthoredValue():
                mesh.CreateExtentAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*[float(v) for v in L.min(0)]), Gf.Vec3f(*[float(v) for v in L.max(0)])]))
        out["cut"] += 1
        out["covered"].append(str(q.GetPath()))
    return out


def link(stage, room) -> int:
    """The covered pieces of `room` filtered against the hands' links of the same room (written anew each time: both lists may still grow); -> pairs."""
    from pxr import Sdf, UsdPhysics

    hands = [Sdf.Path(h) for h in HANDS.get(room, [])]
    n = 0
    for c in COVERED.get(room, []):
        p = stage.GetPrimAtPath(c)
        if not p.IsValid():
            continue
        UsdPhysics.FilteredPairsAPI.Apply(p).CreateFilteredPairsRel().SetTargets(hands)
        n += len(hands)
    return n


def hands_spawned(root, stage) -> dict:
    """The robot at `root` stands on the stage: its hands' links are remembered and the covered pieces of its room filtered against them."""
    from pxr import Usd, UsdPhysics

    room = room_of(root)
    names = [str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath(str(root))) if p.HasAPI(UsdPhysics.RigidBodyAPI) and "_hand_" in p.GetName()]
    HANDS[room] = sorted(set(HANDS.get(room, []) + names))
    out = {"hand_links": len(HANDS[room]), "covered_pieces": len(COVERED.get(room, [])), "pairs": 0 if by_state() else link(stage, room)}
    print(f"[host2] neck cover: hands of {root}: {out}", flush=True)
    return out


class RepairPart:
    """host2's entry in the build's part list, AFTER cap_home's (the neck may have been lengthened first) and before the parts that write a collider's final offsets."""
    ON_SPAWN_KINDS = ("objects",)

    @staticmethod
    def on_spawn(prim_path, cfg, kind, tags):
        k = CH.kind_of(getattr(cfg, "usd_path", None))
        if k is None or k not in chosen():
            return
        import isaaclab.sim as sim_utils
        from pxr import Sdf, UsdPhysics

        stage = sim_utils.get_current_stage()
        for root in sim_utils.find_matching_prim_paths(prim_path) or [prim_path]:
            top = stage.GetPrimAtPath(str(root))
            if not top.IsValid() or top.GetAttribute("host2:neck_cover").IsValid():
                continue
            if top.IsInstance():                                        # pieces inside an instance cannot be written: a plain prim first
                top.SetInstanceable(False)
            body = top if top.HasAPI(UsdPhysics.RigidBodyAPI) else next((c for c in top.GetChildren() if c.HasAPI(UsdPhysics.RigidBodyAPI)), top)
            d = cover(stage, str(body.GetPath()), k)
            room = room_of(root)
            COVERED[room] = sorted(set(COVERED.get(room, []) + d["covered"]))
            d["pairs"] = 0 if by_state() else link(stage, room)          # the filter against the hands: only in the "always" form
            DONE[str(root)] = {a: (len(b) if a == "covered" else b) for a, b in d.items()}
            top.CreateAttribute("host2:neck_cover", Sdf.ValueTypeNames.String, True).Set(k)
            print(f"[host2] neck cover: {root}: {DONE[str(root)]}", flush=True)


def covers(sem, e) -> bool:
    """The cap of this rule stands on its vessel: screwed on, or off and over the mouth where the cap's rule takes it (its own zone: capture_radial_m beside the seat's
    axis, up to capture_axial_m over the seat).  Only there is a cap written onto the axis, and only a written cap lets a finger stand inside its wall."""
    if bool(sem.on[e]):
        return True
    cap = getattr(sem, "_cap", None)
    if cap is None:
        return False
    p, q = sem.seat_pose_w()
    x, y, z, w = [float(v) for v in q[e].tolist()]                                          # (x, y, z, w), as cap_thread._up reads it
    k = (2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y))        # the seat's axis
    cp = cap.data.root_link_pos_w
    d = [float(a) - float(b) for a, b in zip((cp.torch if hasattr(cp, "torch") else cp)[e].tolist(), p[e].tolist())]
    along = sum(a * b for a, b in zip(d, k))
    across = sum((a - along * b) ** 2 for a, b in zip(d, k)) ** 0.5
    return across < float(sem.cfg.capture_radial_m) and -0.005 < along < float(sem.cfg.capture_axial_m)          # the zone in which the rule may write the cap onto the axis


def switch(stage, paths, solid: bool) -> int:
    """The covered pieces: colliders (solid) or not; -> how many were written."""
    from pxr import UsdPhysics

    n = 0
    for c in paths:
        p = stage.GetPrimAtPath(c)
        if p.IsValid():
            UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr().Set(bool(solid))
            n += 1
    return n


class Row:
    """One cap's rule with its vessel's covered pieces: after every step of the rule, the pieces follow the cap."""

    def __init__(self, sem, e, paths, stage, name):
        self.sem, self.e, self.paths, self.stage, self.name = sem, e, list(paths), stage, name
        self.had = sem.__dict__.get("step", _MISSING)
        self._step = sem.step
        self.covered, self.near, self.k, self.changes, self.said = None, False, 0, 0, 0

    def step(self):
        r = self._step()
        try:
            c = bool(self.sem.on[self.e])
            if not c:
                if self.k % EVERY == 0 or self.covered is None:
                    self.near = covers(self.sem, self.e)
                self.k += 1
                c = self.near
            else:
                self.k = 0
            if c != self.covered:
                n = switch(self.stage, self.paths, not c)
                self.covered, self.changes = c, self.changes + 1
                if self.changes <= 8:
                    print(f"[host2] neck cover: {self.name}: the cap {'covers the neck: ' + str(n) + ' pieces are no colliders' if c else 'is away: ' + str(n) + ' pieces are colliders again'}", flush=True)
        except Exception as x:          # the cap's rule must never fail by this
            if self.said < 2:
                self.said += 1
                print(f"[host2] neck cover: {self.name}: {type(x).__name__}: {x}", flush=True)
        return r


def install(scene, sems, e: int) -> list:
    """sems: the ScrewCaps of the open session, after every other wrapper of their step; -> the rows (for uninstall)."""
    if not by_state():
        return []
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    rows = []
    for sem in sems:
        cap = str(sem.cfg.cap)
        name = cap[:-4] if cap.endswith("_cap") else None
        try:
            root = str(scene[name].cfg.prim_path).replace("env_.*", f"env_{e}").replace(".*", str(e)) if name else None
        except Exception:
            root = None
        paths = [c for c in COVERED.get(room_of(root), []) if c.startswith(root + "/")] if root else []
        if not paths:
            continue
        r = Row(sem, e, paths, stage, name)
        sem.step = r.step
        rows.append(r)
    print(f"[host2] neck cover: while the cap is on: {len(rows)} vessels {[r.name for r in rows][:12]}", flush=True)
    return rows


def uninstall(rows) -> None:
    """before the other wrappers are taken off; the pieces are colliders again"""
    for r in rows or []:
        try:
            switch(r.stage, r.paths, True)
        except Exception:
            pass
        if r.had is _MISSING:
            r.sem.__dict__.pop("step", None)
        else:
            r.sem.step = r.had
