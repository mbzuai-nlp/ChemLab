"""One adapter per two-handed body: the only body-specific code of host2.  Everything here calls the body pack's own code
(rua/bodies/<body>/session.py, spec.py, sim/cfg.py); nothing of a body's behaviour is changed.

An adapter answers:
  physics_dt           the physics step the body's session was verified at (host2 runs the lab at that rate)
  articulation_cfg(p)  the body's Isaac Lab ArticulationCfg standing at world point p = (x, y, floor z)
  after_spawn(path)    what the pack does to the spawned prim before the simulation starts (contact reporting, pelvis hold ...)
  make_session(...)    the body's Session on the scene's articulation
  place(ses, x, y, z_floor, yaw, station)   the episode start: the body standing there (the scene's business, not a primitive)
  hold(ses, n)         n physics steps with every target held (the read-out's still hold)
  fingertip_w(ses, hand, finger)  world position of a straight fingertip's end (what a press puts on a key)
  hand_points_w(ses)   world positions of the hand / wrist / finger links (the collateral tracker's 'hand')
  grasp_w(ses, hand)   world position of the hand's grasp point
  holding(ses, hand)   the scene object the hand holds by contact (thumb + one finger, nothing else carrying it), or None
  opening(ses, hand)   the hand's opening (m)
"""
from __future__ import annotations

import contextlib
import math
import os
import types

import numpy as np

from rua.bodies._twohand.worldcontact import hands_collide, own_contacts, solid_pair

NAMES = ("unitree_g1d_dex3", "unitree_h2plus")
SIDES = ("left", "right")


def _np(v):
    if hasattr(v, "torch"):
        v = v.torch
    if hasattr(v, "detach"):
        return v.detach().cpu().numpy()
    return np.asarray(v)


def narrow_self_collision(path, stage, solid):
    """The articulation at path collides with itself only in the pairs of links for which solid(a, b): every other pair is filtered.  To be called before the simulation starts,
    with self-collision switched on in the articulation's cfg.  {"solid": pairs left, "filtered": pairs taken out}.
    The filter sits on the links' own collision shapes: a filter on a link reaches everything below it in the stage, and a robot whose links are nested (left hand under left arm under
    torso) then loses the pair hand / hand with the pair shoulder / hand.  Shapes inside an instance cannot carry it: their instance is opened."""
    from pxr import Usd, UsdPhysics

    root = stage.GetPrimAtPath(path)
    for p in list(Usd.PrimRange(root, Usd.TraverseInstanceProxies())):
        if p.HasAPI(UsdPhysics.CollisionAPI) and p.IsInstanceProxy():
            q = p
            while q.IsInstanceProxy():
                q = q.GetParent()
            q.SetInstanceable(False)
    shapes = {}
    for p in Usd.PrimRange(root):
        if p.HasAPI(UsdPhysics.CollisionAPI):
            q = p
            while q and not q.HasAPI(UsdPhysics.RigidBodyAPI):
                q = q.GetParent()
            if q:
                shapes.setdefault(q.GetName(), []).append(p)
    names, n_solid, n_off = sorted(shapes), 0, 0
    for i, a in enumerate(names):
        off = [b for b in names[i + 1:] if not (solid(a, b) or solid(b, a))]
        n_solid += len(names) - i - 1 - len(off)
        n_off += len(off)
        for p in shapes[a] if off else ():
            rel = UsdPhysics.FilteredPairsAPI.Apply(p).CreateFilteredPairsRel()
            for b in off:
                for q in shapes[b]:
                    rel.AddTarget(q.GetPath())
    return {"solid": n_solid, "filtered": n_off}


class _ArtView:
    """The scene's Articulation with cfg.prim_path resolved to this env's prim (the scene's cfg keeps the regex '/env_.*/', which the
    body sessions read with stage.GetPrimAtPath)."""

    def __init__(self, art, path):
        self._art = art
        self.cfg = types.SimpleNamespace(prim_path=path)

    def __getattr__(self, k):
        return getattr(self._art, k)


def things_in(f, sc, names, kept=None) -> np.ndarray:
    """[n] bool: which things of a picture (finder.picture's scene) are one of names.  f.thing for each of up to 9000 shapes compares its path with every name of the room: 35 of the 42 s of a
    line about a rack in lab 4's storage (profile); here each path is asked once (kept: the answers so far, for more pictures of one room)."""
    from rua.host2 import syringe_plunger as SPL
    kept, out, names = {} if kept is None else kept, np.zeros(sc.n, bool), set(SPL.with_own(tuple(names)))      # a syringe's plunger goes with it
    for k in range(sc.n):
        i = sc.ids[k]
        key = i if isinstance(i, str) else sc.room.name(i)
        if key not in kept:
            kept[key] = f.thing(sc, k)
        out[k] = kept[key] in names
    return out


def open_runs(shape, openings, tried) -> str:
    """'pinch open 40 mm (value -0.37) or 100 to 126 mm (value 0.59 to 1.00)': the openings (m) of a shape that were tried and are clear; neighbours in the list of the tried ones (mm) are one range, one between
    them that is not clear parts it (HOST2_OPEN_GAPS=1)."""
    ok = {int(round(1e3 * o)) for o in openings}
    mm, most, runs = sorted(ok | {int(round(t)) for t in tried}), float(tried[-1]), []
    for i, m in enumerate(mm):
        if m in ok:
            if runs and i and mm[i - 1] in ok:
                runs[-1][1] = m
            else:
                runs.append([m, m])
    val = lambda m: f"{min(1.0, 2.0 * m / most - 1.0):.2f}"  # noqa: E731
    return f"{shape} open " + " or ".join(f"{lo} mm (value {val(lo)})" if lo == hi else f"{lo} to {hi} mm (value {val(lo)} to {val(hi)})" for lo, hi in runs)


class HandBody:
    """The body-neutral hand interface (no rule or bridge names or special-cases a robot; a new body only implements this).
    Every bridge of host2 (session.py, scene.py, host.py) asks the body through these methods and nothing else; each body adapter
    implements the body-specific ones once, from its own pack.  Frames: world unless named 'action' (the body's action frame).

      hands(ses)                       the hands this body has, e.g. ('left', 'right')
      grasp_w(ses, hand)               world position of where the hand holds: for the current hand shape, the centre between the
                                       digits that close on an object, from the live finger poses (body data from the body pack)
      grasp_pose_w(ses, hand)          (position, rotation 3x3, roll axis) of the grasp frame, world; roll axis = the unit axis the hand
                                       turns about under wrist roll
      turn_angle(ses, hand, axis_w, R0)  the hand's turn (rad) about axis_w since the grasp rotation R0 (generic, from grasp_pose_w)
      holding(ses, hand)               the scene object the body's own hold rule says this hand holds, or None
      gripped(ses, hand)               the object the hand closes on by the body's own grip rule (may still stand on something), or None
      bears(ses, hand, obj)            the hand grips obj and carries the greater part of its weight (what pushes it up from anything but the robot is less than half of it)
      opening(ses, hand)               the hand's opening (m)
      hand_command(ses, hand)          the last hand command the body ran: {'shape': ..., 'value': ...}
      hand_link_paths(ses, hand)       prim paths of this hand's links (contact views, welds)
      finger_link_paths(ses)           prim paths of every finger link of every hand
      contact_n(ses, hand, obj)        contact force (N) between this hand's links and scene object obj (0.0 when not watched)
      watched_objects(ses)             the scene objects the body's contact sensing covers now
      set_contact_namer(ses, fn)       how the body's contact reports name a prim path (fn(path) -> scene key or None; None resets)
      hand_points_w(ses), fingertip_w(ses, hand, finger)   hand points (collateral tracker), a finger's tip (press end)
      fingertip_palm_w(ses, hand, finger)                 optional palm-based tip (debug), None by default
      to_action / from_action / dir_to_action(ses, v)        world <-> action frame
      observe(ses), act(ses, a), hold(ses, n_physics_steps)   the body's own state, controls and still hold
      validate_action(a)               the body's action contract applied to an action
      actuate_motion(ses, a, n)        the hand's motion for an actuate of n physics steps (default: hold still)
      close_action(hand)               the hand's own close command (until the fingers stop)
      place, frame_from_front, make_session, articulation_cfg, after_spawn, rewatch, physics_dt, v_default, spec, name
      base_xy_yaw(ses), body_art(ses), body_path(ses)      room scene: the base's floor pose, articulation, prim path
      walk_pose(ses, carry), ready_pose(ses, carry, low, restore, moved)   optional: the arms' pose for a walk the driver makes itself, and
                                       where the hands wait at the station afterwards; without them the body's own tuck is used
      take(ses, name, grip, write, watch)   optional: a recorded grip of an item (rua/bodies/<body>/grips.json) set in one step, held by the
                                       fingers alone from then on; without it the helper keeps the item of a pick that did not come about
      act_routed(ses, a, own)          room scene: a base action walked through the room's aisles (room/route.py), else own(ses, a)
      self_contacts(ses)               where the body presses on itself (one arm on the other, a hand on the torso), when its parts are solid for each other
    """

    def hands(self, ses=None):
        return tuple(self.HANDS)

    @property
    def default_hand(self):
        return self.DEFAULT_HAND

    def self_contacts(self, ses):
        """12-22: [{hand, part: hand / forearm, on: 'the right hand', n: N, links: {link: N}}] of the last physics step, strongest first; None: this body's parts pass through each other."""
        wc = getattr(ses, "wc", None)
        return own_contacts(wc.pairs()) if wc is not None and getattr(wc, "hands", False) else None

    def part_forces_w(self, ses, hand, name):
        """12-22: {a digit's name or 'palm': the force (N, world axes) between that part of the hand and the named object} at this physics step.
        None: this body's parts do not feel it."""
        return None

    def turn_angle(self, ses, hand, axis_w, R0):
        """Turn (rad, right-handed about axis_w) of the grasp frame since rotation R0: the angle of R R0^T about axis_w (swing removed)."""
        _p, R, _ax = self.grasp_pose_w(ses, hand)
        D = np.asarray(R, float) @ np.asarray(R0, float).T
        k = np.asarray(axis_w, float)
        k = k / max(1e-12, float(np.linalg.norm(k)))
        return _twist(D, k)

    def mouth_w(self, ses, hand):
        """12-22: where a thing has to stand for this hand's fingers to close on it, as the hand is now: grasp_w for a shape that closes;
        a body whose flat open hand reports its palm point there says here where the open fingers and the thumb would meet."""
        return self.grasp_w(ses, hand)

    def pairs_w(self, ses, hand):
        """12-22: [(a, b)] world points: the ends of every two digits that close towards each other; a thing the hand can close on stands between
        two of them.  [] for a body that does not say."""
        return []

    def openings(self, ses, hand, poses, tried=None, whole=False):
        """12-22: poses = {shape: (xyz, R)} of the hand frame (action frame): {shape: [openings (m), of a few tried, with which the hand would stand
        clear of everything there]}; nothing moves.  tried: {shape: (mm, ...)} instead of TRIED_MM.  None: this body does not say."""
        return None

    def gap_at(self, ses, hand, xyz, R):
        """with the hand frame at xyz, turned R (action frame), the fingers as they are now: the least gap (m; below 0: an overlap) between this hand with its wrist and what stands in the room; nothing
        moves, no way there is looked for.  None: the arm does not get there, or this body does not say."""
        return None

    def stand_look(self, ses, hand, shape, open_m, deep=None):
        """openings(whole=True) for many places of one hand, open so far in one shape, with one picture of the room (the picture is five sixths of an answer): an object with
        hand(xyz [n], Rs [n]) -> [n] bool: has that hand alone room there (no arm asked, all places at one go), and whole(xyz, R) -> bool: does the arm get there, and has the whole robot room then.
        xyz, R: the hand frame, action frame.  Good for as long as nothing moves.  None: this body does not say.  deep: let so much overlap (m) of the hand alone pass instead of the refusing check's 4 mm."""
        return None

    def low_clear(self, ses, hand, xy, zs, rows, wide_m, skip=(), opens=None, over=False):
        """12-22: how low this hand gets straight from above at xy (action frame): rows = [(shape, its grip point in the hand frame, R of the hand frame)], zs = heights
        of the grip point, highest first -> for each row the lowest height down to which the hand, open and while it closes to wide_m, touches nothing but the things named in
        skip (None: not even at the first).  opens: {shape: how far it is open on the way down (m)}, for the shapes not in it all the way.  over=True: the things of skip count too, for the palm and
        the first links of the fingers (what is to be between the finger ends must not press into them).  The body's links against the room as they are; nothing moves.  None: this body does not say."""
        return None

    def hand_room(self, ses, hand, shape, open_m, R, grip, xyz, pics=None):
        """(HOST2_BESIDE_ROOM; skills/_beside_room.py): the air (m, at most 0.02; below 0: inside) round this hand alone, in `shape` open open_m, turned R (action frame), its grip
        point (grip: in the hand frame) at each of xyz (n, 3).  None: this body does not say."""
        return None

    @staticmethod
    def cap_room(rc) -> tuple:
        """12-23 (HOST2_CAP_PALM_ROOM=1; labtask/assist.py _hand_room): the room a hand needs that takes a cap of radius rc lying on a surface from above: (half the width of the fingers on one side,
        m; the sides (1, -1) on which the hand is not the same: one of them must do; rows of (places along the hand from the cap's middle, + = where the fingers point, places across it, the height
        over the cap's foot above which nothing may stand there)).  Here the first body's (measured on a grip from above, 12-23: palm 116 mm, wrist 126 .. 193 mm over the cap's foot,
        51 .. 135 mm behind it, 90 mm wide; its two fingers 57 mm apart)."""
        across = (-0.045, -0.0225, 0.0, 0.0225, 0.045)
        return (0.036 if rc > 0.022 else 0.018), (1.0,), (((-0.13,), across, 0.11), ((-0.09, -0.05, -0.01, 0.03), across, 0.085))

    def reaches(self, ses, hand, xyz, R):
        """12-22: can the joints (arm, column, waist) bring this hand to xyz with the hand frame's rotation R (action frame, the point the body's
        move places)?  The body's own solver, nothing in the way counted, nothing moves.  None: this body does not say."""
        return None

    def fingertip_palm_w(self, ses, hand, finger):
        """Optional: a body's older palm-based fingertip point (debug route /rua/x/tips); None when the body has none."""
        return None

    def actuate_motion(self, ses, a, n):
        """What the body's hand does for an actuate of n physics steps (the tool's mechanism itself is the scene's tool rule): by
        default the body holds still (hold); a body whose hand works the mechanism moves it (G1-D: the thumb stroke).  -> dict."""
        self.hold(ses, n)
        return {}

    def validate_action(self, a):
        from rua.bodies._twohand import contract as TC

        return TC.validate_action(a, self.spec)

    def close_action(self, hand):
        """The hand's own close: the power grasp driven until the fingers stop (twohand contract: value -1)."""
        return {"control": "hand", "hand": hand, "shape": "power", "value": -1.0}

    def set_contact_namer(self, ses, fn):
        ses.name_of_path = fn

    def act_routed(self, ses, a, own):
        """Room scene (HOST2_SCENE=room:<lab>, rua/host2/room/route.py): a base to a room station is driven through the aisles as a
        sequence of the body's own base moves; every other control, and every control in the zone lab, is the body's own act."""
        from rua.host2 import room as _R

        if not isinstance(a, dict) or a.get("control") != "base" or a.get("keep_hands") or _R.active() is None:      # (keep_hands, a step where it stands, driven by the body itself)
            return own(ses, a)
        from rua.host2 import scene as SC
        from rua.host2.room import route as RT

        inner = SC.STATE.get("inner")
        if inner is None:
            return own(ses, a)
        if a.get("station") in (SC.room_stations(inner) or {}):          # the arms come in first (what tuck does), so the way is
            self.arms_in(ses)                                            # measured for the body as it will walk; a failure is said by base itself
        if not SC.STATE.get("body_radius_info"):
            m = RT.measure_radius(self, ses)
            SC.STATE["body_radius"], SC.STATE["body_radius_info"] = m["radius_m"], m
        _room, occ = SC.room_nav()
        table = SC.room_stations(inner)
        fp, r = SC.body_footprint(), SC.body_radius()
        if fp is not None:                    # 12-21 round 3 (R5): the walking footprint covers the body as it stands now (tucked arms,
            try:                              # a carried item: route.measure_radius's body-frame box) as well as the Spec box
                m = RT.measure_radius(self, ses)
                b = m["box_body_m"]
                if b[0] < b[1]:
                    fp = (min(fp[0], b[0]), max(fp[1], b[1]), min(fp[2], b[2]), max(fp[3], b[3]))
                    r = max(r, max(-fp[2], fp[3]) + SC.PATH_MARGIN_M)
                SC.STATE["walk_box"] = {"box_body_m": [round(v, 4) for v in fp], "measured": m}
            except Exception as exc:  # noqa: BLE001
                SC.STATE["walk_box"] = {"error": f"{type(exc).__name__}: {exc}"}
        return RT.walk(self, ses, a, occ=occ, radius=r, table=table, to_room=lambda xy: SC.to_room_xy(inner, xy), act=own,
                       footprint=fp, env=getattr(inner, "env", None))

    def arms_in(self, ses):
        """bring the arms to the carry pose before the base moves; a body without it does nothing (its base refuses)."""
        return None

    def contact_namer(self, ses):
        return getattr(ses, "name_of_path", None)


def _twist(D, k):
    """Angle (rad) of the twist of rotation D about unit axis k (swing-twist decomposition)."""
    tr = float(np.trace(D))
    w = math.sqrt(max(0.0, 1.0 + tr)) / 2.0
    if w > 1e-6:
        v = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]]) / (4.0 * w)
    else:                                     # 180 deg: axis from the largest diagonal
        i = int(np.argmax(np.diag(D)))
        j, m = (i + 1) % 3, (i + 2) % 3
        v = np.zeros(3)
        v[i] = math.sqrt(max(0.0, 1.0 + D[i, i] - D[j, j] - D[m, m])) / 2.0
        v[j] = (D[j, i] + D[i, j]) / (4.0 * v[i])
        v[m] = (D[m, i] + D[i, m]) / (4.0 * v[i])
    return 2.0 * math.atan2(float(v @ k), w)


def _place_base(self, ses, a, act, carry):
    """Room scene, HOST2_WALK_PLACE=1 (a training walk is not driven): the body's own base control a with the base
    placed at the control's goal in one step (the body pack's Session reads base_place; the control's own refusals stay).
    carry(root_before, root_after, held) moves what the hands hold by the same rigid motion (rua/host2/room/carry.py).
    -> the act result."""
    ses.base_place, ses.on_place = True, carry
    try:
        return act(ses, a)
    finally:
        ses.base_place, ses.on_place = False, None


class G1D(HandBody):
    name = "unitree_g1d_dex3"
    HANDS = SIDES
    DEFAULT_HAND = "right"               # the hand a rule asks about when no point picks one

    def __init__(self):
        from rua.bodies.unitree_g1d_dex3 import session as SM
        from rua.bodies.unitree_g1d_dex3 import spec as S

        self.SM, self.S = SM, S
        self.physics_dt = float(S.DT)
        self.stand_z = float(S.FLOOR_BELOW_ORIGIN_M) + float(S.BASE_HOVER_M)     # the carried base hovers (session.py, Unitree's method)
        self.front_x = float(S.CHASSIS_FRONT_X_M)
        self.v_default = float(S.BASE_V_DEFAULT_M)
        self.spec = S.SPEC

    def articulation_cfg(self, p):
        cfg = self.SM.Session.robot_cfg(prim_path="/World/Robot", pos=(float(p[0]), float(p[1]), float(p[2]) + self.stand_z))
        if hands_collide(self.S.HANDS_COLLIDE):
            cfg.spawn.articulation_props.enabled_self_collisions = True      # narrowed to the pairs of solid() in after_spawn
        return cfg

    @staticmethod
    def solid(a, b):
        """The pairs of links that meet when HOST2_HANDS_COLLIDE is on: one arm from the elbow down against the other's, a hand against the torso and the head."""
        return solid_pair(a, b)

    def after_spawn(self, path, stage):
        out = {"contact_links": self.SM.Session.enable_contact_reports(path, stage)}
        if hands_collide(self.S.HANDS_COLLIDE):
            out["hands_collide"] = narrow_self_collision(path, stage, self.solid)
        return out

    def make_session(self, sim, robot, path, *, stations, objects, station, floor_z, log):
        return self.SM.Session(sim, _ArtView(robot, path), stations=stations, objects={n: p for n, (_a, p) in objects.items()},
                               station=station, floor_z=floor_z, log=log)

    def root_pose(self, x, y, z_floor, yaw):
        """World root pose (x, y, z, qx, qy, qz, qw) of the chassis whose action frame origin is (x, y) on the floor, facing yaw."""
        return [x, y, z_floor + self.stand_z, 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]

    def frame_from_front(self, ox, oy, u, v, yaw=0.0, direction=(0.0, -1.0)):
        """Action-frame origin (x, y) of the body whose chassis front is v m before the station's front line at u (facing yaw)."""
        f = (math.cos(yaw), math.sin(yaw))
        return ox + u * direction[0] - (v + self.front_x) * f[0], oy + u * direction[1] - (v + self.front_x) * f[1]

    def place(self, ses, x, y, z_floor, yaw, station):
        ses.reset(root_pose=self.root_pose(x, y, z_floor, yaw), station=station)

    def hold(self, ses, n):
        ses._step(int(n))

    def actuate_motion(self, ses, a, n):
        """actuate (12-21 body2): the holding hand's thumb pushes on what it touches and comes back over the n steps
        (Session.thumb_stroke); the index and middle fingers keep their targets."""
        return {"thumb_stroke": ses.thumb_stroke(a["hand"], n)}

    def finger_link_paths(self, ses):
        return sorted({ses.link_path[n] for s_ in ses.finger_links for f in ses.finger_links[s_] for n in ses.finger_links[s_][f] if n in ses.link_path})

    def rewatch(self, ses, objects):
        """The body's contact views re-made over another set of objects ({name: (asset, path)}) - the same views Session.__init__
        makes (hand links filtered by the objects, the objects' own net forces, their masses for the load), so holding and the contact
        stops work at the station the body stands at now.  Body state and commands are kept."""
        from isaaclab_physx.physics import PhysxManager

        from rua.bodies.unitree_g1d_dex3.session import _np

        objects = {n: p for n, (_a, p) in objects.items()}
        from rua.host2 import tongs_hinge as _TH

        from rua.host2 import syringe_plunger as _SPL

        objects.update(_SPL.felt(objects))              # (HOST2_SYRINGE_PLUNGER; {} without such a syringe in the room): a syringe's plunger is felt with its barrel
        objects.update(_TH.second_halves(objects))       # (HOST2_TONGS_HINGE; {} without a pair of tongs in the room): a pair's second half is felt with its first
        view = PhysxManager.get_physics_sim_view()
        paths = [ses.link_path[n] for n in ses.sensed]
        ses.objects, ses.obj_names = dict(objects), list(objects)
        if ses.obj_names:
            ses.cv_hand = view.create_rigid_contact_view(paths, filter_patterns=[[objects[o] for o in ses.obj_names] for _ in paths], max_contact_data_count=0)
            ses.cv_obj = view.create_rigid_contact_view([objects[o] for o in ses.obj_names])
        else:
            ses.cv_hand, ses.cv_obj = view.create_rigid_contact_view(paths), None
        sp = [str(x) for x in ses.cv_hand.sensor_paths]
        ses._perm = [sp.index(ses.link_path[n]) for n in ses.sensed]
        ses._operm, ses.rv_obj, ses.obj_mass, ses._rperm, ses.obj_com_local = None, None, {}, None, None
        if ses.cv_obj is not None:
            op = [str(x) for x in ses.cv_obj.sensor_paths]
            ses._operm = [op.index(objects[o]) for o in ses.obj_names]
            fp = list(ses.cv_hand.filter_paths)
            fp = [str(x) for x in (fp[ses._perm[0]] if fp and not isinstance(fp[0], str) else fp)]
            ses._fperm = [fp.index(objects[o]) for o in ses.obj_names]
            ses.rv_obj = view.create_rigid_body_view([objects[o] for o in ses.obj_names])
            rp = [str(x) for x in ses.rv_obj.prim_paths]
            ses._rperm = [rp.index(objects[o]) for o in ses.obj_names]
            m = _np(ses.rv_obj.get_masses()).reshape(-1).astype(float)[ses._rperm]
            ses.obj_com_local = _np(ses.rv_obj.get_coms()).reshape(-1, 7).astype(float)[ses._rperm][:, :3]
            ses.obj_mass = {o: float(m[k]) for k, o in enumerate(ses.obj_names)}
        n_s, n_o = len(ses.sensed), len(ses.obj_names)
        ses.f_net, ses.f_mat, ses.f_obj = np.zeros((n_s, 3)), np.zeros((n_s, n_o, 3)), np.zeros((n_o, 3))
        ses._hist = []
        ses.f_raw = (ses.f_net.copy(), ses.f_mat.copy(), ses.f_obj.copy())
        ses._step(2)
        return len(ses.obj_names)

    def fingertip_w(self, ses, hand, finger):
        """World point of a finger's tip: the end of the finger's distal link as the URDF's mesh gives it (spec.TIP_IN_DISTAL on
        <hand>_hand_<finger>_1_link; the Dex3-1 URDF has no fingertip frame), read from that link's measured pose.  Until 12-19 this
        was the same point taken through the palm for a STRAIGHT finger (palm x 0.1755 = 0.0777 + 0.0458 + 0.052): identical while the
        finger is straight, and wrong by the finger's bend when a press bends it (fingertip_palm_w keeps it for comparison)."""
        sy = 1.0 if hand == "left" else -1.0
        R, p = ses.link_pose(f"{hand}_hand_{finger}_1_link")
        t = self.S.TIP_IN_DISTAL
        return ses.RA @ (p + R @ np.array([t[0], t[1] * sy, t[2]])) + ses.oA          # (y is 0: the point is on the link's axis)

    def fingertip_palm_w(self, ses, hand, finger):
        S = self.S
        sy = 1.0 if hand == "left" else -1.0
        tip = np.array([S.FINGERTIP_X_M, 0.0016 * sy, S.FINGER_Z_M if finger == "index" else -S.FINGER_Z_M])
        p, _R = ses.hand_pose(hand, tip)
        return ses.RA @ p + ses.oA

    def hand_points_w(self, ses):
        return [ses.bp[ses.B[b]][:3].copy() for b in ses.bodies if ("hand" in b or "wrist" in b)]

    def grasp_w(self, ses, hand):
        """Where the hand holds (12-21 body2): the body's grip point from the live finger poses (Session.grip_centre: midway between
        the thumb pad and the opposing pad for a shape whose thumb opposes the fingers, else the palm grasp point)."""
        return ses.RA @ ses.grip_centre(hand) + ses.oA

    def pairs_w(self, ses, hand):
        e = {f: ses.RA @ ses._pad(hand, f, self.S.TIP_POINTS) + ses.oA for f in self.S.TIP_POINTS}
        return [(e["thumb"], e[f]) for f in e if f != "thumb"]

    def mouth_w(self, ses, hand):
        """The flat open hand has the finger pose of an open power grasp: midway between the thumb's pad and the two fingers' pads.  The palm grasp point
        lies in the plane of the fingers, where nothing can stand."""
        if ses.shape.get(hand) not in (None, "open"):
            return self.grasp_w(ses, hand)
        return ses.RA @ (0.5 * ses._pad(hand, "thumb") + 0.25 * (ses._pad(hand, "index") + ses._pad(hand, "middle"))) + ses.oA

    TRIED_MM = {"pinch": (40, 55, 75, 100, 126), "power": (60, 90, 120, 150, 177), "tip": (50,), "nip": (46,)}

    def open_words(self, shape, openings) -> str:
        """'pinch open 40 to 55 mm (value -0.37 to -0.13)': openings (m) of a shape with the values of the hand call that ask for them (value = 2 x opening / largest - 1)."""
        if os.environ.get("HOST2_OPEN_GAPS", "0") == "1":        # "40 to 126 mm" stood there although 55, 75 and 100 mm had been tried and touch
            return open_runs(shape, openings, self.TRIED_MM[shape])
        lo, hi, most = 1e3 * min(openings), 1e3 * max(openings), float(self.TRIED_MM[shape][-1])
        val = lambda mm: f"{min(1.0, 2.0 * mm / most - 1.0):.2f}"
        many = hi > lo + 0.5
        return f"{shape} open {lo:.0f}" + (f" to {hi:.0f}" if many else "") + f" mm (value {val(lo)}" + (f" to {val(hi)}" if many else "") + ")"

    def openings(self, ses, hand, poses, tried=None, whole=False):
        from rua.bodies._twohand.around import GOAL_DEEP_M
        from rua.bodies.unitree_g1d_dex3 import around as AW, session as SM, spec as S

        if not AW.on():
            return None
        f, joints, out = AW.finder(ses), ses.torso + ses.arm[hand], {}
        palm = f.b["palms"][hand][0]
        for shape, (xyz, R) in poses.items():
            R1 = np.asarray(R, float) @ ses.M[hand]
            ok, q, _p, _r = ses._ik_model([SM._Task(hand, ses.grasp_local, np.zeros(3), R1, np.asarray(xyz, float), R1)], joints, ses.qdict(ses.tgt), iters=100,
                                          seeds=ses._seeds({hand}), settle=0)
            if not ok:
                continue
            q1, out[shape] = dict(ses.qdict(), **{n: float(q[n]) for n in joints}), []
            for mm in (tried or self.TRIED_MM).get(shape, ()):
                q1.update(S.shape_joint_q(hand, shape, S.aperture_to_t(shape, 1e-3 * mm)))
                mv, sc = f.picture(joints, q1, (ses.root_R, ses.root_p))
                own = [mv.link[l][0] for l in (palm, f"{hand}_wrist_pitch_link", f"{hand}_wrist_roll_link") if l in mv.link]      # the hand and the wrist behind it
                D = sc.pairs([[q1[n] for n in joints]])[0]
                D = (D if whole else D[np.isin(sc.lf, own)])[:, ~sc.own]      # whole: arms, trunk and head too, as they stand with the hand there
                if not D.size or float(D.min()) >= -GOAL_DEEP_M:
                    out[shape].append(1e-3 * mm)
        return out

    def stand_look(self, ses, hand, shape, open_m, deep=None):
        from types import SimpleNamespace

        from rua.bodies._twohand.around import GOAL_DEEP_M
        from rua.bodies.unitree_g1d_dex3 import around as AW, session as SM, spec as S

        if not AW.on():
            return None
        f, joints, q0 = AW.finder(ses), ses.torso + ses.arm[hand], dict(ses.qdict(), **S.shape_joint_q(hand, shape, S.aperture_to_t(shape, float(open_m))))
        mv, sc = f.picture(joints, q0, (ses.root_R, ses.root_p))
        fr, Rl, pl = mv.link[f.b["palms"][hand][0]]
        t = np.full((len(sc.links), sc.n), -(GOAL_DEEP_M if deep is None else float(deep)))      # deep: so much overlap (m) of the hand alone is let pass, for a first look
        t[:, sc.own] = -1.0
        rq, Rl, pl = sc.req(t), np.asarray(Rl, float), np.asarray(pl, float)

        def alone(xyz, Rs):
            xyz, out, by = np.asarray(xyz, float).reshape(-1, 3), np.zeros(len(Rs), bool), {}
            for i, R in enumerate(Rs):
                by.setdefault(tuple(np.round(np.asarray(R, float), 4).ravel()), []).append(i)
            for r, ix in by.items():
                R1 = np.array(r).reshape(3, 3) @ ses.M[hand]
                Rf = ses.root_R.T @ ses.RA @ R1 @ Rl.T           # as low_clear
                out[ix] = sc.clear_at(fr, Rf, ((xyz[ix] - R1 @ ses.grasp_local) @ ses.RA.T + ses.oA - ses.root_p) @ ses.root_R - Rf @ pl, rq, far=0.02) >= 0.0
            return out

        def whole(xyz, R):
            R1 = np.asarray(R, float) @ ses.M[hand]
            ok, q, _p, _r = ses._ik_model([SM._Task(hand, ses.grasp_local, np.zeros(3), R1, np.asarray(xyz, float), R1)], joints, ses.qdict(ses.tgt), iters=100, seeds=ses._seeds({hand}), settle=0)
            if not ok:
                return False
            D = sc.pairs([[float(q[n]) for n in joints]])[0][:, ~sc.own]
            return not D.size or float(D.min()) >= -GOAL_DEEP_M
        return SimpleNamespace(hand=alone, whole=whole)

    def closes_on(self, ses, hand, shape, R, centre, axis, grip, fronts, part):
        """HOST2_KNOB_HOLDS: what thumb and fingers end on when this hand closes round a round part standing out of a fixed thing, its grip point fronts (m) in front of the part's middle:
        [{"thumb", "index", "middle": "it" | the fixed thing's path | None}] (action frame; grip: that shape's grip point from the grasp point, hand frame); None: no picture of the room."""
        from rua.bodies.unitree_g1d_dex3 import closes as CO

        return CO.closes_on(ses, hand, shape, R, centre, axis, grip, fronts, part)

    def ends_at(self, ses, hand, shape, R, centre, half, grip, opens=None):
        """HOST2_HOLD_ENDS: what thumb and fingers end on when this hand closes with its grip point at the middle of a door's or lid's grip (a box: centre, half sizes; action frame):
        {"thumb", "index", "middle": "it" | "leaf" | another thing's name | None}; None: no picture of the room, or that box is not in it.  opens: the openings (m) it may go in with."""
        from rua.bodies.unitree_g1d_dex3 import closes as CO

        return CO.ends_at(ses, hand, shape, R, centre, half, grip, opens)

    def shut_way(self, ses, hand, shape, R, at, grip, cap, now=False):
        """HOST2_CAP_ROOM_ENDS: what thumb and fingers go into while this hand closes to shape round a loose cap (its grip point at `at`), from the shape's widest or (now) from how the fingers
        stand at this moment: {"on": both sides come onto the cap, "digit", "mm", "thing"}; None: no picture of the room, or the cap is not in it."""
        from rua.bodies.unitree_g1d_dex3 import closes as CO

        return CO.shut_way(ses, hand, shape, R, at, grip, cap, now)

    OVER_LINKS = ("_palm_link", "_index_0_link", "_middle_0_link")
    CLEAR_GAP_M = 0.002                                      # "touches nothing": this much air

    def hand_room(self, ses, hand, shape, open_m, R, grip, xyz, pics=None):
        """HOST2_BESIDE_ROOM: the air (m, at most 0.02; below 0: inside) round this hand alone, in `shape` open open_m, turned R, with its grip point at each of xyz (n, 3: action
        frame): palm, fingers and what is rigid with them against everything else, the thing it is to hold too.  The room as it is, nothing moves, no arm
        asked.  pics: a dict of the caller's, one picture of the room an opening is kept in it while he asks for more places."""
        from rua.bodies.unitree_g1d_dex3 import around as AW, spec as S

        if not AW.on():
            return None
        f, joints, R, X = AW.finder(ses), ses.torso + ses.arm[hand], np.asarray(R, float), np.asarray(xyz, float)
        key, pics = (hand, shape, round(1e4 * float(open_m))), {} if pics is None else pics
        if key not in pics:
            q1 = dict(ses.qdict(), **S.shape_joint_q(hand, shape, S.aperture_to_t(shape, float(open_m))))
            pics[key] = f.picture(joints, q1, (ses.root_R, ses.root_p))
        mv, sc = pics[key]
        fr, Rl, pl = mv.link[f.b["palms"][hand][0]]
        t = np.zeros((len(sc.links), sc.n))
        t[:, sc.own] = -1.0
        R1 = R @ ses.M[hand]
        p = X - R @ np.asarray(grip, float) - R1 @ ses.grasp_local
        Rf = ses.root_R.T @ ses.RA @ R1 @ np.asarray(Rl, float).T
        return sc.clear_at(fr, Rf, (p @ ses.RA.T + ses.oA - ses.root_p) @ ses.root_R - Rf @ np.asarray(pl, float), sc.req(t), far=0.02)

    def low_clear(self, ses, hand, xy, zs, rows, wide_m, skip=(), opens=None, over=False):
        from rua.bodies.unitree_g1d_dex3 import around as AW, spec as S

        if not AW.on():
            return None
        f, joints, zs = AW.finder(ses), ses.torso + ses.arm[hand], np.asarray(zs, float)
        palm, pics, out, names = f.b["palms"][hand][0], {}, [], {}
        for shape, grip, R in rows:
            most, R1 = min(float(S.SHAPES[shape]["aperture"][0][1]), float((opens or {}).get(shape, 9.0))), np.asarray(R, float) @ ses.M[hand]
            ok = np.ones(len(zs), bool)
            for u in (0.0, 0.35, 0.7, 1.0):                  # open, on the way, closed to the thing
                if (shape, u) not in pics:
                    q1 = dict(ses.qdict(), **S.shape_joint_q(hand, shape, S.aperture_to_t(shape, most + u * (min(most, float(wide_m)) - most))))
                    mv, sc = f.picture(joints, q1, (ses.root_R, ses.root_p))
                    fr, Rl, pl = mv.link[palm]
                    t = np.full((len(sc.links), sc.n), self.CLEAR_GAP_M)
                    own = things_in(f, sc, skip, names)
                    t[:, sc.own | own] = -1.0
                    if over:
                        t[np.ix_([str(x).endswith(self.OVER_LINKS) for x in sc.links], own)] = 0.0
                    pics[(shape, u)] = sc, sc.req(t), fr, np.asarray(Rl, float), np.asarray(pl, float)
                sc, rq, fr, Rl, pl = pics[(shape, u)]
                p = np.column_stack([np.full(len(zs), float(xy[0])), np.full(len(zs), float(xy[1])), zs]) - np.asarray(R, float) @ np.asarray(grip, float) - R1 @ ses.grasp_local
                Rf = ses.root_R.T @ ses.RA @ R1 @ Rl.T       # the palm link where the hand would be, in the root's frame, no arm asked
                pf = (p @ ses.RA.T + ses.oA - ses.root_p) @ ses.root_R - Rf @ pl
                ok &= sc.clear_at(fr, Rf, pf, rq) >= 0.0
            n = len(zs) if ok.all() else int(np.argmin(ok))
            out.append(float(zs[n - 1]) if n else None)
        return out

    def reaches(self, ses, hand, xyz, R):
        from rua.bodies.unitree_g1d_dex3 import session as SM

        R1 = np.asarray(R, float) @ ses.M[hand]
        t = SM._Task(hand, ses.grasp_local, np.zeros(3), R1, np.asarray(xyz, float), R1)
        return bool(ses._ik_model([t], ses.torso + ses.arm[hand], ses.qdict(ses.tgt), iters=100, seeds=ses._seeds({hand}), settle=0)[0])

    def follows(self, ses, hand, xyz, R, centre, axis, deg, led=True, fingers=None, leaf=None, q_from=None):
        """how many of deg degrees about axis through centre this hand goes round, from its grasp point at xyz, its palm turned R (action frame); None: it does not get there."""
        from rua.bodies.unitree_g1d_dex3 import follow as FO

        return FO.follow_deg(ses, hand, xyz, R, centre, axis, deg, led, fingers, leaf, q_from)

    @staticmethod
    def idle_arm_comes_in() -> bool:
        """HOST2_IDLE_ARM: a turn that swings a leaf first tucks the empty other arm the leaf would meet (idle.py)."""
        from rua.bodies.unitree_g1d_dex3 import idle, led
        return idle.on() and led.on()

    def comes_so(self, ses, hand, xyz, R):
        """HOST2_HELD_ASKED: the joints the whole robot stands in once move() has brought this hand's grasp point to xyz, its palm turned R (action frame), or as near to it as the hand has
        room with its fingers as they are now: move()'s own answer, asked before anything moves, with its way through the room.  None: it does not go there."""
        o = self._asked_move(ses, hand, xyz, np.asarray(R, float) @ ses.M[hand])
        return None if o.get("status") != "asked" or not o.get("arrives") else dict(ses.qdict(ses.tgt), **o["arrives"])

    def goes_now(self, ses, hand, centre, axis, deg):
        """HOST2_HELD_ASKED: how many of deg degrees about axis through centre turn() would go with this hand from where it is now: its own plan, asked before anything moves."""
        was, ses.only_ask = getattr(ses, "only_ask", False), True
        try:
            o = ses._do_turn({"hand": hand, "axis": [float(x) for x in axis], "center": [float(x) for x in centre], "angle_deg": float(deg), "speed_deg_s": 30.0, "max_steps": 1, "_rest": True})
        finally:
            ses.only_ask = was
        return abs(float(o["reachable_deg"])) if o.get("status") == "asked" else None

    def hand_balls(self, ses, hand):
        """HOST2_DOOR_GAP: this hand as it is now, palm to fingertips, as balls (n, 4: x, y, z in the action frame, radius; m)."""
        from rua.bodies._twohand import worldcontact as WC
        from rua.bodies.unitree_g1d_dex3 import around as AW

        T = ses.K.fk(ses.qdict())[0]
        rows = [np.concatenate([ses.pAc + (b[:, :3] @ T[n][0].T + T[n][1]) @ ses.RAc.T, b[:, 3:4]], 1)
                for n, b in AW.finder(ses).b["spheres"].items() if n in T and n.startswith(f"{hand}_") and WC._zone(n) == "hand"]
        return np.concatenate(rows)

    def way_in(self, ses, hand, xyz, R, shape, open_m) -> bool:
        """HOST2_WAY_TOLD: does move() find a way for this empty hand, its fingers in that shape, open so far, from where it is now to its grasp point at xyz, the palm turned R (action frame)?
        Its own search (would()), the fingers put so in a stand-in; nothing moves.  A goal it calls inside something is no answer about the way: True."""
        return self.way_why(ses, hand, xyz, R, shape, open_m) != "in_the_way"

    def way_why(self, ses, hand, xyz, R, shape, open_m):
        """HOST2_STAND_WAY: the same question, answered with would()'s own word: None (it gets there), "in_the_way", "goal_inside", .."""
        import copy

        from rua.bodies.unitree_g1d_dex3 import spec as S

        s = copy.copy(ses)
        s.q, s.tgt = np.array(ses.q, float), np.array(ses.tgt, float)
        for n, v in S.shape_joint_q(hand, shape, S.aperture_to_t(shape, float(open_m))).items():
            s.q[s.J[n]] = s.tgt[s.J[n]] = v
        return self.would(s, hand, xyz, np.asarray(R, float) @ ses.M[hand]).get("why")

    def stands_so(self, ses, hand, xyz, R, shape="open", open_m=None, way=False) -> dict:
        """does the whole robot have room with this hand's grasp point at xyz, its palm turned R (action frame), the fingers in that shape, open so far (None: all the way)?
        way=True (HOST2_HANDLE_SIDES=3): the way there is looked for too, as move() does: "way": False = it found none.
        would()'s own look at its goal with the fingers put so in the picture (as they are now, the thumb of a hand still wide open was named and hid the head).
        {"room": bool, "part": what has none (None: the arm does not get there)}.  Whether there is a way to it is not said: that search is limited in time and answers differently from
        one call to the next (the same place "free" and, seconds later, "no way around was found")."""
        from rua.bodies.unitree_g1d_dex3 import around as AW
        from rua.bodies.unitree_g1d_dex3 import spec as S

        fingers, was, f = S.shape_joint_q(hand, shape, 0.0 if open_m is None else S.aperture_to_t(shape, open_m)), ses.qdict, AW.finder(ses) if AW.on() else None
        ses.qdict = lambda q=None: dict(was(q), **fingers)
        if f is not None:
            f.goal_only = not way            # 12-23: 1.3 s a place before, nearly all of it the search for a way, which is not said here
        try:
            w = self.would(ses, hand, xyz, np.asarray(R, float) @ ses.M[hand])
        finally:
            del ses.qdict
            if f is not None:
                f.goal_only = False
        return {"room": w.get("why") in (None, "in_the_way"), "part": w.get("part"), **({"way": w.get("why") != "in_the_way"} if way else {}),
                **({"thing": w["thing"], "mm": w.get("mm")} if w.get("why") == "goal_inside" and w.get("thing") else {})}

    def holding(self, ses, hand):
        return ses.holding(hand)

    def bears(self, ses, hand, obj) -> bool:
        return ses.gripped(hand) == obj and ses.lifted_share(obj) > 0.5

    def pushed_by_else(self, ses, obj):
        """12-23 (HOST2_HELD_ALONE): the force on a named object (its cap is a part of it) from anything that is not this robot, world frame, N."""
        return ses._outside(obj, ses.f_mat, ses.f_obj)

    def to_action(self, ses, p_w):
        return ses.to_action(p_w)

    def dir_to_action(self, ses, v_w):
        return ses.RA.T @ np.asarray(v_w, float)

    def opening(self, ses, hand):
        return float(ses.opening(hand))

    def observe(self, ses):
        return ses.observe()

    def act(self, ses, a):
        return self.act_routed(ses, a, lambda s_, a_: s_.act(a_))

    BACK_FLOOR_M = 0.30                       # ours: the chassis (0.27 m to its back) may stand where the floor is free this far around, or as far as here

    def arms_in(self, ses):
        from rua.bodies.unitree_g1d_dex3 import around as AW
        from rua.host2 import scene as SC

        def floor(xy):                                       # the room's floor map, for a step straight back (comein.py)
            occ, at = SC.room_nav()[1], lambda p: SC.to_room_xy(SC.STATE["inner"], (float(p[0]), float(p[1])))
            return occ.clearance(at(xy)) >= min(self.BACK_FLOOR_M, occ.clearance(at(ses.root_p[:2])))
        return AW.fold(ses, floor)

    def base_xy_yaw(self, ses):
        """World (x, y) of the body's frame origin and its yaw (rad)."""
        return float(ses.root_p[0]), float(ses.root_p[1]), float(ses.yaw)

    def body_art(self, ses):
        return ses.robot

    def body_path(self, ses):
        return ses.robot.cfg.prim_path

    place_base = _place_base
    WALK_POSE_STEPS = 30                 # physics steps after the arms were set with something in a hand (0.25 s): the grip's forces are back
    EMPTY_POSE_STEPS = 4                 # with empty hands: enough for the contact read-out; the drives already hold the set angles
    WALK_TURNS_DEG = (0, 20, -20, 45, -45, 70, -70, 90, -90, 135, -135, 180)

    def walk_pose(self, ses, carry):
        """Room scene, a walk the lab-task driver makes itself (12-22, rua/rl_lab/CONTRACT.md 2a: placed, not driven, nothing of it is
        the model's): the torso at its rest angles and both arms in the pose base asks for, set in one step.  An empty arm: the tucked
        angles.  An arm whose hand grips something: the first of tuck's own carry points with a joint solution inside the chassis
        outline, the palm's tilt kept (turned about the vertical when it has none as it points now).  Fingers keep their angles and
        targets; carry(name, palm_before, palm_after) moves what the hand grips by the palm's rigid motion (world, x y z qx qy qz qw).
        -> an outcome like tuck's."""
        import torch as t

        from rua.host2 import carry_ahead as CA
        from rua.bodies.unitree_g1d_dex3.session import _np
        from rua.host2.room.carry import R2q

        S, SM, J = self.S, self.SM, ses.J
        held = {s: ses.gripped(s) for s in SIDES}
        out = {"control": "walk_pose", "steps": 0, "holding": {s: h for s, h in held.items() if h}}
        if held["left"] and held["left"] == held["right"]:
            return dict(out, status="refused", reason="HAND_NOT_FREE", message=f"both hands grip {held['left']}")
        q, tgt = ses.q.copy(), ses.tgt.copy()
        rest = _np(ses.robot.data.default_joint_pos)[0]
        torso = (*S.COLUMN_JOINTS, S.WAIST_PITCH_JOINT, S.WAIST_YAW_JOINT)
        goal = {n: float(q[i]) for n, i in J.items()}
        goal.update({n: float(rest[J[n]]) for n in torso})
        grips = []
        for s in SIDES:
            if not held[s]:
                goal.update(zip(ses.arm[s], S.TUCKED_ARM_RAD[s]))
                continue
            h0, h1 = (sum(float(d[n]) for n in S.COLUMN_JOINTS) for d in ({n: q[J[n]] for n in S.COLUMN_JOINTS}, goal))
            p0, R0 = ses.hand_pose(s)
            pa, Ra, _T, _F = ses._model_pose(goal, s, ses.grasp_local)
            zs, best = (float(np.clip(p0[2] - h0, *S.CARRY_Z_RANGE_M)), *S.CARRY_Z_TRY_M), None
            for turn in CA.turns(self.WALK_TURNS_DEG, (R0 @ ses.M[s].T)[:, 0]):              # HOST2_CARRY_AHEAD: of two turns of one size the one that leaves the fingers more ahead first
                c, k = math.cos(math.radians(turn)), math.sin(math.radians(turn))
                R = np.array([[c, -k, 0.0], [k, c, 0.0], [0.0, 0.0, 1.0]]) @ R0
                for z in zs:
                    for x in S.CARRY_X_TRY_M:
                        p = np.array([x, (1.0 if s == "left" else -1.0) * S.CARRY_Y_M, z + h1])
                        ok, qg, _pe, _re = ses._ik_model([SM._Task(s, ses.grasp_local, pa, Ra, p, R)], list(ses.arm[s]), goal, seeds=ses._seeds({s}))
                        qq = dict(goal, **{n: float(v) for n, v in qg.items()})
                        if ok and ses._clear_model(qq, s) <= S.ARMS_CLEAR_MARGIN_M:
                            best = qq
                            break
                    if best:
                        break
                if best:
                    break
            if best is None:
                return dict(out, status="refused", reason="IK_UNREACHABLE", message=f"no carry pose for the {s} hand with {held[s]} in it")
            goal = best
            Rp, pp = ses.link_pose(ses.palm[s])
            grips.append((s, [*(ses.RA @ pp + ses.oA), *R2q(ses.RA @ Rp)]))
            out["turned_deg"] = turn
        for n in (*torso, *ses.arm["left"], *ses.arm["right"]):
            q[J[n]] = tgt[J[n]] = goal[n]
        after = []
        for s, _p in grips:
            p1, R1, _T, _F = ses._model_pose(goal, s, np.zeros(3))
            after.append([*(ses.RA @ p1 + ses.oA), *R2q(ses.RA @ R1)])
        ses.robot.write_joint_state_to_sim_index(position=t.tensor(q, dtype=t.float32).unsqueeze(0), velocity=t.zeros(1, len(ses.names)))
        ses.tgt = tgt
        out["moved_with"] = [carry(held[s], p, p1) for (s, p), p1 in zip(grips, after)]
        out["steps"] = self.WALK_POSE_STEPS if any(held.values()) else self.EMPTY_POSE_STEPS
        ses._step(out["steps"])
        lost = [h for s, h in held.items() if h and ses.gripped(s) != h]
        far, what = ses.arms_out()
        if lost:
            return dict(out, status="failed", reason="HOLD_LOST", message=f"{lost[0]} is not in the hand any more")
        if far > S.ARMS_CLEAR_MARGIN_M:
            return dict(out, status="failed", reason="ARMS_OUT", message=f"the {what} is {far * 1000:.0f} mm outside the chassis outline")
        return dict(out, status="reached", message="torso upright, arms in the walking pose (set, not driven)")

    # Where the hands wait at a station (the project's decision on the eyes area's measurement; CONTRACT.md 2a): the palm in the action frame
    # (left hand; the right one mirrored) and its roll, above every bench top (0.76 .. 0.95 m), from high to low.
    READY_XY_M, READY_ROLL_DEG = ((0.22, 0.25), (0.15, 0.25)), 90.0
    READY_Z_M = (1.15, 1.10, 1.05, 1.00, 0.95)
    READY_ITEM_LOW_M = 1.00              # a carried item's base is brought up to this height
    READY_TOUCH_N = 0.2                  # an arm link pressed by more than this touches something
    READY_BENT_XY_M = (0.28, 0.25)       # ... and one place more for it: at 1.15 m the elbow is 14 deg from its end there (0 to 2 at the two above; model of the robot, upright)
    READY_BENT_DEG = 10.0                # HOST2_READY_BENT=1 (default 0): the elbow at least this far from its end, where a place or height offers that.  At 1.15 m it
    #                                      stands 3 to 6 deg from it: a move away then swings body and shoulder (1 rad for 6 cm up), and the other hand came off its place by 12 mm

    def ready_pose(self, ses, carry, low, restore, moved=None) -> dict:
        """At a station, after a placed walk or after the helper: each empty hand open in front of the chest above bench height; an arm that
        holds something brought up in front, tilt kept, until the item's base is above bench height.  Set in one step like walk_pose,
        the torso as it stands (upright).  Whatever an arm, a hand or the item touches there: the next lower height for that arm, down to
        where it was (tucked / the walk's carry pose).  carry as in walk_pose; low(name) -> the item's base centre (world); restore():
        everything a try pushed stands where it stood; moved(held) -> what stands elsewhere than before (a light door leaf gives way at once).
        -> {arrival: 'ready' | 'carry' | 'tucked', hands: {side: palm height m, None = left as it was}, touched: {side: [names]}}"""
        import torch as t

        from rua.host2.room.carry import R2q

        S, SM, J = self.S, self.SM, ses.J
        held = {s: ses.gripped(s) or ses.holding(s) for s in SIDES}
        q0, tgt0 = ses.q.copy(), ses.tgt.copy()
        now = {n: float(q0[i]) for n, i in J.items()}
        palm0 = {s: (lambda R, p: [*(ses.RA @ p + ses.oA), *R2q(ses.RA @ R)])(*ses.link_pose(ses.palm[s])) for s in SIDES if held[s]}
        both = held["left"] and held["left"] == held["right"]
        touched = {s: [] for s in SIDES}
        lift = {s: self.READY_ITEM_LOW_M - float(ses.to_action(np.asarray(low(h), float))[2]) for s, h in held.items() if h}

        def ways(s):
            """one_way of this arm; HOST2_READY_BENT=1: those with a bent elbow first (an item only at its full height: it belongs above the bench), then the others."""
            if os.environ.get("HOST2_READY_BENT", "0") != "1":
                return (yield from one_way(s, None))
            yield from one_way(s, True)
            yield from one_way(s, False)

        def one_way(s, bent):
            """(palm height, joint angles) of one arm, one way per height, from high to low."""
            k = 1.0 if s == "left" else -1.0
            pa, Ra, _T, _F = ses._model_pose(now, s, ses.grasp_local)
            e = J[f"{s}_elbow_joint"]
            if held[s]:
                p0, R0 = ses.hand_pose(s)
                zs = [float(p0[2]) + d for d in np.arange(lift[s], 0.0, -0.05)]
                Rs, xys = [], (*self.READY_XY_M, (S.CARRY_X_TRY_M[0], S.CARRY_Y_M))
                for turn in (0, 20, -20, 45, -45):
                    c, w = math.cos(math.radians(turn)), math.sin(math.radians(turn))
                    Rs.append(np.array([[c, -w, 0.0], [w, c, 0.0], [0.0, 0.0, 1.0]]) @ R0)
                fingers = {}
            else:
                zs, xys = self.READY_Z_M, self.READY_XY_M
                Rs = [ses._goal_rotation(s, {"yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": -k * self.READY_ROLL_DEG}, Ra)]
                fingers = {n: float(v) for n, v in S.shape_joint_q(s, "open", 0.0).items()}
            if bent:
                xys = (*xys, self.READY_BENT_XY_M)
            for z in zs[:1] if bent and held[s] else zs:
                for x, y in xys:
                    done = False
                    for R in Rs:
                        ok, qg, _pe, _re = ses._ik_model([SM._Task(s, ses.grasp_local, pa, Ra, np.array([x, k * y, z]), R)], list(ses.arm[s]), now, seeds=ses._seeds({s}))
                        if ok and (bent is None or bent == (math.degrees(min(qg[f"{s}_elbow_joint"] - ses.lo[e], ses.hi[e] - qg[f"{s}_elbow_joint"])) >= self.READY_BENT_DEG)):
                            yield round(float(z), 3), {**{n: float(qg.get(n, now[n])) for n in ses.arm[s]}, **fingers}
                            done = True
                            break
                    if done and held[s]:
                        break

        def write(use):
            q, tgt = q0.copy(), tgt0.copy()
            for w in use.values():
                for n, v in (w[1] if w else {}).items():
                    q[J[n]] = tgt[J[n]] = v
            ses.robot.write_joint_state_to_sim_index(position=t.tensor(q, dtype=t.float32).unsqueeze(0), velocity=t.zeros(1, len(ses.names)))
            ses.tgt = tgt
            for s, w in use.items():
                if w and held[s]:
                    p1, R1, _T, _F = ses._model_pose({n: float(q[i]) for n, i in J.items()}, s, np.zeros(3))
                    carry(held[s], palm0[s], [*(ses.RA @ p1 + ses.oA), *R2q(ses.RA @ R1)])

        def hits(settled):
            out = {}
            for e in ses._world_pairs([h for h in held.values() if h]):
                s = next((s for s in SIDES if str(e["link"]).startswith(f"{s}_")), None)
                if s and (e["force_n"] > self.READY_TOUCH_N or e["depth_mm"] > 0.5):
                    out.setdefault(s, []).append("/".join(str(e["other"]).split("/")[-3:]))
            for s, h in held.items() if settled else ():
                if h and ses.gripped(s) != h:
                    out.setdefault(s, []).append(f"{h} came out of the hand")
                elif h and float(np.linalg.norm(ses._outside(h, ses.f_mat, ses.f_obj))) > S.HOLD_SUPPORT_N:
                    out.setdefault(s, []).append(f"{h} touches something")
            return out
        way = {s: ways(s) if not both else iter(()) for s in SIDES}
        use = {s: next(way[s], None) for s in SIDES}
        while any(use.values()):
            write(use)
            ses._step(1)
            hit = hits(False)
            if not hit:
                ses._step(self.WALK_POSE_STEPS if any(held.values()) else self.EMPTY_POSE_STEPS)
                hit = hits(True)
            if not hit and moved is not None:
                gave = moved([h for h in held.values() if h])
                hit = {s: gave for s in SIDES if use[s]} if gave else {}
            hit = {s: h for s, h in hit.items() if use[s]}
            if not hit:
                break
            write({})
            restore()
            ses._step(2)                                    # the read-out forgets the old contact
            for s, h in hit.items():
                touched[s] = list(dict.fromkeys(touched[s] + h))
                use[s] = next(way[s], None)
        else:
            ses._step(self.WALK_POSE_STEPS if any(held.values()) else self.EMPTY_POSE_STEPS)
        for s in SIDES:
            if use[s] and not held[s]:
                ses.shape[s] = "open"
        up = {s: bool(use[s]) or lift.get(s, 1.0) <= 0.0 for s in SIDES}       # an item already high enough stays where it is
        kind = "carry" if any(held[s] and up[s] for s in SIDES) else "ready" if not any(held.values()) and any(up.values()) else "tucked"
        return {"arrival": kind, "hands": {s: use[s][0] if use[s] else None for s in SIDES}, **({"touched": {s: h[:4] for s, h in touched.items() if h}} if any(touched.values()) else {})}

    # An item set into the hand (the helper's hand-over after a pick that did not come about: labtask/assist.py give): only what the
    # recorded grip says is set, once; nothing is attached to the hand.  From the next physics step on the fingers hold it, or they do not.
    TAKE_STEPS = 60                      # physics steps (0.5 s) before anyone asks the hold rule

    def palm_now(self, ses, hand):
        """(p, R) of the palm link in the world, the simulator's own."""
        Rp, pp = ses.link_pose(ses.palm[hand])
        return ses.RA @ pp + ses.oA, ses.RA @ Rp

    def take(self, ses, name, grip, write, watch=None, ask=False) -> dict:
        """One arm in walk_pose's carry pose with a recorded grip of the item `name`, the item upright in it.  grip: an entry of
        rua/bodies/<body>/grips.json (hand, shape, item_in_palm {p, q}: the upright item's root in the palm link's frame, joints / targets:
        the fingers' angles and drive targets).  write(root pose, world) puts the item (with its cap) there; watch(): called when it is there,
        before the first physics step that counts (the caller re-makes the contact sensing when the item is not in it).
        -> {ok, why_not, hand, holding, gripped}: what the body's own rules say after TAKE_STEPS; the caller decides.
        ask (as_if): nothing is put there and nothing moves, "pose" is what would be: (joint angles, drive targets, the item's root pose in the world)."""
        import torch as t

        from rua.host2 import carry_ahead as CA
        from rua.host2.room.carry import R2q, q2R

        S, SM, J, s = self.S, self.SM, ses.J, grip["hand"]
        out = {"ok": False, "hand": s}
        rel_p, rel_R = np.asarray(grip["item_in_palm"]["p"], float), q2R(grip["item_in_palm"]["q"])
        q, tgt = ses.q.copy(), ses.tgt.copy()
        now = {n: float(q[i]) for n, i in J.items()}
        pa, Ra, _T, _F = ses._model_pose(now, s, ses.grasp_local)
        h = sum(now[n] for n in S.COLUMN_JOINTS)
        goal = None
        carry_R = q2R(grip["carry_q"]) if grip.get("carry_q") else rel_R.T                 # the item upright, or the palm link turned as this grip was recorded
        for turn in CA.turns(self.WALK_TURNS_DEG, (carry_R @ ses.M[s].T)[:, 0]):          # HOST2_CARRY_AHEAD: as on the walk
            c, k = math.cos(math.radians(turn)), math.sin(math.radians(turn))
            R = np.array([[c, -k, 0.0], [k, c, 0.0], [0.0, 0.0, 1.0]]) @ carry_R          # turned about the vertical
            for z in S.CARRY_Z_TRY_M:
                for x in S.CARRY_X_TRY_M:
                    p = np.array([x, (1.0 if s == "left" else -1.0) * S.CARRY_Y_M, z + h])
                    ok, qg, _pe, _re = ses._ik_model([SM._Task(s, ses.grasp_local, pa, Ra, p, R)], list(ses.arm[s]), now, seeds=ses._seeds({s}))
                    qq = dict(now, **{n: float(v) for n, v in qg.items()})
                    if ok and ses._clear_model(qq, s) <= S.ARMS_CLEAR_MARGIN_M:
                        goal = qq
                        break
                if goal:
                    break
            if goal:
                break
        if goal is None:
            return dict(out, why_not=f"no arm pose for this grip of the {s} hand")
        for n in ses.arm[s]:
            q[J[n]] = tgt[J[n]] = goal[n]
        for n, v in grip["joints"].items():
            q[J[n]] = float(v)
        from rua.bodies.unitree_g1d_dex3 import tip_firm as TF
        for n, v in TF.targets(grip).items():          # (HOST2_TIP_FIRM); 0: grip["targets"]
            tgt[J[n]] = float(v)
        p1, R1, _T, _F = ses._model_pose({n: float(q[i]) for n, i in J.items()}, s, np.zeros(3))
        root = [*(ses.RA @ (p1 + R1 @ rel_p) + ses.oA), *R2q(ses.RA @ R1 @ rel_R)]
        if ask:
            return dict(out, ok=True, turned_deg=turn, pose=(q, tgt, root))

        def put():
            ses.robot.write_joint_state_to_sim_index(position=t.tensor(q, dtype=t.float32).unsqueeze(0), velocity=t.zeros(1, len(ses.names)))
            ses.tgt = tgt.copy()
            write(root)
        put()
        if watch is not None and watch():                # new sensing took its own two steps: the same state once more
            put()
        ses.shape[s] = grip["shape"]
        ses._step(self.TAKE_STEPS)
        return dict(out, ok=True, turned_deg=turn, holding=ses.holding(s), gripped=ses.gripped(s))

    @contextlib.contextmanager
    def as_if(self, ses, inner, name, paths, at=None, grip=None, doors=None):
        """(HOST2_GRIP_FITS_NEXT, HOST2_NEXT_PLACE_FACT): inside this block would() and stands_clear() answer for the hand that holds the thing `name`
        with the wheels at another place, at = (x, y, yaw) of the action frame's origin in the world, and, with a recorded grip that nobody has taken yet, as take() would hold it.
        paths: {scene name: prim path} of the thing and what rides on it; doors: {prim path of an instrument: {link: (R, p, t)}}: those links of it stand elsewhere (a door that is opened before the hand gets there): a point x at R (x - p) + p + t.
        Only the numbers this session has read (joints, link poses, where the wheels are) and the poses read of those things are turned along;
        nothing is written to the simulator, no step is made, and at the end every number is as it was.  -> yields False when the grip has no arm pose."""
        from rua.bodies.unitree_g1d_dex3 import around as AW, kin as KM
        from rua.host2.room.carry import R2q, q2R

        e = int(getattr(inner, "env_index", 0))
        o = np.asarray([float(c) for c in inner.env.scene.env_origins[e]], float)
        kept = {k: getattr(ses, k) for k in ("q", "tgt", "bp", "root_p", "root_R", "yaw", "RA", "oA", "RAc", "pAc", "shape", "objects")}
        read = lambda n: (lambda p, q: (np.asarray([float(c) for c in p], float) + o, q2R([float(c) for c in q])))(*inner.pose(n))      # noqa: E731
        was = {n: read(n) for n in paths}
        fd = AW.finder(ses)
        room, still = fd._room(), fd.__dict__.get("_pk_still")
        body = [i for i, p in enumerate(room.bodies) if any(p == x or p.startswith(x + "/") for x in paths.values())]
        swung = [(i, T) for root, L in (doors or {}).items() for i, p in enumerate(room.bodies) if p.startswith(root + "/") for T in [L.get(p.rsplit("/", 1)[-1])] if T is not None]
        own_pose, own_poses, own_read, own_grip = inner.__dict__.get("pose"), room.poses, ses.__dict__.get("_read"), ses.__dict__.get("gripped")
        G, g = np.eye(3), np.zeros(3)                      # the things' own motion into the hand (a grip nobody has taken)
        try:
            if grip is not None:
                r = self.take(ses, name, grip, None, ask=True)
                if not r["ok"]:
                    yield False
                    return
                (q, tgt, root), s = r["pose"], grip["hand"]
                P1, R1 = np.asarray(root[:3], float), q2R(root[3:7])
                G = R1 @ was[name][1].T
                g = P1 - G @ was[name][0]
                ses.q, ses.tgt, ses.shape = q, tgt, dict(ses.shape, **{s: grip["shape"]})
                T, _ = ses.K.fk({n: float(q[i]) for n, i in ses.J.items()})
                bp = kept["bp"].copy()
                for l, (Rl, pl) in T.items():
                    if l in ses.B and l.startswith(f"{s}_"):
                        bp[ses.B[l]] = [*(ses.root_p + ses.root_R @ pl), *KM.mat_to_quat(ses.root_R @ Rl)]
                ses.bp, held, ses.objects = bp, ses.gripped, dict(ses.objects, **paths)          # (the thing may not be among those the hands feel at this station)
                ses.gripped = lambda h: name if h == s else held(h)
            D, d = np.eye(3), np.zeros(3)                  # the wheels elsewhere: hand and things go along as one piece
            if at is not None:
                c, k = math.cos(at[2] - ses.yaw), math.sin(at[2] - ses.yaw)
                D = np.array([[c, -k, 0.0], [k, c, 0.0], [0.0, 0.0, 1.0]])
                d = np.array([float(at[0]), float(at[1]), ses.root_p[2]]) - D @ ses.root_p
                bp = ses.bp.copy()
                for i in range(len(bp)):
                    bp[i] = [*(D @ bp[i][:3] + d), *KM.mat_to_quat(D @ KM.quat_to_mat(bp[i][3:7]))]
                ses.bp, ses.root_p, ses.root_R, ses.yaw = bp, D @ ses.root_p + d, D @ ses.root_R, float(at[2])
                ses.RA = np.array([[math.cos(at[2]), -math.sin(at[2]), 0.0], [math.sin(at[2]), math.cos(at[2]), 0.0], [0.0, 0.0, 1.0]])
                ses.oA = np.array([ses.root_p[0], ses.root_p[1], ses.floor_z])
                ses.RAc, ses.pAc = ses.RA.T @ ses.root_R, ses.RA.T @ (ses.root_p - ses.oA)
            M, m = D @ G, D @ g + d

            def pose(n, *a, **kw):
                if n in was:
                    return [float(c) for c in M @ was[n][0] + m - o], [float(c) for c in R2q(M @ was[n][1])]
                return (own_pose or type(inner).pose.__get__(inner))(n, *a, **kw)

            def poses():
                R, t = own_poses()
                R, t = R.copy(), t.copy()
                for i in body:
                    R[i], t[i] = M @ R[i], M @ t[i] + m
                for i, (Q, p0, by) in swung:
                    R[i], t[i] = Q @ R[i], Q @ (t[i] - p0) + p0 + by
                return R, t
            inner.__dict__["pose"], room.poses, ses._read = pose, poses, lambda: None
            if still is not None:                          # inside picture_keep.still(): the poses it read before are not these
                fd._pk_still = [None]
            yield True
        finally:
            for k, v in kept.items():
                setattr(ses, k, v)
            for obj, k, v in ((inner, "pose", own_pose), (ses, "_read", own_read), (ses, "gripped", own_grip)):
                if v is None:
                    obj.__dict__.pop(k, None)
                else:
                    obj.__dict__[k] = v
            room.__dict__.pop("poses", None)
            if still is not None:
                fd._pk_still = still

    @staticmethod
    def _asked_move(ses, hand, xyz, R) -> dict:
        """move(hand -> xyz, the palm turned R, both in the action frame), only asked: its outcome before anything moves (would(); "arrives": the joints it would come to stand in)."""
        h = np.asarray(R, float) @ ses.M[hand].T                      # the hand's own turn (session.level_hand)
        p = math.asin(max(-1.0, min(1.0, -float(h[2, 0]))))
        y, r = (math.atan2(h[1, 0], h[0, 0]), math.atan2(h[2, 1], h[2, 2])) if abs(math.cos(p)) > 0.02 else (math.atan2(-h[0, 1], h[1, 1]), 0.0)
        a = {"hand": hand, "xyz": [float(c) for c in xyz], "yaw_deg": math.degrees(y), "pitch_deg": math.degrees(p), "roll_deg": math.degrees(r), "use": "whole", "max_steps": 1}
        was = getattr(ses, "only_ask", False)
        ses.only_ask = True
        try:
            return ses._do_move(a)
        finally:
            ses.only_ask = was

    def would_stand(self, ses, hand, xyz, R):
        """HOST2_POUR_THERE: this session as it would be with that hand at xyz, turned R, the joints as move() itself would leave them; None: move() does not go there.  A stand-in for
        questions about the arm's room there (tilt_room.py, tilt_clear.py); nothing moves, and nothing may be moved with it."""
        return self._stand_in(ses, self._asked_move(ses, hand, xyz, R))

    @staticmethod
    def _stand_in(ses, o):
        """would_stand() from what the asked move said."""
        import copy

        if o.get("status") != "asked" or not o.get("arrives") or (o.get("way") is not None and o["way"].goals):
            return None
        s = copy.copy(ses)
        s.tgt = np.array(ses.tgt, float)
        for n, v in o["arrives"].items():
            s.tgt[s.J[n]] = v
        s.q, s.__dict__["_tilt_clear"] = s.tgt.copy(), {}
        s.hand_pose = lambda side, local=None: s._model_pose(s.qdict(s.tgt), side, s.grasp_local if local is None else np.asarray(local, float))[:2]
        return s

    def would_go_in(self, ses, hand, xyz, R, to) -> dict:
        """HOST2_SEAT_AXIS: would(xyz), and where that is free the straight way on from there to `to`, turned the same, from the joints the hand would come to stand in at xyz (12-24
        the Ignite's port: both ends clear one by one, the elbow met the housing between them).  Nothing moves.  Free as well where only what the hand holds meets something on that way: it goes
        into a port there.  -> would()'s dict; {"free": False, "why": "line", "part", "thing", "share"} where a part of the robot stops it, "share": how far along."""
        first = self._asked_move(ses, hand, xyz, R)
        got = self._found(first)
        s = self._stand_in(ses, first) if got.get("free") else None
        if s is None:
            return got
        o = self._asked_move(s, hand, to, R)
        if o.get("status") != "asked":
            return {"free": False, "why": "line", "part": None, "thing": None, "share": None}
        w = o.get("way")
        part, inside = str((w.info.get("part") if w is not None else None) or "held"), (w.info.get("goal_inside") if w is not None else None) or {}
        if part.startswith("held") and str(inside.get("part") or "held").startswith("held"):      # (_twohand/around.py names what a hand holds "held ..", and of a way only the first that meets something)
            return got
        if getattr(w, "led_from", None) is not None and not w.goals:              # 12-25 (HOST2_PORT_AXIS): on the straight way a part of the robot meets something; bent another way the arm comes in along the axis
            return dict(got, bent=True)
        if part.startswith("held"):                                               # what is held comes first, a part of the hand stands inside something at the end
            return {"free": False, "why": "line", "part": inside["part"], "thing": inside.get("thing"), "share": None}
        return {"free": False, "why": "line", "part": part, "thing": ", ".join((w.info.get("in_the_way") or [])[:2]), "share": w.info.get("at_share")}

    def would(self, ses, hand, xyz, R) -> dict:
        """What move(hand -> xyz, the palm turned R, both in the action frame) finds before it moves: its own inverse kinematics and its own look at the room, nothing
        moves.  -> {"free": bool, "why": None | IK_UNREACHABLE | goal_inside | in_the_way, "part", "thing", "mm"}; mm: how far short, or how deep inside (HOST2_ONE_WORD=1: the overlap, and
        "back_mm": how far away the hand, turned so, is clear of it)."""
        return self._found(self._asked_move(ses, hand, xyz, R))

    @staticmethod
    def _found(o) -> dict:
        """would() from what the asked move said."""
        if o.get("status") != "asked":
            return {"free": False, "why": o.get("reason"), "mm": o.get("ik_best_mm")}
        w = o.get("way")
        g = None if w is None else w.info.get("goal_inside")
        if g:
            return {"free": False, "why": "goal_inside", "part": g["part"], "thing": g["thing"], "mm": g["depth_mm"], **({"back_mm": g["back_mm"]} if g.get("back_mm") else {}),
                    **({"goes": True} if not w.goals and os.environ.get("HOST2_FALSE_NO", "0") == "1" else {})}      # HOST2_FALSE_NO: what it met there stands loose: the move itself goes on, straight, until it touches
        if w is not None and w.goals:
            return {"free": False, "why": "in_the_way", "thing": ", ".join((w.info.get("in_the_way") or [])[:2])}
        return {"free": True, "why": None}

    def stands_clear(self, ses, hand, xyz, R, skip=()):
        """Does this hand with its wrist, the fingers as they are now, stand clear of the room (but for the things named in skip) with its palm at xyz, turned R (action frame)?  The joints
        and the picture of openings(); nothing moves, no way there is looked for (12-23: about 0.3 s, where would() needs 1.5)."""
        from rua.bodies._twohand.around import GOAL_DEEP_M
        from rua.bodies.unitree_g1d_dex3 import around as AW

        if not AW.on():
            return None
        d = self._least_gap(ses, hand, xyz, R, skip)
        return d is not None and d >= -GOAL_DEEP_M

    def gap_at(self, ses, hand, xyz, R):
        from rua.bodies.unitree_g1d_dex3 import around as AW

        return self._least_gap(ses, hand, xyz, np.asarray(R, float) @ ses.M[hand]) if AW.on() else None

    def _least_gap(self, ses, hand, xyz, R, skip=()):
        from rua.bodies.unitree_g1d_dex3 import around as AW, session as SM

        f, joints, R1 = AW.finder(ses), ses.torso + ses.arm[hand], np.asarray(R, float)
        ok, q, _p, _r = ses._ik_model([SM._Task(hand, ses.grasp_local, np.zeros(3), R1, np.asarray(xyz, float), R1)], joints, ses.qdict(ses.tgt), iters=100, seeds=ses._seeds({hand}), settle=0)
        if not ok:
            return None
        q1 = dict(ses.qdict(), **{n: float(q[n]) for n in joints})
        mv, sc = f.picture(joints, q1, (ses.root_R, ses.root_p))
        own = [mv.link[l][0] for l in (f.b["palms"][hand][0], f"{hand}_wrist_pitch_link", f"{hand}_wrist_roll_link") if l in mv.link]
        D = sc.pairs([[q1[n] for n in joints]])[0][np.isin(sc.lf, own)][:, ~(sc.own | things_in(f, sc, skip))]
        return float(D.min()) if D.size else math.inf

    def straighten(self, ses, name, hand, pose_w, write) -> dict:
        """The thing in the hand upright: the hand is turned about the point it holds it at by as much as the thing leans, thing and hand together.
        pose_w: its root pose [p, q] in the world; write(root pose): puts it there with its cap.  Part of a hand-over only (assist.give), as take(): an NMR tube
        came to hang 1 to 5 deg askew when the fingers closed on it, another angle each time, and its rack leaves it 2 mm.  -> {ok, why_not, turned_deg, holding}"""
        import torch as t

        from rua.host2.room.carry import R2q, q2R

        S, SM, J = self.S, self.SM, ses.J
        p, R = np.asarray(pose_w[:3], float), q2R([float(c) for c in pose_w[3:7]])
        u = R[:, 2]
        k = np.cross(u, [0.0, 0.0, 1.0])
        ang = math.atan2(float(np.linalg.norm(k)), float(u[2]))
        if ang < 1e-4:
            return {"ok": True, "turned_deg": 0.0, "holding": ses.holding(hand)}
        k = k / np.linalg.norm(k)
        K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
        D = np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * K @ K
        q, tgt = ses.q.copy(), ses.tgt.copy()
        now = {n: float(q[i]) for n, i in J.items()}
        pa, Ra, _T, _F = ses._model_pose(now, hand, ses.grasp_local)
        p0, R0, _T, _F = ses._model_pose(now, hand, np.zeros(3))
        rel_p, rel_R = R0.T @ (ses.RA.T @ (p - ses.oA) - p0), R0.T @ (ses.RA.T @ R)
        ok, qg, _pe, _re = ses._ik_model([SM._Task(hand, ses.grasp_local, pa, Ra, pa, ses.RA.T @ D @ ses.RA @ Ra)], list(ses.arm[hand]), now, seeds=())
        new = dict(now, **{n: float(v) for n, v in qg.items()})
        if not ok or max(abs(new[n] - now[n]) for n in ses.arm[hand]) > 0.6 or ses._clear_model(new, hand) > max(S.ARMS_CLEAR_MARGIN_M, ses._clear_model(now, hand)):
            return {"ok": False, "why_not": "no arm pose for that turn"}
        for n in ses.arm[hand]:
            q[J[n]] = new[n]
            tgt[J[n]] = float(tgt[J[n]]) + new[n] - now[n]
        p1, R1, _T, _F = ses._model_pose(new, hand, np.zeros(3))
        ses.robot.write_joint_state_to_sim_index(position=t.tensor(q, dtype=t.float32).unsqueeze(0), velocity=t.zeros(1, len(ses.names)))
        ses.tgt = tgt.copy()
        write([*(ses.RA @ (p1 + R1 @ rel_p) + ses.oA), *R2q(ses.RA @ R1 @ rel_R)])
        ses._step(self.TAKE_STEPS)
        return {"ok": True, "turned_deg": math.degrees(ang), "holding": ses.holding(hand)}

    def follow(self, ses, pts, *, lookahead_m=0.45, end_tol_m=0.04, log_every=0):
        """Room scene: drive the carried base continuously along the polyline pts (world xy, from where it stands) without
        stopping at the way-points - pure pursuit on the base's true pose, the body's own speed / acceleration limits (Spec:
        BASE_V_MAX_MS, BASE_W_MAX_DEGS; vendor sysid BASE_LIN/ANG_ACC/DEC), its own whole-body contact rule every physics step (a hit
        stops the base where it is, as Session._drive) and its own stall rule (CARRY_STALL_STEPS).  The body's own base control is
        not changed; this is used only between the room's way-points, the station's own move follows it (route.walk).
        -> {status 'reached' | 'stopped', reason, message, steps, path_m, ...contact info}."""
        S, SM = self.S, self.SM
        P = [np.asarray(p, float) for p in pts]
        seg = [float(np.linalg.norm(P[i + 1] - P[i])) for i in range(len(P) - 1)]
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        total = float(cum[-1])
        if total < 1e-3:
            return {"status": "reached", "reason": None, "message": "already there", "steps": 0, "path_m": 0.0}
        vmax, wmax = float(S.BASE_V_MAX_MS), math.radians(S.BASE_W_MAX_DEGS)
        dec = float(S.BASE_LIN_DEC_MS2) * 0.5                     # planning the slow-down with half the deceleration (as _drive)
        dt = float(ses.dt)

        def at(s):
            s = min(max(s, 0.0), total)
            i = min(int(np.searchsorted(cum, s, side="right")) - 1, len(seg) - 1)
            return P[i] + (P[i + 1] - P[i]) * ((s - cum[i]) / max(seg[i], 1e-9)), i

        def project(xy, s_lo):
            best, bs = 1e18, s_lo
            for i in range(len(seg)):
                if cum[i + 1] < s_lo - 1e-9:
                    continue
                d = P[i + 1] - P[i]
                t = float(np.clip((xy - P[i]) @ d / max(seg[i] ** 2, 1e-12), 0.0, 1.0))
                s = max(s_lo, float(cum[i] + t * seg[i]))
                q, _ = at(s)
                e = float(np.linalg.norm(xy - q))
                if e < best - 1e-9:
                    best, bs = e, s
            return bs, best

        ses.brake(False)
        held = {s: ses.gripped(s) for s in SIDES}
        f0 = {s: ses.ext_force(s, held[s]) for s in SIDES}
        c0 = ses._contact_start(held)
        cap = int((float(S.BASE_TIMEOUT_S) + total / 0.25) / dt)
        st = {"v": 0.0, "w": 0.0}
        s_now, steps, best_s, best_k = 0.0, 0, 0.0, 0
        status, reason, msg, info = "reached", None, "", {}
        v_sum, max_dev, turned = 0.0, 0.0, 0
        while True:
            xy = np.asarray(ses.root_p[:2], float)
            s_now, dev = project(xy, s_now)
            max_dev = max(max_dev, dev)
            rem = total - s_now + float(np.linalg.norm(xy - P[-1])) * (s_now >= total - 1e-6)
            if float(np.linalg.norm(xy - P[-1])) < end_tol_m:
                break
            la, _ = at(s_now + lookahead_m)
            if s_now + lookahead_m >= total:
                la = P[-1]
            vec = la - xy
            he = (math.atan2(vec[1], vec[0]) - ses.yaw + math.pi) % (2 * math.pi) - math.pi
            ld = max(float(np.linalg.norm(vec)), 1e-3)
            dist_end = float(np.linalg.norm(P[-1] - xy)) if s_now >= total - lookahead_m else rem
            if abs(he) > math.radians(45):                       # far off the path's direction: turn on the spot first
                v_want, turned = 0.0, turned + 1
                w_want = max(-wmax, min(wmax, float(S.BASE_NEAR_KP_ANG) * he))
            else:
                v_want = min(vmax, math.sqrt(2 * dec * max(dist_end, 0.0)) * 0.8 + 0.01, vmax * max(0.2, math.cos(he)) )
                if abs(math.sin(he)) > 1e-6:                    # the turn rate pure pursuit asks must stay within the Spec's yaw rate
                    v_want = min(v_want, wmax * ld / (2 * abs(math.sin(he))))
                w_want = max(-wmax, min(wmax, 2 * v_want * math.sin(he) / ld + 1.5 * he))
            st["v"] = SM._slew(st["v"], v_want, S.BASE_LIN_ACC_MS2, S.BASE_LIN_DEC_MS2, dt)
            st["w"] = SM._slew(st["w"], w_want, S.BASE_ANG_ACC_RADS2, S.BASE_ANG_DEC_RADS2, dt)
            ses._cmd = [st["v"], st["w"]]
            ses._step()
            steps += 1
            v_sum += abs(st["v"])
            hit = ses._contact_check(c0, f0, held)
            if hit is not None:
                ses._cmd = [0.0, 0.0]
                ses._hold = [float(ses.root_p[0]), float(ses.root_p[1]), float(ses.yaw)]
                status, reason, msg, info = "stopped", "contact", "while the base followed the aisle path: " + hit[0], dict(hit[1])
                break
            prog = s_now + (0.0 if abs(he) <= math.radians(45) else -abs(he))
            if prog > best_s + 1e-3 or abs(st["w"]) > 0.05:
                best_s, best_k = max(best_s, prog), steps
            elif steps - best_k >= int(S.CARRY_STALL_STEPS):
                ses._cmd = [0.0, 0.0]
                status, reason = "stopped", "no_progress"
                msg = f"the base made no progress along the aisle path for {S.CARRY_STALL_STEPS * dt:.1f} s ({total - s_now:.2f} m left)"
                break
            if steps >= cap:
                ses._cmd = [0.0, 0.0]
                status, reason, msg = "stopped", "step_cap", f"the path was not finished in {cap * dt:.0f} s"
                break
        # brake to a stop on the Spec's deceleration (no jump)
        while abs(st["v"]) > 1e-3 or abs(st["w"]) > 1e-3:
            st["v"] = SM._slew(st["v"], 0.0, S.BASE_LIN_ACC_MS2, S.BASE_LIN_DEC_MS2, dt)
            st["w"] = SM._slew(st["w"], 0.0, S.BASE_ANG_ACC_RADS2, S.BASE_ANG_DEC_RADS2, dt)
            ses._cmd = [st["v"], st["w"]]
            ses._step()
            steps += 1
        ses._cmd = [0.0, 0.0]
        out = {"status": status, "reason": reason, "message": msg, "steps": steps, "sim_s": round(steps * dt, 3), "path_m": round(total, 3),
               "done_m": round(s_now, 3), "avg_speed_ms": round(s_now / max(steps * dt, 1e-9), 3), "max_dev_m": round(max_dev, 3),
               "turn_on_spot_steps": turned, "contact_peak_body_n": round(float(c0.get("peak", 0.0)), 2)}
        out.update(info)
        return out

    def footprint_m(self, ses):
        """Body-frame footprint box (x_lo, x_hi, y_lo, y_hi) of the body as it stands now, from Spec numbers: the chassis outline
        (+ the arms' carry-pose margin, ARMS_CLEAR_MARGIN_M: tucked arms are inside it).  route.measure_radius gives the measured one."""
        S = self.S
        m = float(S.ARMS_CLEAR_MARGIN_M)
        return (-float(S.CHASSIS_HALF_LENGTH_M) - m, float(S.CHASSIS_HALF_LENGTH_M) + m,
                -float(S.CHASSIS_HALF_WIDTH_M) - m, float(S.CHASSIS_HALF_WIDTH_M) + m)

    # ---- bridges1
    def gripped(self, ses, hand):
        """The object the thumb and one more finger of this hand press on (it may still stand on something): Session.gripped."""
        return ses.gripped(hand)

    def from_action(self, ses, p_a):
        return ses.RA @ np.asarray(p_a, float) + ses.oA

    # ---- the hand interface (HandBody), body-specific half
    ROLL_AXIS_IN_HAND = (1.0, 0.0, 0.0)   # spec.py: R_hand = Rz(yaw) Ry(pitch) Rx(roll), hand frame x along the fingers

    def grasp_pose_w(self, ses, hand):
        """(grasp point, hand-frame rotation, roll axis), world: the point is grasp_w (the grip point, 12-21 body2); the rotation is
        Session.hand_pose's palm rotation times the pack's PALM_IN_HAND (ses.M)."""
        _p, Rp = ses.hand_pose(hand)
        R = ses.RA @ (Rp @ ses.M[hand].T)
        return self.grasp_w(ses, hand), R, R @ np.array(self.ROLL_AXIS_IN_HAND)

    def hand_command(self, ses, hand):
        return {"shape": (getattr(ses, "shape", None) or {}).get(hand), "value": None}

    def hand_link_paths(self, ses, hand):
        return [ses.link_path[n] for n in ses.sense_links[hand] if n in ses.link_path]

    def part_forces_w(self, ses, hand, name):
        if name not in ses.obj_names:
            return None
        k = ses.obj_names.index(name)
        return dict({f: sum(ses.f_mat[ses.si[ln], k] for ln in ls) for f, ls in ses.finger_links[hand].items()}, palm=ses.f_mat[ses.si[f"{hand}_hand_palm_link"], k])

    def contact_n(self, ses, hand, obj):
        """|sum of the contact forces between this hand's sensed links and obj| (Session.f_mat, filtered contact view), N."""
        if obj not in ses.obj_names:
            return 0.0
        k = ses.obj_names.index(obj)
        return float(np.linalg.norm(sum(ses.f_mat[ses.si[n], k] for n in ses.sense_links[hand])))

    def watched_objects(self, ses):
        return list(ses.obj_names)


class H2Plus(HandBody):
    """Unitree H2 Plus (pelvis held by five virtual driven joints).  Same contract; the pack's spawn() is split here into the cfg
    (articulation_cfg) and what it does to the stage before the simulation starts (after_spawn), because the scene spawns the cfg."""
    HANDS = SIDES
    DEFAULT_HAND = "right"               # the hand a rule asks about when no point picks one

    name = "unitree_h2plus"
    place_base = _place_base

    def __init__(self):
        from rua.bodies.unitree_h2plus import session as SM
        from rua.bodies.unitree_h2plus import spec as S
        from rua.bodies.unitree_h2plus.sim import cfg as CFG

        self.SM, self.S, self.CFG = SM, S, CFG
        self.physics_dt = float(S.PHYSICS_DT_S)
        # start / default standoff of the toes from the station line: 0.14 m, the stance the pack's own check makes its bench
        # grasps from (checks/primitives_check.py STAND_BACK); at the Spec's 0.06 the standing-pose hands touch a 0.857 m bench
        # (measured in the lab scene 12-18: move stopped by contact 26.8 N, tuck blocked at 0.265 m)
        # 12-22: 0.24 in the lab's rooms (was 0.14).  The room's floor plan wants the walking body's half width + 3 cm (0.36 m) free round the frame's
        # origin where it stands (room/nav.approach_at); 0.14 put the ankles 0.30 m from the bench, so NONE of lab 1's 71 stations took this body at its
        # own standing distance and the task's pads could not be laid out for it.  At 0.24 the toes' reach over the bench is that of the G1-D's front at 0.30
        self.v_default = float(os.environ.get("HOST2_H2PLUS_V_M") or 0.24)
        import dataclasses

        # the contract's default v_m (what a base without v_m uses) is this body's standoff in the lab, not the pack's 0.06 (round 2:
        # its hands touched the bench at 0.06); host2 fills it in (session._act_main) and the manual's last paragraph says so
        self.spec = dataclasses.replace(S.SPEC, base_v_default_m=self.v_default)
        self.ax = float(CFG.kin.body_constants(CFG.kin.Model())["foot_frame"]["left"][0])
        self.front_x, self.front_name = float(S.FOOT_X_M[1]), "the toes"          # what stands foremost, as the chassis front of a body on wheels
        self.park = (0.0, 0.0)
        self._ready = {}

    def articulation_cfg(self, p):
        """session.spawn()'s cfg: spawned at the world origin, unturned; where it stands is the start value of the hold joints."""
        from isaaclab.actuators import ImplicitActuatorCfg

        SM, S, CFG = self.SM, self.S, self.CFG
        cfg = CFG.make_cfg("/World/Robot", fix_root=True, self_collision=bool(S.HAND_SELF_COLLISION), pos=(0.0, 0.0, CFG.PELVIS_HEIGHT_STANDING),
                           hand_armature=S.HAND_ARMATURE, contact_sensors=True)
        self.park = (float(p[0]), float(p[1]))
        cfg.init_state.joint_pos = {**cfg.init_state.joint_pos, "hold_x_joint": p[0] - self.ax, "hold_y_joint": p[1],
                                    "hold_z_joint": float(p[2]), "hold_yaw_joint": 0.0, "hold_pitch_joint": 0.0}
        lin = SM.HOLD_JOINTS[:3]
        cfg.actuators["pelvis_hold"] = ImplicitActuatorCfg(
            joint_names_expr=list(SM.HOLD_JOINTS), stiffness={**{j: S.HOLD_K_N_M for j in lin}, **{j: S.HOLD_TURN_K_NM_RAD for j in SM.HOLD_HINGES}},
            damping={**{j: S.HOLD_D_NS_M for j in lin}, **{j: S.HOLD_TURN_D_NMS_RAD[j] for j in SM.HOLD_HINGES}},
            effort_limit_sim={j: S.HOLD_EFFORT_LIMIT for j in SM.HOLD_JOINTS}, velocity_limit_sim={j: S.HOLD_VELOCITY_LIMIT for j in SM.HOLD_JOINTS})
        return cfg

    def after_spawn(self, path, stage):
        from pxr import Sdf, Usd, UsdPhysics

        SM, S = self.SM, self.S
        import carb

        carb.settings.get_settings().set_bool("/physics/disableContactProcessing", False)
        fr = self.CFG.finish_fix_root(path, stage)
        hold = SM.add_pelvis_hold(path, stage)
        n = 0
        for p in Usd.PrimRange(stage.GetPrimAtPath(path)):
            if p.HasAPI(UsdPhysics.RigidBodyAPI) and p.GetName() not in SM.HOLD_LINKS:
                if "PhysxContactReportAPI" not in p.GetAppliedSchemas():
                    p.AddAppliedSchema("PhysxContactReportAPI")
                p.CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float).Set(0.0)
                n += 1
        out = {"fix_root": fr, "hold": hold, "contact_links": n, "finger_skin_links": SM.finger_skin(path, stage)}
        if S.HAND_SELF_COLLISION and hands_collide(S.HANDS_COLLIDE):        # 12-22: this body's links are nested in the room's stage too: the filter on the links takes out every pair
            out["hands_collide"] = narrow_self_collision(path, stage, self.solid)
        elif S.HAND_SELF_COLLISION:
            SM.filter_self_collision(path, stage)
        return out

    @staticmethod
    def solid(a, b):
        """The pairs of links that meet when HOST2_HANDS_COLLIDE is on, as on the other body: one arm from the elbow down against the other's, a hand against the torso
        and the head.  The fingers of one hand among themselves stay as they were (the hand's stored grips were taken without those contacts)."""
        side = {n: n.split("_")[0] for n in (a, b)}
        hand = {n: side[n] in SIDES and ("_hand_" in n or any(f"_{f}_" in n for f in ("thumb", "index", "middle", "ring", "pinky"))) for n in (a, b)}
        low = {n: hand[n] or (side[n] in SIDES and any(f"_{w}_" in n for w in ("elbow", "wrist"))) for n in (a, b)}
        return (low[a] and low[b] and side[a] != side[b]) or (hand[a] and b in ("torso_link", "head_link", "head_pitch_link", "head_yaw_link"))

    def make_session(self, sim, robot, path, *, stations, objects, station, floor_z, log):
        q = _np(robot.data.joint_pos)[0]
        names = list(robot.joint_names)
        bx = float(q[names.index("hold_x_joint")]) + self.ax
        by = float(q[names.index("hold_y_joint")])
        ses = self.SM.Session(sim, robot, path, objects=objects, stations=stations, base_xy=(bx, by), base_yaw=0.0, station=station)
        ses.log = log or ses.log
        return ses.start()

    def frame_from_front(self, ox, oy, u, v, yaw=0.0, direction=(0.0, -1.0)):
        """Action-frame origin (x, y) (between the ankles) of the body whose toes stand v m before the station's front line at u,
        facing yaw - the pack's own base rule (Session._c_base: origin + u d - (v + FOOT_X_M[1]) f)."""
        f = (math.cos(yaw), math.sin(yaw))
        toe = float(self.S.FOOT_X_M[1])
        return (ox + u * direction[0] - (v + toe) * f[0], oy + u * direction[1] - (v + toe) * f[1])

    def place(self, ses, x, y, z_floor, yaw, station):
        """The hold joints written to the new base pose (the pelvis held there), the robot at rest, a short settle."""
        import torch

        ses.base = [float(x), float(y), float(yaw)]
        ses.station = station
        r = ses.robot
        # 12-21 h2room: a placement starts the body in its standing pose (the spawn's default joints, arms in the carry pose, hands
        # open) - the session's targets start from the joints as they are (so a session made again where the body stands keeps them),
        # and after the scene build the joints are not the standing pose
        q = _np(r.data.default_joint_pos)[0].astype(float).copy()
        # ... and the pelvis' height with it: a posture of the step before (knees bent) pressed the feet of the straight legs into the floor
        ses.h_cmd = ses.h_user = float(ses.const["pelvis_height_standing"])
        ses.hip_cmd = ses.back_cmd = ses.lift = 0.0
        ses.q_cmd[:] = q
        ses.q_cmd[ses.hold_ids] = ses._hold_q()
        q[ses.hold_ids] = ses.q_cmd[ses.hold_ids]
        r.write_joint_state_to_sim_index(position=torch.tensor(q[None], dtype=torch.float32), velocity=torch.zeros(1, len(q)))
        for _ in range(int(round(0.5 / (self.S.CONTROL_DT_S)))):
            ses._tick()
        ses.foot0 = {s: ses._body_b(f"{s}_ankle_pitch_link")[1].copy() for s in SIDES}

    def hold(self, ses, n):
        for _ in range(max(1, int(math.ceil(n / self.S.SUBSTEPS)))):
            ses._tick()

    def finger_link_paths(self, ses):
        from pxr import Usd, UsdPhysics

        from isaaclab.sim.utils.stage import get_current_stage

        st = get_current_stage()
        return sorted(str(p.GetPath()) for p in Usd.PrimRange(st.GetPrimAtPath(ses.prim_path)) if p.HasAPI(UsdPhysics.RigidBodyAPI)
                      and any(p.GetName().startswith(f"{s_}_{f}_") for s_ in ("left", "right") for f in self.S.FINGERS))

    def rewatch(self, ses, objects):
        """The body's contact views re-made over another set of objects ({name: (asset, path)}) - the views Session.start makes
        (watched links filtered by the objects, the objects' own net forces) - so holding and contact stops work at the new station."""
        from isaaclab_physx.physics import PhysxManager
        from pxr import Usd, UsdPhysics

        from isaaclab.sim.utils.stage import get_current_stage

        held = {o for o in (ses.holding or {}).values() if o}
        ses.objects = dict(objects)
        ses.assets = [ses.robot] + [o for o, _ in ses.objects.values()]
        ses.onames = list(ses.objects)
        stage = get_current_stage()
        path = {p.GetName(): str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath(ses.prim_path)) if p.HasAPI(UsdPhysics.RigidBodyAPI)}
        sv = PhysxManager.get_physics_sim_view()
        opaths = [ses.objects[n][1] for n in ses.onames]
        ses.cv = sv.create_rigid_contact_view([path[n] for n in ses.watch], filter_patterns=[opaths] * len(ses.watch)) if opaths else \
            sv.create_rigid_contact_view([path[n] for n in ses.watch])
        ses.ov = sv.create_rigid_contact_view(opaths) if opaths else None
        ses.omass = self.SM.masses_now(ses.objects)
        ses.net = np.zeros((len(ses.watch), 3))
        ses.mat = np.zeros((len(ses.watch), max(1, len(ses.onames)), 3))
        ses.onet = np.zeros((max(1, len(ses.onames)), 3))
        ses.grip_keep = {k: (v if v in ses.objects else None) for k, v in ses.grip_keep.items()}
        ses._tick()
        return {"watched": len(ses.onames), "held_before": sorted(held)}

    def _link_w(self, ses, name, local):
        p = ses.pose[ses.bidx[name]]
        return p[:3] + self.SM.quat_R(p[3:7]) @ np.asarray(local, float)

    def fingertip_palm_w(self, ses, hand, finger):
        return None

    def fingertip_w(self, ses, hand, finger):
        """World point of a finger's tip (the pack's TIP_IN_DP on the distal link = the URDF <finger>_fingertip frame, the point the
        body's own press drives to the key: session._tip_pt).  Until 12-19 this was the pad (PAD_IN_DP, 8 mm short of the tip and 6 mm
        to the side): the scene's press rule then read the fingertip 10 mm short of a key face the finger stood on (round 3)."""
        return self._link_w(ses, f"{hand}_{finger}_DP", self.S.TIP_IN_DP[finger])

    def link_says(self, link) -> str:
        """(skills/door/swing.py): 'left_thumb_DP' -> 'left_hand_thumb', 'left_hand_C_MC' -> 'left_hand_palm'; every other link its own name."""
        from rua.bodies.unitree_h2plus.around import part_name

        n = part_name(str(link))
        return n if "_hand_" in n else str(link)

    def pairs_w(self, ses, hand):
        e = {f: self.fingertip_w(ses, hand, f) for f in self.S.TIP_IN_DP}
        return [(e["thumb"], e[f]) for f in e if f != "thumb"]

    def hand_points_w(self, ses):
        return [ses.pose[ses.bidx[b]][:3].copy() for b in ses.bodies if (("hand" in b or "wrist" in b or any(f"_{f}_" in b for f in self.S.FINGERS))
                                                                       and b not in self.SM.HOLD_LINKS)]

    def grasp_w(self, ses, hand):
        """Where the hand holds (12-21 h2room, as the G1-D's body2 fix): Session.grip_centre from the live finger poses - midway between
        the thumb pad and the touching opposing pads for a shape whose thumb opposes fingers, else the pack's palm GRASP_POINT."""
        return self.from_action(ses, ses.grip_centre(hand))

    def actuate_motion(self, ses, a, n):
        """actuate (12-21 h2room): the holding hand's thumb pushes on what it touches and comes back over the n physics steps
        (Session.thumb_stroke); the other fingers keep their targets."""
        return {"thumb_stroke": ses.thumb_stroke(a["hand"], n)}

    def holding(self, ses, hand):
        return (getattr(ses, "holding", None) or {}).get(hand)

    def bears(self, ses, hand, obj) -> bool:
        return self.gripped(ses, hand) == obj and ses.lifted_share(obj) > 0.5

    def pushed_by_else(self, ses, obj):
        """12-23 (HOST2_HELD_ALONE): the force on a named object from anything that is not this robot, world frame, N."""
        return sum(ses._others_on(o) for o in ses._piece(obj))

    def to_action(self, ses, p_w):
        return ses._to_base(p_w)

    def dir_to_action(self, ses, v_w):
        return self.SM.Rz(-ses.base[2]) @ np.asarray(v_w, float)

    def opening(self, ses, hand):
        try:
            return float(ses.observe()["hands"][hand]["opening_m"])
        except Exception:  # noqa: BLE001
            return 0.0

    def observe(self, ses):
        return ses.observe()

    def act(self, ses, a):
        return self.act_routed(ses, a, lambda s_, a_: s_.act(a_))

    TRIED_MM = {"pinch": (40, 60, 90, 125, 164), "power": (60, 90, 120, 155, 195), "tripod": (60, 90, 125, 167), "tip": (40, 90, 164), "nip": (25, 49)}      # openings tried; the last: the shape's largest

    def open_words(self, shape, openings) -> str:
        """'pinch open 40 to 60 mm (value -0.51 to -0.27)': openings (m) of a shape with the values of the hand call that ask for them (as the G1-D's)."""
        if os.environ.get("HOST2_OPEN_GAPS", "0") == "1":        # "40 to 126 mm" stood there although 55, 75 and 100 mm had been tried and touch
            return open_runs(shape, openings, self.TRIED_MM[shape])
        lo, hi, most = 1e3 * min(openings), 1e3 * max(openings), float(self.TRIED_MM[shape][-1])
        val = lambda mm: f"{min(1.0, 2.0 * mm / most - 1.0):.2f}"  # noqa: E731
        many = hi > lo + 0.5
        return f"{shape} open {lo:.0f}" + (f" to {hi:.0f}" if many else "") + f" mm (value {val(lo)}" + (f" to {val(hi)}" if many else "") + ")"

    def openings(self, ses, hand, poses, tried=None, whole=False):
        """HandBody.openings: the hand on the robot model at the pose, its waist and arm as they get there, against the room as it stands now (the way finder's picture)."""
        from rua.bodies._twohand.around import GOAL_DEEP_M
        from rua.bodies.unitree_h2plus import around as AW

        if not AW.on():
            return None
        f, joints, out = AW.finder(ses), list(ses.waist) + list(ses.arm[hand]), {}
        for shape, (xyz, R) in poses.items():
            q = AW.arm_at(ses, hand, xyz, np.asarray(R, float) @ self.SM.R_REF)
            if q is None:
                continue
            q1, out[shape] = dict(AW.qdict(ses), **q), []
            for mm in (tried or self.TRIED_MM).get(shape, ()):
                q1.update(ses.shape_goal(hand, shape, ses.s_of_opening(shape, 1e-3 * mm)))
                mv, sc = f.picture(joints, q1, AW.root_w(ses))
                own = [mv.link[f"{hand}_{l}"][0] for l in ("hand_C_MC", "wrist_yaw_link", "wrist_pitch_link", "wrist_roll_link") if f"{hand}_{l}" in mv.link]      # the hand and the wrist behind it
                D = sc.pairs([[q1[n] for n in joints]])[0]
                D = (D if whole else D[np.isin(sc.lf, own)])[:, ~sc.own]      # whole: arms, trunk and head too, as they stand with the hand there
                if not D.size or float(D.min()) >= -GOAL_DEEP_M:
                    out[shape].append(1e-3 * mm)
        return out

    # the three looks of the other body's an earlier check / an earlier check, with this hand.  A fact or a turn that asks for them (HandBody: "None: a body that does not say") is there for this
    # body only with the setting that brought it: with all of these off its texts and moves are as before.
    OVER_LINKS = ("_hand_C_MC",) + tuple(f"_{f}_{p}" for f in ("index", "middle", "ring", "pinky") for p in ("MCP_VL", "PP"))      # the palm and the fingers' first pieces
    CLEAR_GAP_M = G1D.CLEAR_GAP_M

    @staticmethod
    def cap_room(rc) -> tuple:
        """HandBody.cap_room of this hand (the maker's meshes at the grips it had caps with, nearstart.CAP_GRIPS: tripod at pitch 36, nip at 30).  Heights over the cap's foot: palm 95 mm
        (nip 67), wrist 140 (105), the fingers that do not hold, straight on past the cap to the little finger's side, 41 (25); each asked 10 to 30 mm lower, as the first body's."""
        over = (-0.02, 0.0, 0.0225, 0.045, 0.065)            # the little finger's side is +: the left hand; the right one is its mirror
        if rc > 0.0145:
            return 0.022, (1.0, -1.0), (((-0.12, -0.09), over, 0.11), ((-0.05, -0.01, 0.03), over, 0.080), ((0.05, 0.085, 0.12), (0.03, 0.05, 0.07), 0.030))
        return 0.018, (1.0, -1.0), (((-0.17, -0.13), over, 0.090), ((-0.10, -0.06, -0.02), over, 0.055), ((0.03, 0.075), (0.03, 0.05, 0.075, 0.095), 0.018))

    @staticmethod
    def _asked_with(*names) -> bool:
        return any((os.environ.get(k) or "0") not in ("0", "") for k in names)

    @property
    def would(self):
        if not self._asked_with("HOST2_PLACE_TURN", "HOST2_TIP_HAND_AT"):
            raise AttributeError("would")
        return self._would

    @property
    def stands_clear(self):
        if not self._asked_with("HOST2_PLACE_TURN", "HOST2_TIP_HAND_AT"):
            raise AttributeError("stands_clear")
        return self._stands_clear

    # (skills/door/far.py gap()): an open hand flat before a leaf has its grasp point this far off the leaf's face.  This hand's grasp point lies 29 mm in front of the open
    # hand (the thumb's root; the fingers 49), 31 mm in front of the wrist's last link, 20 mm in front of the forearm when hand and forearm are level (the maker's hulls, model/spheres.json): the first body's 65 mm would hold it 0.1 m off
    FLAT_GAP_M = 0.005
    BACK_M = 0.125                 # (shape_place.py): this hand's open fingers reach 88 (open) to 119 mm (pinch, tripod) past their grip point, the first body's 92
    LEGS_M = 0.95                  # (labtask/stand_clear.py): legs and hips up to here stay where they are when the trunk leans (the pelvis 1.04 m up); a chassis: swing.LOW_M

    # two of the first body's looks with this hand, each with a switch of its own beside the first body's (host_up.sh); off: this body says nothing of it, its texts are as before
    @property
    def closes_on(self):
        """As G1D.closes_on (HOST2_KNOB_HOLDS), with all five digits (bodies/unitree_h2plus/closes.py)."""
        if not self._asked_with("HOST2_H2PLUS_KNOB_HOLDS"):
            raise AttributeError("closes_on")
        from rua.bodies.unitree_h2plus import closes as CL

        return CL.closes_on

    @property
    def hand_room(self):
        """As G1D.hand_room (HOST2_BESIDE_ROOM) (bodies/unitree_h2plus/hand_room.py)."""
        if not self._asked_with("HOST2_H2PLUS_BESIDE_ROOM"):
            raise AttributeError("hand_room")
        from rua.bodies.unitree_h2plus import hand_room as RO

        return RO.room

    @property
    def follows(self):
        """As G1D.follows (HOST2_DOOR_FACTS5); without that setting this body says nothing of it."""
        if not self._asked_with("HOST2_DOOR_FACTS5"):
            raise AttributeError("follows")
        return self._follows

    def _follows(self, ses, hand, xyz, R, centre, axis, deg, led=True):
        """led: the first body's second plan (HOST2_TURN_LED); this one's turn has waist and arm together from the first degree, there is one answer."""
        from rua.bodies.unitree_h2plus import follow as FO

        return FO.follow_deg(ses, hand, xyz, R, centre, axis, deg)

    @property
    def stands_so(self):
        if not self._asked_with("HOST2_DOOR_FACTS5"):
            raise AttributeError("stands_so")
        return self._stands_so

    def _stands_so(self, ses, hand, xyz, R, shape="open", open_m=None) -> dict:
        """As G1D.stands_so: does the whole robot have room with this hand's grasp point at xyz, the hand turned R (action frame), its fingers in that shape, open so far (None: all the way)?"""
        goal = ses.shape_goal(hand, shape, 0.0 if open_m is None or shape not in self.S.APERTURE_TABLE else ses.s_of_opening(shape, open_m))
        ids = [ses.idx[n] for n in goal]
        was = ses.q[ids].copy(), ses.q_cmd[ids].copy()
        ses.q[ids] = ses.q_cmd[ids] = list(goal.values())          # in the picture only: nothing is driven before they are put back
        try:
            w = self._would(ses, hand, xyz, np.asarray(R, float) @ self.SM.R_REF)
        finally:
            ses.q[ids], ses.q_cmd[ids] = was
        return {"room": w.get("why") in (None, "in_the_way"), "part": w.get("part"), **({"thing": w["thing"], "mm": w.get("mm")} if w.get("why") == "goal_inside" and w.get("thing") else {})}

    def low_clear(self, ses, hand, xy, zs, rows, wide_m, skip=(), opens=None, over=False):
        """HandBody.low_clear with this hand (as G1D.low_clear: the hand's own links alone, no arm asked, open, on the way and closed to the thing)."""
        from rua.bodies.unitree_h2plus import around as AW

        if not AW.on() or not self._asked_with("HOST2_RACK_FACT", "HOST2_PICK_TURN", "HOST2_PICK_BESIDE"):
            return None
        S = self.S
        f, joints, zs, (Rr, pr) = AW.finder(ses), list(ses.waist) + list(ses.arm[hand]), np.asarray(zs, float), AW.root_w(ses)
        palm, gp, pics, out, names = f.b["palms"][hand][0], np.asarray(S.GRASP_POINT[hand], float), {}, [], {}
        for shape, grip, R in rows:
            R = np.asarray(R, float)
            most, R1 = min(float(S.APERTURE_TABLE[shape][0]), float((opens or {}).get(shape, 9.0))), R @ self.SM.R_REF
            ok = np.ones(len(zs), bool)
            for u in (0.0, 0.35, 0.7, 1.0):
                if (shape, u) not in pics:
                    q1 = dict(AW.qdict(ses), **ses.shape_goal(hand, shape, ses.s_of_opening(shape, most + u * (min(most, float(wide_m)) - most))))
                    mv, sc = f.picture(joints, q1, (Rr, pr))
                    fr, Rl, pl = mv.link[palm]
                    t = np.full((len(sc.links), sc.n), self.CLEAR_GAP_M)
                    own = things_in(f, sc, skip, names)
                    t[:, sc.own | own] = -1.0
                    if over:
                        t[np.ix_([str(x).endswith(self.OVER_LINKS) for x in sc.links], own)] = 0.0
                    pics[(shape, u)] = sc, sc.req(t), fr, np.asarray(Rl, float), np.asarray(pl, float)
                sc, rq, fr, Rl, pl = pics[(shape, u)]
                p = np.column_stack([np.full(len(zs), float(xy[0])), np.full(len(zs), float(xy[1])), zs]) - R @ np.asarray(grip, float) - R1 @ gp
                Rf = Rr.T @ ses.RA @ R1 @ Rl.T               # the palm link where the hand would be, in the pelvis' frame
                pf = (p @ ses.RA.T + ses.oA - pr) @ Rr - Rf @ pl
                ok &= sc.clear_at(fr, Rf, pf, rq) >= 0.0
            n = len(zs) if ok.all() else int(np.argmin(ok))
            out.append(float(zs[n - 1]) if n else None)
        return out

    def _would(self, ses, hand, xyz, R) -> dict:
        """What move(hand -> xyz, the palm link turned R, both in the action frame) finds before it moves (as G1D.would): its own solve and its own look at the room, nothing moves."""
        a = {"hand": hand, "xyz": [float(c) for c in xyz], "quat_xyzw": self.SM.R_quat(np.asarray(R, float) @ self.SM.R_REF.T), "use": "whole", "max_steps": 1}
        was, ses.only_ask = getattr(ses, "only_ask", False), True
        try:
            ses._c_move(a, ses.sim_t)
            w = ses.asked_way
        except self.SM.Refused as r:
            return {"free": False, "why": r.reason, "mm": r.extra.get("ik_best_mm")}
        finally:
            ses.only_ask = was
        g = None if w is None else w.info.get("goal_inside")
        if g:
            return {"free": False, "why": "goal_inside", "part": g["part"], "thing": g["thing"], "mm": g["depth_mm"], **({"back_mm": g["back_mm"]} if g.get("back_mm") else {}),
                    **({"goes": True} if not w.goals and os.environ.get("HOST2_FALSE_NO", "0") == "1" else {})}      # HOST2_FALSE_NO: what it met there stands loose: the move itself goes on, straight, until it touches
        if w is not None and w.goals:
            return {"free": False, "why": "in_the_way", "thing": ", ".join((w.info.get("in_the_way") or [])[:2])}
        return {"free": True, "why": None}

    def room_so(self, ses, hand, shape, opens):
        """(HOST2_MOUTH_ROOM; skills/_mouth_room.py): f(xyz [n], R [n]) -> [n] bool: does the arm get there and has the whole robot room there, the hand turned R (action frame), its fingers in
        that shape, at every one of the openings opens (m)?  One picture of the room for each opening and one look for joints for each place, no way there; where that look finds no joints the move's own is asked."""
        from rua.bodies._twohand.around import GOAL_DEEP_M
        from rua.bodies.unitree_h2plus import around as AW

        f, joints, pics = AW.finder(ses), list(ses.waist) + list(ses.arm[hand]), []
        for o in opens:
            q1 = dict(AW.qdict(ses), **ses.shape_goal(hand, shape, ses.s_of_opening(shape, o) if shape in self.S.APERTURE_TABLE else 0.0))
            pics.append((q1, f.picture(joints, q1, AW.root_w(ses))[1]))

        def look(xyz, Rs):
            out = []
            for x, R in zip(xyz, Rs):
                q = AW.arm_at(ses, hand, x, np.asarray(R, float) @ self.SM.R_REF)
                ok = q is not None or all(self._stands_so(ses, hand, x, R, shape, o)["room"] for o in opens)          # (joints this look does not find the move's own solve may find: a hand turned 90 deg)
                for q1, sc in pics if q is not None else ():
                    D = sc.pairs([[dict(q1, **q)[n] for n in joints]])[0][:, ~sc.own]
                    ok = ok and (not D.size or float(D.min()) >= -GOAL_DEEP_M)
                out.append(ok)
            return out
        return look

    def _stands_clear(self, ses, hand, xyz, R, skip=()):
        """Does this hand with its wrist, the fingers as they are now, stand clear of the room (but for the things named in skip) with its grasp point at xyz, the palm link turned R (action
        frame)?  As G1D.stands_clear: the arm's joints and one picture, no way there."""
        from rua.bodies._twohand.around import GOAL_DEEP_M
        from rua.bodies.unitree_h2plus import around as AW

        if not AW.on():
            return None
        d = self._least_gap(ses, hand, xyz, R, skip)
        return d is not None and d >= -GOAL_DEEP_M

    def gap_at(self, ses, hand, xyz, R):
        from rua.bodies.unitree_h2plus import around as AW

        return self._least_gap(ses, hand, xyz, np.asarray(R, float) @ self.SM.R_REF) if AW.on() else None

    def _least_gap(self, ses, hand, xyz, R, skip=()):
        from rua.bodies.unitree_h2plus import around as AW

        q = AW.arm_at(ses, hand, xyz, R)
        if q is None:
            return None
        f, joints = AW.finder(ses), list(ses.waist) + list(ses.arm[hand])
        q1 = dict(AW.qdict(ses), **q)
        mv, sc = f.picture(joints, q1, AW.root_w(ses))
        own = [mv.link[f"{hand}_{l}"][0] for l in ("hand_C_MC", "wrist_yaw_link", "wrist_pitch_link", "wrist_roll_link") if f"{hand}_{l}" in mv.link]
        D = sc.pairs([[q1[n] for n in joints]])[0][np.isin(sc.lf, own)][:, ~(sc.own | things_in(f, sc, skip))]
        return float(D.min()) if D.size else math.inf

    def reaches(self, ses, hand, xyz, R):
        from rua.bodies.unitree_h2plus import around as AW

        return AW.arm_at(ses, hand, xyz, np.asarray(R, float) @ self.SM.R_REF) is not None

    def arms_in(self, ses):
        """The arms to the carry pose and the torso upright, as its base does it (Session._fold): (control steps, what was done or None)."""
        return ses._fold(ses.sim_t)

    def reach_lower(self, ses):
        """(how much lower than upright it stands now, how much lower posture can take it), m: a move of this body never changes its height, so its reach
        table (made standing upright) moves down with the pelvis (rua/skills/_facts.py reach_line)."""
        S = self.S
        return max(0.0, float(S.PELVIS_STAND_M) - float(ses._body_b("pelvis")[1][2])), float(S.PELVIS_STAND_M - S.PELVIS_SQUAT_M)

    def footprint_m(self, ses):
        """Body-frame footprint box (x_lo, x_hi, y_lo, y_hi) of the body standing with its arms tucked (spec.FOOTPRINT_M: the URDF
        collision meshes in the carry pose, the front at what tuck allows; 12-21 h2room - without it the room placed this body at its
        stations with no footprint check: knees inside open drawers / cabinet stands).  route.measure_radius gives the measured one."""
        return tuple(float(v) for v in self.S.FOOTPRINT_M)

    def base_xy_yaw(self, ses):
        """World (x, y) of the body's frame origin (between the ankles) and its yaw (rad)."""
        return float(ses.base[0]), float(ses.base[1]), float(ses.base[2])

    def body_art(self, ses):
        return ses.robot

    def body_path(self, ses):
        return ses.prim_path

    # ---- the arms' pose for a walk the driver makes itself, and where the hands wait at a station: what G1D.walk_pose and
    # G1D.ready_pose do, with this body's joints and numbers.  A tick = one control step (spec.CONTROL_DT_S, 0.02 s).
    WALK_POSE_TICKS, EMPTY_POSE_TICKS = 12, 1        # after the arms were set: with something in a hand (0.24 s: the grip's forces are back) / with empty hands
    WALK_TURNS_DEG = G1D.WALK_TURNS_DEG
    READY_XY_M, READY_ROLL_DEG = ((0.20, 0.30), (0.15, 0.30)), G1D.READY_ROLL_DEG     # the fingertips then end 0.30 m in front of the ankles = at the station's front line
    READY_Z_M = G1D.READY_Z_M
    READY_PITCH_DEG = (0.0, 20.0, 35.0)              # the wrist bends 33 deg only: below z 1.1 the fingers have to point down (robot model)
    READY_ITEM_LOW_M, READY_TOUCH_N = G1D.READY_ITEM_LOW_M, G1D.READY_TOUCH_N
    READY_BENT_DEG = G1D.READY_BENT_DEG              # at 1.15 m it is this arm's wrist pitch that stands at its end (0 deg; 11 at 1.10 m), not the elbow: every joint of the arm is asked

    def _arm_at(self, ses, s, q, p, H):
        """The joint set with this arm's grasp point at p and the hand turned to H (action frame), solved on the model from the joint set q; None: no solution."""
        SM, S = self.SM, self.S
        gp = S.GRASP_POINT[s]
        p0, R0 = ses._hand_model(s, q, gp)[:2]
        H0 = R0 @ SM.R_REF.T
        w, p = SM.log_R(H @ H0.T), np.asarray(p, float)
        t = SM.Task(s, gp, lambda u: (p0 + u * (p - p0), SM.exp_R(u * w) @ H0))
        qg, ep, er = ses._plan([t], list(ses.arm[s]), 60, q=q)
        return qg if ep <= S.IK_PLAN_TOL_M and er <= S.IK_PLAN_TOL_DEG else None

    def _palm_w(self, ses, s, q=None) -> list:
        """The palm link's pose [x y z qx qy qz qw], world: measured, or as the joint set q puts it."""
        from rua.host2.room.carry import R2q

        if q is None:
            return [float(v) for v in ses.pose[ses.bidx[self.S.PALM_LINK.format(side=s)]][:7]]
        p, R = ses._hand_model(s, q, np.zeros(3))[:2]
        return [*self.from_action(ses, p), *R2q(self.SM.Rz(ses.base[2]) @ R)]

    @staticmethod
    def _set_joints(ses, q, cmd):
        import torch as t

        ses.robot.write_joint_state_to_sim_index(position=t.tensor(np.asarray(q)[None], dtype=t.float32), velocity=t.zeros(1, len(ses.names)))
        ses.q_cmd[:], ses.qd_cmd[:] = cmd, 0.0
        ses.H_keep = {s: None for s in SIDES}

    @staticmethod
    def _ticks(ses, n):
        for _ in range(n):
            ses._tick()

    def _carry_dirs(self, H):
        """The hand orientation H, then H turned about the vertical (what is carried keeps its tilt)."""
        return [(d, self.SM.Rz(math.radians(d)) @ H) for d in self.WALK_TURNS_DEG]

    def _carry_pose(self, ses, s, starts, H, z, to=None, joints=None):
        """The arm pose of a hand that holds something, the hand turned to H or to H turned about the vertical: at the usual carry place (spec.CARRY_HELD_M), or nearer to the body
        (spec.CARRY_NEAR_M) where that one has something in it here or at the station `to` (12-22: an open fridge's door, a furnace's bench beside the robot took things out of
        the hand).  joints: the fingers' angles then.  -> (joint set or None, the turn in deg, what to say of it)"""
        from rua.bodies.unitree_h2plus import around as AW

        S, best = self.S, (-1.0, None, 0, None)

        def pose(i, x, y):
            p = np.array([x, (1.0 if s == "left" else -1.0) * y, z])
            for turn, Ht in self._carry_dirs(H):
                got = next((g for q_ in starts if (g := self._arm_at(ses, s, q_, p, Ht)) is not None), None)
                if got is not None and joints:
                    got = got.copy()
                    for n, v in joints.items():
                        got[ses.idx[n]] = float(v)
                if got is not None and not (i and ses._reach_x_model(s, got) > S.TUCK_X_MAX_M - 0.01):      # else too far forward to walk with
                    return got, turn
            return None, 0

        def rooms(gs):
            if os.environ.get("HOST2_WALK_ROOM", "0") == "1":           # 12-23: also on the last half metre (a vial in the hand met what stands beside the way 18 cm before the station)
                r = self._rooms_on_walk(ses, gs, to, s)
                return [None] * len(gs) if r is None else [float(v) for v in r]
            return [min(r) if (r := [v for w in {None, to} if (v := AW.room_at(ses, g, w)) is not None]) else None for g in gs]
        at = [(S.CARRY_HELD_M[:2],), S.CARRY_NEAR_M]
        for part in at if os.environ.get("HOST2_WALK_ROOM", "0") == "1" else [((x, y),) for x, y in (*at[0], *at[1])]:      # the usual place alone, then the others in one look
            c = [(y, *g) for x, y in part if (g := pose(0 if part is at[0] or (x, y) == tuple(at[0][0]) else 1, x, y))[0] is not None]
            for (y, got, turn), room in zip(c, rooms([g for _y, g, _t in c]) if c else ()):
                if best[1] is None or (room is not None and room > best[0]):
                    best = (9.0 if room is None else room, got, turn, y)
                if best[0] > 0.01:
                    break
            if best[0] > 0.01:
                break
        return best[1], best[2], {} if best[1] is None or best[0] >= 9.0 else {"room_m": round(best[0], 3), "carry_y_m": best[3]}

    def _rooms_on_walk(self, ses, gs, to, side):
        """The least room of this arm in each joint set (what the other arm meets is no matter of its pose): as the body stands, and on the last straight way to the station `to`: between two places looked at it is at least (the sum of both rooms less
        the way between them) / 2, so more places are looked at only where that is not enough (lab 4's fridge, 12-23: the leaf's handle met the hand between two places)."""
        from rua.bodies.unitree_h2plus import around as AW

        r = [v for v in (AW.rooms_at(ses, gs, None, side=side),) if v is not None]
        at = {b: v for b in (self.S.WALK_IN_BACK_M if to else ()) if (v := AW.rooms_at(ses, gs, to, b, side)) is not None}
        todo = list(zip(sorted(at), sorted(at)[1:]))
        while todo:
            x, y = todo.pop()
            if y - x > 0.026 and ((np.add(at[x], at[y]) - (y - x)) / 2 <= 0.01).any() and (v := AW.rooms_at(ses, gs, to, (x + y) / 2, side)) is not None:
                at[(x + y) / 2] = v
                todo += [(x, (x + y) / 2), ((x + y) / 2, y)]
        r += list(at.values())
        return np.min(r, axis=0) if r else None

    def _empty_pose(self, ses, s, q, to=None) -> tuple:
        """12-23 (HOST2_WALK_ROOM=1): an empty hand's arm in the walking pose q where something stands in it, here or at the station `to` (the leaf of the fridge that
        stands open met the right index finger on the last 17 cm): the hand nearer to the body's middle, then higher in front of the belly (spec.CARRY_EMPTY_NEAR_M), the first
        place with more than 10 mm of room, else the roomiest.  -> (joint set, what to say of it)"""
        S, k = self.S, 1.0 if s == "left" else -1.0

        def rooms(gs):
            return self._rooms_on_walk(ses, gs, to, s)
        was = rooms([q])
        if was is None or was[0] > 0.01:
            return q, {}
        p0, R0 = ses._hand_model(s, q, S.GRASP_POINT[s])[:2]
        H0, best = R0 @ self.SM.R_REF.T, (float(was[0]), q, None)
        for turn, H in self._carry_dirs(H0)[:5]:
            c = [(g, [x, y, dz, turn]) for x, y, dz in S.CARRY_EMPTY_NEAR_M
                 if (g := self._arm_at(ses, s, q, np.array([x, k * y, float(p0[2]) + dz]), H)) is not None and ses._reach_x_model(s, g) <= S.TUCK_X_MAX_M - 0.01]
            r = rooms([g for g, _at in c]) if c else ()
            i = next((i for i, v in enumerate(r) if v > 0.01), int(np.argmax(r)) if len(r) else None)
            if i is not None and r[i] > best[0] + 1e-4:
                best = (float(r[i]), *c[i])
            if best[0] > 0.01:
                break
        return best[1], {f"{s}_empty": {"room_m": round(best[0], 3), "was_m": round(float(was[0]), 3), "at": best[2]}}

    def walk_pose(self, ses, carry):
        """G1D.walk_pose for this body: standing upright, both arms in the pose base asks for, set in one step.  An empty arm: the carry
        pose's angles.  An arm whose hand grips something: tuck's own carry point (spec.CARRY_HELD_M), the palm's tilt kept."""
        S, SM = self.S, self.SM
        held = {s: ses.gripped[s] for s in SIDES}
        out = {"control": "walk_pose", "steps": 0, "holding": {s: h for s, h in held.items() if h}}
        if held["left"] and held["left"] == held["right"]:
            return dict(out, status="refused", reason="HAND_NOT_FREE", message=f"both hands grip {held['left']}")
        rest = _np(ses.robot.data.default_joint_pos)[0].astype(float)
        fingers = {ses.idx[n] for s in SIDES for n in ses.fing[s]}
        body = [i for i in range(len(ses.names)) if i not in fingers and i not in set(ses.hold_ids)]
        stand = (float(ses.const["pelvis_height_standing"]), 0.0, 0.0)
        q, cmd = ses.q.copy(), ses.q_cmd.copy()
        goal = q.copy()
        goal[body] = rest[body]
        before = {s: self._palm_w(ses, s) for s in SIDES if held[s]}
        state0 = (ses.h_cmd, ses.h_user, ses.hip_cmd, ses.back_cmd)
        ses.h_cmd, ses.hip_cmd, ses.back_cmd = stand
        for s in before:
            H = ses._hand_meas(s)[1] @ SM.R_REF.T
            ids = [ses.idx[n] for n in ses.arm[s]]
            as_now = goal.copy()
            as_now[ids] = q[ids]
            got, turn, more = self._carry_pose(ses, s, (as_now, goal), H, stand[0] + S.CARRY_HELD_M[2], getattr(ses, "walk_to", None))
            out.update(more)
            if got is None:
                ses.h_cmd, ses.h_user, ses.hip_cmd, ses.back_cmd = state0
                return dict(out, status="refused", reason="IK_UNREACHABLE", message=f"no carry pose for the {s} hand with {held[s]} in it")
            goal, out["turned_deg"] = got, turn
        for s in (x for x in SIDES if not held[x] and os.environ.get("HOST2_WALK_ROOM", "0") == "1"):
            goal, more = self._empty_pose(ses, s, goal, getattr(ses, "walk_to", None))
            out.update(more)
        ses.h_user, ses.lift = stand[0], 0.0
        q[body] = cmd[body] = goal[body]
        q[ses.hold_ids] = cmd[ses.hold_ids] = ses._hold_q()
        self._set_joints(ses, q, cmd)
        out["moved_with"] = [carry(held[s], palm, self._palm_w(ses, s, q)) for s, palm in before.items()]
        n = self.WALK_POSE_TICKS if before else self.EMPTY_POSE_TICKS
        self._ticks(ses, n)
        out["steps"] = n
        lost = [h for s, h in held.items() if h and ses.gripped[s] != h]
        ok, x = ses.tucked()
        if lost:
            return dict(out, status="failed", reason="HOLD_LOST", message=f"{lost[0]} is not in the hand any more")
        if not ok:
            return dict(out, status="failed", reason="ARMS_OUT", message=f"a hand or what it holds is {x:.3f} m in front of the ankles (limit {S.TUCK_X_MAX_M:.3f} m)")
        return dict(out, status="reached", message="standing upright, arms in the walking pose (set, not driven)")

    TAKE_TICKS = 25                                  # 0.5 s before anyone asks the hold rule (as the G1-D's TAKE_STEPS)

    def palm_now(self, ses, hand):
        from rua.host2.room.carry import q2R

        w = self._palm_w(ses, hand)
        return np.asarray(w[:3], float), q2R(w[3:])

    def take(self, ses, name, grip, write, watch=None) -> dict:
        """G1D.take for this body (the helper's hand-over after a pick that did not come about): one arm in the walking pose of a carried
        thing with a recorded grip of the item `name` (rua/bodies/unitree_h2plus/grips.json), the item upright in it.  Set once; nothing
        is attached to the hand: from the next physics step on the fingers hold it, or they do not."""
        from rua.host2.room.carry import R2q, q2R

        S, SM, s = self.S, self.SM, grip["hand"]
        out = {"ok": False, "hand": s}
        rel_p, rel_R = np.asarray(grip["item_in_palm"]["p"], float), q2R(grip["item_in_palm"]["q"])
        q, cmd = ses.q.copy(), ses.q_cmd.copy()
        ids = [ses.idx[n] for n in ses.arm[s]]
        rest = q.copy()
        rest[ids] = _np(ses.robot.data.default_joint_pos)[0].astype(float)[ids]
        got, turn, more = self._carry_pose(ses, s, (q, rest), rel_R.T @ SM.R_REF.T, ses.h_cmd + S.CARRY_HELD_M[2], joints=grip["joints"])      # the item upright, turned about the vertical
        out.update(more)
        if got is None:
            return dict(out, why_not=f"no arm pose for this grip of the {s} hand")
        q[ids] = cmd[ids] = got[ids]
        for n, v in grip["joints"].items():
            q[ses.idx[n]] = float(v)
        for n, v in grip["targets"].items():
            cmd[ses.idx[n]] = float(v)
        palm = self._palm_w(ses, s, q)
        R = q2R(palm[3:])
        root = [*(np.asarray(palm[:3]) + R @ rel_p), *R2q(R @ rel_R)]

        def put():
            self._set_joints(ses, q, cmd)
            write(root)
        put()
        if watch is not None and watch():                # new sensing took its own steps: the same state once more
            put()
        ses.hand[s] = {"shape": grip["shape"], "value": -1.0}
        self._ticks(ses, self.TAKE_TICKS)
        return dict(out, ok=True, turned_deg=turn, holding=ses.holding[s], gripped=ses.gripped[s])

    def hand_balls(self, ses, hand):
        """G1D.hand_balls for this body (HOST2_DOOR_GAP): this hand as it is now, palm to fingertips, as balls (n, 4: x, y, z in the action frame, radius; m)."""
        from rua.bodies.unitree_h2plus import around as AW, nearstart as NS

        T, Rp, pb = NS.View(ses).fk(AW.qdict(ses))[0], ses._pelvis_R(), ses._pelvis_b()
        return np.concatenate([np.concatenate([pb + (b[:, :3] @ T[n][0].T + T[n][1]) @ Rp.T, b[:, 3:4]], 1) for n, b in AW.finder(ses).b["spheres"].items() if n in T and NS.of_hand(hand, n)])

    def straighten(self, ses, name, hand, pose_w, write) -> dict:
        """G1D.straighten for this body: the thing in the hand upright, the hand turned about its grasp point by as much as the thing leans, both together, by the arm alone."""
        from rua.bodies.unitree_h2plus import nearstart as NS
        from rua.host2.room.carry import R2q, q2R

        S, SM = self.S, self.SM
        p, R = np.asarray(pose_w[:3], float), q2R([float(c) for c in pose_w[3:7]])
        k = np.cross(R[:, 2], [0.0, 0.0, 1.0])
        ang = math.atan2(float(np.linalg.norm(k)), float(R[2, 2]))
        if ang < 1e-4:
            return {"ok": True, "turned_deg": 0.0, "holding": ses.holding[hand]}
        D = SM.exp_R(ang * k / np.linalg.norm(k))
        q, cmd, ids = ses.q.copy(), ses.q_cmd.copy(), [ses.idx[n] for n in ses.arm[hand]]
        p0, R0 = ses._hand_model(hand, q, S.GRASP_POINT[hand])[:2]
        H0, w = R0 @ SM.R_REF.T, SM.log_R(ses.RA.T @ D @ ses.RA)
        q1, ep, er = ses._plan([SM.Task(hand, S.GRASP_POINT[hand], lambda u: (p0, SM.exp_R(u * w) @ H0))], list(ses.arm[hand]), 20, q=q.copy())
        if ep > S.IK_PLAN_TOL_M or er > S.IK_PLAN_TOL_DEG or np.abs(q1[ids] - q[ids]).max() > 0.6 or (NS._clear_at(ses, hand, q1, arm=True) and not NS._clear_at(ses, hand, q, arm=True)):
            return {"ok": False, "why_not": "no arm pose for that turn"}
        a, b = (self._palm_w(ses, hand, x) for x in (q, q1))
        Ra, Rb = q2R(a[3:]), q2R(b[3:])
        cmd[ids] += q1[ids] - q[ids]
        self._set_joints(ses, q1, cmd)
        write([*(np.asarray(b[:3]) + Rb @ Ra.T @ (p - np.asarray(a[:3]))), *R2q(Rb @ Ra.T @ R)])
        self._ticks(ses, self.TAKE_TICKS)
        return {"ok": True, "turned_deg": math.degrees(ang), "holding": ses.holding[hand]}

    def ready_pose(self, ses, carry, low, restore, moved=None) -> dict:
        """G1D.ready_pose for this body: each empty hand open in front of the chest above bench height, an arm that holds something brought up
        in front until the item's base is above bench height; where that touches something the next lower height, at last as it was."""
        S, SM = self.S, self.SM
        held = {s: ses.gripped[s] or ses.holding[s] for s in SIDES}
        q0, cmd0 = ses.q.copy(), ses.q_cmd.copy()
        palm0 = {s: self._palm_w(ses, s) for s in SIDES if held[s]}
        both = held["left"] and held["left"] == held["right"]
        touched = {s: [] for s in SIDES}
        lift = {s: self.READY_ITEM_LOW_M - float(self.to_action(ses, np.asarray(low(h), float))[2]) for s, h in held.items() if h}
        torso = tuple(round(float(v), 4) for v in (ses.h_cmd, ses.hip_cmd, ses.back_cmd, *(cmd0[ses.idx[n]] for n in ses.waist)))

        def ways(s):
            """one_way of this arm; HOST2_READY_BENT=1 (as G1D.ready_pose): those with every arm joint READY_BENT_DEG from its end first (an item only at its full height), then the others."""
            if os.environ.get("HOST2_READY_BENT", "0") == "1":
                yield from one_way(s, True)
            yield from one_way(s, False)

        def one_way(s, bent):
            """(grasp point height, {joint index: angle}) of one arm, one way per height, from high to low."""
            k, ids = (1.0 if s == "left" else -1.0), [ses.idx[n] for n in ses.arm[s]]

            def arm(q, p, H):
                g = self._arm_at(ses, s, q, p, H)
                return g if g is None or not bent or float(np.minimum(g[ids] - ses.lim[ids, 0], ses.lim[ids, 1] - g[ids]).min()) >= math.radians(self.READY_BENT_DEG) else None
            if held[s]:
                p0, R0 = ses._hand_meas(s)
                for d in np.arange(lift[s], 0.0, -0.05)[:1 if bent else None]:
                    for _turn, H in self._carry_dirs(R0 @ SM.R_REF.T)[:5]:
                        g = next((g for x, y in (*self.READY_XY_M, S.CARRY_HELD_M[:2]) if (g := arm(q0, (x, k * y, float(p0[2]) + d), H)) is not None), None)
                        if g is not None:
                            yield round(float(p0[2]) + float(d), 3), {i: float(g[i]) for i in ids}
                            break
                return
            start = q0.copy()
            start[ids] = ses._carry_arm(s, S.HANG_ARM_RAD)                  # from the hanging arm, whatever it did before: the same pose every time
            for z in self.READY_Z_M:
                key = (s, z, torso, bent)
                if key not in self._ready:
                    self._ready[key] = next(({i: float(g[i]) for i in ids} for pitch in self.READY_PITCH_DEG for x, y in self.READY_XY_M
                                             if (g := arm(start, (x, k * y, z), SM.euler_H(0.0, pitch, -k * self.READY_ROLL_DEG))) is not None), None)
                if self._ready[key] is not None:
                    yield z, {**self._ready[key], **{ses.idx[n]: 0.0 for n in ses.fing[s]}}

        def write(use):
            q, cmd = q0.copy(), cmd0.copy()
            for w in use.values():
                for i, v in (w[1] if w else {}).items():
                    q[i] = cmd[i] = v
            self._set_joints(ses, q, cmd)
            for s, w in use.items():
                if w and held[s]:
                    carry(held[s], palm0[s], self._palm_w(ses, s, q))

        def hits(settled):
            out = {}
            for e in ses._world_pairs():
                s = next((s for s in SIDES if e["link"].startswith(f"{s}_") and not any(p in e["link"] for p in ("_hip_", "_knee_", "_ankle_"))), None)
                if s and (e["force_n"] > self.READY_TOUCH_N or e["depth_mm"] > 0.5):
                    out.setdefault(s, []).append("/".join(str(e["other"]).split("/")[-3:]))
            for s, h in held.items() if settled else ():
                if h and ses.gripped[s] != h:
                    out.setdefault(s, []).append(f"{h} came out of the hand")
                elif h and float(np.linalg.norm(ses._others_all(h))) > S.HOLD_SUPPORT_N:
                    out.setdefault(s, []).append(f"{h} touches something")
            return out
        way = {s: ways(s) if not both else iter(()) for s in SIDES}
        use = {s: next(way[s], None) for s in SIDES}
        settle = self.WALK_POSE_TICKS if any(held.values()) else self.EMPTY_POSE_TICKS
        while any(use.values()):
            write(use)
            ses._tick()
            hit = hits(False)
            if not hit:
                self._ticks(ses, settle)
                hit = hits(True)
            if not hit and moved is not None:
                gave = moved([h for h in held.values() if h])
                hit = {s: gave for s in SIDES if use[s]} if gave else {}
            hit = {s: h for s, h in hit.items() if use[s]}
            if not hit:
                break
            write({})
            restore()
            ses._tick()                                     # the read-out forgets the old contact
            for s, h in hit.items():
                touched[s] = list(dict.fromkeys(touched[s] + h))
                use[s] = next(way[s], None)
        else:
            self._ticks(ses, settle)
        for s in SIDES:
            if use[s] and not held[s]:
                ses.hand[s] = {"shape": "open", "value": None}
        up = {s: bool(use[s]) or lift.get(s, 1.0) <= 0.0 for s in SIDES}       # an item already high enough stays where it is
        kind = "carry" if any(held[s] and up[s] for s in SIDES) else "ready" if not any(held.values()) and any(up.values()) else "tucked"
        return {"arrival": kind, "hands": {s: use[s][0] if use[s] else None for s in SIDES}, **({"touched": {s: h[:4] for s, h in touched.items() if h}} if any(touched.values()) else {})}

    # ---- bridges1
    def gripped(self, ses, hand):
        """The object the thumb and one more finger of this hand press on (Session.gripped, updated every physics tick)."""
        return (getattr(ses, "gripped", None) or {}).get(hand)

    def from_action(self, ses, p_a):
        bx, by, yaw = ses.base
        return self.SM.Rz(yaw) @ np.asarray(p_a, float) + np.array([bx, by, 0.0])

    # ---- the hand interface (HandBody), body-specific half
    ROLL_AXIS_IN_HAND = (1.0, 0.0, 0.0)   # the pack's hand frame (Session.observe: palm R R_REF^T), x along the fingers as the move control's roll

    def grasp_pose_w(self, ses, hand):
        """(grasp point, hand-frame rotation, roll axis), world: the point is grasp_w; the rotation Session._hand_meas (palm, action frame) times R_REF^T."""
        _p_a, Rp = ses._hand_meas(hand)
        Ra = self.SM.Rz(ses.base[2])
        R = Ra @ (Rp @ self.SM.R_REF.T)
        return self.grasp_w(ses, hand), R, R @ np.array(self.ROLL_AXIS_IN_HAND)     # point: grasp_w (the grip point, 12-21 h2room)

    def hand_command(self, ses, hand):
        h = (getattr(ses, "hand", None) or {}).get(hand) or {}
        return {"shape": h.get("shape"), "value": h.get("value")}

    def _hand_rows(self, ses, hand):
        return [i for (s_, grp), ids in ses.cl.items() if s_ == hand and grp != "foot" for i in ids]

    def hand_link_paths(self, ses, hand):
        from pxr import Usd, UsdPhysics

        from isaaclab.sim.utils.stage import get_current_stage

        names = {ses.watch[i] for i in self._hand_rows(ses, hand)}
        st = get_current_stage()
        return sorted(str(p.GetPath()) for p in Usd.PrimRange(st.GetPrimAtPath(ses.prim_path)) if p.HasAPI(UsdPhysics.RigidBodyAPI)
                      and p.GetName() in names)

    def part_forces_w(self, ses, hand, name):
        if name not in ses.onames or getattr(ses, "mat", None) is None:
            return None
        k = ses.onames.index(name)
        return {g: ses.mat[ids, k].sum(0) for (s_, g), ids in ses.cl.items() if s_ == hand and g not in ("foot", "forearm")}

    def contact_n(self, ses, hand, obj):
        """|sum of the contact forces between this hand's watched links (palm, fingers, forearm) and obj| (Session.mat), N."""
        if obj not in ses.onames or getattr(ses, "mat", None) is None:
            return 0.0
        k = ses.onames.index(obj)
        return float(np.linalg.norm(sum(ses.mat[i, k] for i in self._hand_rows(ses, hand))))

    def watched_objects(self, ses):
        return list(ses.onames)


def get(name):
    if name == "unitree_g1d_dex3":
        return G1D()
    if name == "unitree_h2plus":
        return H2Plus()
    raise KeyError(f"RUA_BODY must be one of {NAMES} (got {name!r})")
