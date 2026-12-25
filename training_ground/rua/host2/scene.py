"""What host2 changes in the lab scene for a two-handed body (in the host process only; no file of the build or of rua/isaac changes).

1. install(adapter): two wrappers on the build's overlay dispatcher matterix_tasks.chemlab_embodied.phys1214 (called by
   env_cfg.make_env_cfg_class on every scene build):
   * apply_to_built(built, scene): after the build's own parts, (a) the body's articulation is added to built.articulated_assets as
     BODY_KEY, standing on the ground plane PARK_OFF_M off the lab floor (the Franka replays the gold calls before the step without
     meeting it), its spawn wrapped with the pack's own stage edits (contact reporting on every link, and what else the pack adds: adapter.after_spawn);
     (b) every rigid labware object gets PhysX contact reporting (threshold 0) at spawn - the body sessions read the contact forces
     between their finger links and the objects; reporting changes no dynamics.
   * physx_post_init(env_cfg): after the build's own post-init, the physics step is the body's verified step (adapter.physics_dt)
     and the decimation is chosen so that the env step stays as close to 5/60 s as whole physics steps allow.
2. swap_in(inner, adapter, ses, station): at the step start (a task's first step: call 1 held, nothing of the gold run before it) the
   scene's Franka (fixed base) is moved off the lab floor and the body is put at the station's robot line where the Franka stood (u of
   the Franka's base), BASE v from the front line.
3. SimProxy: the body session's sim.step() = one physics step of the env as MatterixBaseEnv.step does it (scene write, PhysX step,
   scene update) and, every `decimation` physics steps, the env's post-step (semantics: instrument panels, door follow, screw caps ...)
   and the executor's own post-step (step_hook = the collateral tracker, the decapping clamps, the cap filter, the divergence test).
   The Franka's action term is not applied: its joints keep their last targets while it is parked.
5. room scene (HOST2_SCENE=room:<lab>; rua/host2/room/): apply_to_built also places the build's task scene into the L6 room and
   loads the whole room (room/place.py); stations() is then the room's body-level station table (room/nav.py), plus the build's zone
   names as aliases of the room's zone-pads stations; objects() bands around a room station; the room's runtime rules are connected
   at the SimProxy (the body's first physics step).  HOST2_SCENE unset / 'lab' = everything as before.
4. bridges1: at the swap every GraspAttach is switched off for the episode (ga_off / ga_restore: the new bodies hold by
   contact alone).  (The hand-over at reset of an item the Franka held at a later step's start is parked with the Franka in
   _parked/franka_panda_2f: episodes start at a task's first step only.)
"""
from __future__ import annotations

import functools
import math

from rua.host2 import room as _ROOM

BODY_KEY = "robot_twohand"         # contains "robot": the scene's furniture / part scans skip it (checks.storage_parts, raycasts)
PARK_OFF_M = 8.0                   # park spots: this far outside the lab's bounding box of built poses, on the lab floor (solid_bench's
FLOOR_Z = 0.0                      # floor box reaches FLOOR_MARGIN_M = 30 m past that box, top at z 0)
FRANKA_PARK_Z = 0.0
PARK_FAR_M = 99.0                  # the build calls a robot more than 100 m from the origin diverged (executor.DIVERGED_M)
STATE = {"adapter": None, "park_body": None, "park_franka": None, "spawn": {}, "contact_objects": [], "rate": None, "installed": False}


def _bounds(built):
    xs, ys = [], []
    for p in built.poses.values():
        q = p.get("pos")
        if q is not None and len(q) >= 2:
            xs.append(float(q[0]))
            ys.append(float(q[1]))
    return (min(xs or [0.0]), max(xs or [0.0]), min(ys or [0.0]), max(ys or [0.0]))


def _spawn_body(prim_path, cfg, translation=None, orientation=None, inner=None, **kw):
    import isaaclab.sim as sim_utils

    prim = inner(prim_path, cfg, translation, orientation, **kw)
    stage = sim_utils.get_current_stage()
    for root in sim_utils.find_matching_prim_paths(prim_path) or [prim_path]:
        STATE["spawn"][root] = STATE["adapter"].after_spawn(root, stage)
        from rua.host2 import neck_cover as _NC      # (HOST2_NECK_COVER, default 0: nothing): the hands' links, for the necks' covered parts
        if _NC.on():
            STATE["spawn"][root]["neck_cover"] = _NC.hands_spawned(root, stage)
        from rua.host2 import one_wall as _OW        # (HOST2_ONE_WALL, default 0: nothing): the finger ends' shapes, for the vials' whole outer face
        if _OW.on():
            STATE["spawn"][root]["one_wall"] = _OW.hands_spawned(root, stage)
    return prim


class _ContactPart:
    """host2's entry in the build's part list (phys1214.enabled): only on_spawn - PhysX contact reporting (threshold 0) on every rigid
    body of a spawned rigid object.  Reporting changes no dynamics (no sleep threshold or other body attribute is written)."""
    ON_SPAWN_KINDS = ("objects",)

    @staticmethod
    def on_spawn(prim_path, cfg, kind, tags):
        import isaaclab.sim as sim_utils
        from pxr import Sdf, Usd, UsdPhysics

        stage = sim_utils.get_current_stage()
        for root in sim_utils.find_matching_prim_paths(prim_path) or [prim_path]:
            for p in Usd.PrimRange(stage.GetPrimAtPath(root)):
                if p.HasAPI(UsdPhysics.RigidBodyAPI):
                    if "PhysxContactReportAPI" not in p.GetAppliedSchemas():
                        p.AddAppliedSchema("PhysxContactReportAPI")
                    p.CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float).Set(0.0)


def body_cfg(adapter, park):
    from matterix_assets.matterix_articulation import MatterixArticulationCfg

    c = adapter.articulation_cfg(park)
    m = MatterixArticulationCfg(prim_path=MatterixArticulationCfg().prim_path, spawn=c.spawn, init_state=c.init_state, actuators=c.actuators,
                                soft_joint_pos_limit_factor=c.soft_joint_pos_limit_factor, semantic_tags=[], semantics=[], sensors={})
    m.spawn.func = functools.partial(_spawn_body, inner=c.spawn.func)
    return m


def add_body(built, adapter):
    x0, x1, y0, y1 = _bounds(built)
    STATE["park_body"] = (x0 - PARK_OFF_M, y0 - PARK_OFF_M, FLOOR_Z)
    fx, fy = x0 - PARK_OFF_M, y1 + PARK_OFF_M
    if math.hypot(fx, fy) > PARK_FAR_M:            # a room with its leftovers parked beside it is long (lab 2: 101 m)
        fx, fy = x1 + PARK_OFF_M, y0 - PARK_OFF_M
    STATE["park_franka"] = (fx, fy, FRANKA_PARK_Z)
    built.articulated_assets[BODY_KEY] = body_cfg(adapter, STATE["park_body"])
    from isaaclab.assets import RigidObjectCfg

    # contact reporting: the build's own spawn hook (phys1214._spawn_hooked, kept through the cfg copies that rebuild spawn in
    # MatterixRigidObjectCfg.__post_init__) runs every enabled part's on_spawn; host2 adds one entry, _ContactPart (install())
    n = [k for k, c in built.objects.items() if isinstance(c, RigidObjectCfg)]
    STATE["contact_objects"] = n
    return {"body": BODY_KEY, "park": STATE["park_body"], "contact_reporting_objects": len(n)}


def set_rate(env_cfg, dt):
    step = float(env_cfg.sim.dt) * int(env_cfg.decimation)
    dec = max(1, int(round(step / float(dt))))
    env_cfg.decimation = dec
    env_cfg.sim.dt = float(dt)
    env_cfg.sim.render_interval = dec
    STATE["rate"] = {"physics_dt_s": float(dt), "decimation": dec, "env_step_s": round(dec * float(dt), 6), "env_step_before_s": round(step, 6)}
    return STATE["rate"]


def install(adapter):
    """The two wrappers on phys1214 (see the module doc).  Idempotent."""
    from matterix_tasks.chemlab_embodied import phys1214 as P

    from rua.host2 import balance_repairs as _BR
    from rua.host2 import collar as _CL
    from rua.host2 import cover_repairs as _CR
    from rua.host2 import door_repairs as _DR
    from rua.host2 import gc_sampler as _GS
    from rua.host2 import key_repairs as _KR
    from rua.host2 import lid_holds as _LH
    from rua.host2 import glass_repairs as _GR
    from rua.host2 import luer_repairs as _LU
    from rua.host2 import cap_fit as _CF       # HOST2_CAP_FIT: a screw cap has room on its own glass
    from rua.host2 import neck_lip as _NL      # (HOST2_NECK_LIP, default 0: nothing): the 2 mL vial's neck has a lip a cap finds
    from rua.host2 import one_wall as _OW      # (HOST2_ONE_WALL, default 0: nothing): a vial's outer face once more as whole shapes that only the finger ends meet
    from rua.host2 import cap_push as _CPU     # (HOST2_CAP_PUSH, default 0: nothing): the 5 mm NMR tube's push cap goes onto its glass; after cap_fit's part
    from rua.host2 import neck_cover as _NC    # (HOST2_NECK_COVER, default 0: nothing): what a closed cap covers of a neck does not meet the hands
    from rua.host2 import cap_home as _CH      # (HOST2_CAP_HOME, default 0: nothing): the necks of eight short-built bottles and tubes reach the lid of their closed cap
    from rua.host2 import instr_passes as _IP  # HOST2_INSTR_PASSES: things with joints solved with 16 passes instead of 32
    from rua.host2 import parr_vent as _PV
    from rua.host2 import spray_vessel as _SV
    from rua.host2 import mya_insert as _MI
    from rua.host2 import prisms as _PR
    from rua.host2 import sash_line as _SL
    from rua.host2 import tongs_rings as _TR
    from rua.host2 import tongs_hinge as _TH
    from rua.host2 import syringe_plunger as _SPL      # HOST2_SYRINGE_PLUNGER: the 10 mL syringe's plunger as a second body on a sliding joint
    from rua.host2 import l9_bar as _LB9
    from rua.host2 import xrd_door as _XD
    from rua.host2 import xrd_stage as _XG

    STATE["adapter"] = adapter
    if STATE["installed"]:
        return
    a0, p0, e0 = P.apply_to_built, P.physx_post_init, P.enabled
    if _GS.on():                                      # 12-22 gc_sampler: the sampler's vial seat in the build's slot tables of this process, before a scene is planned
        print(f"[host2] gc sampler: slot tables: {_GS.index()}", flush=True)
    if _CL.cluster():                                 # (value 2 of HOST2_AUTOSORB_COLLAR): the Autosorb's ports as a cluster in the slot tables, before a scene is planned
        print(f"[host2] collar: cluster: slot tables: {_CL.index()}", flush=True)
    from rua.host2 import paper as _PP
    if _PP.on():                                      # HOST2_FILTER_CIRCLE: a filter circle can lie on a watch glass (a seat in the library row, this process only)
        print(f"[host2] filter circle: watch glass seat: {_PP.index()}", flush=True)
    from rua.host2 import cell_lid as _LD
    if _LD.on():                                      # HOST2_CELL_LID: the 10 mm quartz cell's PTFE lid as its cap body (library row and the lid's guide, this process only)
        print(f"[host2] cell lid: library rows: {_LD.index()}", flush=True)
    if _CH.on():                                      # HOST2_CAP_HOME: the higher mouths in the labware tables of this process, before a scene is planned
        print(f"[host2] cap home: library rows: {_CH.index()}", flush=True)
    from rua.host2 import needle_step as _NS
    if _NS.on():                                      # HOST2_NEEDLE_STEP: the text world's fit-needle / remove-needle reach the room scene (this process only)
        print(f"[host2] needle step: handler {_NS.install()}", flush=True)
    from rua.host2 import reg_gauge as _RGG
    if _RGG.on():                                     # HOST2_REG_GAUGE: dials and needles on the regulator's two gauges: the build's valve head is spawned from an override layer, in this process only, before a scene is planned
        print(f"[host2] reg gauge: {_RGG.index()}", flush=True)
    from rua.host2 import ic_recess as _ICR
    if _ICR.on():                                     # HOST2_IC_RECESS_MM=18..20: the ion chromatograph's finger recess at that width instead of the door repair's 17 mm, in this process only, before a scene is planned
        print(f"[host2] ic recess: {_ICR.index()}", flush=True)
    from rua.host2 import balance_frame as _BF      # HOST2_BALANCE_TOP_FRAME: the XPR balance's upper side rails ride with their side doors, as the maker's top frames do (a part of the list below)
    from rua.host2 import balance_pan as _BP        # (HOST2_BALANCE_PAN, PREPARED ONLY, default 0): the XPR balance's pan laid on the chamber's floor as the maker's lies low; description and slot tables before a scene is planned, the stage at the spawn
    if _BP.on():
        print(f"[host2] balance pan: {_BP.index()}", flush=True)

    if _KR.on():                                      # HOST2_ALICAT_FIX: the Alicat keys' travel in the build's joint rows of this process, before a scene is planned
        print(f"[host2] key repair: travel in the joint rows: {_KR.index()}", flush=True)
    from rua.host2 import ika_knobs as _IK          # HOST2_IKA_KNOBS: the face of the hot plate's two keys under its knobs is the top of the knob, in the build's press targets of this process, before a scene is planned
    if _IK.on():
        print(f"[host2] plate knobs: face of the keys under them: {_IK.index()}", flush=True)

    if _CR.on(_CR.AUTO):                              # (HOST2_COVER_REPAIR with the Autosorb): the shield's weight and its holders' friction as a row of the build's own table of hand-moved parts, before a scene is planned
        print(f"[host2] cover repair: shield hold: {_CR.hold()}", flush=True)

    from rua.host2 import held_on_rod as _HR
    if _HR.on():                                      # HOST2_HELD_ON_ROD, default 0: a spatula's held place far enough from the rod's end for a fingertip
        print(f"[host2] held on the rod: {_HR.index()}", flush=True)
    from rua.host2 import tool_rack as _TK
    if _TK.on() or _TK.alone():                       # HOST2_TOOL_RACK: the station's tool rack is the library's 25-30 mm tube rack, the tools every third hole, the spoon in a hole: the build's numbers of this process, before a scene is planned
        print(f"[host2] tool rack: {_TK.index()}", flush=True)
    from rua.host2.room import rack_seats as _RSE
    if _RSE.on():                                     # (inventory field rack_seats of a room variant): further holes of a rack the build has as places of its pad, in this process, before a scene is planned
        print(f"[host2] rack seats: {_RSE.install()}", flush=True)
    from rua.host2 import tool_stand as _TSD
    if _TSD.on() or _TSD.alone() or _TSD.roomy():                     # HOST2_TOOL_STAND: the three pipettes apart in their stand, in the build's numbers of this process, before a scene is planned
        print(f"[host2] tool stand: {_TSD.install()}", flush=True)
    if _TR.on() or _TH.on():                          # (HOST2_TONGS_RINGS; HOST2_TONGS_HINGE too): the tongs' rack 49 mm toward the tips in the build's numbers of this process, before a scene is planned
        print(f"[host2] tongs rings: rack: {_TR.index()}", flush=True)
    if _XG.on():                                      # HOST2_XRD_STAGE: the diffractometer's plate slot a quarter turn in the build's slot tables of this process, before a scene is planned
        print(f"[host2] xrd stage: slot tables: {_XG.index()}", flush=True)

    if _SV.on():                                      # HOST2_SPRAY_VESSEL: the spray dryer's collection vessel as a container of the build (library, slot, mount, pour rows of this process)
        print(f"[host2] spray vessel: rows: {_SV.index()}", flush=True)

    if _GR.seat_mm() > 0:                             # HOST2_IGNITE_SEAT_MM: the tubes' height in the NanoAssemblr's clips in the slot tables of this process
        print(f"[host2] ignite seat: slot tables: {_GR.index()}", flush=True)

    if _LH.on():                                      # (HOST2_FTIR_LID / _DR6000_LID / _TURBISCAN_LID): a lid that slides now: the build's mirror row of this process, before a scene is planned
        print(f"[host2] lid repair: mirror rows: {_LH.index()}", flush=True)

    def enabled(_e0=e0):
        return ([("host2_parr_vent", _PV.RepairPart)] if _PV.on() else []) + ([("host2_spray_vessel", _SV.RepairPart)] if _SV.on() else []) + ([("host2_mya_insert", _MI.RepairPart)] if _MI.on() else []) + ([("host2_balance", _BR.RepairPart)] if _BR.on() else []) + ([("host2_balance_frame", _BF.RepairPart)] if _BF.on() else []) + ([("host2_balance_pan", _BP.RepairPart)] if _BP.on() else []) + ([("host2_doors", _DR.RepairPart)] if _DR.on() else []) + ([("host2_lids", _LH.RepairPart)] if _LH.on() else []) + ([("host2_covers", _CR.RepairPart)] if _CR.on() else []) + ([("host2_sash", _SL.RepairPart)] if _SL.on() else []) + ([("host2_glass", _GR.RepairPart)] if _GR.on() else []) + ([("host2_luer", _LU.RepairPart)] if _LU.on() else []) + ([("host2_gc_sampler", _GS.RepairPart)] if _GS.on() else []) + ([("host2_collar", _CL.RepairPart)] if _CL.on() else []) + ([("host2_keys", _KR.RepairPart)] if _KR.on() else []) + ([("host2_cap_fit", _CF.RepairPart)] if _CF.on() else []) + ([("host2_neck_lip", _NL.RepairPart)] if _NL.on() else []) + ([("host2_one_wall", _OW.RepairPart)] if _OW.on() else []) + ([("host2_cap_push", _CPU.RepairPart)] if _CPU.on() else []) + ([("host2_cap_home", _CH.RepairPart)] if _CH.on() else []) + ([("host2_neck_cover", _NC.RepairPart)] if _NC.on() else []) + ([("host2_instr_passes", _IP.RepairPart)] if _IP.on() else []) + list(_e0()) + [("host2_contact", _ContactPart)] + (      # door_repairs.py, first: the others
            [("host2_prisms", _PR.PrismPart)] if _PR.on() else []) + ([("host2_tongs_hinge", _TH.HingePart)] if _TH.on() else [("host2_tongs_rings", _TR.RingPart)] if _TR.on() else []) + ([("host2_syringe_plunger", _SPL.PlungerPart)] if _SPL.on() else []) + ([("host2_xrd_door", _XD.DoorPart)] if _XD.on() else []) + ([("host2_l9_bar", _LB9.BarPart)] if _LB9.on() else []) + ([("host2_xrd_stage", _XG.StagePart)] if _XG.on() else [])                                                              # see the repaired parts; robust: prisms.py

    def apply_to_built(built, scene, _a0=a0):
        r = _a0(built, scene)
        lab = _ROOM.active()
        if lab is not None:
            from rua.host2.room import place as _RP

            STATE["room"] = _RP.apply(built, scene, lab, STATE["adapter"].name)
            STATE["room_scene"] = scene
            print(f"[host2] room scene {lab['lab']}: {str({k: v for k, v in STATE['room'].items() if k not in ('deactivated', 'parked')})[:3000]}", flush=True)
        if lab is not None and _SL.on(lab["lab"]):    # the plates that reach under the hood's sash (sash_line.py); the poses are final here
            print(f"[host2] sash line: plates that reach into it: { {k: [[round(float(c), 3) for c in e] for e in v] for k, v in _SL.plan(built).items()} }", flush=True)
        STATE["added"] = add_body(built, STATE["adapter"])
        print(f"[host2] scene: {STATE['added']}", flush=True)
        return r

    def physx_post_init(env_cfg, _p0=p0):
        r = _p0(env_cfg)
        print(f"[host2] physics rate of {STATE['adapter'].name}: {set_rate(env_cfg, STATE['adapter'].physics_dt)}", flush=True)
        return r

    from rua.host2 import spatula_passes as _SPP      # (HOST2_SPATULA_PASSES, default 0: nothing): a spatula's solver passes at its spawn, before the physics starts
    if _SPP.on():
        def enabled(_e1=enabled):
            return [*_e1(), ("host2_spatula_passes", _SPP.PassesPart)]
    P.apply_to_built, P.physx_post_init, P.enabled = apply_to_built, physx_post_init, enabled
    if _ROOM.active() is not None:                 # 12-20: the lab task's containers the carrier's world lacks join the build's spec
        from rua.host2.room import place as _RP

        _RP.wrap_world_spec()
    STATE["installed"] = True


# ------------------------------------------------------------------------------------------------ the scene's stations, body terms
def stations(inner) -> dict:
    """{station: {origin_xy, direction_xy, facing_yaw}} in the world frame of the body (env origin added): the scene's robot line
    (stations.Spot / StationLayout.world_xy: x = ox + v, y = oy - u, the robot facing +x, the bench behind the front line x = ox).
    Room scene: the room's body-level station table (room_stations)."""
    from matterix_tasks.chemlab_embodied import stations as ST

    if _ROOM.active() is not None:
        return room_stations(inner)

    o0 = env_origin(inner)
    out = {}
    for s in (getattr(inner.scene, "lays", None) or {}):
        if s in ST.STATION_ORIGINS:
            ox, oy = ST.STATION_ORIGINS[s]
            out[s] = {"origin_xy": (float(ox) + o0[0], float(oy) + o0[1]), "direction_xy": (0.0, -1.0), "facing_yaw": 0.0}
    return out


def env_origin(inner):
    o = inner.env.scene.env_origins[int(getattr(inner, "env_index", 0))]
    return [float(c) for c in o]


STATION_BAND_M = 1.5               # objects the body's contact views watch: movable ones within this distance (m) of the station's line


def objects(inner, station_x=None, band=STATION_BAND_M) -> dict:
    """{scene name: (RigidObject, prim path of its rigid body)} of the movable labware (not kinematic) that has contact reporting
    (STATE['contact_objects']); with station_x (world): only those within band of the station line x = station_x (the body's contact
    matrices are computed every physics step: watching all 400+ objects of the lab made each step several times slower)."""
    from pxr import Usd, UsdPhysics

    stage = inner.env.sim.stage if hasattr(inner.env.sim, "stage") else __import__("omni.usd").usd.get_context().get_stage()
    e = int(getattr(inner, "env_index", 0))
    out = {}
    why = {}
    for n in STATE["contact_objects"]:
        try:
            a = inner.env.scene[n]
        except KeyError:
            why.setdefault("not in the scene", []).append(n)
            continue
        root = a.cfg.prim_path.replace("env_.*", f"env_{e}")
        prim = stage.GetPrimAtPath(root)
        if not prim.IsValid():
            why.setdefault("no prim", []).append(root)
            continue
        if station_x is not None and _ROOM.active() is not None:
            try:
                p0 = inner.pose(n)[0]
                pxy = (float(p0[0]) + float(env_origin(inner)[0]), float(p0[1]) + float(env_origin(inner)[1]))
            except Exception:  # noqa: BLE001
                pxy = None
            near = [st["origin_xy"] for st in room_stations(inner).values() if abs(float(st["origin_xy"][0]) - float(station_x)) < 1e-9]
            if pxy is None or not near or min(math.dist(pxy, q) for q in near) > band:
                why.setdefault("away from the station", []).append(n)
                continue
        elif station_x is not None:
            try:
                px = float(inner.pose(n)[0][0]) + float(env_origin(inner)[0])
            except Exception:  # noqa: BLE001
                px = None
            if px is None or abs(px - float(station_x)) > band:
                why.setdefault("away from the station", []).append(n)
                continue
        rb = None
        for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
            if p.HasAPI(UsdPhysics.RigidBodyAPI):
                rb = p
                kin = p.GetAttribute("physics:kinematicEnabled")
                if kin and kin.Get():
                    why.setdefault("kinematic", []).append(n)
                    break
                if "PhysxContactReportAPI" in p.GetAppliedSchemas():
                    out[n] = (a, p.GetPath().pathString)
                    break
        if n not in out and n not in why.get("kinematic", ()):
            why.setdefault("no contact report API", []).append([root, None if rb is None else [rb.GetPath().pathString, list(rb.GetAppliedSchemas())]])
    STATE["objects_why"] = {k: (len(v), v[:2]) for k, v in why.items()}
    return out


def franka_base(inner):
    """The build's arm's base (world).  Room scene: the frame point of the body's start station instead (room_start), so the host's
    nearest-station rule puts the body there."""
    import torch

    if _ROOM.active() is not None:
        st = room_stations(inner)[room_start(inner)]
        return [float(st["frame_xy"][0]), float(st["frame_xy"][1]), float(env_origin(inner)[2]), 0.0, 0.0, 0.0, 1.0]

    r = inner.env.scene["robot"]
    with torch.inference_mode():
        P = r.data.root_link_pose_w
        P = P.torch if hasattr(P, "torch") else P
        return [float(c) for c in P[int(getattr(inner, "env_index", 0))]]


def park_franka(inner):
    """The Franka (fixed base) moved off the lab floor: root pose written, at rest; its joints keep their angles."""
    import torch

    r = inner.env.scene["robot"]
    o0 = env_origin(inner)
    px, py, pz = STATE["park_franka"]
    pose = torch.tensor([[px + o0[0], py + o0[1], pz + o0[2], 0.0, 0.0, 0.0, 1.0]], dtype=torch.float32)
    r.write_root_pose_to_sim_index(root_pose=pose)
    r.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6))
    return [px, py, pz]


def station_u(inner, station, xy_world) -> float:
    from matterix_tasks.chemlab_embodied import stations as ST

    if _ROOM.active() is not None:                 # room scene: u along the room station's line
        st = room_stations(inner)[station]
        d = st["direction_xy"]
        return float((xy_world[0] - st["origin_xy"][0]) * d[0] + (xy_world[1] - st["origin_xy"][1]) * d[1])

    o0 = env_origin(inner)
    return float(ST.STATION_ORIGINS[station][1] + o0[1] - xy_world[1])


class SimProxy:
    """The body session's `sim`: step() = one physics step of the lab env (module doc, 3).  on_env_step(k) is called after each env
    step's post-step (the episode's watches sample there)."""

    def __init__(self, inner, on_env_step=None):
        self.inner, self.env = inner, inner.env
        self.dec = int(self.env.cfg.decimation)
        self.n = 0
        self.env_steps = 0
        self.on_env_step = on_env_step
        self.diverged = None
        from rua.host2 import cell_lid as _LD      # HOST2_CELL_LID: the lid's own rule in place of the thread count, before the fast paths wrap the caps' steps
        if _LD.on():
            print(f"[host2] cell lid: rule on {_LD.rule(self.env)}", flush=True)
        from rua.host2 import fastpaths as _FP   # exact idle fast paths of the lab's per-physics-step parts (speed only)

        self.fast = _FP.install(self.env)
        from rua.host2 import rides as _RD        # (HOST2_RIDES, default 0: nothing): a thing in its seat of a carried carrier is in that carrier; after the where filter, so that it is outermost
        if _RD.on():
            self.fast.update(_RD.install())
        self.cad = _FP.Cadence(self.env, self.dec)   # setting lab_every: which physics steps run the whole scene's write / sensor marks
        self.fast["lab_every"] = self.cad.info()
        lab = _ROOM.active()
        if lab is not None:                          # room scene: the room's own runtime rules on every physics step from here on
            STATE["inner"] = inner
            from rua.host2.room import place as _RP

            self.fast["room_runtime"] = STATE["room_runtime"] = _RP.connect_runtime(self.env.sim, lab)

    @property
    def stage(self):
        return self.env.sim.stage

    def step(self, render=False):
        env = self.env
        whole = self.cad.whole(self.n)
        self.cad.write(whole)                        # env.scene.write_data_to_sim()
        env.sim.step(render=False)
        self.cad.update(env.physics_dt, whole)       # env.scene.update(dt)
        self.n += 1
        if self.n % self.dec == 0:
            self._post()

    def _post(self):
        from matterix_tasks.chemlab_embodied.executor import SimDiverged

        from rua.host2 import light_bodies as _LB, light_solver as _LIGHT

        env, ex = self.env, self.inner
        env.semantic_manager.step(semantic_actions=None)
        env.episode_length_buf += 1
        env.common_step_counter += 1
        ex.__dict__["_r3151_steps"] = ex.__dict__.get("_r3151_steps", 0) + 1
        if getattr(ex, "step_hook", None) is not None:
            ex.step_hook(ex)
        if ex.__dict__.get("dclamps"):
            ex._dclamp_step()
        if getattr(ex, "cap_substep", 0):
            from matterix_tasks.chemlab_embodied import clamps as _CL

            _CL.cap_filter_step(env, ex.__dict__.setdefault("_cap_filter_state", {}), ex.scene)
        if _LIGHT.on():                              # more solver passes for a very light cap while it is off its container
            _LIGHT.follow(env)
        if _LB.on():                                 # (HOST2_LIGHT_BODY, HOST2_TIP_PATCH_MM): once in the life of a simulator
            _LB.once(ex)
            _LB.follow(ex)                           # 12-25 (HOST2_LIGHT_BODY_WHEN=1): only while a step has to do with one of them
        self.env_steps += 1
        if self.on_env_step is not None:
            self.on_env_step(self.env_steps)
        bad = ex._diverged_now() or body_diverged(env)
        if bad is not None:
            ex.diverged = bad
            self.diverged = bad
            raise SimDiverged(bad)


def body_diverged(env) -> str | None:
    """12-22 (robust): is the episode's own robot still a robot?  The build's test watches the items and its own arm only.  run1, slot 41, 15:08:
    an arm pressed into the fridge (44,811 N), then the body's place was not a number any more, the walk was judged NOT_AT_STATION and the next
    verb died in the walk's planner.  -> what is wrong, or None"""
    import torch
    from matterix_tasks.chemlab_embodied import executor as EX

    try:
        d = env.scene[BODY_KEY].data
        p, q = EX._t(d.root_link_pos_w)[0] - env.scene.env_origins[0], EX._t(d.joint_pos)[0]
    except (KeyError, AttributeError):                   # a scene without a second body
        return None
    far = float(getattr(EX, "DIVERGED_M", 100.0))
    if not bool(torch.isfinite(p).all()) or float(p.norm()) > far:
        return "the robot's own body"
    return None if bool(torch.isfinite(q).all()) else "the robot's joints"


def yaw_of(q_xyzw) -> float:
    x, y, z, w = (float(c) for c in q_xyzw)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


# ------------------------------------------------------------------------------------------------ bridges1: the Franka's hold
def semantics_of(env, cls_name: str) -> list:
    """Every semantic instance of a class in the env (the build's own collector, grip_force._sems, borrowed)."""
    from matterix_tasks.chemlab_embodied import grip_force as GF

    return GF._sems(env, cls_name)


GA_FIELDS = ("_robot", "_grip_ids")


def ga_off(inner) -> list:
    """U1a / U3 (franka_reads_audit.json): every GraspAttach of the env switched off for an episode on a two-handed body - its Franka
    references taken away (GraspAttach.step / current_held and the build's wrappers return early without them: grasp_attach.py 158,
    phys1214_perf fast_step, grip_force cap gate) and its hold cleared, so no item is attached to the Franka's hand and no hold starts.
    The new bodies hold by contact alone.  -> the saved state for ga_restore."""
    saved = []
    for ga in semantics_of(inner.env, "GraspAttach"):
        st = {f: getattr(ga, f, None) for f in GA_FIELDS}
        st["held"] = ga.held.clone() if hasattr(ga.held, "clone") else ga.held
        saved.append((ga, st))
        ga._robot, ga._grip_ids = None, None
        try:
            ga.held[:] = False
            ga._was_closed[:] = False
        except Exception:  # noqa: BLE001
            pass
        ga._hold_cache = None
    return saved


def ga_restore(saved) -> int:
    """The Franka references of every GraspAttach back (after the episode).  The holds stay cleared: the Franka is parked; the next
    reset rebuilds the scene's start."""
    n = 0
    for ga, st in saved or []:
        for f in GA_FIELDS:
            setattr(ga, f, st.get(f))
        ga._hold_cache = None
        n += 1
    return n


# ------------------------------------------------------------------------------------------------ room scene: stations
ROOM_START = "HOST2_ROOM_START"     # optional: the room station the body starts at (default: the room's zone station of the build's start)
_ROOM_TABLES = {}


def room_nav():
    """(tables.Room, nav.Occupancy) of the active room (cached)."""
    from rua.host2.room import nav as _N
    from rua.host2.room import tables as _T

    lab = _ROOM.active()
    k = lab["lab"]
    if k not in _ROOM_TABLES:
        room = _T.load(k)
        _ROOM_TABLES[k] = (room, _N.Occupancy(room))
    return _ROOM_TABLES[k]


PATH_MARGIN_M = 0.03    # room paths: kept free beyond the body's half-width (the path follower's small deviation; ours)


def body_footprint():
    """Body-frame footprint box (x_lo, x_hi, y_lo, y_hi) of the body with its arms tucked (adapter.footprint_m: the body's Spec
    numbers), None when the body gives none."""
    fn = getattr(STATE.get("adapter"), "footprint_m", None)
    return None if fn is None else tuple(float(v) for v in fn(None))


def body_radius():
    """The body's planar radius used for paths: with a footprint the half-width across the direction of travel (the body
    drives along the path, its arms tucked) + PATH_MARGIN_M; else measured on the body in the scene (room/route.measure_radius) once
    it stands there; before that the room table's own clearance radius (robot_stations.json robot.clearance_radius_m)."""
    fp = body_footprint()
    if fp is not None:
        return max(-fp[2], fp[3]) + PATH_MARGIN_M
    r = STATE.get("body_radius")
    if r:
        return float(r)
    room, _occ = room_nav()
    return float((room.stations_tab.get("robot") or {}).get("clearance_radius_m") or 0.28)


def room_stations(inner=None, radius=None) -> dict:
    """The body-level station table of the room in the env frame: every room station (room/nav.stations_for_body: origin_xy,
    direction_xy, facing_yaw, frame_xy, approach_xy, ...) and every chemlab zone name as an alias of the room's zone-pads station."""
    from rua.host2.room import nav as _N
    from rua.host2.room import place as _RP

    r = float(radius if radius is not None else body_radius())
    o0 = env_origin(inner) if inner is not None else [0.0, 0.0, 0.0]
    key = (STATE["adapter"].name, round(r, 4), tuple(round(c, 6) for c in o0), tuple(sorted(_N.STATION_U0.items())))   # + the placement's
    c = STATE.setdefault("room_stations", {})                                                                     # pads-station shifts
    if key in c:
        return c[key]
    room, occ = room_nav()
    tab = _N.stations_for_body(room, occ, STATE["adapter"], r, footprint=body_footprint())
    dx, dy = _RP.ROOM_OFFSET[0] + o0[0], _RP.ROOM_OFFSET[1] + o0[1]

    def sh(p):
        return None if p is None else (round(p[0] + dx, 4), round(p[1] + dy, 4))
    out = {}
    for n, e in tab.items():
        if e is None:
            continue
        out[n] = dict(e, origin_xy=sh(e["origin_xy"]), stand_xy=sh(e["stand_xy"]), frame_xy=sh(e["frame_xy"]), approach_xy=sh(e["approach_xy"]))
    for z, s in _N.zone_aliases(room).items():
        if s in out and z not in out:
            out[z] = dict(out[s], alias_of=s)
    c[key] = out
    STATE["room_unplaced"] = sorted(n for n, e in tab.items() if e is None or e.get("approach_xy") is None)
    return out


def room_start(inner) -> str:
    import os

    st = room_stations(inner)
    want = os.environ.get(ROOM_START)
    if want:
        if want not in st:
            raise KeyError(f"{ROOM_START}={want!r} is not a station of the room ({len(st)} stations)")
        return want
    z = getattr(inner, "station", None)
    if z in st:
        return z
    return sorted(st)[0]


def to_room_xy(inner, xy):
    """env-frame xy -> the room's own frame (its tables' frame)."""
    from rua.host2.room import place as _RP

    o0 = env_origin(inner)
    return (float(xy[0]) - _RP.ROOM_OFFSET[0] - o0[0], float(xy[1]) - _RP.ROOM_OFFSET[1] - o0[1])
