"""G1-D standing check in the body's OWN check scene (floor + bench box as rua/bodies/unitree_g1d_dex3/checks/primitives_check.py),
with the lab's scene settings switched on one at a time (DIAG_VARIANT).  Run through the guard: RH_ENV=rua/host2/diag/env_diag.sh.
The robot stands (brake on, tucked rest pose) for DIAG_STEPS physics steps at 1/120 s; written: chassis slide (mm), turn (deg), tilt,
peak wheel / caster contact force (N), to rua/host2/checks/g1d_stand_<variant>.json.

Variants: base (check scene as shipped) | ext_on (enable_external_forces_every_iteration) | bounce (bounce_threshold_velocity 0.01) |
fcd (friction_correlation_distance 0.00625) | floorbox (floor contact offset 0.5 mm, rest offset 0, no material) | lab (all four) |
lab_bodyfix (all four + DIAG_BODYFIX, see the code)."""
import argparse
import json
import math
import os
import sys
import time

ap = argparse.ArgumentParser()
from isaaclab.app import AppLauncher  # noqa: E402

AppLauncher.add_app_launcher_args(ap)
args, _rest = ap.parse_known_args()
args.headless = True
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402
from isaaclab_physx.physics import PhysxCfg  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, REPO)
from rua.bodies.unitree_g1d_dex3 import session as SES  # noqa: E402
from rua.bodies.unitree_g1d_dex3 import spec as S  # noqa: E402

V = os.environ.get("DIAG_VARIANT", "base")
N = int(os.environ.get("DIAG_STEPS", "600"))
lab = V.startswith("lab")
V0 = V
px = PhysxCfg()
if V in ("ext_on",) or lab:
    px.enable_external_forces_every_iteration = True
if V in ("bounce",) or lab:
    px.bounce_threshold_velocity = 0.01
if V in ("fcd",) or lab:
    px.friction_correlation_distance = 0.00625
sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=S.DT, device="cpu", physics=px))
fprops = (sim_utils.CollisionPropertiesCfg(contact_offset=0.0005, rest_offset=0.0) if (V == "floorbox" or lab) else sim_utils.CollisionPropertiesCfg())
FS = (84.4, 119.0) if "bigfloor" in V else (20.0, 20.0)     # bigfloor: the lab floor box's size (solid_bench: built poses + 30 m margin)
if "bigfloor" in V:
    fprops = sim_utils.CollisionPropertiesCfg(contact_offset=0.0005, rest_offset=0.0)
floor = sim_utils.CuboidCfg(size=(FS[0], FS[1], 0.5), collision_props=fprops)
floor.func("/World/Floor", floor, translation=(0.0, 0.0, -0.25))
BENCH_TOP, BENCH_DEPTH, BENCH_WIDTH = 0.857, 0.75, 1.5
XB = S.CHASSIS_FRONT_X_M + 0.06
bench = sim_utils.CuboidCfg(size=(BENCH_DEPTH, BENCH_WIDTH, BENCH_TOP), collision_props=sim_utils.CollisionPropertiesCfg())
bench.func("/World/Bench", bench, translation=(XB + BENCH_DEPTH / 2, 0.0, BENCH_TOP / 2))
_rcfg = SES.Session.robot_cfg()
if "ilg1" in V:                           # Isaac Lab's own G1 settings (isaaclab_assets/robots/unitree.py G1_CFG, BSD-3): rigid + articulation props
    _rcfg.spawn.rigid_props = sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, retain_accelerations=False, linear_damping=0.0, angular_damping=0.0,
                                                               max_linear_velocity=1000.0, max_angular_velocity=1000.0, max_depenetration_velocity=1.0)
    _rcfg.spawn.articulation_props = sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=False, solver_position_iteration_count=8,
                                                                            solver_velocity_iteration_count=4)
if "stiff" in V:                          # the earlier arm gains (3000 / 100 / 0.001) with everything else as configured
    _a = _rcfg.actuators["arms"]
    _a.stiffness, _a.damping, _a.armature = 3000.0, 100.0, 0.001
robot = Articulation(_rcfg)
if "pad" in V:                            # the body's own floor pad: 20 x 20 x 0.5 m kinematic box, top z 0; the body does not pair with the big floor
    from isaaclab.assets import RigidObject as _RO, RigidObjectCfg as _ROC
    pad = _RO(_ROC(prim_path="/World/BodyPad", spawn=sim_utils.CuboidCfg(size=(20.0, 20.0, 0.5), rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                                                                      mass_props=sim_utils.MassPropertiesCfg(mass=100.0), collision_props=sim_utils.CollisionPropertiesCfg()),
                   init_state=_ROC.InitialStateCfg(pos=(0.0, 0.0, -0.25))))
stage = sim.stage
nlinks = SES.Session.enable_contact_reports("/World/Robot", stage)
if "pad" in V:
    from pxr import UsdPhysics as _UP2
    _fp = _UP2.FilteredPairsAPI.Apply(stage.GetPrimAtPath("/World/Robot"))
    _fp.CreateFilteredPairsRel().AddTarget("/World/Floor")
fix = {}
if "_co" in V:                            # the body's own wheel / caster colliders: an explicit contact offset (m), rest offset 0
    from pxr import Usd as _U, UsdPhysics as _UP, PhysxSchema as _PS
    co = float(V.split("_co")[1]) / 1000.0
    nn = 0
    for p_ in _U.PrimRange(stage.GetPrimAtPath("/World/Robot")):
        if p_.HasAPI(_UP.CollisionAPI) and ("Wheel" in str(p_.GetPath()) or "Caster" in str(p_.GetPath())):
            api = _PS.PhysxCollisionAPI.Apply(p_)
            api.CreateContactOffsetAttr(co)
            api.CreateRestOffsetAttr(0.0)
            nn += 1
    fix = {"wheel_caster_colliders": nn, "contact_offset_m": co}
if V == "lab_bodyfix":
    fix = SES.Session.wheel_contact_fix("/World/Robot", stage) if hasattr(SES.Session, "wheel_contact_fix") else {"none": True}
sim.reset()
stations = {"bench": {"origin_xy": (XB, 0.0), "direction_xy": (0.0, -1.0), "facing_yaw": 0.0}}
ses = SES.Session(sim, robot, stations=stations, objects={}, station="bench")
if "teleport" in V:                       # as host2 places the body: Session.reset to a root pose elsewhere (the lab's park -> spot move)
    ses.reset(root_pose=[5.0, 5.0, S.FLOOR_BELOW_ORIGIN_M + 0.0016, 0.0, 0.0, 0.0, 1.0], station="bench")
from pxr import Usd, UsdPhysics  # noqa: E402
from isaaclab_physx.physics import PhysxManager  # noqa: E402

wl = [p.GetPath().pathString for p in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot")) if p.HasAPI(UsdPhysics.RigidBodyAPI)
      and ("Wheel" in p.GetName() or "Caster" in p.GetName() or p.GetName() == "AGV_link")]
cv = PhysxManager.get_physics_sim_view().create_rigid_contact_view(wl)


def root():
    P = robot.data.root_link_pose_w
    return np.asarray((P.torch if hasattr(P, "torch") else P)[0], float)


def yaw(q):
    x, y, z, w = q
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


r0 = root()
peak = np.zeros(len(wl))
trace = []
t0 = time.time()
for k in range(N):
    ses._step(1)
    f = cv.get_net_contact_forces(S.DT)
    f = np.linalg.norm(np.asarray(f.torch if hasattr(f, "torch") else f).reshape(len(wl), 3), axis=1)
    peak = np.maximum(peak, f)
    if (k + 1) % 60 == 0:
        r = root()
        trace.append({"step": k + 1, "slide_mm": round(float(np.linalg.norm(r[:2] - r0[:2])) * 1e3, 1), "turn_deg": round(yaw(r[3:7]) - yaw(r0[3:7]), 2),
                      "tilt_deg": round(float(ses.balance()[1]), 2), "z_mm": round(float(r[2] - r0[2]) * 1e3, 1), "max_wheel_n": round(float(f.max()), 1)})
drive = []
if "drive" in V:                          # the carried base along the bench line and back, then a tuck-free hold
    o = ses.act({"control": "tuck", "hand": "both"})["outcome"]
    drive.append({"tuck": o["status"], "message": o.get("message")})
    for u in (0.5, 0.0):
        o = ses.act({"control": "base", "station": "bench", "u_m": u})["outcome"]
        r = root()
        drive.append({"u_m": u, "status": o["status"], "reason": o.get("reason"), "message": o.get("message"), "steps": o.get("steps"),
                      "z_mm": round(float(r[2] - r0[2]) * 1e3, 2), "tilt_deg": round(float(ses.balance()[1]), 3)})
from rua.host2.diag import artdump as AD_  # noqa: E402
out = {"carb": AD_.carb_physics(), "usd": AD_.usd_wheels(stage, "/World/Robot"), "art": AD_.dump(robot), "variant": V, "steps": N, "dt": S.DT, "spawn_root_z": round(float(r0[2]), 4), "floor_top_z": 0.0, "contact_links": nlinks, "fix": fix,
       "trace": trace, "drive": drive, "peak_n": {wl[i].rsplit('/', 1)[-1]: round(float(peak[i]), 1) for i in np.argsort(-peak)[:8]}, "wall_s": round(time.time() - t0, 1)}
p = os.path.join(REPO, "rua/host2/checks", f"g1d_stand_{V}.json")
open(p, "w").write(json.dumps(out, indent=1))
print("[diag] " + json.dumps(out), flush=True)
app.close()
