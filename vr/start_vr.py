"""Walk through a ChemLab laboratory in virtual reality: Isaac Sim 6.0.1, OpenXR, Meta Quest 3 (README.md next to this file).

    python.bat start_vr.py --lab lab2                 open the analysis lab, press Play, start VR            (Isaac Sim's own python)
    python.bat start_vr.py --lab lab2 --guide lab2_open_a_bottle      the same with a step-by-step guide in the room
    python     start_vr.py --lab lab2 --check         look at the files only: no simulator, no headset, any python with OpenUSD
    python.bat start_vr.py --lab lab2 --precook       once, without a headset: let PhysX prepare every collision shape

What it does: opens the lab (your files are never changed, every edit lives on the session layer), runs CPU PhysX at 60 Hz for the
WHOLE lab (right after Play every body is put to sleep and wakes when something touches it), switches the OpenXR extensions on, puts
you on the floor at a start spot, asks Isaac Sim to start VR, gives you two physics hands (vr_hand.py) and writes logs/vr_<time>.log
(frame rate every 5 s, what the hands did).  If the headset stays dark: Window -> XR -> Start VR.
"""
import argparse
import atexit
import datetime
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# omni.kit.xr.ui.stage holds the controller tools (teleport, turn, menu); Isaac's VR app file does not switch it on
XR_EXTS = ["omni.kit.xr.core", "omni.kit.xr.system.openxr", "omni.kit.xr.ui.window.profile", "omni.kit.xr.ui.stage"]
XR_KIT = "isaacsim.exp.base.xr.vr.kit"
KIT_MDL = {"OmniPBR.mdl", "OmniGlass.mdl", "OmniSurface.mdl", "OmniSurfacePresets.mdl"}   # shaders that come with Isaac Sim
CAPS_ROOT = "/World/L6/Labware"

with open(os.path.join(HERE, "labs.json"), encoding="utf-8") as _fh:
    LABS = json.load(_fh)["labs"]


def parse(argv=None):
    ap = argparse.ArgumentParser(description="Walk through a ChemLab laboratory in virtual reality (Isaac Sim 6.0.1, OpenXR).",
                                 epilog="labs: " + "; ".join(f"{k} = {v['about']}" for k, v in LABS.items()))
    ap.add_argument("--lab", default="lab2", choices=sorted(LABS))
    ap.add_argument("--labs-dir", default="", help="the folder of the labs that holds rooms/ (default: $CHEMLAB_LAB, else lab/ or "
                    "training_ground/ beside or above this folder)")
    ap.add_argument("--stage", default="", help="open this USD file instead of a lab (Z up, metres)")
    ap.add_argument("--start", default="", help="start spot by name (labs.json); default: the lab's first one")
    ap.add_argument("--start-at", default="", metavar="X,Y,LOOKX,LOOKY", help="start spot in metres, instead of a name")
    ap.add_argument("--guide", default="", help="step-by-step guide in the room, guide/<NAME>.json")
    ap.add_argument("--check", action="store_true", help="check files, start spot and guide without a simulator, then stop")
    ap.add_argument("--precook", action="store_true", help="open the lab once without a headset so that PhysX prepares and stores every "
                    "collision shape (minutes); later starts are quick")
    ap.add_argument("--no-xr", action="store_true", help="no headset: open the lab in the desktop window")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--no-auto-start", action="store_true", help="do not start VR by itself (Window -> XR -> Start VR)")
    ap.add_argument("--no-physics", action="store_true", help="do not press Play: look only (highest frame rate)")
    ap.add_argument("--physics-threads", type=int, default=8)
    ap.add_argument("--max-substeps", type=int, default=2, help="most physics steps per picture; if physics is slower than real time, "
                    "simulated time slows down instead of the picture freezing")
    ap.add_argument("--hand", default="on", choices=["on", "off"], help="physics hands on the controllers")
    ap.add_argument("--hand-offset", type=float, default=0.0, help="grip point this many metres in front of the controller")
    ap.add_argument("--xr-quality", default="", choices=["", "performance", "balanced", "quality"], help="empty = Isaac's setting")
    ap.add_argument("--xr-res", type=float, default=0.0, help="resolution multiplier, e.g. 0.8 (0 = Isaac's setting)")
    ap.add_argument("--mirror", default="left", choices=["left", "right", "both", "viewport", "off"],
                    help="what the desktop window shows while you are in VR (for recording)")
    ap.add_argument("--mirror-fit", default="crop", choices=["crop", "letterbox", "stretch"])
    ap.add_argument("--clean-view", default=True, action=argparse.BooleanOptionalAction,
                    help="hide the button labels and the XR status bar")
    ap.add_argument("--desktop-ui", default="fullscreen", choices=["fullscreen", "minimized", "current"])
    ap.add_argument("--wall-seconds", type=float, default=0.0, help="stop after this many seconds (0 = until you close Isaac Sim)")
    ap.add_argument("--hand-test", default="", metavar="REPORT.json", help="lab2 only, no headset: a scripted hand opens doors, carries a "
                    "bottle and unscrews its cap; writes the numbers to REPORT.json")
    a = ap.parse_args(argv)
    if a.precook or a.hand_test:
        a.no_xr = a.headless = True
        a.no_physics = False
    if a.hand_test and a.lab != "lab2":
        ap.error("--hand-test knows the doors and bottles of lab2 only")
    return a


def find_labs(a):
    """the folder that holds rooms/"""
    up = os.path.dirname(HERE)
    tried = [a.labs_dir] if a.labs_dir else [os.environ.get("CHEMLAB_LAB", "")] + [
        os.path.join(b, n) for b in (HERE, up, os.path.dirname(up)) for n in ("lab", "training_ground")]
    for d in [t for t in tried if t]:
        if os.path.isdir(os.path.join(d, "rooms", "l6")):
            return os.path.abspath(d)
    raise SystemExit("the labs were not found (looked for rooms/l6 in: " + ", ".join(t for t in tried if t) + ").  Download "
                     "training_ground/ from the ChemLab dataset on Hugging Face and pass --labs-dir FOLDER")


def stage_path(a):
    return os.path.abspath(a.stage) if a.stage else os.path.join(find_labs(a), *LABS[a.lab]["stage"].split("/"))


def start_spot(a):
    """name, x, y, direction in degrees"""
    if a.start_at:
        x, y, lx, ly = (float(v) for v in a.start_at.split(","))
        name = "given"
    else:
        spots = LABS[a.lab]["start"]
        name = a.start or next(iter(spots))
        if name not in spots:
            raise SystemExit(f"start spot {name!r} is not in {a.lab}; there are: {', '.join(spots)}")
        (x, y), (lx, ly) = spots[name]["at"], spots[name]["look"]
    return name, x, y, math.degrees(math.atan2(ly - y, lx - x))


# ------------------------------------------------------------------------------------------- the check without a simulator
def blocked_by(stage, x, y, radius=0.25, low=0.12, high=1.9):
    """the first visible thing whose surface comes within `radius` of a person standing at (x, y), or None"""
    import numpy as np
    from pxr import Usd, UsdGeom
    bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    xc = UsdGeom.XformCache()
    for p in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdGeom.Gprim) or UsdGeom.Imageable(p).ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
            continue
        r = bb.ComputeWorldBound(p).ComputeAlignedRange()
        if r.IsEmpty():
            continue
        a, b = r.GetMin(), r.GetMax()
        if b[2] < low or a[2] > high or math.hypot(max(a[0] - x, 0, x - b[0]), max(a[1] - y, 0, y - b[1])) >= radius:
            continue
        if not p.IsA(UsdGeom.Mesh):
            return str(p.GetPath())
        m = UsdGeom.Mesh(p)
        pts, cnt, idx = (np.array(q.Get()) for q in (m.GetPointsAttr(), m.GetFaceVertexCountsAttr(), m.GetFaceVertexIndicesAttr()))
        M = np.array(xc.GetLocalToWorldTransform(p))
        v = (pts @ M[:3, :3] + M[3, :3])[idx]
        first = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        lo, hi = np.minimum.reduceat(v, first), np.maximum.reduceat(v, first)      # the box of every face
        k = (hi[:, 2] > low) & (lo[:, 2] < high)
        dx = np.maximum(np.maximum(lo[k, 0] - x, x - hi[k, 0]), 0)
        dy = np.maximum(np.maximum(lo[k, 1] - y, y - hi[k, 1]), 0)
        if len(dx) and np.hypot(dx, dy).min() < radius:
            return str(p.GetPath())
    return None


def count(stage):
    """what is in the stage, and which files it names but does not find"""
    from pxr import Sdf, Usd, UsdPhysics
    n = {"prims": 0, "rigid_bodies": 0, "articulations": 0, "joints": 0, "colliders": 0, "screw_caps": 0, "shaders_from_isaac_sim": 0}
    missing = []
    for p in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        n["prims"] += 1
        n["rigid_bodies"] += p.HasAPI(UsdPhysics.RigidBodyAPI)
        n["articulations"] += p.HasAPI(UsdPhysics.ArticulationRootAPI)
        n["colliders"] += p.HasAPI(UsdPhysics.CollisionAPI)
        if p.IsA(UsdPhysics.Joint):
            n["joints"] += 1
            n["screw_caps"] += p.GetName() == "eb_cap_joint" and str(p.GetPath()).startswith(CAPS_ROOT)
        for at in p.GetAttributes():
            t = at.GetTypeName()
            if t not in (Sdf.ValueTypeNames.Asset, Sdf.ValueTypeNames.AssetArray):
                continue
            v = at.Get()
            for f in ([] if v is None else v if t == Sdf.ValueTypeNames.AssetArray else [v]):
                if f and f.path and not f.resolvedPath:
                    if os.path.basename(f.path) in KIT_MDL:
                        n["shaders_from_isaac_sim"] += 1
                    else:
                        missing.append(f"{p.GetPath()}.{at.GetName()} = {f.path}")
    return n, missing


def check(a):
    bad = []
    path = stage_path(a)
    print(f"stage: {path}")
    if not os.path.isfile(path):
        raise SystemExit("this file does not exist")
    if a.guide:
        import vr_guide
        cfg = vr_guide.load(HERE, a.guide)
        bad += vr_guide.missing_panels(HERE, a.guide, cfg)
        if cfg.get("lab") and (a.stage or cfg["lab"] != a.lab):
            bad.append(f"guide {a.guide} belongs to {cfg['lab']}")
    try:
        from pxr import Usd, UsdGeom
    except ImportError:
        raise SystemExit("this python has no OpenUSD (python -m pip install usd-core numpy): the stage itself was not looked at")
    stage = Usd.Stage.Open(path)
    n, missing = count(stage)
    print("in it: " + json.dumps(n))
    bad += [f"missing file: {m}" for m in missing[:20]]
    if str(UsdGeom.GetStageUpAxis(stage)) != "Z" or abs(UsdGeom.GetStageMetersPerUnit(stage) - 1.0) > 1e-6:
        bad.append("the stage must be Z up and in metres")
    name, x, y, yaw = start_spot(a)
    b = blocked_by(stage, x, y)
    print(f"start spot {name}: ({x:.2f}, {y:.2f}) m, looking {yaw:.0f} degrees: " + ("free" if b is None else f"blocked by {b}"))
    if b is not None:
        bad.append(f"start spot {name} is blocked by {b}")
    if a.guide:
        w = vr_guide.missing_targets(stage, cfg)
        print(f"guide {a.guide}: {len(cfg['steps'])} steps, " + ("everything it points at is there" if not w else f"{len(w)} missing"))
        bad += w
    longest = max((len(l.realPath) for l in stage.GetUsedLayers() if l.realPath), default=0)
    print(f"longest path of a layer: {longest} characters" + (" (Windows stops at 260: use a shorter folder)" if longest > 230 else ""))
    for m in bad:
        print("PROBLEM " + m)
    print("check: " + ("ok" if not bad else f"{len(bad)} problem(s)"))
    return 1 if bad else 0


args = parse()
if args.check:
    sys.exit(check(args))
STAGE = stage_path(args)
if not os.path.isfile(STAGE):
    raise SystemExit(f"{STAGE} does not exist")
POSE = start_spot(args)

# ------------------------------------------------------------------------------------------- from here on Isaac Sim is needed
os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
STAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_PATH = os.path.join(HERE, "logs", f"vr_{STAMP}.log")
KIT_LOG_PATH = os.path.join(HERE, "logs", f"kit_{STAMP}.log")
_t0 = time.time()


def log(msg):
    line = f"{datetime.datetime.now().isoformat(timespec='milliseconds')} +{time.time() - _t0:7.1f}s  {msg}"
    print("[start_vr] " + line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def show_log_paths():
    print(f"\n[start_vr] log files:\n  this script: {LOG_PATH}\n  Isaac Sim:   {KIT_LOG_PATH}\n", flush=True)


atexit.register(show_log_paths)
log(f"start: python {sys.version.split()[0]} {sys.platform}, stage {STAGE}, VR {'off' if args.no_xr else 'on'}")

try:
    from isaacsim import SimulationApp
except ImportError:
    raise SystemExit("Isaac Sim is missing in this python: start with Isaac Sim's own python.bat / python.sh (or use --check)")

exp = os.path.join(os.environ.get("EXP_PATH", ""), XR_KIT)
use_xr_kit = not args.no_xr and not args.headless and os.path.isfile(exp)
simapp = SimulationApp({"headless": args.headless, "renderer": "RaytracedLighting", "width": 1920, "height": 1080, "sync_loads": True,
                        "extra_args": [f"--/log/file={KIT_LOG_PATH}", "--/log/fileFlushLevel=warn",
                                       f"--/persistent/physics/numThreads={args.physics_threads}"]},
                       experience=exp if use_xr_kit else "")
log(f"Isaac Sim up (experience: {exp if use_xr_kit else 'default python app'})")

import carb  # noqa: E402
import omni.kit.app  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, PhysxSchema, Usd, UsdPhysics  # noqa: E402

app = omni.kit.app.get_app()
settings = carb.settings.get_settings()


def set_realtime():
    """simulated time follows the wall clock (Isaac Sim's python app otherwise runs fixed steps)"""
    settings.set("/app/runLoops/main/manualModeEnabled", False)
    settings.set("/app/player/useFixedTimeStepping", False)
    tl = omni.timeline.get_timeline_interface()
    tl.set_play_every_frame(False)
    tl.set_looping(False)
    tl.set_end_time(1.0e9)


def enable_xr():
    em = app.get_extension_manager()
    ok = []
    for e in XR_EXTS:
        try:
            em.set_extension_enabled_immediate(e, True)
            ok.append(f"{e}={em.is_extension_enabled(e)}")
        except Exception as ex:  # noqa: BLE001
            ok.append(f"{e}=ERROR {ex}")
    log("XR extensions: " + ", ".join(ok))
    for p in ("/persistent/xr/profile/vr/system/display", "/xr/profile/vr/system/display"):
        settings.set(p, "OpenXR")
    try:
        from omni.kit.xr.core import XRSettings
        xs = XRSettings.get_singleton()
    except Exception as ex:  # noqa: BLE001
        log(f"XR settings not reachable ({type(ex).__name__}: {ex})")
        settings.set("/persistent/xr/profile/vr/adjustForUserHeight", False)
        return

    def put(key, value):
        try:
            xs.set_setting("profile/persistent/" + key, value)
        except Exception as ex:  # noqa: BLE001
            log(f"XR setting {key} not set ({type(ex).__name__}: {ex})")

    # Start VR re-anchors you to the desktop camera; with adjustForUserHeight it ADDS your height to the camera's (you would fly)
    put("adjustForUserHeight", False)
    if args.xr_quality:
        put("renderQuality", args.xr_quality)
    if args.xr_res:
        put("render/resolutionMultiplier", float(args.xr_res))
    if args.mirror != "off":                       # the desktop window shows what the headset shows
        put("mirror/displayMode", args.mirror)
        put("mirror/aspectRatio", args.mirror_fit)
        if args.clean_view:
            put("tooltips/visible", False)
            put("gui/layers", ["controllers"])
            put("viewport/status/enabled", False)
        if args.desktop_ui != "current":
            put("app/guiMode", args.desktop_ui)
    try:
        log(f"XR render: quality {xs.get_setting('profile/persistent/renderQuality')!r}, resolution multiplier "
            f"{xs.get_setting('profile/persistent/render/resolutionMultiplier')!r}")
    except Exception:  # noqa: BLE001
        pass


def physics_scene(stage):
    """the labs come without a physics scene: one on the session layer"""
    have = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    if have:
        log(f"physics scene of the stage: {have[0].GetPath()}")
        return
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        sc = UsdPhysics.Scene.Define(stage, "/physicsScene")
        sc.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
        sc.CreateGravityMagnitudeAttr(9.81)
        px = PhysxSchema.PhysxSceneAPI.Apply(sc.GetPrim())
        px.CreateTimeStepsPerSecondAttr(60)
        px.CreateEnableGPUDynamicsAttr(False)
        px.CreateBroadphaseTypeAttr("MBP")
        px.CreateSolverTypeAttr("TGS")
    log("physics scene on the session layer: 60 Hz, gravity 9.81 m/s2 down, CPU")


def sleep_all_bodies(stage):
    """right after Play: put every rigid body to sleep; a body wakes when something touches it.  Without this every body of the lab is
    awake for the first steps, which can take 20 s on a laptop."""
    t0 = time.time()
    try:
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools, UsdUtils
        si = get_physx_simulation_interface()
        sid = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
        n = 0
        for p in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
            if not p.HasAPI(UsdPhysics.RigidBodyAPI) or str(p.GetPath()).startswith("/World/VRHand"):      # the hands stay awake
                continue
            k, en = p.GetAttribute("physics:kinematicEnabled"), p.GetAttribute("physics:rigidBodyEnabled")
            if (k and k.Get()) or (en and en.Get() is False):
                continue
            try:
                si.put_to_sleep(sid, PhysicsSchemaTools.sdfPathToInt(p.GetPath()))
                n += 1
            except Exception:  # noqa: BLE001
                pass
        log(f"{n} bodies put to sleep in {time.time() - t0:.1f} s")
    except Exception as e:  # noqa: BLE001
        log(f"bodies not put to sleep ({type(e).__name__}: {e})")


def set_substep_cap():
    # PhysX takes at most (steps per second / minFrameRate) steps per picture
    n = max(1, int(args.max_substeps))
    settings.set_int("/persistent/simulation/minFrameRate", int(math.ceil(60 / n)))
    log(f"at most {n} physics step(s) per picture")


class Runner:
    """called once per picture: frame rate, hands, guide"""

    def __init__(self):
        self.frames = self.f_last = self.steps = self.steps_last = 0
        self.t_last = time.time()
        self.xr_logged = None
        self.hands = self.guide = None
        self.sub = app.get_update_event_stream().create_subscription_to_pop(self.on_update, name="start_vr")
        try:
            from omni.physx import get_physx_interface
            self.step_sub = get_physx_interface().subscribe_physics_step_events(self.on_step)
        except Exception as e:  # noqa: BLE001
            self.step_sub = None
            log(f"physics steps are not counted ({type(e).__name__}: {e})")

    def on_step(self, _dt):
        self.steps += 1

    def on_update(self, _e):
        self.frames += 1
        now = time.time()
        state = self.xr_state()
        if now - self.t_last >= 5.0:
            s = now - self.t_last
            tl = omni.timeline.get_timeline_interface()
            log(f"fps {(self.frames - self.f_last) / s:5.1f}  physics {(self.steps - self.steps_last) / s:5.1f} steps/s  "
                f"simulated time {tl.get_current_time():7.2f} s  playing={tl.is_playing()}  xr={state}")
            self.t_last, self.f_last, self.steps_last = now, self.frames, self.steps
        if state == "display-on" and self.hands is not None:
            self.hands.update()
        if self.guide is not None:
            try:
                self.guide.update()
            except Exception as e:  # noqa: BLE001
                log(f"guide stopped ({type(e).__name__}: {e})")
                self.guide = None

    def xr_state(self):
        if args.no_xr:
            return "off"
        try:
            from omni.kit.xr.core import XRCore
            c = XRCore.get_singleton()
            s = "display-on" if c.is_xr_display_enabled() else ("enabled" if c.is_xr_enabled() else "idle")
        except Exception as e:  # noqa: BLE001
            s = f"n/a ({type(e).__name__})"
        if s != self.xr_logged:
            self.xr_logged = s
            log(f"XR state -> {s}")
        return s


def place_desktop_camera():
    """Start VR casts a ray 2.5 m down from the desktop camera and stands you on what it hits.  The default camera is above the ceiling
    (you would stand on the roof), so the camera goes to the start spot at eye height first."""
    name, x, y, yaw = POSE
    try:
        from omni.kit.viewport.utility import get_active_viewport
        from omni.kit.viewport.utility.camera_state import ViewportCameraState
        vp = get_active_viewport()
        cs = ViewportCameraState(str(vp.camera_path if vp is not None else "/OmniverseKit_Persp"), vp)
        tx, ty = x + 2.0 * math.cos(math.radians(yaw)), y + 2.0 * math.sin(math.radians(yaw))
        cs.set_position_world(Gf.Vec3d(x, y, 1.6), True)
        cs.set_target_world(Gf.Vec3d(tx, ty, 1.6), True)         # level: VR copies the tilt of the camera
        log(f"start spot {name}: ({x:.2f}, {y:.2f}), looking {yaw:.0f} degrees")
    except Exception as e:  # noqa: BLE001
        log(f"could not place the camera ({type(e).__name__}: {e}); use the controller's teleport")


def start_xr_profile():
    try:
        from omni.kit.xr.core import XRCore
        XRCore.request_enable_profile("vr")
        log("asked for VR (if the headset stays dark: Window -> XR -> Start VR)")
    except Exception as e:  # noqa: BLE001
        log(f"could not ask for VR ({type(e).__name__}: {e}); use Window -> XR -> Start VR")


def open_lab(runner):
    t = time.time()
    omni.usd.get_context().open_stage(STAGE)
    while omni.usd.get_context().get_stage_loading_status()[2] > 0:
        simapp.update()
    for _ in range(10):
        simapp.update()
    stage = omni.usd.get_context().get_stage()
    log(f"stage open in {time.time() - t:.1f} s")
    physics_scene(stage)
    n, missing = count(stage)
    log("in the stage: " + json.dumps(n))
    for m in missing[:10]:
        log("MISSING FILE " + m)
    place_desktop_camera()
    settings.set("/persistent/physics/numThreads", args.physics_threads)
    set_substep_cap()
    if not args.hand_test:
        set_realtime()
    sys.path.insert(0, HERE)
    if args.hand == "on" and not args.no_xr:
        try:
            import vr_hand
            runner.hands = vr_hand.XRHands(stage, log=log, offset=args.hand_offset)
        except Exception as e:  # noqa: BLE001
            log(f"no physics hands ({type(e).__name__}: {e})")
    if args.guide:
        try:
            import vr_guide
            runner.guide = vr_guide.Guide(stage, args.guide, HERE, log, hands=runner.hands)
        except Exception as e:  # noqa: BLE001
            log(f"no guide ({type(e).__name__}: {e})")
    return stage


def main():
    runner = Runner()
    if not args.no_xr:
        enable_xr()
    for _ in range(5):
        simapp.update()
    stage = open_lab(runner)
    tl = omni.timeline.get_timeline_interface()
    hand_test = None
    if args.hand_test:
        import vr_hand
        hand_test = vr_hand.HandTest(simapp, stage, log, args.hand_test)
    if args.no_physics:
        log("--no-physics: Play not pressed")
    else:
        t = time.time()
        tl.play()
        for _ in range(3 if hand_test is not None else 1):
            simapp.update()
        log(f"Play pressed, PhysX ready after {time.time() - t:.1f} s (the first time it prepares every collision shape: minutes)")
        sleep_all_bodies(stage)
    if hand_test is not None:
        hand_test.run()
    elif not args.precook:
        if not args.no_xr and not args.no_auto_start:
            start_xr_profile()
        t = time.time()
        while simapp.is_running():
            simapp.update()
            if args.wall_seconds and time.time() - t >= args.wall_seconds:
                break
    log("closing")
    tl.stop()
    simapp.close()


main()
