"""UE5 render server: poses in, colour and depth pictures out (runs INSIDE UnrealEditor -RenderOffscreen; started by ue.sh serve).

Messages: clrb_protocol.py.  The server listens on 127.0.0.1:$CHEMLAB_UE5_PORT only (another machine reaches it through an SSH
tunnel) and serves one client at a time (broker.py lets many clients share it).
  SETUP  {proto, bodies: [name], cams: [name], cameras: {name: {K, width, height}}, depth: bool, ...}   no reply
  POSES  header step = request id; meta {cam_poses: {name: T_world2c 4x4 (OpenCV camera: x right, y down, z forward)}, ...};
         body float32 [1, B, 7] = x y z qx qy qz qw per SETUP body, the simulator's world frame (right-handed, Z up, metres)
  IMAGES reply, same step: meta {step, cams, format: "raw", depth_format: "raw16" | null, sizes, render_ms, unknown_bodies, ...};
         body = rgb blobs (H*W*3 uint8) in cams order, then depth blobs (H*W uint16 LE, millimetres, 0 = no depth)
  CTRL   {"cmd": "bye"} closes the connection; {"cmd": "info"} -> CTRL reply with scene / bodies / conversion self-test
ALL coordinate conversion happens here (the client sends the simulator's own poses):
  position  p_ue [cm] = 100 * (x, -y, z)          (UE's USD importer convention for a Z-up stage: Y mirrored)
  rotation  R_ue = S R S, S = diag(1, -1, 1), then UE Rotator from the axes (FMatrix::Rotator)
  camera    UE camera X (forward) = S z_cv, Y (right) = S x_cv, Z (up) = -S y_cv; horizontal FOV = 2 atan(W / 2 fx); fx must equal fy
            and the principal point must be the image centre (checked; else the request is refused)
Bodies: packet name -> collapsed component "<prim>_<k>" of the imported scene (bodies.json); a body not in the request keeps its pose.
  Static groups: "static/<group>" (bodies.json static_groups)
  addresses a world-baked static group; its rest transform is the identity, so the pose sent is the rigid motion applied to the group
  (identity = where the scene put it).  Made movable on its first request.
Depth: SceneCapture SCS_SCENE_DEPTH (view-space z, cm) -> mm.  Translucent materials (all glassware) do not write scene depth: their
pixels carry the depth of what is behind the glass.  No geometry (sky) -> 0.
"""
from __future__ import annotations

import json
import math
import os
import re
import select
import socket
import struct
import sys
import time
import traceback

import unreal

SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(SRC))
import clrb_protocol as P  # noqa: E402

NAME = os.environ["CHEMLAB_UE5_SCENE"]
PORT = int(os.environ.get("CHEMLAB_UE5_PORT", "18990"))
EV = float(os.environ.get("CHEMLAB_UE5_EV", "0"))
HOME = os.environ.get("CHEMLAB_UE5_HOME") or os.path.join(os.path.dirname(SRC), "work")
SCN = f"{HOME}/scenes/{NAME}"
LEVEL = f"/Game/ChemLab/{NAME}/Level"
SHM = "/dev/shm/chemlab_render_%d" % os.getpid()
LOG = open(f"{HOME}/logs/serve_{NAME}.jsonl", "a", buffering=1)
NEAR_CM = 1.0
LIB = unreal.ChemCaptureLibrary
# The process grows by about 5 MB a picture request: restart it now and then (about every 3,000 requests), or try
#   CHEMLAB_UE5_SET_FOV=changed   set a camera's field of view only when it changes (default: on every request)
#   CHEMLAB_UE5_GC_EVERY=N        Unreal's garbage collection every N requests (default 0 = never)
SET_FOV = os.environ.get("CHEMLAB_UE5_SET_FOV", "always")
GC_EVERY = int(os.environ.get("CHEMLAB_UE5_GC_EVERY", "0") or 0)


def rss_mb():
    try:
        with open("/proc/self/status") as f:
            for ln in f:
                if ln.startswith("VmRSS:"):
                    return int(ln.split()[1]) // 1024
    except OSError:
        return None


def log(msg, **kv):
    unreal.log(f"[chemlab serve] {msg}")
    LOG.write(json.dumps(dict(kv, t=time.strftime("%H:%M:%S"), msg=msg)) + "\n")


# ------------------------------------------------------------------------------------------------ conversion (pure python)
def qmat(x, y, z, w):
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]


def col(R, j):
    return [R[0][j], R[1][j], R[2][j]]


def mirror(v):
    return [v[0], -v[1], v[2]]


def rotator_from_axes(X, Y, Z):
    """UE FMatrix::Rotator() for a rotation whose local X / Y / Z axes map to X, Y, Z (UE world coordinates)."""
    pitch = math.degrees(math.atan2(X[2], math.hypot(X[0], X[1])))
    yaw = math.degrees(math.atan2(X[1], X[0]))
    sy, cy = math.sin(math.radians(yaw)), math.cos(math.radians(yaw))
    SY = [-sy, cy, 0.0]                         # the Y axis of Rotator(pitch, yaw, 0)
    roll = math.degrees(math.atan2(sum(a * b for a, b in zip(Z, SY)), sum(a * b for a, b in zip(Y, SY))))
    return pitch, yaw, roll


def body_ue(pose):
    """Pose [x y z qx qy qz qw] (m) -> (UE location cm, (pitch, yaw, roll) deg)."""
    R = qmat(*pose[3:7])
    X, Y, Z = (mirror(col(R, j)) for j in range(3))      # S R S: columns of R mirrored, and the Y column negated
    Y = [-c for c in Y]
    return [100.0 * pose[0], -100.0 * pose[1], 100.0 * pose[2]], rotator_from_axes(X, Y, Z)


def camera_ue(T_world2c):
    """OpenCV world->camera 4x4 (simulator world) -> (UE location cm, (pitch, yaw, roll))."""
    R = [r[:3] for r in T_world2c[:3]]
    t = [r[3] for r in T_world2c[:3]]
    Rt = [[R[j][i] for j in range(3)] for i in range(3)]                  # camera -> world rotation (columns = camera axes)
    c = [-sum(Rt[i][j] * t[j] for j in range(3)) for i in range(3)]      # camera centre in the world
    xc, yc, zc = col(Rt, 0), col(Rt, 1), col(Rt, 2)
    fwd, right, up = mirror(zc), mirror(xc), [-v for v in mirror(yc)]
    return [100.0 * c[0], -100.0 * c[1], 100.0 * c[2]], rotator_from_axes(fwd, right, up)


def rot_angle_deg(a, b):
    """angle between two UE rotators (via their axes)."""
    def axes(r):
        p, y, ro = (math.radians(v) for v in r)
        cp, sp, cy, sy, cr, sr = math.cos(p), math.sin(p), math.cos(y), math.sin(y), math.cos(ro), math.sin(ro)
        return [[cp * cy, cp * sy, sp], [sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, -sr * cp],
                [-(cr * sp * cy + sr * sy), cy * sr - cr * sp * sy, cr * cp]]
    A, B = axes(a), axes(b)
    tr = sum(A[i][k] * B[i][k] for i in range(3) for k in range(3))
    return math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1) / 2))))


# ------------------------------------------------------------------------------------------------ scene
def world():
    return unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()


# Lighting (CHEMLAB_UE5_LIGHT=isaac, the default; "import" = the lights as the importer makes them).
# UE's USD importer turns a dome light without a texture into a sky light that captures a black world (it adds nothing) and gives the
# lamps a 10 m reach (lamps in Isaac Sim have no end).  Here: the sky light gets a uniform white cubemap with the dome's intensity x
# CHEMLAB_UE5_SKY_SCALE and a black lower half (the floor); the lamps keep their brightness and reach 60 m.  No Lumen in one-shot
# captures: screen-space ambient occlusion stands in for it.
LIGHT_MODE = os.environ.get("CHEMLAB_UE5_LIGHT", "isaac")
SKY_SCALE = float(os.environ.get("CHEMLAB_UE5_SKY_SCALE", "4.8"))   # matched to Isaac Sim on a bench top under a lamp
LAMP_SCALE = float(os.environ.get("CHEMLAB_UE5_LAMP_SCALE", "1.0"))
LAMP_ATT_CM = 6000.0
SKY_CUBE = "/Game/ChemLab/Common/T_SkyUniform"


def _hdr_uniform(path, w=64, h=32):
    """A Radiance .hdr long-lat image of value 1.0 everywhere (flat RGBE scanlines)."""
    with open(path, "wb") as f:
        f.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y %d +X %d\n" % (h, w))
        f.write(bytes([128, 128, 128, 129]) * (w * h))


def uniform_cube():
    if unreal.EditorAssetLibrary.does_asset_exist(SKY_CUBE):
        return unreal.load_asset(SKY_CUBE)
    p = f"{HOME}/run/T_SkyUniform.hdr"
    _hdr_uniform(p)
    t = unreal.AssetImportTask()
    t.set_editor_property("filename", p)
    t.set_editor_property("destination_path", SKY_CUBE.rsplit("/", 1)[0])
    t.set_editor_property("destination_name", SKY_CUBE.rsplit("/", 1)[1])
    t.set_editor_property("automated", True)
    t.set_editor_property("replace_existing", True)
    t.set_editor_property("save", True)
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([t])
    return unreal.load_asset(SKY_CUBE)


def ensure_material_shaders():
    """Recompile the base materials the level uses (CHEMLAB_UE5_RECOMPILE=1, default) and wait for the shader compiler."""
    if os.environ.get("CHEMLAB_UE5_RECOMPILE", "1") != "1":
        return {"recompiled": []}
    t0 = time.time()
    bases = {}
    for a in unreal.get_editor_subsystem(unreal.EditorActorSubsystem).get_all_level_actors():
        for c in a.get_components_by_class(unreal.MeshComponent):
            for mt in c.get_materials():
                if mt is None:
                    continue
                b = mt.get_base_material()
                if b is not None:
                    bases[b.get_path_name()] = b
    for b in bases.values():
        unreal.MaterialEditingLibrary.recompile_material(b)
    LIB.wait_for_assets(600.0)
    rep = {"recompiled": sorted(bases), "s": round(time.time() - t0, 1), "jobs_left": LIB.shader_jobs_remaining()}
    log("material shaders", **rep)
    return rep


LIGHTS = {"sky": [], "lamps": []}          # (component, actor label, importer intensity)


def setup_lighting():
    if LIGHT_MODE == "isaac":
        for a in unreal.get_editor_subsystem(unreal.EditorActorSubsystem).get_all_level_actors():
            for c in a.get_components_by_class(unreal.LightComponentBase):
                if isinstance(c, unreal.SkyLightComponent):
                    cube = uniform_cube()
                    c.set_mobility(unreal.ComponentMobility.MOVABLE)
                    c.set_editor_property("source_type", unreal.SkyLightSourceType.SLS_SPECIFIED_CUBEMAP)
                    c.set_cubemap(cube)
                    c.set_editor_property("lower_hemisphere_is_black", True)
                    LIGHTS["sky"].append((c, a.get_actor_label(), float(c.get_editor_property("intensity"))))
                elif isinstance(c, unreal.PointLightComponent):
                    c.set_mobility(unreal.ComponentMobility.MOVABLE)
                    c.set_editor_property("attenuation_radius", LAMP_ATT_CM)
                    LIGHTS["lamps"].append((c, a.get_actor_label(), float(c.get_editor_property("intensity"))))
    return apply_light_scales(SKY_SCALE, LAMP_SCALE)


def apply_light_scales(sky_scale, lamp_scale):
    """Intensities = importer value (= the USD value) x scale; the sky cubemap is re-convolved at once (no engine tick here)."""
    global SKY_SCALE, LAMP_SCALE
    SKY_SCALE, LAMP_SCALE = float(sky_scale), float(lamp_scale)
    rep = {"mode": LIGHT_MODE, "ev": EV, "sky_scale": SKY_SCALE, "lamp_scale": LAMP_SCALE, "lamps": [], "sky": []}
    for c, lab, i0 in LIGHTS["sky"]:
        c.set_intensity(i0 * SKY_SCALE)
        c.recapture_sky()
        rep["sky"].append({"actor": lab, "usd_intensity": i0, "intensity": i0 * SKY_SCALE, "cubemap": SKY_CUBE})
    for c, lab, i0 in LIGHTS["lamps"]:
        c.set_intensity(i0 * LAMP_SCALE)
        L = c.get_world_location()
        rep["lamps"].append({"actor": lab, "xyz_cm": [round(L.x), round(L.y), round(L.z)], "intensity": i0 * LAMP_SCALE,
                             "units": str(c.get_editor_property("intensity_units")).split(".")[-1].rstrip(">").split(":")[0],
                             "attenuation_cm": LAMP_ATT_CM})
    if LIGHTS["sky"]:
        LIB.update_sky_captures(world())
    log("lighting", **rep)
    return rep


class Scene:
    def __init__(self):
        t0 = time.time()
        unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).load_level(LEVEL)
        try:                       # the editor must not idle-throttle when it has no focus (offscreen it never has)
            perf = unreal.get_default_object(getattr(unreal, "EditorPerformanceSettings"))
            perf.set_editor_property("throttle_cpu_when_not_foreground", False)
        except Exception as e:  # noqa: BLE001
            log(f"no EditorPerformanceSettings in python ({type(e).__name__}); not needed: the serve loop blocks the game thread")
        self.info = json.load(open(f"{SCN}/bodies.json"))
        self.export = json.load(open(f"{SCN}/export.json"))
        comps = {}
        for a in unreal.get_editor_subsystem(unreal.EditorActorSubsystem).get_all_level_actors():
            for c in a.get_components_by_class(unreal.SceneComponent):
                nm = re.sub(r"_\d+$", "", c.get_name())
                if nm.startswith(("rb_", "st_")):
                    comps.setdefault(nm, c)
        self.comp = {}
        for n, v in self.info["bodies"].items():
            c = comps.get(v["prim"])
            if c is not None:
                c.set_mobility(unreal.ComponentMobility.MOVABLE)
                self.comp[n] = c
        self.missing = sorted(set(self.info["bodies"]) - set(self.comp))
        self.static = {}                                    # "static/<group>" -> component (world-baked, rest = identity)
        for grp, v in (self.info.get("static_groups") or {}).items():
            c = comps.get(v["prim"])
            if c is not None:
                self.static["static/" + grp] = c
        self.static_moved = set()
        self.selftest = self._selftest()
        self.caps = {}
        self.lighting = setup_lighting()
        self.shaders = ensure_material_shaders()
        LIB.wait_for_assets(120.0)
        LIB.update_sky_captures(world())
        log(f"scene {NAME} loaded in {time.time() - t0:.0f} s: {len(self.comp)} bodies addressable, missing {self.missing}, "
            f"{len(self.static)} static groups addressable",
            selftest=self.selftest)

    def _selftest(self):
        """The importer placed every body at its export-time pose with ITS OWN conversion; ours must give the same transform."""
        dp, dr, worst = 0.0, 0.0, None
        for b in self.export["pose_packet"]["bodies"]:
            c = self.comp.get(b["name"])
            if c is None:
                continue
            loc, (p, y, r) = body_ue(b["pose"])
            L, Rr = c.get_world_location(), c.get_world_rotation()
            e = math.dist(loc, [L.x, L.y, L.z])
            a = rot_angle_deg((p, y, r), (Rr.pitch, Rr.yaw, Rr.roll))
            if e > dp or a > dr:
                worst = b["name"]
            dp, dr = max(dp, e), max(dr, a)
        return {"bodies": len(self.comp), "max_pos_err_cm": round(dp, 4), "max_rot_err_deg": round(dr, 4), "worst": worst}

    def debug_material(self, match, color=None):
        rep = {"components": []}
        base = unreal.load_asset("/Engine/BasicShapes/BasicShapeMaterial") if color else None
        for a in unreal.get_editor_subsystem(unreal.EditorActorSubsystem).get_all_level_actors():
            for c in a.get_components_by_class(unreal.StaticMeshComponent):
                if match not in c.get_name():
                    continue
                mats = []
                for i, mt in enumerate(c.get_materials()):
                    d = {"name": mt.get_path_name() if mt else None}
                    try:
                        bm = mt.get_base_material() if mt else None
                        d["base"] = bm.get_path_name() if bm else None
                    except Exception as e:  # noqa: BLE001
                        d["base"] = repr(e)
                    mats.append(d)
                    if base is not None:
                        mi = c.create_dynamic_material_instance(i, base)
                        mi.set_vector_parameter_value("Color", unreal.LinearColor(*color, 1.0))
                rep["components"].append({"comp": c.get_name(), "cls": c.get_class().get_name(), "mats": mats[:6]})
        return rep

    def set_bodies(self, names, poses):
        unknown = []
        for n, pose in zip(names, poses):
            c = self.comp.get(n)
            if c is None and n in self.static:
                c = self.static[n]
                if n not in self.static_moved:
                    c.set_mobility(unreal.ComponentMobility.MOVABLE)
                    self.static_moved.add(n)
            if c is None:
                unknown.append(n)
                continue
            loc, (p, y, r) = body_ue(pose)
            c.set_world_location_and_rotation(unreal.Vector(*loc), unreal.Rotator(roll=r, pitch=p, yaw=y), False, True)
        return unknown

    def capture(self, cam, w, h, depth):
        key = (cam, w, h, depth)
        if key in self.caps:
            return self.caps[key]
        act = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
        pair = []
        for kind in ("color", "depth") if depth else ("color",):
            a = act.spawn_actor_from_class(unreal.SceneCapture2D, unreal.Vector(0, 0, 200), unreal.Rotator(0, 0, 0))
            a.set_actor_label(f"chemlab_cap_{cam}_{kind}")
            c = a.capture_component2d
            fmt = unreal.TextureRenderTargetFormat.RTF_RGBA8 if kind == "color" else unreal.TextureRenderTargetFormat.RTF_RGBA32F
            rt = unreal.RenderingLibrary.create_render_target2d(world(), w, h, fmt)
            c.set_editor_property("texture_target", rt)
            c.set_editor_property("capture_every_frame", False)
            c.set_editor_property("capture_on_movement", False)
            c.set_editor_property("always_persist_rendering_state", True)
            c.set_editor_property("capture_source", unreal.SceneCaptureSource.SCS_FINAL_COLOR_LDR if kind == "color"
                                  else unreal.SceneCaptureSource.SCS_SCENE_DEPTH)
            c.set_editor_property("override_custom_near_clipping_plane", True)
            c.set_editor_property("custom_near_clipping_plane", NEAR_CM)
            flags = []
            for f, on in (("TemporalAA", False), ("MotionBlur", False), ("Fog", False)):
                s = unreal.EngineShowFlagsSetting()
                s.set_editor_property("show_flag_name", f)
                s.set_editor_property("enabled", on)
                flags.append(s)
            c.set_editor_property("show_flag_settings", flags)
            pps = c.get_editor_property("post_process_settings")
            for k, v in [("auto_exposure_method", unreal.AutoExposureMethod.AEM_MANUAL),
                         ("auto_exposure_apply_physical_camera_exposure", False), ("auto_exposure_bias", EV),
                         ("dynamic_global_illumination_method", unreal.DynamicGlobalIlluminationMethod.NONE),
                         ("reflection_method", unreal.ReflectionMethod.SCREEN_SPACE),
                         ("motion_blur_amount", 0.0), ("vignette_intensity", 0.0), ("bloom_intensity", 0.0)]:
                try:
                    pps.set_editor_property("override_" + k, True)
                    pps.set_editor_property(k, v)
                except Exception as e:  # noqa: BLE001
                    log(f"pp {k}: {e}")
            c.set_editor_property("post_process_settings", pps)
            c.set_editor_property("post_process_blend_weight", 1.0)
            pair.append((a, c))
        self.caps[key] = pair
        return pair


# ------------------------------------------------------------------------------------------------ server
class Server:
    def __init__(self, scene):
        self.scene = scene
        self.ls = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.ls.bind(("127.0.0.1", PORT))           # loopback only
        self.ls.listen(1)
        self.ls.setblocking(False)
        self.conn = self.rx = None
        self.setup = None
        self.n = 0
        self.fov = {}
        self.quit = False
        os.makedirs(SHM, exist_ok=True)
        log(f"listening on 127.0.0.1:{PORT}")

    def serve_forever(self):
        """Blocking loop on the game thread (with -RenderOffscreen the editor exits once the startup script returns, so the
        script never returns).  No engine tick is needed: CaptureScene pushes the moved components' render state itself
        (SendAllEndOfFrameUpdates) and the read-back flushes the render thread.  Stop: touch $CHEMLAB_UE5_HOME/run/stop (checked every
        second) or CTRL {"cmd": "shutdown"}."""
        stop = f"{HOME}/run/stop"
        while True:
            if os.path.exists(stop):
                os.remove(stop)
                log("stop file seen: shutting down")
                return
            try:
                if self.conn is None:
                    r, _w, _x = select.select([self.ls], [], [], 1.0)
                    if not r:
                        continue
                    c, addr = self.ls.accept()
                    c.setblocking(True)
                    c.settimeout(60.0)
                    P.tune_socket(c)
                    self.conn, self.rx, self.setup = c, P.Receiver(c), None
                    log(f"client connected {addr}")
                r, _w, _x = select.select([self.conn], [], [], 1.0)
                if not r:
                    continue
                if not self.handle(self.rx.recv()):
                    if self.quit:
                        return
            except (ConnectionError, OSError, ValueError) as e:
                log(f"client dropped: {type(e).__name__}: {e}")
                self.drop()
            except Exception:  # noqa: BLE001
                log("handler error: " + traceback.format_exc()[-1500:])
                self.drop()

    def drop(self):
        if self.conn is not None:
            try:
                self.conn.close()
            except OSError:
                pass
        self.conn = self.rx = self.setup = None

    def handle(self, m):
        global EV
        if m.type == P.SETUP:
            self.setup = m.meta
            log("setup", bodies=len(m.meta.get("bodies", [])), cams=m.meta.get("cams"), depth=m.meta.get("depth"))
            return True
        if m.type == P.CTRL:
            if m.meta.get("cmd") == "info":
                P.send_msg(self.conn, P.CTRL, m.step, {"cmd": "info", "scene": NAME, "level": LEVEL, "ev": EV,
                                                       "bodies": sorted(self.scene.comp), "missing": self.scene.missing,
                                                       "selftest": self.scene.selftest, "port": PORT,
                                                       "lighting": self.scene.lighting})
                return True
            if m.meta.get("cmd") == "light":           # calibration: {"cmd": "light", "ev": .., "sky_scale": .., "lamp_scale": ..}
                if m.meta.get("ev") is not None:
                    EV = float(m.meta["ev"])
                    for pair in self.scene.caps.values():
                        for _a, c in pair:
                            pps = c.get_editor_property("post_process_settings")
                            pps.set_editor_property("auto_exposure_bias", EV)
                            c.set_editor_property("post_process_settings", pps)
                self.scene.lighting = apply_light_scales(m.meta.get("sky_scale", SKY_SCALE), m.meta.get("lamp_scale", LAMP_SCALE))
                P.send_msg(self.conn, P.CTRL, m.step, {"cmd": "light", "lighting": self.scene.lighting})
                return True
            if m.meta.get("cmd") == "debug_material" and os.environ.get("CHEMLAB_UE5_DEBUG") == "1":
                # diagnosis only (off unless the server was started with CHEMLAB_UE5_DEBUG=1): report the materials of the components whose
                # name contains meta["match"]; with meta["color"], give them a dynamic instance of /Engine/BasicShapes/BasicShapeMaterial
                P.send_msg(self.conn, P.CTRL, m.step, dict(self.scene.debug_material(m.meta.get("match", ""), m.meta.get("color")),
                                                           cmd="debug_material"))
                return True
            if m.meta.get("cmd") == "shutdown":
                self.quit = True
            self.drop()
            return False
        if m.type == P.POSES:
            self.render(m)
            return True
        log(f"unexpected message type {m.type}")
        return True

    def refuse(self, step, why):
        P.send_msg(self.conn, P.CTRL, step, {"cmd": "error", "error": why})
        log("refused: " + why)

    def render(self, m):
        t0 = time.perf_counter()
        s = self.setup
        if s is None:
            return self.refuse(m.step, "POSES before SETUP")
        names, cams = list(s["bodies"]), list(s["cams"])
        nb = int(m.meta.get("n_bodies", len(names)))
        if nb != len(names) or m.meta.get("dtype", "float32") != "float32" or len(m.body) != 4 * 7 * nb:
            return self.refuse(m.step, f"pose body has {len(m.body)} bytes for {len(names)} bodies (float32 [1, B, 7] expected)")
        vals = struct.unpack("<%df" % (7 * nb), bytes(m.body))
        poses = [vals[7 * i:7 * i + 7] for i in range(nb)]
        unknown = self.scene.set_bodies(names, poses)
        color, depth, geo = [], [], []
        want_depth = bool(s.get("depth", True))
        for cam in cams:
            g = s["cameras"][cam]
            K, w, h = g["K"], int(g["width"]), int(g["height"])
            if abs(K[0][0] - K[1][1]) > 1e-3 * K[0][0] or abs(K[0][2] - w / 2.0) > 0.51 or abs(K[1][2] - h / 2.0) > 0.51:
                return self.refuse(m.step, f"camera {cam}: K {K} is not square-pixel / centred (UE SceneCapture needs both)")
            T = m.meta.get("cam_poses", {}).get(cam)
            if T is None:
                return self.refuse(m.step, f"no pose for camera {cam}")
            loc, (p, y, r) = camera_ue(T)
            fov = math.degrees(2.0 * math.atan(w / (2.0 * K[0][0])))
            pair = self.scene.capture(cam, w, h, want_depth)
            for a, c in pair:
                a.set_actor_location_and_rotation(unreal.Vector(*loc), unreal.Rotator(roll=r, pitch=p, yaw=y), False, True)
                if SET_FOV == "always" or self.fov.get(c.get_name()) != fov:
                    c.set_editor_property("fov_angle", fov)
                    self.fov[c.get_name()] = fov
            color.append(pair[0][1])
            depth.append(pair[1][1] if want_depth else None)
            geo.append((w, h))
        t1 = time.perf_counter()
        prefix = f"{SHM}/f"
        res = LIB.capture_rgbd(color, [d for d in depth if d is not None], prefix, 10.0, 65535.0)
        # A capture can request material shaders that are not compiled yet; until they are picked up (normally by the engine tick,
        # which this loop never runs) those things draw with the default grey chequer material.  Finish the compilation and capture again until no job is left.
        n_wait = 0
        while LIB.shader_jobs_remaining() > 0 and n_wait < 5 and str(res).startswith("ok"):
            jobs = LIB.shader_jobs_remaining()
            tw = time.perf_counter()
            LIB.wait_for_assets(30.0)
            n_wait += 1
            log("shader jobs pending: compiled before capturing again", jobs=jobs, wait_s=round(time.perf_counter() - tw, 1))
            res = LIB.capture_rgbd(color, [d for d in depth if d is not None], prefix, 10.0, 65535.0)
        if not str(res).startswith("ok"):
            return self.refuse(m.step, f"capture failed: {res}")
        t2 = time.perf_counter()
        blobs = [open(f"{prefix}_{i}.rgb", "rb").read() for i in range(len(cams))]
        if want_depth:
            blobs += [open(f"{prefix}_{i}.d16", "rb").read() for i in range(len(cams))]
        for i, (w, h) in enumerate(geo):
            if len(blobs[i]) != w * h * 3:
                return self.refuse(m.step, f"camera {cams[i]}: {len(blobs[i])} rgb bytes, expected {w * h * 3}")
        meta = {"step": m.step, "env_lo": 0, "env_hi": 1, "cams": cams, "format": "raw", "depth_format": "raw16" if want_depth else None,
                "sizes": [len(b) for b in blobs], "render_ms": round((t2 - t1) * 1e3, 2), "pose_ms": round((t1 - t0) * 1e3, 2),
                "capture": str(res), "unknown_bodies": unknown[:20], "n_unknown_bodies": len(unknown), "scene": NAME, "ev": EV, "light": LIGHT_MODE,
                "depth_note": "scene depth (view z) mm; translucent glass writes no depth (value = surface behind); 0 = none"}
        meta["rss_mb"] = rss_mb()
        P.send_msg(self.conn, P.IMAGES, m.step, meta, b"".join(blobs))
        self.n += 1
        if GC_EVERY and self.n % GC_EVERY == 0:
            tg = time.perf_counter()
            unreal.SystemLibrary.collect_garbage()
            log("collect_garbage", n=self.n, s=round(time.perf_counter() - tg, 3), rss_mb=rss_mb())
        log("render", step=m.step, n=self.n, pose_ms=meta["pose_ms"], render_ms=meta["render_ms"], capture=str(res), rss_mb=meta["rss_mb"],
            total_ms=round((time.perf_counter() - t0) * 1e3, 2), unknown=len(unknown))


try:
    SCENE = Scene()
    SERVER = Server(SCENE)
    SERVER.serve_forever()
except Exception:  # noqa: BLE001
    log("server failed: " + traceback.format_exc()[-3000:])
finally:
    try:
        import shutil
        shutil.rmtree(SHM, ignore_errors=True)
    finally:
        unreal.SystemLibrary.quit_editor()
