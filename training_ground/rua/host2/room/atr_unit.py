"""the infrared spectrometer's sample goes onto its ATR crystal by hand.  HOST2_ATR_SAMPLE=1; default 0 = the lab, its verbs and texts as they were.

What was wrong (acetanilide, lab 1, the infrared step; the table of acts no person does).  "Place watch_glass_1 at jasco_ftir4700:atr" set the whole 60 mm watch glass on the floor of the
sample compartment, where the light beam runs; the lab then took "a few mg" out of it by itself.  A person never does that.  JASCO FT/IR-4700 quick guide (UC Irvine; saved on this machine,
references/manuals/jasco_ftir4700, "Sample setup on the ATR module"): a small portion of the solid on a micro spatula goes onto the crystal, without scratching it; then the press is
screwed down on it.  And the crystal was not in the room at all: the lab's own model of the spectrometer has an ATR unit (accessory_atr: base, plate, crystal, press arm), the copy in the room lacks it.

What is changed, only for the task(s) in TASKS:
  1. The spectrometer's own ATR unit stands in its sample compartment, between the two rails of its slot, with the sizes of the lab's own model (UNIT below; that model says of itself that it is a general
     sketch, not a certain product's drawing).  Its press arm stands swung aside, off the crystal, as for loading; it is fixed (the model has no joint there).
  2. The watch glass is set down beside the compartment: on the flat top of the housing left of the lid (114 mm wide, z 1.1755 m by a ray from above; the glass is 60 mm).  The bench beside the
     spectrometer has 146 mm to the gas chromatograph and 50 mm to the NMR.  Same place name, same command.
  3. The tool rack of the analysis bench (it stood 2.8 m away and served nothing in this task) stands on the bench in the 146 mm to the left of the spectrometer, turned by a quarter, so that a spatula
     is where it is needed.
  4. The command "load the sample" (text only until now) has a hand step: a little of the solid from the watch glass onto the crystal, with the micro spatula, judged by the lab's own rule for a spoonful
     (the spoon in the solid, then over the crystal: within its radius + 2 mm, at most 8 mm above it), the spatula back in its stand.  The background is measured before it, as the task's own order of
     commands has it: now over an empty crystal.
Not changed: no command and no order of the task, no amount (the lab books none for this sample; the step says "a little"), no judge, no tolerance.
Not there: the press is not turned down, the crystal is not wiped (the task has no command for either); the powder on the crystal is not drawn.
"""
from __future__ import annotations

import copy
import math
import os

ENV = "HOST2_ATR_SAMPLE"
TASKS = ("l6_lab1_acetanilide_campaign",)
IID, PLACE, SLOT, CID = "jasco_ftir4700", "jasco_ftir4700:atr", "atr_crystal", "ftir4700_atr_crystal"
PART = "instrument_part." + CID
ROOT = "/World/ATR_unit_of_jasco_ftir4700"                              # what a contact is called by
RACK = {"zone": "analysis:rack", "at": [0.7195, 4.943, 90.0]}         # on the bench beside the spectrometer: its foot 148 x 108 mm, 19 mm of air on both sides, its front at the bench's edge
GLASS = (0.245, 0.173)                                                # where the watch glass's middle stands: (toward the robot, to its left) from the instrument's middle
SHOULDER_Z = 0.2755                                                   # top of the housing beside the lid over the instrument's foot (ray from above, 72 points: all the same)
# the unit in the instrument's own frame (metres; x across, -y the front, z up): the lab's model of it, asset basic40_batch02/t3_analytical/jasco_ftir4700, meshes/accessory_atr.obj
BOXES = {"base": ((-0.0625, -0.1855, 0.116), (0.0625, -0.0445, 0.152)), "plate": ((-0.0355, -0.148, 0.1515), (0.0355, -0.082, 0.1565)),
         "post": ((0.0335, -0.091, 0.139), (0.0505, -0.069, 0.239)), "arm": ((0.0300, -0.0885, 0.2265), (0.0540, -0.0215, 0.2395))}
ROUNDS = {"crystal": ((0.0, -0.115), 0.010, 0.156, 0.160), "press": ((0.028, -0.038), 0.008, 0.1995, 0.2345), "press_knob": ((0.028, -0.038), 0.014, 0.237, 0.247)}
# arm, press, press_knob: turned a quarter about the post (0.042, -0.080), away from the crystal, as a person has them while the sample goes on.  JASCO's procedure for its ATR PRO ONE (saved with the other
# manuals, quick_guide__ftir4600_atr_procedure_ja): "raise the press by its handle and move the arm sideways".  Over the crystal (as the asset draws them) the knob stops the fingers: 15 N, 12-25 02:55.
COLOUR = {"crystal": (0.55, 0.60, 0.66), "press_knob": (0.12, 0.12, 0.13), "base": (0.20, 0.21, 0.23)}
GREY, FRICTION = (0.72, 0.74, 0.76), (0.30, 0.25)                     # steel against steel, an estimate (as room/syringe_stand.py)
STATE = {"glass": None, "unit": None}


def on(value=None) -> bool:
    """value: the simulator's word (/rua/health "atr_sample"), None: this process's own setting."""
    return str(os.environ.get(ENV, "0") if value is None else value) == "1"


# ------------------------------------------------------------------------------------------------------------ the verb list (driver and compiler)
def step_after(world, iid, call, value=None) -> dict | None:
    """The plan of the hand step of the command "load the sample" of the spectrometer when a container stands at its place, else None.  world: the text world."""
    if not on(value) or iid != IID or str((call or {}).get("capability")) != "sample.load" or world is None:
        return None
    if str(getattr(world, "task_id", None) or os.environ.get("HOST2_LAB_TASK") or TASKS[0]) not in TASKS:
        return None
    for cid, c in (getattr(world, "containers", None) or {}).items():
        loc = getattr(c, "location", None) or {}
        if loc.get("instrument") == IID and loc.get("slot") == "atr":
            return {"verb": "scrape", "source": cid, "target": CID, "target_at": {"instrument": IID, "slot": SLOT}, "portion": "a little", "fraction": 0.001}
    return None


def sentence(plan) -> str | None:
    """rua/skills/scrape/instruction.py: the one sentence of that step (it goes by the plan itself)."""
    p = plan or {}
    return f"Scrape a little of the solid from {p['source']} onto the ATR crystal of {IID} ({CID})." if p.get("target") == CID and p.get("source") else None


# ------------------------------------------------------------------------------------------------------------ the room
def wanted(inv) -> bool:
    return on() and str((inv or {}).get("task") or "") in TASKS and any(str(u[1]) == PLACE for u in (inv or {}).get("uses") or [])


def inventory(inv):
    """room/port.py inventory(): the analysis bench's tool rack stands beside the spectrometer."""
    if not wanted(inv):
        return inv
    inv = copy.deepcopy(inv)
    inv.setdefault("tools", {})[IID] = RACK["zone"]
    inv.setdefault("arrange", {})[IID] = {"shift": 0.0, "at": {"tools " + RACK["zone"].split(":")[0]: list(RACK["at"])}}
    return inv


def frame(inner) -> tuple:
    """(origin, yaw) of the spectrometer where it stands now."""
    p, q = inner.pose(IID)
    x, y, z, w = (float(c) for c in q)
    return tuple(float(c) for c in p), math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def world_of(o, yaw, p) -> tuple:
    c, s = math.cos(yaw), math.sin(yaw)
    return (o[0] + c * p[0] - s * p[1], o[1] + s * p[0] + c * p[1], o[2] + p[2])


def bodies(o, yaw) -> list:
    """[(name, kind, middle, size, yaw)] in the room; kind 'box' (x, y, z) or 'round' (radius, height).  Pure."""
    out = [(n, "box", world_of(o, yaw, [(a + b) / 2.0 for a, b in zip(lo, hi)]), tuple(b - a for a, b in zip(lo, hi)), yaw) for n, (lo, hi) in BOXES.items()]
    return out + [(n, "round", world_of(o, yaw, (xy[0], xy[1], (z0 + z1) / 2.0)), (r, z1 - z0), yaw) for n, (xy, r, z0, z1) in ROUNDS.items()]


def author(stage, bs) -> int:
    """The unit's bodies, drawn and solid (static).  A round one: drawn as a cylinder, solid as two boxes an eighth of a turn apart (eight-sided about its circle).  An earlier open is replaced."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    if stage.GetPrimAtPath(ROOT).IsValid():
        stage.RemovePrim(ROOT)
    UsdGeom.Xform.Define(stage, Sdf.Path(ROOT))
    m = UsdShade.Material.Define(stage, f"{ROOT}/steel")
    pm = UsdPhysics.MaterialAPI.Apply(m.GetPrim())
    pm.CreateStaticFrictionAttr(FRICTION[0])
    pm.CreateDynamicFrictionAttr(FRICTION[1])
    pm.CreateRestitutionAttr(0.0)
    n_ = 0

    def solid(path, c, size, deg, draw):
        nonlocal n_
        b = UsdGeom.Cube.Define(stage, path)
        b.CreateSizeAttr(1.0)
        b.AddTranslateOp().Set(Gf.Vec3d(*c))
        b.AddRotateZOp().Set(deg)
        b.AddScaleOp().Set(Gf.Vec3f(*size))
        if draw is None:
            b.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        else:
            b.CreateDisplayColorAttr([Gf.Vec3f(*draw)])
        UsdPhysics.CollisionAPI.Apply(b.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(b.GetPrim()).Bind(m, UsdShade.Tokens.weakerThanDescendants, "physics")
        n_ += 1
    for name, kind, c, size, yaw in bs:
        deg = math.degrees(yaw)
        if kind == "box":
            solid(f"{ROOT}/{name}", c, size, deg, COLOUR.get(name, GREY))
            continue
        r, h = size
        cy = UsdGeom.Cylinder.Define(stage, f"{ROOT}/{name}_drawn")
        cy.CreateRadiusAttr(r)
        cy.CreateHeightAttr(h)
        cy.CreateAxisAttr("Z")
        cy.AddTranslateOp().Set(Gf.Vec3d(*c))
        cy.CreateDisplayColorAttr([Gf.Vec3f(*COLOUR.get(name, GREY))])
        a = 2.0 * r * math.cos(math.pi / 8.0), 2.0 * r * math.sin(math.pi / 8.0)
        for k in range(4):                                             # four bars across: the eight-sided plate inside the circle
            solid(f"{ROOT}/{name}{'' if k == 0 else k}", c, (a[0], a[1], h), deg + 45.0 * k, None)
    return n_


def row() -> dict:
    """The crystal in the build's own table of instrument parts (chemlab_embodied/tool_part.py): a flat face, as the MCR plate's row."""
    from matterix_tasks.chemlab_embodied import crosswalk as X

    (x, y), r, _z0, z1 = ROUNDS["crystal"]
    return {"type": PART, "instrument": X.instrument_asset(IID), "world_slot": SLOT, "asset_slot": "accessory", "parts": [f"{IID}__accessory_slot"], "link": "base_link",
            "bbox_m": [[x - r, y - r, ROUNDS["crystal"][2]], [x + r, y + r, z1]], "access": [], "closure": ["joint_sample_lid"], "evidence": "rua/host2/room/atr_unit.py ROUNDS",
            "opening": {"kind": "surface", "centre_m": [x, y, z1], "radius_m": r, "rim_z_m": z1, "axis": [0.0, 0.0, -1.0], "access": []}, "interior": {"kind": "flat", "floor_z_m": z1, "depth_m": 0.0}}


def _micro(T) -> None:
    """The planner takes the micro spatula for this target (the maker's words; the rack's one at the front), whatever the two mouths' widths say."""
    if getattr(T.plan_tool, "_atr", False):
        return
    orig = T.plan_tool

    def plan_tool(scene, verb, plan, *a, _o=orig, **k):
        if verb == "scrape" and (plan or {}).get("target") == CID and k.get("tool") is None and on():
            k["tool"] = T.MICROSPATULA
        return _o(scene, verb, plan, *a, **k)
    plan_tool._atr = True
    T.plan_tool = plan_tool


def _beside(scene, at) -> None:
    """The place `jasco_ftir4700:atr` is where the glass is set down: in every target the build has made and will make."""
    def move(t):
        for x in t if isinstance(t, (list, tuple)) else (t,):
            if x is not None and getattr(x, "key", None) == PLACE and getattr(x, "rest_w", None) is not None and not getattr(x, "_atr_beside", False):
                x.rest_w, x._atr_beside = tuple(float(c) for c in STATE["glass"]), True
        return t
    STATE["glass"] = tuple(float(c) for c in at)
    for c in list((getattr(scene, "start_targets", None) or {}).values()) + list((getattr(scene, "_target_cache", None) or {}).values()):
        move(c)
    if not getattr(scene, "_atr_wrapped", False):
        orig = scene._target
        scene._target = lambda loc, cid=None, _o=orig: move(_o(loc, cid))
        scene._atr_wrapped = True


def install(inner, inv, stage=None) -> dict:
    """At the open of the task's room (room/port.py, before room/parts.py).  {} for another task or without the setting: nothing is made; what an earlier open made goes."""
    if not wanted(inv):
        STATE["unit"] = None
        return {}
    if stage is None:
        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
    from matterix_tasks.chemlab_embodied import tool_part as TP
    from matterix_tasks.chemlab_embodied import tools as T

    o, yaw = frame(inner)
    bs = bodies(o, yaw)
    n = author(stage, bs)
    TP._index()[PART] = row()
    inner.scene.spec.containers[CID] = {"type": TP.PREFIX + PART, "location": {"instrument": IID, "slot": SLOT}, "cap": None}
    _micro(T)
    at = world_of(o, yaw, (-GLASS[1], -GLASS[0], SHOULDER_Z))
    _beside(inner.scene, at)
    STATE["unit"] = {b[0]: b[2] for b in bs}
    return {"bodies": n, "crystal_at": [round(c, 4) for c in world_of(o, yaw, (0.0, -0.115, 0.160))], "glass_place": [round(c, 4) for c in at], "rack_at": RACK["at"]}
