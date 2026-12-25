"""The spray dryer's product collection vessel as a body of its own (12-23; what a person can do and the lab has no
body for is a fault of the lab).  Setting HOST2_SPRAY_VESSEL (default 0 = the lab as it was: the vessel is a link of the dryer, `pick` / `pour` / `place` of
`minispray_collection_vessel` end in SCENE_BUILD_FAILED, no hand can do them).

The real thing.  BUCHI Mini Spray Dryer (B-290 / S-300): the glass product collection vessel 044678 (brown 044727) hangs under the cyclone; the prepared
vessel (vessel + seal + disc + cap nut) is attached to the cyclone with a turn and taken off the same way, once the glass is cool and the aspirator is
stopped (S-300 operation manual 11594255, 7.3 p. 40; p. 57).  The powder is then tipped / scraped out of the open glass.

What the lab had: the vessel is the link `collection_vessel` of the dryer's articulation, on a slide of 50 mm that the text world's
`vessel.set_lower` moves (the text world's stand-in for "taken off the cyclone"), with its cover `vessel_cap` fixed on the same link.  The text world has
the vessel as a container a hand takes (`instrument_part.minispray_collection_vessel`, graspable), the build had no body file and no library row for it.

What is built here, as the build itself did for the KDL 1 flasks and the PILODIST receivers (chemlab_embodied/kdl_recv.py, pilodist_recv.py), in memory of
this process and on the live stage; no file of the build or of the library changes:
  1. the body: rua/host2/assets/buchi_minispray_collection_vessel/body.usda (written by `body_text`, tested to be that text): a straight glass, the dryer
     asset's own vessel (its URDF link `collection_vessel`: wall at r 47 .. 50 mm, 98 mm high, floor 4 mm);
  2. library row + catalogue row under the part's type id, so the build spawns the container the text world already has;
  3. the dryer's slot row `collection_vessel`: kind 'joint', anchor top, at the glass's rim under the cover (the same point as before), and the rule
     "hangs from it" (scene_more.SLOT_MORE, and scene_more.slot_rule itself: the build's table of prepared instruments is laid over SLOT_MORE later);
     skills_mount.JOINT_DATA gets the dryer.  The room's own hold of such a mount (room/bores.py, hang_look) is the cap nut: a fixed joint while the
     vessel hangs.  A hand that grips it opens the nut (the build's rule for such a mount: grip, the joint off, down the axis, out.  "Held = nothing
     else carries it" never came true here: the rim lies under the cover, which presses back as soon as fingers squeeze).  The nut closes again only
     with the rim up at the seal (`nut_takes`), in the hand that brought the vessel back; let go anywhere else, the glass falls.  The slot rides on
     the slide's link as before, so the text world's lowering carries the hanging vessel down;
  4. the dryer's modelled glass (its 13 colliders, its mesh, the mark on it) makes way for the body (RepairPart.on_spawn); the cover stays on the dryer;
  5. the build's parts row of the vessel (an opening of a fixed part) is dropped: it is a container now, wherever it is;
  6. the pour model's own table (chemlab_embodied/pour_check.py) gets the same row: a straight glass, 94 mm inside, open at its rim;
  7. rua/bodies/unitree_g1d_dex3/grips.json has one grip of it (sprayvessel_side_right, counted only with this setting): the helper can hand it over.
No rule, judge or tolerance changes: seated is the build's own mount test (hang_judge._mount_offsets), pick / pour / place are the lab's own verbs.

ESTIMATES (BUCHI's manual and pages give no size and no mass of 044678; searched 12-22 / 12-23): every length is the dryer asset's photo estimate
("glass O 100 x 98 from photos", instrument_parts_index.json); the mass is that glass volume at 2230 kg/m3 (borosilicate 3.3); the brim volume of that
body is 0.65 L while the text world books 0.5 L; TRAVEL_M (how far the planner lines up under the seat) is 5 mm: the asset's rim lies flat under the
cover, the real seal's depth is not known.  Ask the vendor for the drawing of 044678 (upstream.md point 1).
Lengths in m.  The pure parts are tested without a simulator: rua/tests/test_bodies3_next_1223.py.

Done by hand 12-23 (G1-D + Dex3, solid hands, slot 51, the verbs closed in the simulator's labtask.json; last with the slide lowered by the text
world's call as it is at that step): pick judged OK (right hand before the vessel, palm ahead, thumb and fingers round its sides; 3 mm down, out toward
the robot.  With the slide lowered there are 8 mm between the glass and the dryer's base plate: 5 mm down touched it and the build's seat capture took the
vessel back), the walk to ws_spray with the fingers turned ahead (as gripped, a fingertip stands outside the chassis outline and the base refuses), pour
judged OK (all 8.0 mL into the 12.6 mm mouth of hs_vial_20ml_1, mouth tipped to the left to 102 deg), the walk back, place judged OK (in under the cover
3 mm low, up to the seal: the nut took it 1.2 mm under its hanging height).  The task's reference run with the setting: 1.0.
Records: a record of the project, upstream.md point 1."""
from __future__ import annotations

import math
import os

ENV = "HOST2_SPRAY_VESSEL"
IID, ASSET, SLOT = "buchi_minispray", "instrument.buchi_minispray", "collection_vessel"
CID = "minispray_collection_vessel"
TID = "instrument_part." + CID
R_OUT, WALL, H, FLOOR = 0.050, 0.003, 0.098, 0.004          # the asset's URDF link collection_vessel (12 wall boxes 3 mm at r 48.5, floor disc 4 mm, z 0.088 .. 0.186)
R_IN = R_OUT - WALL
RIM = (0.11, -0.06, 0.186)                                 # the glass's rim under the cover, dryer frame, slide up (the slot row's own point)
GLASS_KG_M3 = 2230.0                                       # borosilicate glass 3.3 (ISO 3585)
TRAVEL_M = 0.005                                           # ESTIMATE, see the head
GRIP_H = 0.049                                             # a level grip at half height
SEG = 24
BODY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "buchi_minispray_collection_vessel", "body.usda")
PRIM = "buchi_minispray_collection_vessel_body"
OFF_VISUAL = ("buchi_minispray__collection_vessel", "buchi_minispray__vessel_mark")
OFF_COLLIDERS = tuple(f"collection_vessel__collision_{i:04d}" for i in range(13)) + ("vessel_mark__collision_0000",)
SOURCE = ("BUCHI S-300 operation manual 11594255, 7.3 p. 40 and p. 57 (product collection vessel 044678: attached to the cyclone with a turn, taken off "
          "when the glass is cool and the aspirator stopped); sizes: the Chemistry-Sim asset expansion_batch03/t2_vacuum/buchi_minispray (model.urdf link "
          "collection_vessel; instrument_parts_index.json: 'glass O 100 x 98 from photos')")
ASSUMPTIONS = ["no maker's size or mass of 044678: outer diameter 100 mm, height 98 mm, wall 3 mm, floor 4 mm are the dryer asset's photo estimate",
               "mass = the body's glass volume at 2230 kg/m3 (borosilicate 3.3)",
               "brim volume of this body 0.65 L; the text world books the vessel with 0.5 L"]
DONE = {}


def on() -> bool:
    return str(os.environ.get(ENV, "0")).strip() == "1"


def glass_m3() -> float:
    return math.pi * ((R_OUT ** 2 - R_IN ** 2) * (H - FLOOR) + R_OUT ** 2 * FLOOR)


MASS_KG = round(GLASS_KG_M3 * glass_m3(), 3)


def volume_table() -> list:
    """[[height over the base, mL up to there], ...] of the straight bore."""
    a = math.pi * R_IN ** 2
    return [[round(FLOOR + i * (H - FLOOR) / 20, 5), round(a * i * (H - FLOOR) / 20 * 1e6, 3)] for i in range(21)]


BRIM_ML = volume_table()[-1][1]


# ---- the body file ------------------------------------------------------------------------------------------------------------------------
def _ring(r, z, n=SEG, phase=0.0) -> list:
    return [(r * math.cos(2 * math.pi * (i + phase) / n), r * math.sin(2 * math.pi * (i + phase) / n), z) for i in range(n)]


def _pts(pts) -> str:
    return "[" + ", ".join("(%.6f, %.6f, %.6f)" % tuple(p) for p in pts) + "]"


def _hull(name, pts, counts, idx) -> str:
    return f'''        def Xform "{name}"
        {{
            def Mesh "mesh" (
                prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
            )
            {{
                int[] faceVertexCounts = {counts}
                int[] faceVertexIndices = {idx}
                uniform token physics:approximation = "convexHull"
                custom float physxCollision:contactOffset = 0.002
                custom float physxCollision:restOffset = 0
                point3f[] points = {_pts(pts)}
                token visibility = "invisible"
            }}
        }}
'''


def staves() -> list:
    """The wall as SEG convex staves: each the 8 corners (inner and outer radius at its two edges, bottom and top)."""
    out = []
    for i in range(SEG):
        a0, a1 = 2 * math.pi * i / SEG, 2 * math.pi * (i + 1) / SEG
        out.append([(r * math.cos(a), r * math.sin(a), z) for z in (FLOOR, H) for a, r in ((a0, R_IN), (a1, R_IN), (a1, R_OUT), (a0, R_OUT))])
    return out


def body_text() -> str:
    """The body file's text (usda): one rigid body, a drawn glass (lathe of the wall's section) and SEG + 1 convex colliders (the floor disc, the staves).
    Its origin is the middle of the underside; z up."""
    m = 48
    prof = [(R_OUT, 0.0), (R_OUT, H), (R_IN, H), (R_IN, FLOOR)]
    pts = [(0.0, 0.0, 0.0)] + [p for r, z in prof for p in _ring(r, z, m)] + [(0.0, 0.0, FLOOR)]
    cnt, idx = [], []
    for i in range(m):                                      # the underside's fan, the three bands, the inner floor's fan
        j = (i + 1) % m
        cnt.append(3)
        idx += [0, 1 + j, 1 + i]
        for b in range(3):
            a, c = 1 + b * m, 1 + (b + 1) * m
            cnt.append(4)
            idx += [a + i, a + j, c + j, c + i]
        cnt.append(3)
        idx += [len(pts) - 1, 1 + 3 * m + i, 1 + 3 * m + j]
    floor = _ring(R_OUT, 0.0) + _ring(R_OUT, FLOOR)
    fc = [SEG, SEG] + [4] * SEG
    fi = list(range(SEG - 1, -1, -1)) + list(range(SEG, 2 * SEG)) + [v for i in range(SEG) for v in (i, (i + 1) % SEG, SEG + (i + 1) % SEG, SEG + i)]
    box = "[4, 4, 4, 4, 4, 4]"
    bi = "[0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7]"
    hulls = _hull("c000", floor, fc, fi) + "".join(_hull(f"c{i + 1:03d}", s, box, bi) for i, s in enumerate(staves()))
    doc = (f"(rua/host2/spray_vessel.py body_text): product collection vessel of the BUCHI Mini Spray Dryer (044678) as the dryer asset has it: "
           f"straight glass, outer r {R_OUT * 1e3:.0f} mm, wall {WALL * 1e3:.0f} mm, height {H * 1e3:.0f} mm, floor {FLOOR * 1e3:.0f} mm (photo estimate, no maker's "
           f"drawing); mass {MASS_KG} kg = glass volume at {GLASS_KG_M3:.0f} kg/m3")
    return f'''#usda 1.0
(
    defaultPrim = "{PRIM}"
    metersPerUnit = 1
    upAxis = "Z"
    doc = "{doc}"
)

def Xform "{PRIM}" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{{
    float physics:mass = {MASS_KG}

    def "Looks"
    {{
        def Material "mat"
        {{
            token outputs:surface.connect = </{PRIM}/Looks/mat/Shader.outputs:surface>

            def Shader "Shader"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.71057, 0.84809, 0.91141)
                float inputs:ior = 1.47
                float inputs:metallic = 0
                float inputs:opacity = 0.35
                float inputs:roughness = 0.05
                token outputs:surface
            }}
        }}
    }}

    def Mesh "visual" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        float3[] extent = [({-R_OUT}, {-R_OUT}, 0), ({R_OUT}, {R_OUT}, {H})]
        int[] faceVertexCounts = {cnt}
        int[] faceVertexIndices = {idx}
        rel material:binding = </{PRIM}/Looks/mat>
        point3f[] points = {_pts(pts)}
        uniform token subdivisionScheme = "none"
        uniform bool doubleSided = 1
    }}

    def Scope "collisions"
    {{
{hulls}    }}
}}
'''


# ---- the rows -----------------------------------------------------------------------------------------------------------------------------
def _frames() -> dict:
    up = [0.0, 0.0, 0.0, 1.0]
    return {"grasp": {"pos": [0.0, 0.0, GRIP_H], "rot": up}, "pre_grasp": {"pos": [0.0, 0.0, GRIP_H + 0.1], "rot": up},
            "post_grasp": {"pos": [0.0, 0.0, GRIP_H + 0.12], "rot": up}, "place": {"pos": [0.0, 0.0, H + 0.05], "rot": up},
            "pre_place": {"pos": [0.0, 0.0, H + 0.18], "rot": up}, "post_place": {"pos": [0.0, 0.0, H + 0.18], "rot": up}}


def labware_row() -> dict:
    return {"usd": BODY, "type_id": TID, "kind": "powder_jar", "class": "jar", "fits": ["minispray_collection_vessel", "instrument_part"],
            "maker": "BUCHI", "model": "product collection vessel of the Mini Spray Dryer B-290 / S-300 (body after the Chemistry-Sim dryer asset)",
            "catalogue_no": "044678", "height_m": H, "radius_m": R_OUT, "inner_radius_m": R_IN, "floor_m": FLOOR, "base_offset_m": 0.0,
            "grasp_height_m": GRIP_H, "place_offset_m": 0.0, "mass_kg": MASS_KG, "nominal_ml": 500.0, "brim_ml": BRIM_ML,
            "franka_grasp_ok": False, "stands_upright": True,
            "interior": {"radius_m": R_IN, "height_m": H, "floor_m": FLOOR, "base_offset_m": 0.0},
            "body_top_m": H, "mouth_radius_m": R_IN, "mouth_height_m": H, "grasp_offset_xy_m": [0.0, 0.0], "frames": _frames(),
            "grip_width_m": 2.0 * R_OUT, "port_flags": [], "instrument_fit": {ASSET: {"slot": SLOT}},
            "source": "(rua/host2/spray_vessel.py; not in labware_index.json): " + SOURCE, "assumptions": list(ASSUMPTIONS)}


def catalog_row() -> dict:
    vt = volume_table()
    return {"source": "(rua/host2/spray_vessel.py)", "type_id": TID, "family": "instrument_part", "labware_class": "jar",
            "fits": ["minispray_collection_vessel"], "maker": "BUCHI", "model": "product collection vessel 044678 of the Mini Spray Dryer (asset body)",
            "name_en": "BUCHI Mini Spray Dryer product collection vessel", "size_m": [2 * R_OUT, 2 * R_OUT, H], "total_mass_kg": MASS_KG,
            "empty_mass_kg": MASS_KG, "nominal_capacity_m3": 0.0005, "brim_capacity_m3": round(BRIM_ML * 1e-6, 7), "stands_upright": True,
            "franka_grasp_ok": False, "outer": {"size_m": [2 * R_OUT, 2 * R_OUT, H], "profile_rz_m": [[0.0, 0.0], [R_OUT, 0.0], [R_OUT, H]]},
            "interior": {"shape": "revolved", "radius_m": R_IN, "floor_m": FLOOR, "height_m": H, "body_top_m": H, "nominal_fill_height_m": vt[-1][0],
                         "volume_table_m_ml": vt, "profile_rz_m": [[0.0, FLOOR], [R_IN, FLOOR], [R_IN, H]]},
            "closure": None,
            "frames": {"grasp": {"link": "base_link", "pos_m": [0.0, 0.0, GRIP_H], "rot_xyzw": [0.0, 0.0, 0.0, 1.0], "width_m": 2.0 * R_OUT, "franka_ok": False,
                                 "yaw_free": True, "holds": "body", "finger_contact_z_m": [round(GRIP_H - 0.025, 5), round(GRIP_H + 0.025, 5)]},
                       "pre_grasp": {"link": "base_link", "pos_m": [0.0, 0.0, GRIP_H + 0.1], "rot_xyzw": [0.0, 0.0, 0.0, 1.0]}},
            "sources": [{"source_id": "buchi_s300_manual_11594255", "kind": "manual", "reference": SOURCE}], "assumptions": list(ASSUMPTIONS)}


def slot_row(row: dict) -> dict:
    """The dryer's slot row as the vessel hangs: its own point (the rim under the cover), kind 'joint', anchor top, the axis up."""
    r = dict(row)
    r.update(rot=[0.0, 0.0, 0.0, 1.0], kind="joint", anchor="top", insert_axis=[0.0, 0.0, 1.0], radius_m=R_OUT, capture_m=0.005, modelled_occupant=True,
             host2_spray_vessel="12-23: the vessel's rim under the cover (the vessel hangs from it; was a 'hole' with the vessel as a part of the link)")
    if "rot_link" in r:
        r["rot_link"] = [0.0, 0.0, 0.0, 1.0]
    return r


def joint_data() -> dict:
    return {"slots": (SLOT,), "joint": "the cover's seat under the cyclone (flat rim on the seal)", "travel_m": TRAVEL_M,
            "hold": "the cap nut of the product collection vessel on the cyclone's outlet",
            "source": SOURCE + ".  The seal's depth is not published: travel 5 mm is an estimate for the line-up under the seat."}


NUT_GAP_M, NUT_ACROSS_M = 0.002, 0.003
"""The nut can be closed in the hand only with the rim up at the seal: at most this far under it and this far off its axis.  ESTIMATES (working figures: a
screw cap takes its glass only when the rim is inside it; BUCHI publishes no figure).  The build's wider test for "seated" (8 mm under, 5 mm across) stays what
the judge reads; this is only when the nut holds.  Seen 12-23: with the wider test the nut closed on a vessel 6 mm under the seal and 5 mm off its axis."""


def nut_takes(m: dict) -> bool:
    """m: the build's reading of the vessel's top against its seat (hang_judge._mount_offsets)."""
    return bool(m.get("seated")) and float(m["across_mm"]) <= NUT_ACROSS_M * 1e3 and float(m["along_mm"]) >= -NUT_GAP_M * 1e3


def hangs(unit, slot) -> bool:
    """room/bores.py: this place is the vessel's hang under the cover (only with the setting)."""
    return on() and str(unit) == IID and str(slot) == SLOT


# ---- into the build's tables of this process ----------------------------------------------------------------------------------------------
def _labware(d) -> bool:
    if not isinstance(d, dict) or TID in d or not os.path.isfile(BODY):
        return False
    d[TID] = labware_row()
    return True


def _slots(d) -> bool:
    e = d.get(ASSET) if isinstance(d, dict) else None
    if not isinstance(e, dict):
        return False
    n = False
    for i, s in enumerate(e.get("slots") or []):
        if s.get("name") == SLOT and not s.get("host2_spray_vessel"):
            e["slots"][i], n = slot_row(s), True
    hp = list(e.get("hidden_parts") or [])
    e["hidden_parts"] = hp + [h for v in OFF_VISUAL for h in (v, v.split("__", 1)[1]) if h not in hp]
    return n


def _parts(d) -> bool:
    parts = d.get("parts") if isinstance(d, dict) and isinstance(d.get("parts"), dict) else d
    return isinstance(parts, dict) and parts.pop(TID, None) is not None


def index() -> dict:
    """Before a scene is planned (rua/host2/scene.py install): every copy of the tables this process has, and the readers that load them again.
    Idempotent; nothing on disk changes."""
    from matterix_tasks.chemlab_embodied import crosswalk as X

    out, said = {"body": BODY if os.path.isfile(BODY) else None}, []
    if out["body"] is None:
        return dict(out, not_done=[f"no body file {BODY}"])
    rels = {"chemsim_labware/labware_index.json": _labware, "chemsim_articulated/slots_index.json": _slots, "chemsim_articulated/instrument_parts_index.json": _parts}
    for rel, fn in rels.items():
        try:
            out[rel.rsplit("/", 1)[1]] = fn(X._json(rel))
        except Exception as e:  # noqa: BLE001
            said.append(f"{rel}: {type(e).__name__}: {e}")
    if not getattr(X._json, "_host2_spray_vessel", False):   # (a reader that loads the file again gets the rows again)
        j0 = X._json

        def _json(r, _j0=j0):
            d = _j0(r)
            if r in rels:
                rels[r](d)
            return d

        _json._host2_spray_vessel = True
        X._json = _json
    for name in ("labware_index", "chemlab_catalog"):
        f0 = getattr(X, name)
        if getattr(f0, "_host2_spray_vessel", False):
            continue

        def _w(*a, _f=f0, _name=name, **k):
            d = _f(*a, **k)
            if _name == "labware_index":
                _labware(d)
            elif isinstance(d, dict) and TID not in d:
                d[TID] = catalog_row()
            return d

        _w._host2_spray_vessel = True
        _w.__name__ = name
        setattr(X, name, _w)
    try:
        from matterix_tasks.chemlab_embodied import seat_on as SO

        for m in list((getattr(SO, "_MERGED", None) or {}).values()):
            _labware(m)
    except Exception as e:  # noqa: BLE001
        said.append(f"seat_on: {type(e).__name__}: {e}")
    try:
        from matterix_tasks.chemlab_embodied import scene_more as SM, skills_mount as MNT

        SM.SLOT_MORE.setdefault(IID, {})[SLOT] = {"slot": SLOT, "hang": True}
        MNT.JOINT_DATA[IID] = joint_data()
        out["rule"] = dict(SM.SLOT_MORE[IID][SLOT])
        f0 = SM.slot_rule
        if not getattr(f0, "_host2_spray_vessel", False):    # (the build's own table of the prep instruments is laid over SLOT_MORE later and names this slot without the hang:
            def slot_rule(iid, wslot, _f=f0):               #  seen 12-23, the vessel then stood with its base at the rim's point, inside the cover)
                r = _f(iid, wslot)
                return dict(r, hang=True) if (iid == IID and wslot == SLOT and isinstance(r, dict) and r.get("row") is not None) else r

            slot_rule._host2_spray_vessel = True
            SM.slot_rule = slot_rule
        try:
            out["slot_rule"] = {k: v for k, v in (SM.slot_rule(IID, SLOT) or {}).items() if k != "row"}
        except Exception as e:  # noqa: BLE001
            said.append(f"slot_rule: {type(e).__name__}: {e}")
    except Exception as e:  # noqa: BLE001
        said.append(f"rules: {type(e).__name__}: {e}")
    try:
        from matterix_tasks.chemlab_embodied import tool_part as TP

        if isinstance(getattr(TP, "_IDX", None), dict) and TP._IDX:
            out["tool_part"] = _parts(TP._IDX)
    except Exception as e:  # noqa: BLE001
        said.append(f"tool_part: {type(e).__name__}: {e}")
    try:
        from matterix_assets.equipment import chemsim_slots as CS
        from matterix_assets.labware import inventory_labware as IL
        from matterix_assets.layout import inventory as INV

        out["chemsim_slots"] = [_slots(CS._load(CS.SLOTS_INDEX_PATH)), _labware(CS._load(CS.CHEMSIM_LABWARE_INDEX_PATH))]
        out["inventory_labware"] = _labware(IL._index(os.path.join(IL.CHEMSIM_LABWARE_DIR, "labware_index.json")))
        f0 = INV.chemsim_labware_index
        if not getattr(f0, "_host2_spray_vessel", False):
            def chemsim_labware_index(_f=f0):
                d = _f()
                _labware(d)
                return d

            chemsim_labware_index._host2_spray_vessel = True
            INV.chemsim_labware_index = chemsim_labware_index
    except Exception as e:  # noqa: BLE001 - no Isaac side in this process (the driver, a test)
        said.append(f"asset package: {type(e).__name__}: {e}")
    try:        # the pour's liquid model reads the labware index through a table of its own (as rua/host2/autosorb_cell.py found for the Autosorb cells)
        from matterix_tasks.chemlab_embodied import pour_check as PC

        if _labware(PC._json("chemsim_labware/labware_index.json")):
            PC._PROFILES.pop(TID, None)
        pr = PC.profile(TID)
        out["pour"] = None if pr is None else {k: round(float(pr[k]), 6) for k in ("z_lip", "r_lip", "brim_ml") if pr.get(k) is not None}
    except Exception as e:  # noqa: BLE001
        said.append(f"pour table: {type(e).__name__}: {e}")
    return dict(out, **({"not_done": said} if said else {}))


# ---- the dryer's modelled glass makes way -------------------------------------------------------------------------------------------------
def hide(stage, root) -> dict:
    """On the dryer's prims, before physics starts: the modelled glass's colliders and drawings off (the cover and everything else stay).  A prim that is
    not there as the shipped asset has it raises: the build's own report names it."""
    from pxr import Usd

    want, got = set(OFF_VISUAL) | set(OFF_COLLIDERS), {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        n = prim.GetName()
        if n in want and n not in got and not prim.GetParent().GetName() == n:      # (a drawn part is a prim of its name inside a prim of its name: the outer one)
            if prim.IsInstanceProxy():
                raise RuntimeError(f"spray vessel: {prim.GetPath()} is an instance proxy (cannot be written)")
            got[n] = str(prim.GetPath())
    missing = sorted(want - set(got))
    if missing:
        raise RuntimeError(f"spray vessel: {root}: no prim {missing}")
    for p in got.values():
        stage.GetPrimAtPath(p).SetActive(False)
    return {"off": len(got)}


class RepairPart:
    """host2's entry in the build's part list (as parr_vent.RepairPart)."""
    ON_SPAWN_KINDS = ("articulations",)

    @staticmethod
    def on_spawn(prim_path, cfg, kind, tags):
        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
        for root in sim_utils.find_matching_prim_paths(prim_path) or [prim_path]:
            if IID in str(root).rsplit("/", 1)[-1]:
                DONE[str(root)] = hide(stage, str(root))
                print(f"[host2] spray vessel: {root}: the modelled glass makes way for the body: {DONE[str(root)]}", flush=True)
