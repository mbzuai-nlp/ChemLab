"""B2: what the model is told about chemlab_steps before it writes policy code (X-Harness 'facts').  Every sentence
must be true of the backend, frame mode and perception mode the episode actually runs with (rule: honest facts).
Standard library only."""
from __future__ import annotations

import inspect

from .. import bodies as _BODIES
from .. import skills as _SK
# 12-19 (park): no body's text is imported here any more; describe() reads the body the host's info names (rua.bodies.current), and
# a caller that needs one body's names imports them from that body pack (rua.bodies.<body>.manual).  The Franka (the body these
# texts were first written for) is parked in _parked/franka_panda_2f with the X-Harness parts that spoke its contract.

# 12-17 (skill packs): the success rule of each kind of step is written in its pack (rua/skills/<class>/__init__.py, PACK.success),
# next to the judge it describes; this table is read from there: the templates, with ${key} body terms (check_text below words
# them for a body and fills in the judge's numbers)
CHECKS = {n: _SK.success_text(n) for n in _SK.NAMES}     # 12-19 (park): the default body's words (templates; check_text fills the numbers)
COLLATERAL = ("Other containers: one that ends within {kmm:g} mm and {ktilt:g} deg of where it was when the step began is never counted. Beyond that, the step fails (KNOCKED) when another container, at the end, is at another place than at the start by the lab's place rule (the place it is nearest on its support; a container tilted more than {loc_tilt:g} deg no longer counts as standing at its place) or has gone from at most {tip:.0f} deg of tilt to more. A container pushed some centimetres that is still nearest its own place is not counted."
              "{touch} What the hand held when the step began and still holds at the end is not counted; the container the step names "
              "and its cap are judged by the step's own goal.{held} The check is a physical read-out only; it is not shown on test "
              "episodes. Read-out codes that are not about the goal: DIVERGED (the simulation blew up: never a success), ABSTAINED "
              "(done() before any other primitive, the goal not met), NOT_HOSTED (the scene does not hold the step's containers: nothing to do, counted as "
              "done), NOT_IMPLEMENTED (no check for this kind of step).")
COLLATERAL_TOUCH = (" It is counted only if it stood still when the step began and the hand, what the hand held, or a thing they "
                    "pushed came within {touch_mm:.0f} mm of it during the step.")
COLLATERAL_HELD = (" What the hand held when the step began and does not hold at the end fails the step (DROPPED) when it ends on the "
                   "floor, tilted more than {tip:.0f} deg or still moving; set down at rest and upright on a support it does not.")
# 12-13 (amendment PT): in a whole-task run a step is judged by its own goal; what else moved is recorded as it physically is
COLLATERAL_LIVE = ("This step is judged by the goal above alone. Whatever else is physically moved during it (another container "
                   "pushed, tipped over or dropped, an instrument part pushed) does not change that result: the lab record is "
                   "made to say what the scene says (where each thing stands or lies; a part the instrument cannot report is moved "
                   "back by the instrument's own drive). An open container that tips over loses its contents. The check is a "
                   "physical read-out only. The success field of the outcome that ends the episode says the same: this step's own goal.")
FRAMES = {
    "placeholder": ("CAMERA FRAMES ARE PLACEHOLDERS: obs['cameras'][name]['rgb'] is a marked grey image with NO scene "
                    "content and 'depth' is None; only K and T_w2c (action frame -> camera, OpenCV) are real. Do not "
                    "read anything from the pixels."),
    "isaac": "Camera frames are rendered by Isaac (RTX) from the current simulator state; depth is uint16 millimetres, 0 = unknown.",
    "ue5_5090": "Camera frames are rendered by Unreal Engine 5 from the current simulator state; depth is uint16 millimetres, 0 = unknown.",
}
PERCEPTION = {
    "truth": ("PERCEPTION MODE 'truth' (debug): vision.get_scene_graph / vision.detect ignore the pixels and answer "
              "from the simulator's own body poses (every body inside the camera's view, no occlusion), labels "
              "matched on the chemlab id / labware kind / display name; every object has the detector's fields only "
              "(id, label, score, xyz, extent, z_top, yaw_deg, major_m, minor_m, tilt_deg, axis, length_m): no grasp or joint "
              "state. A body is described as it lies now: xyz = its centre, extent = its axis-aligned box in the action frame, "
              "z_top = its highest point, yaw_deg / major_m / minor_m = the principal direction and the lengths of its footprint "
              "on the bench plane (a round footprint: the body's own yaw), tilt_deg = the angle of its own axis from the vertical "
              "(0 = standing upright, 90 = lying), axis = that axis as a unit vector from its base to its top end, length_m = its "
              "size along that axis (bodies are the catalogue's cylinder or box of that labware). "
              "Keys, door parts and place targets are points (extent [0, 0, 0]); keys and doors are objects named "
              "'<instrument>:<key>'; a key's axis is the press direction into the panel at that key. A place target "
              "'<place>:<position>' (e.g. bench_pad:P1) is queried as 'place:<place>:<position>' and answers the point where "
              "the base centre of this step's container rests when it is placed there (whether it is in the hand or not). "
              "xyz are in the action frame."),
    "detector": ("PERCEPTION MODE 'detector': vision answers from the camera pixels (open-vocabulary detection + "
                 "segmentation + depth back-projection); results can be wrong or missing. An object's id in a reply is the number of "
                 "that detection in that reply (0, 1, ...), not a chemlab id. Its xyz is estimated as for an object standing upright "
                 "with a round or square footprint, seen from its near side: for a lying or tilted object it is wrong."),
}
PLACES_DETECTOR = (
    "IDENTITY BY PLACE (detector mode): object ids (e.g. qtube15_3) are not visible in the images, and look-alike containers "
    "cannot be told apart by a text query. obs['places']['where'] gives the place of every container of the task as the chemlab "
    "text world records it at the start of this step (e.g. 'quant_rack:Q3', 'analysis_pad:P2', 'gripper'). Tools: "
    "vision.place_xyz(place, T_world_base) = the nominal point of a place from the lab MAP (static layout: x, y of the spot, z = "
    "the surface the object's base rests on); it is a map, not a measurement: it does not say that anything stands there, and "
    "real objects stand some millimetres off it. vision.where_is(id) = the recorded place (plus what your code reported moving). "
    "vision.bind_object(id, camera, T_world_base, tcp_xyz=None) = the detection of that object's kind nearest its place in this "
    "camera (size and height checks, and the detection must be nearer to that place than to any other place of the map): "
    "detected True -> xyz with x, y measured and z = support + half the catalogue height; detected False -> xyz = the map point "
    "(e.g. white tubes in a white rack are often not detected): act on it and verify by contact / gripper width. One vision call "
    "each. When the place is a seat of a HOLDER (a rack slot such as 'quant_rack:Q3', a single-tube holder at an instrument), "
    "bind_object first works like a person: it detects the holder, fits the holder's known product footprint to the depth inside "
    "it (so a moved or turned rack is followed), counts to the slot from the catalogue seat table, and looks in depth whether "
    "something sticks up out of that slot. Then: detected True with source 'holder_depth' = something stands in the slot, xyz = "
    "the centre of what the depth shows there (z = support + half the catalogue height), top_z = its seen top; detected False "
    "with occupied False = the slot looks EMPTY in this view (the object may not be there); occupied None = the slot was not seen "
    "(occluded / out of the image). The reply names where each number came from (holder pose 'holder_fit' or 'static_map' when "
    "the holder was not found or the fit was poor, xy_source, top_source) and gives the holder's fit; it identifies the slot by "
    "position only (anything standing in that slot counts), and a view of only part of a rack keeps the map along the axis it "
    "does not show. Up to two vision calls then. vision.note_picked(id) / vision.note_released(id, tcp_xyz, T_world_base) record what your code moved so later "
    "where_is / bind_object follow it; they are bookkeeping, not checks (an object in the gripper is reported at the TCP point). "
    "Places of the map exist only for scenes that have one; bind_object of an unknown id or place returns xyz None.")
PARTS_DETECTOR = (  # 12-06 (door / press, round 1206_2200): rua.perception.parts, detector mode only
    "FIXED INSTRUMENT PARTS AND PANEL KEYS (detector mode): an instrument is a known product standing at a known place, so where its "
    "handles and keys sit on it is product geometry, not a measurement. vision.part_xyz('<instrument>:<part>', T_world_base, "
    "at=None, camera=None) = the catalogue model of that moving part (door, drawer, lid, sash, cover, hatch) placed at the "
    "instrument's pose: kind 'slide' (travel in m) or 'hinge' (travel in rad), the travel range, the axis (slide: the direction the "
    "part moves as its travel value grows; hinge: the hinge axis, plus hinge_point), the handle's size, the handle centre at both "
    "ends of the travel and, with at=<value>, at that value (with the handle's motion direction there and the leaf's outward "
    "normal). The travel value is the same coordinate the step's instruction uses (e.g. 'to 0.459 m'). The handle is the box the "
    "catalogue model marks as handle / grip, else the part's smallest box (handle_found_as says which). "
    "vision.part_state('<instrument>:<part>', camera, T_world_base) = how far the part is open NOW, read from that camera's DEPTH "
    "image (not from any sensor on the joint): the part's catalogue shape is swept through its travel and each value is scored by "
    "the depth pixels that fall inside its predicted shape (and not on the instrument's fixed body) minus the pixels seen behind "
    "it; it returns value (None when unseen), confidence "
    "('high', 'low', 'unseen'), near_best_range (values scoring almost as well), not_contradicted_range, the pixel counts and the "
    "handle at the read value. A part hidden by something else, or seen edge-on, reads 'low' or 'unseen'. "
    "vision.key_xyz('<instrument>:<key>', T_world_base, camera=None) = a panel key's face centre (xyz), press_axis (unit, into the "
    "panel; face_normal = -press_axis), footprint size, travel, kind (a key that moves, one half of a rocker switch such as "
    "'fan_switch@on', or a touch zone that does not move) and the nearest other key of the panel. The instrument's pose is the "
    "lab map's layout pose (pose_source 'static_map'), or, when a camera is passed (always for part_state), its position refitted "
    "to the depth points of the instrument's fixed body (pose_source 'depth_fit'; the fit and why it was refused are in pose_fit). "
    "These tools use no detector call; none of them looks at the robot's hand.")
OBSTACLES_DETECTOR = (  # 12-07: rua.perception.obstacles, detector mode
    "OBSTACLE BOXES FOR A PLANNED MOVE (detector mode): vision.obstacles(obs, target_xyz=None, margin_m=0.2, keep_radius_m=0.06, "
    "max_boxes=24) returns at most 24 boxes {center, size, yaw_deg, name} in the action frame, ready to pass as a move's \"obstacles\" "
    "with plan \"joint\" (result['boxes']), for the space the arm passes through: the box around the present TCP, target_xyz, the arm's "
    "present joints and a point above the middle of the reach, plus margin_m. Three kinds, named in each box's name and in "
    "result['sources']: 'map:...' = the lab MAP's fixed geometry (bench blocks, cabinet panels and shelf boards, the fume hood's walls, "
    "top, work surface and front panel, instrument housings, stands, fixed racks), from the layout and the products' collision "
    "shapes, not a measurement; every panel is its own box, so a hood mouth or a shelf bay stays open; 'part:...' = a moving "
    "instrument part (the hood sash, doors, lids) placed where part_state reads it NOW in the depth image (result['parts'] gives the "
    "value and confidence; a part not seen in depth is left out and result['notes'] says so); 'seen:...' = depth points that the map, "
    "the robot itself, what it holds and the target do not explain, grouped into boxes (bottles, racks, open doors): a thing seen from "
    "one side is only partly boxed, and anything outside both camera views is not in the list. Boxes that would cover the goal (a "
    "small box around target_xyz) are cut back, and depth points within keep_radius_m of the target's vertical line are taken as "
    "the target itself, so a neighbour standing that close is NOT boxed. Map boxes are cut to the region. With more than max_boxes, "
    "the ones farthest from the start-to-target line and from the arm are dropped (result['dropped']). The boxes describe the scene "
    "at the moment of the call; they are not a guarantee that a path exists or is clear. No detector call is used.")
OBSTACLES_TRUTH = (  # 12-07: the truth-mode twin (plumbing only)
    "OBSTACLE BOXES FOR A PLANNED MOVE (truth mode, debug): vision.obstacles(obs, target_xyz=None, margin_m=0.2, keep_radius_m=0.06, "
    "max_boxes=24) returns at most 24 boxes {center, size, yaw_deg, name} in the action frame, ready to pass as a move's \"obstacles\" "
    "with plan \"joint\" (result['boxes']): the lab MAP's fixed geometry ('map:...': benches, cabinet panels, shelf boards, the fume "
    "hood's walls, top and work surface, instrument housings; every panel its own box) cut to the region around the present TCP, "
    "target_xyz and the arm, plus the task's containers from the simulator's scene graph ('truth:...', axis-aligned boxes of their "
    "collision extents; the one within keep_radius_m of the target is left out). Moving instrument parts (sash, doors, lids) are NOT "
    "boxed in truth mode. Two vision calls.")
PLACES_TRUTH = (  # 12-07 (round 1207_1747): rua.perception.truth_tools, truth mode with --truth-tools (plumbing only)
    "PLACE TOOLS (truth mode, debug): obs['places']['where'] gives the place of every container of the task as the chemlab text world "
    "records it at the start of this step (e.g. 'quant_rack:Q3', 'analysis_pad:P2', 'gripper'). vision.place_xyz(place, T_world_base) = "
    "the nominal point of a place from the lab MAP (static layout: x, y of the spot, z = the surface the object's base rests on; a map, "
    "not a measurement). vision.where_is(id) = the recorded place (plus what your code reported moving). vision.bind_object(id, camera, "
    "T_world_base, tcp_xyz=None) = that container's pose from the SIMULATOR when its centre is inside this camera's view: detected True "
    "-> xyz = its centre as it lies (upright: base + half its height), tilt_deg and axis as in the scene graph, dist_m = its x-y distance from the map point; detected False (not in this "
    "camera's view) -> xyz = the map point. One vision call. vision.note_picked(id) / vision.note_released(id, tcp_xyz, T_world_base) "
    "record what your code moved so later where_is follows it (bookkeeping, not checks). Replies are marked perception_mode 'truth'.")
PARTS_TRUTH = (  # 12-07 (round 1207_1747): truth mode with --truth-tools; must not reuse the detector text's wording
    "INSTRUMENT PARTS AND PANEL KEYS (truth mode, debug): vision.part_xyz('<instrument>:<part>', T_world_base, at=None, camera=None) = "
    "the catalogue model of that moving part (door, drawer, lid, sash, cover, hatch) placed at the instrument's pose in the SIMULATOR: "
    "kind 'slide' (travel in m) or 'hinge' (travel in rad), the travel range, the axis (slide: the direction the part moves as its "
    "travel value grows; hinge: the hinge axis, plus hinge_point), the handle's size, the handle centre at both ends of the travel and, "
    "with at=<value>, at that value (with the handle's motion direction there and the leaf's outward normal). The travel value is the "
    "same coordinate the step's instruction uses. vision.part_state('<instrument>:<part>', camera, T_world_base) = the part's travel "
    "value NOW from the simulator's joint, or value None with confidence 'unseen' when the part's handle is not inside that camera's "
    "view; with noise on, value carries a random error whose 1-sigma size is value_sigma, near_best_range = value +- 1 sigma, "
    "not_contradicted_range = value +- 2 sigma and confidence follows that spread (without noise: sigma 0, both ranges [value, "
    "value], confidence 'high'); handle_xyz = the handle at that value. part_xyz also gives handle_box_axes (each extent of the "
    "handle box with its unit direction in the action frame), handle_proud_m (how far the grip stands out of the leaf) and "
    "handle_gap_behind_m (the free gap between grip and leaf; 0 = none). vision.get_scene_graph(['cap_rule:<container>']) = the "
    "screw-cap rule's state of that container (on / off its thread, gripped or not, the turn counted so far and the turn needed, "
    "in degrees, in the entry's label); vision.get_scene_graph(['place:<instrument>:<slot>']) = an instrument slot's rest point, "
    "as for 'place:<place>:<position>'. vision.key_xyz("
    "'<instrument>:<key>', T_world_base, camera=None) = a panel key's face centre (xyz), press_axis (unit, into the panel; face_normal "
    "= -press_axis), footprint size, travel, kind (a key that moves, one half of a rocker switch such as 'fan_switch@on', or a touch "
    "zone that does not move) and the nearest other key of the panel. pose_source is 'truth'; the camera argument of part_xyz / key_xyz "
    "is accepted and not needed. These tools use no detector call.")
TRUTH_NOISE = ("NOISE (truth mode): the place and part tools add random errors of the size measured for the detector: bind_object "
               "x-y (a few mm in the wrist camera, about 1 cm in the scene camera) and sometimes detected False; part_state values "
               "(a few mm / a few hundredths of a rad).")
CAMERAS = ("Cameras: {cams}. The 'scene' camera stands on a fixed post at the station and is aimed at that station's "
           "main working area: it does NOT move with the base (after a base move it still looks at the same place, and "
           "obs['cameras'] gives its pose in the new action frame). The 'wrist' camera is fixed to the hand and moves with "
           "it. Vision returns only bodies inside the view of the camera whose pose you pass; a named object outside both "
           "views is simply not in the reply. Stations are long (tens of metres): obs['base']['stations'][station]['spots'] "
           "lists the layout's standing spots on the robot line (name -> u_m; names say what each spot faces, e.g. "
           "'at_<instrument or storage unit>'); the robot does not know which spot is next to an object that it cannot "
           "see.")
BACKEND = {
    "mock": ("BACKEND: a CPU kinematic MOCK of the host (boxes, a reach sphere, a contact-close grasp, seeded slips "
             "and stalls), not physics. Use it to test code paths only."),
    "isaac": "BACKEND: Isaac Lab physics (CPU PhysX) from the recorded gold state just before this step.",
    # 12-12 (EF-3d): a verb of a whole-task run (rua.wholetask.verb_session) runs on the live scene; nothing is reset or restored
    "isaac_live": ("BACKEND: Isaac Lab physics (CPU PhysX) on the live scene of a whole-task run: this step starts from the scene exactly "
                   "as the run's earlier steps left it (nothing is reset or restored; objects may stand off their recorded places, "
                   "lie tipped over or still be in the hand)."),
}


# 12-17 (manual an earlier check): numbers of the primitives, the checks and the host that the text states (rua/tests/test_manual_1217.py keeps each
# equal to the code's own constant, or to the literal in the code's source)
PRESS_KEY_FRAC, PRESS_KEY_LATERAL_MM, PRESS_HOLD_FRAC = 0.5, 4.0, 0.9      # gestures._press_post (the build's Matterix) / checks.PressWatch
TIP_KNOCK_DEG, KNOCK_MOVE_MM, KNOCK_TILT_DEG, TOUCH_MARGIN_M, CAP_FLOOR_Z_M = 30.0, 5.0, 5.0, 0.02, 0.30      # checks
PLACE_RULE_TILT_DEG = 15.0   # the build's executor where(): a container tilted more than this is not 'at' a place
POUR_DROP_ML = 0.1           # the build's pour_check.DROP_ML


def check_text(verb_class, body=None) -> str:
    """The success rule of a class as the model reads it, in the words of a body (default rua.bodies.DEFAULT; a sentence with no
    true wording for that body left out) with the code's numbers filled in."""
    return _SK.success_text(verb_class, body).format(pk_frac=PRESS_KEY_FRAC * 100, pk_lat=PRESS_KEY_LATERAL_MM, pk_hold=PRESS_HOLD_FRAC * 100,
                                     capz=CAP_FLOOR_Z_M, tip=TIP_KNOCK_DEG, loc_tilt=PLACE_RULE_TILT_DEG, drop=POUR_DROP_ML)


def collateral_text(info=None, live=False) -> str:
    """What else is judged.  The two rules of the 12-14 'sync' part (only what the robot touched counts; the thing held at the start)
    are stated only when the host says that part is on in its build (info['collateral_rule'])."""
    if live:
        return COLLATERAL_LIVE
    sync = bool(((info or {}).get("collateral_rule") or {}).get("sync"))
    return COLLATERAL.format(tip=TIP_KNOCK_DEG, kmm=KNOCK_MOVE_MM, ktilt=KNOCK_TILT_DEG, loc_tilt=PLACE_RULE_TILT_DEG,
                             touch=COLLATERAL_TOUCH.format(touch_mm=TOUCH_MARGIN_M * 1e3) if sync else "",
                             held=COLLATERAL_HELD.format(tip=TIP_KNOCK_DEG) if sync else "")


def body_name(info) -> str:
    """The body the host's info names (rua.bodies.current: info['body'], else the default body)."""
    return _BODIES.current(info).__name__.rsplit(".", 1)[-1]


def success_rule_text(verb_class, info=None, live=False) -> str:
    """12-19 (xh body): the step's success rule in the words of the body the info names + the collateral rule: rua.host2.manual.
    success_rule (its body terms, sentences with no true wording for that body withheld) - the same text /rua/x/manual serves.
    rua.host2.manual needs the standard library only (imported here, late)."""
    coll = collateral_text(info, live=live)
    body = body_name(info)
    from ..host2 import manual as _MAN

    kept, _withheld = _MAN.success_rule(verb_class, body)
    return (kept + " " + coll) if kept else coll


def describe(info, *, backend, frame_mode, perception_mode, verb_class=None, instruction=None, stations=None, carry=None,
             places=False, parts=False, obstacles=False, truth_tools=False, noise=None, whole_task=False):
    parts_tools = bool(parts)      # 12-06: the keyword is a flag; the name 'parts' is the list of text parts below
    if whole_task and backend == "isaac":          # 12-12 (EF-3d): the live scene, not the recorded gold state
        backend = "isaac_live"
    cams = ", ".join(f"'{n}' {c.get('width')}x{c.get('height')} ({c.get('mount', '?')})"
                     for n, c in (info.get("cameras") or {}).items()) or "none"
    # 12-17 (body packs): what the model is told about the robot itself - the body, the action frame, the TCP, the controls, the
    # outcomes and the contact rule - is the body's own text (rua/bodies/<body>/manual.py)
    man = _BODIES.current(info).manual
    kw = {"carry": carry} if "carry" in inspect.signature(man.parts).parameters else {}   # 12-19: the two-handed manuals take no carry
    parts = [BACKEND.get(backend, f"BACKEND: {backend}"), *man.parts(info, backend=backend, **kw),
             CAMERAS.format(cams=cams), FRAMES.get(frame_mode, f"Frame mode {frame_mode}."),
             PERCEPTION.get(perception_mode, f"Perception mode {perception_mode}.")]
    if places and perception_mode == "detector":
        parts.append(PLACES_DETECTOR)
        if parts_tools:
            parts.append(PARTS_DETECTOR)
        if obstacles:
            parts.append(OBSTACLES_DETECTOR)
    if truth_tools and perception_mode == "truth":    # 12-07: --truth-tools (plumbing); default off
        parts.append(PLACES_TRUTH)
        if parts_tools:
            parts.append(PARTS_TRUTH)
        if noise not in (None, "none"):
            parts.append(TRUTH_NOISE)
    if obstacles and perception_mode == "truth":
        parts.append(OBSTACLES_TRUTH)
    if verb_class in CHECKS:
        parts.append(success_rule_text(verb_class, info, live=backend == "isaac_live"))
    if stations:
        parts.append("Stations: " + ", ".join(f"{k} u in {v.get('u_range')}" for k, v in stations.items()) + ".")
    if instruction:
        parts.append(f"This step: {instruction}")
    parts.append("There is no base policy (no 'policy' control) and no scripted grasp / gesture primitive: your code "
                 "drives the primitives above.")
    return "\n\n".join(parts)
