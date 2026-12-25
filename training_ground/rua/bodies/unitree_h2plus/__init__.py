"""Body pack: Unitree H2 Plus - a biped humanoid with a three-axis waist, two seven-joint arms and two five-finger hands of 22
joints each.  First version: the pelvis is held by the simulator (no balance controller, no walking) through five virtual
driven joints (x, y, z, yaw, pitch), so it moves with velocity and can lean from the hips with the feet flat in place; a balance rule on the centre of mass and a 'base' relocation carried by that
hold stand in.  Its text for the model is manual.py, its numbers spec.py, its code session.py
(registered in rua/bodies/__init__.py and run by the host rua/host2, see its bodies.py).  What it offers is what checks/primitives_check.py verified in the simulator
(checks/primitives_result.json; rua/tests/test_body_unitree_h2plus.py ties the two together)."""
from .. import _base
from .._twohand import contract as _contract

BODY = _base.Body(
    name="unitree_h2plus",
    title="Unitree H2 Plus humanoid (pelvis held), two five-finger hands, relocated base",
    arms=2,
    hand="five-finger hand with 22 joints (thumb 5, index / middle / ring 4, little finger 5); shapes open, power, pinch, tripod, "
         "lateral, point, hook, or single finger joints; holds by friction only",
    base="the simulator's hold lifts the robot 10 mm and carries it along a speed profile (0.25 m/s, 0.5 m/s2) to (u, v, yaw) on a station's "
         "line - no walking, no collision check on the way; arms must be tucked (the tuck control)",
    offers=("reach", "grasp", "fingertip_push", "wrist_turn", "tilt_carry", "relocate", "two_hands", "arc_follow", "planar_swirl", "tool_use"),
    symbolic=("tool_actuate",),
    lacks=("tool_thin", "in_hand", "squeeze"),
    primitives=tuple(_contract.CONTROLS),
    code={"primitives, state, contact and balance rules": "rua.bodies.unitree_h2plus.session", "numbers": "rua.bodies.unitree_h2plus.spec",
          "action contract (fields, bounds, caps)": "rua.bodies._twohand.contract", "what the model is told": "rua.bodies.unitree_h2plus.manual",
          "robot model and gains": "rua.bodies.unitree_h2plus.sim.cfg", "URDF kinematics": "rua.bodies.unitree_h2plus.model.kin",
          "simulator checks": "rua.bodies.unitree_h2plus.checks.primitives_check"},
    notes=("offers = verified in the simulator on the test scene (re-recorded 12-19 with the toes at the body's standing distance, 0.14 m, from the bench; checks/primitives_result.json): reach (move), grasp (power grasp of "
           "100 ml / 250 ml / 1 l bottles from the side, tripod and pinch from above), fingertip_push (press on a sprung button), wrist_turn and "
           "tilt_carry (turn with a held bottle, and an empty-hand turn about the vertical: no cap or knob was in the scene), relocate (base, "
           "empty-handed and with a bottle held in a power or a tripod grasp: it stays in the hand within 0.1 mm), two_hands (move_both carrying a "
           "1 kg crate; one hand holding in place while the other reaches).  reach includes the lean from the hips (posture lean_deg up to 90: the "
           "waist's 30 deg, then the pelvis pitched up to 60 deg by the hold with the legs following), which brought a key 0.733 m behind the bench "
           "front and 0.03 m above its top into reach from a stance 0.08 m from the bench (from 0.14 m only a horizontal push reached it), and move / move_both take speed_m_s (0.02 - 0.30 m/s).  arc_follow (a gripped bar handle: a door by one turn about its hinge axis, a drawer and a "
           "2 kg friction-held sash by one straight move each way with no hand command in between - the sash strokes end 'stopped / load' about 9 mm "
           "short under 41 - 42 N), planar_swirl (250 ml bottle, 5 circles of 20 mm radius by chains of moves, with or without the orientation given: "
           "0.73 turns/s at 8 moves per circle, 0.98 at 4) and tool_use (pipette in a tripod grip: tip to a point in a beaker within 1 mm, held 2 s, "
           "put back) were verified on test props, one run each.  lacks: tool_thin is not dependable from a rest as low as the lab's (0.0252 m) - the lateral "
           "grip that works from a 0.16 m high block (tip to a point within 2 mm, a 30 mm drag on the bench gave 28.9 mm, put back) reaches 0.09 m "
           "below the tool, and a tripod grip from above lifted the spatula there, lost it when the hand turned it tip down in the check that stood 0.06 m from the bench (12-18) and "
           "carried it through in the check at 0.14 m (12-19); in_hand and squeeze "
           "were not tested (not verified, not 'cannot').  A pipette's push button could not be pressed with the thumb of the holding hand (0.2 of "
           "10 mm).  tool_actuate is symbolic by the contract (the scene's tool rule draws / releases); since 12-21 actuate makes a real thumb "
           "stroke of the holding hand (session.thumb_stroke), unit-tested, not yet run in a check.  The hand interface's grasp point (grasp_w) "
           "is session.grip_centre since 12-21 (the pads' centre from the live finger poses).  grasp, fingertip_push, wrist_turn and tilt_carry were run with either hand.  The grasp point of "
           "model/kin.py and model/reach_envelope.json is an older one (0.040 m nearer the wrist): see the notes at the top of both."),
)
