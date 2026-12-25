"""Body pack: Unitree G1-D (wheeled chassis, lifting column, waist that leans and turns) with two Dex3-1 three-finger hands, driven
through the two-handed action contract (rua/bodies/_twohand/contract.py).

    spec.py      SPEC and every number (URDF / mesh / ours / measured)
    kin.py       the URDF kinematics the session plans with
    session.py   the robot in an Isaac Lab scene: act(action) -> {"outcome", "state"}, observe()
    manual.py    what the model is told
    checks/      primitives_check.py + primitives_result.json: what was run in the simulator

Registered in rua/bodies/__init__.py (the default body) and run by the host rua/host2 (HandBody classes in its bodies.py).  BODY lists an ability under `offers` only when
checks/primitives_result.json shows it done physically; what was built but not shown on an object is named in `notes`.
"""
from .. import _base
from .._twohand import contract

BODY = _base.Body(
    name="unitree_g1d_dex3",
    title="Unitree G1-D (wheeled base, lifting column, 2-axis waist) + two Dex3-1 three-finger hands",
    arms=2,
    hand="Dex3-1: three fingers (thumb 3 joints, index 2, middle 2), 7 joints a hand; power grasp against the palm and a thumb-to-two-finger pinch",
    base=("carried as in Unitree's own simulation of this robot (unitree_sim_isaaclab): it hovers 3 mm above the floor, is held level and at "
          "its place, does not tip and cannot be pushed away by the arms; it turns on the spot and drives straight along a station's line "
          "(not driven by its wheels); an obstacle stops it; arms tucked first (tuck), one hand may hold an object in the carry pose"),
    # reach: section a;  grasp: d (three bottles lifted, held 5 s, carried 0.30 m, set down; pinch from above);  fingertip_push: g;
    # wrist_turn + tilt_carry: h (a gripped bottle turned 90 deg about the hand's long axis and back);  two_hands: b (one hand holds,
    # the other works with the whole body), e (a tray carried on both open palms) and o (a crate gripped by a pinch of each hand on its end
    # walls: lifted, carried, set down, both hands holding);  relocate: i (empty) and m (a held bottle stays held), after tuck (l).
    # arc_follow: q and t (a bar handle gripped by a pinch: a hinged door opened 90 deg and closed, a drawer 0.30 m, a sash 0.46 m, right
    # hand; t = each 3 times, a control that ends with a factual stop issued again, at most 3 issues an operation: all 3 / 3, 12-19);
    # planar_swirl: r (a 500 mL bottle round a 20 mm circle as straight moves, at 0.46 turns a second at most).
    offers=("reach", "grasp", "fingertip_push", "wrist_turn", "tilt_carry", "two_hands", "relocate", "arc_follow", "planar_swirl", "tool_use"),
    symbolic=("tool_actuate",),
    lacks=("in_hand", "squeeze", "tool_thin"),
    primitives=tuple(contract.CONTROLS),
    code={"primitives + state the model reads": "rua.bodies.unitree_g1d_dex3.session", "numbers": "rua.bodies.unitree_g1d_dex3.spec",
          "kinematics": "rua.bodies.unitree_g1d_dex3.kin", "action contract (fields, bounds, caps)": "rua.bodies._twohand.contract",
          "what the model is told": "rua.bodies.unitree_g1d_dex3.manual", "simulator check": "rua.bodies.unitree_g1d_dex3.checks.primitives_check"},
    notes=("arc_follow is back under offers (12-19) with the carried base: the door (one turn, and moves along the arc), the drawer and the "
           "sash were each opened and closed 3 times and every operation ended with the panel at its end (check section t). The rule there: "
           "a control that ends with a factual stop is issued again, at most 3 issues an operation. One operation of the 24 needed it - "
           "closing the drawer stopped once on a 39 N contact on the middle finger against the drawer and the same move given again shut it "
           "(the same stop as in the single run of section q). "
           "tool_actuate is symbolic by the contract (the scene's tool rule draws / releases); since 12-21 actuate makes a real thumb stroke of the holding hand (session.thumb_stroke), not yet run in a check. "
           "tool_use (check section s): a pipette was taken from a stand by a pinch on its handle, its tip held inside "
           "a beaker's opening and the pipette put back. tool_thin is NOT under offers: a flat spatula (9 x 3.5 mm) was not picked up "
           "in three placements - the pinch closed without holding it. Neither tool can be taken lying flat on the bench. arc_follow: one turn "
           "about the hinge axis or moves along the arc with the hand's yaw following; fixtures are test props, right hand only, and the "
           "robot has to stand where the whole path is reachable. planar_swirl: the circle is a chain of straight moves that each start and "
           "end at rest, so 1 turn a second is not reached (0.46 measured); a faster swirl needs a new control. "
           "wrist_turn rests on a gripped bottle turned 90 deg "
           "about the hand's long axis; no cap or knob that resists was tried, and one stroke is limited to what the wrist allows (about "
           "the vertical with the fingers down: 40 and 72 deg were measured). in_hand and squeeze are not built. two_hands: the gripped crate "
           "was carried level only as far as the arms allow from one place (see the manual's move_both), a waist turn "
           "carries it further but tilts it with the leaning torso, and the base does not move with something in both hands. relocate: "
           "with a bottle in one hand only; the pushed chassis ('glide', before 12-18), writing the chassis pose ('relocate') and wheel "
           "driving ('drive') stay in the code, none is what the body ships with."),
)
