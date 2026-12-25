"""Skill pack: pipette - Pipette.  The asked volume goes from the source to the target, stroke by stroke, and the pipette ends back in its stand.

The card only (standard library); the pack's parts are the other files of this folder (rua/skills/_base.py says which).
"""
from .._base import SkillPack
from .. import _on_its_own as OO
from rua.host2 import not_opened as NO
from . import level as LV                                       # (HOST2_DRAW_LEVEL)

PACK = SkillPack(
    name='pipette',
    title='Pipette',
    does=(
        'The asked volume goes from the source to the target, stroke by stroke, and the pipette ends back in its '
        'stand.'),
    chemlab=('robot pipette',),
    needs=('reach', 'grasp', 'tool_use', 'tool_actuate'),
    primitives=('move', 'gripper', 'actuate'),
    # the success rule the model reads (rua.xh.facts.check_text fills in the judge's numbers); every sentence must be true of judge.py
    success=(
        "Success: every planned stroke was drawn at the source's work point and released at the target's, in order, "
        'nothing spilled or dropped, the pipette back in its stand and out of the hand. NO_TOOL_PLAN: the scene '
        "could not lay out this step's tool work (the step's facts then say the tool is not available): the step "
        "fails whatever is done. (12-13 SY) Into a syringe hanging in a syringe stand's clamp (the scene's syringe "
        "draw): the hand pulled the plunger's disc by the planned travel (within 3 mm) with the needle in the "
        'liquid, ${syringe_off_disc}, the syringe still in the clamp and out of the hand.' + LV.RULE + OO.RULE_FROM + NO.rule("pipette")),
    codes=('TOOL_NOT_TAKEN', 'STROKES_SHORT', 'SPILLED', 'TOOL_DROPPED', 'TOOL_NOT_RETURNED', 'NO_TOOL_PLAN', 'NOT_HOSTED') + OO.CODES_FROM,
    scene_modules=('rua.isaac.tool_rua', 'rua.isaac.syringe_rua'),
    variants=(
        ('syringe draw', (
            "the target is a syringe hanging in a stand's clamp: the hand pulls the plunger's disc"), 'rua.isaac.syringe_rua'),
    ),
    one_hand_today=(
        'A person presses the plunger with the thumb of the holding hand. Here actuate() draws / releases '
        'symbolically while the arm holds still: the scene checks that the tip is at the work point.'),
    body_notes=(
        'A body whose hand can work the plunger would do the draw / release physically; the judge (strokes at the '
        'work points, nothing spilled, tool returned) stays.'),
)
