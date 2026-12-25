"""Skill pack: scrape - Scrape a solid.  The asked amount of solid goes from the source to the target, spoonful by spoonful, and the spatula ends back in its stand.

The card only (standard library); the pack's parts are the other files of this folder (rua/skills/_base.py says which).
"""
from .._base import SkillPack
from .. import _on_its_own as OO
from rua.host2 import not_opened as NO

PACK = SkillPack(
    name='scrape',
    title='Scrape a solid',
    does=(
        'The asked amount of solid goes from the source to the target, spoonful by spoonful, and the spatula ends '
        'back in its stand.'),
    chemlab=('robot scrape',),
    needs=('reach', 'grasp', 'tool_thin', 'tool_actuate'),
    primitives=('move', 'gripper', 'actuate'),
    # the success rule the model reads (rua.xh.facts.check_text fills in the judge's numbers); every sentence must be true of judge.py
    success=(
        "Success: every planned spoonful was scooped at the source's work point and tipped out at the target's, in "
        'order, nothing spilled or dropped, the spatula back in its stand and out of the hand. NO_TOOL_PLAN: the '
        "scene could not lay out this step's tool work (the step's facts then say the tool is not available): the "
        'step fails whatever is done.' + OO.RULE_FROM + NO.rule("scrape")),
    codes=('TOOL_NOT_TAKEN', 'STROKES_SHORT', 'SPILLED', 'TOOL_DROPPED', 'TOOL_NOT_RETURNED', 'NO_TOOL_PLAN', 'NOT_HOSTED') + OO.CODES_FROM,
    scene_modules=('rua.isaac.tool_rua',),
    one_hand_today=(
        'The scoop and the tipping-out are symbolic (actuate) while the arm holds still at the work point.'),
    body_notes=(
        'A body with a wrist-and-finger scoop motion would do it physically; the judge stays.'),
)
