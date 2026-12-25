"""Skill pack: regulator - Set a pressure regulator.  A gas cylinder regulator's adjusting knob ends turned in the asked sense.

The card only (standard library); the pack's parts are the other files of this folder (rua/skills/_base.py says which).
"""
from .._base import SkillPack
from . import pressure as PR                                    # (HOST2_REG_PRESSURE)

PACK = SkillPack(
    name='regulator',
    title='Set a pressure regulator',
    does=(
        "A gas cylinder regulator's adjusting knob ends turned in the asked sense."),
    chemlab=('robot regulator',),
    needs=('reach', 'grasp', 'wrist_turn'),
    primitives=('move', 'gripper', 'turn'),
    # the success rule the model reads (rua.xh.facts.check_text fills in the judge's numbers); every sentence must be true of judge.py
    success=PR.rule() or (
        "Success: the regulator's adjusting knob turned at least 72 deg in the asked sense (pressure up = clockwise "
        'seen from the front) since the step began, measured on its joint (TURN_SHORT; WRONG_WAY: more than 5 deg '
        'the other way; NO_PART: the cylinder has no such part in this scene).'),
    codes=('TURN_SHORT', 'WRONG_WAY', 'NO_PART') + (('TURNED_PAST',) if PR.MODE else ()),
)
