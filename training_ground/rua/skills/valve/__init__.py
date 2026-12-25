"""Skill pack: valve - Open / close a cylinder valve.  A gas cylinder's valve handwheel ends turned in the asked sense.

The card only (standard library); the pack's parts are the other files of this folder (rua/skills/_base.py says which).
"""
import os

from .._base import SkillPack

SHUT = "4" if os.environ.get("HOST2_VALVE_SHUT4", "0") == "1" else "5"   # judge.SHUT_RAD in degrees (this file is the card only)

PACK = SkillPack(
    name='valve',
    title='Open / close a cylinder valve',
    does=(
        "A gas cylinder's valve handwheel ends turned in the asked sense."),
    chemlab=('robot valve',),
    needs=('reach', 'grasp', 'wrist_turn'),
    primitives=('move', 'gripper', 'turn'),
    # the success rule the model reads (rua.xh.facts.check_text fills in the judge's numbers); every sentence must be true of judge.py
    success=(
        "Success: to open, the cylinder's valve handwheel turned at least 72 deg counter-clockwise (seen from above) since the "
        f'step began (TURN_SHORT); to close, it ends within {SHUT} deg of its closed stop, 0 deg, however far it has to turn clockwise '
        '(NOT_SHUT). Measured on its joint (WRONG_WAY: more than 5 deg the other way; NO_PART: the cylinder has no such part in this scene).'),
    codes=('TURN_SHORT', 'NOT_SHUT', 'WRONG_WAY', 'NO_PART'),
)
