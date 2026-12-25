"""Skill pack: door - Open / close a door, drawer or lid.  A named door, drawer, lid or sash of an instrument ends at the asked travel.

The card only (standard library); the pack's parts are the other files of this folder (rua/skills/_base.py says which).
"""
from .._base import SkillPack

PACK = SkillPack(
    name='door',
    title='Open / close a door, drawer or lid',
    does=(
        'A named door, drawer, lid or sash of an instrument ends at the asked travel.'),
    chemlab=("instrument door / lid operation (gesture kind 'slide' or 'swing' on a door-like joint)",),
    needs=('reach', 'grasp', 'arc_follow'),
    primitives=('move', 'gripper', 'turn'),
    # the success rule the model reads (rua.xh.facts.check_text fills in the judge's numbers); every sentence must be true of judge.py
    success=(
        'Success: the named door / drawer / lid joint is within tolerance of the target travel, read after a 0.5 s hold: '
        '0.06 rad or 6 mm, unless the step names another; a hinged part to be shut within 0.02 rad (1.1 deg) of shut (DOOR_SHORT, DOOR_OVER). '
        'A part to be opened must have been moved toward open in this step (NOT_OPENED: it stood open when the step began).'),
    codes=('DOOR_SHORT', 'DOOR_OVER', 'NOT_OPENED'),
)
