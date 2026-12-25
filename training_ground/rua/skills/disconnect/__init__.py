"""Skill pack: disconnect - Disconnect a tube.  The tube end seated on the named port ends off it and back at its rest place.

The card only (standard library); the pack's parts are the other files of this folder (rua/skills/_base.py says which).
"""
from .._base import SkillPack

PACK = SkillPack(
    name='disconnect',
    title='Disconnect a tube',
    does=(
        'The tube end seated on the named port ends off it and back at its rest place.'),
    chemlab=('robot disconnect',),
    needs=('reach', 'grasp'),
    primitives=('move', 'gripper'),
    # the success rule the model reads (rua.xh.facts.check_text fills in the judge's numbers); every sentence must be true of judge.py
    success=(
        'Success: the tube end seated on the named port at the start is off it, out of the hand and back at its rest '
        'place.'),
    codes=('STILL_SEATED', 'STILL_HELD', 'STUB_LOOSE', 'NOT_HOSTED'),
    scene_modules=('rua.isaac.plugin_rua',),
)
