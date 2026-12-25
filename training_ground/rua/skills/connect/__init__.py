"""Skill pack: connect - Connect a tube.  A tube end ends seated on each named port.

The card only (standard library); the pack's parts are the other files of this folder (rua/skills/_base.py says which).
"""
from .._base import SkillPack

PACK = SkillPack(
    name='connect',
    title='Connect a tube',
    does=(
        'A tube end ends seated on each named port.'),
    chemlab=('robot connect',),
    needs=('reach', 'grasp'),
    primitives=('move', 'gripper'),
    # the success rule the model reads (rua.xh.facts.check_text fills in the judge's numbers); every sentence must be true of judge.py
    success=(
        'Success: a tube end is seated on each named port that has a port body in the scene (NOT_SEATED), nothing is '
        'in the hand (STILL_HELD) and no tube end was newly seated on another port (WRONG_PORT). A tube end left '
        'lying away from its rest place does not fail a step whose ports are all seated; it is only named '
        '(STUB_LOOSE) when the step failed anyway.'),
    codes=('NOT_SEATED', 'STILL_HELD', 'WRONG_PORT', 'STUB_LOOSE', 'NOT_HOSTED'),
    scene_modules=('rua.isaac.plugin_rua',),
)
