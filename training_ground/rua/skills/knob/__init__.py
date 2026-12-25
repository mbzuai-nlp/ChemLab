"""Skill pack: knob - Turn a knob.  A named knob or dial of an instrument ends at the asked value.

The card only (standard library); the pack's parts are the other files of this folder (rua/skills/_base.py says which).
"""
from .._base import SkillPack

PACK = SkillPack(
    name='knob',
    title='Turn a knob',
    does=(
        'A named knob or dial of an instrument ends at the asked value.'),
    chemlab=('instrument knob / dial operation (gesture on a joint named knob or dial)',),
    needs=('reach', 'grasp', 'wrist_turn'),
    primitives=('move', 'gripper', 'turn'),
    # the success rule the model reads (rua.xh.facts.check_text fills in the judge's numbers); every sentence must be true of judge.py
    success=(
        "Success: the named knob's joint is within tolerance of the asked value, read after a 0.5 s hold."),
    codes=('PART_SHORT', 'PART_OVER'),
)
