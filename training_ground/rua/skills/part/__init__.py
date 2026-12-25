"""Skill pack: part - Move an instrument part.  A named moving part of an instrument (tray, lift, basket, rotor ...) ends at the asked joint value.

The card only (standard library); the pack's parts are the other files of this folder (rua/skills/_base.py says which).
"""
from .._base import SkillPack

PACK = SkillPack(
    name='part',
    title='Move an instrument part',
    does=(
        'A named moving part of an instrument (tray, lift, basket, rotor ...) ends at the asked joint value.'),
    chemlab=("instrument part operation (gesture kind 'slide' or 'swing' on a joint that is neither door-like nor a knob)",),
    needs=('reach', 'grasp', 'arc_follow'),
    primitives=('move', 'gripper', 'turn'),
    # the success rule the model reads (rua.xh.facts.check_text fills in the judge's numbers); every sentence must be true of judge.py
    success=(
        "Success: the named moving part's joint is within tolerance of the asked value, read after a 0.5 s hold."),
    codes=('PART_SHORT', 'PART_OVER'),
)
