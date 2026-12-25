"""Skill pack: base - Go to a station.  The robot stands at the named station, still holding what it held.

The card only (standard library); the pack's parts are the other files of this folder (rua/skills/_base.py says which).
"""
from .._base import SkillPack

PACK = SkillPack(
    name='base',
    title='Go to a station',
    does=(
        'The robot stands at the named station, still holding what it held.'),
    chemlab=('robot goto',),
    needs=('relocate',),
    primitives=('move', 'base'),
    # the success rule the model reads (rua.xh.facts.check_text fills in the judge's numbers); every sentence must be true of judge.py
    success=(
        'Success: the robot stands at the named station (any spot on its line) and what the hand held at the start '
        'is still held.'),
    codes=('NOT_AT_STATION', 'CARRY_LOST'),
    body_notes=(
        'Today the base is relocated kinematically along a station line (no driving, no collision check on the way); '
        'a mobile body would drive.'),
)
