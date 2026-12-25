"""Skill pack: pick - Pick up.  A named container or item ends up held in the hand.

The card only (standard library); the pack's parts are the other files of this folder (rua/skills/_base.py says which).
"""
from .. import _in_hand as IH
from .. import _spill as SP
from .._base import SkillPack

PACK = SkillPack(
    name='pick',
    title='Pick up',
    does=(
        'A named container or item ends up held in the hand.'),
    chemlab=('robot pick',),
    needs=('reach', 'grasp'),
    primitives=('move', 'gripper'),
    # the success rule the model reads (rua.xh.facts.check_text fills in the judge's numbers); every sentence must be true of judge.py
    # ${...}: a body term (rua/skills/_terms.py; the words come from rua/bodies/<body>/terms.py)
    success=(
        (IH.RULE["pick"] if IH.STEADY else "Success: after 'done' and a 0.5 s hold with ${still_hold}, the named object is ${pick_held}.") + (SP.RULE if SP.ON else "")),
    codes=('PICK_FAILED',) + (('SPILLS',) if SP.ON else ()),
    scene_modules=('rua.isaac.boat_rua', 'rua.isaac.tongs_rua'),
    variants=(
        ('tweezers', (
            'an item the scene moves with tweezers (a weighing boat): the hand holds the tweezers, actuate() '
            'squeezes the tips'), 'rua.isaac.boat_rua'),
        ('tongs', (
            'a vessel at a furnace slot: the hand holds the tongs, actuate() closes the jaws'), 'rua.isaac.tongs_rua'),
    ),
    body_notes=(
        "The tool variants are what the scene's own scripted steps use for these items; whether a hand with fingers "
        'needs them is decided per body, not here.'),
)
