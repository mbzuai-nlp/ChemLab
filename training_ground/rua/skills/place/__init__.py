"""Skill pack: place - Put down.  The held container or item ends up out of the hand, resting where the step names, in its rest orientation.

The card only (standard library); the pack's parts are the other files of this folder (rua/skills/_base.py says which).
"""
from .. import _in_hand as IH
from .. import _on_its_own as OO
from rua.host2 import not_opened as NO
from .. import _spill as SP
from ...host2 import let_fall as LF
from ...host2 import true_seat as TS
from .._base import SkillPack

PACK = SkillPack(
    name='place',
    title='Put down',
    does=(
        'The held container or item ends up out of the hand, resting where the step names, in its rest orientation.'),
    chemlab=('robot place',),
    needs=('reach', 'grasp'),
    primitives=('move', 'gripper'),
    # the success rule the model reads (rua.xh.facts.check_text fills in the judge's numbers); every sentence must be true of judge.py
    success=(
        "Success: the object is out of the hand and resting at the place the target names, within that place's own "
        "position tolerance (the step's facts give it in mm), in its rest orientation (within 15 deg; upright for a "
        'container that stands). MISPLACED: set down outside that tolerance - also when the target is still the '
        'nearest place - or not in its rest orientation; STILL_HELD; DROPPED (on the floor); TOPPLED (lying on its '
        'side on a surface).' + (TS.rule() if TS.on() else "") + LF.place_rule() + (SP.RULE if SP.ON else "") + (IH.RULE["place"] if IH.STEADY else "") + OO.RULE + NO.rule("place")),
    codes=('MISPLACED', 'DROPPED', 'STILL_HELD', 'TOPPLED') + (('SPILLS',) if SP.ON else ()) + OO.CODES,
    scene_modules=('rua.isaac.boat_rua', 'rua.isaac.tongs_rua'),
    variants=(
        ('tweezers', (
            'an item the scene moves with tweezers'), 'rua.isaac.boat_rua'),
        ('tongs', (
            'a vessel into a furnace slot'), 'rua.isaac.tongs_rua'),
        ('clamp', (
            "into a decapping clamp: the clamp's own drive closes when the container arrives on the seat"), 'rua.episode.EpisodeBase._clamp_auto'),
    ),
    body_notes=(
        "The tool variants are what the scene's own scripted steps use for these items; whether a hand with fingers "
        'needs them is decided per body, not here.'),
)
