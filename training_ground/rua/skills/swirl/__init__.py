"""Skill pack: swirl - Swirl.  A container is swirled in the hand and ends where the step says.

The card only (standard library); the pack's parts are the other files of this folder (rua/skills/_base.py says which).
"""
from .. import _in_hand as IH
from .. import _on_its_own as OO
from rua.host2 import not_opened as NO
from .._base import SkillPack

PACK = SkillPack(
    name='swirl',
    title='Swirl',
    does=(
        'A container is swirled in the hand and ends where the step says.'),
    chemlab=('robot swirl',),
    needs=('reach', 'grasp', 'planar_swirl'),
    primitives=('move', 'gripper'),
    # the success rule the model reads (rua.xh.facts.check_text fills in the judge's numbers); every sentence must be true of judge.py
    success=(
        'Success: the container was swirled in the hand (its horizontal direction of travel turned at least two full '
        'turns, the path at least 10 mm across, tilt under 20 deg) and is then where the step says (still in the '
        'hand, or back where it stood, upright and out of the hand).' + (IH.RULE["swirl"] if IH.on("swirl") else "") + OO.RULE + NO.rule("swirl")),
    codes=('NOT_SWIRLED', 'TILTED', 'DROPPED', 'NOT_BACK', 'STILL_HELD') + OO.CODES,
)
