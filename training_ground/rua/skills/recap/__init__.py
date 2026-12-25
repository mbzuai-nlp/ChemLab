"""Skill pack: recap - Screw a cap back on.  A container's screw cap ends on its thread again, with the container still standing where it stood.

The card only (standard library); the pack's parts are the other files of this folder (rua/skills/_base.py says which).
"""
from .. import _in_hand as IH
from .. import _on_its_own as OO
from .. import _place_end as PE
from .. import _recap_spill as RS
from rua.host2 import not_opened as NO
from .._base import SkillPack

PACK = SkillPack(
    name='recap',
    title='Screw a cap back on',
    does=(
        "A container's screw cap ends on its thread again, with the container still standing where it stood."),
    chemlab=('robot recap',),
    needs=('reach', 'grasp', 'wrist_turn'),
    primitives=('move', 'gripper', 'turn'),
    # the success rule the model reads (rua.xh.facts.check_text fills in the judge's numbers); every sentence must be true of judge.py
    success=(
        "Success: the container's cap is on its thread (else CAP_OFF), the container is out of the hand "
        '(STILL_HELD), tilted no more than {tip:.0f} deg (TIPPED) and ' + PE.AT + ' '
        '(CONTAINER_MOVED, as for uncap' + (PE.READ and '; ' + PE.READ) + '). The cap must have been screwed on in this step (WAS_ON: it was on its thread all along). '
        'NO_CAP: the container has no screw cap in this scene.' + (IH.RULE["recap"] if IH.on("recap") else "") + (RS.RULE if RS.ON else "") + OO.RULE + NO.rule("recap")),
    codes=('CAP_OFF', 'STILL_HELD', 'TIPPED', 'CONTAINER_MOVED', 'WAS_ON', 'NO_CAP') + (('SPILLS',) if RS.ON else ()) + OO.CODES,
    one_hand_today=(
        "As for uncap: the container is not held by a second hand; a decapping clamp's own drive holds it where "
        'there is one.'),
)
