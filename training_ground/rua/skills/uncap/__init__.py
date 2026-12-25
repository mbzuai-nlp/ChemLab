"""Skill pack: uncap - Unscrew a cap.  A container's screw cap ends off its thread, put down, with the container still standing where it stood.

The card only (standard library); the pack's parts are the other files of this folder (rua/skills/_base.py says which).
"""
from .. import _in_hand as IH
from .. import _on_its_own as OO
from .. import _place_end as PE
from rua.host2 import not_opened as NO
from .. import _spill as SP
from .._base import SkillPack

PACK = SkillPack(
    name='uncap',
    title='Unscrew a cap',
    does=(
        "A container's screw cap ends off its thread, put down, with the container still standing where it stood."),
    chemlab=('robot uncap',),
    needs=('reach', 'grasp', 'wrist_turn'),
    primitives=('move', 'gripper', 'turn'),
    # the success rule the model reads (rua.xh.facts.check_text fills in the judge's numbers); every sentence must be true of judge.py
    success=(
        "Success: the container's cap is off its thread (else CAP_ON), not on the floor (its body not lower than "
        '{capz:.2f} m, world z; CAP_DROPPED) and out of the hand (CAP_IN_HAND' + ("" if IH.on("uncap") else ': ${cap_in_hand}') + ') and '
        "no longer on the container's mouth (CAP_ON_MOUTH: lying there loose does not open it), "
        'and the container is tilted no more than {tip:.0f} '
        "deg (TIPPED), out of the hand and " + PE.AT + " (CONTAINER_MOVED: " + (PE.READ and PE.READ + "; ") + "the lab's place rule "
        'names another place for it; that rule no longer counts a container tilted more than {loc_tilt:g} deg as '
        'standing at its place). The cap must have been unscrewed in this step (WAS_OFF: it was off before the step began). '
        'NO_CAP: the container has no screw cap in this scene.' + (IH.RULE["uncap"] if IH.on("uncap") else
                                                                " Near it is in the hand only when that hand has touched the cap within the last 0.5 s or holds something else." if IH.TOUCH else "")
        + (IH.LAID if IH.RESTS else "") + (SP.UNCAP_RULE if SP.UNCAP else "") + OO.RULE + NO.rule("uncap")),
    codes=('CAP_ON', 'CAP_DROPPED', 'CAP_IN_HAND', 'TIPPED', 'CONTAINER_MOVED', 'WAS_OFF', 'CAP_ON_MOUTH', 'NO_CAP') + (('CAP_MOVING',) if IH.RESTS else ()) + (('SPILLS',) if SP.UNCAP else ()) + OO.CODES,
    one_hand_today=(
        'A person holds the container with the other hand. Here the container stands on its place and is not held by '
        "the robot; a container standing in a decapping clamp is held by the clamp's own drive during the twist."),
)
