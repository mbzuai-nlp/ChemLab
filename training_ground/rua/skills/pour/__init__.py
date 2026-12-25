"""Skill pack: pour - Pour.  The asked amount of liquid goes from the held container into the receiver's opening, with nothing spilled.

The card only (standard library); the pack's parts are the other files of this folder (rua/skills/_base.py says which).
"""
from .. import _in_hand as IH
from .._base import SkillPack

PACK = SkillPack(
    name='pour',
    title='Pour',
    does=(
        "The asked amount of liquid goes from the held container into the receiver's opening, with nothing spilled."),
    chemlab=('robot pour',),
    needs=('reach', 'grasp', 'tilt_carry'),
    primitives=('move', 'turn'),
    # the success rule the model reads (rua.xh.facts.check_text fills in the judge's numbers); every sentence must be true of judge.py
    success=(
        "Success: by the scene's liquid model the asked amount went into the receiver's opening within the stated "
        'band (WRONG_AMOUNT), what flowed out landed in the opening (SPILLED; up to {drop:g} mL beside it is '
        "ignored), the first flow was not higher above the receiver's rim than the step's facts allow "
        '(POURED_FROM_TOO_HIGH), liquid did flow (NO_FLOW) and the source is still in the hand (DROPPED). The model '
        "needs the source's inner shape, the receiver's opening and the source's recorded fill: when one of them is "
        "missing (the step's facts then say the fill is unknown) the pour cannot be read and the step fails whatever "
        'is done (NO_LIQUID_MODEL).' + (IH.RULE["pour"] if IH.on("pour") else "")),
    codes=('NO_FLOW', 'SPILLED', 'POURED_FROM_TOO_HIGH', 'WRONG_AMOUNT', 'DROPPED', 'NO_LIQUID_MODEL'),
)
