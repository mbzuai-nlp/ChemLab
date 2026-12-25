"""HOST2_ARM_FIRST: the switch and its sentence for the model, for the sessions and for the manuals (these are read without numpy: standard library only)."""
from __future__ import annotations

import os

ARM_FIRST_WORDS = ("While the other hand holds something, 'whole' too leaves the body still where the arm alone has a free straight way "
                   "(the outcome then says use: arm). ")


def arm_first() -> bool:
    """HOST2_ARM_FIRST=1 (default 0): while the other hand holds something, a 'whole' move leaves column and waist as they are where the arm alone has a
    joint solution for the whole straight way and nothing stands in it (27 of 32 measured moves); a person does not turn the body then either.  Before, the body moved
    in every one of them and the hand that holds had to make up for it: 0.6 mm off on the way, 12 mm in the first move after a hand-over (its elbow at the end)."""
    return os.environ.get("HOST2_ARM_FIRST", "0") == "1"
