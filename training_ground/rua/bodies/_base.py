"""What a body pack is.  Standard library only.

A body pack = one robot the skill packs can run on, rua/bodies/<name>/:

    __init__.py   BODY: the body's card - arms, hand, base, what it offers (rua.skills.ABILITIES), where its code is
    manual.py     what the model is told about this body: the robot, the action frame, the controls (= its primitives, their
                  limits and stop rules), the outcomes, the contact rule

The skill packs never mention a hand or a finger: they say what must happen to the objects and name the abilities they need.
A new body (a dexterous hand, a humanoid, a mobile manipulator) is a new folder here with its own primitives and manual; a skill
pack runs on it when the body offers what the pack needs - its judge and its success rule stay as they are.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Body:
    name: str
    title: str
    arms: int
    hand: str                      # the hand, in plain words
    base: str                      # how the robot gets from station to station
    offers: tuple                  # rua.skills.ABILITIES keys the body does physically
    symbolic: tuple = ()           # abilities the scene grants symbolically on this body (the body cannot do them physically)
    lacks: tuple = ()              # abilities it does not have at all
    primitives: tuple = ()         # the controls the model drives it with (rua.api.CONTROLS)
    code: dict = field(default_factory=dict)     # what -> module
    notes: str = ""

    def can_run(self, pack) -> tuple:
        """(usable, missing abilities, abilities granted only symbolically) for a skill pack on this body."""
        missing = tuple(a for a in pack.needs if a not in self.offers and a not in self.symbolic)
        return (not missing, missing, tuple(a for a in pack.needs if a in self.symbolic))
