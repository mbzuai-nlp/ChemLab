"""What a skill pack is.  Standard library only.

A skill pack = one kind of lab step the robot can be asked to do (a "verb class": pick, pour, press ...), with everything that
kind of step needs written in ONE folder, rua/skills/<name>/:

    __init__.py      PACK: the pack's card - what it does in object terms, which chemlab commands arrive as it, what the body must
                     be able to do, the success rule the model reads, the judge's codes
    instruction.py   instruction(v, held, gest, plan) -> the one sentence the model is given for a step of this kind
    facts.py         step_facts(sess, ctx, args) -> the physical facts of THIS step, read from the scene when it starts
    scene.py         begin(sess, ctx, cid, plan, args) -> what the scene needs set up when a step of this kind starts
                     (the start state the judge compares with, watches that sample during the episode, the scene's own drives)
    judge.py         check(inner, ctx) -> the read-out {success, code, progress, ...}: did the OBJECTS end where the step asks
    test_pack.py     the pack's own tests
    CARD.md          generated from the above (python -m rua.skills --write-cards); never edited by hand

A pack speaks about OBJECTS (the cap is off its thread, the liquid is in the receiver).  It never says how a hand does it: that
is the body's side (rua/bodies/<body>/), which owns the primitives, their limits and what the model is told about them.  So the
judge and the success rule of a pack hold for any body; `needs` says what a body must offer for the pack to be usable on it.
"""
from __future__ import annotations

from dataclasses import dataclass

# What a pack can ask of a body.  A body pack lists the ones it offers (rua.bodies.<body>.BODY.offers).
ABILITIES = {
    "reach": "bring one hand to a pose in the workspace",
    "grasp": "hold one object in one hand and carry it",
    "fingertip_push": "push on a small face with a fingertip or a held tool's tip",
    "wrist_turn": "turn the hand about its own axis while it grips (caps, knobs, handwheels)",
    "arc_follow": "move a gripped handle along the arc or line its hinge / slide allows",
    "tilt_carry": "tilt a held container about a chosen axis in a controlled way",
    "planar_swirl": "move a held container round a small horizontal circle",
    "tool_use": "hold a hand tool by its handle and work its tip at a point (pipette, tongs)",
    "tool_thin": "hold a thin flat tool and work it at a point or along a surface (spatula, tweezers)",
    "tool_actuate": "work the tool's own mechanism while holding it (plunger, jaws) - symbolic on a body that cannot",
    "relocate": "move the whole robot to another station",
    "two_hands": "use two hands at once (hold with one, work with the other)",
    "in_hand": "re-orient or re-grip an object inside one hand",
    "squeeze": "squeeze a soft body by a graded amount (wash bottle, dropper bulb)",
}


@dataclass(frozen=True)
class SkillPack:
    name: str                       # the verb class (rua.api.RUA_CLASSES)
    title: str                      # plain name
    does: str                       # one sentence, object terms
    chemlab: tuple                  # the chemlab `robot` verbs / gesture kinds that arrive as this pack
    needs: tuple                    # ABILITIES keys the body must offer
    success: str                    # the success rule the model reads (a template: rua.xh.facts.check_text fills the numbers)
    codes: tuple = ()               # the judge's read-out codes other than OK
    primitives: tuple = ()          # the body primitives a step of this kind is usually done with on today's body (information)
    scene_modules: tuple = ()       # scene-side modules used that serve several packs (tools, the plug-in tube ends)
    variants: tuple = ()            # (name, what it is, why it exists) - tool variants and the like
    body_notes: str = ""            # what about this pack depends on the body (two-finger gripper today)
    one_hand_today: str = ""        # how a step a person does with two hands is made possible for one hand today (scene help)

    def __post_init__(self):
        bad = [a for a in self.needs if a not in ABILITIES]
        if bad:
            raise ValueError(f"skill pack {self.name}: unknown abilities {bad}")
