"""what the texts say about turn(): HOST2_TURN_SENSE=1 and the sentence of HOST2_TURN_KEEPS=1 (rua/bodies/unitree_g1d_dex3/regrip.py).

HOST2_TURN_SENSE.  What was wrong: a thread's line says "clockwise seen from above closes", turn() takes a signed angle and says of it "+ = right-handed"; that a clockwise turn about [0, 0, 1] is
the negative one stood nowhere.  Run3, rounds 1 to 4: 21 of 22 recaps begun with the cap in the hand said "turn it clockwise" and asked turn(hand, [0, 0, 1], +450), once with the words "clockwise
(positive angle about vertical axis)"; that is the way the thread opens.  Now the tool's line says which is which about [0, 0, 1], and the thread's line names its way with the sign too.
A convention and a fact of the thread, for every step and every body alike; no turn is asked for.  0 = the texts as before."""
import os

SENSE, KEEPS = "HOST2_TURN_SENSE", "HOST2_TURN_KEEPS"
_RIGHT, _GOES_ON = "+ = right-handed", "grips again and goes on."


def sense() -> bool:
    return os.environ.get(SENSE, "0") == "1"


def way(ccw: bool, axis="[0, 0, 1]") -> str:
    """a turn's way in turn()'s own terms, to stand behind the words "(counter-)clockwise seen from above" (or from the front, against `axis`); ccw: counter-clockwise; '' without the switch"""
    return f" (about {axis} a {'positive' if ccw else 'negative'} angle_deg)" if sense() else ""


def tool(controls: dict) -> dict:
    """{control: meaning} as the model is shown it: the line of turn with what the two switches add"""
    t = controls.get("turn")
    if t is None:
        return controls
    if sense():
        t = t.replace(_RIGHT, _RIGHT + ": about [0, 0, 1] + is counter-clockwise seen from above, - clockwise", 1)
    if os.environ.get(KEEPS, "0") == "1":
        t = t.replace(_GOES_ON, _GOES_ON + " What nothing but this hand carries it does not let go of: there the turn ends (joint_limit).", 1)
    return dict(controls, turn=t)
