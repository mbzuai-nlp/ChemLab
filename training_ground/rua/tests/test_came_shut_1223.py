"""HOST2_CAME_SHUT: a closing on nothing by a hand that came shut says so (rua/host2/came_shut.py), and nothing else says it."""
import copy

import pytest

from rua.host2 import came_shut as CS
from rua.host2 import step_session as SS

HAND = {"xyz": [0.8, -0.1, 1.1], "quat_xyzw": [0, 0, 0, 1.0], "ypr_deg": [0, 0, 0], "shape": "pinch", "opening_m": 0.027, "holding": None}
STATE = {"hands": {"left": dict(HAND, opening_m=0.177), "right": HAND}, "base": {"station": "bench", "u_m": 0.0, "v_m": 0.1, "yaw_deg": 0.0},
         "posture": {"height_m": 0.1, "lean_deg": 0.0, "turn_deg": 0.0}}
ACT = {"control": "hand", "hand": "right", "shape": "pinch", "value": -1.0}
OUT = {"control": "hand", "status": "reached", "measured_opening_m": 0.027, "fingers_stopped": {"thumb": False, "index": False}, "holding": None}
SAID = "; the hand was shut already when this call began (open 27 mm)"


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("HOST2_CAME_SHUT", "1")


def test_a_shut_hand_says_so(on):
    assert CS.words(ACT, OUT, STATE) == SAID


@pytest.mark.parametrize("act,out,hand", [
    (dict(ACT, hand="left"), {}, {}),                                        # it came open: closed beside the thing, as before
    (dict(ACT, value=1.0), {}, {}),                                          # an opening
    (dict(ACT, control="move"), {}, {}),
    (ACT, {"holding": "vial_1"}, {}),
    (ACT, {"fingers_stopped": {"thumb": True}}, {}),                         # it met something
    (ACT, {"status": "stopped"}, {}),                                        # no room, not there: "the fingers did not move" is said already
    (ACT, {}, {"holding": "vial_1"}),                                        # shut round something it then lost
    (ACT, {}, {"gripped": "handle"}),
    (ACT, {}, {"opening_m": None}),
])
def test_everything_else_stays(on, act, out, hand):
    st = copy.deepcopy(STATE)
    st["hands"]["right"].update(hand)
    assert CS.words(act, dict(OUT, **out), st) == ""


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("HOST2_CAME_SHUT", raising=False)
    assert CS.words(ACT, OUT, STATE) == "" and CS.words(ACT, OUT, None) == ""


@pytest.mark.parametrize("v,n", [("0", 0), ("1", 1)])
def test_in_the_lab_s_answer(monkeypatch, v, n):
    """Through the step session itself: the state before the call is the one that counts, not the one after."""
    monkeypatch.setenv("HOST2_CAME_SHUT", v)

    class Client:
        st = copy.deepcopy(STATE)

        def get(self, path):
            return {}

        def post(self, path, body=None):
            if path != "/rua/act":
                return {}
            a, h = body["action"], self.st["hands"][body["action"]["hand"]]
            h.update(shape=a["shape"], opening_m=0.027)
            return {"outcome": copy.deepcopy(OUT), "state": copy.deepcopy(self.st)}

    link = SS.HostLink.__new__(SS.HostLink)
    link.c, link.ep = Client(), "E"
    code = "```python\nprint(hand('left', 'pinch', -1))\nprint(hand('right', 'pinch', -1))\n```"
    s = SS.StepSession(link, {"verb_class": "pick", "instruction": "Pick it up.", "facts": "F", "state": copy.deepcopy(STATE)}, SS.StandIn([code]), turns=1, manual="M")
    s.run()
    t = [x["text"] for x in s.items if x["kind"] == "result"][-1]
    lines = [x for x in t.splitlines() if "closed to its end" in x]
    assert len(lines) == 2 and "shut already" not in lines[0]
    assert t.count(SAID) == n and (SAID in lines[1]) == bool(n)
