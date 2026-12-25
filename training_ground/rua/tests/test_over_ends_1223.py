"""HOST2_OVER_ENDS: the clock of a step ran out within a call that raised; the session went on and every further turn was refused with EPISODE_OVER."""
import pytest

from rua.host2 import step_session as SS
from rua.host2.client import HostError


class Client:
    def __init__(self, last=2):
        self.n, self.last = 0, last

    def get(self, path):
        return {}

    def post(self, path, body=None):
        if path != "/rua/act":
            return {"phi": 0.1, "stage": "move", "terms": {}, "success": False, "code": "DOOR_SHORT", "events": []} if path.endswith("reward") else {}
        self.n += 1
        if self.n >= self.last:
            raise HostError(409, {"error": "EPISODE_OVER", "message": "the episode is over (step_cap)"})
        return {"outcome": {"status": "reached", "steps": 5}, "state": STATE}


STATE = {"hands": {"left": {"xyz": [0.4, 0.2, 1.1], "ypr_deg": [0, 0, 0], "shape": "open", "opening_m": 0.1, "holding": None}, "right": {"xyz": [0.4, -0.2, 1.1], "ypr_deg": [0, 0, 0], "shape": "open", "opening_m": 0.1, "holding": None}},
         "base": {"station": "bench", "u_m": 0.0, "v_m": 0.1, "yaw_deg": 0.0}, "posture": {"height_m": 0.1, "lean_deg": 0.0, "turn_deg": 0.0}}


def play(turns=6):
    link = SS.HostLink.__new__(SS.HostLink)
    link.c, link.ep = Client(), "E"
    s = SS.StepSession(link, {"verb_class": "door", "instruction": "Close the door.", "facts": "F", "state": STATE}, SS.StandIn(["```python\nhold(5)\n```"] * turns), turns=turns, manual="M")
    return s, s.run()


@pytest.mark.parametrize("on,turns,end", [(None, 6, "turns_used"), ("0", 6, "turns_used"), ("1", 2, "step_cap")])
def test_a_step_whose_clock_ran_out_ends_there(monkeypatch, on, turns, end):
    monkeypatch.delenv("HOST2_OVER_ENDS", raising=False)
    if on is not None:
        monkeypatch.setenv("HOST2_OVER_ENDS", on)
    s, rec = play()
    assert rec["turns"] == turns and rec["end"] == end and rec["error"] is None
    last = [x["text"] for x in s.items if x["kind"] == "result"][-1]
    assert "EPISODE_OVER" in last and ("[step over: step_cap]" in last) == (on == "1")
