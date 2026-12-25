"""HOST2_ONE_CALL (rua/host2/one_call.py): a call the driver asks twice (refused as asked, then as far as it goes) costs one robot call."""
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest

from rua.host2 import one_call as OC
from rua.host2 import step_session as SS
from rua.host2.session import TwoHandSession as TH

TURN = {"control": "turn", "hand": "left", "axis": [0.0, 0.0, -1.0], "angle_deg": 90.0}
NO_TURN = {"control": "turn", "status": "refused", "reason": "IK_UNREACHABLE", "reachable_deg": -65.6}
MOVE = {"control": "move", "hand": "left", "xyz": [0.7, 0.1, 1.0]}
NO_MOVE = {"control": "move", "status": "refused", "reason": "IK_UNREACHABLE", "ik_best_mm": 12.0, "ik_best_deg": 0.5, "ik_best_xyz": [0.69, 0.1, 1.0]}
OK = {"status": "reached"}


def test_the_two_kinds_are_what_the_driver_asks_again():
    assert SS.turn_part(TURN, NO_TURN) == 65 and SS.move_part(MOVE, NO_MOVE) == [0.69, 0.1, 1.0]


@pytest.fixture
def ses(monkeypatch, tmp_path):
    names = "matterix_tasks", "matterix_tasks.chemlab_embodied", "matterix_tasks.chemlab_embodied.executor"
    for n in names:                                                                                    # (act() takes one exception class from the build)
        monkeypatch.setitem(sys.modules, n, ModuleType(n))
    sys.modules[names[2]].SimDiverged = type("SimDiverged", (Exception,), {})

    def make(switch, outs, cap=60):
        monkeypatch.setenv(OC.ENV, switch)
        s = TH.__new__(TH)
        s.ad = NS(validate_action=dict)
        s.over, s.t_first, s.step, s.env_steps, s.sim_s = None, 0.0, {"verb_class": "pick"}, 0, 0.0
        s.n_prims, s.max_prims, s.counts, s.wall_prims, s.wall_s, s.log, s.dir, s.final = 0, cap, {}, 0.0, 9e9, [], str(tmp_path), {}
        it = iter(outs)
        s._main = lambda f, *a: f(*a)
        s._act_main = lambda a: dict(next(it))
        s._cleanup = lambda: None
        s.state = lambda: {"remaining_steps": max(0, s.max_prims - s.n_prims)}
        return s
    return make


@pytest.mark.parametrize("switch, left", [("0", 58), ("1", 59)])
def test_one_line_one_call(ses, switch, left):
    for a, no, again in ((TURN, NO_TURN, dict(TURN, angle_deg=65)), (MOVE, NO_MOVE, dict(MOVE, xyz=[0.69, 0.1, 1.0]))):
        s = ses(switch, [no, OK])
        s.act(a)
        assert s.act(again)["state"]["remaining_steps"] == left
        assert [r["i"] for r in s.log] == [1, 2] and sum(s.counts.values()) == 2                      # the log keeps both, numbered as before


def test_never_two_free_in_a_row_and_other_refusals_cost(ses):
    s = ses("1", [NO_TURN, NO_TURN, NO_TURN, NO_TURN])
    assert [s.act(TURN)["state"]["remaining_steps"] for _ in range(4)] == [60, 59, 59, 58]
    s = ses("1", [{"status": "refused", "reason": "IK_UNREACHABLE", "reachable_deg": 0.0}, {"status": "refused", "reason": "contact"}])
    assert [s.act(TURN)["state"]["remaining_steps"] for _ in range(2)] == [59, 58]


def test_the_last_call(ses):
    s = ses("0", [NO_TURN], cap=1)
    s.act(TURN)
    assert s.over == "step_cap"                                                                       # as it was: the refusal ended the step, nothing moved
    s = ses("1", [NO_TURN, OK], cap=1)
    s.act(TURN)
    assert s.over is None and s.act(dict(TURN, angle_deg=65))["outcome"]["status"] == "reached" and s.over == "step_cap"
