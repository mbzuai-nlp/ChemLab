"""A simulator whose physics blew up is a broken simulator, not a failed action (12-22: a finger squeezed a neighbouring vial, the vial flew off, and the
driver went on through the rest of the task in the dead world, every action "failed" after one turn)."""
from types import SimpleNamespace

from rua.host2 import session as HS
from rua.rl_lab import reward as RW


def test_the_verdict_of_a_diverged_world_is_the_simulators():
    s = SimpleNamespace(over="diverged", ctx={}, final=None, shape_cmd={}, ad=SimpleNamespace(grasp_w=lambda bs, h: __import__("numpy").zeros(3)), bs=None, _o0=lambda: 0.0,
                        _hand_near=lambda: "left", step={"verb_class": "pick"}, inner=None)

    r = HS.TwoHandSession._readout(s)
    assert r["code"] == "DIVERGED" and r["infra"] is True and r["success"] is False


def test_it_gives_no_training_row_and_no_score():
    row = {"ep": "e", "k": 301, "key": "96|Pick up vial_2ml_6.", "verb_class": "pick", "turns": 4, "verdict": {"success": False, "code": "DIVERGED"},
           "reward": [{"turn": 0, "phi": 0.03}, {"turn": 4, "phi": 0.4}]}
    v = RW.verb_of(row)
    assert v["infra"] is True
    e = RW.episode_return([v], fixed=[{"k": 301, "verb_class": "pick"}, {"k": 302, "verb_class": "press"}])
    assert e["S"] == 0.0 and e["verbs"] == 2
