"""--turn-clock actions: the discount goes by the robot actions of a turn, not by the turn (reward.units, advantage.slowed).  Default: as before."""
import inspect
import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[2])]
from rua.rl_lab import advantage as AD  # noqa: E402
from rua.rl_lab import reward as RW  # noqa: E402


def verb(n, phi=None, end="done", ok=True, clock=True):
    T = len(n)
    v = {"turns": T, "timing": [{"n_prims": x} for x in n], "end": end, "ok": ok, "w": 1.0, "outcome": 1.0 if ok else 0.0, "phi": phi or [0.0] * (T + 1), "fee": [0.0] * (T + 1), "cls": "pick",
         "key": "1|Pick up x.", "start": "far", "task": "t", "controls": ["move"]}
    return dict(v, units=RW.units(v)) if clock else v


def test_the_time_of_a_turn():
    u = RW.units(verb([1, 3, 0, 2], end="turns"))
    assert u == pytest.approx([(RW.CALL + x) / (RW.CALL + RW.USUAL) for x in (1, 3, 0, 2)]) and u[2] > 0
    assert RW.units(verb([2, 3]))[1] == pytest.approx((RW.CALL + 2) / (RW.CALL + RW.USUAL))                    # done() takes no time
    assert RW.units({"turns": 2, "timing": [{"rejected": True}], "end": "turns"}) == [RW.CALL / (RW.CALL + RW.USUAL)] * 2      # refused, or not written down


def test_off_is_as_before():
    v = verb([1, 5, 2], phi=[0.0, 0.2, 0.5, 1.0], clock=False)
    r = RW.turn_record(v, {})
    assert "units" not in r and AD.slowed(r) == [1.0] * 3
    g = 0.0
    for x, got in zip(reversed(r["r"]), reversed(AD.returns(r))):
        g = x + AD.GAMMA * g
        assert got == g
    assert inspect.signature(RW.score).parameters["turn_clock"].default is None and inspect.signature(RW.score_round).parameters["turn_clock"].default is None


def test_packing_a_turn_saves_only_the_models_answer():
    one, three = (AD.returns(RW.turn_record(verb(n, end="ok"), {}))[0] for n in ([6], [2, 2, 2]))
    byturn = [AD.returns(RW.turn_record(verb(n, end="ok", clock=False), {}))[0] for n in ([6], [2, 2, 2])]
    assert byturn == pytest.approx([1.0, AD.GAMMA ** 2])                                                         # before: two turns dearer
    assert three / one == pytest.approx(AD.GAMMA ** (2 * RW.CALL / (RW.CALL + RW.USUAL)))                          # now: two answers dearer
    assert three < one < 1.0


def test_call_returns_and_returns_agree():
    v = verb([1, 4, 2], phi=[0.0, 0.3, 0.1, 0.6], end="turns", ok=False)
    assert RW.call_returns(v, {}) == pytest.approx(AD.returns(RW.turn_record(v, {})))


def test_lambda_one_is_the_return_above_the_value():
    verbs = [dict(verb([1 + i % 4, 2, 5], phi=[0.0, 0.1 * (i % 3), 0.5, 1.0]), key=f"{i}|x") for i in range(30)]      # (kept: turn_record's id is the object's own, and a dead one's is given out again)
    vs = [RW.turn_record(v, {}) for v in verbs]
    A, V = AD.estimate(vs, lam=1.0, gae2=True)
    raw = {(v["id"], t): g - V[(v["id"], t)] for v in vs for t, g in enumerate(AD.returns(v), 1)}
    m = sum(raw.values()) / len(raw)
    assert all(A[k] == pytest.approx(raw[k] - m) for k in raw)


def test_earlier_rounds_keep_their_clock(tmp_path):
    v = RW.turn_record(verb([1, 6]), {})
    (tmp_path / "round_0001").mkdir()
    AD.keep(tmp_path / "round_0001" / "turns.json", [v])
    back = AD.past(tmp_path, 2, 1)[0][1][0]
    assert back["units"] == pytest.approx(v["units"], abs=1e-4) and AD.returns(back) == pytest.approx(AD.returns(v), abs=1e-3)


def test_the_loop_hands_it_on(tmp_path):
    from rua.rl_lab import loop as LP
    a = ["--run", str(tmp_path), "--policy", "x", "--train-cards", "4"]
    assert LP.parser().parse_args(a).turn_clock is None and LP.parser().parse_args([*a, "--turn-clock", "actions"]).turn_clock == "actions"
    assert "turn_clock" in LP.CONTROL and '"turn_clock"' in inspect.getsource(LP.Loop.score)
