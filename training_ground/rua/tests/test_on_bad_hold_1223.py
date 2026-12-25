"""12-23 (the five points): --on-bad hold: a policy that ran away is taken back in three steps and the run never ends for it; the entropy is judged absolutely and over the ROUND's answers."""
import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_rl_trainer_1222 as TR  # noqa: E402
from test_rl_trainer_1222 import lab  # noqa: E402,F401

LP, SV = TR.LP, TR.SV
REWARD = """
import json, os, sys
a = dict(zip(sys.argv[2::2], sys.argv[3::2])); k = int(a["--round"]); run = a["--run"]; out = a["--out"]; os.makedirs(out, exist_ok=True)
e = json.load(open(run + "/entropy.json")).get(str(k), 0.3)
who = json.load(open(run + "/who.json")).get(str(k), ["it_%04d" % k])
row = lambda p: {"reply": "```python\\n```", "adv": 1.0, "reply_ids": [1, 2], "reply_lp": [-e, -e], "meta": {"verb_class": "door", "tokens_out": 200, "policy": p}}
open(os.path.join(out, "samples.jsonl"), "w").write("".join(json.dumps(row(p)) + "\\n" for p in who for _ in range(20)))
json.dump({"S": 0.1, "asked": 100, "shortcuts": {}}, open(os.path.join(out, "stats.json"), "w"))
"""
SEEN = 'os.makedirs(out + "/adapter")\nopen(os.path.join(os.path.dirname(out), "rows.txt"), "a").write(os.path.basename(out) + " " + os.path.basename(a["--samples"]) + " " + str(len(open(a["--samples"]).readlines())) + "\\n")\n'
HOLD = ("--on-bad", "hold")


@pytest.fixture
def run(lab):      # noqa: F811
    lab.run.mkdir(exist_ok=True)
    (LP.HERE / "reward.py").write_text(REWARD)
    f = LP.HERE / "train_ppo.py"
    f.write_text(f.read_text() + SEEN)
    (LP.HERE / "server_adapter.py").write_text("import os, sys; a = dict(zip(sys.argv[1::2], sys.argv[2::2])); os.makedirs(a['--out']); open(a['--out'] + '/adapter_model.safetensors', 'w').write('again')")

    def go(entropy, rounds, *more, who=None, **control):
        (lab.run / "entropy.json").write_text(json.dumps(entropy))
        (lab.run / "who.json").write_text(json.dumps(who or {}))
        (lab.run / "control.json").write_text(json.dumps({"guard": {"entropy_top": 0.7, "entropy_low": 0.08}, **control}))
        return lab.start("--rounds", str(rounds), *HOLD, *more)
    lab.go = go
    lab.state = lambda: json.loads((lab.run / "state.json").read_text())
    lab.log = lambda: (lab.run / "loop.log").read_text()
    return lab


def rates(run):
    return {x.split()[0]: (x.split()[2], float(x.split()[-1])) for x in run.trained()}


def test_one_jump_goes_back_one_policy_at_half_the_rate_and_on(run):
    assert run.go({"4": 0.9}, 12) == 0                                                                    # round 4, played by it_0004
    t = rates(run)
    assert "it_0005" not in t and t["it_0004"][0] == "it_0003" and t["it_0006"] == ("it_0003", pytest.approx(0.5 * t["it_0004"][1]))
    s = run.state()
    assert s["condemned"] == ["it_0004"] and s["bad_step"] == 1 and not s.get("hold") and not s.get("todo") and s["lr_cap"] is None      # five good rounds later the rate is free
    assert "entropy 0.9 a token, over 0.7" in run.log() and not (run.run / "HALTED.json").exists() and not (run.run / "ALERT").exists()


def test_the_second_time_it_goes_back_to_a_proved_policy_the_third_time_it_holds(run):
    assert run.go({"6": 0.8, "8": 0.75, "10": 0.72}, 14) == 0                                              # never code 4
    log, t, s = run.log(), rates(run), run.state()
    assert t["it_0008"][0] == "it_0005"                                                                    # 1: from round 6 back to the one before
    assert "round 8: entropy 0.75 a token, over 0.7 | back to it_0003" in log and t["it_0010"] == ("it_0003", pytest.approx(0.25 * t["it_0006"][1]))      # 2: rounds 3, 4, 5 were good
    assert "back to it_0003, HOLD" in log and s["hold"]["round"] == 11 and s["good"] == "it_0003" == SV.adapters("u")[-1]
    assert not [x for x in t if x > "it_0010"] and all(s["skipped"][str(k)] == "hold" for k in (12, 13)) and "HOLD since round 11" in (run.run / "ALERT").read_text()
    assert (run.run / "it_0003" / "adapter_srv" / "adapter_model.safetensors").read_text() == "again"      # the servers' copy had been thrown away
    time.sleep(0.02)
    assert run.go({}, 18, hold_over=11) == 0 and rates(run)["it_0015"][0] == "it_0003" and not run.state()["hold"]      # and on, when somebody says so
    assert not (run.run / "ALERT").exists()


def test_between_the_two_lines_there_is_one_alert_and_nothing_else(run, monkeypatch):
    lim = {"entropy_watch": 0.7, "entropy_top": 1.0, "entropy_low": 0.08}
    alert = run.run / "ALERT"
    assert run.go({"4": 0.8, "5": 0.95, "6": 0.9}, 6, guard=lim) == 0
    assert "unsure: round 5: the answers' spread is 0.95 a token, over 0.7" in alert.read_text() or "unsure: round 4: the answers' spread is 0.8 a token, over 0.7" in alert.read_text()
    assert run.log().count("ALERT unsure") == 1 and len(alert.read_text().splitlines()) == 1                 # one line, not one a round
    s = run.state()
    assert not s.get("condemned") and not s.get("bad_step") and "back to" not in run.log() and [b for _, (b, _) in sorted(rates(run).items())][1:] == sorted(rates(run))[:-1], rates(run)      # each update goes on from the one before
    assert run.go({}, 9, guard=lim) == 0 and not alert.exists()                                             # under the line again: gone
    look = LP.unsure
    with monkeypatch.context() as m:                                                                          # another line stands there when the round is judged: it stays
        m.setattr(LP, "unsure", lambda rows: (alert.write_text("12-23 22:00:00 trial: look here\n"), look(rows))[1])
        assert run.go({"9": 0.9, "10": 0.9, "11": 0.9}, 12, guard=lim) == 0 and alert.read_text() == "12-23 22:00:00 trial: look here\n"
    assert run.go({"12": 1.2, "13": 1.2}, 15, guard=lim) == 0 and "over 1.0" in run.log() and run.state()["condemned"]


def test_a_word_from_an_older_hold_does_not_end_a_new_one(run):
    for n, word in ((14, {"hold_over": 5}), (15, {"hold": False}), (16, {"hold_over": None})):                                      # the file is written at every start, so it is newer than the hold
        assert run.go({"6": 0.8, "8": 0.75, "10": 0.72}, n, **word) == 0 and run.state()["hold"]["round"] == 11
    assert '"hold_over": 11 is written' in (run.run / "ALERT").read_text()


def test_a_slow_rise_never_ends_the_run(run):
    assert run.go({str(k): 0.3 + 0.03 * k for k in range(40)}, 40) == 0
    s = run.state()
    assert s["hold"] and not (run.run / "HALTED.json").exists() and s["round"] == 40


def test_rows_of_a_condemned_policy_teach_nothing(run):
    who = {"5": ["it_0004", "it_0005"], "6": ["it_0004", "it_0003", "it_0003"], "7": ["it_0004"]}
    assert run.go({"4": 0.9}, 10, who=who) == 0
    rows = {x.split()[0]: x.split()[1:] for x in (run.run / "rows.txt").read_text().splitlines()}
    assert rows["it_0004"] == ["samples.jsonl", "20"] and rows["it_0006"] == ["samples_kept.jsonl", "20"] and rows["it_0007"] == ["samples_kept.jsonl", "40"]
    assert "it_0008" not in rows and "0 rows" in run.state()["skipped"]["8"]                                 # nothing left of round 7


def test_the_loop_killed_on_the_way_back_goes_the_same_way(run, monkeypatch):
    back = LP.Loop.go_back
    monkeypatch.setattr(LP.Loop, "go_back", lambda self: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        run.go({"4": 0.9}, 12)
    s = run.state()
    assert s["todo"]["to"] == "it_0003" and s["good"] == "it_0004"
    monkeypatch.setattr(LP.Loop, "go_back", back)
    assert run.go({"4": 0.9}, 12) == 0
    s = run.state()
    assert not s["todo"] and s["condemned"] == ["it_0004"] and s["bad_at"] == [5] and rates(run)["it_0006"][0] == "it_0003"


def test_an_update_that_is_not_finite_is_left_out(run):
    f = LP.HERE / "train_ppo.py"
    f.write_text(f.read_text() + 'n = int(os.path.basename(out)[3:])\nif n in json.load(open(os.path.join(os.path.dirname(out), "nan.json"))): json.dump({"stopped": "not finite", "entropy_first": 0.8}, open(out + "/train_log.json", "w"))\n')
    (run.run / "nan.json").write_text("[3]")
    assert run.go({}, 7) == 0
    t = rates(run)
    assert t["it_0004"][0] == "it_0002" and t["it_0004"][1] == t["it_0002"][1] and "it_0003 is not finite: left out (1 in a row)" in run.log()
    (run.run / "nan.json").write_text("[8, 9, 10]")
    assert run.go({}, 20) == 3 and "3. update in a row" in json.loads((run.run / "HALTED.json").read_text())["why"]


def test_the_way_back_that_cannot_be_served_halts_loudly(run):
    (LP.HERE / "server_adapter.py").write_text("raise SystemExit(1)")
    assert run.go({"6": 0.8, "8": 0.75}, 14) == 3
    assert "the way back to it_0003 is shut" in json.loads((run.run / "HALTED.json").read_text())["why"] and run.state()["good"] is not None


def test_left_out_everything_is_as_before(run):
    assert LP.parser().parse_args(["--run", "x", "--policy", "y", "--train-cards", "0"]).on_bad == "halt" and LP.GUARD["entropy_top"] is None and LP.GUARD["entropy_low"] is None
    assert LP.judge_update({"entropy": 1.4}, 0.8) and LP.judge_update({"entropy": 1.4}, 0.8, dict(LP.GUARD, entropy_top=0.7)) == []
    assert LP.judge_unsure(5.0, {"asked": 200}) == [] and LP.judge_unsure(5.0, {"asked": 3}, dict(LP.GUARD, entropy_top=0.7)) == [] and LP.unsure([{}]) is None
    assert LP.judge_unsure(0.05, {"asked": 200}, dict(LP.GUARD, entropy_top=0.7, entropy_low=0.08)) == ["entropy 0.05 a token, under 0.08"]
    (run.run / "state.json").write_text(json.dumps({"round": 0, "good": None, "serving": None, "skipped": {}, "reference": None, "entropy0": None, "opened": {}, "rows": {}, "bad_at": [1]}))      # an older run's
    assert run.go({"3": 0.9}, 6) == 0
