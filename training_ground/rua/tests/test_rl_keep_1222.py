"""A night without anybody: what the loop mends by itself, what brings it back, and what it leaves for whoever looks (loop.py, keep_loop.sh, run_env.sh)."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "rl_lab"), str(HERE)]
import test_rl_trainer_1222 as TR  # noqa: E402
from test_rl_trainer_1222 import lab  # noqa: E402,F401  (fixture)

LP, RL = TR.LP, Path(__file__).resolve().parents[1] / "rl_lab"


# ------------------------------------------------------------------------------------------------ the loop
def fail(names):
    f = LP.HERE / "train_ppo.py"
    f.write_text(f"import sys\nif sys.argv[sys.argv.index('--out') + 1][-7:] in {names!r}: sys.exit(7)\n" + f.read_text())


def test_an_update_that_fails_twice_costs_its_round_not_the_night(lab):
    fail(["it_0002"])
    assert lab.start("--rounds", "5") == 0
    assert [x.split(" lr")[0] for x in lab.trained()] == ["it_0001 from -", "it_0003 from it_0001", "it_0004 from it_0003"]
    s = json.loads((lab.run / "state.json").read_text())
    assert "failed twice" in s["skipped"]["2"] and s["failed"] == 0 and not (lab.run / "HALTED.json").exists()


def test_three_updates_in_a_row_halt_and_the_next_start_goes_on(lab):
    fail(["it_0002", "it_0003", "it_0004"])
    assert lab.start("--rounds", "7") == 3
    h = json.loads((lab.run / "HALTED.json").read_text())
    assert h["kind"] == "trouble" and h["good"] == "it_0001" and "3. in a row" in h["why"]
    (lab.run / "HALTED.json").unlink()                                                  # keep_loop.sh does this
    assert lab.start("--rounds", "7") == 0
    assert [x.split(" lr")[0] for x in lab.trained()] == ["it_0001 from -", "it_0005 from it_0001", "it_0006 from it_0005"]


def test_a_round_that_cannot_be_scored_is_left_out(lab):
    f = LP.HERE / "reward.py"
    f.write_text("import sys\nif sys.argv[sys.argv.index('--round') + 1] in ('1', '2'): sys.exit(5)\n" + f.read_text())
    assert lab.start("--rounds", "6") == 0
    assert [x.split(" lr")[0] for x in lab.trained()] == ["it_0001 from -", "it_0004 from it_0001", "it_0005 from it_0004"]
    s = json.loads((lab.run / "state.json").read_text())
    assert s["unscored"] == 0 and not (lab.run / "ALERT").exists() and (lab.run / "loop.log").read_text().count("scoring round 1: rc 5") == 2


def test_a_step_that_was_not_asked_is_said_aloud(lab):
    """a line in the log per step that began without its thing, its number in the round's row."""
    f = LP.HERE / "reward.py"
    f.write_text(f.read_text().replace('"shortcuts": {}', '"shortcuts": {}, "begins_lost": [{"driver": "slot3", "k": 7, "cls": "pour", "verb": "2|Pour it.", "was": "over", "now": "DROPPED"}] if k == 1 else []'))
    assert lab.start("--rounds", "3") == 0
    said = [x for x in (lab.run / "loop.log").read_text().splitlines() if "NOT ASKED" in x]
    assert len(said) == 1 and "round 1:" in said[0] and "slot3" in said[0] and "Pour it." in said[0]
    assert [json.loads(x)["begins_lost"] for x in (lab.run / "rounds.jsonl").read_text().splitlines()][:3] == [0, 1, 0]


def test_an_update_beyond_the_limits_is_made_again_with_half_the_rate(lab, monkeypatch):
    said, judge = [], LP.judge_update
    monkeypatch.setattr(LP, "judge_update", lambda log, *a: said.append(1) or ["KL of one update 0.3"] if len(said) == 1 else said.append(0) or judge(log, *a))
    assert lab.start("--rounds", "4") == 0
    t = [x.split() for x in lab.trained()]
    assert [x[0] for x in t] == ["it_0001", "it_0002", "it_0002", "it_0003"] and [x[2] for x in t] == ["-", "it_0001", "it_0001", "it_0002"]
    assert float(t[2][-1]) == pytest.approx(0.5 * float(t[1][-1])) and len(list(lab.run.glob("it_0002.bad_*"))) == 1


def test_a_handful_of_verbs_condemns_no_policy(lab):
    fig = LP.reply_figures(TR._reply_rows(50, 200))
    st = lambda asked, wrong: {"S": 0.1, "asked": asked, "shortcuts": {"ended_by_a_wrong_done": wrong}}
    r, bad = LP.judge_round(fig, st(2, 0.5), fig, st(2, 0.0))
    assert r["wrong_done"] == 0.5 and bad == []                                          # the dry start of 12-22: the base model against itself
    assert LP.judge_round(fig, st(160, 0.5), fig, st(12, 0.0))[1] == [] == LP.judge_round(fig, st(39, 0.5), fig, st(160, 0.0))[1]
    assert "wrong done()" in LP.judge_round(fig, st(40, 0.5), fig, st(160, 0.0))[1][0]
    f = LP.HERE / "reward.py"                                                            # the first round had three verbs: the next full one is what the others are held against
    f.write_text(f.read_text().replace('"shortcuts": {}', '"shortcuts": {}, "asked": 3 if k == 0 else 160'))
    assert lab.start("--rounds", "3") == 0
    ref = json.loads((lab.run / "state.json").read_text())["reference"]
    assert ref["round"] == 1 and ref["stats"]["asked"] == 160


def test_the_entropy_is_judged_over_the_whole_update():
    one_step = {"kl": 0.02, "entropy_first": 1.5, "entropy": 0.8}                        # its first step held a few odd calls
    assert LP.judge_update(one_step, 0.8) == [] and LP.judge_update(dict(one_step, entropy=1.4), 0.8)


def test_a_server_that_starts_does_not_stop_the_repairs():
    asked, log, p = [], [], NS(rc=None)
    p.poll, p.returncode = (lambda: p.rc), 0
    me = NS(a=NS(ensure="", ensure_s=1, server_dead_s=90), t_ensure=0.0, t_server=0.0, urls=["u", "v"], starting={"u": p}, down={}, ensuring=None, log=log.append, own_policy=asked.append)
    LP.Loop.tick(me)
    assert asked == ["v"]                                                               # nobody asks the one that is starting, everything else goes on
    p.rc, me.t_server = 0, 0.0
    LP.Loop.tick(me)
    assert asked == ["v", "u", "v"] and not me.starting and "restart rc 0" in log[0]


def test_a_round_ends_when_until_is_long_over(lab, monkeypatch):
    monkeypatch.setattr(LP, "UNTIL_MORE_S", 0.5)
    monkeypatch.setattr(LP, "until_time", lambda hhmm, state: LP.dt.datetime.fromtimestamp(t0 + 1.0))
    monkeypatch.setattr(LP, "round_over", lambda *a, **k: (False, None, None, {"live": 1}))               # it would never end by itself
    t0 = time.time()
    assert lab.start("--until", "09:00") == 0 and time.time() - t0 < 20


def test_the_alert_file_has_one_line_and_goes_when_the_trouble_goes(tmp_path):
    me = NS(run=tmp_path, log=lambda *_: None)
    for _ in range(3):
        LP.Loop.alert(me, "no simulator works since 02:10", "simulators")
    assert (tmp_path / "ALERT").read_text().count("\n") == 1
    LP.Loop.alert(me, None, "trainer")
    assert (tmp_path / "ALERT").exists()
    LP.Loop.alert(me, None, "simulators")
    assert not (tmp_path / "ALERT").exists()


# ------------------------------------------------------------------------------------------------ keep_loop.sh
def keep(run, script, tries=5):
    (run / "loop_cmd.sh").write_text(script)
    return subprocess.run([str(RL / "keep_loop.sh"), str(run)], env=dict(os.environ, KEEP_PAUSE="0.1", KEEP_TRIES=str(tries)), timeout=60, stdout=subprocess.DEVNULL)


def test_the_loop_comes_back_after_a_crash_and_after_a_halt_that_may_pass(tmp_path):
    keep(tmp_path, 'cd "$(dirname "$0")"; echo x >> starts; n=$(wc -l < starts); [ $n = 1 ] && kill -9 $$; [ $n = 2 ] && { echo {} > HALTED.json; exit 3; }; exit 0')
    assert (tmp_path / "starts").read_text().count("x") == 3 and len(list(tmp_path.glob("HALTED_*.json"))) == 1
    assert not (tmp_path / "HALTED.json").exists() and not (tmp_path / "ALERT").exists() and not (tmp_path / "keep.pid").exists()


def test_it_stays_down_when_the_policy_ran_away_twice(tmp_path):
    keep(tmp_path, 'cd "$(dirname "$0")"; echo x >> starts; echo {} > HALTED.json; exit 4')
    assert (tmp_path / "starts").read_text() == "x\n" and (tmp_path / "HALTED.json").exists()


def test_it_gives_up_with_a_line_for_whoever_looks(tmp_path):
    keep(tmp_path, 'cd "$(dirname "$0")"; echo x >> starts; echo "HALT: no memory" >> loop.log; exit 1', tries=2)
    assert (tmp_path / "starts").read_text().count("x") == 3 and "given up after 3 starts (rc 1): HALT: no memory" in (tmp_path / "ALERT").read_text()


def test_to_end_the_keeper_ends_the_loop(tmp_path):
    (tmp_path / "loop_cmd.sh").write_text("exec sleep 300")
    p = subprocess.Popen([str(RL / "keep_loop.sh"), str(tmp_path)], stdout=subprocess.DEVNULL)
    for _ in range(100):
        if (tmp_path / "loop.pid").exists() and (tmp_path / "loop.pid").read_text().strip():
            break
        time.sleep(0.05)
    child = int((tmp_path / "loop.pid").read_text())
    time.sleep(0.2)
    p.send_signal(signal.SIGTERM)
    assert p.wait(20) == 0
    for _ in range(100):
        if not LP.pid_alive(child):
            break
        time.sleep(0.05)
    assert not LP.pid_alive(child) and not (tmp_path / "keep.pid").exists()


# ------------------------------------------------------------------------------------------------ run_env.sh
def test_a_second_start_reads_its_settings_back(tmp_path):
    (tmp_path / "run.env").write_text('declare -- SERVER_CARD="7,6"\ndeclare -x LR="4e-5"\ndeclare -- UNTIL="09:00"\ndeclare -- LOOP_ARGS="--ent 0.01 --x \\"a b\\""\ndeclare -- PLAN_ARGS=""\n')
    say = ". " + str(RL / "run_env.sh") + '; read_back "$1/run.env" SERVER_CARD LR UNTIL LOOP_ARGS PLAN_ARGS NEW; : "${NEW:=default}" "${PLAN_ARGS=unset}"; printf "%s|" "$SERVER_CARD" "$LR" "$UNTIL" "$LOOP_ARGS" "$PLAN_ARGS" "$NEW"'
    clean = {k: v for k, v in os.environ.items() if k not in ("SERVER_CARD", "LR", "UNTIL", "LOOP_ARGS", "PLAN_ARGS", "NEW")}
    out = subprocess.run(["bash", "-uc", say, "x", str(tmp_path)], env=dict(clean, LR="1e-5"), capture_output=True, text=True)
    assert out.stdout == '7,6|1e-5|09:00|--ent 0.01 --x "a b"||default|', out.stderr           # the environment wins, then the file, then the default
    out = subprocess.run(["bash", "-uc", say, "x", str(tmp_path / "nothing")], env=clean, capture_output=True, text=True)
    assert out.returncode != 0 or out.stdout.startswith("|")                                    # no file: nothing is set


def test_start_run_keeps_every_setting_it_uses():
    s = (RL / "start_run.sh").read_text()
    names = s[s.index('NAMES="') + 7:]
    names = names[:names.index('"')].split()
    import re
    used = set(re.findall(r'"\$\{([A-Z_]+):=', s))
    assert used <= set(names) and "declare -p $NAMES" in s


# ------------------------------------------------------------------------------------------------ what a second start cannot change
A, B = "l6_lab1_gc_monitored_ester", "l6_lab2_water_panel"
SAID = {"TASK": f"{A},{B}", "SLOTS": "1-4", "STARTS": "4", "RUA_TURNS": "12,pipette=24", "RUA_OLD_TURNS": "whole"}


def without(*names):
    return {k: v for k, v in os.environ.items() if k not in names}


@pytest.fixture
def planned(tmp_path, monkeypatch):
    """A run that was started once: its plan and its settings."""
    from rua.rl_lab import fleet as FL
    for k, v in SAID.items():
        monkeypatch.setenv(k, v)
    run = tmp_path / "run"
    FL.main(["plan", "--run", str(run), "--task", SAID["TASK"], "--slots", SAID["SLOTS"], "--cards", "4", "--starts", SAID["STARTS"]])
    (run / "run.env").write_text("".join(f'declare -x {k}="{v}"\n' for k, v in SAID.items()))
    for k in SAID:
        monkeypatch.delenv(k)
    return run


@pytest.mark.parametrize("now,refused", [({}, ""), (SAID, ""), ({"TASK": f"{B},{A}", "SLOTS": "1,2,3-4"}, ""), ({"TASK": "", "STARTS": ""}, ""),
                                         ({"TASK": A}, f"TASK {A},{B}, not {A}"), ({"SLOTS": "1-8"}, "SLOTS 1-4, not 1-8"), ({"STARTS": "3"}, "STARTS 4, not 3"),
                                         ({"RUA_TURNS": "12"}, "RUA_TURNS 12,pipette=24, not 12"), ({"RUA_OLD_TURNS": "cut"}, "RUA_OLD_TURNS whole, not cut")])
def test_a_second_start_with_another_plan_is_refused_in_one_line(planned, now, refused):
    out = subprocess.run(["bash", "-uc", ". " + str(RL / "run_env.sh") + '; same_plan "$1"', "x", str(planned)], env=dict(without(*SAID), **now), capture_output=True, text=True)
    assert (out.returncode, out.stderr.count("\n")) == ((1, 1) if refused else (0, 0)), out.stderr
    assert refused in out.stderr


def test_a_first_start_has_nothing_to_keep(tmp_path):
    assert subprocess.run(["bash", "-uc", ". " + str(RL / "run_env.sh") + '; same_plan "$1"', "x", str(tmp_path)], env=dict(without(*SAID), TASK=A)).returncode == 0


def test_the_refusal_comes_before_anything_is_written_or_started(planned):
    (planned / "code").mkdir()                                                  # (an empty copy of the code: if it went on, there would be nothing to start)
    kept = {f.name: f.read_text() for f in planned.iterdir() if f.is_file()}
    out = subprocess.run(["bash", str(RL / "start_run.sh"), str(planned)], env=dict(without(*SAID), SLOTS="1-8", SERVER_PORT="9", EYES_PORT0="1"), capture_output=True, text=True, timeout=120)
    assert out.returncode == 1 and "SLOTS 1-4, not 1-8" in out.stderr and not out.stdout
    assert kept == {f.name: f.read_text() for f in planned.iterdir() if f.is_file()} and not list((planned / "logs").iterdir())


# ------------------------------------------------------------------------------------------------ no run folder said
@pytest.mark.parametrize("cmd", (["host_up.sh", "x", "x", "x"], ["eyes_up.sh", "x", "x", "x"], ["serve_policy.sh", "status"]))      # (x: no slot, no card: nothing could start)
def test_the_programs_say_that_they_need_a_run_folder(cmd):
    out = subprocess.run(["bash", str(RL / cmd[0]), *cmd[1:]], env=without("RL_ROOT", "RL_CKPT"), capture_output=True, text=True, timeout=300)
    assert out.returncode == 2 and out.stderr.count("\n") == 1 and out.stderr.startswith(cmd[0] + ": RL_") and not out.stdout


def test_fleet_asks_which_run(monkeypatch):
    from rua.rl_lab import fleet as FL
    monkeypatch.delenv("RL_ROOT", raising=False)
    with pytest.raises(SystemExit, match="--run"):
        FL.main(["status"])
