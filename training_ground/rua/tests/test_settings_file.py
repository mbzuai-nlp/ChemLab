"""rl_lab/settings.env: whoever starts a simulator, a driver or a training without naming a setting gets the lab this version is played with."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILE = ROOT / "rua/rl_lab/settings.env"
SET = dict(x.split("=", 1) for x in FILE.read_text().splitlines() if "=" in x and not x.startswith("#"))


def new_process(code, **env):
    """What a fresh Python with no setting of ours in its environment says."""
    bare = {k: v for k, v in os.environ.items() if not re.match(r"(HOST2|RUA|RL)_", k)}
    p = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, env=dict(bare, PYTHONPATH=str(ROOT), **env), capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr[-800:]
    return p.stdout


def test_a_process_that_names_nothing_gets_them_and_a_set_value_stays():
    ask = f"import json, os, rua; print(json.dumps({{k: os.environ.get(k) for k in {sorted(SET)}}}))"
    assert len(SET) >= 80 and json.loads(new_process(ask)) == SET
    assert json.loads(new_process(ask, HOST2_GRIP_HANDLE="0")) == {**SET, "HOST2_GRIP_HANDLE": "0"}
    assert set(json.loads(new_process(ask, RL_SETTINGS="0")).values()) == {None}


def test_a_simulator_started_alone_gets_them_too(tmp_path):
    """host_up.sh with nothing named; a script that writes down what it is called with stands in for the simulator's Python."""
    (tmp_path / "py").write_text("#!/bin/bash\nprintf '%s\\n' \"$@\" > \"$ARGS\"\n")
    (tmp_path / "py").chmod(0o755)
    bare = {k: v for k, v in os.environ.items() if not re.match(r"(HOST2|RUA|RL)_", k)}
    r = subprocess.run(["bash", str(ROOT / "rua/rl_lab/host_up.sh"), "1", "0", "19101"], capture_output=True, text=True, timeout=60,
                       env=dict(bare, RL_ROOT=str(tmp_path / "run"), RL_SIM_PY=str(tmp_path / "py"), ARGS=str(tmp_path / "args")))
    assert r.returncode == 0, r.stderr[-800:]
    got = dict(x.split("=", 1) for x in (tmp_path / "args").read_text().splitlines() if re.match(r"(HOST2|RUA)_[A-Z0-9_]+=", x))
    assert len(set(got) & set(SET)) > 70 and {k: got[k] for k in got if k in SET and got[k] != SET[k]} == {}


def test_a_new_plan_holds_them_with_what_is_named_over_them(tmp_path):
    plan = lambda run, *more, **env: new_process("import sys; sys.argv[1:] = %r; from rua.rl_lab import fleet; fleet.main()" % (      # noqa: E731
        ["plan", "--run", str(run), "--slots", "1-2", "--cards", "0", "--starts", "1", *more],), **env)
    plan(tmp_path / "a")
    a = json.loads((tmp_path / "a/fleet.json").read_text())
    assert {**a["host_env"], **a["driver"]["env"]} == SET
    plan(tmp_path / "b", "--host-env", "HOST2_GRIP_HANDLE=0", HOST2_LOST_TURNS="4,4")
    b = json.loads((tmp_path / "b/fleet.json").read_text())["host_env"]
    assert b == {**a["host_env"], "HOST2_GRIP_HANDLE": "0", "HOST2_LOST_TURNS": "4,4"}


def test_the_step_lists_belong_to_the_rooms_the_simulators_get(tmp_path):
    """Whoever asks for a task's list without naming a room gets the one of the room that starts: counted by another list, step 40 is another step."""
    ask = ("import json, os; from rua.rl_lab import fleet as F; rooms = json.loads(os.environ['WITH']); "
           "print(json.dumps({t: [str(F.verbs_file(t, e)) for e in (None, {}, rooms)] for t in F.VERBS}))")
    got = json.loads(new_process(ask, WITH=json.dumps(SET)))
    assert len(got) == 10 and {t: v for t, v in got.items() if len(set(v)) > 1} == {}
    for t, v in (x.split("=") for x in SET["HOST2_ROOM_INVENTORY"].split(",")):
        assert (ROOT / f"rua/host2/room/inventories/{t}.{v}.json").is_file() and (v == "tools" or f"_{v}_" in Path(got[t][0]).name)
