"""RUA_OLD_TURNS (the earlier turns of a try stay in the prompt as they were) travels from the start command to every driver and into every row"""
import json
import subprocess
from pathlib import Path

import pytest

from rua.rl_lab import evaluate as EV
from rua.rl_lab import fleet as FL

RL = Path(FL.__file__).resolve().parent
TASK = "l6_lab1_gc_monitored_ester"


@pytest.mark.parametrize("env,want", [({"RUA_OLD_TURNS": "whole", "RUA_TURNS": "12,pipette=24"}, {"RUA_OLD_TURNS": "whole", "RUA_TURNS": "12,pipette=24"}),
                                      ({"RUA_OLD_TURNS": "cut"}, {"RUA_OLD_TURNS": "cut"}), ({}, None)])
def test_a_plan_keeps_it_for_every_driver(tmp_path, monkeypatch, capsys, env, want):
    for k in ("RUA_OLD_TURNS", "RUA_TURNS"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    FL.main(["plan", "--run", str(tmp_path / "run"), "--slots", "1-2", "--cards", "4", "--task", TASK])
    assert json.loads((tmp_path / "run" / "fleet.json").read_text())["driver"].get("env") == want


def test_the_start_script_and_the_exam_take_whole_turns_unless_told_otherwise():
    s = (RL / "start_run.sh").read_text()
    line = next(x for x in s.splitlines() if "RUA_OLD_TURNS:=" in x)
    for told, want in (("", "whole"), ("RUA_OLD_TURNS=cut; ", "cut")):
        assert subprocess.run(["bash", "-c", f"unset RUA_OLD_TURNS; {told}{line}\nenv | grep ^RUA_OLD_TURNS"], capture_output=True, text=True).stdout.strip() == "RUA_OLD_TURNS=" + want
    kept = [x for x in s.splitlines() if x.startswith(("NAMES=", "declare -p"))]
    assert any("RUA_OLD_TURNS" in x for x in kept)                         # a second start of the same run finds it in run.env
    assert 'os.environ.get("RUA_OLD_TURNS", "whole")' in Path(EV.__file__).read_text()


@pytest.mark.parametrize("told,want", [(None, "whole"), ("", "whole"), ("whole", "whole"), ("cut", "cut")])
def test_a_driver_started_by_hand_reads_the_same_prompts_as_training(monkeypatch, told, want):
    from rua.host2 import step_session as SS
    monkeypatch.delenv("RUA_OLD_TURNS", raising=False)
    if told is not None:
        monkeypatch.setenv("RUA_OLD_TURNS", told)
    assert SS.old_turns() == want


def test_every_row_says_it(monkeypatch):
    src = {n: (RL.parent / n).read_text() for n in ("host2/step_session.py", "host2/labtask/run.py", "host2/labtask/executor.py")}
    assert all('"old_turns"' in t for t in src.values())
