"""fleet.py slot_env: some simulators of a plan with other settings, the rest untouched; both the simulator's start and its driver get them."""
import json
from types import SimpleNamespace as NS

import pytest

from rua.rl_lab import fleet as F


def plan(tmp_path, monkeypatch):
    p = {"host_env": {"HOST2_A": "1", "HOST2_B": "2"}, "driver": {"task": F.TASK}, "slots": {str(s): {"card": 4, "port": F.PORT0 + s, "start_verb": 1} for s in (71, 72, 73)}}
    (tmp_path / "fleet.json").write_text(json.dumps(p))
    monkeypatch.setattr(F, "root", lambda a=None: tmp_path)
    return p


def ask(slots, *env):
    return F.cmd_slot_env(NS(slots=slots, host_env=list(env) or None))


def test_named_slots_get_it_the_others_do_not(tmp_path, monkeypatch):
    old = plan(tmp_path, monkeypatch)
    ask("71,73", "HOST2_A=0", "HOST2_C=x=y")
    p = json.loads((tmp_path / "fleet.json").read_text())
    assert p["slots"]["71"]["env"] == p["slots"]["73"]["env"] == {"HOST2_A": "0", "HOST2_C": "x=y"}
    assert p["slots"]["72"] == old["slots"]["72"] and p["host_env"] == old["host_env"]
    ask("71")                                                                          # nothing named: back to the plan's
    p = json.loads((tmp_path / "fleet.json").read_text())
    assert "env" not in p["slots"]["71"] and p["slots"]["73"]["env"]


def test_a_setting_of_the_verb_lists_is_refused(tmp_path, monkeypatch):
    old = plan(tmp_path, monkeypatch)
    for bad in (("71", "HOST2_ROOM_INVENTORY=x=y"), ("71", "HOST2_UNCAP_SPILL=0"), ("5", "HOST2_A=0"), (None, "HOST2_A=0")):
        with pytest.raises(SystemExit):
            ask(*bad)
    assert json.loads((tmp_path / "fleet.json").read_text()) == old


def test_simulator_and_driver_get_the_same(tmp_path, monkeypatch):
    plan(tmp_path, monkeypatch)
    ask("72", "HOST2_A=0")
    p, seen = json.loads((tmp_path / "fleet.json").read_text()), {}
    monkeypatch.setattr(F.subprocess, "Popen", lambda cmd, **k: seen.update(env=k["env"]) or NS(pid=1))
    F.driver_up(tmp_path, 72, p["slots"]["72"], p)
    assert (seen["env"]["HOST2_A"], seen["env"]["HOST2_B"]) == ("0", "2")
    src = open(F.__file__).read()
    assert src.count('**BB.host_env(v.get("body")), **(v.get("env") or {})') == 2      # the driver's start and the simulator's
