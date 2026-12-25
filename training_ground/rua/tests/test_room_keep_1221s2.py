"""HOST2_ROOM_KEEP - the carrier's pre-pass is run once per host; a later open puts the plug-ins' state after it
back (the same state as a real run), proof mode runs it again and compares; off: the build's pre-pass every time."""
from __future__ import annotations

import sys
import types

import pytest


def _fake(monkeypatch):
    plug = types.ModuleType("fake_plugin_p6")
    plug._RUN = {}
    plug.calls = {"n": 0}

    def prepass_begin(tid, gold):
        return True
    plug.prepass_begin = prepass_begin
    eg = types.ModuleType("embodied_gold")
    eg.LOG = {"plugins": ["fake_plugin_p6"]}
    eg.WT = types.SimpleNamespace(STATE={"trace": [1], "requests": [2], "world": 3, "start": 4})

    def prepass(tid, out):
        plug.calls["n"] += 1
        plug._RUN.clear()
        plug._RUN.update(task=tid, plan=[tid, "a", {"k": 1}], noise=plug.calls.get("forge", 0))
        eg.WT.STATE.update(trace=[], requests=[], world=None, start=None)
        return True
    eg.prepass = prepass
    monkeypatch.setitem(sys.modules, "embodied_gold", eg)
    monkeypatch.setitem(sys.modules, "fake_plugin_p6", plug)
    return eg, plug


@pytest.fixture()
def F6(monkeypatch):
    from rua.host2 import fastpaths_perf6 as F6

    monkeypatch.setitem(F6._PRE, "orig", None)
    monkeypatch.setitem(F6._PRE, "cache", {})
    monkeypatch.setitem(F6.P6, "room_keep", {"on": False, "installed": None, "hits": 0, "misses": 0, "compared": 0, "mismatches": 0,
                                            "saved_s": 0.0, "run_s": [], "first_mismatch_key": None})
    return F6


def test_kept_state_equals_a_real_run(F6, monkeypatch):
    eg, plug = _fake(monkeypatch)
    assert F6.install_prepass_memo("1")["room_keep"] == "on"
    assert eg.prepass("t1", "/tmp/x") is True
    ref = dict(plug._RUN)
    plug._RUN["plan"] = ["changed by the gold run"]
    eg.WT.STATE["trace"] = [9]
    assert eg.prepass("t1", "/tmp/x") is True
    assert plug.calls["n"] == 1 and plug._RUN == ref and eg.WT.STATE["trace"] == []
    plug._RUN["plan"].append("x")                       # the kept copy is not shared
    eg.prepass("t1", "/tmp/x")
    assert plug._RUN == ref
    eg.prepass("t2", "/tmp/x")                          # another carrier: run for real
    assert plug.calls["n"] == 2
    R = F6.P6["room_keep"]
    assert (R["hits"], R["misses"]) == (2, 2)
    assert F6.install_prepass_memo("1")["room_keep"] == "already"


def test_shadow_compares_and_sees_a_difference(F6, monkeypatch):
    eg, plug = _fake(monkeypatch)
    F6.install_prepass_memo("shadow")
    eg.prepass("t1", "/tmp/x")
    eg.prepass("t1", "/tmp/x")
    R = F6.P6["room_keep"]
    assert plug.calls["n"] == 2 and R["compared"] == 1 and R["mismatches"] == 0
    plug.calls["forge"] = 1                             # a pre-pass that plans differently
    eg.prepass("t1", "/tmp/x")
    assert R["compared"] == 2 and R["mismatches"] == 1


def test_off_runs_the_build(F6, monkeypatch):
    eg, plug = _fake(monkeypatch)
    F6.install_prepass_memo("0")
    eg.prepass("t1", "/tmp/x")
    eg.prepass("t1", "/tmp/x")
    assert plug.calls["n"] == 2


def test_setting_default_off_and_documented():
    from pathlib import Path

    from rua.host2 import fastpaths as FP

    assert FP.SETTINGS["room_keep"][:3] == ("HOST2_ROOM_KEEP", "0", "0")
    root = Path(__file__).resolve().parents[2]
    assert "HOST2_ROOM_KEEP" in (root / "rua/host2/env_host2.sh").read_text()
    assert "HOST2_ROOM_KEEP" in (root / "rua/host2/SPEED.md").read_text()


def test_memo_put_on_when_the_build_imports_it(F6, monkeypatch, tmp_path):
    (tmp_path / "embodied_gold.py").write_text("LOG = {'plugins': []}\nWT = None\nRUNS = []\n"
                                               "def prepass(tid, out):\n    RUNS.append(tid)\n    return False\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "embodied_gold", raising=False)
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    assert "waiting" in F6.install_prepass_memo("1")["room_keep"]
    import importlib

    eg = importlib.import_module("embodied_gold")
    assert getattr(eg.prepass, "_p6", False) and F6.P6["room_keep"].get("watch") == "on"
    eg.prepass("t", "/tmp/x")
    eg.prepass("t", "/tmp/x")
    assert eg.RUNS == ["t"]
    assert not [f for f in sys.meta_path if type(f).__name__ == "_Watch"]
