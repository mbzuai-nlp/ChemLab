"""rua/host2/cores.py: a simulator that starts again gets the cores it had, also when every other core is taken meanwhile."""
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from rua.host2 import cores as C
from rua.isaac import pool as POOL


@pytest.fixture
def pool(tmp_path, monkeypatch):
    """The real pick on an empty machine of 4 physical cores: its files in tmp_path, no pinned process but those the test names."""
    pinned = {}
    monkeypatch.setattr(POOL, "PIN_DIR", tmp_path / "pins")
    monkeypatch.setattr(POOL, "PIN_KEEP", tmp_path / "none")
    (tmp_path / "pins").mkdir()
    (tmp_path / "pins" / "cpus.rest").write_text(",".join(str(c) for c in range(POOL.HT) if c not in (40, 41, 42, 43)))
    monkeypatch.setattr(POOL, "_all_pids", lambda: list(pinned))
    return SimpleNamespace(pinned=pinned, dir=tmp_path / "pins")


def other_agent(slot, want=2):
    """Somebody else's start: takes what is free, keeps it (its simulator runs on)."""
    cpus, node, resv = POOL.pick_cores(0, want, slot, prefer_node=0)
    keep = resv.with_name(f"cpus.other{slot}")
    keep.write_text(cpus)
    resv.unlink()
    return C.phys(cpus)


def test_same_cores_after_a_restart_with_the_machine_full(pool, tmp_path):
    run = tmp_path / "hosts" / "slot7"
    cpus, node, resv = C.choose(run, 7, 2)
    assert len(C.phys(cpus)) == 2 and json.loads((run / "cores.json").read_text())["cpus"] == cpus
    POOL.release_cores(resv)                                              # the start is over
    f = C.keep(run, 7, os.getpid())
    assert f.read_text() == cpus and C.keep(run, 7, os.getpid()) == f
    a = other_agent(8)                                                    # the simulator of slot 7 is down now; everybody else fills the machine
    assert not a & C.phys(cpus)
    with pytest.raises(POOL.NoFreeCores):
        other_agent(9)
    again, n2, resv2 = C.choose(run, 7, 2)
    assert (again, n2) == (cpus, node)
    POOL.release_cores(resv2)
    C.drop(run)
    assert not f.exists() and other_agent(9) == C.phys(cpus)              # the run is over: the cores are free for others


def test_the_reservation_ends_with_the_run(pool, tmp_path):
    run = tmp_path / "hosts" / "slot7"
    p = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
    cpus, _, resv = C.choose(run, 7, 2)
    POOL.release_cores(resv)
    f = C.keep(run, 7, p.pid)
    assert not other_agent(8) & C.phys(cpus) and f.exists()
    p.stdin.close()
    p.wait()
    assert other_agent(9) == C.phys(cpus) and not f.exists()              # the loop is gone: anybody's next look drops it
    with pytest.raises(POOL.NoFreeCores):                                 # and the run, started again later, does not go onto shared cores
        C.choose(run, 7, 2)


def test_a_new_loop_takes_the_reservation_over(pool, tmp_path):
    run = tmp_path / "hosts" / "slot7"
    cpus, _, resv = C.choose(run, 7, 2)
    POOL.release_cores(resv)
    p = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
    old = C.keep(run, 7, p.pid)
    new = C.keep(run, 7, os.getpid())
    assert new != old and not old.exists() and new.read_text() == cpus
    p.stdin.close()
    p.wait()
    assert C.keep(run, 7, p.pid) is None


def test_fewer_cores_than_wanted_looks_for_more_first(pool, tmp_path):
    run = tmp_path / "hosts" / "slot7"
    (pool.dir / "cpus.tight").write_text("41,42,43")
    cpus, _, resv = C.choose(run, 7, 2)                                   # one free core on the whole machine
    assert C.phys(cpus) == {40}
    POOL.release_cores(resv)
    C.keep(run, 7, os.getppid())                                          # the loop: another process than the start
    again, _, resv = C.choose(run, 7, 2)
    assert C.phys(again) == {40}                                          # still full: its own core
    POOL.release_cores(resv)
    (pool.dir / "cpus.tight").write_text("42,43")                         # one other core is free: no gain, it stays on its own
    again, _, resv = C.choose(run, 7, 2)
    assert C.phys(again) == {40}
    POOL.release_cores(resv)
    (pool.dir / "cpus.tight").unlink()
    more, _, resv = C.choose(run, 7, 2)
    assert len(C.phys(more)) == 2


def test_somebody_elses_simulator_on_the_old_cores(pool, tmp_path, monkeypatch):
    """No reservation was kept (a development host): another simulator sits on the old cores now, a free pair is taken instead."""
    run = tmp_path / "hosts" / "slot7"
    cpus, _, resv = C.choose(run, 7, 2)
    POOL.release_cores(resv)
    taken = other_agent(8, 2)
    assert taken == C.phys(cpus)
    got, _, _ = C.choose(run, 7, 2)
    assert not C.phys(got) & taken


def test_the_repair_keeps_the_cores_and_the_stop_gives_them_back():
    src = (C.Path(C.__file__).parents[1] / "rl_lab" / "fleet.py").read_text()
    assert 'CORES.keep(R / "hosts" / f"slot{s}", s, a.owner)' in src and "CORES.drop(" in src
    assert "CORES.choose(run, slot" in (C.Path(C.__file__).parent / "start_host2.py").read_text()


def test_the_loop_and_the_exam_say_whose_life_the_run_has():
    """The caller's own pid, given in so many words: a parent that is init (a detached start) would keep the cores for ever."""
    d = C.Path(C.__file__).parents[1] / "rl_lab"
    assert "--owner {os.getpid()}" in (d / "loop.py").read_text() and '"--owner", str(os.getpid())' in (d / "evaluate.py").read_text()
