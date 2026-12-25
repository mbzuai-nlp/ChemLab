"""a development simulator (slots 61 to 95) takes the second thread of another one's core when no whole core is free; never a core of
slots 1 to 60, of the service / common reservations or of anybody else's program."""
import os
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rua.host2 import cores as C  # noqa: E402


class NoFree(RuntimeError):
    pass


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """A made-up /proc: {pid: (arguments, parent, processors)}"""
    procs, pins = {}, tmp_path / "pins"
    pins.mkdir()
    real_read, real_text, real_exists = Path.read_bytes, Path.read_text, os.path.exists

    def rb(self):
        q = str(self).split("/")
        return procs[int(q[2])][0].replace(" ", "\0").encode() if q[1] == "proc" else real_read(self)

    def rt(self, *a, **k):
        q = str(self).split("/")
        return f"{q[2]} (python) S {procs[int(q[2])][1]} 0" if q[1] == "proc" else real_text(self, *a, **k)
    monkeypatch.setattr(Path, "read_bytes", rb)
    monkeypatch.setattr(Path, "read_text", rt)
    monkeypatch.setattr(os.path, "exists", lambda f: int(str(f).split("/")[2]) in procs if str(f).startswith("/proc/") else real_exists(f))
    monkeypatch.setattr(os, "sched_getaffinity", lambda p: set(procs[p][2]))
    monkeypatch.delenv("HOST2_SHARE_CORE", raising=False)

    def pick(*a, **k):
        raise NoFree("no free physical core")
    P = types.SimpleNamespace(HT=96, PIN_MAX_CPUS=16, PIN_DIR=pins, _all_pids=lambda: [str(p) for p in procs], NoFreeCores=NoFree, pick_cores=pick,
                              release_cores=lambda f: Path(f).unlink(missing_ok=True))
    procs[os.getpid()] = ("pytest", 1, range(192))
    return types.SimpleNamespace(P=P, procs=procs, pins=pins, tmp=tmp_path,
                                 sim=lambda pid, slot, core: procs.update({pid: (f"python run_frozen.py --port {19100 + slot} --out /r/hosts/slot{slot} ", 1, (core, core + 96))}))


def test_takes_the_core_of_one_development_simulator(lab):
    lab.sim(900, 5, 40), lab.sim(901, 61, 70)
    cpus, node, resv = C.choose(lab.tmp / "hosts/slot62", 62, 1, P=lab.P)
    assert cpus == "70,166" and node == 1 and resv.read_text() == "70,166"


def test_never_a_core_of_the_training(lab):
    lab.sim(900, 5, 40), lab.sim(901, 60, 41)
    with pytest.raises(NoFree):
        C.choose(lab.tmp / "hosts/slot62", 62, 1, P=lab.P)


def test_a_training_slot_never_shares(lab):
    lab.sim(901, 61, 70)
    for s in (1, 60):
        with pytest.raises(NoFree):
            C.choose(lab.tmp / f"hosts/slot{s}", s, 1, P=lab.P)


def test_two_on_a_core_are_enough_also_while_one_starts(lab):
    lab.sim(901, 61, 70), lab.sim(902, 62, 71), lab.sim(903, 63, 71)
    a = C.share(64, lab.P)
    assert a[0] == "70,166"
    a[2].rename(lab.pins / "cpus.pool.901.64")                                 # another start's reservation, its process alive
    assert C.share(65, lab.P) is None


def test_not_beside_a_strangers_program_nor_on_a_reserved_core(lab):
    lab.sim(901, 61, 70), lab.sim(902, 62, 50), lab.sim(903, 63, 72)
    lab.procs[904] = ("somebody.py", 1, (70,))
    (lab.pins / "cpus.run_common").write_text("48,49,50,146")
    (lab.pins / "cpus.pool.901.7").write_text("72,168")                        # kept for a training's slot that is down
    assert C.share(64, lab.P) is None


def test_a_simulators_own_shells_are_the_simulator(lab):
    lab.sim(901, 61, 70)
    lab.procs[905] = ("bash -c x", 901, (70, 166))
    lab.procs[906] = ("chemlab robot", 905, (70, 166))
    assert C.share(64, lab.P)[0] == "70,166"


def test_at_most_24_and_the_switch(lab, monkeypatch):
    lab.sim(901, 61, 70)
    monkeypatch.setenv("HOST2_SHARE_CORE", "0")
    assert C.share(64, lab.P) is None
    monkeypatch.delenv("HOST2_SHARE_CORE")
    for i in range(22):
        lab.procs[1000 + i] = (f"python run_frozen.py --port {19162 + i} --out /r/hosts/slot{62 + i} ", 1, range(192))
    assert C.share(90, lab.P)[0] == "70,166"                                   # the 24th
    lab.procs[1100] = ("python run_frozen.py --port 19191 --out /r/hosts/slot91 ", 1, range(192))
    (lab.pins / f"cpus.pool.{os.getpid()}.90").unlink()
    assert C.share(90, lab.P) is None                                          # 24 others are up


def test_the_number_comes_from_the_shared_file(lab):
    assert C.dev_max(lab.P) == 24
    for text, n in (("35 until 15:40", 35), ("nonsense", 24), ("", 24), ("99", 35), ("1", 1)):
        (lab.pins / "DEV_MAX").write_text(text)
        assert C.dev_max(lab.P) == n
    lab.sim(901, 61, 70)
    assert C.share(64, lab.P) is None                                          # 1 is up, 1 may be
    (lab.pins / "DEV_MAX").write_text("2")
    assert C.share(64, lab.P)[0] == "70,166"


def test_a_whole_free_core_comes_first(lab):
    lab.sim(901, 61, 70)
    f = lab.pins / "x"
    lab.P.pick_cores = lambda *a, **k: ("47,143", 0, f)
    assert C.choose(lab.tmp / "hosts/slot62", 62, 1, P=lab.P)[0] == "47,143"
