"""HOST2_FORCE_REST (rua/host2/force_rest.py): a reset that names the only room takes the mark 'a force is set' away and leaves the same buffers; at 0 nothing is touched."""
import numpy as np
import pytest

from rua.host2 import force_rest as F

wp = pytest.importorskip("warp")
torch = pytest.importorskip("torch")
BUF = ("_global_force_w", "_global_torque_w", "_global_force_at_com_w", "_local_force_b", "_local_torque_b", "_out_force_b", "_out_torque_b")


def composer(n):
    W = pytest.importorskip("isaaclab.utils.wrench_composer").WrenchComposer

    class C(W):                                       # a class of its own: the real one is not patched by a test
        pass

    c = object.__new__(C)
    c.num_envs, c.num_bodies, c.device = n, 1, "cpu"
    c._ALL_ENV_INDICES = wp.array(np.arange(n, dtype=np.int32), dtype=wp.int32, device="cpu")
    for b in BUF:
        setattr(c, b, wp.array(np.full((n, 1, 3), 2.5, np.float32), dtype=wp.vec3f, device="cpu"))
    c._active = c._dirty = True
    return C, c


def zeros(c):
    return [not getattr(c, b).numpy().any() for b in BUF]


@pytest.mark.parametrize("ids", [torch.tensor([0]), torch.tensor([0], dtype=torch.int32), [0], slice(None)])
def test_the_only_room(monkeypatch, ids):
    monkeypatch.setenv("HOST2_FORCE_REST", "0")
    C, c = composer(1)
    assert F.install(C) == {"force_rest": "0"} and not hasattr(C.reset, "_fr_orig")
    if not isinstance(ids, slice):
        c.reset(env_ids=ids)
        assert c._active and all(zeros(c))            # the fault: no force left, the mark stays
    monkeypatch.setenv("HOST2_FORCE_REST", "1")
    C, d = composer(1)
    F.install(C)
    d.reset(env_ids=ids)
    assert all(zeros(d)) and isinstance(d, C)
    assert all(d.active for _ in range(F.WAIT)) and d._active      # as before for ten seconds: a hand takes hold again
    assert not d.active and not d._active and not d._dirty and type(d) is C and all(zeros(d))
    monkeypatch.setenv("HOST2_FORCE_REST", "0")
    F.install(C)
    assert not hasattr(C.reset, "_fr_orig")           # taken out again


def test_a_new_force_begins_anew(monkeypatch):
    monkeypatch.setenv("HOST2_FORCE_REST", "1")
    C, c = composer(1)
    got = []
    C.add_forces_and_torques_index = lambda self, **k: got.append(k) or setattr(self, "_active", True)
    F.install(C)
    c.reset(env_ids=[0])
    for _ in range(F.WAIT):
        assert c.active
    c.add_forces_and_torques_index(torques=1, env_ids=[0], is_global=True)
    assert got == [dict(torques=1, env_ids=[0], is_global=True)] and type(c) is C
    assert all(c.active for _ in range(3 * F.WAIT))    # a force that is set stays set
    c.reset(env_ids=[0])
    assert all(c.active for _ in range(F.WAIT)) and not c.active
    c._active = True
    c.reset(env_ids=[0])
    c.reset()
    assert type(c) is C and not c._active               # a reset without a name, as every new room makes it, at once


def test_every_setter_is_there():
    W = pytest.importorskip("isaaclab.utils.wrench_composer").WrenchComposer
    import inspect
    assert {k for k, f in vars(W).items() if inspect.isfunction(f) and "self._active = True" in inspect.getsource(f)} == set(F.SETTERS)


def test_more_rooms_stay_as_they_were(monkeypatch):
    monkeypatch.setenv("HOST2_FORCE_REST", "1")
    C, c = composer(2)
    F.install(C)
    c.reset(env_ids=torch.tensor([1]))
    assert c._active and c._global_force_w.numpy()[0].any() and not c._global_force_w.numpy()[1].any()
    c.reset(env_ids=torch.tensor([0, 1]))
    assert c._active                                  # one room only is meant
    c.reset()
    assert not c._active


def test_empty_and_foreign_numbers():
    assert not F.names_all([], 1) and not F.names_all(None, 1) and not F.names_all([1], 1) and not F.names_all([0], 2)
    assert F.names_all(wp.array(np.zeros(1, np.int32), dtype=wp.int32, device="cpu"), 1)


def test_twice(monkeypatch):
    monkeypatch.setenv("HOST2_FORCE_REST", "1")
    C, c = composer(1)
    F.install(C)
    r = C.reset
    F.install(C)
    assert C.reset is r                               # every new room installs again: once only


def test_it_is_put_in_and_reported():
    from rua.host2 import fastpaths
    s = open(fastpaths.__file__).read()
    assert '"force_rest": ("HOST2_FORCE_REST", "0", "0"' in s and "_FR.install()" in s and "force_rest.report()" in s
