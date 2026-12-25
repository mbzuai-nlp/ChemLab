"""rua/host2/light_solver.py (12-22/23 an earlier check): more solver passes for a very light cap, only while it is off its container; no mass, friction or shape changes; off = nothing."""
import pytest

from rua.host2 import light_solver as LS


def test_the_switch(monkeypatch):
    for v, n in ((None, 0), ("0", 0), ("", 0), ("255", 255), ("400", 255), ("x", 0)):
        monkeypatch.delenv(LS.ENV, raising=False) if v is None else monkeypatch.setenv(LS.ENV, v)
        assert LS.iterations() == n and LS.on() == (n > 0)


def test_the_mass_limit_leaves_the_bottles_caps_alone(monkeypatch):
    monkeypatch.delenv(LS.MAX_G, raising=False)
    assert 0.00024 < LS.limit_kg() < 0.0019                                        # a 2 ml vial's cap; not the vial (1.96 g), not a GL45 cap (15 g)
    for v, kg in (("25", 0.025), ("x", 0.001), ("", 0.001)):
        monkeypatch.setenv(LS.MAX_G, v)
        assert abs(LS.limit_kg() - kg) < 1e-9


def test_many_passes_only_while_the_cap_is_off():
    state, wrote = {"on": True}, []
    c = LS.Cap("vial_cap", lambda: state["on"], wrote.append, 16, 255)
    c.look(); c.look()
    assert wrote == [] and c.now == 16                                              # closed: the build's own number (a closed vial went into the hand 10 of 10 times with it, 3 of 10 with 255)
    state["on"] = False
    c.look(); c.look()
    assert wrote == [255]                                                           # written once, when it comes off
    state["on"] = True
    c.look()
    assert wrote == [255, 16] and c.changes == 2
    assert LS.Cap("x", lambda: False, wrote.append, 32, 8).loose == 32               # never fewer than the build's


def test_only_light_free_bodies_are_taken(monkeypatch):
    monkeypatch.delenv(LS.MAX_G, raising=False)
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics

    st = Usd.Stage.CreateInMemory()

    def body(path, kg, fixed=False):
        p = UsdGeom.Xform.Define(st, path).GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(p).CreateKinematicEnabledAttr(fixed)
        UsdPhysics.MassAPI.Apply(p).CreateMassAttr(kg)

    body("/w/cap", 0.00024), body("/w/gl45", 0.015), body("/w/pad", 0.0005, fixed=True), body("/w/unknown", 0.0)
    assert str(LS._light_body(st, "/w/cap").GetPath()) == "/w/cap"
    assert all(LS._light_body(st, "/w/" + n) is None for n in ("gl45", "pad", "unknown", "nothing"))


def test_off_means_no_caps_are_looked_up(monkeypatch):
    monkeypatch.setenv(LS.ENV, "0")
    monkeypatch.setattr(LS, "caps_of", lambda *a: 1 / 0)
    LS.follow(object())
