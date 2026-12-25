"""HOST2_CONTENT_CLAMPED: what is pipetted into a tube that a closed clamp holds stays its weight when the clamp lets go.  The clamp of the build (labware_clamp.ClampHold) makes the thing it
holds 1000 times as heavy (inertia 100000 times) and writes back, when it opens, what it read when its jaws came."""
import types

import torch

from rua.host2.room import content_mass as CMA
from rua.tests.test_caps3_1222 import _room


class Hold:
    """ClampHold's weights, word for word (_mass_scale), on the test's own body"""
    pin_mass_scale, pin_inertia_scale, env_i = 1000.0, 1.0e5, 0

    def __init__(self, view):
        self.view, self.state, self._m0, self._I0 = view, "held", None, None
        self._mass_scale(self.pin_mass_scale, self.pin_inertia_scale)

    @property
    def pinned(self):
        return self.state in ("pinned", "held")

    def _mass_scale(self, k, k_inertia=None):
        k_inertia = k if k_inertia is None else k_inertia
        if self._m0 is None:
            with torch.inference_mode():
                self._m0, self._I0 = self.view.m.reshape(1, 1).clone(), self.view.i.reshape(1, 1, 9).clone()
        self.view.m, self.view.i = (self._m0[0:1, 0] * k).clone(), (self._I0[0:1, 0] * k_inertia).clone()

    def open(self):
        self._mass_scale(1.0)
        self.state = "free"


FILL = [{"verb_class": "pipette", "plan": {"source": "std", "target": "tube", "kg": 0.00024}}]


def clamped(monkeypatch, on):
    monkeypatch.setenv("HOST2_CONTENT_MASS", "1")
    monkeypatch.setenv("HOST2_CONTENT_CLAMPED", on)
    inner, inv, _g, scene = _room({"std": 0.0328, "tube": 0.00231}, {"std": {"water": 0.1}, "tube": {}})
    body, v = types.SimpleNamespace(obj_mass={"b_tube": 0.00231}), scene["b_tube"].root_view
    CMA.start(inner, inv, body)
    h = Hold(v)
    inner.dclamps = {"hood": dict(hold=h, obj="b_tube", closing=True), "bench": dict(hold=None, obj=None)}
    return inner, body, v, h


def test_as_it_was(monkeypatch):
    inner, body, v, h = clamped(monkeypatch, "0")
    assert abs(float(v.m[0]) - 2.31) < 1e-6
    CMA.passed(inner, FILL, body)
    assert abs(float(v.m[0]) - 0.00255) < 1e-8                                           # its own weight in a closed clamp, the inertia still 100 times too large
    assert 90 < float(v.i[0, 0]) / 0.00255 < 110
    h.open()
    assert abs(float(v.m[0]) - 0.00231) < 1e-8                                           # what went in is gone from its weight


def test_what_went_in_stays(monkeypatch):
    inner, body, v, h = clamped(monkeypatch, "1")
    for _ in range(2):                                                                   # the helper reads the list again at every call: nothing adds up
        inner._content_mass["kg"].update(std=0.1, tube=0.0)
        assert CMA.passed(inner, FILL, body)["tube"] in (2.5, 2.6)
        assert abs(float(v.m[0]) - 2.55) < 1e-5 and abs(float(v.i[0, 0]) / (0.00255 * 1e5) - 1) < 1e-4      # the clamp's factors stay on while it is closed
    assert abs(body.obj_mass["b_tube"] - 0.00255) < 1e-8
    h.open()
    assert abs(float(v.m[0]) - 0.00255) < 1e-8 and abs(float(v.i[0, 0]) / 0.00255 - 1) < 1e-4
    assert CMA.passed(inner, [{"verb_class": "pour", "plan": {"source": "tube", "target": "std", "kg": 0.00024}}], body)["tube"] == 2.3      # open again: the ordinary way


def test_the_empty_weight_is_never_read_with_the_clamps_factor(monkeypatch):
    inner, body, v, h = clamped(monkeypatch, "1")
    inner._content_mass["empty"].pop("tube")
    CMA.passed(inner, FILL, body)
    assert abs(inner._content_mass["empty"]["tube"] - 0.00231) < 1e-8
    h.open()
    assert abs(float(v.m[0]) - 0.00255) < 1e-8


def test_a_clamp_that_let_go_or_holds_something_else_is_not_asked(monkeypatch):
    inner, body, v, h = clamped(monkeypatch, "1")
    assert CMA._pin(inner, "b_std") is None and CMA._pin(inner, "b_tube") is h
    h.open()
    assert CMA._pin(inner, "b_tube") is None and CMA._pin(types.SimpleNamespace(), "b_tube") is None
