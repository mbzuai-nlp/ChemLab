"""HOST2_PART_QUICK: the hand alone is looked at first at all places at one go; the ways named are the same, the refusing check is asked less often."""
from types import SimpleNamespace as NS

import numpy as np

from rua.skills import _neck as NK
from rua.tests.test_neck_fact_1224 import BASE, WD, lab, prof, thing  # noqa: F401 - the fixture


def _ask(lab, monkeypatch, quick, room):
    monkeypatch.setenv(NK.PART_ENV, "1")
    monkeypatch.setenv("HOST2_PART_QUICK", quick)
    monkeypatch.setattr(WD, "measure", lambda _s, _d: prof(lambda _z: 0.050, 0.070))
    lab.__dict__.pop("_part_open", None)
    lab.ad.clear_mm, n, looks = 60.0, [0], [0]
    was = type(lab.ad).openings

    def openings(bs, h, poses, tried=None, whole=False):
        n[0] += 1
        return {k: v if room(np.asarray(poses[k][0])) else [] for k, v in was(lab.ad, bs, h, poses, tried, whole).items()}

    def stand_look(_bs, _h, _shape, open_m, deep=None):
        looks[0] += 1
        return NS(hand=lambda xyz, Rs: np.array([1e3 * open_m <= 60.0 and room(np.asarray(p)) for p in xyz]))
    monkeypatch.setattr(lab.ad, "openings", openings, raising=False)
    monkeypatch.setattr(lab.ad, "stand_look", stand_look, raising=False)
    d = thing(n="beaker", r=0.025, h=0.070, top=BASE + [0, 0, 0.070])
    return NK.part_open(lab, d, "right", 0.050), n[0], looks[0]


def test_same_ways_fewer_questions(lab, monkeypatch):  # noqa: F811
    high = lambda p: p[2] > BASE[2] + 0.075          # noqa: E731 - room only above a rim
    for room in (lambda p: True, high, lambda p: False):
        a, na, la = _ask(lab, monkeypatch, "0", room)
        b, nb, lb = _ask(lab, monkeypatch, "1", room)
        assert repr(a) == repr(b) and nb <= na and la == 0 and lb > 0
    assert a == [] and na > 0 and nb == 0


def test_a_body_that_does_not_look_is_asked_as_before(lab, monkeypatch):  # noqa: F811
    a, na, _ = _ask(lab, monkeypatch, "0", lambda p: True)
    monkeypatch.setenv("HOST2_PART_QUICK", "1")
    monkeypatch.setattr(lab.ad, "stand_look", lambda *_a: None, raising=False)
    lab.__dict__.pop("_part_open", None)
    assert repr(NK.part_open(lab, thing(n="beaker", r=0.025, h=0.070, top=BASE + [0, 0, 0.070]), "right", 0.050)) == repr(a)
