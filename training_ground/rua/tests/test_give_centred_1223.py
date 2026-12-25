"""HOST2_GIVE_CENTRED=1: a thing that slid in the closing fingers is handed over again (rua/host2/labtask/assist.py give, slid_mm)."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.host2.labtask import assist as AS
from rua.host2.room import carry as CY, fitted as FI

G = [{"id": "a", "hand": "left", "item_in_palm": {"p": [0.1, 0.0, 0.0], "q": [0, 0, 0, 1]}}, {"id": "b", "hand": "right", "item_in_palm": {"p": [0.1, 0.0, 0.0], "q": [0, 0, 0, 1]}}]


@pytest.fixture
def lab(monkeypatch):
    """A hand at the origin of a world; slides: how far the item slides in the fingers at each hand-over, mm."""
    def make(slides, body_knows_its_palm=True):
        data, took = NS(root_link_pose_w=[[0.0, 0.0, 0.0, 0, 0, 0, 1]]), []

        def take(bs, n, g, write, watch):
            data.root_link_pose_w[0][:3] = [0.1, 1e-3 * slides[len(took)], 0.0]
            took.append(g["id"])
            return {"holding": n, "ok": True}
        ad = NS(name="x", take=take, holding=lambda bs, h: None, gripped=lambda bs, h: None)
        if body_knows_its_palm:
            ad.palm_now = lambda bs, h: (np.zeros(3), np.eye(3))
        inner = NS(scene=NS(containers={"v": "v"}), world=NS(containers={"v": NS(type_id="k")}), where=lambda n: None, cap_on=lambda n: False, env=NS(scene={"v": NS(data=data)}), pose=lambda n: ([0, 0, 0], [0, 0, 0, 1]),
                   tilt_deg=lambda q: 0.5)
        port = NS(SC=NS(STATE={"adapter": ad}), body=[object(), None, None, None, None], _inner=lambda: inner)
        port.took = took
        return port
    for name, f in dict(snapshot=lambda p: {}, _god=lambda: (None, None, NS(_detach=lambda i, n: None)), grips_for=lambda *a, **k: list(G), disturbed=lambda *a: [], _slender=lambda *a: False, _wide_mm=lambda *a: 12.0,
                        _take_back=lambda *a: None, _t=lambda x: x).items():
        monkeypatch.setattr(AS, name, f)
    monkeypatch.setattr(CY, "movers", lambda *a: ["v"])
    monkeypatch.setattr(FI, "on", lambda inner: False)
    monkeypatch.setenv("HOST2_GIVE_CENTRED", "1")
    return make


def test_a_grip_beside_the_middle_is_tried_again(lab):
    p = lab([10.0, 0.5])
    r = AS.give(p, "v")
    assert r["ok"] and r["grip"] == "a" and p.took == ["a", "a"] and "slid 10 mm" in r["tried"][0], r


def test_a_good_grip_is_taken_at_once(lab):
    p = lab([2.4])
    assert AS.give(p, "v")["ok"] and p.took == ["a"]


def test_then_the_next_grip_and_then_no(lab):
    p = lab([9.0] * AS.GIVE_TRIES + [0.0])
    r = AS.give(p, "v")
    assert r["ok"] and r["grip"] == "b" and p.took == ["a"] * AS.GIVE_TRIES + ["b"], r
    p = lab([9.0] * 9)
    r = AS.give(p, "v")
    assert not r["ok"] and p.took == ["a"] * AS.GIVE_TRIES + ["b"] * AS.GIVE_TRIES and "slid" in r["why_not"], r


def test_off_or_a_body_that_does_not_say_is_as_before(lab, monkeypatch):
    p = lab([9.0], body_knows_its_palm=False)
    assert AS.give(p, "v")["ok"] and p.took == ["a"]
    monkeypatch.setenv("HOST2_GIVE_CENTRED", "0")
    p = lab([9.0])
    assert AS.give(p, "v")["ok"] and p.took == ["a"]


def test_another_failure_is_not_tried_again(lab, monkeypatch):
    monkeypatch.setattr(AS, "disturbed", lambda port, snap, names, seen=[]: ["a bottle"] if port.took == ["a"] else [])
    monkeypatch.setattr(AS, "put_back", lambda *a, **k: {})
    p = lab([0.0, 0.0])
    p._inner().hold = lambda s: None
    r = AS.give(p, "v")
    assert r["ok"] and p.took == ["a", "b"], r


def test_a_wide_thing_may_move_a_quarter_of_its_width(lab, monkeypatch):
    monkeypatch.setattr(AS, "_wide_mm", lambda inner, n: 56.0)
    p = lab([9.0])
    assert AS.give(p, "v")["ok"] and p.took == ["a"]
