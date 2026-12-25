"""a refused held start puts the vessel back into the hand, not only the hand back to where it was (run2, run3: 3 of 17 refused starts of a pour began with the vessel on the floor)."""
import contextlib
import types

import numpy as np
import pytest

from rua.host2.labtask import heldstart as HS

NSP = types.SimpleNamespace


def _scene(monkeypatch, stays_from):
    """A hand that has the vessel again from restore number `stays_from` on (1 = the first)."""
    S = {"held": "vial", "backs": []}

    def back(port, bs, *a):
        S["backs"].append(tuple(a[-1]) if isinstance(a[-1], list) else ())
        S["held"] = "vial" if len(S["backs"]) >= stays_from else None
    ad = NSP(hands=lambda bs: ("left", "right"), holding=lambda bs, h: S["held"] if h == "right" else None, gripped=lambda bs, h: None)
    monkeypatch.setattr(HS.A, "snapshot", lambda port: {"poses": {}})
    monkeypatch.setattr(HS.A, "_Hold", lambda port: contextlib.nullcontext())
    monkeypatch.setattr(HS.NS, "_back", back)
    bs = NSP(q=np.zeros(3), tgt=np.zeros(3), shape={}, root_R=np.eye(3), root_p=np.zeros(3))
    port = NSP(body=(bs,), _inner=lambda: NSP(docked={}, hold=lambda s: None), SC=NSP(STATE={"adapter": ad}))
    b = HS.Before(port, NSP(shape_cmd={}, _knocked_told={}))
    S["held"] = None                               # lost in the try
    b.back()
    return S["backs"], b.lost


def test_there_at_once_is_one_restore_as_before(monkeypatch):
    assert _scene(monkeypatch, 1) == ([()], [])


def test_not_there_again_the_vessel_goes_first(monkeypatch):
    assert _scene(monkeypatch, 2) == ([(), ("vial",)], [])


def test_still_missing_after_the_last_try_is_said(monkeypatch):
    backs, lost = _scene(monkeypatch, 9)
    assert len(backs) == HS.BACK_TRIES and lost == ["vial"]


def test_what_goes_first_stands_in_the_hand_before_the_fingers_move(monkeypatch):
    import torch

    from rua.host2.labtask import nearstart as NS

    said = []
    monkeypatch.setattr(NS, "_wheels", lambda port, root: said.append("wheels"))
    monkeypatch.setattr(NS.A, "put_back", lambda port, snap: said.append("rest"))
    monkeypatch.setattr(NS.A, "_god", lambda: (NSP(_write_pose=lambda inner, n, p, q: said.append((n, tuple(round(c, 6) for c in p), q))), None, None))
    inner = NSP(env=NSP(scene=NSP(env_origins=torch.tensor([[10.0, 0.0, 0.0]]))))
    bs = NSP(robot=NSP(write_joint_state_to_sim_index=lambda **k: said.append("joints")), names=["a"], shape={}, _step=lambda n: said.append("step"))
    snap = {"poses": {"vial": [10.5, 0.1, 1.1, 0.0, 0.0, 0.0, 1.0], "vial_cap": [10.6, 0.2, 0.9, 0.0, 0.0, 0.0, 1.0], "other": [10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]}}
    at = [("vial", (0.5, 0.1, 1.1), (0.0, 0.0, 0.0, 1.0)), ("vial_cap", (0.6, 0.2, 0.9), (0.0, 0.0, 0.0, 1.0))]
    NS._back(NSP(_inner=lambda: inner), bs, np.zeros(1), np.zeros(1), {}, ("",), snap, ["vial"])
    assert said == ["wheels", "joints", *at, "step", "rest"]
    said.clear()
    NS._back(NSP(_inner=lambda: inner), bs, np.zeros(1), np.zeros(1), {}, ("",), snap)
    assert said == ["wheels", "joints", "step", "rest"]
