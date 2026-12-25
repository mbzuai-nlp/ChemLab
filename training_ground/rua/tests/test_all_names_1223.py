"""HOST2_ALL_NAMES=1: a vessel that is a part of an instrument and a tube's port have an answer in locate(), and the refused walk names every station (exam 12-23, Parr k 153, 133)."""
import types

import numpy as np
import pytest

from rua.host2 import step_session as SS
from rua.host2.vision import all_names as AN, names as NM

B = ["/World/envs/env_0/Articulations_Equipment_parr_4591/base_link", "/World/envs/env_0/Articulations_Equipment_parr_4591/vessel", "/World/envs/env_0/Articulations_Equipment_parr_4591/lid",
     "/World/envs/env_0/RigidObjects_Labware_vial_2ml_2"]
VESSEL, PORT, NONE = "parr_4591_vessel", "parr_4591_vessel:gas_in", "cyl_n2_rb:outlet"


@pytest.fixture
def lab(monkeypatch):
    from rua.host2.room import parts as RP

    inner = types.SimpleNamespace(scene=types.SimpleNamespace(containers={"vial_2ml_2": "vial_2ml_2"}))
    plug = types.SimpleNamespace(ports=[PORT], args=[NONE, PORT], port=lambda p: ([1.0, 2.0, 1.2], [0.0, -1.0, 0.0]))
    s = types.SimpleNamespace(inner=inner, plug=plug, ctx={}, step={"verb_class": "connect", "instruction": f"Connect {NONE} {PORT}.", "args": [NONE, PORT]})
    monkeypatch.setattr(RP, "holder", lambda i, cid: types.SimpleNamespace(iid="parr_4591", own_boxes=("parr_4591:vessel",)) if cid == VESSEL else None)
    monkeypatch.setattr(NM, "_scene_key", lambda s, idx, o: o if o in idx.big else None)
    monkeypatch.setattr(NM, "_place_target", lambda *a: None)
    monkeypatch.setattr(NM, "_o0", lambda s: np.array([10.0, 0.0, 0.0]))
    monkeypatch.setattr(NM, "panel_keys", lambda iid: [])
    monkeypatch.setattr(NM, "_joints", lambda s, k: ["lid_joint"])
    monkeypatch.setattr(NM, "_handle_target", lambda s, k, j, label, unit=None: {"name": label, "kind": "grip of a moving part"})
    return s, NM.Index(s, B)


def test_the_instruction_s_own_names(lab, monkeypatch):
    s, idx = lab
    monkeypatch.setenv(AN.ENV, "0")
    for n in (VESSEL, PORT, NONE):
        assert NM.one(s, idx, n)["why"].startswith("nothing in this lab has that name; use the names of the instruction")       # the exam's own answer
    monkeypatch.setenv(AN.ENV, "1")
    t = NM.one(s, idx, VESSEL)
    assert t["name"] == VESSEL and t["bodies"] == [1] and "a part of parr_4591" in t["kind"]
    p = NM.one(s, idx, PORT)
    assert p["disc"]["c"] == [11.0, 2.0, 1.2] and p["out"] == [0.0, -1.0, 0.0]
    assert "no body in this scene" in NM.one(s, idx, NONE)["why"]
    assert NM.one(s, idx, f"lid of {VESSEL}") == NM.one(s, idx, "lid of parr_4591")


@pytest.mark.parametrize("v", ["0", "1"])
def test_other_names_as_before(lab, monkeypatch, v):
    s, idx = lab
    monkeypatch.setenv(AN.ENV, v)
    assert NM.one(s, idx, "vial_2ml_2")["bodies"] == [3] and NM.one(s, idx, "parr_4591")["bodies"] == [0, 1, 2]
    for n in ("simpler parr", "reaction_vessel", "bench:outlet"):
        assert "nothing in this lab has that name" in NM.one(s, idx, n)["why"]
    s.plug = None                                            # a step without tubes
    assert "nothing in this lab has that name" in NM.one(s, idx, "bench:outlet")["why"]


def test_the_list_of_stations_is_whole(monkeypatch):
    st = [f"station_{i:02d}" for i in range(64)] + ["ws_prep"]
    out = {"control": "base", "status": "refused", "reason": "UNKNOWN_STATION", "message": f"no station 'zzz' (stations: {st})"}
    a = {"control": "base", "station": "zzz", "u_m": 0.0}
    monkeypatch.setenv(AN.ENV, "0")
    t = SS.say(dict(a), dict(out))
    assert "station_05" in t and "ws_prep" not in t
    monkeypatch.setenv(AN.ENV, "1")
    t = SS.say(dict(a), dict(out))
    assert "no station 'zzz'; the 65 stations: station_00, station_01" in t and t.endswith("ws_prep") and all(n in t for n in st)
    assert AN.stations("no station 'x'") == "no station 'x'"
