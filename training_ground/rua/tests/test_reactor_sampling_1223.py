"""the sensitiser's room variant 'reactor' (HOST2_ROOM_INVENTORY=l6_lab4_sensitiser_qc_photoox=reactor): the photoreactor's samples are taken beside it."""
import json
from pathlib import Path

import pytest

from rua.host2.labtask import run as LR
from rua.host2.room import port as RP

T = "l6_lab4_sensitiser_qc_photoox"
INV = RP.INVENTORIES
CHK = Path(RP.__file__).resolve().parents[1] / "checks" / "room"
ST = "hepatochem_photoredoxbox"


def inv(tag=""):
    return json.loads((INV / f"{T}{tag}.json").read_text())


def verbs(name):
    return [v for c in json.loads((CHK / name).read_text())["commands"] for v in c["verbs"]]


def test_the_variant_is_the_base_and_nothing_else():
    a, b = inv(), inv(".reactor")
    assert {k for k in b if a.get(k) != b[k]} == {"about", "gold_changes", "text_world_places", "tool_set_of", "tools", "uses", "arrange"}
    assert a["items"] == b["items"] and a["add"] == b["add"]
    assert b["gold_changes"][:-1] == a["gold_changes"]
    assert [(x, y) for x, y in zip(a["uses"], b["uses"]) if x != y] == [([f"nmr_tube_{i}", "hood_clamp:C1", "pads_fume_hood"], [f"nmr_tube_{i}", "bench_clamp:C1", ST]) for i in (2, 3, 4, 5)]
    assert {k: v for k, v in b["arrange"].items() if k != ST} == a["arrange"]


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("HOST2_ROOM_INVENTORY", raising=False)
    assert "text_world_places" not in RP.inventory(T) and "tool_set_of" not in RP.inventory(T)
    monkeypatch.setenv("HOST2_ROOM_INVENTORY", f"{T}=reactor")
    assert RP.inventory(T)["tool_set_of"] == {ST: "bench"}


def test_the_reference_answer_and_its_verbs():
    d = json.loads((CHK / "lab4_sensitiser_qc_photoox_reactor_verbs.json").read_text())["gold_run"]
    a, b = verbs("lab4_sensitiser_qc_photoox_verbs.json"), verbs("lab4_sensitiser_qc_photoox_reactor_verbs.json")
    assert d["passed"] and d["score"] == 1.0
    assert (len(a), len(b)) == (313, 305) and [x["instruction"] for x in a[:175]] == [x["instruction"] for x in b[:175]]
    n = lambda vs: sorted(v["instruction"] for v in vs if v["verb_class"] != "base" and "clamp" not in v["instruction"])      # noqa: E731 - the same work, less walking
    assert n(a) == n(b)
    s = [v for v in b if v["verb_class"] == "pipette" and v["item"] == "scint_vial_20ml_1" and v["k"] > 175]
    assert [v["k"] for v in s] == [180, 194, 208, 222] and all(v["station"] == ST and not v.get("spans_stations") for v in s)


class _Table:
    def __init__(self):
        self.places, self.stations = {"hood_clamp": "pads_fume_hood"}, {ST: {}, "pads_fume_hood": {}}


class _World:
    def __init__(self, table):
        self.lab_stations, self.places = table, {"bench_clamp": {"station": "bench", "positions": ["C1"]}}


def test_only_this_world_is_told_where_the_clamp_stands():
    t = _Table()
    w, w2 = _World(t), _World(t)
    out = LR.text_world_places(inv(".reactor"), w)
    assert w.lab_stations.places["bench_clamp"] == ST and w.places["bench_clamp"] == {"station": "fume_hood", "positions": ["C1"]} and out["places"]["bench_clamp"][1] == ["fume_hood", ST]
    assert "bench_clamp" not in t.places and w2.places["bench_clamp"]["station"] == "bench"                # the shared table and another world: as before
    assert LR.text_world_places(inv(), w2) == {} and w2.lab_stations is t


def test_a_place_the_room_lacks_is_an_error():
    with pytest.raises(RuntimeError):
        LR.text_world_places({"text_world_places": {"bench_clamp": {"station": "fume_hood", "spot": "no_such"}}}, _World(_Table()))


class _T:
    station = "fume_hood"


def _port():
    p = RP.RoomPort.__new__(RP.RoomPort)
    p.Q = type("Q", (), {"submit": staticmethod(lambda f, *a, timeout=None: f(*a))})()
    t = _T()
    return p, t, type("I", (), {"scene": type("S", (), {"target": staticmethod(lambda loc, cid: t)})()})()


@pytest.mark.parametrize("tag,z", [("", None), (".reactor", "bench")])
def test_the_pipette_beside_the_reactor(monkeypatch, tag, z):
    from rua.host2.room import carrier as C

    monkeypatch.setitem(C.STATE, "inv", inv(tag))
    p, t, inner = _port()
    end = p._own_tool_set(inner, {"plan": {"source": "scint_vial_20ml_1", "source_at": {"instrument": ST, "slot": "pos_1"}}})
    assert (end is None) == (z is None) and t.station == (z or "fume_hood")
    if end:
        end()
    assert t.station == "fume_hood"                                                                          # as it was, once the tool is chosen
    assert p._own_tool_set(inner, {"plan": {"source": "x", "source_at": {"place": "hood_pad", "position": "P1"}}}) is None
