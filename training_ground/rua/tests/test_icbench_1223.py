"""the water panel's room variant 'icbench' (HOST2_ROOM_INVENTORY=l6_lab2_water_panel=icbench) = 'pourfirst' + the chromatography water fetched to the analysis bench for its three pipettings."""
import json
from pathlib import Path

from rua.host2.room import gold as G
from rua.host2.room import port as RP

T = "l6_lab2_water_panel"
CHK = Path(RP.__file__).resolve().parents[1] / "checks" / "room"


def inv(tag):
    return json.loads((RP.INVENTORIES / f"{T}.{tag}.json").read_text())


def verbs(name):
    return [v for c in json.loads((CHK / name).read_text())["commands"] for v in c["verbs"]]


def test_it_is_pourfirst_and_one_bottle_on_a_free_pad():
    a, b = inv("pourfirst"), inv("icbench")
    assert {k for k in b if a.get(k) != b[k]} == {"gold_changes", "uses", "notes"}
    assert b["gold_changes"][:-2] == a["gold_changes"]
    assert [u for u in b["uses"] if u not in a["uses"]] == [["water_ic", "analysis_pad:P1", "pads_analysis"]] and [u for u in b["uses"] if u in a["uses"]] == a["uses"]


def test_the_script_fetches_it_and_brings_it_home():
    s = "rq robot uncap $WI\nx\nfor k in $SC $SN $SS $WI; do rq robot recap $k; done"
    assert G.changed(s, inv("icbench")["gold_changes"][-2:]).split("\n") == ["rq robot pick $WI", "rq robot place analysis_pad:P1", "rq robot uncap $WI", "x",
                                                                          "for k in $SC $SN $SS $WI; do rq robot recap $k; done", "rq robot pick $WI", "rq robot place ws_ic:P1"]


def test_the_reference_answer_and_its_verbs():
    d = json.loads((CHK / "lab2_water_panel_icbench_verbs.json").read_text())["gold_run"]
    v = verbs("lab2_water_panel_icbench_verbs.json")
    assert d["passed"] and d["score"] == 1.0 and len(v) == 295 == len(verbs("lab2_water_panel_pourfirst_verbs.json")) + 1
    p = [x for x in v if x["verb_class"] == "pipette" and x["item"] == "water_ic"]
    assert [x["k"] for x in p] == [45, 64, 68] and all(x["station"] == "pads_analysis" for x in p)
    on = None                                                              # the pad is empty when the bottle comes
    for x in v:
        if x["verb_class"] == "place" and x["target"] == "analysis_pad:P1":
            assert on is None
            on = x["item"]
        elif x["verb_class"] == "pick" and x["item"] == on:
            on = None
    assert on is None


def test_the_lists_the_training_takes_and_the_one_joined_with_rack11():
    from rua.rl_lab import fleet as F
    t = "l6_lab2_water_panel"
    for v in ("icbench", "icbench11"):
        e = {"HOST2_ROOM_INVENTORY": f"{t}={v}"}
        assert F.verbs_file(t, e).name == f"lab2_water_panel_{v}_verbs.json"
        assert F.verbs_file(t, dict(e, HOST2_HAND_PARTS="2")).name == f"lab2_water_panel_{v}_parts_verbs.json"
        assert F.verbs_file(t, dict(e, HOST2_HAND_PARTS="2", HOST2_RIGHT_LEAF="1")).name == f"lab2_water_panel_{v}_parts_leaves_verbs.json"
    for tail in ("", "_parts", "_parts_leaves"):                             # the joined one: the same verbs, one tube stands in Q7
        a, b = ([x["instruction"] for x in verbs(f"lab2_water_panel_{v}{tail}_verbs.json")] for v in ("icbench", "icbench11"))
        assert len(a) == len(b) and [(x, y) for x, y in zip(a, b) if x != y] == [("Place qtube15_11 at quant_rack:Q11.", "Place qtube15_11 at quant_rack:Q7.")]
