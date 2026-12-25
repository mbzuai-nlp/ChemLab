"""filter circles as bodies (rua/host2/paper.py, HOST2_FILTER_CIRCLE; the campaign's inventory variant `paper`)."""
import json
import types
from pathlib import Path

from rua.host2 import paper as PP
from rua.host2.room import gold as RG

INV = Path(PP.__file__).parent / "room" / "inventories"


def test_the_setting(monkeypatch):
    monkeypatch.delenv(PP.ENV, raising=False)
    assert not PP.on() and PP.on("1") and not PP.on("0")
    monkeypatch.setenv(PP.ENV, "1")
    assert PP.on()


def test_the_seat_goes_into_the_watch_glass_row_once_and_into_nothing_else():
    idx = {PP.GLASS: {"seats": None, "height_m": 0.00836}, PP.FUNNEL: {"seats": {"paper": {"pos": [0.0, 0.0, 0.1015]}}}}
    assert PP.into(idx) and not PP.into(idx)
    s = idx[PP.GLASS]["seats"][PP.SEAT]
    assert s["fits"] == ["filter_paper"] and 0.004 < s["pos"][2] <= idx[PP.GLASS]["height_m"] + 0.001 and idx[PP.FUNNEL]["seats"]["paper"]["pos"][2] == 0.1015
    assert not PP.into({}) and not PP.into(None)


def test_the_variant_is_the_campaign_plus_the_circles():
    base, var = (json.loads((INV / f"l6_lab1_acetanilide_campaign{x}.json").read_text()) for x in ("", ".paper"))
    assert set(var["items"]) - set(base["items"]) == {"watch_glass_2", "watch_glass_3", "whatman_circle_1", "whatman_circle_2"}
    assert all(var["items"][k] == base["items"][k] for k in base["items"]) and var["pads"] == base["pads"] and var["uses"][:len(base["uses"])] == base["uses"]
    for n in (1, 2):
        c = var["items"][f"whatman_circle_{n}"]
        assert c["type"] == PP.CIRCLE and c["location"] == {"on": f"watch_glass_{n + 1}"} and var["add"][f"whatman_circle_{n}"]["l6_location"] == c["location"]
        assert var["text_world_add"][f"whatman_circle_{n}"]["location"] == c["location"]
    assert var["gold_changes"][:len(base["gold_changes"])] == base["gold_changes"]


def test_the_gold_fetches_a_circle_before_each_fit_paper():
    var = json.loads((INV / "l6_lab1_acetanilide_campaign.paper.json").read_text())
    new = [r for r in var["gold_changes"] if "fit-paper" in r[0]]
    g = RG.changed("r robot place filter_flask_1:top\n  r robot fit-paper buchner_1\nr robot fit-paper buchner_2", new).split("\n")
    assert g[1:6] == ["  r robot goto storage", "  r robot pick whatman_circle_1", "  r robot goto fume_hood", "  r robot place buchner_1:top", "  r robot fit-paper buchner_1"]
    assert g[-2:] == ["r robot place buchner_2:top", "r robot fit-paper buchner_2"] and len(g) == 11


def test_the_text_world_gets_the_circles_and_the_holders():
    made = []

    class W:
        containers = {k: types.SimpleNamespace(info={}) for k in ("watch_glass_2", "watch_glass_3", "buchner_1", "buchner_2")}

        def new_container(self, cid, type_id, location):
            made.append((cid, type_id, location)); self.containers[cid] = types.SimpleNamespace(info={})

    var = json.loads((INV / "l6_lab1_acetanilide_campaign.paper.json").read_text())
    w = W()
    out = PP.world_start(var, w)
    assert [m[0] for m in made] == ["whatman_circle_1", "whatman_circle_2"] and made[0][2] == {"on": "watch_glass_2"} and made[0][1] == PP.CIRCLE
    assert w.containers["whatman_circle_1"].info == {"graspable": True}
    assert w.containers["buchner_1"].info == {"holds": ("filter_paper",), "carried_with_load": True} and out["watch_glass_2.holds"] == ["filter_paper"]
    assert PP.world_start(var, w) == {k: v for k, v in out.items() if k.endswith(".holds")}        # the circles are there: not made twice
    assert PP.world_start({}, w) == {} and PP.world_start(var, None) == {}


def test_a_circle_is_made_after_the_glass_it_lies_on():
    """the build's scene builder makes the containers in the order of their names and gives a start 'on' another item a body only when that item exists already"""
    var = json.loads((Path(PP.__file__).parent / "room" / "inventories" / "l6_lab1_acetanilide_campaign.paper.json").read_text())
    on = {k: v["location"]["on"] for k, v in var["items"].items() if isinstance(v.get("location"), dict) and "on" in v["location"] and v.get("type") == PP.CIRCLE}
    assert len(on) == 2 and all(sorted([k, g]) == [g, k] for k, g in on.items())
