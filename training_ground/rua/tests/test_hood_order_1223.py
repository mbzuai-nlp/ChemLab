"""the campaign's room variant "hood" (HOST2_ROOM_INVENTORY=l6_lab1_acetanilide_campaign=hood; "paper_hood" with the filter papers): the first emptied filter
flask goes to the back pad and the second to the front one, and the two pads stand nearer to the robot (rua/host2/room/inventories/l6_lab1_acetanilide_campaign.hood.json)."""
from rua.tests.start_default import live_lists
import json
from pathlib import Path

import pytest

from rua.host2.room import gold as G

ROOM = Path(G.__file__).resolve().parent
INV, CHK, T = ROOM / "inventories", ROOM.parent / "checks" / "room", "l6_lab1_acetanilide_campaign"


def inv(x):
    return json.loads((INV / f"{T}{x}.json").read_text())


def verbs(name):
    return [v for c in json.loads((CHK / name).read_text())["commands"] for v in c["verbs"]]


@pytest.mark.parametrize("base,var", [("", ".hood"), (".paper", ".paper_hood")])
def test_only_two_pads_and_three_set_downs_differ(base, var):
    a, b = inv(base), inv(var)
    assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} == {"arrange", "gold_changes", "uses", "notes"}
    x, y = a["arrange"]["pads_fume_hood"]["at"], b["arrange"]["pads_fume_hood"]["at"]
    assert {k for k in x if x[k] != y[k]} == {"pad hood_pad:P2", "pad hood_pad:P3"} and set(x) == set(y)       # the pipette stand, the ice bath and the other pads stay
    assert y["pad hood_pad:P2"][0] - y["pad hood_pad:P3"][0] > 2 * 0.040 + 0.010                              # two 80 mm flasks one behind the other
    assert y["pad hood_pad:P3"][0] - 0.040 > 13.170                                                          # behind the front lip of the deck
    assert b["gold_changes"][:len(a["gold_changes"])] == a["gold_changes"] and len(b["gold_changes"]) == len(a["gold_changes"]) + 3


def test_the_two_flasks_change_places_and_nothing_twice():
    s = "\n".join(["r robot pour --to waste_aq_recryst --all", "r robot place hood_pad:P3", "  r robot pick beaker_100ml_1", "  r robot place hood_pad:P2",
                   "r robot pour --to waste_aq_recryst --all", "r robot place hood_pad:P2", "r robot place hood_pad:P2"])
    out = G.changed(s, inv(".hood")["gold_changes"][-3:]).split("\n")
    assert [x.strip()[-2:] for x in out if "place" in x] == ["P2", "P3", "P3", "P2"]                          # the last line (another vessel's) is not touched


@live_lists
@pytest.mark.parametrize("base,var", [("lab1_acetanilide_verbs.json", "lab1_acetanilide_hood_verbs.json")])
def test_the_verb_list_keeps_its_numbers(base, var):
    a, b = verbs(base), verbs(var)
    d = json.loads((CHK / var).read_text())["gold_run"]
    assert d["passed"] and d["score"] == 1.0 and len(a) == len(b) == 410
    assert [x["k"] for x, y in zip(a, b) if x != y] == [195, 248, 250, 259, 261, 270, 273, 294]
    assert {(y["item"], y["target"]) for x, y in zip(a, b) if x != y and y["verb_class"] == "place"} == {
        ("filter_flask_1", "hood_pad:P2"), ("beaker_100ml_1", "hood_pad:P3"), ("filter_flask_2", "hood_pad:P3")}
