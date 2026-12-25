"""the 10 mm quartz cell's PTFE lid as a body of its own (rua/host2/cell_lid.py)."""
from rua import where as WH
from rua.tests.start_default import stands      # 0 in the live repo, a frozen version's own value there
import json
import os

import pytest

from rua.host2 import cell_lid as LD
from rua.tests import needs

DATA = os.path.join(str(WH.SNAPSHOT), "matterix_root/source/matterix_assets/data/chemsim_labware")


def index():
    needs.lab()
    with open(f"{DATA}/labware_index.json") as f:
        return json.load(f)


def test_the_setting(monkeypatch):
    monkeypatch.delenv(LD.ENV, raising=False)
    assert not LD.on()
    monkeypatch.setenv(LD.ENV, "1")
    assert LD.on()


def test_the_row_gets_the_lid_once_and_nothing_else_changes():
    d = index()
    before = json.loads(json.dumps(d))
    assert not d[LD.CELL].get("cap_asset") and d[LD.LID]["mass_kg"] == LD.LID_KG       # the library as shipped: no lid body on the 100-QS cell
    assert LD.rows(d) and not LD.rows(d)                                               # a second pass changes nothing
    e = d[LD.CELL]
    assert e["cap_asset"] == LD.LID and e["cap_seat_m"] == list(LD.SEAT_M) and e["closure"]["type"] == "lift_off_lid"
    assert e["mass_kg"] == pytest.approx(before[LD.CELL]["mass_kg"] - LD.LID_KG, abs=1e-6)          # cell + lid weigh what the cell weighed
    assert e["mass_kg"] == pytest.approx(d["labware.hellma_101_10_40_fluorescence_cell"]["mass_kg"], abs=1e-6)      # as the sister cell's row has it
    for k, v in before.items():
        if k != LD.CELL:
            assert d[k] == v
    assert {k for k in e if e[k] != before[LD.CELL].get(k)} == {"cap_asset", "cap_seat_m", "closure", "mass_kg", "assumptions"}


def test_the_lid_asset_is_what_the_numbers_say():
    """lid.usda: rebate 3.5 x 3.5 x 6 mm (collider c000), plate 12.5 x 12.5 x 2 mm on it; the seat puts the plate's underside on the 45 mm rim."""
    d = index()
    t = open(f"{DATA}/{d[LD.LID]['usd'].split('/', 1)[1]}").read()
    assert LD.is_lid_usd(d[LD.LID]["usd"]) and not LD.is_lid_usd(d[LD.CELL]["usd"])
    assert "physics:mass = 0.001865" in t and "(0, 0, 0.003)" in t and "(0, 0, 0.007)" in t
    assert LD.SEAT_M[2] + LD.REBATE_M == pytest.approx(d[LD.CELL]["height_m"])
    assert LD.LIFT_OFF_M == LD.REBATE_M and 0 < LD.SEAT_AGAIN_M < LD.LIFT_OFF_M < LD.TRAVEL_M


def test_the_rule_reads_where_the_lid_is():
    S = LD.lid_state
    assert S(True, False, 0.0, 0.0, 0.0) == (True, False, False, False)                      # lying on the rim
    assert S(True, False, 0.0059, 0.0, 0.0) == (True, False, False, False)                   # the rebate still in the bore
    assert S(True, False, 0.006, 0.0, 0.0) == (False, False, True, False)                    # out of the bore: off, and out of the zone at once
    assert S(False, False, 0.0055, 0.0005, 0.0) == (False, False, False, False)              # held a little into the bore: not on yet
    assert S(False, False, 0.004, 0.0005, 2.0) == (False, False, False, False)               # in the bore, 4 mm over the rim: not seated
    assert S(False, False, 0.001, 0.0005, 2.0) == (True, False, False, True)                 # on the rim within 1 mm: on
    assert S(False, False, 0.001, 0.002, 0.0) == (False, False, False, False)                # beside the axis (lying askew on the rim): not on
    assert S(False, False, 0.001, 0.0, 12.0) == (False, False, False, False)                 # tilted: not on
    assert S(False, False, 0.30, 0.25, 90.0) == (False, False, False, False)                 # lying on the bench
    assert S(False, True, 0.0, 0.0, 0.0) == (False, True, False, False)                      # opened by the lab's own setting while still on the rim: stays off
    assert S(False, True, 0.02, 0.0, 0.0) == (False, False, False, False)                    # ... until it has left the bore; then the next seat counts
    assert LD.progress(-0.001) == 0.0 and LD.progress(0.003) == pytest.approx(0.5) and LD.progress(0.02) == 1.0


def test_a_raise_and_a_put_back_count_once_each():
    on, blocked, opened, closed = True, False, 0, 0
    for along in (0.0, 0.002, 0.004, 0.0061, 0.02, 0.05, 0.02, 0.0058, 0.0045, 0.0039, 0.0009, 0.0):
        on, blocked, a, b = LD.lid_state(on, blocked, along, 0.0003, 1.0)
        opened, closed = opened + a, closed + b
    assert (on, opened, closed) == (True, 1, 1)


def test_the_launcher_lists_the_setting_with_default_0():
    s = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rl_lab", "host_up.sh")).read()
    assert stands("HOST2_CELL_LID") and "\n# HOST2_CELL_LID (" in s


class _T(list):
    def tolist(self):
        return list(self)


def test_the_outcome_names_the_raise_and_never_rounds_it_up():
    class PR:
        pass
    pr = PR()
    pr.on, pr.held = _T([True]), _T([False])
    pr.__dict__["_cell_lid_now"] = {"along_m": _T([0.00596])}
    o = LD.outcome(pr, 0)
    assert o == {"cap_gripped": False, "cap_on": True, "lid_off_at_mm": 6.0, "lid_raised_mm": 5.9}
    from rua.host2 import step_session as SS
    said = SS.say({"control": "move", "hand": "right", "xyz": [0.5, 0.0, 1.0]}, dict(o, status="reached"))
    assert "lid raised 5.9 of 6 mm (not gripped)" in said, said
    pr.on = _T([False])
    o = LD.outcome(pr, 0)
    assert o["lid_raised_mm"] is None and o["cap_on"] is False
    said = SS.say({"control": "move", "hand": "right", "xyz": [0.5, 0.0, 1.0]}, dict(o, status="reached"))
    assert "the lid is off its cell" in said, said
    assert "lid" not in SS.say({"control": "move", "hand": "right", "xyz": [0.5, 0.0, 1.0]}, {"status": "reached"})          # no lid in the step: the line as it was
    assert LD.cap_words({}, True).startswith("a loose lid that lies on the cell's rim") and LD.cap_words({}, False) == "a loose lid, off its cell."
