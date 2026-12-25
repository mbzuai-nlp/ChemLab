"""picks out of cabinets.  HOST2_SHELF_GAPS: the room's own unused bottles stand 90 mm off the bottles a step takes from the same board (inventory field room_shift);
HOST2_SHELF_STAND: two picks begin where the head stays in front of the cabinet (stands.json).  Offline."""
import json
from pathlib import Path

import numpy as np
import pytest

from rua.host2.labtask import stands as ST
from rua.host2.room import LABS
from rua.host2.room import room_shift as RS

INV = Path(RS.__file__).parent / "inventories"
B, GAPS, STAND = "unitree_g1d_dex3", "HOST2_SHELF_GAPS", "HOST2_SHELF_STAND"
E1, E2, E5 = "l6_lab1_gc_monitored_ester", "l6_lab2_icp_calibration", "l6_lab5_parr_hydrogenation"
ESTER = {"cinnamyl_alcohol_stock", "bromobenzene_100ml", "palladium_black_1g", "pd_c_10_5g", "acetic_anhydride_100ml"}
ICP = {"std_chloride_1000", "std_nitrate_1000"}
ROOMS = {**{f"{E1}.{v}": ("lab1", ESTER) for v in ("tools", "near", "tools_hexane")}, **{f"{E2}{v}": ("lab2", ICP) for v in ("", ".caprack", ".acidrack")}}
HAND_M = 0.090                    # the hand's part beside a bottle: 50 mm (power) to 70 mm (pinch), and 20 mm for the arm's sag and the aim


def inv(n):
    return json.loads((INV / f"{n}.json").read_text())


@pytest.mark.parametrize("name", ROOMS)
def test_off_nothing_moves_and_on_only_things_no_step_knows(monkeypatch, name):
    monkeypatch.delenv("HOST2_TUBE_PAN", raising=False)
    for v in (None, "", "0"):
        monkeypatch.delenv(GAPS, raising=False) if v is None else monkeypatch.setenv(GAPS, v)
        assert RS.asked(inv(name)) == {}
    monkeypatch.setenv(GAPS, "1")
    d = inv(name)
    assert set(RS.asked(d)) == ROOMS[name][1]
    assert not ROOMS[name][1] & (set(d["items"]) | set(d.get("add") or {}))
    if name.startswith(E2):
        monkeypatch.setenv("HOST2_TUBE_PAN", "1")
        assert set(RS.asked(inv(name))) == ICP | {"waste_aq_weigh"}                 # a bottle beside them


@pytest.mark.parametrize("name", ROOMS)
def test_the_gaps_are_there_on_the_same_board(monkeypatch, name):
    f = Path(LABS[ROOMS[name][0]].get("layout") or LABS[ROOMS[name][0]]["tables"]) / "layout.json"
    if not f.is_file():
        pytest.skip("the room's layout is not on this machine")
    I = {i["name"]: i for i in json.loads(f.read_text())["items"] if i["kind"] == "lw" and not i["name"].endswith("_cap")}
    at = {n: np.array([i["M"][r][3] for r in range(3)]) for n, i in I.items()}
    rad = {n: (i["bmax"][0] - i["bmin"][0]) / 2 for n, i in I.items()}
    monkeypatch.setenv(GAPS, "1")
    monkeypatch.delenv("HOST2_TUBE_PAN", raising=False)
    now = {n: p + np.array([*RS.asked(inv(name)).get(n, (0.0, 0.0)), 0.0]) for n, p in at.items()}

    def nearest(n):
        g = {m: float(np.linalg.norm(now[n][:2] - now[m][:2])) - rad[n] - rad[m] for m in at if m != n and I[m].get("on") == I[n].get("on") and abs(at[m][2] - at[n][2]) < 0.03}
        return g

    for n in ROOMS[name][1]:
        assert min(nearest(n).values()) > 0.015, n                                     # nothing stands in another; the closest row the rooms have is 18 mm
        c = next(i for i in json.loads(f.read_text())["items"] if i["name"] == I[n]["on"])   # still over its own cabinet
        M = np.array(c["M"], float)
        loc = np.linalg.inv(M[:3, :3]) @ (now[n] - M[:3, 3])
        assert all(c["bmin"][k] + rad[n] < loc[k] < c["bmax"][k] - rad[n] for k in (0, 1)), n
    if name.startswith(E1):
        g = nearest("isoamyl_alcohol_250ml")
        assert min(g.values()) >= HAND_M - 1e-3
        g = nearest("dodecane_100ml")
        assert min(g.values()) >= HAND_M - 1e-3
        assert nearest("acetic_acid_100ml")["acetic_anhydride_100ml"] >= HAND_M and nearest("h2so4_96_100ml")["acetic_anhydride_100ml"] >= HAND_M - 1e-3
    else:
        assert nearest("std_zn_1000")["std_chloride_1000"] >= HAND_M - 1e-3


ROWS = [("std_zn_1000", "standards_cabinet:S1-02", E2, "right", (0.0, 0.29)),
        ("std_cu_1000", "standards_cabinet:S1-01", E2, "left", (-0.1, 0.28))]


@pytest.mark.parametrize("item,place,task,first,at", ROWS)
def test_stand_only_with_the_setting_and_only_the_pick(monkeypatch, item, place, task, first, at):
    monkeypatch.delenv(STAND, raising=False)
    was = {c: ST.find(B, c, item, place, task) for c in ("pick", "place")}
    assert all(e is None or e.get("env") != STAND for e in was.values())
    monkeypatch.setenv(STAND, "1")
    e = ST.find(B, "pick", item, place, task)
    assert e["env"] == STAND and e["first"] == first and tuple(e[first]) == at
    assert ST.find(B, "place", item, place, task) == was["place"]                          # the way back is as before
    assert ST.find(B, "pick", item, place, "l6_lab3_calcination") is None


def test_only_the_two_seen_by_hand_hang_on_it():
    assert [e["items"] for e in ST.table(B) if e.get("env") == STAND] == [["std_zn_1000"], ["std_cu_1000"]]      # 12-24: the Parr waste jar's and the isoamyl alcohol's rows came out (never played; not needed)


def test_the_water_panel_keeps_its_stand(monkeypatch):
    monkeypatch.setenv(STAND, "1")
    e = ST.find(B, "pick", "std_nitrate_1000", "standards_cabinet:S1-04", "l6_lab2_water_panel")
    assert e.get("env") is None and e["right"] == [0.0, 0.2]


@pytest.mark.parametrize("gaps", ("0", "1"))
@pytest.mark.parametrize("front", ("0", "1"))
@pytest.mark.parametrize("pan", ("0", "1"))
def test_the_three_moves_do_not_touch_each_other(monkeypatch, gaps, front, pan):
    """12-24 (the project's yes to SHELF_GAPS and WASTE_FRONT; TUBE_PAN is 1 since an earlier version): the three write the same two fields of the room files.  Each moves its own things and nothing else, in every pairing."""
    from rua.host2.room import carrier as C
    from rua.host2.room import place as P

    for k, v in ((GAPS, gaps), ("HOST2_WASTE_FRONT", front), ("HOST2_TUBE_PAN", pan)):
        monkeypatch.setenv(k, v)
    base = {"hexane_250ml_gc": [0.2824, -0.0206]}                                           # always
    for f in sorted(INV.glob("*.json")):
        d = json.loads(f.read_text())
        ester, icp = f.name.startswith(tuple(f"{E1}.{v}.json" for v in ("tools", "near"))), f.name.startswith(E2)
        monkeypatch.setitem(C.STATE, "inv", d)
        rec = {c: P.record_shift(c).tolist() for c, e in (d.get("record_shift") or {}).items() if isinstance(e, dict) and P.record_shift(c).any()}
        assert rec == ({"waste_org_rotavap": [0.32, -0.075, 0.0]} if ester and front == "1" else {"acid_2pct_bench": [0.209, 0.053, 0.0]} if icp and pan == "1" else {}), f.name
        if ester:
            assert np.allclose(P.record_shift("hexane_250ml_gc")[:2], base["hexane_250ml_gc"])
        want = (ROOMS[f.name[:-5]][1] if f.name[:-5] in ROOMS and gaps == "1" else set()) | ({"waste_aq_weigh"} if icp and pan == "1" else set())
        assert {n for n in RS.asked(d) if n in ESTER | ICP | {"waste_aq_weigh"}} == want, f.name
