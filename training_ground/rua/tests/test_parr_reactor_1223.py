"""the Parr task's room variant 'reactor' (HOST2_ROOM_INVENTORY=l6_lab5_parr_hydrogenation=reactor): the bottles, the pipettes and the open vessel its own answer works with stand within one
place of the robot; the hose ends' pad sees the room's own instruments; a standing row may belong to one station."""
import json
import math
from types import SimpleNamespace as NS

import numpy as np

from rua.host2.labtask import run as LR
from rua.host2.room import port as RP
from rua.tests import needs

T, ST = "l6_lab5_parr_hydrogenation", "parr_4591"


def inv(tag=""):
    return json.loads((RP.INVENTORIES / f"{T}{tag}.json").read_text())


def test_the_variant_is_the_base_with_the_pads_and_tools_moved():
    a, b = inv(), inv(".reactor")
    assert {k for k in b if a.get(k) != b[k]} == {"about", "text_world_places", "tools", "tool_notches", "tool_notches_alone", "uses", "arrange", "pads_on_top", "cap_rules"} and set(a) <= set(b)
    assert [x for x, y in zip(a["uses"], b["uses"]) if x != y] == [u for u in a["uses"] if u[1].startswith("hood_pad:")] and len(a["uses"]) == len(b["uses"])
    assert all(y[:2] == x[:2] and y[2] in (x[2], ST) for x, y in zip(a["uses"], b["uses"]))      # the same things on the same pads: only where the pad stands
    assert a["items"] == b["items"] and a.get("gold_changes") == b.get("gold_changes")            # no line of the answer, no item
    assert set(b["arrange"][ST]["at"]) == {"tools fume_hood:stand", "tools fume_hood:rack", *(f"pad hood_pad:P{i}" for i in range(1, 7))}
    assert {k: v for k, v in b["arrange"].items() if k != ST} == {k: v for k, v in a["arrange"].items() if k != "pads_fume_hood"}




def test_off_by_default(monkeypatch):
    monkeypatch.delenv("HOST2_ROOM_INVENTORY", raising=False)
    assert "pads_on_top" not in RP.inventory(T) and "text_world_places" not in RP.inventory(T)
    monkeypatch.setenv("HOST2_ROOM_INVENTORY", f"{T}=reactor")
    assert RP.inventory(T)["tools"] == {ST: "fume_hood:stand+rack"}


def test_the_text_world_has_the_pads_at_the_reactor():
    t = NS(places={"hood_pad": "pads_fume_hood"}, stations={ST: {}, "pads_fume_hood": {}})
    w = NS(lab_stations=t, places={"hood_pad": {"station": "fume_hood", "positions": ["P1"]}})
    LR.text_world_places(inv(".reactor"), w)
    assert w.lab_stations.places["hood_pad"] == ST and t.places["hood_pad"] == "pads_fume_hood"


def rects():
    """what stands on the reactor's bench in the variant: {name: (lo xy, hi xy)} as room/spots.py takes it (pads less their cut, the turned feet by their outline)"""
    a = inv(".reactor")["arrange"][ST]
    half = 0.075 - a["cut"]
    out = {k: (np.array(v[:2]) - half, np.array(v[:2]) + half) for k, v in a["at"].items() if k.startswith("pad ")}
    for k, (w, d) in {"tools fume_hood:stand": (0.193, 0.193), "tools fume_hood:rack": (0.148, 0.108)}.items():
        x, y, t = a["at"][k]
        c, s_ = abs(math.cos(math.radians(t))), abs(math.sin(math.radians(t)))
        h = np.array([w * c + d * s_, w * s_ + d * c]) / 2
        out[k] = (np.array([x, y]) - h, np.array([x, y]) + h)
    return out


def test_nothing_of_the_reactor_bench_overlaps():
    needs.lab()
    from rua.host2 import room as RM
    from rua.host2.room import plug2 as P2, tables as TB

    r, ks = rects(), list(rects())
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            assert (np.maximum(r[a][0] - r[b][1], r[b][0] - r[a][1]) >= 0.02 - 1e-6).any(), (a, b)
    room = P2._standing(TB.Room(RM.LABS["lab5"]))
    for k, (lo, hi) in r.items():
        assert 17.52 <= lo[0] and hi[0] <= 19.62 and 0.195 <= lo[1] and hi[1] <= 0.955, k                                   # on the bench
        assert P2._in_standing((lo + hi) / 2, float(max(hi - lo)) / 2, 0.9, room) is None or k.endswith("rack"), k      # (a square round the rack would touch, its own outline does not)
        for n, l, h in room:
            assert not (l[2] < 1.0 and h[2] > 0.905 and all(l[j] < hi[j] and lo[j] < h[j] for j in (0, 1))), (k, n)


def test_no_pads_whole_plate_lies_under_a_foot_or_an_instrument():
    """the pads are plates of 0.15 m (5 mm thick); arrange's cut lets them overlap one another, as in the hood, but a rack or a stand that begins on the bench would stand 5 mm inside one"""
    needs.lab()
    from rua.host2 import room as RM
    from rua.host2.room import plug2 as P2, tables as TB

    at, half = inv(".reactor")["arrange"][ST]["at"], 0.075
    x, y, t = at["tools fume_hood:stand"]
    h = 0.085 * (abs(math.cos(math.radians(t))) + abs(math.sin(math.radians(t))))                  # its foot, 0.17 m square; the ring above it is wider
    feet = {"stand": ((x - h, y - h), (x + h, y + h)), "rack": tuple((at["tools fume_hood:rack"][0] + s * 0.074, at["tools fume_hood:rack"][1] + s * 0.054) for s in (-1, 1)),
            "hose ends' pad": ((18.556 - half, 0.853 - half), (18.556 + half, 0.853 + half))}
    room = P2._standing(TB.Room(RM.LABS["lab5"]))
    for k, v in at.items():
        if k.startswith("pad "):
            for n, (lo, hi) in feet.items():
                assert any(v[i] + half <= lo[i] + 1e-9 or v[i] - half >= hi[i] - 1e-9 for i in (0, 1)), (k, n)
            assert P2._in_standing(v[:2], half, 0.9, room) is None, k


def test_bottles_pipettes_and_open_vessel_within_one_place():
    at = {k.split(" ", 1)[1]: np.array(v[:2]) for k, v in inv(".reactor")["arrange"][ST]["at"].items()}
    vessel, robot_x = np.array([18.833, 0.906]), 19.125                                           # its mouth with the vessel let down by 0.200 m (HOST2_COVER_REPAIR; seen so in the simulator); the station's standing place, as it was
    near = [vessel, at["fume_hood:stand"], *(at[f"hood_pad:P{i}"] for i in (1, 3, 4, 5, 6))]
    assert max(abs(p[0] - robot_x) for p in near) < 0.43 and max(math.dist(p, q) for p in near for q in near) < 0.75
    assert abs(at["hood_pad:P2"][0] - vessel[0]) < 0.25 and math.dist(at["hood_pad:P2"], at["fume_hood:rack"][:2]) < 0.16      # the two scrapes: vial or jar, rack and vessel side by side


def test_the_hose_ends_keep_their_place_and_never_go_into_a_standing_instrument():
    needs.lab()
    from rua.host2 import room as RM
    from rua.host2.room import plug2 as P2, tables as TB

    room, half = P2._standing(TB.Room(RM.LABS["lab5"])), 0.075
    assert P2._in_standing((18.256, 0.853), half, 0.9, room) == "sft_sft110_01"                  # where the first draft's search put them: thrown 36 to 109 mm in the first second
    assert P2._in_standing((18.556, 0.853), half, 0.9, room) is None                              # where they stand, with and without the variant
    at = inv(".reactor")["arrange"][ST]["at"]
    for k, v in at.items():
        if k.startswith("pad "):                                                                  # plan(): a small thing whose middle is nearer than this on both axes sends them on
            assert max(abs(v[0] - 18.556), abs(v[1] - 0.853)) >= half + P2.ITEM_CLEAR_M, k


def test_stand_and_rack_may_be_placed_apart():
    from rua.host2.room import spots as SP

    assert SP._tool_sets({"a": "fume_hood", "b": "bench:stand", "c": "fume_hood:stand+rack"}) == [("a", "fume_hood", "", False), ("b", "bench", "stand", False), ("c", "fume_hood", "stand", True), ("c", "fume_hood", "rack", True)]


def test_a_standing_row_may_belong_to_one_station():
    from rua.host2.labtask import stands as SD

    f = lambda st, cls="place", pad="P2", item="pd_c_10": SD.find("unitree_g1d_dex3", cls, item, f"hood_pad:{pad}", T, st)      # noqa: E731
    assert f("pads_fume_hood")["right"] == f(None)["right"] == [-0.3, 0.06] and f("pads_fume_hood", "pick") is None      # the hood's row, as before
    assert f(ST)["right"] == [0.4, 0.06]                                                          # at the reactor the pad stands elsewhere, 0.53 m to the right: its own row


def test_a_caps_place_in_the_hood_room_is_not_asked_from_the_reactors_row():
    """12-24: cap_spot asked for the recap's standing place without the station and would have found P2's row of the reactor room in the old room"""
    import types

    from rua.host2.labtask import cap_spot as CS

    line = lambda x: {"origin_xy": (x, 0.0), "direction_xy": (1.0, 0.0), "facing_yaw": 0.0}      # noqa: E731
    sts = {"pads_fume_hood": line(0.0), ST: line(16.0)}
    ad = types.SimpleNamespace(name="unitree_g1d_dex3", v_default=0.06, frame_from_front=lambda x, y, u, v, yaw, d: (x + u, y + v))
    port = types.SimpleNamespace(SC=types.SimpleNamespace(STATE={"adapter": ad}, stations=lambda _i: sts), _inner=lambda: None, task=T)
    loc = {"place": "hood_pad", "position": "P2"}
    assert CS.stands_of(port, dict(sts["pads_fume_hood"]), "pd_c_10", loc) == [(0.0, 0.06, 0.0)]      # the middle of the hood's line, as ever
    assert CS.stands_of(port, dict(sts[ST]), "pd_c_10", loc) == [(16.7, 0.06, 0.0)] * 2      # 12-25: closed from 0.7 (was 0.4); the cap is laid where that place reaches it


def test_each_pipette_hangs_toward_its_own_free_side(monkeypatch):
    from rua.host2 import tool_stand as TS
    from rua.host2.room import carrier as C

    d = inv(".reactor")
    monkeypatch.setitem(C.STATE, "inv", d)
    monkeypatch.setenv(TS.ENV, "0")                                                               # the room's own notches count with the setting off too (tool_notches_alone)
    n, turn = TS.of_room("fume_hood"), d["arrange"][ST]["at"]["tools fume_hood:stand"][2]
    world = {k: (v - 90 + turn) % 360 for k, v in n.items()}                                      # the stand's notch 0 looks to -y before it is turned (read in the recorded room)
    assert world == {"pipette10": 15, "pipette": 195, "pipette200": 105}                          # 0 = away from the reactor, 90 = toward the robot
    apart = [abs((world[a] - world[b] + 180) % 360 - 180) for a, b in (("pipette10", "pipette200"), ("pipette200", "pipette"))]
    assert min(apart) >= 90 and all(min(w, 360 - w) < 120 or w < 200 for w in world.values())      # a hand's room between neighbours; none hangs at the back (225 to 315: from there no hand gets a pipette out)
    assert TS.of_room("bench") == {}                                                              # another stand of the lab: as built ..
    monkeypatch.setenv(TS.ENV, "2")
    assert TS.of_room("bench") == TS.NOTCH_DEG["2"] and TS.of_room("fume_hood") == n              # .. or the setting's


def test_the_fleet_takes_the_variants_own_lists_and_no_verb_needs_two_stations():
    from rua.rl_lab import fleet as F

    chk = RP.INVENTORIES.parents[1] / "checks" / "room"
    read = lambda n: json.loads((chk / n).read_text())      # noqa: E731
    lid = {"Open the lid of parr_4591 to 0.120 m.": "Open the vessel of parr_4591 to 0.200 m.", "Close the lid of parr_4591 to 0.000 m.": "Close the vessel of parr_4591 to 0.000 m."}
    say = lambda d: [lid.get(v["instruction"], v["instruction"]) for c in d["commands"] for v in c["verbs"] if v["verb_class"] != "base"]      # noqa: E731  (the older ones of the base room's lists
    #                                                                                                were written before HOST2_COVER_REPAIR: the same act, the vessel goes down and the head stays)
    for parts in ("0", "1"):
        for vent in (("0", "1") if parts == "1" else ("0",)):
            for gc in ("0", "1"):
                for leaf in (("0", "1") if parts == "1" else ("0",)):
                    tag = ("_parts" if parts == "1" else "") + ("_vent" if vent == "1" else "") + ("_sampler" if gc == "1" else "") + ("_leaves" if leaf == "1" else "")
                    env = {"HOST2_HAND_PARTS": parts, "HOST2_PARR_VENT": vent, "HOST2_GC_SAMPLER": gc, "HOST2_RIGHT_LEAF": leaf, "HOST2_COVER_REPAIR": "parr_4591"}
                    n = f"lab5_parr_hydrogenation_reactor{tag}_verbs.json"
                    assert F.verbs_file(T, {**env, "HOST2_ROOM_INVENTORY": f"{T}=reactor"}).name == n
                    d, base = read(n), read(F.verbs_file(T, env).name)
                    assert d["gold_run"]["passed"] and d["gold_run"]["score"] == 1.0
                    assert not [v for c in d["commands"] for v in c["verbs"] if len(set(v.get("stations") or [])) > 1]      # as the room is: the 12 pipettings or scrapes between hood and reactor
                    a, b = say(d), say(base)                                                      # the same verbs in the same order; "the rest" of a pipetting is read off the lab, whose clock runs shorter
                    assert len(a) == len(b) and all(x == y or (x.startswith("Pipette 0.7") and y.startswith("Pipette 0.7") and x.split(" mL")[1] == y.split(" mL")[1]) for x, y in zip(a, b))


def test_its_notches_count_without_the_switch_and_only_in_this_room(monkeypatch):
    """tool_notches_alone.  HOST2_TOOL_STAND turns the pipettes of all five labs; this room does not need that"""
    from rua.host2 import tool_stand as TS
    from rua.host2.room import carrier as C

    own = inv(".reactor")
    other = json.loads((RP.INVENTORIES / "l6_lab4_sensitiser_qc_photoox.json").read_text())
    assert own["tool_notches_alone"] is True and other.get("tool_notches") and "tool_notches_alone" not in other
    monkeypatch.setitem(C.STATE, "inv", own)
    assert TS.of_room("fume_hood", "0") == TS.of_room("fume_hood", "2") == own["tool_notches"]["fume_hood"]
    assert TS.of_room("bench", "0") == {}                                          # another stand of the same room: as built
    for room in (other, None):
        monkeypatch.setitem(C.STATE, "inv", room)
        assert all(TS.of_room(z, "0") == {} for z in ("fume_hood", "bench"))
    for env, want in (("", False), ("l6_lab4_sensitiser_qc_photoox=reactor,l6_lab1_gc_monitored_ester=tools", False), ("l6_lab1_gc_monitored_ester=tools,l6_lab5_parr_hydrogenation=reactor", True)):
        monkeypatch.setenv("HOST2_ROOM_INVENTORY", env)
        assert TS.alone() is want


def test_a_place_is_asked_from_the_robots_real_stand(monkeypatch):
    """12-24: beside P2 at the reactor every place was "too far aside", measured from the middle of the reactor's line"""
    from rua.host2.labtask import cap_spot as CS

    stand, spot = [(18.725, 1.295, -1.5707963)], (18.491, 0.699)      # P2's stand 0.4 m right of the middle (19.125); the place found in the room
    monkeypatch.delenv(CS.FROM_STAND, raising=False)
    assert not CS.before_stand(stand, *spot)                          # off: as ever
    monkeypatch.setenv(CS.FROM_STAND, "1")
    assert CS.before_stand(stand, *spot) and not CS.before_stand([(19.125, 1.295, -1.5707963)], *spot)      # from the stand, not from the middle
    assert not CS.before_stand(stand, 18.491, 0.40) and not CS.before_stand(stand, 18.491, 1.40) and not CS.before_stand([], *spot)      # too deep; behind the robot; no stand known


def test_the_second_scrape_finds_its_stand_only_where_the_jar_is_at_hand():
    """12-24: the scrape out of the reactor's vessel had no place of its own; it takes the target's, but not when the jar stands in the hood 16 m away (the room as it is, run6)"""
    import types

    from rua.host2.labtask import stands as SD

    st = {"origin_xy": (19.125, 0.9625), "direction_xy": (-1.0, 0.0), "facing_yaw": -1.5707963}
    where = lambda x: types.SimpleNamespace(scene=types.SimpleNamespace(containers={"waste_pdc_spent": "jar"}), pose=lambda n: ((x, 0.70, 0.9), None), where=lambda n: ({"place": "hood_pad", "position": "P2"}, None))      # noqa: E731
    port, row = types.SimpleNamespace(SC=types.SimpleNamespace(env_origin=lambda i: (0.0, 0.0, 0.0))), {"target": "waste_pdc_spent"}
    assert SD._target_here(port, where(18.60), row, st) == "hood_pad:P2" and SD._target_here(port, where(3.0), row, st) is None
    assert SD._target_here(port, where(18.60), {"target": "elsewhere"}, st) is None
    e = SD.find("unitree_g1d_dex3", "scrape", "parr_4591_vessel", "hood_pad:P2", T, ST)
    assert e["left"] == [0.4, 0.06] and "right" not in e                                          # the left hand: the right one is shut out by the tweezers
    p = SD.find("unitree_g1d_dex3", "scrape", "pd_c_10", "hood_pad:P2", T, ST)
    assert p["first"] == "left" and p["left"] == p["right"] == [0.4, 0.06]


def test_the_two_bottles_and_the_vial_are_done_from_0_35_m_to_the_left_at_the_reactor_only():
    """12-24 20:45: the late caps of the waste and the methanol bottle, their picks and the 20 mL vial's: by hand from here, not from the middle of the line.  12-25: the vial's two caps as well (from the middle 0 of 8 and 1 of 14, from here 1 of 1 each)."""
    from rua.host2.labtask import stands as ST
    body, task = "unitree_g1d_dex3", "l6_lab5_parr_hydrogenation"
    for cls, item, place in [(c, "waste_org_1", "hood_pad:P6") for c in ("uncap", "recap", "pick")] + [(c, "methanol_hplc_500ml", "hood_pad:P3") for c in ("uncap", "recap", "pick")] + [(c, "hs_vial_20ml_1", "hood_pad:P1") for c in ("pick", "uncap", "recap")]:
        row = ST.find(body, cls, item, place, task, "parr_4591")
        assert row and row["left"] == row["right"] == [-0.35, 0.06], (cls, item)
        old = ST.find(body, cls, item, place, task, "fume_hood")                 # the old room: as before
        assert old is None or old.get("stations") != ["parr_4591"], (cls, item)
        assert ST.find(body, cls, item, place, "l6_lab1_plga_campaign", "parr_4591") is None
