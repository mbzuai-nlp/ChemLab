"""HOST2_SHORT_STRAIGHT=1, default 0: a short move of a held thing that stands in an opening goes as asked, not out of the opening and in again (rua/bodies/_twohand/around.py _stays_in)."""
import numpy as np
import pytest

from rua.tests import test_around_1222 as TA

L, R_ROD, AT, TOP = 0.150, 0.00175, (0.42, 0.12, 0.93), 0.05


def way(monkeypatch, sw, by, wall=None, beside=None, fixed=False, ring=None, thing="/r/spat", rad=R_ROD, a=0.014):
    """A spatula's rod (or `thing`, half as thick as rad) hung under the hand, its foot 50 mm under a plate with a hole of 14 mm (a); the hand goes `by` (m)."""
    monkeypatch.setenv("HOST2_SHORT_STRAIGHT", sw)
    monkeypatch.setenv("HOST2_LINE_TRUE", "1")
    z, rows = AT[2] + TOP, [TA.BENCH]
    rows += [TA.box(f"{ring or '/r/rack'}/t{n}", -1 if ring is None else 1, (AT[0] + x, AT[1] + y, z), s) for n, x, y, s in
             (("e", 0.5 * a + 0.02, 0, (0.04, 0.24, 0.004)), ("w", -0.5 * a - 0.02, 0, (0.04, 0.24, 0.004)), ("n", 0, 0.5 * a + 0.05, (a, 0.10, 0.004)), ("s", 0, -0.5 * a - 0.05, (a, 0.10, 0.004)))]
    if wall is not None:
        rows.append(TA.box("/r/other/w", -1, (AT[0] + by[0] + wall, AT[1], AT[2] + 0.12), (0.004, 0.10, 0.03)))
    start = (AT[0], AT[1], AT[2] + 0.140)
    held = TA.rod(f"{thing}/body", 0, (AT[0], AT[1], AT[2] + L / 2), rad, L)
    bodies = [thing] + ([] if ring is None else [ring])                  # ring: the plate with the hole is a body of this name that stands free
    F = TA.finder([*rows, held], bodies)
    q = TA.with_hand_at(F, "left", start)
    if beside is not None:                                   # a second tool's rod that stands so far ahead of the middle finger's end link (m)
        m = TA.mover(F, q, F.b["arms"]["left"])
        (e,), _ = m.at(m.fk(np.array([[q[n] for n in F.b["arms"]["left"]]])), "left_hand_middle_1_link", (0.02, 0.0, 0.0))
        F = TA.finder([*rows, held, TA.rod("/r/micro/body", -1 if fixed else len(bodies), (e[0] + beside, e[1], e[2] + TA.Z0), 0.002, 0.06)], bodies + ["/r/micro"])
    J = F.b["arms"]["left"]
    mv = TA.mover(F, q, J)
    p, R = mv.at(mv.fk(np.array([[q[n] for n in J]])), "left_hand_palm_link", (0.0, 0.0, 0.0))
    w, *_ = TA.go(F, q, "left", tuple(s + b for s, b in zip(start, by)), held={"left": [thing]}, palm_w={"left": (R[0], p[0])})
    return w


def far(w):
    return 0.0 if w is None or w.Q is None else float(w.info.get("extra_m") or 0.0)


@pytest.mark.parametrize("by", [(-0.006, 0.0, 0.0), (0.008, 0.0, 0.0), (0.0, -0.008, 0.0), (0.0, 0.006, 0.0)])
def test_a_short_move_in_the_ring_goes_as_asked(monkeypatch, by):
    """As in the room (lab 3): 4 to 6 mm to the side became 110 mm: out of the ring, over the plate and in again."""
    w = way(monkeypatch, "0", by)
    assert far(w) > 0.10 and "out of and into the opening" in w.info["way"]
    assert way(monkeypatch, "1", by) is None                 # as planned: straight; the contact rule watches


def test_a_little_farther_it_stood_still(monkeypatch):
    w = way(monkeypatch, "0", (0.0, -0.012, 0.0))
    assert w.info.get("goal_inside") and w.info["hand_path_m"] == 0.0
    assert way(monkeypatch, "1", (0.0, -0.012, 0.0)) is None


def test_longer_moves_and_the_way_out_are_as_before(monkeypatch):
    for by in ((0.0, 0.0, 0.10), (0.03, 0.0, 0.0), (0.0, 0.0, 0.012)):
        a, b = way(monkeypatch, "0", by), way(monkeypatch, "1", by)
        assert (a is None) == (b is None) and (a is None or a.info.get("way") == b.info.get("way") and abs(far(a) - far(b)) < 0.03), by


def test_something_else_in_the_way_is_still_gone_round_or_named(monkeypatch):
    """The rod would meet a second thing that it does not touch yet."""
    a, b = way(monkeypatch, "0", (0.014, 0.0, 0.0), wall=0.0), way(monkeypatch, "1", (0.014, 0.0, 0.0), wall=0.0)
    assert a is not None and b is not None


def test_a_finger_that_touches_a_neighbour_goes_as_before(monkeypatch):
    """12-25 05:33, calcination k 146 on try5c: the middle finger lay at the micro spatula beside it; straight on it met it with 14 N and the held spatula was lost."""
    a, b = (way(monkeypatch, sw, (0.006, 0.0, 0.0), beside=0.020) for sw in "01")
    assert a is not None and "micro" in a.info["in_the_way"] and b is not None and b.info["in_the_way"] == a.info["in_the_way"] and far(a) == pytest.approx(far(b), abs=0.02)


def test_a_neighbour_that_it_does_not_touch_yet_is_looked_at_as_before(monkeypatch):
    """5 mm free of it at the start, met on the way."""
    assert way(monkeypatch, "1", (0.008, 0.0, 0.0)) is None
    assert way(monkeypatch, "1", (0.008, 0.0, 0.0), beside=0.040) is not None


def test_all_that_is_met_counts_not_only_the_nearest_pair(monkeypatch):
    """14 mm: the held rod at its ring is the nearest pair of every arm pose, and a finger comes down on the plate as well (10 mm free at the start): not a move that stays in the ring.
    The first form of the rule left the moving hand's own pairs out here and let it pass."""
    assert way(monkeypatch, "1", (0.014, 0.0, 0.0)) is not None


@pytest.mark.parametrize("fixed", [False, True])
def test_a_finger_near_a_thing_but_not_at_it_is_not_there_already(monkeypatch, fixed):
    """a finger 1 to 2.5 mm from a wall and 8 mm to it: with "nearer than 3 mm" it ran into the wall until the 14 N stop; without the switch it stops clear and says so."""
    for beside in (0.036, 0.037):
        assert way(monkeypatch, "1", (0.008, 0.0, 0.0), beside=beside, fixed=fixed) is not None, beside


JAR, RACKS = "/World/envs/env_0/RigidObjects_Labware_bet_ref_alumina", ("/World/envs/env_0/RigidObjects_Prop_tool_rack_bench", "/World/envs/env_0/RigidObjects_Labware_holder_tr_analysis_tube_rack_20mm")


def test_a_free_vessel_is_no_opening_to_stay_in(monkeypatch):
    """a spatula in an open bottle that stands free, 12 mm to its wall: straight it pushed the bottle about 10 mm and nothing was said."""
    for by in ((-0.012, 0.0, 0.0), (0.0, 0.008, 0.0)):
        a, b = way(monkeypatch, "0", by, ring=JAR), way(monkeypatch, "1", by, ring=JAR)
        assert (a is None) == (b is None) and (a is None or far(a) == pytest.approx(far(b), abs=0.02)), by
    from rua.bodies._twohand import around as AR
    for n, yes in ((JAR, False), (RACKS[0], True), (RACKS[1], True), ("/World/envs/env_0/RigidObjects_Labware_xrd_holder_1", False), ("/World/envs/env_0/RigidObjects_Labware_ph_standard_7", False),
                   ("/World/envs/env_0/Articulations_Storage_standards_cabinet/door_left", False), ("/World/envs/env_0/Articulations_Stand_syringe_stand_analysis_1/stand", True)):
        assert bool(AR.HOLDS.search(n)) is yes, n


@pytest.mark.parametrize("ring", RACKS)
def test_a_rack_that_stands_free_is_one(monkeypatch, ring):
    assert way(monkeypatch, "1", (-0.008, 0.0, 0.0), ring=ring) is None


def test_the_manual_says_it_only_with_the_switch(monkeypatch):
    from rua.bodies.unitree_g1d_dex3 import manual as GM
    from rua.bodies.unitree_h2plus import manual as HM
    monkeypatch.setenv("HOST2_MOVE_AROUND", "1")
    monkeypatch.setenv("HOST2_SHORT_STRAIGHT", "0")
    off = GM.numbers()["around"], HM._ways(GM.AROUND), HM._ways(GM.WAYS_SHORT)
    assert off[0] == GM.AROUND[True] and GM.short_words() == ""
    monkeypatch.setenv("HOST2_SHORT_STRAIGHT", "1")
    on = GM.numbers()["around"], HM._ways(GM.AROUND), HM._ways(GM.WAYS_SHORT)
    for a, b in zip(off, on):
        assert b.replace(GM.short_words(), "") == a and "up to 15 mm to the side" in b and "straight on until the contact" in b and "  " not in b


TUBE = dict(thing="/r/RigidObjects_Labware_qtube15_9", rad=0.0085, a=0.018, ring="/r/RigidObjects_Labware_holder_quant_r15")


@pytest.mark.parametrize("by", [(0.0, 0.008, 0.0), (0.0, -0.008, 0.0), (0.008, 0.0, 0.0)])
def test_value_2_a_tube_in_its_hole_goes_as_asked(monkeypatch, by):
    """water panel 281: 8 mm to the side with a 15 mL tube in its hole: at 0 out of it, round the rack, lost; at 1 four of four in place."""
    a = way(monkeypatch, "0", by, **TUBE)
    assert a is not None and (far(a) > 0.10 or a.info["hand_path_m"] == 0.0) and any("quant_r15" in n for n in a.info["in_the_way"])          # led round the rack, or it stays where it is
    assert way(monkeypatch, "1", by, **TUBE) is None and way(monkeypatch, "2", by, **TUBE) is None


@pytest.mark.parametrize("thing", ["/r/RigidObjects_Prop_tool_spatula_bench", "/r/RigidObjects_Labware_nmr_tube_2", "/r/RigidObjects_Labware_autosorb_tube_1", "/r/RigidObjects_Labware_syringe_10ml_1", "/r/spat"])
@pytest.mark.parametrize("by", [(-0.006, 0.0, 0.0), (0.0, 0.006, 0.0), (0.0, -0.012, 0.0)])
def test_value_2_leaves_all_else_as_with_0(monkeypatch, thing, by):
    a, b = way(monkeypatch, "0", by, thing=thing), way(monkeypatch, "2", by, thing=thing)
    assert a is not None and b is not None
    assert a.info.get("way") == b.info.get("way") and a.info.get("goal_inside") == b.info.get("goal_inside") and (a.Q is None) == (b.Q is None) and far(a) == pytest.approx(far(b), abs=0.02)


def test_value_2_names():
    from rua.bodies._twohand.around import TUBES

    for n in ("held qtube15_9", "held qtube50_1", "held tube_15ml_3", "held RigidObjects_Labware_tube_50ml_2"):
        assert TUBES.search(n), n
    for n in ("held nmr_tube_2", "held autosorb_tube_1", "held tool_spatula_bench", "held syringe_10ml_1", "held hs_vial_20ml_1", "held sample_tube_1", "held tool_tubecutter_15_1"):
        assert not TUBES.search(n), n


@pytest.mark.parametrize("body", ["unitree_g1d_dex3"])
def test_value_2_the_manual_says_which(monkeypatch, body):
    import importlib

    GM = importlib.import_module(f"rua.bodies.{body}.manual")
    monkeypatch.setenv("HOST2_MOVE_AROUND", "1")
    said = {}
    for sw in "012":
        monkeypatch.setenv("HOST2_SHORT_STRAIGHT", sw)
        said[sw] = GM.short_words()
    assert said["0"] == "" and "a tool in the ring of its stand" in said["1"] and "a 15 or 50 mL tube standing in the hole of a rack" in said["2"] and "tool" not in said["2"]
