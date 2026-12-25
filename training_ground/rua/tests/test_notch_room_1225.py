"""HOST2_NOTCH_ROOM (host2/tool_stand.py), HOST2_HANDLE_SIDES=2 (skills/_handle_sides.py), HOST2_TUBE_BORE=2 and 3 (host2/room/tube_bore.py), without a simulator."""
import dataclasses
import math

import pytest

from rua.host2 import tool_stand as TS
from rua.host2.room import tube_bore as TB
from rua.skills import _handle_sides as HS

SHAFT_R_M = {"pipette": 0.006, "pipette10": 0.010, "pipette200": 0.0045}           # the assets' own (their shaft meshes)


@dataclasses.dataclass
class TP:
    stand_origin: tuple
    pipette_dock: tuple
    pipette10_dock: tuple | None = None
    pipette200_dock: tuple | None = None


def notch(so, deg, z):
    a = math.radians(deg); d = (-math.cos(a), -math.sin(a), 0.0)
    return ((so[0] + 0.08 * d[0], so[1] + 0.08 * d[1], z), tuple(zip((d[1], -d[0], 0.0), d, (0.0, 0.0, 1.0))))


SO = (0.7, -0.3, 0.9)
PLACE = TP(SO, notch(SO, 0.0, 1.0), notch(SO, 60.0, 1.1), notch(SO, -60.0, 1.2))


def test_only_the_10_ml_is_wider_than_its_notch_and_further_out_it_has_room():
    assert TS.half_width(0.080) == pytest.approx(0.0097, abs=1e-4) and TS.half_width(0.088) == pytest.approx(0.0118, abs=1e-4)
    for k, r in SHAFT_R_M.items():
        assert (TS.half_width(0.080) < r) == (k == "pipette10")
        assert TS.half_width(0.080 + TS.OUT_M.get(k, 0.0)) > r + 0.0015
    assert 0.080 + TS.OUT_M["pipette10"] < 0.0965                      # its middle still over the teeth, which end 96.5 mm from the stand's middle


def test_further_out_in_the_same_notch():
    b = TS.further(PLACE)
    (o, R), (o2, R2) = PLACE.pipette10_dock, b.pipette10_dock
    assert R2 == R and o2[2] == o[2] and math.dist(o[:2], o2[:2]) == pytest.approx(0.008) and math.dist(SO[:2], o2[:2]) == pytest.approx(0.088)
    assert (o2[0] - SO[0]) * (o[1] - SO[1]) == pytest.approx((o2[1] - SO[1]) * (o[0] - SO[0]))
    assert (b.pipette_dock, b.pipette200_dock, b.stand_origin) == (PLACE.pipette_dock, PLACE.pipette200_dock, SO)
    assert TS.further(dataclasses.replace(PLACE, pipette10_dock=None)).pipette10_dock is None


def test_notch_room_is_off_unless_asked(monkeypatch):
    monkeypatch.delenv(TS.ROOM_ENV, raising=False)
    assert not TS.roomy()
    monkeypatch.setenv(TS.ROOM_ENV, "1")
    assert TS.roomy()


def test_the_square_turns_with_the_pads_as_they_press(monkeypatch):
    box, face = (30.0, 26.0), 150.0                                       # lab 4's stand: its 30 mm run along [-0.87, 0.50]
    monkeypatch.setenv("HOST2_HANDLE_SIDES", "1")
    one = HS.words("unitree_g1d_dex3", box, face)
    monkeypatch.setenv("HOST2_HANDLE_SIDES", "2")
    two = HS.words("unitree_g1d_dex3", box, face)
    assert HS.on() and "ypr [-12, 0, 90]" in one and "ypr [-15, 0, 90]" in two and "ypr [-12, 0, 90]" not in two
    assert "ypr" not in HS.words("no_such_body", box, face)
    monkeypatch.setenv("HOST2_HANDLE_SIDES", "0")
    assert not HS.on()


# ---- the vessels of INSIDE: their collision walls as they are in the build, 4 mm thick, whatever the glass is
def wall(x0, x1, y0, y1, z0, z1):
    return [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]


CELL = [("floor", wall(-0.00625, 0.00625, -0.00625, 0.00625, 0.0, 0.0015)), ("w", wall(-0.00625, -0.00225, -0.00625, 0.00625, 0.0015, 0.045)), ("e", wall(0.00225, 0.00625, -0.00625, 0.00625, 0.0015, 0.045)),
        ("s", wall(-0.005, 0.005, -0.00625, -0.00225, 0.0015, 0.045)), ("n", wall(-0.005, 0.005, 0.00225, 0.00625, 0.0015, 0.045))]
HELLMA, REFLUX = "labware.hellma_100_10_40_quartz_cuvette", "labware.radleys_rr99918_1_reflux_tube"
TIP_MM = ((0.0, 3.8), (8.7, 5.0), (17.5, 6.2), (26.2, 7.4))                # the 10 mL's tip: so thick from so far up its end on


def thick(up):
    return max(t for a, t in TIP_MM if a <= up)


def test_a_square_cell_is_open_as_the_maker_says():
    boxes = [(k, TB.box(p)) for k, p in CELL]
    new = dict(TB.wide(boxes, TB.INSIDE[HELLMA]))
    assert set(new) == {"w", "e", "s", "n"}                                # not its floor
    for k, (g,) in new.items():
        r = math.hypot(*g["centre"][:2])
        assert r - g["size"][0] / 2 == pytest.approx(0.005 if k in "we" else 0.00475) and r + g["size"][0] / 2 == pytest.approx(0.00625)   # inside; the outside where it was
        assert g["centre"][2] - g["size"][2] / 2 == pytest.approx(0.0015) and g["centre"][2] + g["size"][2] / 2 == pytest.approx(0.045)
    # the tip of the 10 mL pipette: as shipped not deeper than 8.7 mm; opened, down to the lowest place the lab counts
    assert thick(8.6) < 4.5 < thick(9.0) and thick(20.0) < 9.5


def test_a_round_tube_only_over_its_joint():
    def ring(z0, z1, ri, ro, n=8):
        out = []
        for i in range(n):
            a, w = 2 * math.pi * i / n, ro * math.tan(math.pi / n)
            c, s = math.cos(a), math.sin(a)
            out.append((f"{z0}_{i}", [(r * c - t * s, r * s + t * c, z) for r in (ri, ro) for t in (-w, w) for z in (z0, z1)]))
        return out
    joint, tube = ring(0.0, 0.029, 0.008, 0.0105), ring(0.029, 0.117, 0.008, 0.012)
    new = dict(TB.wide([(k, TB.box(p)) for k, p in joint + tube], TB.INSIDE[REFLUX]))
    assert set(new) == {k for k, _p in tube}
    assert all(math.hypot(*g["centre"][:2]) - g["size"][0] / 2 == pytest.approx(0.010) for (g,) in new.values())


def test_a_wall_that_is_thin_already_stays():
    thin = [("w", TB.box(wall(-0.00625, -0.005, -0.00625, 0.00625, 0.0015, 0.045)))]
    assert TB.wide(thin, {"x": 0.005, "y": 0.005}) == [] and TB.wide([("f", None)], {"x": 0.005, "y": 0.005}) == []


def test_those_vessels_only_from_2_the_reflux_tube_only_at_3(monkeypatch):
    for v, on, n in (("0", False, 0), ("1", True, 0), ("2", True, 2), ("3", True, 3)):
        monkeypatch.setenv(TB.ENV, v)
        assert (TB.on(), len(TB.shapes()), REFLUX in TB.shapes()) == (on, n, v == "3")
    monkeypatch.setenv("HOST2_ROUND_SIDE", "1")
    assert TB.install(None, {}) == {}


def test_the_table_names_types_the_labs_have():
    from pathlib import Path
    inv = Path(TB.__file__).resolve().parent / "inventories"
    text = "".join(p.read_text() for p in sorted(inv.glob("l6_lab1_acet*.json")) + sorted(inv.glob("l6_lab4_*.json")))
    assert all('"' + t + '"' in text for t in TB.INSIDE)


def test_the_new_pieces_are_said_by_their_things_name():
    from rua.host2 import manual as M
    from rua.isaac import clearance as CL
    said = CL.body_label("/World/envs/env_0/RigidObjects_Labware_cuvette_qs_2", f"/World/envs/env_0/RigidObjects_Labware_cuvette_qs_2/{TB.NAME}_03")
    assert said == f"cuvette_qs_2/{TB.NAME}_03" and M._PART.sub(r"\1", f"-y 65 mm ({said})") == "-y 65 mm (cuvette_qs_2)"


# HOST2_HANDLE_SIDES=3: "there it does not" only when the look that refuses a move says so too; a free place without a way to it is told as that
def _body(monkeypatch, first, again, ways):
    """openings() finds `first`, _opens_sure.look() `again` for the shape pinch; stands_so(way=True) finds a way at these openings (mm)."""
    import types

    from rua.host2 import hand_words as HW
    from rua.skills import _facts as F, _opens_sure as OS
    asked = []
    ad = types.SimpleNamespace(openings=lambda bs, h, at, whole=False: {"pinch": list(first)}, open_words=lambda s, v: "pinch open " + ", ".join(f"{1e3 * x:.0f}" for x in v) + " mm",
                               stands_so=lambda bs, h, xyz, R, shape, m, way=False: asked.append(round(1e3 * m)) or {"room": True, "way": round(1e3 * m) in ways})
    monkeypatch.setattr(F, "closing", lambda s: types.SimpleNamespace(of_hand=lambda p, h: p))
    monkeypatch.setattr(F, "shape_points", lambda s: {"pinch": [0.0, 0.0, 0.0]})
    monkeypatch.setattr(F, "at", lambda s, p: list(p))
    monkeypatch.setattr(HW, "shift", lambda p, q, o, k=1.0: list(p))
    monkeypatch.setattr(OS, "look", lambda a, b, h, at, r: r if any(r.values()) else {"pinch": list(again)})
    return types.SimpleNamespace(ad=ad, bs=None), asked


def test_does_not_only_when_the_second_look_says_so_too(monkeypatch):
    from rua.skills import _handle_sides as HS
    sess, _ = _body(monkeypatch, (), (0.055, 0.075), (55, 75))
    monkeypatch.setenv("HOST2_HANDLE_SIDES", "2")
    assert HS.free_at(sess, (0, 0, 1))("right", -15, 90) is False
    monkeypatch.setenv("HOST2_HANDLE_SIDES", "3")
    assert HS.free_at(sess, (0, 0, 1))("right", -15, 90) == "pinch open 55, 75 mm"
    sess, _ = _body(monkeypatch, (), (), ())
    assert HS.free_at(sess, (0, 0, 1))("right", -15, 90) is False


def test_a_free_place_without_a_way_is_told_as_that(monkeypatch):
    from rua.skills import _handle_sides as HS
    monkeypatch.setenv("HOST2_HANDLE_SIDES", "3")
    sess, asked = _body(monkeypatch, (0.04, 0.055, 0.075), (), ())
    t = HS.free_at(sess, (0, 0, 1))("left", 45, -90)
    assert t.endswith(HS.NO_WAY) and asked == [40, 55]
    sess, asked = _body(monkeypatch, (0.04, 0.055, 0.075), (), (55,))
    assert HS.NO_WAY not in HS.free_at(sess, (0, 0, 1))("left", 45, -90)
    say = lambda f: HS.words("unitree_g1d_dex3", (30.0, 26.0), 148.5, f)      # noqa: E731
    t = say(lambda h, y, r: "pinch open 40 mm" + HS.NO_WAY if h == "left" else False)
    assert "pinch open 40 mm (left hand, palm right): there the hand and the robot stand clear, but in one move" in t and "(right hand, palm left): there it does not" in t and HS.NO_WAY not in t
    t = say(lambda h, y, r: "pinch open 40 mm" + HS.NO_WAY if h == "left" else "pinch open 55 mm")
    assert "(right hand, palm left): there the hand gets to the held place" in t and "but in one move" in t and "does not" not in t
