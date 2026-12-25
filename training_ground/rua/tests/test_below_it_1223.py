"""HOST2_BELOW_IT, default 0: what lies under a held thing and how far down, with the scene query replaced by plain boxes and round holes."""
import types

import pytest

from rua.host2 import below_it as BI
from rua.host2 import step_session as SST

UP = (0.0, 0.0, 0.0, 1.0)


def room(monkeypatch, tops, cap_on=False):
    """tops: [(inside(x, y) -> bool, z of the top, scene key or None, path)]"""
    def cast(sess, skip):
        SKIPPED[:] = skip

        def ray(at):
            hits = [(at[2] - z, path) for inside, z, _k, path in tops if inside(at[0], at[1]) and z <= at[2]]
            return min(hits) if hits else None

        def plate(at, q, half):
            g = [i / 12 - 1.0 for i in range(25)]
            k = [i for i in range(3) if half[i] > 2 * BI.PLATE_M]
            hits = []
            for a in g:
                for b in g:
                    v = [0.0, 0.0, 0.0]
                    v[k[0]], v[k[1]] = a * half[k[0]], b * half[k[1]]
                    d = BI.turned(q, v)
                    h = ray([x + y for x, y in zip(at, d)])
                    if h:
                        hits.append(h)
            return min(hits) if hits else None
        return ray, plate
    monkeypatch.setattr(BI, "cast", cast)
    keys = {path: k for _i, _z, k, path in tops}
    return types.SimpleNamespace(inner=types.SimpleNamespace(pose=lambda m: (BODY["p"], BODY["q"]), cap_on=lambda c: cap_on), _key_of_path=lambda p: keys.get(p))


SKIPPED = []
BODY = {}
R = 0.0058                                                   # a 2 mL vial, 32 mm tall, its frame at its foot


@pytest.fixture(autouse=True)
def corners(monkeypatch):
    from rua.isaac import checks as CH
    monkeypatch.setattr(CH, "_local_corners", lambda inner, n: [(x, y, z) for x in (-R, R) for y in (-R, R) for z in (0.0, 0.032)])
    BODY.update(p=(0.5, 0.0, 1.032), q=UP)


FLOOR = (lambda x, y: True, 0.0, None, "/World/envs/env_0/Floor")
BENCH = (lambda x, y: x < 0.6, 0.9, "bench_top", "/World/envs/env_0/Bench")


def test_over_the_bench(monkeypatch):
    s = room(monkeypatch, [FLOOR, BENCH])
    b = BI.of(s, "vial")
    assert b == {"air_mm": 132, "then": b["then"]} and "middle_then" not in b
    assert BI.words(b).startswith(", below it 132 mm of air, then ")


def test_beyond_the_edge_and_half_over_it(monkeypatch):
    s = room(monkeypatch, [FLOOR, BENCH])
    BODY["p"] = (0.61, 0.0, 1.032)
    assert BI.of(s, "vial") == {"air_mm": 1032, "then": "the floor"}
    BODY["p"] = (0.602, 0.0, 1.032)                          # the middle 2 mm beyond, the near rim still over the bench: one ray through the middle would say the floor only
    b = BI.of(s, "vial")
    assert b["air_mm"] == 132 and b["middle_air_mm"] == 1032 and b["middle_then"] == "the floor"
    assert "under a part of it only; under its middle 1032 mm of air, then the floor" in BI.words(b)
    BODY["p"] = (0.596, 0.0, 1.032)                          # the middle on the bench, the far rim over the drop: it meets the bench
    assert BI.of(s, "vial")["air_mm"] == 132


def test_over_a_rack_and_over_its_hole(monkeypatch):
    hole = lambda x, y: (x - 0.5) ** 2 + y ** 2 < 0.0063 ** 2      # noqa: E731
    rack = (lambda x, y: abs(x - 0.5) < 0.05 and not hole(x, y), 0.965, "holder_vials", "/World/envs/env_0/Rack")
    foot = (lambda x, y: abs(x - 0.5) < 0.05, 0.949, "holder_vials", "/World/envs/env_0/Rack/floor")
    s = room(monkeypatch, [FLOOR, BENCH, rack, foot])
    BODY["p"] = (0.5, 0.0, 0.975)                            # right over the hole: it goes in
    b = BI.of(s, "vial")
    assert b["air_mm"] == 26 and b["then"] == "holder_vials" and "middle_then" not in b
    BODY["p"] = (0.503, 0.0, 0.975)                          # 3 mm beside it: the rim is over the deck, the middle over the hole
    b = BI.of(s, "vial")
    assert b == {"air_mm": 10, "then": "holder_vials"}


def test_over_an_open_vessel(monkeypatch):
    wall = (lambda x, y: 0.018 ** 2 < (x - 0.5) ** 2 + y ** 2 < 0.021 ** 2, 0.98, "beaker_50ml", "/World/envs/env_0/Beaker/wall")
    inside = (lambda x, y: (x - 0.5) ** 2 + y ** 2 <= 0.018 ** 2, 0.903, "beaker_50ml", "/World/envs/env_0/Beaker/base")
    s = room(monkeypatch, [FLOOR, BENCH, wall, inside])
    b = BI.of(s, "vial")
    assert b == {"air_mm": 129, "then": "beaker_50ml"}       # through the mouth, to its bottom
    BODY["p"] = (0.516, 0.0, 1.032)
    b = BI.of(s, "vial")
    assert b == {"air_mm": 52, "then": "beaker_50ml"}


def test_over_a_mouth_narrower_than_the_thing(monkeypatch):
    """seen in the simulator, 12-23 20:33: a 35 mm cap over an open 15 mL tube: nine rays passed beside its wall and said the rack"""
    wall = (lambda x, y: 0.0045 ** 2 < (x - 0.5) ** 2 + y ** 2 < 0.0052 ** 2, 0.98, "tube_a", "/World/envs/env_0/TubeA/wall")
    inside = (lambda x, y: (x - 0.5) ** 2 + y ** 2 <= 0.0045 ** 2, 0.903, "tube_a", "/World/envs/env_0/TubeA/base")
    assert BI.of(room(monkeypatch, [FLOOR, BENCH, wall, inside]), "vial") == {"air_mm": 52, "then": "tube_a"}


def test_a_closed_vessel_carried_by_its_cap_is_one_thing(monkeypatch):
    s = room(monkeypatch, [FLOOR, BENCH], cap_on=True)
    assert BI.of(s, "vial_cap")["air_mm"] == 132 and SKIPPED == ["vial_cap", "vial"]
    assert BI.of(s, "vial")["air_mm"] == 132 and SKIPPED == ["vial", "vial_cap"]
    BI.of(room(monkeypatch, [FLOOR, BENCH]), "vial_cap")
    assert SKIPPED == ["vial_cap"]                             # off its thread: the vessel under it is what it would fall on


def test_the_robots_own_parts_are_no_support():
    """12-23, in the simulator: the two-handed robot's path has no "/robot" in it"""
    assert any(m in "/World/envs/env_0/Articulations_robot_twohand/Geometry/AGV_link/left_hand_palm_link" for m in BI.ROBOT)


def test_the_plates_of_a_round_face():
    at, plates = BI.foot([(x, y, z) for x in (-R, R) for y in (-R, R) for z in (0.0, 0.032)], (0.5, 0.0, 1.0), UP)
    assert at == pytest.approx((0.5, 0.0, 1.0)) and len(plates) == 2
    far = max((sum(v * v for v in BI.turned(q, h))) ** 0.5 for q, h in plates)
    assert far == pytest.approx(0.9 * R, abs=1e-4)                                                                              # their corners lie on a circle of nine tenths
    assert len(BI.foot([(x, y, z) for x in (-0.05, 0.05) for y in (-0.03, 0.03) for z in (0.0, 0.02)], (0, 0, 1), UP)[1]) == 1


def test_on_its_side_the_lowest_face_counts(monkeypatch):
    s = room(monkeypatch, [FLOOR, BENCH])
    BODY.update(q=(0.0, 2 ** -0.5, 0.0, 2 ** -0.5), p=(0.5, 0.0, 1.0))
    assert BI.of(s, "vial")["air_mm"] in (94, 95)                       # (5.8 mm under its axis: 94.2, and the plate starts 0.5 mm of its own thickness over it)


def test_nothing_known_says_nothing(monkeypatch):
    s = room(monkeypatch, [])
    assert BI.of(s, "vial") is None and BI.words(None) == ""


def test_the_state_line(monkeypatch):
    v = {"xyz": [0.5, 0.0, 1.05], "opening_m": 0.012, "holding": "vial", "gripped": "vial"}
    st = {"hands": {"left": dict(v), "right": {"xyz": [0.3, -0.2, 1.1], "opening_m": 0.17, "holding": None, "gripped": None}}}
    was = SST.state_line(st)
    st["hands"]["left"]["below"] = {"air_mm": 132, "then": "the bench or a shelf"}
    now = SST.state_line(st)
    assert now == was.replace("holding vial", "holding vial, below it 132 mm of air, then the bench or a shelf")
    assert SST.compact_state(st)["hands"]["left"]["below"]["air_mm"] == 132 and "below" not in SST.compact_state(st)["hands"]["right"]
    assert not BI.on()


def test_right_below():
    assert BI.words({"air_mm": 0, "then": "hood_pad:P3"}) == ", right below it hood_pad:P3"


def test_a_step_whose_pictures_tell_hides_it_too():
    from rua.host2.vision import quiet as Q
    s = ", holding vial, below it 132 mm of air, then the bench or a shelf (under a part of it only; under its middle 1032 mm of air, then the floor), turned"
    assert Q.text("left hand, opening 12 mm" + s) == "left hand, opening 12 mm, turned"
    assert "below" in Q.KEYS


def test_the_first_text_reads_the_name_without_the_comma():
    from rua.host2 import first_text
    t = "left hand [0.500, 0.000, 1.050], fingers forward, palm down (ypr [0, 0, 0]), shape nip, opening 12 mm, holding vial_cap, below it 132 mm of air, then the bench or a shelf"
    assert first_text.hands_of(t)["left"]["holding"] == "vial_cap"


HANDS = {"left": {"xyz": [0.5, 0.0, 1.05], "holding": "vial", "below": {"air_mm": 132, "then": "the bench or a shelf"}}, "right": {"xyz": [0.3, -0.2, 1.1], "holding": None}}


def test_a_move_that_fell_short_says_it_itself():
    ask = {"control": "move", "hand": "left", "xyz": [0.5, 0.1, 0.95]}
    for st in ("stopped", "refused"):
        assert BI.after(ask, {"status": st}, HANDS)["below"]["left"] == {"air_mm": 132, "then": "the bench or a shelf", "thing": "vial"}
    assert BI.after(ask, {"status": "reached"}, HANDS) == {}
    assert BI.after(dict(ask, hand="right"), {"status": "stopped"}, HANDS) == {}                       # the hand that moved holds nothing: the state line has the other one
    assert BI.after({"control": "hand", "hand": "left", "value": 1}, {"status": "stopped"}, HANDS) == {}
    assert BI.after(ask, {"status": "stopped"}, {"left": dict(HANDS["left"], below=None)}) == {}         # switch off: the host gives nothing


def test_the_line_of_that_move():
    ask = {"control": "move", "hand": "left", "xyz": [0.5, 0.1, 0.95]}
    out = {"control": "move", "status": "stopped", "reason": "contact", "contact_with": "beaker_50ml", "contact_by": "left", "contact_on": "wrist", "contact_force_n": 6.0, "hands": {"left": {"xyz": [0.5, 0.0, 1.05]}}}
    was = SST.say(ask, out)
    now = SST.say(ask, dict(out, **BI.after(ask, out, HANDS)))
    assert now == was + "; under vial in the left hand: 132 mm of air, then the bench or a shelf"
    from rua.host2.vision import quiet as Q
    assert Q.text(now) == Q.text(was)


def test_words_over_an_edge_in_that_line():
    b = {"left": {"thing": "vial", "air_mm": 0, "then": "hood_pad:P3", "middle_air_mm": 900, "middle_then": "the floor"}}
    assert BI.say(b) == "; under vial in the left hand: right below it hood_pad:P3 (only a part of it is over that; under its middle 900 mm of air, then the floor)" and BI.say(None) == ""
