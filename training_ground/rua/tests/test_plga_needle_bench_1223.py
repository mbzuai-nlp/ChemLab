"""The PLGA room with the long-needle step and the prep bench kept (room variant needle_b).

In the variant 'needle' the needle rack and the sharps box had no asked place: the room refused the whole hand-made arrangement of the prep bench (record
arrange_refused: body needle_rack_prep, off the room surface) and packed all its pads anew, 0.9 m along the bench.  Offline these tests hold only what a file can
say; that the room takes the arrangement is seen in a simulator (the row HOST2_ROOM_INVENTORY__plga_needle.md names the record)."""
import json
from pathlib import Path

INV = Path(__file__).resolve().parents[1] / "host2" / "room" / "inventories"
TASK = "l6_lab4_plga_np_size"
RACK, SHARPS = "body needle_rack_prep", "body sharps_prep"


def _inv(variant=None):
    return json.loads((INV / (f"{TASK}.{variant}.json" if variant else f"{TASK}.json")).read_text())


def test_the_bench_variant_is_the_needle_room_plus_two_asked_places():
    a, b = _inv("needle"), _inv("needle_b")
    for k in set(a) | set(b):
        if k not in ("arrange", "notes"):
            assert a.get(k) == b.get(k), k                       # the same answer (gold_changes), the same things (uses, items, add, bring)
    assert b["notes"][:len(a["notes"])] == a["notes"]
    at_a, at_b = a["arrange"]["pads_prep"]["at"], b["arrange"]["pads_prep"]["at"]
    assert {k: v for k, v in at_b.items() if k not in (RACK, SHARPS)} == at_a
    assert {k: v for k, v in b["arrange"].items() if k != "pads_prep"} == {k: v for k, v in a["arrange"].items() if k != "pads_prep"}
    assert b["arrange"]["pads_prep"]["shift"] == a["arrange"]["pads_prep"]["shift"]
    assert set(at_b) - set(at_a) == {RACK, SHARPS}


def test_lab4bs_places_are_kept_to_the_millimetre():
    base, b = _inv()["arrange"]["pads_prep"], _inv("needle_b")["arrange"]["pads_prep"]
    assert base["shift"] == b["shift"]
    for name, xy in base["at"].items():
        assert b["at"][name] == xy, name


def test_every_thing_of_the_needle_tray_has_an_asked_place():
    """A thing of the station that the arrangement does not name stays at its own centre; the needle tray's lies off the room's benches."""
    b = _inv("needle_b")
    used = {str(u[1]) for u in b.get("uses") or []}              # rows [item, place, station]
    assert {"prep_needle_tray:N2", "prep_needle_tray:N3"} <= used, used
    at = b["arrange"]["pads_prep"]["at"]
    for name in (RACK, SHARPS):
        assert name in at and len(at[name]) in (2, 3) and all(isinstance(c, (int, float)) for c in at[name]), name


def test_the_asked_places_do_not_lie_on_a_named_neighbour():
    """Footprints as published: rack 210 x 110 mm (SP Bel-Art F18854-0005), sharps box at most 130 mm square (B. Braun Medibox 0.8 L; estimated from its volume and height),
    pads 150 mm square.  The room's own check is finer; this one catches a slip of the hand in the file."""
    at = _inv("needle_b")["arrange"]["pads_prep"]["at"]
    half = {RACK: (0.105, 0.105), SHARPS: (0.065, 0.065)}
    for name, (hx, hy) in half.items():
        x, y = at[name][:2]
        for other, q in at.items():
            if other == name or not other.startswith("pad "):
                continue
            assert abs(x - q[0]) >= hx + 0.075 or abs(y - q[1]) >= hy + 0.075, (name, other)
