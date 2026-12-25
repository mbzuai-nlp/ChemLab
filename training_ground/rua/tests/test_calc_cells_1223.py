"""lab 3's calcination with the room variant "cells" (HOST2_ROOM_INVENTORY=l6_lab3_calcination=cells): one sorption cell at the analyser at a time, the others in their stand; and
the inventory field rack_seats (room/rack_seats.py): further holes of a rack the build has as places of its pad."""
import json
from pathlib import Path

import pytest

from rua.host2.room import gold as G, rack_seats as RS
from rua.rl_lab import fleet as F

ROOM = Path(G.__file__).resolve().parent
CHK, T, IID, PAD = ROOM.parent / "checks" / "room", "l6_lab3_calcination", "antonpaar_autosorb6100", "characterization_pad"
inv = lambda v: json.loads((ROOM / "inventories" / f"{T}{v}.json").read_text())      # noqa: E731
verbs = lambda f: [v for c in json.loads(Path(f).read_text())["commands"] for v in c["verbs"]]      # noqa: E731
SH = "parr_4591,antonpaar_autosorb6100"
LISTS = {"": {"HOST2_HAND_PARTS": "0"}, "_parts": {"HOST2_HAND_PARTS": "2"}, "_parts_shield": {"HOST2_HAND_PARTS": "2", "HOST2_COVER_REPAIR": SH}, "_parts_xrd": {"HOST2_HAND_PARTS": "2", "HOST2_XRD_DOOR": "2"},
         "_parts_shield_xrd": {"HOST2_HAND_PARTS": "2", "HOST2_COVER_REPAIR": SH, "HOST2_XRD_DOOR": "2"}}


def test_only_the_cells_places_and_the_answer_differ():
    a, b = inv(""), inv(".cells")
    assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} == {"about", "add", "gold_changes", "items", "rack_seats", "text_world_start", "uses"}
    for f in ("add", "items", "text_world_start"):
        assert {k for k in set(a[f]) | set(b[f]) if a[f].get(k) != b[f].get(k)} == {"autosorb_tube_2", "autosorb_tube_3"}, f
    assert "autosorb_tube_1" not in b["text_world_start"]                                                     # the reference's cell hangs at its port as before
    assert {c: b["add"][c]["location"] for c in ("autosorb_tube_2", "autosorb_tube_3")} == {"autosorb_tube_2": {"place": PAD, "position": "P4"}, "autosorb_tube_3": {"place": PAD, "position": "P5"}}
    assert set(b["rack_seats"][PAD]["seats"]) == {"P4", "P5"} and not {f"{PAD}:P4", f"{PAD}:P5"} & {u[1] for u in a["uses"]}      # places nobody else uses


@pytest.mark.parametrize("n", LISTS)
def test_the_list_is_a_whole_answer_and_no_cell_ever_hangs_beside_another(n):
    f = F.verbs_file(T, {"HOST2_ROOM_INVENTORY": f"{T}=cells", **LISTS[n]})
    assert f.name == f"lab3_calcination_cells{n}_verbs.json"
    d = json.loads(f.read_text())
    assert d["gold_run"]["passed"] and d["gold_run"]["score"] == 1.0
    old = verbs(F.verbs_file(T, LISTS[n]))
    work = lambda vs, c: [v["instruction"] for v in vs if v["verb_class"] == c]      # noqa: E731
    for c in {v["verb_class"] for v in old} - {"pick", "place", "base", "press", "door"}:
        assert work(verbs(f), c) == work(old, c), c                                      # what is poured, weighed, opened and closed is the same
    at = {"autosorb_tube_1": f"{IID}:tube_1", "autosorb_tube_2": f"{PAD}:P4", "autosorb_tube_3": f"{PAD}:P5"}
    for v in verbs(f):
        if v["verb_class"] in ("pick", "place") and v["item"] in at:
            at[v["item"]] = None if v["verb_class"] == "pick" else str(v["target"])
            assert sum(str(w).startswith(IID) for w in at.values()) <= 1, (v["instruction"], at)
            held = [w for w in at.values() if w]
            assert len(set(held)) == len(held), at                                       # never two in one hole
    assert at == {"autosorb_tube_1": f"{PAD}:P4", "autosorb_tube_2": f"{PAD}:P2", "autosorb_tube_3": f"{PAD}:P5"}
    assert F.verbs_file(T, LISTS[n]).name == f"lab3_calcination{n}_verbs.json"                # without the variant the list is the one it was


def test_further_holes_of_the_rack():
    rows = inv(".cells")["rack_seats"]
    plan = lambda: {"char_asorb_cell": {"place": PAD, "seats": {"P2": "A5"}}, "other": {"place": "bench_pad", "seats": {"P4": "A1"}}}      # noqa: E731
    p = RS.add_seats(plan(), rows)
    assert p["char_asorb_cell"]["seats"] == {"P2": "A5", "P4": "A9", "P5": "D5"} and p["other"]["seats"] == {"P4": "A1"}
    assert RS.add_seats(p, rows)["char_asorb_cell"]["seats"] == {"P2": "A5", "P4": "A9", "P5": "D5"}      # asked again: the same
    assert RS.add_seats(plan(), {}) == plan() and RS.add_seats({}, rows) == {}
    with pytest.raises(ValueError):
        RS.add_seats(plan(), {PAD: {"holder": "char_asorb_cell", "seats": {"P4": "A5"}}})                # P2's hole
    with pytest.raises(ValueError):
        RS.add_seats(plan(), {PAD: {"holder": "char_asorb_cell", "seats": {"P2": "A1"}}})                # P2 has its hole


def test_nothing_without_the_variant(monkeypatch):
    for v, want in ((None, False), ("", False), ("l6_lab1_gc_monitored_ester=tools", False), (f"{T}=cells", True), (f"l6_lab1_gc_monitored_ester=tools,{T}=cells", True), (f"{T}=nosuch", False)):
        monkeypatch.delenv("HOST2_ROOM_INVENTORY", raising=False)
        if v is not None:
            monkeypatch.setenv("HOST2_ROOM_INVENTORY", v)
        assert RS.on() is want, v
    from rua.host2.room import carrier as C
    monkeypatch.setitem(C.STATE, "inv", inv(""))
    assert RS.of_task() == {}
    monkeypatch.setitem(C.STATE, "inv", inv(".cells"))
    assert RS.of_task()[PAD]["holder"] == "char_asorb_cell"


def test_the_further_holes_go_into_the_room_with_their_rack(monkeypatch):
    """the room moves the pad's places one by one; P4 and P5 are holes of the rack that goes with P2."""
    monkeypatch.setattr(RS, "of_task", lambda: inv(".cells")["rack_seats"])
    A = {"pad_T": {f"{PAD}:P2": "rack's", f"{PAD}:P4": "own", f"{PAD}:P5": "own", f"{PAD}:P1": "own"}}
    RS.same_move(A)
    assert A["pad_T"] == {f"{PAD}:P2": "rack's", f"{PAD}:P4": "rack's", f"{PAD}:P5": "rack's", f"{PAD}:P1": "own"}
    A = {"pad_T": {f"{PAD}:P4": "own"}}                       # the pad went as a whole: so do the holes
    RS.same_move(A)
    assert A["pad_T"] == {}
    monkeypatch.setattr(RS, "of_task", dict)
    A = {}
    RS.same_move(A)
    assert not A.get("pad_T")
