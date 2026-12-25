"""HOST2_START_REACH: the place where a pipetting or a pour begins.  Pure parts only; the check itself needs a running lab."""
import re
import time
from pathlib import Path

from rua.host2.labtask import stand_clear as SC
from rua.host2.labtask import start_reach as SR

RUA = Path(__file__).resolve().parents[1]
NOW = (0.0, 0.06)
LINE = [q for q in SR.spots(0.06) if q != NOW]


class Way:
    """A hand that gets there from the places in `good`."""

    def __init__(self, good, way=None):
        self.good, self.asked, self.way = good, [], [way, None]

    def __call__(self, root):
        self.asked.append(root)
        return "" if root in self.good else "out of reach"


def look(ways, free=lambda q: 0.0, until=None, **kw):
    return SR.search(ways, NOW, LINE, lambda u, v: (u, v), free, until or time.time() + 60, **kw)


def span(a, b, v=0.06):
    return {(round(0.05 * i, 3), v) for i in range(round(a / 0.05), round(b / 0.05) + 1)}


def test_off_unless_set(monkeypatch):
    from rua.rl_lab import fleet

    monkeypatch.delenv(SR.SETTING, raising=False)
    assert SR.mode() == "" and SR.begin(None, {"verb_class": "pipette"}, "x", {}) is None
    monkeypatch.setenv(SR.SETTING, "0")
    assert SR.mode() == "" and SR.begin(None, {"verb_class": "pour"}, "x", {}) is None
    monkeypatch.setenv(SR.SETTING, "1")
    assert SR.mode() == "1" and SR.begin(None, {"verb_class": "pick"}, "x", {}) is None
    assert re.search(r" HOST2_START_REACH=\$\{HOST2_START_REACH:-0\} ", fleet.start_script())      # host_up.sh; in a frozen version the live repo's (conftest.py)
    assert "start_reach" in Path(SC.__file__).read_text()


def test_a_place_that_serves_is_kept():
    left, right = Way({NOW} | span(0.2, 0.4)), Way(span(0.2, 0.4))
    r = look([("left", lambda root: "", left), ("right", lambda root: "", right)])
    assert r["stays"] and r["hands"] == ["left"] and "u_m" not in r and left.asked == [NOW] and right.asked == []


def test_the_nearest_that_serves_the_second_of_them():
    left, right = Way(span(0.25, 0.45)), Way(span(0.35, 0.60))
    r = look([("left", lambda root: "", left), ("right", lambda root: "", right)])
    assert (r["u_m"], r["v_m"]) == (0.40, 0.06) and sorted(r["hands"]) == ["left", "right"]      # both hands from 0.35 on, and one step in
    r = look([("right", lambda root: "", Way({(-0.35, 0.06)}))])
    assert r["u_m"] == -0.35                                                                     # one place only: that one
    r = look([("right", lambda root: "", Way(span(-0.6, -0.35) | span(0.5, 0.8)))])
    assert r["u_m"] == -0.40                                                                     # the nearer side, and on in the same direction
    r = look([("right", lambda root: "", Way(span(0.0, 0.3, 0.16)))])
    assert r["v_m"] == 0.16                                                                      # further back only when the line itself serves from nowhere


def test_what_the_facts_say_goes_first_and_a_place_must_be_free():
    way = Way(span(0.1, 0.8))
    r = look([("right", lambda root: "the hand does not get there" if root[0] < 0.4 else "", way)], free=lambda q: None if q[0] == 0.4 else 0.04)
    assert r["u_m"] == 0.50 and all(q[0] >= 0.4 for q in way.asked) and r["why_from_here"] == {"right": "the hand does not get there"}


def test_none_and_out_of_time():
    r = look([("right", lambda root: "", Way(set()))])
    assert r["no_place"] and r["asked"] == len(LINE) + 1
    r = look([("right", lambda root: "", Way(span(0.5, 0.5)))], until=time.time() - 1)
    assert r["no_place"] and r["out_of_time"] and r["asked"] == 1


def test_a_place_found_before_is_asked_alone():
    way = Way(span(0.25, 0.8))
    r = SR.search([("right", lambda root: "", way)], NOW, [(0.3, 0.06)], lambda u, v: (u, v), lambda q: 0.0, time.time() + 9, on=0)
    assert r["u_m"] == 0.3 and way.asked == [NOW, (0.3, 0.06)]


def test_the_way_found_is_told():
    r = look([("left", lambda root: "", Way(span(0.1, 0.1), way=(86, 60, 90, 0)))])
    assert r["way"] == [86, 60, 90, 0]


def test_one_grip_for_the_whole_verb():
    class Body:
        """The hand gets to a pose that is in its set for that place."""
        made = 0

        class Hand:
            def __init__(self, ses, h, root, fingers):
                Body.made += 1
                self.root = root

        @staticmethod
        def any_way(hand, poses):
            good = [i for i, p in enumerate(poses) if p in hand.root[1]]
            return good, "" if good else f"not {poses[0]}"
    wide, narrow = {"thumb": 0.0}, {"thumb": 1.0}
    ways = [([(wide, ["take high"])], [("in a", ["a high"]), ("in b", ["b high"])]), ([(wide, ["take low"])], [("in a", ["a low"]), ("in b", ["b low"])])]
    w = SR._Way(Body, None, "right", ways)
    assert w(("p", {"take high", "a high", "b high"})) == "" and Body.made == 1
    assert w(("q", {"take high", "a high", "take low", "a low", "b low"})) == ""                  # the second grip gets everywhere
    assert "in b: not b high" in w(("r", {"take high", "a high", "b low"}))                       # never one grip here and the other there
    assert w(("s", {"a high", "b high"})).startswith("the tool: not take high")
    tool = SR._Way(Body, None, "right", ways, w.hands, False)
    n = Body.made
    assert tool(("r", {"take high", "a high", "b low"})) == "" and Body.made == n                 # the tool alone; the picture of that place is used again
    assert SR._Way(Body, None, "right", [([(narrow, ["x"]), (wide, ["take high"])], [])])(("p2", {"take high"})) == ""


def test_names_and_places():
    assert SR.key({"task": "l6_lab4_x", "verb_class": "pipette", "plan": {"source": "a", "target": "b"}}, "pads") == "lab4|pipette|pads|a|b"
    assert SR.key({"verb_class": "pour", "item": "a", "target": "b"}, "pads") == "|pour|pads|a|b"
    s = SR.spots(0.06)
    assert s[0] == (0.0, 0.06) and s[1] == (0.05, 0.06) and s[2] == (-0.05, 0.06) and len(s) == len(SR.BACKS_M) * (2 * round(SR.FAR_M / SR.STEP_M) + 1)


def test_the_tool_comes_out_of_its_stand_and_in_again_with_the_turn_that_took_it():
    """12-23, water panel k 11: turned 42 deg the hand gripped the pipette and could not draw it out, turned 55 deg it did."""
    import numpy as np
    e, asked, up = np.array([1.0, 0.0, 0.0]), [], 0.008

    class Body:
        Hand = staticmethod(lambda bs, h, root, fingers: "hand")

        @staticmethod
        def any_way(hand, poses):
            asked.append([(r, tuple(np.round(p, 3))) for r, p in poses])
            good = [i for i, (r, p) in enumerate(poses) if r in ("42", "55", "70") and not (r == "42" and p[0] > 0.01) and not (r in shut and p[2] > 0.001)]
            return good, "" if good else "out of reach"
    for shut, says in (((), ""), (("55",), ""), (("55", "70"), "the tool: brought back: out of reach")):
        asked.clear()
        w = SR._Way(Body, None, "left", [([({}, [(r, np.zeros(3)) for r in ("0", "42", "55", "70")])], [])])
        assert not w.knows(("here",)) and w.drawn(e, up)(("here",)) == says and w.knows(("here",)) and not w.knows(("there",))
        n = len(asked)
        assert w(("here",)) == "" and len(asked) == n                                              # the rank without the stand's way: worked out already
        assert asked[1] == [(r, (SR.OUT_M, 0.0, 0.0)) for r in ("42", "55", "70")]                # only the turns that took it, moved as they are
        assert asked[2] == [(r, (SR.OUT_M, 0.0, up)) for r in ("55", "70")]                       # then only those that got out
        if not says:
            assert asked[3] == [(r, (0.0, 0.0, up)) for r in ("55", "70") if r not in shut]


def test_what_an_earlier_question_worked_out_counts_after_the_time_is_up():
    class T:
        def __init__(self, known):
            self.known = known

        def __call__(self, root):
            return "" if root[0] == 0.2 else "no"

        def knows(self, root):
            return root[0] in self.known
    ask = lambda known, until: SR.search([("left", lambda r: "", T(known))], (0.0, 0.06), [(0.1, 0.06), (0.2, 0.06)], lambda u, v: (u,), lambda q: 0.0, until, 0)      # noqa: E731
    assert ask((), 0.0) == {"no_place": True, "out_of_time": True, "hands": [], "asked": 1, "why_from_here": {"left": "no"}}
    assert ask((0.2,), 0.0)["u_m"] == 0.2 and ask((), float("inf"))["u_m"] == 0.2


def test_the_way_out_is_asked_with_2_only_and_never_in_place_of_what_1_asks():
    src = (RUA / "host2" / "labtask" / "start_reach.py").read_text()
    assert 'ST.ring(inner, t.name) if mode().endswith("2") else None' in src and "return [*drawn, out, only]" in src and "if e is not None else []" in src


def test_a_row_holds_in_the_room_it_was_found_in(monkeypatch):
    """Parr's pipettes stand 16 m from the reactor as the room is built ("none": no place serves), beside it in the variant 'reactor': the same step must not find the old answer there."""
    from rua.host2.labtask import start_reach as SR

    T, n = "l6_lab5_parr_hydrogenation", "lab5|pipette|parr_4591|a|b"
    old, new = {"none": True, "room": ""}, {"u_m": 0.1, "v_m": 0.06, "rank": 0}
    monkeypatch.delenv("HOST2_ROOM_INVENTORY", raising=False)
    assert SR.found_before({n: old}, n, T) == old
    monkeypatch.setenv("HOST2_ROOM_INVENTORY", f"l6_lab1_gc_monitored_ester=tools,{T}=reactor")
    assert SR.found_before({n: old}, n, T) is None
    assert SR.found_before({n: old, "lab5.reactor|pipette|parr_4591|a|b": new}, n, T) == new
    assert SR.found_before({n: {"none": True}}, n, T) == {"none": True} and SR.found_before({n: old}, n, "l6_lab5_spray_dried_mannitol") == old      # a row without a room, a task without a variant: as before


def test_parrs_none_rows_name_their_room():
    import json
    from pathlib import Path

    p = json.loads((Path(__file__).parents[1] / "bodies/unitree_g1d_dex3/start_reach.json").read_text())["places"]
    assert all(v.get("room") == "" for k, v in p.items() if k.startswith("lab5|pipette|parr_4591|") and v.get("none"))
