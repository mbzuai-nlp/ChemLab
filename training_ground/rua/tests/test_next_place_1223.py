"""(HOST2_GRIP_FITS_NEXT, HOST2_NEXT_PLACE_FACT): the helper asks its grips for the thing's next place; the texts say where it goes and whether the hand would be clear there."""
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.host2.labtask import assist as AS
from rua.skills import _next_place as NP
from rua.tests.test_give_centred_1223 import lab  # noqa: F401 - the same fake room

V = [{"verb_class": "pick", "item": "v"}, {"verb_class": "base", "station": "pan"}, {"verb_class": "press", "station": "pan", "instrument": "pan", "item": "key_door_left"},
     {"verb_class": "place", "item": "v", "target": "pan:x", "station": "pan"}, {"verb_class": "pick", "item": "v"}, {"verb_class": "place", "item": "w", "target": "P:1", "station": "s"},
     {"verb_class": "place", "item": "v", "target": "P:2", "station": "s"}, {"verb_class": "pick", "item": "v"}]


def test_the_next_place_is_the_lists_own():
    assert NP.next_in(V, 1, "v") == {"k": 4, "place": "pan:x", "station": "pan", "moved": "pan", "parts": {"door_left": None}}
    assert NP.next_in(V, 0, "v") is None                       # taken up before it is set down: somebody else's
    assert NP.next_in(V, 5, "v") == {"k": 7, "place": "P:2", "station": "s"}
    assert NP.next_in(V, 8, "v") is None and NP.next_in(V, 1001, "v") is None and NP.next_in(V, None, "v") is None


def answers(monkeypatch, table):
    asked = []
    NP.ANSWERS.clear()

    def ask(port, item, nx, hand, grip=None, task=None, at_point=True, beside=True):
        asked.append(grip["id"])
        return None if table[grip["id"]] is None else {"fits": table[grip["id"]]}
    monkeypatch.setattr(NP, "ask", ask)
    return asked


G = [{"id": c, "hand": "left"} for c in "abc"]


def order(grips=G):
    return [g["id"] for g in NP.in_order(None, "v", {}, grips)]


def test_a_clear_grip_comes_first_and_only_as_many_are_asked(monkeypatch):
    asked = answers(monkeypatch, {"a": 0, "b": 2, "c": 2})
    assert next(iter(NP.in_order(None, "v", {}, G)))["id"] == "b" and asked == ["a", "b"]
    assert order() == ["b", "c", "a"]


def test_the_first_clear_one_of_todays_order_stays_and_none_keeps_the_order(monkeypatch):
    asked = answers(monkeypatch, {"a": 2, "b": 2, "c": 2})
    assert next(iter(NP.in_order(None, "v", {}, G)))["id"] == "a" and asked == ["a"]
    answers(monkeypatch, {"a": 0, "b": 1, "c": 2})
    assert order() == ["c", "b", "a"]
    answers(monkeypatch, {"a": 0, "b": 0, "c": 0})
    assert order() == ["a", "b", "c"]
    asked = answers(monkeypatch, {"a": None, "b": 2, "c": 2})
    assert order() == ["a", "b", "c"] and len(asked) == 1       # a place that cannot be asked: as before, once


def test_every_grip_comes_out_once_when_it_fails(monkeypatch):
    def ask(*a, **k):
        raise RuntimeError("no answer")
    monkeypatch.setattr(NP, "ask", ask)
    rec = []
    assert [g["id"] for g in NP.in_order(None, "v", {}, G + [dict(G[0])], rec)] == ["a", "b", "c"] and "no answer" in rec[0][1]["error"]


def test_the_helper_hands_over_the_clear_one_and_says_so(lab, monkeypatch):  # noqa: F811
    asked = answers(monkeypatch, {"a": 0, "b": 2})
    p = lab([0.0, 0.0])
    p.next_for, p.next_task = lambda item: {"k": 4, "place": "pan:x", "station": "pan"}, "t"
    r = AS.give(p, "v")
    assert r["grip"] == "a" and "next_place" not in r and not asked                       # off
    monkeypatch.setenv(NP.GRIP, "1")
    p.took.clear()
    r = AS.give(p, "v")
    assert r["ok"] and r["grip"] == "b" and p.took == ["b"] and r["next_place"] == "pan:x" and [i for i, _a in r["asked"]] == ["a", "b"], r
    p.took.clear()
    p.next_for = lambda item: None                                                        # not set down any more in this task
    assert AS.give(p, "v")["grip"] == "a" and p.took == ["a"]


def test_a_clear_grip_that_slides_is_tried_as_often_as_before(lab, monkeypatch):  # noqa: F811
    answers(monkeypatch, {"a": 0, "b": 2})
    monkeypatch.setenv(NP.GRIP, "1")
    p = lab([9.0] * AS.GIVE_TRIES + [0.0])
    p.next_for = lambda item: {"k": 4, "place": "pan:x", "station": "pan"}
    r = AS.give(p, "v")
    assert r["ok"] and p.took == ["b"] * AS.GIVE_TRIES + ["a"], r


def test_as_if_turns_the_numbers_and_gives_them_back(monkeypatch):
    from rua.bodies.unitree_g1d_dex3 import around as AW
    from rua.host2.bodies import G1D

    R, t = np.stack([np.eye(3)] * 4), np.array([[1.0, 0.0, 1.0], [5.0, 5.0, 1.0], [5.1, 5.0, 1.0], [5.2, 5.0, 1.0]])
    room = type("Room", (), {"bodies": ["/W/v", "/W/pan/base", "/W/pan/base/door", "/W/pan/base/door_top"], "poses": lambda self: (R, t)})()
    old = [("the poses", "read before")]                  # inside picture_keep.still()
    fd = NS(_room=lambda: room, _pk_still=old)
    monkeypatch.setattr(AW, "finder", lambda ses: fd)
    inner = NS(env=NS(scene=NS(env_origins=[[0.0, 0.0, 0.0]])), pose=lambda n: ([1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]))
    ses = NS(q=np.zeros(1), tgt=np.zeros(1), bp=np.array([[0.6, 0.0, 1.0, 0, 0, 0, 1.0]]), root_p=np.array([0.5, 0.0, 0.0]), root_R=np.eye(3), yaw=0.0, RA=np.eye(3), oA=np.array([0.5, 0.0, 0.0]),
             RAc=np.eye(3), pAc=np.zeros(3), shape={}, objects={}, floor_z=0.0, _read=lambda: 1 / 0)
    was = {k: np.copy(v) if isinstance(v, np.ndarray) else v for k, v in vars(ses).items()}
    with G1D.as_if(NS(), ses, inner, "v", {"v": "/W/v"}, at=(5.0, 4.0, math.pi / 2), doors={"/W/pan": {"door": (np.eye(3), np.zeros(3), np.array([0.0, 0.15, 0.0]))}}) as ok:
        assert fd._pk_still == [None]
        ses._read()                                         # what the simulator reads now is not asked again
        p, q = inner.pose("v")
        Rr, tt = room.poses()
        assert ok and np.allclose(p, [5.0, 4.5, 1.0]) and np.allclose(tt[0], p) and np.allclose(ses.bp[0][:3], [5.0, 4.1, 1.0])
        assert np.allclose(ses.RA.T @ (ses.bp[0][:3] - ses.oA), [0.1, 0.0, 1.0])          # the hand is where it was in the robot's own frame
        assert np.allclose(tt[1], t[1]) and np.allclose(tt[2], [5.1, 5.15, 1.0]) and np.allclose(tt[3], t[3])     # the door is slid open, the instrument and the door that nobody works stand
    for k, v in was.items():
        assert np.allclose(getattr(ses, k), v) if isinstance(v, np.ndarray) else getattr(ses, k) is v or getattr(ses, k) == v, k
    assert fd._pk_still is old and inner.pose("v")[0] == [1.0, 0.0, 1.0] and np.allclose(room.poses()[1], t) and t[2][2] == 1.0


def test_the_words_say_a_fact():
    nx = {"place": "pan:x"}
    assert NP.said({"fits": 2, "turn_deg": 0}, "left", nx) == "at pan:x, where it goes next, upright in the left hand as it is held now, that hand would stand clear"
    s = NP.said({"fits": 0, "why": "the left palm would be 40 mm inside the pan", "doors": ["door_left", "door_right"]}, "left", nx)
    assert "would not stand clear: the left palm would be 40 mm inside the pan" in s and "(its door_left and door_right as the steps before that one leave them)" in s
    assert "20 mm beside it" in NP.said({"fits": 2, "turn_deg": 30, "beside": [0.02, 0.0]}, "left", nx)
    s = NP.said({"fits": 1, "above_mm": 20, "why": "the lid would be 12 mm inside the hand"}, "right", nx)
    assert s.endswith("that hand would not stand clear at the exact point: the lid would be 12 mm inside the hand; with the thing 20 mm above it it would")


def test_a_way_out_above_the_point_comes_before_none(monkeypatch):
    """1242 places of run2 and before: done 898 of 1040 clear, 26 of 68 clear only above the point, 2 of 130 with no way out."""
    answers(monkeypatch, {"a": 0, "b": 1, "c": 0})
    assert order() == ["b", "a", "c"]


def test_the_list_is_that_of_the_room_the_simulator_opened(monkeypatch):
    """12-24: the ester's reaction vials go to other verb numbers in a room variant (HOST2_ROOM_INVENTORY): the list without it told the place of another step."""
    from rua.rl_lab import fleet

    seen = []
    monkeypatch.setattr(fleet, "verbs_file", lambda task, env=None: seen.append((env or {}).get("HOST2_ROOM_INVENTORY")) or "f")
    monkeypatch.setattr(NP, "_verbs", lambda f: tuple(V))
    monkeypatch.setenv("HOST2_ROOM_INVENTORY", f"{fleet.TASK}=tools")
    assert NP.verbs_of(fleet.TASK) == tuple(V) and seen == [f"{fleet.TASK}=tools"]


def test_the_port_knows_where_a_thing_goes_behind_this_step(monkeypatch):
    from rua.host2.labtask.host_side import LabTaskRoutes as LT

    monkeypatch.setattr(NP, "verbs_of", lambda task: tuple(V))
    p = NS()
    me, lt = NS(port=lambda: p), {"task": "t"}
    ask = lambda *a, **k: LT._next_places(me, lt, *a, **k)      # noqa: E731
    pick = {"k": 1, "verb_class": "pick", "item": "v"}
    assert ask([pick]) is None and not vars(p)                                           # both off: nothing is written anywhere
    monkeypatch.setenv(NP.GRIP, "1")
    assert ask([pick]) is None and p.next_for("v")["place"] == "pan:x"                   # the helper's half alone says nothing to the model
    monkeypatch.setenv(NP.FACT, "1")
    assert ask([pick])["place"] == "pan:x" and p.next_for("v")["k"] == 4                 # behind the pick itself, not from it on (there the pick stands first: none)
    ask([{"k": 4, "verb_class": "place", "item": "v"}], before=True)
    assert p.next_for("v")["k"] == 4                                                     # the place now opened is the next one of what the hand holds
    ask([pick, {"k": 5, "verb_class": "pick", "item": "v"}])
    assert p.next_for("v")["place"] == "P:2"                                             # behind all the helper does
    assert ask([dict(pick, k=2)]) is None and p.next_for("v") is None                    # the number of another list: nothing


def test_the_part_a_step_works():
    P = NP.part_of
    assert P({"gesture": {"part": None, "key": "key_door_left"}}) == "door_left" and P({"gesture": {"part": "door", "joint": "door_joint"}}) == "door"
    assert P({"item": "joint_sample_lid"}) == "sample_lid" and P({"item": "key_standby"}) == "standby"


def test_what_the_steps_before_do_to_the_doors():
    key, door = (lambda n: {"verb_class": "press", "instrument": "b", "gesture": {"key": n}}), (lambda x: {"verb_class": "door", "instrument": "b", "gesture": {"part": "door", "joint": "door_joint"}, "target": x})
    assert NP.opened_by("b", [key("key_door_left"), key("key_door_right"), key("key_door_left")]) == {"door_right": None}
    assert NP.opened_by("b", [door(1.57), door(0.0)]) == {"door": 0.0} and NP.opened_by("c", [door(1.57)]) == {}


def test_a_door_is_put_where_its_step_leaves_it(monkeypatch):
    """12-24: with the balance's doors left out a hold was called clear that met the open door beside the pan."""
    import sys

    from rua.skills import _facts as F
    from rua.skills.door import riders

    monkeypatch.setitem(sys.modules, "matterix_tasks", NS())
    monkeypatch.setitem(sys.modules, "matterix_tasks.chemlab_embodied", NS(gestures=NS(joint_info=lambda i, j: {"child": j.replace("joint_", "")})))
    monkeypatch.setattr(riders, "below", lambda i, j: set())
    geo = {"joint_lid": dict(type="revolute", v=0.0, lo=0.0, hi=math.pi / 2, axis=[0, 0, 1.0], point=[1.0, 0, 0]), "joint_slide": dict(type="prismatic", v=0.15, lo=0.0, hi=0.15, axis=[1.0, 0, 0], point=[0, 0, 0])}
    monkeypatch.setattr(F, "part_geometry", lambda sess, i, j: geo[j])
    sess = NS(inner=NS(env=NS(scene={"b": NS(joint_names=["joint_lid", "joint_slide", "joint_foot"])})))
    out, names = NP.doors_moved(sess, "b", {"lid": None, "slide": None, "standby": None}, np.array([10.0, 0, 0]))
    R, p, by = out["lid"]
    assert names == ["lid", "slide"] and np.allclose(R @ (np.array([12.0, 0, 0]) - p) + p + by, [11.0, 1.0, 0])      # turned open about its hinge
    assert np.allclose(out["slide"][2], [-0.15, 0, 0])                                                                 # it is open now: the key shuts it


def test_a_syringe_lies_in_its_port_and_the_sentence_says_so(monkeypatch):
    from rua.host2.labtask import scene_port as SP
    from rua.skills import _facts as F
    from rua.skills.place import facts as PF

    monkeypatch.setenv(NP.FACT, "1")
    monkeypatch.setattr(SP, "get", lambda: NS(_inner=lambda: NS(scene=NS(target=lambda loc, item: loc["at"])), _location=lambda inner, p: {"at": p}))
    monkeypatch.setattr(PF, "lies_at", lambda t: t == "port:C")
    line = lambda p: F.next_line(NS(step={"station": "s"}), {"plan": {"next_place": {"place": p, "station": "s"}}}, "v")      # noqa: E731
    assert line("port:C") == "In this task v is set down next at port:C, where it lies (not upright), at this station." and line("pan") == "In this task v is set down next at pan, upright, at this station."


def test_the_words_name_the_largest_turn_that_was_asked(monkeypatch):
    a, nx = {"fits": 0, "why": "x"}, {"place": "pan:x"}
    monkeypatch.setenv("HOST2_PLACE_HAND_AT", "0")
    assert "by up to 90 deg" in NP.said(a, "left", nx)
    monkeypatch.setenv("HOST2_PLACE_HAND_AT", "1")
    assert "by up to 180 deg" in NP.said(a, "left", nx)


def test_the_helpers_answers_are_remembered_in_this_simulator(monkeypatch):
    asked = answers(monkeypatch, {"a": 0, "b": 2, "c": 0})
    nx = {"k": 4, "place": "pan:x", "station": "pan"}
    rec, again = [], []
    first = [g["id"] for g in NP.in_order(None, "v", nx, G, rec, "t")]
    n = len(asked)
    assert n and [g["id"] for g in NP.in_order(None, "v", dict(nx, k=9), G, again, "t")] == first and len(asked) == n and again == rec      # the same step of the next episode
    list(NP.in_order(None, "v", dict(nx, place="pan:y"), G, [], "t"))
    assert len(asked) == 2 * n                                                              # another place: asked


def test_the_held_thing_is_asked_once_a_hold_and_in_the_quick_form(monkeypatch):
    """12-24, try5's 8 rooms: asked whole after each reply it took 553 of the picks' 903 s."""
    from rua.host2.labtask import scene_port as SP
    from rua.skills import _facts as F
    from rua.skills import _now as NW

    monkeypatch.setenv(NP.FACT, "1")
    base, asked = [0.0, 0.0, 0.0], []
    monkeypatch.setattr(SP, "get", lambda: None)
    monkeypatch.setattr(F, "item", lambda sess, cid: {"base": tuple(base)})
    monkeypatch.setattr(F, "at", lambda sess, p: p)
    monkeypatch.setattr(NP, "ask", lambda *a, **k: asked.append(k) or {"fits": 0, "why": "x"})
    sess = NS(ctx={"plan": {"next_place": {"place": "pan:x"}}}, bs=NS(hand_pose=lambda h: (np.zeros(3), np.eye(3))), reward_mem={}, step={"task": "t"})
    say = lambda hand="left": (d := {"hand": hand}, NW._next(sess, d, "v"))[0].get("next")      # noqa: E731
    first = say()
    base[0] = 0.006
    assert "would not stand clear: x" in first and say() == first and len(asked) == 1 and asked[0]["fast"]      # moved 6 mm in the hand: the same hold
    base[0] = 0.030
    assert say() and say("right") and len(asked) == 3
    base[0] = 0.060
    assert say("right") is None and say("right") is None and len(asked) == 3                 # then nothing is said of a hold nobody asked for


def test_the_quick_form_checks_the_way_only_for_turns_that_stand_clear(monkeypatch):
    from rua.skills import _clear_turn as CT
    from rua.skills import _facts as F

    seen, found = [], {}
    monkeypatch.setattr(F, "clear_turn", lambda sess, d, h, g, turns=None: seen.append(turns) or (None, ("the wrist would be 9 mm inside x", [])))
    monkeypatch.setattr(CT, "beside", lambda inner, bs, ad, n, h, g, offs, turns: seen.append((offs, turns, ad.stands_clear, [ad.would()["why"] for _ in range(4)])) or found.get("at"))
    monkeypatch.setattr(F, "beside_there", lambda sess, d, h, g, side: seen.append((side, sess.ad.would()["why"])) or found.get("aside"))
    for k in ("HOST2_PLACE_TURN_FINE", "HOST2_PLACE_HAND_AT"):
        monkeypatch.setenv(k, "1")
    ask = lambda: NP.quick(NS(inner=None, bs=None, ad=NS(would=lambda: {"free": False, "why": "in_the_way"}, stands_clear="its own")), {"n": "v"}, "left", [0, 0, 0], lambda: 0.02)      # noqa: E731
    found["at"] = {"free": True, "turn": -75}
    assert ask() == (-75, None, None) and seen[0] == (0,) and seen[1][0] == [(0.0, 0.0)] and {-75, 180, 30} <= set(seen[1][1]) and 0 not in seen[1][1]
    assert seen[1][2:] == ("its own", ["in_the_way"] * NP.WAYS + ["not asked"] * (4 - NP.WAYS))
    found.update(at={"free": False, "turn": 60}, aside={"free": True, "turn": 30, "off": (0.01, 0.0)})
    assert ask() == (None, ("the wrist would be 9 mm inside x", [60]), found["aside"]) and seen[-1] == (0.02, "in_the_way")      # beside it counted anew
    found.clear()
    assert ask() == (None, ("the wrist would be 9 mm inside x", []), None)


def test_a_step_of_another_list_goes_to_the_stand_ins_file_and_in_a_room_to_the_screen(monkeypatch, tmp_path, capsys):
    """The stand-in run printed one line for each of 249 steps; now one line in all, and every one of them in its file."""
    from rua.host2.labtask import scene_port as SP
    from rua.host2.labtask import standin_host as SH
    from rua.host2.labtask.host_side import LabTaskRoutes as LT

    monkeypatch.setattr(NP, "verbs_of", lambda task: tuple(V))
    monkeypatch.setenv(NP.GRIP, "1")
    ask = lambda port, k: LT._next_places(NS(port=lambda: port), {"task": "t"}, [{"k": k, "verb_class": "pick", "item": "v"}])      # noqa: E731
    line = "[rua] next place: step %d of t (pick v) is not that of the list: nothing is said\n"
    room = NS()                                                       # a room's port knows of no file
    ask(room, 1), ask(room, 2)
    assert capsys.readouterr().out == line % 2 and room.next_k is None
    (tmp_path / "next_places.log").write_text("of the run before\n")
    port = SP.StandInPort()
    host = SH.StandInHost(port, str(tmp_path))
    ask(port, 1), host.others_said()
    assert capsys.readouterr().out == "" and port.next_k == 1         # the list's own step: nothing to say
    ask(port, 2), ask(port, 3)
    assert capsys.readouterr().out == "" and port.next_k is None
    assert (tmp_path / "next_places.log").read_text() == line % 2 + line % 3
    host.others_said()
    out = capsys.readouterr().out
    assert out.count("\n") == 1 and "next places: 2 steps" in out and str(tmp_path / "next_places.log") in out
