"""(HOST2_START_DOORS, rua/host2/labtask/told.py left_to_the_hand): a room that starts in the middle has the balance's doors as the steps before left them.
No simulator: the tasks' own lists of verbs, walked command by command as the driver queues them before a start."""
import json
import re
from pathlib import Path

import pytest

from rua.host2.labtask import assist as AS
from rua.host2.labtask import told as TD

ROOMS = Path(AS.__file__).resolve().parents[1] / "checks" / "room"
SIDES = {"key_door_left": "door_left_joint", "key_door_right": "door_right_joint"}
UNIT = "mt_xpr204e"


def walk(name, k):
    """The start before the list's k-th verb: (specs, own, the doors in the scene's world, the doors as they should stand).  A key turns its door round; the instrument's own call comes after
    the command's keys and takes the world there."""
    specs, own, world, true = [], TD.Own(), dict.fromkeys(SIDES.values(), 0), dict.fromkeys(SIDES.values(), 0)
    for c in json.loads((ROOMS / name).read_text())["commands"]:
        for v in c.get("verbs") or []:
            if len(specs) == k - 1:
                return specs, own, world, true
            specs.append(v)
            j = SIDES.get(v.get("item")) if v["verb_class"] == "press" else None
            if j:
                true[j] = 1 - true[j]
        own.after = len(specs)
        for j in SIDES.values():
            if world[j] != true[j]:
                world[j] = true[j]
                own.add((UNIT, j))
    return specs, own, world, true


def left(specs, own, world):
    n = AS.net(TD.left_to_the_hand(specs, own) if own else specs)["doors"]
    p = {j: ((n.get((UNIT, j)) or {}).get("gesture") or {}).get("presses", 0) for j in SIDES.values()}
    return {j: world[j] if p[j] % 2 == 0 else 1 - world[j] for j in p}


@pytest.mark.parametrize("name", ["lab1_acetanilide_hood_bench_verbs.json", "lab1_acetanilide_verbs.json"])
def test_every_start_has_the_doors_as_the_steps_before_left_them(monkeypatch, name):
    n = sum(len(c.get("verbs") or []) for c in json.loads((ROOMS / name).read_text())["commands"])
    wrong = {}
    for on in ("0", "1"):
        monkeypatch.setenv("HOST2_START_DOORS", on)
        wrong[on] = sum(1 for k in range(2, n + 1) for s, o, w, t in [walk(name, k)] if left(s, o, w) != t)
    assert wrong["1"] == 0 and wrong["0"] > 0.5 * n, wrong


def test_a_start_in_the_middle_of_a_command_keeps_the_keys_already_pressed(monkeypatch):
    monkeypatch.setenv("HOST2_START_DOORS", "1")
    key = lambda s: {"verb_class": "press", "instrument": UNIT, "station": UNIT, "item": f"key_door_{s}", "gesture": {"kind": "press", "key": f"key_door_{s}"}}      # noqa: E731
    specs, own = [key("left"), key("right"), key("left")], TD.Own()
    own.after = 2
    own.add((UNIT, "door_left_joint")), own.add((UNIT, "door_right_joint"))
    out = TD.left_to_the_hand(specs, own)
    d = AS.net(out)["doors"]
    assert list(d) == [(UNIT, "door_left_joint")] and d[(UNIT, "door_left_joint")]["gesture"]["presses"] == 1      # the third key's call has not been made yet
    assert [s["station"] for s in out] == [UNIT] * 3 and all(s["verb_class"] == "press" for s in out)


def test_off_and_an_older_driver_are_as_before(monkeypatch):
    specs, own, _w, _t = walk("lab1_acetanilide_hood_bench_verbs.json", 330)
    monkeypatch.setenv("HOST2_START_DOORS", "0")
    assert TD.left_to_the_hand(specs, own) == specs
    monkeypatch.setenv("HOST2_START_DOORS", "1")
    old = TD.Own()                                      # a driver that does not say after how many verbs a call came
    old.add((UNIT, "door_left_joint"))
    assert old == {(UNIT, "door_left_joint")} and TD.left_to_the_hand(specs, old) == specs
    assert TD.left_to_the_hand(specs, set(own)) == specs


def test_the_driver_says_after_how_many_verbs_a_call_came():
    src = Path(AS.__file__).with_name("executor.py").read_text()
    assert re.search(r'self\.ahead\["mirror"\]\.append\(\{[^}]*"after": len\(self\.ahead\["specs"\]\)', src)
    assert "own.after = m.get(\"after\")" in Path(AS.__file__).read_text()
