""""cap_rules" in a room's file: the three rules for loose caps counted in lab 5's reactor room only hold in that room with their settings at 0, and in no other."""
import json

import pytest

from rua.host2.labtask import cap_box as CB, cap_spot as CS
from rua.host2.room import carrier as C, port as RP

RULES = [("from_stand", "HOST2_CAP_FROM_STAND", CS.from_stand), ("hand_box", "HOST2_CAP_HAND_BOX", CB.on), ("apart", "HOST2_CAPS_APART", CS.caps_apart)]
PARR = "l6_lab5_parr_hydrogenation.reactor.json"


@pytest.mark.parametrize("name,env,on", RULES)
@pytest.mark.parametrize("setting", [None, "", "0"])
def test_the_room_that_names_a_rule_has_it_and_only_that_one(monkeypatch, name, env, on, setting):
    for _, e, _f in RULES:
        monkeypatch.delenv(e, raising=False) if setting is None else monkeypatch.setenv(e, setting)
    for room in (None, {}, {"cap_rules": None}, {"cap_rules": []}):
        monkeypatch.setitem(C.STATE, "inv", room)
        assert not any(f() for *_x, f in RULES)
    monkeypatch.setitem(C.STATE, "inv", {"cap_rules": [name]})
    assert on() and [f() for *_x, f in RULES].count(True) == 1
    monkeypatch.setitem(C.STATE, "inv", None)                                     # the next room without the field: off again
    assert not on()


@pytest.mark.parametrize("name,env,on", RULES)
def test_a_setting_at_1_is_every_room_as_before(monkeypatch, name, env, on):
    monkeypatch.setitem(C.STATE, "inv", None)
    monkeypatch.setenv(env, "1")
    assert on()


def test_only_the_reactor_room_names_them():
    said = {f.name: json.loads(f.read_text()).get("cap_rules") for f in sorted(RP.INVENTORIES.glob("*.json"))}
    assert said.pop(PARR) == [r[0] for r in RULES] and len(said) > 9 and not any(said.values())


def test_the_field_lives_from_the_rooms_opening_to_its_end(monkeypatch):
    for _, e, _f in RULES:
        monkeypatch.setenv(e, "0")
    monkeypatch.setitem(C.STATE, "inv", None)
    monkeypatch.setenv(C.USES, "[]")
    room = json.loads((RP.INVENTORIES / PARR).read_text())
    C.begin({k: v for k, v in room.items() if k != "cylinders"})                  # the cylinders need the simulator
    try:
        assert all(f() for *_x, f in RULES)
    finally:
        C.end()
    assert not any(f() for *_x, f in RULES)
