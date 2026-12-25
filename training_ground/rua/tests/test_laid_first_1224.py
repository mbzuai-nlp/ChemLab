"""A thing laid in a part that is turned later in the same stretch is laid while the part stands as it stood then (HOST2_LAID_FIRST)."""
import math
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from rua.host2.labtask import assist as AS
from rua.host2.labtask import laid_first as LF
from rua.host2.labtask import part_riders as PRI

U = "ignite"


def block(rad):
    return {"verb_class": "door", "instrument": U, "station": U, "gesture": {"joint": "block", "target": rad}}


def lid(rad):
    return {"verb_class": "door", "instrument": U, "station": U, "gesture": {"joint": "lid", "target": rad}}


def place(item, at):
    return {"verb_class": "place", "item": item, "target": at, "station": U}


def pick(item):
    return {"verb_class": "pick", "item": item, "station": U}


CARRIES = lambda where, unit, joint: str(where).startswith(U + ":") and unit == U and joint == "block"      # noqa: E731
CART, SYR, TUBE = place("cartridge", f"{U}:slot"), place("syringe", f"{U}:port"), place("tube", f"{U}:tube")
TASK = [block(0.0), CART, block(1.35), {"verb_class": "uncap", "item": "syringe"}, SYR, block(0.0), TUBE, block(1.35)]


def brief(specs):
    return [(i, [s["gesture"]["target"] for s in p.values()], c) for i, _w, p, c in LF.plan(specs, CARRIES)]


def test_what_is_laid_first_and_how_the_part_stood():
    assert brief(TASK[:2]) == []                                                     # nothing turned since
    assert brief(TASK[:3]) == [("cartridge", [0.0], None)]
    assert brief(TASK[:5]) == [("cartridge", [0.0], None)]                           # the syringe came after the block's last turn: as before
    assert brief(TASK[:6]) == [("cartridge", [0.0], None), ("syringe", [1.35], "off")]    # the cartridge lay there first: in the task's order
    assert brief(TASK) == [("cartridge", [0.0], None), ("syringe", [1.35], "off"), ("tube", [0.0], None)]


def test_what_is_left_as_it_was():
    assert brief([block(0.0), CART, lid(1.75)]) == []                                 # a lid beside it does not carry it
    assert brief([CART, block(0.0)]) == []                                            # no step had set the part before: it is not known how it stood
    assert brief([block(0.0), CART, block(1.35), block(0.0)]) == []                   # back where it was
    assert brief([block(0.0), CART, block(1.35), pick("cartridge"), place("cartridge", "bench:P1")]) == []
    assert brief([block(0.0), place("cup", "pan:1"), block(1.35)]) == []


I3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def room(monkeypatch, sticks=True):
    seen, held = [], {}
    inner = NS(scene=NS(containers={"cartridge": "c_1", "syringe": "s_1", "tube": "t_1"}), hold=lambda s: seen.append(("hold", s)))
    monkeypatch.setattr(LF, "_carries", lambda _p: CARRIES)
    monkeypatch.setattr(AS, "set_door", lambda _p, s: (seen.append(("part", s["gesture"]["target"])), {"ok": True, "unit": U, "joints": {"block": s["gesture"]["target"]}})[1])
    monkeypatch.setattr(AS, "set_caps", lambda _p, c: (seen.append(("cap", *c.items())), {k: {"ok": True} for k in c})[1])

    def items(_p, it, settle_s=None):
        seen.append(("laid", *it))
        held.update({inner.scene.containers[c]: 1 for c in it} if sticks else {})
        return {c: {"ok": True, "to": t, "_loc": {}} for c, t in it.items()}
    monkeypatch.setattr(AS, "set_items", items)
    monkeypatch.setattr(PRI, "_fixed", lambda _i: held)
    monkeypatch.setattr(LF, "in_part", lambda _p, item, _w: ((0.0, 0.0, 0.0), I3))
    monkeypatch.setattr(PRI, "joined", lambda _i: dict(held))
    monkeypatch.setattr(PRI, "go_along", lambda _p, _d, was: seen.append(("along", *sorted(was))))
    return NS(_inner=lambda: inner), seen


def test_in_the_order_of_the_task_and_what_lies_there_goes_along(monkeypatch):
    port, seen = room(monkeypatch)
    out = LF.lay(port, TASK)
    assert seen == [("part", 0.0), ("along",), ("laid", "cartridge"),
                    ("part", 1.35), ("along", "c_1"), ("cap", ("syringe", "on")), ("laid", "syringe"), ("cap", ("syringe", "off")),
                    ("part", 0.0), ("along", "c_1", "s_1"), ("laid", "tube")]
    assert list(out) == ["cartridge", "syringe", "tube"] and out["tube"]["to"] == f"{U}:tube" and out["tube"]["laid_first"]["held_after_s"] == 0.0


def test_a_thing_that_nothing_holds_is_said(monkeypatch):
    port, seen = room(monkeypatch, sticks=False)
    out = LF.lay(port, TASK[:3])
    assert out["cartridge"]["ok"] is False and out["cartridge"]["why_not"] == "nothing holds it in the part"      # the start did not come about
    assert out["cartridge"]["laid_first"]["held_after_s"] is None and sum(s[1] for s in seen if s[0] == "hold") == pytest.approx(LF.WAIT_S, abs=0.11)


def test_a_thing_without_a_body_in_the_room_is_no_fault(monkeypatch):
    port, seen = room(monkeypatch)
    port._inner().scene.containers.clear()
    monkeypatch.setattr(AS, "set_items", lambda _p, it, settle_s=None: {c: {"ok": True, "text_only": "no body"} for c in it})
    assert LF.lay(port, TASK[:3])["cartridge"]["ok"] is True and ("hold", 0.1) not in seen


def test_at_the_end_it_lies_in_its_part_as_it_was_laid(monkeypatch):
    c, d = math.cos(math.radians(77)), math.sin(math.radians(77))
    turned = ((c, -d, 0.0), (d, c, 0.0), (0.0, 0.0, 1.0))
    assert LF.off_by(((0, 0, 0), I3), ((0.003, 0.004, 0), turned)) == (5.0, 77.0)
    for now, ok in ((((0.001, 0, 0), I3), True), (((0.072, 0, 0), I3), False), (((0, 0, 0), turned), False), (None, False)):
        r = {"ok": True, "to": f"{U}:slot", "laid_first": {"place": f"{U}:slot", "_in_part": ((0, 0, 0), I3)}}
        monkeypatch.setattr(LF, "in_part", lambda *_a, now=now: now)
        LF.still_there(None, "cartridge", r)
        assert r["ok"] is ok and "_in_part" not in r["laid_first"] and r["where"] == f"{U}:slot"


def test_the_switch(monkeypatch):
    monkeypatch.delenv(LF.ENV, raising=False)
    assert not LF.on()
    monkeypatch.setenv(LF.ENV, "1")
    assert LF.on()
    root = Path(AS.__file__).parents[2]
    assert "HOST2_LAID_FIRST=${HOST2_LAID_FIRST:-" in (root / "rl_lab" / "host_up.sh").read_text()
    s = (Path(AS.__file__)).read_text()
    a, b, c = s.index("LFI.lay(port, specs) if first and LFI.on()"), s.index("on_links = PRI.joined(inner) if ride"), s.index("doors = {k: set_door(port, s) for k, s in N[\"doors\"].items()} if first")
    assert s.index("PRI.step_back(port, out[\"station\"], snap)") < a < b < c          # the body is away, then these things, then the parts with all that sits on them
