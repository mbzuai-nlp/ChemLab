"""HOST2_SEAT_REACH (rua/skills/_seat_reach.py): the [target] line of a held thing near an instrument's seat says from how near that seat takes hold of it.  No simulator."""
import math
import sys
import types
from types import SimpleNamespace as NS

import pytest

from rua.host2 import cell_fit as CF, scene as SC
from rua.skills import _facts as F, _now
from rua.skills.place import facts as PF, judge as J, reward as PR

from .test_target_line_1222 import JAR, World, thing

ENV, GC = "HOST2_SEAT_REACH", {"instrument": "agilent_gc8890b", "slot": "vial"}
REST = [1.6, 0.1, 0.9]
NEAR = dict(p=(1.6023, 0.1, 0.913), held="right")                       # run4, slot 11 round 25 k 120: 2.3 mm beside, 13 mm over: let go, it fell over


class Seat:
    """the build's own seat (SlotAttach) with one slot at the place, as place/facts.py seat_of asks it"""
    slot_names = ["vial"]
    _holds = [True]

    def __init__(self, across=0.005, along=0.010, deg=10.0, off=(0.0, 0.0, 0.0), names=(JAR,)):
        self.object_names, self.cfg, self._seat_tol = list(names), NS(objects={JAR: {}}), [(across, along, math.cos(math.radians(deg)))]
        self.p = [a + b for a, b in zip(REST, off)]

    def slot_pose_w(self, k):
        return [self.p], [[0.0, 0.0, 0.0, 1.0]]

    def _anchor_offset(self, k, spec):
        return 0.0


@pytest.fixture()
def lab(monkeypatch):
    monkeypatch.setenv("HOST2_TRUE_WORDS", "1")
    monkeypatch.setenv("HOST2_LIMIT_WORDS", "1")
    for k in ("HOST2_TRUE_SEATS", "HOST2_XRD_STAGE", "HOST2_PLACE_HAND_AT", "HOST2_AUTOSORB_PORT_FIT", "HOST2_AUTOSORB_PORT_TRUE", "HOST2_AUTOSORB_COLLAR"):
        monkeypatch.setenv(k, "0")
    monkeypatch.setenv(ENV, "1")
    monkeypatch.setattr(PF, "place_tolerance", lambda *a, **k: 0.040)

    def make(seats, to=GC, rot=None, **k):
        w = World(monkeypatch, "place", item=dict(thing(k.pop("p", NEAR["p"]), held=k.pop("held", "right")), spec={}, h=0.03, **k), plan={"to": to})
        w.sess.ctx["plan"] = {"to": to}
        t = NS(kind="slot", key=":".join(to.values()), rest_w=list(REST), item_rot_w=rot, grasp=None, world_loc=to)
        w.sess.inner.scene.target = lambda a, cid: t
        w.sess.inner.env.scene = type("S", (dict,), {"env_origins": [[0.0, 0.0, 0.0]]})()
        monkeypatch.setattr(SC, "semantics_of", lambda env, name: list(seats) if name == "SlotAttach" else [])
        return w
    return make


def line(w, side=0.0023, up=0.013):
    return w.line({}, across_m=side, above_m=up)


WORDS = "; once the hand lets go the instrument takes hold of it from at most 5 mm sideways, 10 mm in height and 10 deg of that place"


def test_the_line_says_from_how_near_the_seat_takes_hold(lab, monkeypatch):
    s = line(lab([Seat()]))
    assert "that is 2.3 mm sideways (asked: at most 40) and 13 mm (asked: at most 25) above its place agilent_gc8890b:vial" in s and WORDS in s, s
    monkeypatch.setenv(ENV, "0")                                        # default: word for word the line as before
    assert line(lab([Seat()])) == s.replace(WORDS, "")
    monkeypatch.delenv(ENV)
    assert line(lab([Seat()])) == s.replace(WORDS, "")


def test_the_numbers_are_the_seats_own(lab):
    assert "from at most 3 mm sideways, 21 mm in height and 7 deg of that place" in line(lab([Seat(0.003, 0.021, 7.0)]))
    assert "10 mm in height and 10 deg of [0.612, 0.100, 0.900]" in line(lab([Seat(off=(0.012, 0.0, 0.0))]))        # a seat whose own point lies beside the place's: that point


def test_nothing_twice_and_nothing_where_no_seat_holds(lab, monkeypatch):
    assert "takes hold" not in line(lab([]))                            # a pad, a rack
    assert "takes hold" not in line(lab([Seat(names=("another",))]))    # a seat for other things
    assert "takes hold" not in line(lab([Seat()], held=None))           # in no hand any more
    assert "takes hold" not in line(lab([Seat()]), side=0.36, up=-0.32)   # far away the facts' line alone says it
    assert "takes hold" not in line(lab([Seat()], rot=[math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]))                    # a slot that lies: it has no "in height"
    monkeypatch.setenv("HOST2_TRUE_SEATS", "1")                         # the judge's numbers are the seat's: once is enough
    s = line(lab([Seat()]))
    assert "2.3 mm sideways (asked: at most 5) and 13 mm (asked: at most 10) above" in s and "takes hold" not in s, s


def test_a_fault_leaves_the_line(lab, monkeypatch):
    monkeypatch.setattr(PF, "seat_of", lambda *a: 1 / 0)
    assert "13 mm (asked: at most 25) above" in line(lab([]))


def test_the_analysers_port_takes_it_by_its_top(lab, monkeypatch):
    s0 = {"slot": "tube_1", "point": (1.6, 0.1, 1.205), "up": (0.0, 0.0, 1.0), "occupant": None, "across_m": 0.005, "down_m": 0.008, "up_m": 0.012, "tilt_deg": 10.0}
    monkeypatch.setattr(CF, "seat_now", lambda n, inner=None: {"seats": [dict(s0, point=(9.0, 9.0, 9.0)), s0], "still_s": 0.2})
    monkeypatch.setattr(_now, "upright_at", lambda *a: None)
    to = {"instrument": CF.IID, "slot": "tube_1"}

    def said():
        w = lab([Seat()], to=to, p=(1.607, 0.1, 0.89))
        w.item.update(top=[1.607, 0.1, 1.195], h=0.305)
        return line(w, side=0.007, up=-0.010)
    assert ("; the port takes hold of it by its top alone, once no hand holds it: at most 5 mm beside the port's axis, 8 mm under or 12 mm over [0.600, 0.100, 1.205], tilted less than 10 deg; "
            "its top is 7 mm beside and 10 mm under that now") in said()
    monkeypatch.setattr(CF, "on", lambda: True)                         # HOST2_AUTOSORB_PORT_FIT: taken in the hand too
    assert "by its top alone: at most 5 mm" in said()


def test_judge_and_reward_do_not_read_it():
    for m in (J, PR):
        assert "reach" not in open(m.__file__).read().split() and "seat_reach" not in open(m.__file__).read().lower()


# ---------------------------------------------------------------------------------- HOST2_TRUE_SEATS=1: the words "at <seat>" by the judge's numbers
@pytest.fixture()
def let_go(lab, monkeypatch):
    from rua.skills import _reward as RW

    def make(dx, dz=0.0, seats=None, to=GC, where=None):
        w = lab([Seat()] if seats is None else seats, to=to, p=(1.6 + dx, 0.1, 0.9 + dz), held=None)
        w.item["where"] = where or (to, ":".join(to.values()), {"tilt_deg": 0.0})
        monkeypatch.setattr(RW, "base_point", lambda inner, n: [1.6 + dx, 0.1, 0.9 + dz])
        return line(w, side=abs(dx), up=dz)
    return make


def test_beside_its_seat_is_not_told_as_at_it(let_go, monkeypatch):
    off = let_go(0.034, -0.001)
    assert "stands upright at agilent_gc8890b:vial" in off                                # the lab's location rule: 40 mm; so it stays without the seats' own numbers
    monkeypatch.setenv("HOST2_TRUE_SEATS", "1")
    s = let_go(0.034, -0.001)
    assert "stands upright beside agilent_gc8890b:vial (34 mm from its centre)" in s and " at agilent" not in s, s
    assert "stands upright 13 mm above agilent_gc8890b:vial" in let_go(0.001, 0.013)      # on the rim
    assert "beside agilent_gc8890b:vial (5.4 mm from its centre)" in let_go(0.0054)
    assert "stands upright at agilent_gc8890b:vial" in let_go(0.0049, 0.0099)             # in it, by the judge's numbers
    assert "stands upright at agilent_gc8890b:vial" in let_go(0.034, seats=[])            # no seat that holds: the lab's rule judges, and names
    far = (GC, "agilent_gc8890b:vial", {"nearest": True, "off_centre_mm": 105.0})         # off by the lab's own rule: its words
    assert _now._at(None, JAR, far) == F.at_place(far) == "beside agilent_gc8890b:vial (105 mm from its centre)"
