"""HOST2_AUTOSORB_PORT_FIT: the gas sorption analyser's port takes a cell that stands still in its seat while the hand still holds it; the hand that brought it home does not
take it off again, a later grip does.  The build's seat test and numbers are used as they are (a stub here)."""
import types

import pytest

from rua.host2 import cell_fit as CF

CELL, PORT = "autosorb_tube_1", {"iid": CF.IID, "hang": True, "occupant": None, "slot": {"name": "analysis0"}}
OTHER = {"iid": "ika_rv10", "hang": True, "occupant": None, "slot": {"name": "flask"}}


class Follow:
    """the build's holder, as far as the fit asks it"""

    def __init__(self, slots=None):
        self.slots = [dict(s) for s in (slots or [PORT, OTHER])]
        self.joints, self._was_held = {}, {CELL}
        self.scene = types.SimpleNamespace(assets={CELL: "instrument_part.autosorb_tube_1", "vial_1": "labware.vial_2ml"})
        self.env = types.SimpleNamespace(physics_dt=1.0 / 120.0)
        self.hand, self.seated = True, {}                    # a hand holds the cell; {slot index: is the cell in that seat}
        self.speed = 0.0                                     # the cell's speed against the port, m/s
        self.at, self.step = [0.0, 0.0, 1.34], 0.0           # where the cell is, and how far it moves between two looks (m)

    def _held(self, name):
        return self.hand

    def _seat(self, s, name, handover=False):
        return bool(self.seated.get(self.slots.index(s))), {"rel_v": self.speed}


@pytest.fixture()
def F(monkeypatch):
    monkeypatch.setenv(CF.ENV, "1")
    monkeypatch.setenv("HOST2_AUTOSORB_COLLAR", "0")
    C = type("C", (Follow,), {})
    assert CF.wrap(C) and not CF.wrap(C)                     # once
    monkeypatch.setattr(CF, "_pos", lambda f, n: tuple(f.at))
    return C()


def looks(f, n):
    out = []
    for _ in range(n):
        f.at = [f.at[0] + f.step, f.at[1], f.at[2]]
        out.append(f._held(CELL))
    return out


def test_off_the_builds_answer_stands(monkeypatch, F):
    for v in ("0", None):
        monkeypatch.delenv(CF.ENV, raising=False) if v is None else monkeypatch.setenv(CF.ENV, v)
        F.seated = {0: True}
        assert looks(F, 60) == [True] * 60 and "_cell_fit" not in F.__dict__


def test_not_with_the_collars_as_joints(monkeypatch, F):
    monkeypatch.setenv("HOST2_AUTOSORB_COLLAR", "2")
    assert not CF.on()
    F.seated = {0: True}
    assert looks(F, 60) == [True] * 60


def test_a_cell_standing_still_in_the_seat_is_the_ports(F):
    assert CF.looks(F) == 24                                 # 0.2 s of looks at 120 a second
    assert looks(F, 30) == [True] * 30                       # in the hand, nowhere near a port
    F.seated = {0: True}
    assert looks(F, 23) == [True] * 23                       # not yet 0.2 s
    F.seated = {}
    assert looks(F, 5) == [True] * 5                         # it moved on: the count begins anew
    F.seated = {0: True}
    got = looks(F, 24)
    assert got == [True] * 23 + [False] and CELL not in F._was_held            # the port's: the build then makes its joint where the cell is, no pose written
    F.joints[CELL] = {"slot": 0, "on": True}
    F.slots[0]["occupant"] = CELL
    assert looks(F, 200) == [False] * 200                    # the hand that brought it home does not take it off, however long it stays closed
    F.hand = False
    assert looks(F, 1) == [False] and F._cell_fit["home"] == {CELL}            # one empty look of closed fingers is not a let-go
    F.hand = True
    assert looks(F, 50) == [False] * 50                      # still the hand that brought it home
    F.hand = False
    assert looks(F, 24) == [False] * 24 and F._cell_fit["home"] == set()       # empty for 0.2 s: it has let go, the cell hangs, as before


def test_a_later_grip_takes_it_out_and_the_port_does_not_take_it_back(F):
    F.hand, F.joints[CELL], F.seated = False, {"slot": 0, "on": True}, {0: True}
    F.slots[0]["occupant"] = CELL
    assert looks(F, 30) == [False] * 30
    F.hand = True
    assert F._held(CELL) is True                             # the pick: the joint goes off, as before
    F.joints[CELL]["on"] = False
    F.slots[0]["occupant"] = None
    assert looks(F, 100) == [True] * 100                     # still in the seat, in the gripping hand: not taken back
    F.seated = {}
    assert looks(F, 10) == [True] * 10                       # carried away
    F.seated = {0: True}
    assert looks(F, 24) == [True] * 23 + [False]             # pushed home again: the port takes it


def test_only_the_analysers_cells_at_its_own_free_ports(F):
    F.seated = {0: True, 1: True}
    assert [F._held("vial_1") for _ in range(40)] == [True] * 40               # another thing: the build's rule
    F.seated = {1: True}
    assert looks(F, 40) == [True] * 40                       # another instrument's hanging seat
    F.seated = {0: True}
    F.slots[0]["occupant"] = "autosorb_tube_2"
    assert looks(F, 40) == [True] * 40                       # the port is taken
    g = type("C", (Follow,), {})
    CF.wrap(g)
    f2 = g([OTHER])
    f2.seated = {0: True}
    assert looks(f2, 40) == [True] * 40 and f2._cell_fit_ports is False        # a room without the analyser: one look, then nothing


def test_a_fault_leaves_the_builds_answer(F, capsys):
    F._seat = lambda *a, **k: 1 / 0
    assert looks(F, 30) == [True] * 30
    assert capsys.readouterr().out.count("the build's rule stands") == 1


def test_the_text_says_the_holders_own_numbers(monkeypatch, F):
    import numpy as np

    from rua.skills import _cell_port as CP

    occ = types.ModuleType("matterix_tasks.chemlab_embodied.occupant_follow")
    occ.HANG_ACROSS_M, occ.HANG_ALONG_DOWN_M, occ.ALONG_UP_M, occ.HANG_TILT_DEG = 0.005, 0.008, 0.012, 10.0
    occ._add = lambda a, b: tuple(x + y for x, y in zip(a, b))
    occ._mv = lambda R, v: tuple(v)
    pkg = types.ModuleType("matterix_tasks.chemlab_embodied")
    pkg.occupant_follow = occ
    import sys

    monkeypatch.setitem(sys.modules, "matterix_tasks", types.ModuleType("matterix_tasks"))
    monkeypatch.setitem(sys.modules, "matterix_tasks.chemlab_embodied", pkg)
    monkeypatch.setitem(sys.modules, "matterix_tasks.chemlab_embodied.occupant_follow", occ)
    F.slots[0].update(p_link=(0.642, 0.261, 1.670), up_link=(0.0, 0.0, 1.0))
    F.slots[1].update(p_link=(9.0, 9.0, 9.0), up_link=(0.0, 0.0, 1.0))
    F._link = lambda s: ((0.0, 0.0, 0.0), None)
    F._held(CELL)                                             # the holder has been asked once: it is known
    at = lambda sess, p: [round(float(c), 3) for c in p]
    t = types.SimpleNamespace(world_loc={"instrument": CF.IID, "slot": "tube_1"})
    d = {"n": CELL, "h": 0.308}
    s = CP.line(None, t, "autosorb_tube_1", d, [0.642, 0.261, 1.34], at)
    assert s == ("The port takes autosorb_tube_1 only by its top: its top at [0.642, 0.261, 1.67] (its base centre then at [0.642, 0.261, 1.362]), no more than 5 mm beside the port's axis, "
                 "no more than 8 mm under or 12 mm over that point, tilted less than 10 deg. A cell that stands still there for 0.2 s is taken by the port (the fit of its seal) while the hand "
                 "still holds it, and goes on hanging when that hand lets go; a later grip takes it out again. Let go anywhere else it is not in the port."), s
    assert CP.line(None, types.SimpleNamespace(world_loc={"instrument": "mt_xpr204e", "slot": "pan"}), "autosorb_tube_1", d, [0.642, 0.261, 1.34], at) is None
    assert CP.line(None, t, "autosorb_tube_1", d, [0.2, 0.2, 0.9], at) is None        # no port near that place
    monkeypatch.setenv(CF.ENV, "0")
    assert CP.line(None, t, "autosorb_tube_1", d, [0.642, 0.261, 1.34], at) is None   # off: no line
    monkeypatch.setenv(CF.ENV_TEXT, "1")                                              # the text alone (the port as built): its numbers, no word of the fit
    one = ("The port takes autosorb_tube_1 only by its top, and only once no hand holds it: its top at [0.642, 0.261, 1.67] (its base centre then at [0.642, 0.261, 1.362]), no more than "
           "5 mm beside the port's axis, no more than 8 mm under or 12 mm over that point, tilted less than 10 deg. Let go anywhere else it is not in the port.")
    assert CP.line(None, t, "autosorb_tube_1", d, [0.642, 0.261, 1.34], at) == one
    CF._SEEN.clear()                                                                  # no holder asked by the fit: the executor's own holder is read
    sess = types.SimpleNamespace(inner=types.SimpleNamespace(other=1, follow=F))
    F.__class__ = type("OccupantFollow", (type(F),), {})                              # the build's holder is known by its class's name
    assert CF.holder_of(sess.inner) is F and CP.line(sess, t, "autosorb_tube_1", d, [0.642, 0.261, 1.34], at) == one
    assert CP.line(None, t, "autosorb_tube_1", d, [0.642, 0.261, 1.34], at) is None   # no holder known: no line
    assert not CF.on() and looks(F, 30) == [True] * 30                                # and the port itself is as built: a held cell is held
    monkeypatch.setenv("HOST2_AUTOSORB_COLLAR", "2")
    assert CP.line(sess, t, "autosorb_tube_1", d, [0.642, 0.261, 1.34], at) is None   # collars: their own rule, no line of this
    assert np.isfinite(1.0)


def test_a_cell_on_its_way_through_the_seat_is_not_taken(F):
    F.seated, F.step = {0: True}, 0.02 / 120                 # inside the build's own numbers, but moving at 20 mm a second: 3 mm every 18 looks
    assert looks(F, 200) == [True] * 200
    F.seated = {}
    looks(F, 1)                                              # out of the seat for a look: the count begins anew
    F.seated, F.step = {0: True}, 0.008 / 120                # a hand's own tremble, 8 mm a second: 1.6 mm in 0.2 s
    assert looks(F, 24) == [True] * 23 + [False]


def test_without_a_reading_of_where_it_is_the_seat_test_alone_counts(monkeypatch, F):
    monkeypatch.setattr(CF, "_pos", lambda f, n: None)
    F.seated = {0: True}
    assert looks(F, 24) == [True] * 23 + [False]
