"""HOST2_CARRY_JOINED (rua/host2/room/carry.py): a hand on a cap that is ON its bottle: over a placed walk the two move as one."""
import types

import torch

from rua.host2.room import carry as CY
from rua.tests.test_walk_place_1221 import Obj, _env, _sems


def _lab(monkeypatch, on):
    o = {n: Obj([0, 0, 1.0, 0, 0, 0, 1]) for n in ("bottle", "bottle_cap", "rack", "tube", "tube_cap", "other")}
    caps = [types.SimpleNamespace(_cap=o["bottle_cap"], parent_asset=o["bottle"], on=torch.tensor([on])), types.SimpleNamespace(_cap=o["tube_cap"], parent_asset=o["tube"], on=torch.tensor([True]))]
    _sems(monkeypatch, caps, [types.SimpleNamespace(parent_asset=o["rack"], _objects=[o["tube"]], attached=torch.tensor([[0]]))])
    return _env(o)


def test_the_bottle_comes_along_with_its_cap(monkeypatch):
    env = _lab(monkeypatch, True)
    monkeypatch.delenv("HOST2_CARRY_JOINED", raising=False)
    assert sorted(CY.movers(env, ["bottle_cap"])) == ["bottle_cap"]                         # as before: 0 is the default
    monkeypatch.setenv("HOST2_CARRY_JOINED", "1")
    assert sorted(CY.movers(env, ["bottle_cap"])) == ["bottle", "bottle_cap"]
    assert sorted(CY.movers(env, ["bottle"])) == ["bottle", "bottle_cap"]
    assert sorted(CY.movers(env, ["tube_cap"])) == ["tube", "tube_cap"]                     # not the rack the tube stands in
    assert sorted(CY.movers(env, ["rack"])) == ["rack", "tube", "tube_cap"]


def test_a_cap_that_is_off_moves_alone(monkeypatch):
    env = _lab(monkeypatch, False)
    monkeypatch.setenv("HOST2_CARRY_JOINED", "1")
    assert sorted(CY.movers(env, ["bottle_cap"])) == ["bottle_cap"] and sorted(CY.movers(env, ["bottle"])) == ["bottle"]


# ---- a walk that is set: the cap's count, and the walk's judge
import contextlib  # noqa: E402
import math  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from rua.host2 import session as SES  # noqa: E402
from rua.isaac import checks as CH  # noqa: E402
from rua.tests.test_cap_net_turn_1222 import Lab, rz  # noqa: E402


def _count(monkeypatch, hand_deg, bottle_deg, walk, on=True):
    """The lab's count (deg) after the hand on the cap has turned by hand_deg and the bottle by bottle_deg, in one step."""
    S = {"a": 0.0, "b": 0.0, "n": 0}

    class Ad:
        physics_dt = 1.0 / 120.0
        hands = lambda self, bs: ["right"]  # noqa: E731
        grasp_w = lambda self, bs, h: np.zeros(3)  # noqa: E731
        grasp_pose_w = lambda self, bs, h: (np.zeros(3), rz(S["a"]), None)  # noqa: E731
        gripped = lambda self, bs, h: "cap"  # noqa: E731

        def turn_angle(self, bs, h, k, R_last):
            D = rz(S["a"]) @ R_last.T
            return math.atan2(D[1, 0], D[0, 0])

    monkeypatch.setattr(SES.CapHand, "HAND_MEMO", False)
    lab = Lab(on)
    ch = lab.ch = SES.CapHand(Ad(), object(), "cap", 0.0, lambda: (np.zeros(3), rz(S["b"])), lambda: (np.array([0.0, 0.0, 1.0]), rz(S["b"])[:, 0]), lambda: S["n"], 1.0 / 120.0)
    ch._engaged, ch._on = lambda: not lab.on[0] and lab.twist[0] < 0.0, lambda: lab.on[0]
    with CY.walking() if walk else contextlib.nullcontext():
        for i in range(6):
            S["n"] += 1
            if i == 3:
                S["a"], S["b"] = math.radians(hand_deg), math.radians(bottle_deg)
            ch.update()
            lab.step()
    return math.degrees(lab.twist[0])


@pytest.mark.parametrize("deg", [90.0, 152.0, 180.0, -120.0])
def test_a_walk_that_turns_hand_and_bottle_together_does_not_unscrew(monkeypatch, deg):
    monkeypatch.setenv("HOST2_CARRY_JOINED", "1")
    assert abs(_count(monkeypatch, deg, deg, walk=True)) < 1e-6
    assert SES.CapHand.WALK is False
    if 0 < deg < 180:
        assert abs(_count(monkeypatch, deg, deg, walk=False) - deg) < 1e-6      # outside a walk: as before
        monkeypatch.setenv("HOST2_CARRY_JOINED", "0")
        assert abs(_count(monkeypatch, deg, deg, walk=True) - deg) < 1e-6       # switch off: as before


def test_a_hand_that_turns_alone_still_unscrews_in_a_walk(monkeypatch):
    monkeypatch.setenv("HOST2_CARRY_JOINED", "1")
    assert abs(_count(monkeypatch, 90.0, 0.0, walk=True) - 90.0) < 1e-6
    assert abs(_count(monkeypatch, 90.0, 40.0, walk=True) - 50.0) < 1e-6


class _Inner:
    """A lab after a walk from station a to b: the bottle and its cap, and one more bottle."""
    station, spot, diverged = "b", None, None

    def __init__(self, on=True, undone=0.0, grips=("bottle_cap",), tilt=0.0, moved=True, other_moved=False):
        self.env_index, self.a = 0, dict(grips=set(grips), tilt=tilt, moved=moved, other=other_moved)
        self.p = types.SimpleNamespace(on=[on], twist=[math.radians(undone)], cfg=types.SimpleNamespace(unscrew_rad=math.radians(450)))
        self.scene = types.SimpleNamespace(cid_of={})
        self.hand_grips = lambda: self.a["grips"]

    def P(self, path):
        return self.p if path == "bottle/ScrewCap" else None

    def pose(self, n):
        return (7.0, 14.0, 0.8), ("tilt of", n)

    def tilt_deg(self, q):
        return self.a["tilt"] if q[1] == "bottle" else 0.0


STOOD = {n: {"loc": {"place": "storage_pad", "position": q}, "text": f"storage_pad:{q}", "tilt_deg": 0.0, "pos": [0, 0, 0.9]} for n, q in (("bottle", "P3"), ("other", "P4"))}


def _judged(monkeypatch, inner, switch="1", verb="base", seen=None):
    """The verdict of the session's own read-out with the judge as it is (rua/isaac/checks.py)."""
    monkeypatch.setenv("HOST2_CARRY_JOINED", switch)
    monkeypatch.setattr(CH, "sync_part", lambda: None)
    gone = {"loc": None, "text": "elsewhere", "pos": [7, 14, 0.8]}
    now = {"bottle": dict(gone, tilt_deg=inner.a["tilt"]) if inner.a["moved"] else STOOD["bottle"], "other": dict(gone, tilt_deg=0.0) if inner.a["other"] else STOOD["other"]}
    monkeypatch.setattr(CH, "snapshot", lambda inner, skip=(), track=True: now)
    if verb != "base":
        from rua import skills as SK

        monkeypatch.setattr(SK, "check", lambda c, i, ctx: {"success": True, "code": "OK", "progress": 1.0})
    if seen is not None:
        real = CH.check
        monkeypatch.setattr(CH, "check", lambda c, i, row, ctx: seen.append(ctx["collateral"]) or real(c, i, row, ctx))
    ad = types.SimpleNamespace(grasp_w=lambda bs, h: np.zeros(3), holding=lambda bs, h: None, hands=lambda bs: [])
    me = types.SimpleNamespace(ctx={"want_station": "b", "held0": None, "collateral": STOOD}, inner=inner, step={"verb_class": verb}, ad=ad, bs=None, shape_cmd={}, over=None, final=None,
                               counts={}, _hand_near=lambda: "right", _o0=lambda: np.zeros(3), _base_fields=lambda r: None)
    r = next(c for c in vars(SES).values() if isinstance(c, type) and c.__module__ == SES.__name__ and "_readout" in vars(c))._readout(me)
    return r["code"], [e["container"] for e in r["collateral"]]


def test_the_bottle_on_its_closed_cap_in_the_hand_was_carried(monkeypatch):
    assert _judged(monkeypatch, _Inner()) == ("OK", [])
    assert _judged(monkeypatch, _Inner(undone=44.0)) == ("OK", [])                           # less than a tenth of its turn
    assert _judged(monkeypatch, _Inner(other_moved=True)) == ("KNOCKED", ["other"])          # everything else as ever


@pytest.mark.parametrize("what", [dict(undone=46.0), dict(undone=94.0), dict(on=False), dict(grips=()), dict(tilt=60.0)], ids=["just over a tenth", "loose", "off", "fallen", "tipped"])
def test_loose_off_fallen_or_tipped_is_knocked(monkeypatch, what):
    assert _judged(monkeypatch, _Inner(**what)) == ("KNOCKED", ["bottle"])


@pytest.mark.parametrize("what", [dict(), dict(undone=94.0), dict(on=False), dict(grips=()), dict(tilt=60.0), dict(moved=False), dict(moved=False, other_moved=True)])
def test_at_0_the_judge_is_asked_as_before(monkeypatch, what):
    seen = []
    want = [n for n, m in (("bottle", what.get("moved", True)), ("other", what.get("other_moved", False))) if m]
    assert _judged(monkeypatch, _Inner(**what), switch="0", seen=seen) == ("KNOCKED" if want else "OK", want)
    assert seen[0] is STOOD                                                                  # the very list, not a copy of it


def test_other_verbs_are_judged_as_before(monkeypatch):
    seen = []
    assert _judged(monkeypatch, _Inner(), verb="pick", seen=seen) == ("KNOCKED", ["bottle"]) and seen[0] is STOOD


def test_the_judges_file_is_not_touched():
    import inspect

    assert CH.check.__module__ == CH.collateral.__module__ == "rua.isaac.checks" and list(inspect.signature(CH.collateral).parameters) == ["inner", "pre", "own"]
