"""HOST2_TONGS_TIE (rua/host2/tongs_tie.py): the vessel in the closed jaws is tied to the tongs, the hand-over point is one of this room, the lines say who closes the jaws.  No simulator."""
import dataclasses
import re
import types

import numpy as np
import pytest

from rua.host2 import tongs_tie as TT

TG = "tool_tongs_mf_analysis"


@dataclasses.dataclass
class _Place:
    station: str
    handover_w: tuple


class _Inner:
    def __init__(self):
        self.made = []

    def _hand_link(self):
        return "/robot/panda_hand", (30.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)

    def _tool_body_path(self, n):
        return f"/env/{n}"

    def pose(self, n):
        return ((1.0, 2.0, 1.2), (0.0, 0.0, 0.0, 1.0)) if n == TG else ((1.08, 2.0, 1.185), (0.0, 0.0, 0.0, 1.0))

    def _tool_pose(self, n):
        return (1.0, 2.0, 1.2), np.eye(3).tolist()

    def _tongs_joint_on(self, tg, obj):
        self.made.append(self._hand_link())
        return "joint"


class _T:
    """A rigid transform as room/place.py's T."""

    def p(self, x):
        return np.asarray(x, float) + [0.0, -20.0, 0.045]


def _tongs(inner, on_door=True):
    kit = types.SimpleNamespace(instrument="nabertherm_l9", label="LS0174 bow tongs", spec={"length_m": 0.45, "mass_kg": 0.288}, rest={"handover_on": "nabertherm_l9 flap door (open), work platform"} if on_door else {})
    t = types.SimpleNamespace(inner=inner, tg=TG, obj="crucible_1", cid="crucible_1", zg=0.018, kit=kit, tp=_Place("analysis", (3.0, 4.0, 1.149)), TX=types.SimpleNamespace(JAW_TOL_M=0.004), error=None,
                              tool=types.SimpleNamespace(tcp_local=(0.372, 0.0, 0.0), work_local=(0.078, 0.0, 0.0), grip_width_m=0.024))
    t.tongs_state = lambda: {"tongs_held": False, "tongs_docked": True, "tongs_off_dock_mm": 0.0}
    t.facts, t.sample = lambda frames: ["the old lines"], lambda: None
    return t


@pytest.fixture()
def room(monkeypatch):
    from rua.host2.room import place as PL

    monkeypatch.setitem(PL.STATE, "entry_T", {"nabertherm_l9": _T()})
    from rua.host2 import furnace_place as FP

    monkeypatch.setattr(FP, "frame", lambda inner: (np.array([1.0, 2.5, 0.9]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])))


def _frames(p, d=None):
    return list(p), [float(p[0]) - 1.0, float(p[1]) - 2.0, float(p[2])]


@pytest.mark.parametrize("v", [None, "0"])
def test_off_is_as_before(monkeypatch, room, v):
    monkeypatch.delenv(TT.ENV, raising=False) if v is None else monkeypatch.setenv(TT.ENV, v)
    inner = _Inner()
    t = _tongs(inner)
    was = dict(vars(t))
    assert TT.wrap(types.SimpleNamespace(), t, "pick") is t and vars(t) == was and "_tongs_joint_on" not in vars(inner)
    assert inner._tongs_joint_on(TG, "crucible_1") == "joint" and inner.made[0][0] == "/robot/panda_hand"


def test_tied_to_the_tongs_and_only_while_the_joint_is_made(monkeypatch, room):
    monkeypatch.setenv(TT.ENV, "1")
    inner, sess = _Inner(), types.SimpleNamespace()
    t = TT.wrap(sess, _tongs(inner), "place")
    TT.wrap(sess, _tongs(inner), "pick")                                        # the next step's episode: not tied twice
    assert inner._tongs_joint_on(TG, "crucible_1") == "joint" and inner.made == [(f"/env/{TG}", (1.0, 2.0, 1.2), (0.0, 0.0, 0.0, 1.0))]
    assert inner._hand_link()[0] == "/robot/panda_hand" and t.no_stroke and t.facts(None) == ["the old lines"] and not vars(sess)

    def fails(tg, obj):
        raise RuntimeError("x")
    broken = _Inner()
    broken._tongs_joint_on = fails
    TT.tie(broken)
    with pytest.raises(RuntimeError):
        broken._tongs_joint_on(TG, "crucible_1")
    assert broken._hand_link()[0] == "/robot/panda_hand"


def test_the_hand_over_point_goes_with_its_furnace():
    t = _tongs(_Inner())
    assert TT.moved(t.tp, t.kit, {"nabertherm_l9": _T()}).handover_w == pytest.approx((3.0, -16.0, 1.194)) and t.tp.handover_w == (3.0, 4.0, 1.149)
    beside = _tongs(_Inner(), on_door=False)
    assert TT.moved(beside.tp, beside.kit, {"nabertherm_l9": _T()}) is beside.tp
    assert TT.moved(beside.tp, beside.kit, {"tool_tongs_rest_analysis": _T()}).handover_w == pytest.approx((3.0, -16.0, 1.194))
    assert TT.moved(t.tp, t.kit, None) is t.tp


def test_the_lines(monkeypatch, room):
    monkeypatch.setenv(TT.ENV, "1")
    pytest.importorskip("rua.isaac.tongs_rua")
    from rua.isaac import tongs_rua as TR

    monkeypatch.setattr(TR, "dock_capture", lambda: (0.025, 12.0))
    s = "\n".join(TT.wrap(types.SimpleNamespace(), _tongs(_Inner()), "pick").facts(_frames))
    assert "no hand opens or closes them, the lab does" in s and "no finger moves" in s
    assert "at [0.372, 0.0, 1.2]" in s and "jaws is at [0.078, 0.0, 1.2], 294 mm" in s and "now [0.08, 0.0, 1.203]" in s
    assert "open door, a work platform: the centre of its base is then at [2.0, -18.0, 1.194]" in s and "within 25 mm and 12 deg" in s
    assert "takes up x -0.20 to 0.20, y -0.00 to 0.29, z 1.09 to 1.19: the tongs' handles on the rack lie 174 mm beside it and -110 mm lower" in s.replace("0.00 to 0.29", "0.00 to 0.29")
    for w in ("does not fit", "scene's own", "symbolic", "Truth point", "quat", "world", "panda"):
        assert w not in s


def test_one_empty_look_lets_nothing_fall():
    inner = _Inner()
    inner.tongs_hold, held, calls = {"crucible_1": {}}, {"now": True}, []
    inner.held = lambda n: held["now"]
    sess, t = types.SimpleNamespace(sim_s=5.0, TOOL_OFF_S=0.2), _tongs(inner)
    go = TT.patient(sess, t, lambda: calls.append(sess.sim_s))
    go()
    held["now"] = False
    for dt in (0.05, 0.10, 0.10):                                               # 0.05 and 0.15 s empty: nothing said; 0.25 s: the tongs are out of the hand
        sess.sim_s += dt
        go()
    assert calls == [5.0, pytest.approx(5.25)] and t.empty_looks == 2
    inner.tongs_hold.clear()                                                    # nothing in the jaws: every look as before
    sess.sim_s, held["now"] = 6.0, True
    go()
    sess.sim_s, held["now"] = 6.05, False
    go()
    assert calls[-2:] == [6.0, 6.05]


def test_a_true_pair_and_a_failed_episode_stay(monkeypatch, room):
    monkeypatch.setenv(TT.ENV, "1")
    for kw in ({"no_stroke": True}, {"error": "no tongs"}):
        t = _tongs(_Inner())
        vars(t).update(kw)
        was = dict(vars(t))
        assert vars(TT.wrap(types.SimpleNamespace(), t, "pick")) == was and "_tongs_joint_on" not in vars(t.inner)
    assert TT.wrap(types.SimpleNamespace(), None, "pick") is None


def test_a_pick_with_the_tongs_has_the_calls_it_takes(monkeypatch, room):
    monkeypatch.setenv(TT.ENV, "1")
    for cls, was, now in (("pick", 60, 90), ("pick", 108, 108), ("place", 60, 60)):
        sess = types.SimpleNamespace(max_prims=was)
        TT.wrap(sess, _tongs(_Inner()), cls)
        assert sess.max_prims == now
    monkeypatch.setenv(TT.ENV, "0")
    sess = types.SimpleNamespace(max_prims=60)
    TT.wrap(sess, _tongs(_Inner()), "pick")
    assert sess.max_prims == 60


@pytest.mark.parametrize("on, kind", [("1", "pick_tongs"), ("0", None)])
def test_a_pick_with_the_tongs_can_have_turns_of_its_own(monkeypatch, room, on, kind):
    """12-25: such a pick took 45 calls by hand, a run gives a pick 16 turns.  The host names the kind; a run that does not name it gives what any pick has."""
    from rua.host2 import step_session as SS
    from rua.skills.pick import scene

    monkeypatch.setenv(TT.ENV, on)
    ctx = {}
    sess = types.SimpleNamespace(max_prims=60, _boat_start=lambda *a: None, _tongs_start=lambda *a: _tongs(_Inner()))
    sess.inner = _Inner()
    scene.begin(sess, ctx, "crucible_1", None, None, ())
    assert ctx.get("turns_as") == kind
    monkeypatch.setenv("RUA_TURNS", "12,pick=16,pick_tongs=36")
    assert SS.turn_budget(None, None, "pick", ctx.get("turns_as")) == (36 if kind else 16)
    monkeypatch.setenv("RUA_TURNS", "12,pick=16")
    assert SS.turn_budget(None, None, "pick", ctx.get("turns_as")) == 16


def test_the_door_is_not_named_when_the_tongs_are_off_their_rack_or_at_another_furnace(room):
    t = _tongs(_Inner())
    t.kit.instrument = "another"
    assert TT.beside_door(t, (1.0, 2.0, 1.0), _frames) == ""


class _Pads:
    """A hand whose pinch closes along the fingers: the thumb against two that stand 18 deg to either side."""
    class S:
        OPPOSING: dict = {}

    @staticmethod
    def _pad(shape, value, finger):
        return {"thumb": (0.0, 0.0, 0.0), "index": (0.095, -0.031, 0.0), "middle": (0.095, 0.031, 0.0)}[finger]


@pytest.mark.parametrize("v", [None, "0"])
def test_how_the_handles_lie_is_not_said_by_default(monkeypatch, v):
    monkeypatch.delenv(TT.HOLD_ENV, raising=False) if v is None else monkeypatch.setenv(TT.HOLD_ENV, v)
    assert TT.handles_line(_Pads, (0.349, -0.37, 0.962), (0.294, 0.0, 0.0), 13.0, 6.5) == ""


@pytest.mark.parametrize("bars,yaw,across", [((0.294, 0.0, 0.0), "0", "90 (or -90)"), ((-0.294, 0.0, 0.0), "0", "90 (or -90)"), ((0.0, 0.294, 0.0), "-90", "0 (or 180)"), ((0.208, 0.208, 0.0), "45", "-45 (or 135)")])
def test_how_the_handles_lie(monkeypatch, bars, yaw, across):
    """The turn goes with how the tongs lie; no hand, pitch or place of the wheels is named."""
    monkeypatch.setenv(TT.HOLD_ENV, "1")
    s = TT.handles_line(_Pads, (0.349, -0.37, 0.962), bars, 13.0, 6.5)
    assert s == (f" The two handles lie side by side: 13 mm across both, 6.5 mm high, their axis at z 0.962, their length along yaw_deg {yaw}. Nip, tip and pinch close along the line the fingers point: with yaw_deg {yaw} toward "
                 f"their two ends, with yaw_deg {across} across them.")
    assert not any(w in s for w in ("pitch", "u_m", "right hand", "left hand", "stayed", "come off"))


def test_handles_that_do_not_lie_level(monkeypatch):
    monkeypatch.setenv(TT.HOLD_ENV, "1")
    assert TT.handles_line(_Pads, (0.0, 0.0, 1.0), (0.2, 0.0, 0.2), 13.0, 6.5) == "" == TT.handles_line(_Pads, (0.0, 0.0, 1.0), (0.0, 0.0, 0.3), 13.0, 6.5)


def test_a_shape_is_named_only_when_the_hand_shows_it():
    """No body, or one without pads: nip and tip, the words of rua/skills/_band.py; the first body's pinch closes along its fingers."""
    from rua.bodies.unitree_g1d_dex3 import closing as G1
    from rua.bodies.unitree_h2plus import closing as H2

    assert TT.along(None) == ["nip", "tip"] == TT.along(H2) and TT.along(G1) == ["nip", "tip", "pinch"]


def test_the_lines_with_the_handles(monkeypatch, room):
    monkeypatch.setenv(TT.ENV, "1")
    pytest.importorskip("rua.isaac.tongs_rua")
    from rua.isaac import tongs_rua as TR
    from rua.skills import _facts as F

    monkeypatch.setattr(TR, "dock_capture", lambda: (0.025, 12.0))
    monkeypatch.setattr(F, "closing", lambda sess: _Pads)
    said = {}
    for v in ("0", "1"):
        monkeypatch.setenv(TT.HOLD_ENV, v)
        said[v] = TT.wrap(types.SimpleNamespace(), _tongs(_Inner()), "pick").facts(_frames)
    assert said["1"][0].startswith(said["0"][0]) and "The two handles lie side by side: 24 mm across both" in said["1"][0] and said["1"][1:] == said["0"][1:]
    held = _tongs(_Inner())
    state = dict(held.tongs_state(), tongs_held=True, tongs_docked=False)
    held.tongs_state = lambda: state
    assert "side by side" not in TT.wrap(types.SimpleNamespace(), held, "pick").facts(_frames)[0]


K = {"hand": "right", "xyz": (0.349, -0.370, 1.050), "jaws": (0.643, -0.370, 1.050), "runs": (0.294, 0.0, 0.0), "cid": "crucible_1"}


@pytest.fixture()
def true_words(monkeypatch):
    monkeypatch.setenv("HOST2_TRUE_WORDS", "1")


def test_the_jaws_words(true_words):
    """The hand's place is its place now, moved by what the jaws, or the crucible in them, are short of; said as a place to come to, not as one it has (HOST2_TRUE_WORDS)."""
    s = TT.jaws_words(dict(K, take=(0.579, 0.045, 1.203)))
    assert s == ("the middle of the tongs' jaws is at [0.643, -0.370, 1.050], from the right hand along yaw_deg 0, level; the jaws take crucible_1 with it at [0.579, 0.045, 1.203], 447 mm from there; it is there once the right hand is at "
                 "[0.285, 0.045, 1.203], turned as now")
    s = TT.jaws_words(dict(K, runs=(0.2, 0.2, -0.05), stand=((0.640, -0.370, 1.032), (0.319, -0.020, 1.192))))
    assert "along yaw_deg 45, 10 deg down" in s and "in the jaws, the centre of its base at [0.640, -0.370, 1.032]" in s and "at its place outside, [0.319, -0.020, 1.192], once the right hand is at [0.028, -0.020, 1.210], turned as now" in s
    s = TT.jaws_words(dict(K, home=((0.643, -0.370, 0.962), (0.349, -0.370, 0.962), None)))
    assert s.endswith("on their rack it is at [0.643, -0.370, 0.962]; it is there once the right hand is at [0.349, -0.370, 0.962], turned as now")
    assert TT.jaws_words(dict(K, home=((0.643, -0.370, 0.962), (0.349, -0.370, 0.962), [0, 25, 0]))).endswith("yaw_deg 0, pitch_deg 25, roll_deg 0")


class _Held(_Inner):
    def __init__(self, yaw=0.0, v=(1.08, 2.0, 1.185)):
        super().__init__()
        c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        self.R, self.v, self.tongs_hold = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]), v, {}

    def held(self, tg):
        return True

    def pose(self, n):
        return (self.v, (0.0, 0.0, 0.0, 1.0)) if n != TG else super().pose(n)

    def _tool_pose(self, n):
        return (1.0, 2.0, 1.2), self.R.tolist()

    def _tool_dock_now(self, n):
        return (1.0, 1.5, 0.962), np.eye(3).tolist()


def _sess(monkeypatch, inner, inside=True):
    from rua.skills import _facts as F

    t = _tongs(inner)
    t.out = types.SimpleNamespace(in_chamber=lambda: inside)
    monkeypatch.setattr(F, "at", lambda sess, p: _frames([float(c) for c in p])[1])
    monkeypatch.setattr(F, "holder", lambda sess, n: "right" if n == TG else None)
    monkeypatch.setattr(F, "model_xyz", lambda sess, h: [0.372, 0.0, 1.2])
    return types.SimpleNamespace(tongs=t, bs=None, ad=types.SimpleNamespace(observe=lambda bs: {"hands": {"right": {"quat_xyzw": [0.0, 0.0, 0.0, 1.0]}}}))


def test_the_jaws_now(monkeypatch, true_words):
    monkeypatch.setenv(TT.JAWS_ENV, "1")
    s = TT.jaws_now(_sess(monkeypatch, _Held()))
    assert "jaws is at [0.078, 0.000, 1.200], from the right hand along yaw_deg 180, level; the jaws take crucible_1 with it at [0.080, 0.000, 1.203]" in s and "once the right hand is at [0.374, 0.000, 1.203], turned as now" in s
    inner = _Held()
    inner.tongs_hold = {"crucible_1": 1}
    assert "at its place outside, [2.000, 2.000, 1.149], once the right hand is at [2.292, 2.000, 1.164]" in TT.jaws_now(_sess(monkeypatch, inner))
    assert "on their rack it is at [0.078, -0.500, 0.962]; it is there once the right hand is at [0.372, -0.500, 0.962], turned as now" in TT.jaws_now(_sess(monkeypatch, _Held(), inside=False))


def test_the_way_home_turns_the_hand_with_the_tongs(monkeypatch, true_words):
    """Held 30 deg off how they lay: the hand that brings them home is turned back by the same 30 deg about the jaws' middle."""
    monkeypatch.setenv(TT.JAWS_ENV, "1")
    sess = _sess(monkeypatch, _Held(yaw=30.0), inside=False)
    from rua.skills import _facts as F

    c, s = np.cos(np.radians(30.0)), np.sin(np.radians(30.0))
    monkeypatch.setattr(F, "model_xyz", lambda sess, h: [0.372 * c, 0.372 * s, 1.2])
    assert "on their rack it is at [0.078, -0.500, 0.962]; it is there once the right hand is at [0.372, -0.500, 0.962], yaw_deg -30, pitch_deg 0, roll_deg 0" in TT.jaws_now(sess).replace("-0,", "0,")


@pytest.mark.parametrize("v", [None, "0"])
def test_the_jaws_are_not_said_by_default(monkeypatch, v):
    monkeypatch.delenv(TT.JAWS_ENV, raising=False) if v is None else monkeypatch.setenv(TT.JAWS_ENV, v)
    assert TT.jaws_now(_sess(monkeypatch, _Held())) == ""


def test_the_jaws_are_not_said_without_tongs_in_a_hand(monkeypatch):
    monkeypatch.setenv(TT.JAWS_ENV, "1")
    inner = _Held()
    inner.held = lambda tg: False
    assert TT.jaws_now(_sess(monkeypatch, inner)) == "" == TT.jaws_now(types.SimpleNamespace()) == TT.jaws_now(types.SimpleNamespace(tongs=None))


def test_the_line_of_every_turn_carries_the_jaws():
    from rua.skills import _now as N

    d = {"kind": "pick", "name": "crucible_1", "at": [0.579, 0.045, 1.185], "top": [0.579, 0.045, 1.221], "mid": [0.579, 0.045, 1.203], "r": 0.0225, "tilt": 0.0}
    s = N._t_pick(dict(d, jaws="the middle of the tongs' jaws is at X"))
    assert s.replace("; the middle of the tongs' jaws is at X", "") == N._t_pick(dict(d)) and "jaws is at X" in s


def _near(monkeypatch, yaw, off=0.0, at=(0.28, 0.02, 1.21), shape="pinch"):
    """A right hand next to the handles, its fingers yaw deg off the action frame's x; the stand-in handles run along x."""
    pytest.importorskip("rua.isaac.tongs_rua")
    from rua.isaac import tongs_rua as TR
    from rua.skills import _facts as F

    monkeypatch.setattr(TR, "dock_capture", lambda: (0.025, 12.0))
    monkeypatch.setattr(F, "closing", lambda sess: _Pads)
    monkeypatch.setenv(TT.JAWS_ENV, "1")
    inner = _Held()
    inner.held = lambda tg: False
    sess = _sess(monkeypatch, inner)
    sess.tongs.kit.spec["parts"] = {"handle_l": ("box", (0.2762, -0.00325, 0.0), (0.2318, 0.0065, 0.0065)), "handle_r": ("box", (0.2762, 0.00325, 0.0), (0.2318, 0.0065, 0.0065)), "hinge": ("box", (0.15, 0.0, 0.0), (0.02, 0.016, 0.0065))}
    sess.tongs.tongs_state = lambda: {"tongs_held": False, "tongs_docked": True, "tongs_off_dock_mm": 1e3 * off}
    monkeypatch.setattr(F, "model_xyz", lambda sess, h: list(at) if h == "right" else [0.28, 0.5, 1.21])
    q = [0.0, 0.0, float(np.sin(np.radians(yaw) / 2)), float(np.cos(np.radians(yaw) / 2))]
    sess.ad = types.SimpleNamespace(observe=lambda bs: {"hands": {"right": {"quat_xyzw": q, "shape": shape}, "left": {"quat_xyzw": [0.0, 0.0, 0.0, 1.0], "shape": "nip"}}})
    return sess


@pytest.mark.parametrize("yaw,deg", [(0.0, 0), (-90.0, 90), (90.0, 90), (180.0, 0), (-45.0, 45)])
def test_how_the_hand_at_the_handles_closes(monkeypatch, yaw, deg):
    """The words and the angle of _band.py for a thing that lies."""
    assert TT.now(_near(monkeypatch, yaw)) == f"the right hand as it is turned now closes {deg} deg from the length of the tongs' handles (90: across them, 0: toward their ends)"


def test_how_a_hand_closes_is_said_only_at_the_handles_on_their_rack(monkeypatch):
    for kw in ({"off": 0.1}, {"at": (0.28, 0.2, 1.21)}, {"at": (0.28, 0.02, 1.30)}, {"shape": "power"}):
        assert TT.now(_near(monkeypatch, 0.0, **kw)) == ""
    sess = _near(monkeypatch, 0.0)
    monkeypatch.setenv(TT.JAWS_ENV, "0")
    assert TT.now(sess) == ""


# ---- HOST2_TONGS_WAYS: the turns a refused move to the handles names
def _refusing(monkeypatch, clear, at=(0.28, 0.0, 1.2), **kw):
    """The hand sent to the handles (stand-in: along x); clear(yaw, pitch, shape) -> bool."""
    from rua.bodies.unitree_g1d_dex3 import closing as C
    from rua.host2 import hand_words as HW
    from rua.skills import _facts as F

    sess = _near(monkeypatch, 0.0, **kw)
    monkeypatch.setattr(F, "closing", lambda sess: C)
    monkeypatch.setattr(F, "shape_points", lambda sess: {})
    monkeypatch.setenv(TT.WAYS_ENV, "1")

    def openings(bs, hand, at):
        out = {}
        for s, (_x, R) in at.items():
            y, p, r = HW.angles(HW.quat(R))
            out[s] = [0.05, 0.10] if abs(r) < 5 and clear(round(y), round(p), s) else []
        return out

    sess.ad.openings = openings
    return sess, list(at)


FLAT = [0.0, 0.0, 0.0, 1.0]


def test_at_the_handles_the_turns_across_them_are_looked_at_too(monkeypatch):
    sess, p = _refusing(monkeypatch, lambda y, pi, s: pi == 45 and s == "pinch")
    d = TT.refused(sess, "right", p, FLAT)
    said = [w for w, _f in d["ways"]]
    assert sum("closing 90 deg from the length of the tongs' handles" in w for w in said) == 2 and sum("closing 0 deg" in w for w in said) == 1
    assert {w.split(",")[0] for w in said if "closing 90" in w} == {"yaw_deg 90", "yaw_deg -90"}
    assert all([s for s, _o in f] == ["pinch"] for _w, f in d["ways"]) and d["across"] and round(d["asked"]) == 0
    assert TT.asked_words(d) == "the turn asked for closes 0 deg from the length of the tongs' handles (90: across them, 0: toward their ends)"


def test_when_no_turn_across_the_handles_is_clear_that_is_said(monkeypatch):
    sess, p = _refusing(monkeypatch, lambda y, pi, s: y == 0 and pi == 45)
    d = TT.refused(sess, "right", p, FLAT)
    assert len(d["ways"]) == 1 and not d["across"] and TT.asked_words(d).endswith("none stands clear from where the robot stands")


def test_a_turn_without_room_for_the_arm_is_not_named(monkeypatch):
    sess, p = _refusing(monkeypatch, lambda y, pi, s: True)
    sess.ad.stands_so = lambda bs, h, x, R, s, o: {"room": False}
    assert TT.refused(sess, "right", p, FLAT)["ways"] == []


def test_only_at_the_handles_and_only_with_the_setting(monkeypatch):
    yes = lambda y, pi, s: True  # noqa: E731
    for kw in ({"at": (0.28, 0.06, 1.2)}, {"at": (0.28, 0.0, 1.27)}, {"at": (0.8, 0.0, 1.2)}):
        sess, p = _refusing(monkeypatch, yes, **kw)
        assert TT.refused(sess, "right", p, FLAT) is None and TT.asked_only(sess, p, FLAT) is None, kw
    sess, p = _refusing(monkeypatch, yes)
    sess.tongs.inner.held = lambda tg: True                          # in a hand
    assert TT.refused(sess, "right", p, FLAT) is None
    sess, p = _refusing(monkeypatch, yes)
    assert TT.asked_only(sess, p, FLAT)["ways"] == []
    for v in ("0", None):
        monkeypatch.setenv(TT.WAYS_ENV, v) if v else monkeypatch.delenv(TT.WAYS_ENV)
        assert TT.refused(sess, "right", p, FLAT) is None and TT.asked_only(sess, p, FLAT) is None


def test_fallen_tongs_have_a_place(monkeypatch):
    sess, _p = _refusing(monkeypatch, lambda *a: True, off=0.4)
    s = TT.now(sess)
    assert s.startswith("the tongs are in no hand and off their rack: the place on their handles is at [") and "the middle of their jaws at [" in s and "their length along yaw_deg" in s and "closes 0 deg from the length" in s
    assert TT.refused(sess, "right", [0.28, 0.0, 1.2], FLAT)["across"]           # they lie level: the turns there as on the rack
    sess.tongs.inner.held = lambda tg: True
    assert TT.lies_now(sess, sess.tongs) == ""
    sess, _p = _refusing(monkeypatch, lambda *a: True)
    assert "off their rack" not in TT.now(sess)
    sess, _p = _refusing(monkeypatch, lambda *a: True, off=0.4)
    monkeypatch.setenv(TT.WAYS_ENV, "0")
    assert TT.now(sess) == ""


def _room_sess(monkeypatch, room):
    """Tongs held level in a hand; room(z of the grasp point) -> has it room there."""
    monkeypatch.setenv(TT.JAWS_ENV, "1")
    monkeypatch.setenv(TT.WAYS_ENV, "1")
    sess = _sess(monkeypatch, _Held())
    sess.bs = types.SimpleNamespace(RA=np.eye(3), oA=np.zeros(3))
    sess.ad = types.SimpleNamespace(observe=lambda bs: {"hands": {"right": {"xyz": [0.372, 0.0, 1.2], "quat_xyzw": [0.0, 0.0, 0.0, 1.0], "shape": "pinch", "opening_m": 0.02}}, "base": {"v_m": 0.06}},
                                    stands_so=lambda bs, h, x, R, s, o: {"room": True} if room(x[2]) else {"room": False, "part": "right_hand_index_1_link", "thing": "nabertherm_l9", "mm": 15})
    return sess


def test_no_room_at_the_place_is_said_with_the_slope_that_has_it(monkeypatch, true_words):
    assert "no room" not in TT.jaws_now(_room_sess(monkeypatch, lambda z: True))
    s = TT.jaws_now(_room_sess(monkeypatch, lambda z: z > 1.24))
    assert "as the robot stands now that hand has no room there:" in s and "15 mm inside nabertherm_l9" in s and "with the tongs sloping 10 deg down to their jaws (the least of 5, 10 and 15 that has room) it has: the right hand then at [" in s and "v_m" not in s
    s = TT.jaws_now(_room_sess(monkeypatch, lambda z: False))
    assert s.endswith("mm inside nabertherm_l9") and "v_m" not in s                      # a body without as_if: no other stand was looked at, none is spoken of
    sess = _room_sess(monkeypatch, lambda z: False)
    monkeypatch.setenv(TT.WAYS_ENV, "0")
    assert "no room" not in TT.jaws_now(sess)


def _with_stands(monkeypatch, sess, can=True):
    from contextlib import contextmanager

    @contextmanager
    def as_if(bs, inner, name, paths, at=None):
        was = bs.oA
        bs.oA = np.array([at[0], at[1], 0.0])
        yield can
        bs.oA = was
    sess.ad.as_if = as_if
    sess.tongs.inner.env = types.SimpleNamespace(scene={n: types.SimpleNamespace(cfg=types.SimpleNamespace(prim_path="/World/envs/env_.*/x")) for n in (TG, sess.tongs.obj)})
    return sess


def test_a_stand_further_back_is_named(monkeypatch, true_words):
    sess = _room_sess(monkeypatch, lambda z: sess.bs.oA[0] < -0.12)
    s = TT.jaws_now(_with_stands(monkeypatch, sess))
    m = re.search(r"right hand is at \[([^\]]+)\].*with the robot's v_m at 0.21 it has: the right hand's place, counted from the robot there, is \[([^\]]+)\]$", s)
    now, there = ([float(c) for c in g.split(",")] for g in m.groups())
    assert abs(there[0] - now[0] - 0.15) < 0.0011 and there[1:] == now[1:] and (sess.bs.oA == 0.0).all()      # driven straight back by 0.15: what stands still is that much further ahead


def test_the_stands_are_spoken_of_only_when_all_were_looked_at(monkeypatch, true_words):
    assert TT.jaws_now(_with_stands(monkeypatch, _room_sess(monkeypatch, lambda z: False))).endswith("mm inside nabertherm_l9, from none of v_m 0.11 to 0.36 either")
    assert "v_m" not in TT.jaws_now(_with_stands(monkeypatch, _room_sess(monkeypatch, lambda z: False), can=False))
    s = TT.jaws_now(_with_stands(monkeypatch, _room_sess(monkeypatch, lambda z: z > 1.24)))
    assert "from none of v_m 0.11 to 0.36 either; with the tongs sloping 10 deg" in s and "counted from the robot there" not in s
    sess = _room_sess(monkeypatch, lambda z: z > 1.24 and sess.bs.oA[0] < -0.12)
    s = TT.jaws_now(_with_stands(monkeypatch, sess))
    assert "that has room) and with the robot's v_m at 0.21 it has: the right hand then at [" in s and "(counted from the robot there), yaw_deg" in s


def test_with_how_many_fingers_the_shapes_hold_the_handles(monkeypatch):
    from rua.bodies.unitree_g1d_dex3 import closing as C

    monkeypatch.setenv(TT.WAYS_ENV, "1")
    s = TT.fingers_line(C, 0.288, 141.0)
    assert "141 mm from that place toward the jaws" in s and s.endswith("Tip and nip have the thumb and one finger on the handles, pinch the thumb and two.")
    assert TT.fingers_line(types.SimpleNamespace(S=types.SimpleNamespace(OPPOSING={x: ("index",) for x in ("nip", "tip", "pinch", "tripod", "power", "lateral")})), 0.288, 141.0) == ""       # a hand without such a shape: nothing
    monkeypatch.setenv(TT.WAYS_ENV, "0")
    assert TT.fingers_line(C, 0.288, 141.0) == ""


def test_the_offer_names_every_shape_with_room(monkeypatch):
    sess, p = _refusing(monkeypatch, lambda y, pi, s: pi == 45)
    assert all([s for s, _o in f] == ["pinch", "tip", "nip"] for _w, f in TT.refused(sess, "right", p, FLAT)["ways"])


def test_the_shapes_are_named_in_the_order_of_the_hands_own_table(monkeypatch):
    from rua.bodies.unitree_g1d_dex3 import closing as C, spec as S

    monkeypatch.setenv(TT.WAYS_ENV, "0")
    before = TT.along(C)
    monkeypatch.setenv(TT.WAYS_ENV, "1")
    assert TT.along(C) == [s for s in S.SHAPES if s in before] and before[:2] == ["nip", "tip"]
