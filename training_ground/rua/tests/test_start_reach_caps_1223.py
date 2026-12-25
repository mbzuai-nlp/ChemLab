"""HOST2_START_REACH_CAPS: the place where an uncap or a recap begins.  Pure parts only; the check itself needs a running lab."""
import time
import types
from pathlib import Path

import numpy as np

from rua.host2.labtask import start_reach as SR
from rua.host2.labtask import start_reach_caps as SC
from rua.host2.labtask import start_reach_place as SP

RUA = Path(__file__).resolve().parents[1]
NOW = (0.0, 0.06)
LINE = [q for q in SR.spots(0.06) if q != NOW]


def test_a_switch_of_its_own(monkeypatch):
    from rua.rl_lab import fleet

    for v in (SR.SETTING, SC.SETTING, SP.SETTING):
        monkeypatch.delenv(v, raising=False)
    seen = []
    monkeypatch.setattr(SR, "_begin", lambda port, row, *a: seen.append(row["verb_class"]))
    for vc in ("uncap", "recap", "pipette", "pour", "place", "pick"):
        SR.begin(None, {"verb_class": vc}, "x", {})
    assert seen == []
    monkeypatch.setenv(SR.SETTING, "1")
    SR.begin(None, {"verb_class": "uncap"}, "x", {}), SR.begin(None, {"verb_class": "pour"}, "x", {})
    assert seen == ["pour"]
    monkeypatch.setenv(SR.SETTING, "0"), monkeypatch.setenv(SC.SETTING, "1")
    SR.begin(None, {"verb_class": "recap"}, "x", {}), SR.begin(None, {"verb_class": "pour"}, "x", {})
    SR.begin(None, {"verb_class": "place"}, "x", {})
    assert seen == ["pour", "recap"]
    monkeypatch.setenv(SC.SETTING, "0"), monkeypatch.setenv(SP.SETTING, "1")
    SR.begin(None, {"verb_class": "recap"}, "x", {}), SR.begin(None, {"verb_class": "place"}, "x", {})
    assert seen == ["pour", "recap", "place"]
    for v in (SC.SETTING, SP.SETTING):
        assert f" {v}=${{{v}:-0}} " in fleet.start_script()


class Swing:
    """A hand that has so much swing at the places in `deg`."""

    def __init__(self, deg):
        self.deg, self.room, self.asked = deg, 0, []

    def __call__(self, root):
        self.asked.append(root)
        self.room = self.deg.get(root[0], 0)
        return "" if self.room else "no more than 0 deg"


def look(*tests):
    return SR.search([(h, lambda r: "", t) for h, t in tests], NOW, LINE, lambda u, v: (u, v), lambda q: 0.0, time.time() + 60)


def test_the_place_with_the_most_swing_of_the_near_ones():
    r = look(("right", Swing({0.10: 62, 0.20: 95, 0.25: 80})))                # nothing at 0.15: the next steps are looked at all the same
    assert (r["u_m"], r["line"]) == (0.20, {"0.1": 62, "0.2": 95, "0.25": 80})
    assert look(("right", Swing({0.10: 105, 0.15: 140})))["u_m"] == 0.10      # enough is enough: the nearer
    assert look(("right", Swing({0.05: 82, 0.30: 90})))["u_m"] == 0.05        # a little more is not worth the way
    assert look(("right", Swing({0.0: 60, 0.10: 140})))["stays"]              # the present place serves: never left


class Body:
    """Records what is asked; answers from `no`: {(what, hand, tucked): text}."""

    def __init__(self, no=(), deg=90):
        self.no, self.deg, self.asked = dict(no), deg, []

    def cap_grips(self, bs, h, R, p, of, lies=False):
        return [{"id": "grip_" + h, "lift_mm": 0.0, "fingers": {"f": 1.0}, "closed": {"f": 0.0}, "poses": [(np.eye(3), np.asarray(p) + [0.0, 0.0, 0.1])]}]

    def Hand(self, bs, side, root, fingers, of, tucked):
        return types.SimpleNamespace(side=side, tucked=tucked, open=fingers["f"] > 0.5, root=root)

    def _say(self, what, h):
        self.asked.append((what, h.side, h.tucked))
        return self.no.get((what, h.side, h.tucked), "")

    MOST_CAP, GAP_M = 80, 0.0015

    def any_way(self, h, poses, most, gap_m):
        z = round(float(np.mean([p[2] for _R, p in poses])) - 1.1, 3)
        w = self._say("take" if h.open else "over" if z >= 0.02 else "lay", h)
        return ([] if w else [0]), w

    def own_way(self, h, poses, above=0.0, some=None):
        return some

    def turnable(self, h, poses, c, own):
        w = self._say("turn", h)
        return ({} if w else {0: self.deg}), w



def step(body, vc="uncap", pair="", free=("left", "right"), h="right", least=60, own=True):
    bs = types.SimpleNamespace(RA=np.eye(3))
    c = SC._Shared(body, bs, vc, ("cap", "vessel"), np.eye(3), np.array([0.5, 0.0, 1.0]), np.eye(3), np.array([0.5, 0.0, 0.9]), np.array([0.5, 0.0, 1.0]), [np.array([0.4, 0.2, 0.9])], pair, list(free))
    return SC._Cap(c, h, least, own)


def test_all_the_points_of_the_step():
    b = Body()
    t = step(b)
    assert t(("here",)) == "" and [a[0] for a in b.asked] == ["turn", "over", "lay"] and t.room == 90
    b = Body()
    assert step(b, "recap")(("here",)) == "" and [a[0] for a in b.asked] == ["take", "turn", "over"]
    b = Body(deg=40)
    assert "no more than 40 deg" in step(b)(("here",)) and step(b, least=30, own=False)(("here",)) == ""
    b = Body(deg=50)                                                            # the present place is not left for so little; a new one has to have the whole stroke
    assert step(b)(("here",)) == "" and "no more than 50 deg" in step(b)(("u 0.1",))
    b = Body({("lay", "right", False): "out of reach"})
    assert "laid down" in step(b)(("u 0.1",)) and step(b, own=False)(("u 0.1",)) == ""


def test_the_free_arm_is_tucked_only_where_it_is_in_the_way():
    b = Body({("turn", "right", False): "-20 mm left_elbow - bench"})
    t = step(b)
    assert t(("here",)) == "" and "tucked" in t.way[0][0]
    b = Body({("turn", "right", False): "-20 mm right_elbow - bench"})
    assert step(b)(("here",)) and not any(a[2] for a in b.asked)


def test_the_hand_goes_round_the_cap_from_straight_ahead():
    c = step(Body()).c
    w = {"poses": [(SR.rz(37.0), np.array([0.5, 0.0, 1.1]))]}
    P = c.round(w, np.array([1.0, 2.0, 3.0]))
    yaw = [round(float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))) for R, _p in P]
    assert len(P) == 18 and 0 in yaw and all(y % 20 == 0 for y in yaw) and all(abs(p[2] - 3.1) < 1e-9 for _R, p in P)


def test_the_name_of_a_cap_step_tells_where_its_vessel_stands():
    row = {"task": "l6_lab4_x", "verb_class": "recap", "plan": {"container": "b", "at_text": "hood_pad:P2"}}
    assert SR.key(row, "pads_fume_hood") == "lab4|recap|pads_fume_hood|b|hood_pad:P2"
    assert SR.key({"task": "l6_lab4_x", "verb_class": "pour", "plan": {"container": "b", "target": "c", "at_text": "p"}}, "s") == "lab4|pour|s|b|c"


def test_one_is_only_what_was_shown_by_hand(monkeypatch):
    """1: a step whose place in the body's list has no "hand" is not even asked; place() is told so by the setting, for the caps alone."""
    body = types.SimpleNamespace(places=lambda: {"lab4|recap|pads_storage|b1|storage_pad:P1": {"u_m": 0.1, "v_m": 0.06, "rank": 0}}, cap_grips=None)
    monkeypatch.setattr(SR, "body_side", lambda name: body)
    bs = types.SimpleNamespace()
    port = types.SimpleNamespace(_inner=lambda: None, SC=types.SimpleNamespace(STATE={"adapter": types.SimpleNamespace(name="x")}), body=(bs,))
    row = {"task": "l6_lab4_x", "verb_class": "recap", "item": "b1", "plan": {"container": "b1", "at_text": "storage_pad:P1"}}
    assert SR.place(port, row, "pads_storage", {}, shown=True) == {"for": "recap", "not_asked": "no place shown by hand"}
    asked = []
    monkeypatch.setattr(SR, "place", lambda *a, shown=False: asked.append((a[1]["verb_class"], shown)) or {})
    for v, vc in (("1", "recap"), ("2", "recap"), ("1", "pour")):
        SR._begin(port, dict(row, verb_class=vc), "pads_storage", {}, v, None)
    assert asked == [("recap", True), ("recap", False), ("pour", False)]
