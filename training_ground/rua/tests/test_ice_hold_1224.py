"""HOST2_ICE_HOLD: the ice bed keeps a flask as it is let go; what no hand held is seated as before; other seats and value 0 are untouched."""
import math
import sys
import types

import pytest

torch = pytest.importorskip("torch")


def _mul(a, b):
    x1, y1, z1, w1 = a.unbind(-1); x2, y2, z2, w2 = b.unbind(-1)
    return torch.stack([w1*x2 + x1*w2 + y1*z2 - z1*y2, w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2, w1*w2 - x1*x2 - y1*y2 - z1*z2], -1)


def _apply(q, v):
    p = torch.cat([v, torch.zeros_like(v[..., :1])], -1); c = q * torch.tensor([-1.0, -1.0, -1.0, 1.0])
    return _mul(_mul(q, p), c)[..., :3]


@pytest.fixture(autouse=True)
def _isaac(monkeypatch):
    m = types.ModuleType("isaaclab.utils.math"); m.quat_mul, m.quat_apply, m.quat_conjugate = _mul, _apply, lambda q: q * torch.tensor([-1.0, -1.0, -1.0, 1.0])
    for n in ("isaaclab", "isaaclab.utils"):
        monkeypatch.setitem(sys.modules, n, types.ModuleType(n))
    monkeypatch.setitem(sys.modules, "isaaclab.utils.math", m)


class _Flask:
    def __init__(self, r):
        self.r = r

    @property
    def data(self):
        return types.SimpleNamespace(root_link_pos_w=self.r.pos, root_link_quat_w=self.r.quat)


class Rule:
    """the lab's slot rule in short: what is loose, near and within the seat's window is taken; a snapping seat writes its own pose, another keeps the one it read"""

    def __init__(self, name):
        self.name, self.object_names, self.slot_names, self._holds, self._snap_k = name, ["flask"], ["rbf"], [True], [True]
        self.cfg = types.SimpleNamespace(objects={"flask": {"fits": ["rbf"]}})
        self._seat_tol = torch.tensor([[0.005, 0.010, math.cos(math.radians(10.0))]])
        self.attached, self._ever_held, self.hand = torch.full((1, 1), -1), torch.zeros((1, 1), dtype=torch.bool), False
        self._rel_pos, self._rel_quat, self._snap_q = torch.zeros(1, 1, 3), torch.zeros(1, 1, 4), torch.tensor([[[0.0, 0.0, 0.0, 1.0]]])
        self._objects, self.pos, self.quat, self.writes = [_Flask(self)], torch.zeros(1, 3), torch.tensor([[0.0, 0.0, 0.0, 1.0]]), 0

    def slot_pose_w(self, k):
        return torch.tensor([[0.5, 0.1, 0.96]]), torch.tensor([[0.0, 0.0, 0.0, 1.0]])

    def _anchor_offset(self, k, spec):
        return 0.0

    def _write(self, obj, ids, pos, quat):
        self.pos, self.quat, self.writes = pos.clone(), quat.clone(), self.writes + 1

    def step(self):
        if self.hand:
            self._ever_held[0, 0] = True; self.attached[0, 0] = -1
            return
        sp, sq = self.slot_pose_w(0)
        if int(self.attached[0, 0]) == 0:
            self._write(None, [0], sp if self._snap_k[0] else sp + self._rel_pos[:, 0], sq if self._snap_k[0] else self._rel_quat[:, 0])
            return
        d = self.pos - sp; cos = 1 - 2 * float(self.quat[0, 0] ** 2 + self.quat[0, 1] ** 2)
        t = self._seat_tol[0].tolist()
        if not bool(self._ever_held[0, 0]) or (math.hypot(float(d[0, 0]), float(d[0, 1])) < t[0] and abs(float(d[0, 2])) < t[1] and cos > t[2]):
            self.attached[0, 0] = 0
            self._rel_pos[:, 0], self._rel_quat[:, 0] = d, self.quat
            if self._snap_k[0]:
                self._write(None, [0], sp, sq)

    def set_value(self, info):
        self.attached[0, 0] = 0
        self._write(None, [0], *self.slot_pose_w(0))

    def lay(self, mm, deg):
        a = math.radians(deg) / 2
        self.pos, self.quat = torch.tensor([[0.5 + mm / 1e3, 0.1, 0.96]]), torch.tensor([[0.0, math.sin(a), 0.0, math.cos(a)]])

    def lean(self):
        return round(math.degrees(math.acos(1 - 2 * float(self.quat[0, 0] ** 2 + self.quat[0, 1] ** 2))), 1), round(1e3 * float(self.pos[0, 0] - 0.5), 1)


def _let_go(r, mm, deg):
    r.hand = True; r.step(); r.lay(mm, deg); r.hand = False
    for _ in range(3):
        r.step()
    return int(r.attached[0, 0]) == 0, r.lean()


def test_kept_as_let_go(monkeypatch):
    from rua.host2 import ice_hold as IH

    monkeypatch.setenv("HOST2_ICE_HOLD", "1")
    r = Rule("ring_icebed_A/SlotAttach"); r.attached[0, 0] = 0
    assert IH.install(r) and not IH.install(r)
    r.lay(0, 0); r.step(); assert r.lean() == (0.0, 0.0)                    # what sat there goes on sitting on its seat
    assert _let_go(r, 6.0, 3.6) == (True, (3.6, 6.0))
    assert _let_go(r, 0.0, 8.0) == (True, (8.0, 0.0))
    assert _let_go(r, 5.5, 13.5)[0] is False and _let_go(r, 12.0, 0.0)[0] is False


def test_what_no_hand_held_is_seated(monkeypatch):
    from rua.host2 import ice_hold as IH

    monkeypatch.setenv("HOST2_ICE_HOLD", "1")
    r = Rule("ring_icebed_A/SlotAttach"); IH.install(r); r.lay(4.0, 40.0); r.step(); r.step()
    assert r.lean() == (0.0, 0.0)
    assert _let_go(r, 6.0, 5.0)[1] == (5.0, 6.0)
    r.set_value(types.SimpleNamespace(value={"action": "attach", "object": "flask", "slot": "rbf"}, env_ids=None)); r.step()
    assert r.lean() == (0.0, 0.0)


def test_untouched_elsewhere(monkeypatch):
    from rua.host2 import ice_hold as IH

    r = Rule("ring_icebed_A/SlotAttach"); monkeypatch.setenv("HOST2_ICE_HOLD", "0")
    assert not IH.install(r) and _let_go(r, 6.0, 3.6)[0] is False and _let_go(r, 2.0, 3.0) == (True, (0.0, 0.0))
    monkeypatch.setenv("HOST2_ICE_HOLD", "1")
    r = Rule("ring_hood_pad_R1/SlotAttach"); assert not IH.install(r) and r._snap_k == [True]


def test_it_sinks_onto_the_ice(monkeypatch):
    from rua.host2 import ice_hold as IH

    b = 0.02496
    assert [round(1e3 * IH.lift_m(1e-3 * x, b), 1) for x in (0, 1, 2, 5, 8)] == [0.0, 0.0, 1.3, 4.8, 7.4]
    monkeypatch.setenv("HOST2_ICE_HOLD", "1")
    r = Rule("ring_icebed_A/SlotAttach"); f = {"flask": "x/radleys_rr99070_rbf_50ml/body.usda", "ring_icebed_A": "x/ice_bed_rr99070_half.usda"}
    r.env = types.SimpleNamespace(scene={k: types.SimpleNamespace(cfg=types.SimpleNamespace(spawn=types.SimpleNamespace(usd_path=v))) for k, v in f.items()}); IH.install(r)
    for x, up, want in ((0.0, 8.0, 0.0), (5.0, 9.0, 4.8), (5.0, 3.0, 3.0), (0.0, 0.0, 0.0)):
        r.hand = True; r.step(); r.lay(x, 0.0); r.pos[0, 2] += up / 1e3; r.hand = False
        for _ in range(3):
            r.step()
        assert (round(1e3 * float(r.pos[0, 2] - 0.96), 1), round(1e3 * float(r.pos[0, 0] - 0.5), 1)) == (want, x)
    assert _let_go(r, 0.0, 6.0)[1][0] == 6.0


def test_where_the_ice_pushes_it_it_lies(monkeypatch):
    from rua.host2 import ice_hold as IH

    monkeypatch.setenv("HOST2_ICE_HOLD", "1")
    r = Rule("ring_icebed_A/SlotAttach"); IH.install(r)
    r.hand = True; r.step(); r.lay(5.0, 2.0); r.hand = False; r.step()
    for _ in range(6):                                                        # each step the ice pushes it up 1.5 mm from where it was written, at most to 1.5 mm over the pose of the touch
        r.pos[0, 2] = max(float(r.pos[0, 2]), 0.9615); r.step()
    assert round(1e3 * float(r.pos[0, 2]), 1) == 961.5 and r.lean() == (2.0, 5.0)
    r.pos[0, 2] += 0.002; r.step(); assert round(1e3 * float(r.pos[0, 2]), 1) == 961.5      # later it stays: what pushes then is not the ice settling
    r.hand = True; r.step(); r.lay(5.0, 2.0); r.hand = False; r.step(); r.pos[0, 0] += 0.02; r.step()      # a hand's push in the first steps, 20 mm: it goes back
    assert r.lean() == (2.0, 5.0)


def test_not_out_of_a_closed_hand():
    from rua.host2 import ice_hold as IH

    sa = types.SimpleNamespace(attached=torch.full((1, 2), -1)); st = dict(who=("left",), shut={"left"}, press=True)      # noqa: E702
    w = IH.HandHasIt(sa, ["flask", "other"], 0, lambda n: st["who"], lambda s: "shut" if s in st["shut"] else st.get("else", "opens"), lambda sides, n: st["press"])
    no = torch.zeros((1, 2), dtype=torch.bool)
    ask = lambda grips: w(torch.tensor([["flask" in grips, "other" in grips]]), grips)[0].tolist()      # noqa: E731
    assert w(no, set())[0].tolist() == [False, False]                                       # nobody ever had it
    assert ask({"flask"}) == [True, False]
    assert ask(set()) == [True, False] and ask(set()) == [True, False]                      # the grip does not read, the hand is closed and touches it: the ice waits
    st["press"] = False; assert [ask(set())[0] for _ in range(4)] == [True, True, False, False]      # noqa: E702 (out of the fingers)


def test_taken_as_the_hand_is_told_to_open():
    from rua.host2 import ice_hold as IH

    sa = types.SimpleNamespace(attached=torch.full((1, 1), -1)); st = dict(who=("left",), shut={"left"}, press=True)      # noqa: E702
    w = IH.HandHasIt(sa, ["flask"], 0, lambda n: st["who"], lambda s: "shut" if s in st["shut"] else st.get("else", "opens"), lambda sides, n: st["press"])
    ask = lambda grips: w(torch.tensor([["flask" in grips]]), grips)[0].tolist()[0]      # noqa: E731
    assert ask({"flask"}) and not w.opening
    st["shut"] = {"right"}; assert not ask({"flask"}) and w.opening == {0}      # noqa: E702 (told to open: the fingers still read as a grip, the ice may have it; the other hand's order does not count)
    sa.attached[0, 0] = 0; assert not ask({"flask"}) and not ask(set())      # noqa: E702 (and it keeps it while they come off)
    st["shut"] = {"left"}; assert ask({"flask"}) and not w.opening      # noqa: E702 (closed again: in the hand again)
    st.update(shut=set(), press=False); [ask(set()) for _ in range(3)]; assert not w.had and not w.opening      # noqa: E702
    assert ask({"flask"})                                                                    # a hand that was never told to close (a value between): the lab's own reading, as before


def test_pressing_on_is_no_letting_go(monkeypatch):
    """closed with -1, then pinch at -0.5: a firmer hold; the ice must not take the flask while the hand lifts it"""
    from rua.host2 import ice_hold as IH, not_opened as NO

    wide = {"left": 25.0}; monkeypatch.setattr(NO, "_wide", lambda sess, h: wide[h])      # noqa: E702
    sess = types.SimpleNamespace(shape_cmd={"left": None, "right": None}, hand_told={}, hand_order={}, bs=types.SimpleNamespace(shape={"left": "tip"}),
                                 spec=types.SimpleNamespace(shapes={"tip": {"aperture_max_m": 0.05}, "pinch": {"aperture_max_m": 0.1}, "open": {}}))
    t, k = IH.Told(sess), [0]

    def order(shape, value, c="hand"):
        k[0] += 1
        sess.hand_told = {"left": c}; sess.hand_order = {"left": (shape, value, k[0])}      # noqa: E702
        if c == "hand":
            sess.shape_cmd["left"] = value
        return t("left")

    assert t("left") == "shut"                                                               # held as the step began
    assert order("tip", -1.0) == "shut" and order("pinch", -0.5) == "shut" and order("tip", 0.0) == "shut"      # 25 mm asked of fingers 25 mm apart
    assert order("tip", 0.3) == "opens"
    wide["left"] = 32.5; assert t("left") == "opens"                                         # noqa: E702 (judged once: the fingers have come to where they were told)
    assert order("tip", -0.5) == "shut" and order("tip", 1.0) == "opens" and order("open", None) == "opens"
    assert order(None, None, "fingers") is None

    wide["left"] = 25.0; order("tip", -1.0)      # noqa: E702
    sa = types.SimpleNamespace(attached=torch.full((1, 1), -1)); w = IH.HandHasIt(sa, ["flask"], 0, lambda n: ("left",), t, lambda sides, n: True)      # noqa: E702
    ask = lambda grips: w(torch.tensor([["flask" in grips]]), grips)[0].tolist()[0]          # noqa: E731
    assert ask({"flask"}); order("pinch", -0.5); assert [ask({"flask"}) for _ in range(5)] == [True] * 5 and ask(set()) and not w.opening      # noqa: E702
    order("tip", 1.0); assert not ask({"flask"}) and w.opening == {0}      # noqa: E702
    order(None, None, "fingers"); assert ask({"flask"}) and not w.opening and not w.had      # noqa: E702
