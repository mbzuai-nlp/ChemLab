"""HOST2_NEAR_FELT (rua/bodies/unitree_g1d_dex3/near_felt.py, rua/host2/near_things.py): a vessel beside the way that begins to go over ends the motion, as the step's own one does."""
import math
import types

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import near_felt as NF, thing_felt as TF
from rua.host2 import near_things as NT, step_session as SS


class Ses:
    """made-up readings: the step's bottle, two vials beside it, two arms"""
    felt, felt_near = "bottle", ("bottle", "vial", "tube")

    def __init__(self, held=None, digits=None, **lean):
        self.obj_names = ["rack", "bottle", "bottle_cap", "vial", "vial_cap", "tube", "tool"]
        self.at = {"bottle": (0.0, 0.0), "vial": (0.09, 0.0), "tube": (0.0, 0.5)}
        self.sense_links = {"left": ["left_hand_index_1_link"], "right": ["right_hand_thumb_2_link", "right_hand_index_1_link"]}
        self.si = {l: n for n, l in enumerate(x for v in self.sense_links.values() for x in v)}
        self.q, self.tgt, self.steps, self.lean = np.zeros(4), np.zeros(4), 0, dict(lean)
        self.f, self.held, self.digits, self.hand = np.zeros((3, 7, 3)), held or {}, digits or {}, {"left": [0.0, 0.4, 0.95], "right": [0.0, 0.0, 0.95]}

    f_raw = property(lambda s: (None, s.f, None))
    gripped = holding = lambda s, side: s.held.get(side)
    _digits_on = lambda s, side: s.digits.get(side, {})
    touching = lambda s, side: []
    to_action = lambda s, p: np.asarray(p)
    grip_centre = lambda s, side: s.hand[side]

    def see(self, m, frames=2):
        """what the motion hears within so many camera frames"""
        for _ in range(frames):
            r = TF.look(self, m)
            if r is not None:
                return r

    def _step(self, n):
        self.steps += n

    def felt_pose(self, k):
        n = self.obj_names[k]
        a = math.radians(self.lean.get(n, 0.0))
        return np.array([*self.at.get(n, (5.0, 5.0)), 0.9]), np.array([math.sin(a), 0.0, math.cos(a)])


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv(TF.ENV, "1")
    monkeypatch.setenv(NF.ENV, "1")


def test_off_is_as_before(monkeypatch):
    monkeypatch.setenv(TF.ENV, "1")
    monkeypatch.setenv(NF.ENV, "0")
    s = Ses()
    m = TF.start(s)
    assert "near" not in m and TF.start(s, "right") is None and TF.start(Ses({"right": "bottle"})) is None            # a closing hand feels nothing, a hand that has the thing neither
    s.lean["vial"] = 60.0
    assert s.see(m) is None and TF.finger_pace(s, dict(m, p=np.array([9.0, 0, 0])), "right") == 1.0
    monkeypatch.setenv(TF.ENV, "0")
    monkeypatch.setenv(NF.ENV, "1")
    assert TF.start(s) is None and NT.names(types.SimpleNamespace()) == ()                                               # only together with the first rule


def test_a_vial_leaned_by_the_tool_in_the_hand(on):
    s = Ses({"right": "tool"})
    m = TF.start(s)
    s.lean["vial"] = 4.0
    s.q[:] = 0.1
    assert s.see(m) is None
    s.lean["vial"], s.q = 5.5, np.full(4, 0.2)
    assert TF.look(s, m) is None                                               # seen in this frame, acted on in the next
    msg, f = TF.look(s, m)
    assert f["contact_with"] == "vial" and f["contact_by"] == "right" and f["contact_on"] == "held tool" and f["felt"]["deg"] == 5.5
    line = SS.say({"control": "move", "hand": "right", "xyz": [0, 0, 1]}, dict(f, control="move", status="stopped", reason="contact", message=msg, went_back=True, hands={"right": {"xyz": [0, 0, 1]}}))
    assert "tool in the right hand met vial at [0.090, 0.000, 0.900]" in line and "which no hand holds: it has moved 0 mm and leaned" in line and "the motion ended there and went back to the touch" in line, line
    assert TF.on_it(m, f) and not TF.on_it(m, dict(f, contact_with="bottle_x"))
    s.tgt[:] = 9.0
    assert TF.back(s, m, [0, 1, 2, 3]) and np.allclose(s.tgt, 0.1) and s.steps >= TF.BACK_STEPS                         # to where it began to lean


def test_looked_at_at_the_cameras_rate(on):
    s = Ses()
    s.dt = 1.0 / 240.0
    m = TF.start(s)
    s.lean["vial"], n = 6.0, 0
    while s.see(m, 1) is None:
        n += 1
    assert m["near"]["every"] == 8 and n == 15                                 # the second frame


def test_a_link_that_touches_it_is_named(on):
    s = Ses()
    m = TF.start(s)
    s.f[s.si["right_hand_index_1_link"], s.obj_names.index("vial")] = [0.2, 0, 0]
    s.lean["vial"] = 6.0
    f = s.see(m)[1]
    assert f["contact_on"] == "hand_index_1" and f["contact_force_n"] == 0.2


def test_the_own_one_goes_by_its_own_rule_and_is_no_neighbour(on):
    s = Ses()
    m = TF.start(s)
    assert m["n"] == "bottle" and m["near"]["n"] == ["vial", "tube"]
    s.lean["bottle"] = 30.0                                                    # it goes over and nobody touched it: thing_felt.py's business
    assert s.see(m) is None


def test_who_is_not_felt(on):
    assert NF.start(Ses({"left": "vial_cap"}), "bottle")["n"] == ["tube"]                   # in a hand
    assert NF.start(Ses(vial=25.0), "bottle")["n"] == ["tube"]                              # lies or leans on something
    s = Ses()
    s.felt_near = ()
    assert NF.start(s, "bottle") is None


def test_a_vessel_that_leans_and_comes_upright_was_pushed_by_nobody(on):
    s = Ses(vial=9.0)
    m = TF.start(s)
    s.lean["vial"] = 0.0
    assert s.see(m) is None


def test_between_the_fingers_it_goes_along(on):
    s = Ses()
    m = TF.start(s)
    s.digits = {"right": {"thumb": "vial", "index": "vial"}}
    s.lean["vial"] = 12.0
    assert s.see(m) is None
    s.digits = {}
    s.lean["vial"] = 14.0
    assert s.see(m) is None                                                    # and stays its business to the motion's end


def test_an_arm_that_is_meant_to_push(on):
    s = Ses()
    m = TF.start(s)
    m["skip"] = ("right",)
    s.f[s.si["right_hand_index_1_link"], s.obj_names.index("vial")] = [0.2, 0, 0]
    s.lean["vial"] = 9.0
    assert s.see(m) is None


def test_a_closing_hand(on):
    s = Ses()
    m = TF.start(s, "right")
    assert m["n"] is None and m["near"]["n"] == ["vial", "tube"] and TF.finger_pace(s, m, "right") == 1.0                # the vial 90 mm off the fingers' point
    s.lean["vial"] = 6.0
    assert s.see(m)[1]["contact_with"] == "vial"
    s = Ses()
    s.hand["right"] = [0.05, 0.0, 0.95]                                        # it closes on the vial (40 mm)
    assert TF.start(s, "right")["near"]["n"] == ["tube"]
    s.hand["right"] = [0.02, 0.0, 0.95]                                        # 70 mm from it
    m = TF.start(s, "right")
    assert m["near"]["n"] == ["vial", "tube"] and TF.finger_pace(s, m, "right") == TF.FINGER_SLOW


def test_the_body_s_own_readings_agree(monkeypatch):
    """the vectors of many things at once are those of kin.quat_to_mat"""
    from rua.bodies.unitree_g1d_dex3 import kin as KM
    rng = np.random.default_rng(1)
    q = rng.normal(size=(5, 4))
    q /= np.linalg.norm(q, axis=1)[:, None]
    T = np.concatenate([rng.normal(size=(5, 3)), q], 1)
    s = types.SimpleNamespace(rv_obj=types.SimpleNamespace(get_transforms=lambda: T), _rperm=np.arange(5))
    monkeypatch.setattr(NF.sys.modules[type(s).__module__], "_np", np.asarray, raising=False)
    p, up = NF._poses(s, [3, 1])
    assert np.allclose(p, T[[3, 1], :3]) and np.allclose(up, [KM.quat_to_mat(q[k])[:, 2] for k in (3, 1)])


def test_the_host_s_names(on, monkeypatch):
    from rua.isaac import checks as CH, observe as OB
    from rua.skills import _facts as F
    where = {"a": [0.0, 0.0, 0.9], "far": [3.0, 0.0, 0.9], "lying": [0.1, 0.0, 0.9], "held": [0.2, 0.0, 0.9], "in_rack": [0.3, 0.0, 0.9], "litre": [0.4, 0.0, 0.9], "broken": [0.5, 0, 0.9]}
    asked = []

    def item(sess, cid):
        asked.append(cid)
        assert cid != "broken"
        return dict(r=0.05 if cid == "litre" else 0.006, base=[0, 0, 0], top=[0, 0, 0.1], cap=None, n=cid)
    inner = types.SimpleNamespace(scene=types.SimpleNamespace(containers={k: None for k in where}), pose=lambda n: (where[n], [0, 0, 0, 1]), tilt_deg=lambda q: 0.0, held=lambda n: n == "held")
    real = inner.pose
    inner.tilt_deg = lambda q: 90.0 if q[0] else 0.0
    inner.pose = lambda n: (real(n)[0], [float(n == "lying"), 0, 0, 1])
    monkeypatch.setattr(CH, "scene_name", lambda i, c: c)
    monkeypatch.setattr(OB, "env_origin", lambda i: [0.0, 0.0, 0.0])
    monkeypatch.setattr(F, "item", item)
    monkeypatch.setattr(F, "holder_top", lambda sess, b, t, r, skip: {"name": "rack"} if skip[0] == "in_rack" else None)
    sess = types.SimpleNamespace(inner=inner, bs=types.SimpleNamespace(root_p=[0.0, 0.0, 0.0]))
    NT.tell(sess)
    assert sess.bs.felt_near == ("a", "litre") and asked == ["a", "in_rack", "litre", "broken"]
    asked.clear()
    where["in_rack"] = [0.35, 0.0, 0.9]
    assert NT.names(sess) == ("a", "litre") and asked == ["in_rack", "broken"]                                          # looked at once per place


def test_the_manual(monkeypatch):
    monkeypatch.setenv(TF.ENV, "1")
    monkeypatch.setenv(NF.ENV, "0")
    a = TF.manual()
    assert TF.manual(near=True) == a
    monkeypatch.setenv(NF.ENV, "1")
    b = TF.manual(near=True)
    assert "has tilted the thing this step works on, or any other vessel of the task that stands free (for these a hand that closes, too), by 5 deg" in b and TF.manual() == a      # the other body's hand feels none
