"""HOST2_CAP_TRUE_TURN: a cap that is being screwed on is counted by what the cap itself turns against its container, both ways; run on the lab's own ScrewCap with this body's CapHand."""
from rua import where as WH
import importlib.util
import math
import os
import pathlib
import sys
import types

import numpy as np
import pytest
import torch

from robot_harness.core.paths import setup_chemlab

from rua.tests import needs  # noqa: E402
needs.lab()
setup_chemlab()
from rua.host2 import cap_thread as CT, cap_true as TT, session as SES  # noqa: E402

CAPS = pathlib.Path(f"{WH.SNAPSHOT}/matterix_root/source/matterix/matterix/managers/semantics/primitive_semantics/chemsim/caps.py")


@pytest.fixture(scope="module")
def caps():
    if not CAPS.exists():
        pytest.skip("the lab build of the training is not on this machine")
    pytest.importorskip("isaaclab.utils.math")
    import isaaclab.utils as IU

    tag, was = "lab_true_turn", IU.__dict__.get("configclass")

    class SemanticPredicate:
        def __init__(self, env, cfg=None, parent_asset=None, name=None):
            self.env, self.cfg, self.parent_asset, self.name = env, cfg, parent_asset, name

        def print_status(self, msg):
            pass

    for n, a in {tag: {"__path__": []}, tag + ".semantics": {"SemanticPredicate": SemanticPredicate}, tag + ".semantics_cfg": {"SemanticPredicateCfg": object, "semantic_info": object}, tag + ".ps": {"__path__": []},
                 tag + ".ps.chemsim": {"__path__": [str(CAPS.parent)]}}.items():
        m = types.ModuleType(n)
        m.__dict__.update(a)
        sys.modules[n] = m
    s = importlib.util.spec_from_file_location(tag + ".ps.chemsim.caps", CAPS)
    m = importlib.util.module_from_spec(s)
    sys.modules[s.name] = m
    IU.configclass = lambda c: c
    try:
        s.loader.exec_module(m)
    finally:
        IU.configclass = was
    return m


def rz(d):
    c, s = math.cos(math.radians(d)), math.sin(math.radians(d))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class World:
    """strokes (hand deg, cap deg, container deg, state[, cap mm above its seat]); + = counter-clockwise from above; state g: gripped, t: digits still on it, o: open.  play() -> the count (deg) after each"""

    def __init__(self, caps, true, on=False, up=4.0, need=450.0, count0=0.0, mp=None, **switch):
        S = self
        for k, v in {"TRUE_TURN": true, "NET_TURN": True, "TWO_WAY": False, "LET_GO": True, "HAND_MEMO": False, **switch}.items():
            mp.setattr(SES.CapHand, k, v)
        mp.setenv(TT.ENV, str(int(true)))
        S.hand = S.cap = S.box = 0.0
        S.up, S.state, S.n = up, "o", 0
        t = lambda v: torch.tensor([v], dtype=torch.float32)
        cfg = types.SimpleNamespace(cap="x_cap", seat_pos=(0, 0, 0.1), seat_rot=(0, 0, 0, 1.0), cap_grasp_m=0.01, agent="robot", ee_frame="ee_frame", grasp_radius_m=0.03, grasp_radial_m=None, gripper_closed_m=0.075,
                                    unscrew_rad=math.radians(need), screw_rad=math.radians(need), capture_radial_m=0.02, capture_axial_m=0.03, capture_tilt_rad=math.radians(20), thread_start_m=0.005, initially_on=on,
                                    thread_torque_nm=None, thread_slip_rad_s=0.05, verbose=False)
        data = lambda: types.SimpleNamespace(root_link_pos_w=t([0, 0, 0.0]), root_link_quat_w=t([0, 0, 0, 1.0]), root_link_lin_vel_w=t([0, 0, 0.0]), root_link_ang_vel_w=t([0, 0, 0.0]))
        S.cd, S.bd = data(), data()

        def write(root_pose, env_ids):
            q = root_pose[0, 3:].tolist()
            S.up, S.cap = 1e3 * (float(root_pose[0, 2]) - 0.1), math.degrees(2 * math.atan2(q[2], q[3]))
            S.put()

        sem = S.sem = caps.ScrewCap(types.SimpleNamespace(num_envs=1, device="cpu", step_dt=1 / 12, scene={}), cfg, types.SimpleNamespace(data=S.bd), "x/ScrewCap")
        sem._cap = types.SimpleNamespace(data=S.cd, write_root_link_pose_to_sim_index=write, write_root_link_velocity_to_sim_index=lambda **k: None)

        class Body:
            physics_dt = 1 / 120
            hands = lambda s, b: ["right"]
            grasp_w = lambda s, b, h: np.array([0, 0, 0.11])
            grasp_pose_w = lambda s, b, h: (np.array([0, 0, 0.11]), rz(S.hand), None)
            gripped = lambda s, b, h: "x_cap" if S.state == "g" else None

            def part_forces_w(s, b, h, c):
                return {"thumb": np.array([5.0, 0, 0]), "index": np.array([-5.0, 0, 0])} if S.state == "g" else {"thumb": np.array([0.5, 0, 0])} if S.state == "t" else {}

            def turn_angle(s, b, h, k, R):
                D = rz(S.hand) @ R.T
                return math.atan2(D[1, 0], D[0, 0])

        S.put()
        S.ch = SES.CapHand.for_sem(sem, Body(), object(), S, 0)
        SES.CapHand.install(sem, S.ch, 0)
        sem.twist[0] = math.radians(count0) * (1 if on else -1)
        S.before = sem.__dict__.get("step")
        S.rows = TT.install(types.SimpleNamespace(), [(sem, S.ch)], 0) if true else []

    def put(S):
        q = lambda d: torch.tensor([[0.0, 0.0, math.sin(math.radians(d) / 2), math.cos(math.radians(d) / 2)]], dtype=torch.float32)
        S.cd.root_link_pos_w = torch.tensor([[0, 0, 0.1 + 1e-3 * S.up]], dtype=torch.float32)
        S.cd.root_link_quat_w, S.bd.root_link_quat_w = q(S.cap), q(S.box)

    def play(S, strokes, deg_s=30.0):
        out = []
        for st in strokes:
            h, c, b, S.state = st[:4]
            S.up = st[4] if len(st) > 4 else S.up
            m = max(10, math.ceil(max(abs(h), abs(c), abs(b)) / deg_s * 12) * 10)
            for _ in range(m):
                S.hand, S.cap, S.box, S.n = S.hand + h / m, S.cap + c / m, S.box + b / m, S.n + 1
                S.put()
                S.ch.update()
                if S.n % 10 == 0:
                    S.sem.step()
                    assert "_thread_reaction" not in S.sem.__dict__            # put back after every step
            out.append(S.count())
        return out

    def count(S):
        t = math.degrees(float(S.sem.twist[0]))
        return round(t if bool(S.sem.on[0]) else -t, 1)


def end(caps, mp, strokes, true=True, **k):
    w = World(caps, true, mp=mp, **k)
    r = w.play(strokes)
    TT.uninstall(w.rows)
    assert w.sem.__dict__.get("step") is w.before
    return r[-1]


close = lambda a: pytest.approx(a, abs=2.6)                       # a grip's first lab step (2.5 deg at this speed) counts nothing, now as before


def test_the_closing_way_counts_what_the_cap_turned_and_closes(caps, monkeypatch):
    s = [(-30, -30, 0, "g"), (30, 0, 0, "o")] * 3
    assert end(caps, monkeypatch, s, count0=5) == end(caps, monkeypatch, s, count0=5, true=False) == 87.5
    w = World(caps, True, mp=monkeypatch)
    w.play([(-30, -30, 0, "g"), (30, 0, 0, "o")] * 16)
    assert not bool(w.sem.on[0]) and w.count() == close(440)
    w.play([(-30, -30, 0, "g")])
    assert bool(w.sem.on[0]) and int(w.sem.closed[0]) == 1        # the lab's own test closes it, by the same number


def test_the_opening_way_takes_off_and_never_adds(caps, monkeypatch):
    s = [(-5, -5, 0, "g"), (35, 35, 0, "g"), (-30, 0, 0, "o")] * 12     # the fingers take the cap 5 deg back as they close, then the stroke the wrong way: how run2 was paid
    assert end(caps, monkeypatch, s, count0=5, true=False) == close(35)
    assert end(caps, monkeypatch, s, count0=5) == 0
    w = World(caps, True, mp=monkeypatch, count0=90)
    assert w.play([(30, 30, 0, "g"), (-30, 0, 0, "o")] * 4) == [62.5, 62.5, 35.0, 35.0, 7.5, 7.5, 0.0, 0.0]
    assert float(w.sem.twist[0]) < 0                              # turned back to nothing, not thrown away by the lab (clamps._keep_turn_while_jointed tells the two apart by an exact 0)


def test_a_container_that_turns_along_counts_nothing_either_way(caps, monkeypatch):
    for deg in (30, -30):
        assert end(caps, monkeypatch, [(deg, deg, deg, "g"), (-deg, 0, 0, "o")] * 3, count0=5) == 5
    assert end(caps, monkeypatch, [(30, 30, 30, "g"), (-30, 0, 0, "o")] * 3, count0=5, true=False) == 87.5     # what NET_TURN paid
    assert end(caps, monkeypatch, [(-30, -30, -15, "g"), (30, 0, 0, "o")] * 4, count0=5) == close(60)           # half along: half of it


def test_a_container_turned_under_a_held_cap_counts(caps, monkeypatch):
    assert end(caps, monkeypatch, [(0, 0, 30, "g"), (0, 0, 0, "o")] * 3, count0=5) == 87.5


def test_a_hand_that_slips_over_the_cap_counts_nothing(caps, monkeypatch):
    s = [(-30, 0, 0, "g"), (30, 0, 0, "o")] * 3
    assert end(caps, monkeypatch, s, count0=5) == 5 and end(caps, monkeypatch, s, count0=5, true=False) == 87.5
    assert end(caps, monkeypatch, [(-30, -15, 0, "g"), (30, 0, 0, "o")] * 4, count0=5) == close(60)


def test_to_and_fro_in_one_grip_is_net(caps, monkeypatch):
    assert end(caps, monkeypatch, [(-60, -60, 0, "g"), (20, 20, 0, "g"), (-20, -20, 0, "g"), (20, 20, 0, "g")]) == close(40)
    assert end(caps, monkeypatch, [(-60, -60, 0, "g"), (90, 90, 0, "g"), (-30, -30, 0, "g")]) == close(30)        # not below 0


def test_letting_go_keeps_the_count_and_what_the_fingers_take_along_is_turned(caps, monkeypatch):
    assert end(caps, monkeypatch, [(-30, -30, 0, "g"), (0, 0, 0, "t"), (30, 0, 0, "o")] * 3) == close(82)
    assert end(caps, monkeypatch, [(-30, -30, 0, "g"), (10, 10, 0, "t"), (20, 0, 0, "o")] * 3) == close(52)


def test_a_cap_no_hand_grips_keeps_its_count_whatever_it_does(caps, monkeypatch):
    assert end(caps, monkeypatch, [(0, 300, 0, "o"), (0, -300, 0, "o"), (0, 0, 90, "o")], count0=100) == 100


end2 = lambda *a, **k: end(*a, true=2, **k)                        # HOST2_CAP_TRUE_TURN=2


def test_what_open_fingers_drag_back_is_taken_off(caps, monkeypatch):
    net = pytest.approx(3 * (30 - 10) - 2.5, abs=0.2)          # what the cap has turned on, less the first grip's first step
    assert end2(caps, monkeypatch, [(-30, -30, 0, "g"), (30, 10, 0, "o")] * 3) == net
    assert end2(caps, monkeypatch, [(-30, -30, 0, "g"), (30, 0, -10, "o")] * 3) == net      # the container turned back under it: the same
    assert end2(caps, monkeypatch, [(-30, -30, 0, "g"), (30, 40, 0, "o")] * 3) == 0


def test_what_they_drag_on_only_gives_back(caps, monkeypatch):
    kept = end2(caps, monkeypatch, [(-30, -30, 0, "g"), (30, 0, 0, "o")] * 3)
    assert end2(caps, monkeypatch, [(-30, -30, 0, "g"), (30, -10, 0, "o")] * 3) == kept
    w = World(caps, 2, mp=monkeypatch, count0=100)
    assert w.play([(0, 30, 0, "o"), (0, -20, 0, "o"), (0, -5000, 0, "o"), (0, 5000, 0, "o"), (0, -40, 0, "o"), (0, 0, 90, "o")]) == pytest.approx([72.5, 92.5, 100, 0, 40, 100], abs=0.2)
    w = World(caps, 2, mp=monkeypatch, count0=100)
    assert w.play([(0, 30, 0, "o"), (0, 0, 0, "o", 60.0), (0, -30, 0, "o", 4.0)])[1:] == [0, 0]      # thrown back by the lab: there is nothing to give back any more


def test_a_cap_is_on_only_when_it_has_gone_the_whole_way(caps, monkeypatch):
    w = World(caps, 2, mp=monkeypatch, count0=5)
    s = [(-30, -30, 0, "g"), (30, 5, 0, "o")]                  # a std_cu_1000 and waste_aq_icpe: a little back at every opening
    w.play(s * 17)
    assert not bool(w.sem.on[0]) and w.count() == pytest.approx(5 + 17 * 25 - 2.5, abs=0.2)
    w.play(s * 3)
    assert bool(w.sem.on[0])


def test_the_count_is_never_more_than_what_the_cap_has_turned_on(caps, monkeypatch):
    rng = np.random.default_rng(1223)
    for _ in range(12):
        w, real, box, cap = World(caps, 2, mp=monkeypatch, need=1e5), 0.0, 0.0, 0.0
        for _k in range(14):
            h, c, b = (float(x) for x in rng.integers(-40, 40, 3))
            n = w.play([(h, c, b / 4, str(rng.choice(["g", "g", "o"])))])[-1]
            real = max(0.0, real - (c - b / 4))                # from the thread's start
            assert n <= real + 0.2


def test_two_is_one_where_only_grips_turn_the_cap(caps, monkeypatch):
    for s in ([(-30, -30, 0, "g"), (30, 0, 0, "o")] * 3, [(-30, 0, 0, "g"), (30, 0, 0, "o")] * 3, [(30, 30, 30, "g"), (-30, 0, 0, "o")] * 3, [(-60, -60, 0, "g"), (90, 90, 0, "g"), (-30, -30, 0, "g")],
              [(-30, -30, 0, "g"), (0, 0, 0, "t"), (30, 0, 0, "o")] * 3, [(-30, -30, 0, "g", 6.0), (-30, -30, 0, "g", 12.0)], [(-30, -30, 0, "g", 6.0), (0, 0, 0, "g", 60.0)]):
        assert end2(caps, monkeypatch, s, count0=5) == end(caps, monkeypatch, s, count0=5)
    s, got = [(60, 0, 20, "g"), (-60, 0, 0, "o")] * 14, []     # uncapping
    for v in (True, 2):
        w = World(caps, v, on=True, mp=monkeypatch)
        got.append((w.play(s), w.cap, int(w.sem.opened[0])))
    assert got[0] == got[1] and got[0][2] == 1


def test_which_value_is_which(monkeypatch):
    said = []
    for v, on, net in (("0", False, False), ("1", True, False), ("2", True, True)):
        monkeypatch.setenv(TT.ENV, v)
        said.append(TT.words())
        assert (TT.on(), TT.net()) == (on, net) and not (v != "0" and CT.counts())
    assert said[0] == said[1] and said[2].startswith(said[1]) and "drag the cap back" in said[2]


def test_above_the_thread_nothing_counts_and_what_was_earned_stays(caps, monkeypatch):
    assert end(caps, monkeypatch, [(-30, -30, 0, "g", 12.0)], count0=5) == 5
    assert end(caps, monkeypatch, [(-30, -30, 0, "g", 12.0), (-30, -30, 0, "g", 6.0)]) == close(30)       # lowered in the grip: from there on
    assert end(caps, monkeypatch, [(-30, -30, 0, "g", 6.0), (-30, -30, 0, "g", 12.0)]) == close(30)
    assert end(caps, monkeypatch, [(-30, -30, 0, "g", 6.0), (0, 0, 0, "g", 60.0)]) == 0                    # out of the lab's zone: its own rule, the count starts over


def test_uncapping_is_the_labs_own(caps, monkeypatch):
    for s in ([(60, 0, 0, "g"), (-30, 0, 0, "g"), (60, 0, 0, "g")], [(30, 0, 30, "g"), (-30, 0, 0, "o")] * 3, [(-30, 0, 0, "g"), (30, 0, 0, "o")] * 3, [(60, 0, 20, "g"), (-60, 0, 0, "o")] * 14):
        a = World(caps, False, on=True, mp=monkeypatch)
        ra = a.play(s)
        b = World(caps, True, on=True, mp=monkeypatch)
        assert b.play(s) == ra and bool(a.sem.on[0]) == bool(b.sem.on[0]) and a.cap == b.cap
    assert int(b.sem.opened[0]) == int(a.sem.opened[0]) == 1 and not bool(b.sem.on[0])        # the last one: unscrewed


def test_the_older_switches_do_nothing_beside_it(caps, monkeypatch):
    s = [(-30, -30, 0, "g"), (10, 10, 0, "g"), (20, 0, 0, "o"), (30, 30, 30, "g"), (-30, 0, 0, "o")] * 3
    want = end(caps, monkeypatch, s, count0=5)
    for k in ({"NET_TURN": False}, {"TWO_WAY": True}, {"NET_TURN": False, "TWO_WAY": True}):
        assert end(caps, monkeypatch, s, count0=5, **k) == want
    for v in ("0", "1"):
        monkeypatch.setenv(CT.ENV, v)
        assert CT.on() and not CT.counts()
        assert CT.limit_m(types.SimpleNamespace(), "x", types.SimpleNamespace(thread_start_m=0.005)) == pytest.approx(0.007)
    monkeypatch.setenv(TT.ENV, "0")
    assert CT.on() and CT.counts()
    monkeypatch.setenv(CT.ENV, "0")
    assert not CT.on() and not CT.counts()


def test_beside_the_hold_nothing_is_taken_back_twice(caps, monkeypatch):
    monkeypatch.setenv(CT.HOLD, "1")
    s = [(-60, -60, 0, "g"), (20, 20, 0, "g"), (40, 0, 0, "o")] * 2
    want = end(caps, monkeypatch, s)
    w = World(caps, False, mp=monkeypatch)
    monkeypatch.setenv(TT.ENV, "1")
    monkeypatch.setattr(SES.CapHand, "TRUE_TURN", True)
    inner = types.SimpleNamespace()
    held = CT.install(inner, [(w.sem, w.ch)], 0)
    rows = TT.install(inner, [(w.sem, w.ch)], 0)
    assert len(held) == len(rows) == 1 and not held[0].counts
    assert w.play(s)[-1] == want == close(75)
    TT.uninstall(rows)
    CT.uninstall(held)
    assert w.sem.__dict__.get("step") is w.before


def test_a_lid_without_a_thread_is_left_alone(caps, monkeypatch):
    from rua.host2 import cell_lid

    monkeypatch.setattr(cell_lid, "of", lambda sem: {"lid": 1})
    w = World(caps, True, mp=monkeypatch)
    assert w.rows == [] and w.sem.__dict__.get("step") is w.before


def test_outcome_state_and_reward_read_this_number(caps, monkeypatch):
    from rua.skills.uncap.scene import outcome_count

    w = World(caps, True, mp=monkeypatch, count0=5)
    w.play([(-30, -15, 0, "g"), (0, 0, 0, "g")])
    r = outcome_count(types.SimpleNamespace(P=lambda n: w.sem, env_index=0), "x")
    assert abs(r["cap_count_deg"]) == pytest.approx(w.count(), abs=0.11) and w.count() == close(20) and r["cap_gripped"]


def _texts(monkeypatch, true, kind, on):
    from rua.host2 import cell_lid, manual
    from rua.skills import _facts as F
    from rua.skills.uncap import facts as U

    NS = types.SimpleNamespace
    cfg = NS(cap_grasp_m=0.01, grasp_radius_m=0.019, grasp_radial_m=0.025, unscrew_rad=math.radians(450), screw_rad=math.radians(450), seat_pos=(0, 0, 0.1), capture_radial_m=0.02, capture_axial_m=0.03,
             capture_tilt_rad=math.radians(20), thread_start_m=0.005, thread_torque_nm=None)
    up = np.array([0.0, 0.0, 1.0])
    d = {"n": "bottle", "p": np.zeros(3), "axis": up, "cap": {"on": on, "p": 0.1 * up, "axis": up, "lo": 0.1 * up}}
    sess = NS(inner=NS(pose=lambda n: (np.zeros(3), (0.0, 0.0, 0.0, 1.0)), env_index=0))
    monkeypatch.setattr(cell_lid, "of", lambda pr: None)
    monkeypatch.setattr(F, "at", lambda s, p, *a: "here")
    monkeypatch.setattr(F, "feels_parts", lambda s: True)
    monkeypatch.setenv(TT.ENV, str(int(true)))
    monkeypatch.setattr(SES.CapHand, "TRUE_TURN", true)
    return " ".join(F.thread_lines(sess, d, NS(twist=[0.0]), cfg, kind)), " ".join(manual.cap_rule_lines(cfg)), " ".join(U.count_rule_facts(450.0, 450.0, [], False))


def test_the_words_are_the_rule(monkeypatch):
    for k in (CT.ENV, "HOST2_CAP_TWO_WAY"):
        monkeypatch.delenv(k, raising=False)
    facts, rule, long = _texts(monkeypatch, True, "recap", False)
    assert "what counts is the turn of the cap itself against the container while a hand grips it: clockwise seen from above adds, counter-clockwise takes off again, not below 0" in facts
    assert "a hand's turn on the cap" not in facts and "The turn counts from where the cap sits on the thread, 7 mm or less above its seat" in facts
    assert "the turn of the cap itself against the container" in rule and "that sits on the thread" in rule
    assert "the count is the turn of the CAP itself against the container" in long and "takes nothing off" not in long
    facts, rule, long = _texts(monkeypatch, False, "recap", False)
    assert "The lab counts a hand's turn on the cap while that hand grips it" in facts and "turn of the cap itself" not in facts + rule and "back takes nothing off" in long
    assert _texts(monkeypatch, True, "uncap", True)[0] == _texts(monkeypatch, False, "uncap", True)[0]      # uncapping: not a word changed


def test_the_run_passes_the_switch():
    from rua.rl_lab import fleet

    t = fleet.start_script()                              # host_up.sh; in a frozen version the live repo's (conftest.py)
    assert "HOST2_CAP_TRUE_TURN=${HOST2_CAP_TRUE_TURN:-0}" in t
    assert os.environ.get(TT.ENV, "0") in ("0", "1", "2")
