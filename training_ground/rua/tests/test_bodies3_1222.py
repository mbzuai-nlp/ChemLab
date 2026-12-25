"""instrument parts and gas lines in a lab room, the parts that need no simulator (the helper's net state of the lines, the
inventories' switches, the judge's hand rules on a stand-in body, the rows and their evidence)."""
import json
import math
import sys
import types
from pathlib import Path

import numpy as np

from rua.host2.labtask import assist as A
from rua.host2.room import plug2 as P2

R = Path(__file__).resolve().parents[1]
CKPT = R.parents[1]          # the folder beside the repo (evidence paths start there)


def inv(task):
    return json.loads((R / "host2/room/inventories" / f"{task}.json").read_text())


def test_helper_keeps_the_last_state_of_each_line():
    n = A.net([{"verb_class": "connect", "args": ["cyl:outlet", "mfc:inlet"]}, {"verb_class": "disconnect", "args": ["mfc:inlet"]},
               {"verb_class": "connect", "args": ["mfc:outlet", "tf1:gas_inlet"]}, {"verb_class": "press", "instrument": "x", "gesture": {"key": "k"}}])
    assert n["lines"] == {"cyl:outlet": True, "mfc:inlet": False, "mfc:outlet": True, "tf1:gas_inlet": True}
    assert A.net([{"verb_class": "pick", "item": "a"}])["lines"] == {}


def test_tube_ends_only_where_the_task_plugs_a_line():
    on = {p.stem for p in (R / "host2/room/inventories").glob("l6_*.json") if json.loads(p.read_text()).get("tube_ends")}
    assert on == {"l6_lab5_parr_hydrogenation", "l6_lab5_parr_hydrogenation.reactor", "l6_lab3_cuo_reduction"}        # .reactor: the same task, its pads at the reactor


def test_lab4_has_nmr_tube_6_and_whole_rows_only():
    """Tube 6 (front row, R6) is in; the rear row's tubes 7 .. 10 are all in or all out (an earlier check takes them out: a hand in the front row meets their caps)."""
    add = inv("l6_lab4_sensitiser_qc_photoox")["add"]
    got = {k: v["location"]["position"] for k, v in add.items() if k.startswith("nmr_tube_")}
    six = {f"nmr_tube_{n}": f"R{n}" for n in range(1, 7)}
    assert {k: got.get(k) for k in six} == six
    assert set(got) - set(six) in (set(), {f"nmr_tube_{n}" for n in range(7, 11)})


def test_quaternion_helpers_agree():
    for q in ((0.0, 0.0, 0.0, 1.0), (0.5, -0.5, 0.5, 0.5), (0.0, 0.7071068, 0.0, 0.7071068), (1.0, 0.0, 0.0, 0.0)):
        Rm = P2._rot(q)
        assert np.allclose(Rm @ Rm.T, np.eye(3), atol=1e-6)
        q2 = P2._quat(Rm)
        assert np.allclose(P2._rot(q2), Rm, atol=1e-6)
    assert np.allclose(P2._rot(P2._qmul((0.0, 0.0, math.sin(0.3), math.cos(0.3)), (0.0, 0.0, math.sin(0.2), math.cos(0.2))))[:2, :2],
                       [[math.cos(1.0), -math.sin(1.0)], [math.sin(1.0), math.cos(1.0)]], atol=1e-6)


class _PAS:
    """Stand-in of the build's plugin_acts_stub: what the judge's hooks touch."""
    GRIP_W_TOL_M = 0.0015
    UNSEAT_M = 0.020

    class SPEC:
        STUB = {"tube_od_m": 0.003175, "tube_len_m": 0.06, "nut_hex_af_m": 0.01111, "nut_len_m": 0.0119, "mass_kg": 0.0081}
        SEAT_TOL = {"axial_m": 0.002, "lateral_m": 0.0015, "angle_deg": 5.0}

    PORTS = {"i:in": ("i", "link", (0, 0, 0), (0, 1, 0))}

    def __init__(self):
        self.state, self.grip, self.err, self.log = {}, {}, {"along_m": 0.001, "across_m": 0.001, "angle_deg": 1.0}, []

    def _state(self, ex):
        return self.state

    def begin(self, ex):
        pass

    def gripped(self, ex, n):
        return n in self.grip

    def _grip_off(self, ex, n):
        self.grip.pop(n, None)

    def seat_error(self, ex, n, p):
        return dict(self.err)

    def seated_ok(self, e):
        T = self.SPEC.SEAT_TOL
        return abs(e["along_m"]) <= T["axial_m"] and e["across_m"] <= T["lateral_m"] and e["angle_deg"] <= T["angle_deg"]

    def _joint_on(self, ex, n, iid, p):
        self.log.append(("thread", n, p))
        return "/thread"

    def _joint_off(self, path):
        self.log.append(("thread_off", path))


class _Body:
    def __init__(self):
        self.g, self.w = {"left": None, "right": None}, {"left": 0.17, "right": 0.17}


class _Ad:
    def hands(self, bs):
        return ("left", "right")

    def gripped(self, bs, h):
        return bs.g[h]

    def opening(self, bs, h):
        return bs.w[h]


def _judge(monkeypatch, verb="connect", on=True):
    pas = _PAS()
    pkg, sub = types.ModuleType("matterix_tasks"), types.ModuleType("matterix_tasks.chemlab_embodied")
    pkg.chemlab_embodied, sub.plugin_acts_stub = sub, pas
    for k, v in (("matterix_tasks", pkg), ("matterix_tasks.chemlab_embodied", sub), ("matterix_tasks.chemlab_embodied.plugin_acts_stub", pas)):
        monkeypatch.setitem(sys.modules, k, v)
    from rua.isaac import plugin_rua as PR

    monkeypatch.setattr(PR, "physical_ends", lambda inner, verb, args, plan=None: ["i:in"])
    monkeypatch.setattr(PR, "all_ports", lambda inner: ["i:in"])
    scene = types.SimpleNamespace(stub_homes={"stub_a": {"station": "s", "home": (0.0, 0.0, 0.9)}}, instruments={"i": None})
    sess = types.SimpleNamespace(inner=types.SimpleNamespace(scene=scene), ad=_Ad(), bs=_Body())
    monkeypatch.setattr(P2, "enabled", lambda: on)
    j = P2.make(sess, verb, ["x:outlet", "i:in"], None)
    monkeypatch.setattr(j, "_joint", lambda hand, n: pas.grip.__setitem__(n, "/grip"), raising=False)
    return j, pas, sess.bs


def test_hold_wants_two_fingers_on_the_tube_at_its_width(monkeypatch):
    j, pas, bs = _judge(monkeypatch)
    bs.g["right"], bs.w["right"] = "stub_a", 0.0111           # closed on the nut: no hold
    j.sample()
    assert j.in_hand == {} and j.events[-1]["event"] == "touch_no_hold"
    bs.w["right"] = 0.0031                                    # on the 3.2 mm tube
    j.sample()
    assert j.in_hand == {"right": "stub_a"} and j.events[-1]["event"] == "held" and pas.grip == {"stub_a": "/grip"}
    bs.g["right"], bs.w["right"] = None, 0.0045               # the contact flickers, the hand has not opened (+ 1.4 mm): still held
    j.sample()
    assert j.in_hand == {"right": "stub_a"}


def test_opening_the_hand_seats_within_the_builds_tolerance_only(monkeypatch):
    j, pas, bs = _judge(monkeypatch)
    bs.g["right"], bs.w["right"] = "stub_a", 0.0031
    j.sample()
    bs.w["right"] = 0.040                                     # the hand opened at the port
    j.sample()
    assert j.in_hand == {} and pas.state["stub_a"]["seated"] == "i:in" and ("thread", "stub_a", "i:in") in pas.log and pas.grip == {}
    j2, pas2, bs2 = _judge(monkeypatch)
    pas2.err = {"along_m": 0.001, "across_m": 0.002, "angle_deg": 1.0}      # 2 mm beside the port: let go, not seated
    bs2.g["left"], bs2.w["left"] = "stub_a", 0.0031
    j2.sample()
    bs2.w["left"] = 0.040
    j2.sample()
    assert not (pas2.state.get("stub_a") or {}).get("seated") and j2.events[-1].get("let_go") and pas2.grip == {}


def test_a_gripped_seated_tube_end_is_off_its_thread(monkeypatch):
    j, pas, bs = _judge(monkeypatch, "disconnect")
    pas.state["stub_a"] = {"seated": "i:in", "joint": "/thread"}
    bs.g["right"], bs.w["right"] = "stub_a", 0.0036
    j.sample()
    assert ("thread_off", "/thread") in pas.log and j.events[-1]["thread_off"] == "i:in" and pas.state["stub_a"]["unthreaded_from"] == "i:in"
    pas.err = {"along_m": 0.005, "across_m": 0.001, "angle_deg": 1.0}       # opened 5 mm out (< 20 mm): the thread holds it again
    bs.w["right"] = 0.040
    j.sample()
    assert pas.state["stub_a"]["seated"] == "i:in" and j.events[-1].get("rethreaded")


def test_rows_of_the_parr_lines_and_vessel_carry_their_verdicts():
    rows = json.loads((R / "rl_lab/doable/unitree_g1d_dex3.json").read_text())
    for key in ("connect|cyl_n2_rb:outlet|parr_4591_vessel:gas_in", "disconnect|parr_4591_vessel:gas_in|*", "pipette|*|parr_4591_vessel", "pipette|parr_4591_vessel|*",
                "pick|nmr_tube_6|nmr_tube_rack|l6_lab4_sensitiser*"):
        r = rows[key]
        assert r["state"] == "shown" and r["calls"] and r["sim_s"] and r["wall_s"]
        f = CKPT / r["evidence"]
        if f.exists():                                         # the evidence folder is not part of a copy of the repo
            assert (json.loads(f.read_text())["verdict"].get("readout") or {}).get("code") == "OK"


def test_switch_off_leaves_the_builds_judge_and_the_parked_tube_ends(monkeypatch):
    from rua.host2.room import carrier as CR
    from rua.host2.room import parts as RP

    monkeypatch.setitem(CR.STATE, "inv", {"tube_ends": True})
    monkeypatch.setenv(P2.ENV, "0")
    assert P2.enabled() is False and P2.place(None, None) == {} and P2.set_lines(None, {"i:in": True}) == {}
    monkeypatch.setenv(P2.ENV, "1")
    assert P2.enabled() is True
    monkeypatch.setitem(CR.STATE, "inv", {})
    assert P2.enabled() is False                                   # a task that plugs no line
    j, _pas, _bs = _judge(monkeypatch, on=False)
    assert type(j).__name__ == "Plain" and j.sample() is None and not hasattr(type(j), "on_close_hand")       # the build's judge as it was (its hooks are not read from a hand)
    bs = _bs; bs.g["right"], bs.w["right"] = "stub_a", 0.0031
    j.sample()
    assert _pas.grip == {} and not getattr(j, "in_hand", {})   # a hand on a tube end changes nothing
    monkeypatch.setenv(RP.ENV, "0")
    assert RP.install(None) == {} and RP.item(None, "parr_4591_vessel") is None


def test_lab3_line_rows_follow_the_alicat_stand():
    """The lab 3 gas lines are done by hand only with the Alicat on its stand (HOST2_GAS_CAGE covering lab3): the rows say impossible while the
    launcher's default leaves lab 3 as shipped, and name the verbs done with the stand."""
    import re

    rows = json.loads((R / "rl_lab/doable/unitree_g1d_dex3.json").read_text())
    m = re.search(r"HOST2_GAS_CAGE=\$\{HOST2_GAS_CAGE:-([^}]*)\}", (R / "rl_lab/host_up.sh").read_text())
    stand = bool(m) and (m.group(1) == "1" or "lab3" in m.group(1))
    if stand:
        assert rows["connect|cyl_*:outlet|alicat_mc_1slpm_rev6:inlet"]["state"] == "shown" and "connect|*|*|l6_lab3_*" not in rows
        from rua.tests.start_default import fitted

        assert rows["connect|carbolite_tf1_12_60_300:gas_outlet|hood_exhaust:in"]["state"] == ("shown" if fitted("HOST2_HOOD_FITTING") else "impossible")      # the exhaust needs the hood's fitting too
    else:
        for key in ("connect|*|*|l6_lab3_*", "disconnect|*|*|l6_lab3_*"):
            assert rows[key]["state"] == "impossible" and "k 45, 46, 56, 77" in rows[key]["note"]
