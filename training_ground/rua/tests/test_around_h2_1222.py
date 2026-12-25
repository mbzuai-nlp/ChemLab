"""12-22: the way finder on the second body (rua/bodies/unitree_h2plus/around.py and the calls of its session), without a simulator: the body's own session on its URDF
model, every joint exactly at its target after a control step, in a made-up room of boxes."""
import math

import numpy as np
import pytest

pytest.importorskip("warp")
pytest.importorskip("rua.bodies.unitree_h2plus.model.kin")
SM = pytest.importorskip("rua.bodies.unitree_h2plus.session")
from rua.bodies._twohand import contract as C  # noqa: E402
from rua.bodies._twohand import roomshapes as RS  # noqa: E402
from rua.bodies.unitree_h2plus import around as AW, spec as S  # noqa: E402

R_REF = SM.R_REF


def box(name, body, xyz, size):
    m = np.eye(4)
    m[3, :3] = xyz
    m[0, 0], m[1, 1], m[2, 2] = size
    return (name, body, "Cube", {"axis": 2, "r": 0.0, "h": 0.0, "a": 0.5}, m)


class _Body(SM.Session):
    """The session with a model instead of a simulator."""

    def start(self, rows=()):
        self.names = list(self.M.movable) + list(SM.HOLD_JOINTS)
        self.rnames = [n for n in self.names if n not in SM.HOLD_JOINTS]
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.hold_ids = [self.idx[n] for n in SM.HOLD_JOINTS]
        self.bodies = list(self.M.order)
        self.bidx = {n: i for i, n in enumerate(self.bodies)}
        self.lim = np.array([self.M.limits.get(n, (-1e9, 1e9)) for n in self.names])
        self.waist = list(S.WAIST_JOINTS)
        self.arm = {s: [f"{s}_{j}_joint" for j in S.ARM_JOINTS] for s in C.HANDS}
        self.leg = {s: [f"{s}_{j}_joint" for j in SM.kin.LEG] for s in C.HANDS}
        self.fing = {s: [f"{s}_{k}" for k in S.FINGER_LIMIT_RAD] for s in C.HANDS}
        self.q_cmd, self.qd_cmd = np.zeros(len(self.names)), np.zeros(len(self.names))
        for s in C.HANDS:
            self.q_cmd[[self.idx[n] for n in self.arm[s]]] = self._carry_arm(s)
        self.q_cmd[self.hold_ids] = self._hold_q()
        self.onames, self.net = [], np.zeros((1, 3))
        self.gripped, self.holding = {s: None for s in C.HANDS}, {s: None for s in C.HANDS}
        self.fext = {s: np.zeros(3) for s in C.HANDS}
        self.name_of_path, self.lines, self.went = None, [], []
        self.log = self.lines.append
        room = RS.RoomShapes.of_rows(list(rows), (), [], ())
        self._finder = AW.AR.Finder(AW.body_of(self.M), lambda: room, name=lambda p: p.split("/")[-1], log=self.log)
        self._tick()
        self.foot0 = {s: self._body_b(f"{s}_ankle_pitch_link")[1].copy() for s in C.HANDS}
        return self

    def _tick(self, roots=None, watch=None, sub=None, until=None):
        if roots is not None:
            self.q_cmd[self.hold_ids] = roots[-1]
        self.q, self.qd, self.hit, self.hit_info = self.q_cmd.copy(), np.zeros(len(self.names)), None, {}
        self.grow, self.n_sub = {s: 0.0 for s in C.HANDS}, S.SUBSTEPS
        T = self.M.fk({n: self.q[self.idx[n]] for n in self.rnames})
        Rp, pb = self._pelvis_R(), self._pelvis_b()
        self.pose = np.array([[*(pb + Rp @ T[n][1][0]), *SM.R_quat(Rp @ T[n][0][0])] for n in self.bodies])
        self.sim_t += S.CONTROL_DT_S
        self.went.append(self.q.copy())

    def _watch0(self, leave=()):
        return {"_body": {"peak": 0.0}}

    def _com_b(self):
        return self._com_model(self.q)

    def _pelvis_hold(self):
        return None

    def _finger_contact(self, side):
        return {f: False for f in S.FINGERS}

    def _grip_load(self, side):
        return 0.0

    def observe(self):
        return {}

    def least(self, joints, but=(), own=False):
        """The least distance of the robot to the room (own: of its solid parts to each other) over everything it did."""
        f, W = self._finder, np.array(self.went)[::2]
        mv, sc = f.picture(joints, AW.qdict(self), AW.root_w(self))
        D = sc.pairs(W[:, [self.idx[n] for n in joints]])
        if own:
            for i, l in enumerate(sc.links):
                D[:, i, [k for k in range(sc.n) if not (sc.own[k] and AW.solid(l, sc.ids[k]))]] = 1.0
        else:
            D[:, :, sc.own] = 1.0
        return float(D.min())


@pytest.fixture
def body(monkeypatch):
    monkeypatch.setenv("HOST2_MOVE_AROUND", "1")
    return lambda *rows: _Body(None, None, "/World/Robot", objects={}, stations={}).start(rows)


def go(s, hand, xyz, **kw):
    s.went.clear()
    return s.act(dict({"control": "move", "hand": hand, "xyz": list(xyz), "yaw_deg": 0, "pitch_deg": 30, "roll_deg": 0}, **kw))["outcome"]


A, B = (0.42, -0.42, 1.12), (0.42, -0.05, 1.12)


def test_a_free_way_is_gone_as_before(body, monkeypatch):
    s = body(box("/r/bench", -1, (0.75, 0.0, 0.45), (0.60, 2.0, 0.80)))
    o = go(s, "right", A)
    assert o["status"] == "reached" and "path" not in o and not s.lines
    o1 = go(s, "right", B)
    end = s.q.copy()
    monkeypatch.setenv("HOST2_MOVE_AROUND", "0")
    s2 = body()
    go(s2, "right", A), go(s2, "right", B)
    assert o1["status"] == "reached" and np.abs(end - s2.q).max() < 1e-9


def test_a_wall_between_two_places_is_gone_around(body):
    s = body(box("/r/post", -1, (0.50, -0.235, 1.10), (0.30, 0.03, 0.40)))
    assert go(s, "right", A)["status"] == "reached"
    o = go(s, "right", B)
    assert o["status"] == "reached" and o["path"] == "around" and o["went_around"] == ["post"] and o["extra_m"] > 0.03 and "went around post" in o["message"], o
    assert o["pos_err_mm"] <= S.POS_TOL_M * 1e3 and s.least(s.waist + s.arm["right"]) > 0.0
    go(s, "right", A)
    o = go(s, "right", B, path="straight")
    assert o["status"] == "reached" and "went_around" not in o and s.least(s.waist + s.arm["right"]) < -0.02
    o = go(s, "right", A, push_n=20)
    assert "went_around" not in o


def test_a_goal_inside_the_bench_ends_clear_of_it(body):
    s = body(box("/r/bench", -1, (0.75, 0.0, 0.55), (0.80, 2.0, 0.80)))
    go(s, "right", (0.42, -0.2, 1.15))
    o = go(s, "right", (0.42, -0.2, 0.93))
    assert o["status"] == "stopped" and o["reason"] == "goal_inside" and o["goal_inside"]["thing"] == "bench", o
    assert o["goal_inside"]["part"].startswith("right_hand_") and s.least(s.waist + s.arm["right"]) > 0.0


def test_the_other_hand_is_solid_and_gone_around(body, monkeypatch):
    def cross(solid):
        s = body()
        s._finder.b["solid"] = AW.solid if solid else None
        assert go(s, "left", (0.48, 0.0, 1.16), use="arm")["status"] == "reached" and go(s, "right", (0.41, -0.21, 1.14), use="arm")["status"] == "reached"
        o = go(s, "right", (0.57, -0.04, 1.39), use="arm")
        return o, s.least(s.arm["right"], own=True)
    (o0, d0), (o1, d1) = cross(False), cross(True)
    assert o0["status"] == "reached" and "path" not in o0 and d0 < -0.01, (o0, d0)      # through the left thumb
    assert o1["status"] == "reached" and o1["path"] == "around" and o1["went_around"] == ["the left hand"] and d1 > 0.0, (o1, d1)


def test_tuck_out_of_a_box_goes_out_as_the_hand_came_in(body):
    hood = [box("/r/hood_top", -1, (0.85, -0.2, 1.62), (0.70, 1.2, 0.04)), box("/r/sash", -1, (0.48, -0.2, 1.62), (0.02, 1.2, 0.30)), box("/r/hood_floor", -1, (0.85, -0.2, 0.86), (0.90, 1.2, 0.04))]
    s = body(*hood)
    go(s, "right", (0.40, -0.25, 1.20), yaw_deg=0, pitch_deg=20)
    o = go(s, "right", (0.72, -0.25, 1.25), yaw_deg=0, pitch_deg=20)
    assert o["status"] == "reached", o
    s.went.clear()
    o = s.act({"control": "tuck", "hand": "right"})["outcome"]
    assert o["status"] == "reached" and s.least(s.arm["right"]) > -0.002, o


def test_the_waist_turns_back_past_a_post(body):
    s = body(box("/r/post", -1, (0.42, -0.62, 1.20), (0.04, 0.04, 1.2)))
    o = s.act({"control": "posture", "turn_deg": 0, "lean_deg": 5})["outcome"]
    assert o["status"] == "reached" and "path" not in o


def test_a_place_the_straight_solve_does_not_reach_is_reached_with_another_elbow(body, monkeypatch):
    """(210 random hand poses: the straight solve misses 2 of the 138 the arm reaches; both are reached this way.)"""
    s = body(box("/r/bench", -1, (0.75, 0.0, 0.45), (0.60, 2.0, 0.80)))

    def none(*a, **k):
        raise SM.Refused("IK_UNREACHABLE", "no joint solution")
    monkeypatch.setattr(s, "_check_goal", none)
    o = go(s, "right", (0.45, -0.2, 1.2))
    assert o["status"] == "reached" and o["path"] == "joint" and o["pos_err_mm"] <= S.POS_TOL_M * 1e3 and o["rot_err_deg"] <= S.ROT_TOL_DEG and not s.lines, (o, s.lines)
    assert go(s, "right", (1.45, -0.2, 1.2))["reason"] == "IK_UNREACHABLE"
    assert go(s, "right", (0.45, -0.1, 1.2), path="straight")["reason"] == "IK_UNREACHABLE"


def test_the_parts_have_names_a_reader_knows():
    assert AW.part_name("right_hand_C_MC") == "right_hand_palm" and AW.part_name("left_index_PP") == "left_hand_index"
    assert AW.part_name("left_elbow_link") == "left_forearm" and AW.part_name("torso_link") == "torso" and AW.part_name("held bottle_1") == "held bottle_1"


def test_the_adapter_asks_the_finder(body):
    s = body(box("/r/bench", -1, (0.75, 0.0, 0.55), (0.80, 2.0, 0.80)))
    H = SM.euler_H(0, 30, 0)
    q = AW.arm_at(s, "right", (0.42, -0.2, 1.10), H @ R_REF)
    assert set(q) == set(s.waist + s.arm["right"])
    qq = s.q_cmd.copy()
    qq[[s.idx[n] for n in q]] = list(q.values())
    p, R, _ = s._hand_model("right", qq, S.GRASP_POINT["right"])
    assert np.linalg.norm(p - [0.42, -0.2, 1.10]) < 2e-3 and math.degrees(np.linalg.norm(SM.log_R(R @ (H @ R_REF).T))) < 0.6
    assert AW.arm_at(s, "right", (1.6, -0.2, 1.10), H @ R_REF) is None


def test_what_the_scene_asks_of_the_hand(body):
    """bodies.HandBody.openings / reaches / arms_in: low over a bench this hand stands clear only wide open (its fingertips go down as they close)."""
    from rua.host2.bodies import H2Plus

    ad = H2Plus()
    s = body(box("/r/bench", -1, (0.75, 0.0, 0.45), (0.80, 2.0, 0.90)))
    R = SM.euler_H(0, 30, 0)
    free = ad.openings(s, "right", {"tripod": ((0.45, -0.2, 1.20), R), "pinch": ((0.45, -0.2, 1.20), R)})
    assert free == {k: [1e-3 * v for v in ad.TRIED_MM[k]] for k in ("tripod", "pinch")}
    low = ad.openings(s, "right", {"tripod": ((0.45, -0.2, 0.94), R)})["tripod"]
    assert low and max(low) == 1e-3 * ad.TRIED_MM["tripod"][-1] and min(low) > 0.06 and ad.openings(s, "right", {"tripod": ((0.45, -0.2, 0.90), R)}) == {"tripod": []}
    assert ad.openings(s, "right", {"tripod": ((1.5, -0.2, 1.2), R)}) == {} and not ad.reaches(s, "right", (1.5, -0.2, 1.2), R) and ad.reaches(s, "right", (0.45, -0.2, 1.2), R)
    assert ad.open_words("pinch", [0.04, 0.06]) == "pinch open 40 to 60 mm (value -0.51 to -0.27)"
    assert all(ad.TRIED_MM[k][-1] == round(1e3 * S.APERTURE_TABLE[k][0]) for k in ad.TRIED_MM)
    go(s, "right", (0.5, -0.2, 1.2))
    n, said = ad.arms_in(s)
    assert n > 0 and said.startswith("arms in reached") and s.tucked()[0]


def test_the_manual_says_how_it_goes_around(monkeypatch):
    from rua.bodies.unitree_h2plus import manual as M

    monkeypatch.setenv("HOST2_MOVE_AROUND", "0")
    off = M.short("pick")["robot"]
    monkeypatch.setenv("HOST2_MOVE_AROUND", "1")
    on = M.short("pick")["robot"]
    assert "nothing is planned around obstacles" in off and "the arm goes around it when a way is found" in on and "a posture that only turns or leans the waist" in on
    assert "goal_inside" in M.short("pick")["controls"]["move"] and "column" not in on and "{" not in on.replace("{link, object, at}", "")
