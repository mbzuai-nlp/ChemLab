"""12-23: what sits in a part goes along when the helper sets that part (rua/host2/labtask/part_riders.py, HOST2_RIDERS_ALONG).  Seen in every whole answer with the spray dryer or the turning
block: the vessel / the syringes counted as touched by the body in all five tries, the robot left 0.2 m further back; once the vessel came off its port and the next walk was judged a knock."""
import sys
import types

import pytest

from rua.host2.labtask import assist as AS, part_riders as PR



def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)


def qapply(q, v):
    return qmul(qmul(q, (*v, 0.0)), (-q[0], -q[1], -q[2], q[3]))[:3]


LOW, UP, BESIDE = [1.0, 0.0, 0.95], [1.0, 0.0, 1.0], [1.1, 0.0, 1.0]


class _Room:
    """A vessel held by a slide, a flask beside it, and a robot that knocks the flask over from 0.05 m on nearer when `clumsy`."""

    def __init__(self, clumsy=False, held=True):
        import torch

        self.torch, self.clumsy, self.slide, self.backs, self.log = torch, clumsy, 0.0, [], []
        self.at = {"vessel": list(UP), "vessel_cap": list(UP), "flask": list(BESIDE)}
        pred = types.SimpleNamespace(object_names=["vessel", "flask"], attached=torch.tensor([[0 if held else -1, -1]]))
        objs = {n: None for n in self.at}
        scene = types.SimpleNamespace(rigid_objects=objs, env_origins=[[0.0, 0.0, 0.0]])
        outer = self

        class Scene(types.SimpleNamespace):
            def __getitem__(_s, n):  # noqa: N805
                return types.SimpleNamespace(data=types.SimpleNamespace(root_link_pose_w=torch.tensor([outer.at[n] + [0.0, 0.0, 0.0, 1.0]])))
        self.inner = types.SimpleNamespace(env_index=0, dt=0.01, station=None, hold=self.hold, scene=types.SimpleNamespace(containers={}), env=types.SimpleNamespace(
            scene=Scene(**vars(scene)), semantic_manager=types.SimpleNamespace(full_semantic_predicates={"dryer/SlotAttach": pred, "other/SlotAttach": pred})))
        ad = types.SimpleNamespace(v_default=0.5, frame_from_front=lambda x, y, u, v, yaw, d: (x - v, y), place=lambda bs, x, y, z, yaw, st: self.backs.append(round(0.5 - x, 2)))
        st = {"origin_xy": [1.0, 0.0], "direction_xy": [0.0, 1.0], "facing_yaw": 0.0}
        self.port = types.SimpleNamespace(_inner=lambda: self.inner, body=[None, None, "dryer"], SC=types.SimpleNamespace(
            STATE={"adapter": ad}, stations=lambda _i: {"dryer": st}, env_origin=lambda _i: [0.0, 0.0, 0.0]))

    def hold(self, _s):
        for n in ("vessel", "vessel_cap"):
            self.at[n] = [1.0, 0.0, 1.0 - self.slide]
        if self.clumsy and self.backs and self.backs[-1] < 0.05:
            self.at["flask"] = [1.1, 0.0, 0.9]


def _open(monkeypatch, room, snap=None):
    class Hold:
        def __init__(self, _p):
            pass
        __enter__ = lambda s: s  # noqa: E731
        __exit__ = lambda s, *a: False  # noqa: E731

    def set_door(_p, spec):
        room.slide = spec["to"]
        return {"ok": True, "unit": "dryer", "joints": {"slide": spec["to"]}, "_ids": [0], "_vals": [spec["to"]], "_art": None}

    def write(_i, n, p, q):
        room.log.append(n)
        room.at[n] = list(p)
    net = {"station": "dryer", "doors": {("dryer", "slide"): {"to": 0.05}}, "own": [], "valves": {}, "lines": {}, "items": {}, "caps": {}, "held": None}
    god = types.SimpleNamespace(_write_pose=write), None, types.SimpleNamespace(_detach=lambda *a: [], _seat=lambda *a: None)
    for n, f in dict(_Hold=Hold, set_door=set_door, net=lambda _s: net, hands_hold=lambda _p: [], _how=lambda *a: "", _god=lambda: god, doors_off=lambda *a: [], _riding=lambda *a: set(),
                     _parts=lambda _i: [], ready_pose=lambda _p: {"arrival": "ready"}, doors_again=lambda *a: None, verify=lambda _p, _n, out, _h: {"done": True}).items():
        monkeypatch.setattr(AS, n, f)
    monkeypatch.setenv(AS.DOORS_FIRST, "1")
    monkeypatch.delenv("HOST2_SET_INTO", raising=False)
    return AS._apply(room.port, [{"verb_class": "door"}], snap, None, 0.2)


def test_off_the_vessel_counts_as_touched_and_the_robot_stands_back(monkeypatch):
    monkeypatch.delenv(PR.ENV, raising=False)
    out = _open(monkeypatch, _Room())
    assert out["body"]["back_m"] == 0.2 and "vessel" in out["body"]["touched"]["0.00"] and "riders" not in out


def test_on_the_vessel_goes_along_and_the_robot_stands_at_its_place(monkeypatch):
    monkeypatch.setenv(PR.ENV, "1")
    room = _Room()
    out = _open(monkeypatch, room)
    assert out["body"]["back_m"] == 0.0 and "touched" not in out["body"] and set(out["riders"]) == {"vessel", "vessel_cap"} and out["riders"]["vessel"][0] == 50.0
    assert room.at["vessel"] == LOW and room.log == [] and room.backs == [0.2, 0.0]           # the part moves while the body is out of its way


def test_on_after_a_try_what_the_part_carries_is_not_put_back_but_the_rest_is(monkeypatch):
    monkeypatch.setenv(PR.ENV, "1")
    room = _Room()
    snap = {"poses": {n: p + [0.0, 0.0, 0.0, 1.0] for n, p in room.at.items()}, "parts": {}}
    room.at["flask"] = [1.3, 0.1, 0.9]                          # the model's own try had knocked it over
    out = _open(monkeypatch, room, snap)
    assert room.at["flask"] == pytest.approx(BESIDE) and room.at["vessel"] == LOW and out["put_back"]["items"] == [] and room.log == ["flask"] and "vessel" in snap["poses"]


def test_on_what_the_body_touches_is_still_seen(monkeypatch):
    monkeypatch.setenv(PR.ENV, "1")
    room = _Room(clumsy=True)
    out = _open(monkeypatch, room)
    assert out["body"]["touched"] == {"0.00": ["flask"]} and out["body"]["back_m"] == 0.05 and room.at["flask"] == pytest.approx(BESIDE)


def test_on_a_thing_no_place_of_the_instrument_holds_is_no_rider(monkeypatch):
    monkeypatch.setenv(PR.ENV, "1")
    room = _Room(held=False)
    assert PR.held_by(room.inner, {"dryer"}) == set() and _open(monkeypatch, room)["riders"] == {}


@pytest.mark.parametrize("snap,riders,left", [(None, {"a": 1}, None), ({"poses": {"a": 1, "b": 2}, "parts": {}}, {"a": [50.0, 0.0]}, {"b": 2}), ({"poses": {"a": 1}}, {}, {"a": 1})])
def test_the_snapshot_without_the_riders(snap, riders, left):
    got = PR.without(snap, riders)
    assert (got and got["poses"]) == left


def test_what_hangs_by_a_ports_joint_is_set_with_the_part_in_the_same_instant(monkeypatch):
    """The slide goes 50 mm down and turns by 90 deg: the vessel 0.1 m beside its link goes round with it, before any step of the simulator; what is not joined stays."""
    import torch

    for n in ("matterix_tasks", "matterix_tasks.chemlab_embodied"):          # the build's quaternion helpers without the simulator's packages
        monkeypatch.setitem(sys.modules, n, types.ModuleType(n))
    reach = types.ModuleType("matterix_tasks.chemlab_embodied.reach")
    reach.qmul, reach.qapply = qmul, qapply
    monkeypatch.setitem(sys.modules, reach.__name__, reach)
    link = {"now": [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]}
    at, log = {"vessel": [1.1, 0.0, 0.9, 0.0, 0.0, 0.0, 1.0], "vessel_cap": [1.1, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], "flask": [1.3, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]}, []

    class Scene:
        rigid_objects, env_origins = {n: None for n in at}, [[0.0, 0.0, 0.0]]

        def __getitem__(self, n):
            return types.SimpleNamespace(data=types.SimpleNamespace(body_link_pose_w=torch.tensor([[[0.0] * 7, link["now"]]]))) if n == "dryer" else types.SimpleNamespace(
                data=types.SimpleNamespace(root_link_pose_w=torch.tensor([at[n]])))
    inner = types.SimpleNamespace(env_index=0, env=types.SimpleNamespace(scene=Scene(), semantic_manager=None), hold=lambda s: log.append("step"),
                                  _mount_joints=types.SimpleNamespace(on={"vessel": {"iid": "dryer", "slot": "port", "_body": 1}}),
                                  _room_bores={"write0": lambda _i, n, p, q: (log.append(n), at.__setitem__(n, [*p, *q]))})
    was = PR.joined(inner)
    link["now"] = [1.0, 0.0, 0.95, 0.0, 0.0, 0.7071068, 0.7071068]
    got = PR.go_along(types.SimpleNamespace(_inner=lambda: inner), {("dryer", "slide"): {"ok": True, "unit": "dryer"}}, was)
    assert log[:3] == ["vessel", "vessel_cap", "step"] and "flask" not in log
    assert at["vessel"][:3] == pytest.approx([1.0, 0.1, 0.85], abs=1e-5) and at["vessel"][3:] == pytest.approx([0.0, 0.0, 0.7071, 0.7071], abs=1e-3)
    assert set(got) == {"vessel", "vessel_cap"} and got["vessel"][1] == pytest.approx(90.0, abs=0.2)
    assert PR.set_along(inner, PR.joined(inner)) == []           # the part has not moved: nothing is written


def test_the_builds_joint_at_a_moving_slot_counts_as_a_ports_does():
    """The cartridge in the turning block (occupant_follow): its joint lets go when it is 30 mm out, and it was 71 mm out at every setting of the block."""
    occ = types.SimpleNamespace(slots=[{"iid": "other", "body": 9}, {"iid": "pump", "body": 3}], joints={"cartridge": {"slot": 1, "on": True}, "tube": {"slot": 1, "on": False}})
    inner = types.SimpleNamespace(env_index=0, env=types.SimpleNamespace(semantic_manager=None), _occ=occ, _mount_joints=types.SimpleNamespace(on={"syringe": {"iid": "pump", "_body": 4}}))
    assert PR._fixed(inner) == {"cartridge": {"iid": "pump", "_body": 3}, "syringe": {"iid": "pump", "_body": 4}}
    assert PR.held_by(inner, {"pump"}) == {"cartridge", "cartridge_cap", "syringe", "syringe_cap"} and PR.held_by(inner, {"dryer"}) == set()
