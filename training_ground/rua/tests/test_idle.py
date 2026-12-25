"""Wake-up and fallback behavior of the CPU room optimizations."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.host2 import fastpaths, idle


@pytest.fixture(autouse=True)
def counters(monkeypatch):
    monkeypatch.setattr(idle, "STATS", dict.fromkeys(idle.STATS, 0))


class Array:
    def __init__(self):
        self.data = np.zeros((1, 2), dtype=np.float32)

    def numpy(self):
        return self.data


class View:
    def __init__(self):
        self.p, self.v, self.writes = Array(), Array(), []

    def get_dof_position_targets(self):
        return self.p

    def get_dof_velocity_targets(self):
        return self.v

    def set_dof_actuation_forces(self, f, ids):
        self.writes.append("force")

    def set_dof_position_targets(self, p, ids):
        self.p.data[:] = p.data
        self.writes.append("position")

    def set_dof_velocity_targets(self, v, ids):
        self.v.data[:] = v.data
        self.writes.append("velocity")


def instrument():
    calls = []
    return NS(root_view=View(), _ALL_INDICES=[0], actuators={"a": NS(is_implicit_model=True)},
              _instantaneous_wrench_composer=NS(active=False, reset=lambda: calls.append("reset")),
              _permanent_wrench_composer=NS(active=False),
              _apply_actuator_model=lambda: calls.append("compute"), calls=calls,
              data=NS(joint_pos=Array(), joint_vel=Array()), _joint_pos_target_sim=Array(),
              _joint_vel_target_sim=Array(), _joint_effort_target_sim=Array())


def test_zero_targets_and_unchanged_positions():
    a = instrument()
    drive = idle.DriveSleep(a, strict=False)
    drive.write()
    drive.write()
    assert a.root_view.writes == ["force", "position", "velocity"]
    assert a.calls == ["reset", "compute"] * 2
    assert idle.STATS["drive_skips"] == 1
    # New command, out-of-band target change, force, nonzero velocity.
    a._joint_pos_target_sim.data[0, 0] = .01
    drive.write()
    a.root_view.p.data[0, 0] = 0
    drive.write()
    assert a.root_view.p.data[0, 0] == np.float32(.01)
    for target in (a._joint_effort_target_sim, a._joint_vel_target_sim):
        target.data[:] = .1
        drive.write()
        drive.write()
        target.data[:] = 0
        drive.write()
    assert idle.STATS["drive_skips"] == 1
    a.actuators["a"] = NS(is_implicit_model=False)
    assert not drive.ready()


def test_strict_and_failed_read():
    a = instrument()
    drive = idle.DriveSleep(a, strict=True)
    drive.write()
    a.data.joint_vel.data[:] = 1e-15
    drive.write()
    a.data.joint_vel.data[:] = 0
    a.data.joint_pos.data[:] = 1e-15
    drive.write()
    assert idle.STATS["drive_skips"] == 0
    a.data.joint_pos.data[:] = 0
    drive.write()
    assert idle.STATS["drive_skips"] == 1
    a.root_view.get_dof_position_targets = None
    drive.write()
    assert not drive.ready()
    assert len(a.root_view.writes) == 12 and len(a.calls) == 10


def test_external_force_bypasses_drive_sleep():
    class Asset:
        def write_data_to_sim(self):
            self.calls.append("full")

    a = Asset()
    a.__dict__.update(vars(instrument()))
    drive = idle.DriveSleep(a, strict=False)
    gated = fastpaths.Cadence._gated(NS(flag={"on": False}), a, drive)
    gated()
    gated()
    a._permanent_wrench_composer.active = True
    gated()
    assert a.calls[-1] == "full"
    a._permanent_wrench_composer.active = False
    gated()
    assert len(a.root_view.writes) == 6


@pytest.mark.parametrize("shadow", [True, False])
def test_room_wakes_before_follow_rule(shadow):
    pose = np.zeros((5, 7), np.float32)
    st = {key: np.zeros(5) for key in ("eps", "r", "still", "flag")}
    st.update(p=pose[:, :3].copy(), u=np.zeros((5, 3)))
    called = []

    def step():
        called.append(True)
        moved = (pose[:, :3] != st["p"]).any(axis=1)
        st["flag"][moved] = True
        st["p"][moved] = pose[moved, :3]
        st["still"] = np.where(moved, 0, st["still"] + 1)

    follow = NS(st=st, view=NS(get_transforms=lambda: pose), carrier=np.zeros(5), seat=st["p"].copy(), after_step=step)
    update = idle.RestingRoom(follow, shadow)
    update()
    update()
    assert len(called) == 1 + int(shadow)
    follow.carrier[0] = -1
    update()
    assert len(called) == 2 + int(shadow)
    pose[2, 0] = 1e-9
    update()
    assert st["flag"][2] and st["still"][2] == 0
    update()
    assert len(called) == 4 + int(shadow)
    assert idle.STATS["follow_mismatches"] == 0
    assert idle.STATS["follow_compared"] == int(shadow)


def test_unknown_room_keeps_original_follow():
    original = lambda: None
    hook = NS(follow=NS(after_step=original))
    assert not idle.install_follow(NS(), hook, "1")
    assert hook.follow.after_step is original


def test_hit_cache_only_reuses_paths(monkeypatch):
    import sys
    from rua.host2 import scene, session

    # Exclude unrelated contacts and the floor before looking up colliders.
    # Both orientations of the same pair contribute to the same total.
    names = {1: "/body/link", 2: "/bench", 3: "/bench/top", 4: "/solid_floor", 5: "/shelf"}
    reads = []

    def decode(i):
        reads.append(i)
        return names[i]

    def contact(a, b, c0, c1, offset):
        return NS(actor0=a, actor1=b, collider0=c0, collider1=c1,
                  contact_data_offset=offset, num_contact_data=1)

    heads = [contact(2, 5, -1, -1, 0), contact(1, 4, -1, -1, 0),
             contact(1, 2, -1, 3, 0), contact(2, 1, 3, -1, 1)]
    data = [NS(impulse=[v, 0, 0], position=[0, v, 0], separation=-.002) for v in (1, 2)]
    interface = NS(get_contact_report=lambda: (heads, data))
    monkeypatch.setitem(sys.modules, "omni.physx", NS(get_physx_simulation_interface=lambda: interface))
    monkeypatch.setitem(sys.modules, "pxr", NS(PhysicsSchemaTools=NS(intToSdfPath=decode)))
    monkeypatch.setitem(scene.STATE, "spawn", ["/body"])
    monkeypatch.setattr(scene, "env_origin", lambda _: np.zeros(3))
    s = NS(inner=None, ad=NS(physics_dt=.1), _key_of_path=lambda p: p, _contact_paths={})
    hits = session.TwoHandSession._hits
    row, = hits(s, skip_floor=True)
    assert row["other_collider"] == "/bench/top" and row["force_n"] == 30
    assert sorted(reads) == sorted(names)
    reads.clear()
    data[1].impulse[0], data[1].position[1] = 4, 7
    row, = hits(s, skip_floor=True)
    assert not reads and row["force_n"] == 50 and row["at_env"] == [0, 7, 0]
    s._contact_paths = None
    assert hits(s, skip_floor=True) == [row]
