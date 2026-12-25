"""room/standing.py: what the start stands on a body it made is kept until the physics has that body, then checked."""
import importlib

import pytest

STD = importlib.import_module("rua.host2.room.standing")


class World:
    """A plate stood at z 0.92 on a column the physics takes in after `late` ticks; awake things fall 1 mm a tick onto z 0.90 without it."""

    def __init__(self, late, drift=0.0):
        self.t, self.late, self.drift = 0, late, drift
        self.p = {"plate": ([0.0, 0.0, 0.92], [0.0, 0.0, 0.0, 1.0]), "vial": ([1.0, 0.0, 0.90], [0.0, 0.0, 0.0, 1.0])}
        self.writes = 0

    def step(self, n):
        for _ in range(n):
            self.t += 1
            if self.t <= self.late:
                p, q = self.p["plate"]
                self.p["plate"] = ([p[0], p[1], max(0.90, p[2] - 0.001)], q)
            p, q = self.p["vial"]
            self.p["vial"] = ([p[0] + self.drift, p[1], p[2]], q)

    def pose(self, n):
        return [list(self.p[n][0]), list(self.p[n][1])]

    def write(self, n, p, q):
        self.writes += 1
        self.p[n] = (list(p), list(q))

    def known(self, path, c):
        return self.t >= self.late


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    STD.STATE["want"] = []
    monkeypatch.delenv("HOST2_START_CHECK", raising=False)


def test_nothing_named_no_tick():
    w = World(5)
    assert STD.settle(None, w.step, w.pose, w.write, w.known) == {} and w.t == 0


def test_kept_until_the_body_is_there_then_it_stands():
    w = World(7)
    STD.expect("plate", "rests solid_tray:S7", [("/World/rua_rests/solid_tray_S7/column_0", (0.0, 0.0, 0.91))])
    r = STD.settle(None, w.step, w.pose, w.write, w.known)
    assert r["ok"] and r["stood"] == 1 and r["held_ticks"] == 7 and r["fell"] == [] and w.pose("plate")[0][2] == pytest.approx(0.92)
    assert STD.STATE["want"] == []


def test_a_body_that_never_comes_is_said_loud():
    w = World(10 ** 6)
    STD.expect("plate", "rests solid_tray:S7", [("/World/rua_rests/solid_tray_S7/column_0", (0.0, 0.0, 0.91))])
    r = STD.settle(None, w.step, w.pose, w.write, w.known)
    assert not r["ok"] and r["held_ticks"] == STD.HOLD_MAX and r["fell"][0]["item"] == "plate" and r["fell"][0]["mm"] == pytest.approx(20.0)
    assert r["bodies_the_physics_does_not_have"] == ["/World/rua_rests/solid_tray_S7/column_0"]


def test_no_scene_query_holds_the_full_count():
    w = World(3)
    STD.expect("plate", "rests", [("/c", (0.0, 0.0, 0.91))])
    r = STD.settle(None, w.step, w.pose, w.write, lambda p, c: None)
    assert r["held_ticks"] == STD.HOLD_MAX and not r["asked_the_physics"] and r["fell"] == []


def test_every_container_is_looked_at_with_the_setting(monkeypatch):
    monkeypatch.setenv("HOST2_START_CHECK", "1")
    w = World(0, drift=0.001)
    r = STD.settle(None, w.step, w.pose, w.write, w.known, others=["vial"])
    assert r["stood"] == 0 and r["held_ticks"] == 0 and r["others_looked_at"] == 1 and not r["ok"]
    assert r["moved"] == [{"item": "vial", "mm": pytest.approx(20.0), "deg": 0.0}]


def test_where_the_install_stood_it_counts_not_what_is_read_back():
    w = World(4)
    w.p["plate"] = ([0.0, 0.0, 0.90], [0.0, 0.0, 0.0, 1.0])          # the physics has thrown the lift away already
    STD.expect("plate", "rests", [("/c", (0.0, 0.0, 0.91))], at=((0.0, 0.0, 0.92), (0.0, 0.0, 0.0, 1.0)))
    r = STD.settle(None, w.step, w.pose, w.write, w.known)
    assert r["ok"] and w.pose("plate")[0][2] == pytest.approx(0.92)
