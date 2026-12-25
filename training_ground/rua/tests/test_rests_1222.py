"""rua/host2/room/rests.py: the pure parts - sizes, where the column stands, the raised point of rest, the switch, the two inventories."""
import json
import math
import os
import types

import pytest

from rua.host2.room import rests as RS

INV = os.path.join(os.path.dirname(RS.__file__), "inventories")


def _t(key, rest):
    return types.SimpleNamespace(key=key, rest_w=tuple(rest))


def test_sizes_are_the_products():
    assert RS.height("column_20") == pytest.approx(0.020) and RS.height("column_15x10") == pytest.approx(0.010)
    for k in RS.KINDS.values():
        la, lb, h = (round(1e3 * v) for v in k["blocks"][0][2:])
        assert sorted(int(x) for x in k["size_mm"].split(" x ")) == sorted((la, lb, h))


def test_column_stands_under_the_middle_whatever_the_yaw():
    for yaw in (0.0, math.pi / 2, 1.0):
        (name, c, s, y), = RS.boxes("column_15x10", (1.0, 2.0, 0.9), yaw)
        assert c == pytest.approx((1.0, 2.0, 0.905)) and s == (0.015, 0.010, 0.010) and y == yaw


def test_raise_once_in_every_target_object_of_the_place():
    t, other = _t("p:P4", (1.0, 2.0, 0.9)), _t("p:P3", (1.2, 2.0, 0.9))
    start, cached = _t("p:P4", (1.0, 2.0, 0.9)), _t("p:P4", (1.0, 2.0, 0.9))
    sc = types.SimpleNamespace(start_targets={"boat_1": start}, _target_cache={"a": cached, "b": [other, t]})
    assert RS._raise(sc, t, "boat_1", "p:P4", 0.01) == pytest.approx((1.0, 2.0, 0.9))
    assert RS._raise(sc, t, "boat_1", "p:P4", 0.01) == pytest.approx((1.0, 2.0, 0.9))          # a second open: not raised again, the same foot
    assert [round(x.rest_w[2], 4) for x in (t, start, cached, other)] == [0.91, 0.91, 0.91, 0.9]


def test_switch_off_or_no_field_changes_nothing(monkeypatch):
    inner = types.SimpleNamespace()
    monkeypatch.setenv(RS.ENV, "0")
    assert RS.install(inner, {"rests": {"p:P4": {"item": "boat_1", "kind": "column_15x10"}}}, None, stage=object()) == {}
    monkeypatch.setenv(RS.ENV, "1")
    assert RS.install(inner, {}, None, stage=object()) == {} and RS.facts("p:P4") is None


def test_inventories_name_known_kinds_and_only_their_own_item():
    for task, want in (("l6_lab3_cuo_reduction", {"solid_tray:S7", "analysis_pad:P4", "ws_furnace:P4"}), ("l6_lab3_calcination", {"solid_tray:S7", "analysis_pad:P4"})):
        inv = json.load(open(os.path.join(INV, task + ".json")))
        assert set(inv["rests"]) == want
        for key, w in inv["rests"].items():
            assert w["kind"] in RS.KINDS and w["item"] in inv["items"]
            users = {u[0] for u in inv.get("uses") or [] if u[1] == key}
            assert users <= {w["item"]}, (task, key, users)                # nothing else of the task stands at a place with a rest
