"""the diffractometer's standing place (rua/bodies/unitree_g1d_dex3/stands.json rows behind HOST2_XRD_STAND; stands.walk for the automatic walk)."""
from rua.host2.labtask import stands as ST

B, U, T = "unitree_g1d_dex3", "rigaku_miniflex600_external_cooling", "l6_lab3_calcination"


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("HOST2_XRD_STAND", raising=False)
    assert ST.walk(B, U, T) is None
    assert ST.find(B, "place", "xrd_holder_1", U + ":sample", T) is None


def test_on_the_walk_ends_left_of_the_leaf(monkeypatch):
    monkeypatch.setenv("HOST2_XRD_STAND", "1")
    assert ST.walk(B, U, T) == (-0.30, 0.06)
    assert ST.walk(B, U, "l6_lab3_cuo_reduction") == (-0.30, 0.06)
    assert ST.walk(B, U, "l6_lab1_gc_monitored_ester") is None            # lab 3 only
    assert ST.walk(B, "nabertherm_l9", T) is None                         # no other station


def test_on_place_and_pick_begin_there(monkeypatch):
    monkeypatch.setenv("HOST2_XRD_STAND", "1")
    monkeypatch.delenv("HOST2_XRD_STAGE", raising=False)
    for cls in ("pick", "place"):
        e = ST.find(B, cls, "xrd_holder_1", U + ":sample", T)
        assert e is not None and e["right"] == [-0.30, 0.06] and e["left"] == [-0.30, 0.06]
    assert ST.find(B, "place", "crucible_1", U + ":sample", T) is None


def test_no_other_row_is_a_walk_row(monkeypatch):
    monkeypatch.setenv("HOST2_XRD_STAND", "1")
    assert [e["places"] for e in ST.table(B) if "base" in e["verbs"] and e.get("env") == "HOST2_XRD_STAND"] == [[U]]            # lab 4's fridge has one of its own


def _port(held="xrd_holder_1_n"):
    from types import SimpleNamespace as NS

    ad = NS(name=B, HANDS=("left", "right"), gripped=lambda bs, h: held if h == "left" else None, holding=lambda bs, h: None,
            frame_from_front=lambda ox, oy, u, v, f, d: (ox + v, oy + u))
    inner = NS(scene=NS(containers={"xrd_holder_1": "xrd_holder_1_n"}), where=lambda n: ({"instrument": U, "slot": "sample"}, "", {}))
    return NS(_inner=lambda: inner, SC=NS(STATE={"adapter": ad}), body=[None])


def test_with_the_lengthwise_stage_the_hand_begins_nearer_but_only_where_the_leaf_leaves_room(monkeypatch):
    """HOST2_XRD_STAGE=1: the place and the pick at the stage begin at u -0.09 (from -0.30 the hand does not reach the channel), and only when the lab's
    shapes leave that place free (the door leaf wide open): else nothing is done and the verb begins where the body stands."""
    from rua.host2.labtask import stand_clear as SC_

    monkeypatch.setenv("HOST2_XRD_STAND", "1")
    monkeypatch.setenv("HOST2_XRD_STAGE", "1")
    e = ST.find(B, "place", "xrd_holder_1", U + ":sample", T)
    assert e["if_free"] is True and e["left"] == [-0.09, 0.04] and "right" not in e and e["first"] == "left"
    assert ST.walk(B, U, T) == (-0.30, 0.06)                                           # the walk's own row is not this one
    went, st = [], {"origin_xy": (1.0, 2.0), "direction_xy": (0.0, 1.0), "facing_yaw": 0.0}
    monkeypatch.setattr(SC_, "stand_at", lambda port, station, st, u, v, info: went.append((u, v)) or dict(info, placed=True))
    row = {"verb_class": "place", "item": "xrd_holder_1", "target": U + ":sample", "task": T}
    asked = []
    monkeypatch.setattr(SC_, "_shapes_free", lambda port, x, y, f: asked.append((round(x, 3), round(y, 3))) or False)
    r = ST.begin(_port(), row, U, st)
    assert went == [] and "not free" in r["stays"] and asked == [(1.04, 1.91)]         # the leaf stands there: the body is not set into it
    monkeypatch.setattr(SC_, "_shapes_free", lambda port, x, y, f: True)
    r = ST.begin(_port(), row, U, st)
    assert went == [(-0.09, 0.04)] and r["placed"] and r["hand"] == "left"
    went.clear()                                                                       # the pick out of the stage (empty hands): the same place
    r = ST.begin(_port(held=None), {"verb_class": "pick", "item": "xrd_holder_1", "task": T}, U, st)
    assert went == [(-0.09, 0.04)] and r["hand"] == "left"
