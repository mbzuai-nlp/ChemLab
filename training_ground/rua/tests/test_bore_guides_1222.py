"""bore_guides: a floor at the seat and four walls that leave the bore free; absent field: nothing."""
from rua.host2.room import bore_guides as BG


def test_boxes_leave_the_bore_free_and_floor_it():
    bs = {n: (c, s) for n, c, s in BG.boxes((1.0, 2.0, 1.21), 0.006, 0.1)}
    c, s = bs.pop("bore_floor")
    assert abs(c[2] + s[2] / 2 - 1.21) < 1e-9 and s[0] > 0.012
    assert len(bs) == 4
    for c, s in bs.values():
        assert abs(c[2] - s[2] / 2 - 1.21) < 1e-9
        k = 0 if abs(c[0] - 1.0) > 1e-9 else 1
        assert abs(abs(c[k] - (1.0, 2.0)[k]) - s[k] / 2 - 0.006) < 1e-9          # its inner face 6 mm from the axis
        assert s[1 - k] >= 0.012 + 2 * s[k] - 1e-9                              # no gap at the corners


def test_absent_field_changes_nothing():
    assert BG.install(None, {"uses": []}, None) == {} and BG.install(None, None, None) == {}


def test_only_places_the_task_uses():
    r = BG.install(None, {"uses": [["a", "u:other", "u"]], "bore_guides": {"u:probe": {"half_width_m": 0.006, "height_m": 0.1}}}, None)
    assert r == {"u:probe": "no item of the task goes there"}
