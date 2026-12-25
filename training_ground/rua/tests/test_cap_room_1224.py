"""HOST2_CAP_ROOM (rua/skills/_cap_room.py): the turns in which a hand has room round a loose cap; HOST2_CAP_SPOTS (rua/skills/_cap_spots.py): free spots for the cap of an uncap."""
import inspect
import re
from types import SimpleNamespace as NS

import numpy as np

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.host2 import hand_words as HW
from rua.skills import _cap_room as CO, _cap_spots as CS, _facts as F, _levels as LV

CAP = [0.475, 0.082, 0.9135]


def scene(monkeypatch, clear, thing="pad_hood_pad_P4", knows=True, on=False):
    asked = []

    def look(bs, h, shape, open_m):
        def hand(X, R):
            got = []
            for x, r in zip(X, R):
                p = HW.shift(list(x), HW.quat(r), C.of_hand(C.grip_from_point(shape), h))
                yaw = int(round(np.degrees(np.arctan2(r[1][0], r[0][0]))))
                asked.append((h, shape, round(open_m, 4), [round(v, 3) for v in p], yaw))
                got.append(bool(clear(h, yaw, open_m)))
            return got
        return NS(hand=hand, whole=lambda x, r: True) if knows else None
    def so(bs, h, x, r, s, o):
        yaw = int(round(np.degrees(np.arctan2(r[1][0], r[0][0]))))
        shut = o < 0.058                                                                                # closed on the cap: the cap itself is in the picture
        return {"room": clear(h, yaw, o) and not shut, "part": f"{h}_hand_index_1_link", "thing": "m_cap" if shut and clear(h, yaw, o) else thing, "mm": 7.0}
    ad = NS(stand_look=look, stands_so=so)
    k = dict(lo=0.900, hi=0.927, wide=0.058, level=0.900, rim=None, on=on)
    monkeypatch.setattr(F, "closing", lambda s: C)
    monkeypatch.setattr(F, "shape_points", lambda s: {q: C.grip_from_point(q) for q in ("pinch", "power", "tip", "nip")})
    monkeypatch.setattr(F, "at", lambda s, p: [float(c) for c in p])
    monkeypatch.setattr(LV, "_scene", lambda s, d: k)
    monkeypatch.setattr(LV, "ways", lambda c, q: ([("fingers forward, palm down with pitch_deg 15", [("power", 0.946, 0.955), ("pinch", 0.929, 0.945)])], []))
    return NS(ad=ad, bs=None), {"n": "m", "cap": {"c": CAP, "on": on, "axis": [0, 0, 1], "p": CAP}}, asked


def words(monkeypatch):
    monkeypatch.setattr(LV, "_words_of", lambda w: {"pitch 15": "fingers forward, palm down with pitch_deg 15"}.get(w, w))


def test_the_turns_beside_a_pad_are_named_and_what_stands_before_the_fingers(monkeypatch):
    monkeypatch.setenv(CO.ENV, "1")
    words(monkeypatch)
    s, d, asked = scene(monkeypatch, lambda h, y, o: abs(y) == 90 and not (h == "left" and y == -90))
    t = CO.line(s, d)
    assert "left hand ypr [90, 15, 0] (power and pinch); right hand ypr [-90, 15, 0] (power and pinch), ypr [90, 15, 0] (power and pinch)" in t
    assert re.search(r"The left hand with fingers forward \(yaw 0\) has none: open \d+ mm the .*index.* would be 7 mm inside hood_pad:P4\.", t) and "_link" not in t and "pad_hood" not in t
    assert all(np.allclose(p[:2], CAP[:2], atol=2e-3) for _h, _s, _o, p, _y in asked)                   # the grip point stands over the cap's middle in every turn asked
    assert {round(o, 3) for _h, q, o, _p, _y in asked if q == "pinch"} >= {0.066}                       # from just over the cap on


def test_room_at_one_opening_only_is_no_room(monkeypatch):
    monkeypatch.setenv(CO.ENV, "1")
    words(monkeypatch)
    s, d, _a = scene(monkeypatch, lambda h, y, o: o > 0.07)                                            # the open hand stands clear, the closing fingers do not
    assert CO.line(s, d) is None                                                                        # no turn for either hand: silent, not "none"
    s, d, _a = scene(monkeypatch, lambda h, y, o: h == "right" or o > 0.07)
    assert "left hand in none of the turns looked at; right hand ypr [0, 15, 0]" in CO.line(s, d)


def test_a_finger_that_ends_on_the_pad_in_the_last_bit_of_the_closing_is_no_room(monkeypatch):
    monkeypatch.setenv(CO.ENV, "1")
    words(monkeypatch)
    s, d, _a = scene(monkeypatch, lambda h, y, o: h == "right" or o > 0.05)                             # by hand: left hand yaw 90, its index on the pad at 48 mm
    t = CO.line(s, d)
    assert "left hand in none of the turns looked at; right hand ypr [0, 15, 0]" in t


def test_silent_when_off_on_the_mouth_or_not_known(monkeypatch):
    words(monkeypatch)
    s, d, asked = scene(monkeypatch, lambda *a: True)
    monkeypatch.delenv(CO.ENV, raising=False)
    assert CO.line(s, d) is None and asked == []
    monkeypatch.setenv(CO.ENV, "1")
    assert "left hand ypr [0, 15, 0] (power and pinch)" in CO.line(s, d) and "has none" not in CO.line(s, d)
    s, d, _a = scene(monkeypatch, lambda *a: True, knows=False)
    assert CO.line(s, d) is None                                                                        # a body that does not say
    s, d, _a = scene(monkeypatch, lambda *a: True, on=True)
    assert CO.line(s, d) is None


def test_the_free_spots_are_the_finders_nearest_first_each_beside_the_ones_before(monkeypatch):
    monkeypatch.setenv(CS.ENV, "1")
    from rua.host2.labtask import cap_spot
    seen = []

    def find(port, n, item=None, taken=()):
        seen.append(tuple(taken))
        P = [((0.46, 0.01, 0.902), "180 mm from it, room for the hand on every side"), ((0.46, 0.19, 0.902), "250 mm from it, room for the hand on one line")]
        return (P[len(taken)], None) if len(taken) < 2 else (None, {})
    monkeypatch.setattr(cap_spot, "find", find)
    monkeypatch.setattr(F, "at", lambda s, p: [float(c) for c in p])
    port = NS(_inner=lambda: NS(scene=NS(assets={})))
    s, d = NS(step={"item": "m"}), {"n": "m", "cap": {"on": True}, "held": None}
    t = CS.line(s, d, port)
    assert t.endswith("[0.460, 0.010, 0.902]; [0.460, 0.190, 0.902] (45 mm free on two opposite sides only).") and "45 mm free from its wall on every side" in t
    assert [len(x) for x in seen] == [0, 1, 2] and seen[1][0][:2] == (0.46, 0.01)
    monkeypatch.setattr(cap_spot, "find", lambda *a, **k: (None, {}))
    assert CS.line(s, d, port) is None                                                                  # no such place: nothing is said
    monkeypatch.setenv(CS.ENV, "0")
    assert CS.line(s, d, port) is None


def test_a_spot_with_room_on_two_sides_says_what_stands_beside_it(monkeypatch):
    from rua.isaac import clearance as CL, observe as OB
    monkeypatch.setattr(OB, "T_world_base", lambda inner: [[0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])      # the robot looks along world +y
    monkeypatch.setattr(OB, "env_origin", lambda inner: (10.0, 0.0, 0.0))
    monkeypatch.setattr(CL, "_skip", lambda inner, names: ["/own"] if names == ("v_cap",) else [])
    rays = []

    def down(o, d, length):
        rays.append((o, d, length))
        hits = [(0.15, "/own", "/own")]
        return sorted(hits + ([(0.16, "/pad", "/pad")] if o[1] > 0.1 + 0.01 + 0.0299 else []))                         # a plate 40 mm over the bench, from 30 mm of the cap's wall on, ahead of it
    monkeypatch.setattr(CL, "_rays", down)
    monkeypatch.setattr(CL, "body_label", lambda path, coll=None: path.strip("/"))
    d = {"n": "v", "cap": {"h": 0.02, "r": 0.01}}
    near = CS.beside(NS(inner=None), d, (0.4, 0.1, 0.9))
    assert near.startswith("+x 30 mm (pad)") and "-x " not in near and "-x," not in near and near.endswith("; the other directions more than 90 mm")
    assert all(r[1] == (0.0, 0.0, -1.0) and abs(r[0][2] - 1.1) < 1e-9 and abs(r[2] - 0.19) < 1e-9 for r in rays) and rays[0][0][0] > 10.0
    assert CS.text([((0.4, 0.1, 0.9), False, "+x 30 mm (pad)")]).endswith("[0.400, 0.100, 0.900] (45 mm free on two opposite sides only; from the cap's wall there, seen from above: +x 30 mm (pad)).")
    assert CS.text([((0.4, 0.1, 0.9), True, "+x 80 mm (vial)")]).endswith("[0.400, 0.100, 0.900] (from the cap's wall there, seen from above: +x 80 mm (vial)).")
    monkeypatch.setattr(CL, "_rays", lambda *a: [])
    assert CS.beside(NS(inner=None), d, (0.4, 0.1, 0.9)) == ""
    monkeypatch.setattr(CL, "_rays", lambda *a: 1 / 0)
    assert CS.beside(NS(inner=None), d, (0.4, 0.1, 0.9)) == ""                                          # not measured: the spot is said without it


def test_both_lines_are_hooked_and_off_by_default(monkeypatch):
    src = inspect.getsource(F)
    assert src.count("safe(L, _cap_room, sess, d)") == 1 and src.count("safe(L, _cap_spots, sess, d)") == 1
    for m in (CO, CS):
        monkeypatch.delenv(m.ENV, raising=False)
        assert not m.on()
    monkeypatch.setattr(F, "at", None)
    assert F._cap_room(None, {"cap": {}}) is None and F._cap_spots(None, {"cap": {}}) is None
