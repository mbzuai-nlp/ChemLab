"""RUA_CLOSE_VIEW=1: two pictures a turn, cut out of real cameras' pictures around the things the step names (rua/host2/vision/zoom.py), on the CPU."""
import base64
import json
import math
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""          # the ray program runs on the CPU here: no card is touched

import numpy as np
import pytest

from rua.host2 import step_session as SS
from rua.host2.vision import eyes as EY
from rua.host2.vision import zoom as ZO
from rua.tests.test_eyes_1222 import EYE, _box, session

G1D = "unitree_g1d_dex3"
Q0 = [0.0, 0.0, 0.0, 1.0]
ITEM, FAR = {"name": "vial", "kind": "item", "bodies": [0]}, {"name": "flask", "kind": "item", "bodies": [1]}


def test_every_instruction_names_its_things():
    for text, want in (("Pick up vial_1.", ["vial_1"]), ("Place vial_1 at hood_pad:P2.", ["vial_1", "hood_pad:P2"]), ("Uncap qtube15_3.", ["cap of qtube15_3"]),
                       ("Recap qtube15_3.", ["cap of qtube15_3", "qtube15_3"]), ("Open the door_top of mt_xpr204e to 0.109 m.", ["door_top of mt_xpr204e"]),
                       ("Close the vessel of parr_4591 to 0.000 m.", ["parr_4591_vessel"]), ("Close the valve of cyl_h2_1.", ["valve of cyl_h2_1"]),
                       ("Press the key_door_left key of mt_xpr204e.", ["key_door_left of mt_xpr204e"]), ("Pipette 0.1 mL from a_1 into b_2.", ["b_2", "a_1"]),
                       ("Pour all of the liquid from nmr_tube_4 (in the hand) into waste_org_1.", ["nmr_tube_4", "waste_org_1"]), ("Set the regulator of cyl_n2_rb to 10bar.", ["regulator knob of cyl_n2_rb"]),
                       ("Connect cyl_n2_rb:outlet and parr_4591_vessel:gas_in.", ["cyl_n2_rb:outlet", "parr_4591_vessel:gas_in"]), ("Disconnect parr_4591_vessel:gas_in.", ["parr_4591_vessel:gas_in"]),
                       ("Swirl rinse_water_rx.", ["rinse_water_rx"]), ("Do the pick.", []), (None, [])):
        assert ZO.things(text) == want, text


def test_the_robots_real_cameras_keep_their_links_and_names():
    from pathlib import Path
    d = json.loads((Path(ZO.__file__).resolve().parents[2] / "bodies" / G1D / "cameras.json").read_text())
    real = ZO.real_cameras(G1D)
    assert [(c["name"], c["link"]) for c in real] == [(c["name"], c["link"]) for c in d["cameras"]] and real[0]["w"] == 1920
    l, r = real[1], real[2]                                      # the two brackets are mirror images
    assert l["xyz"][1] == -r["xyz"][1] and l["rpy"][1] == r["rpy"][1] and l["rpy"][0] == -r["rpy"][0]
    assert [c["name"] for c in ZO.real_cameras("unitree_h2plus")] == ["head", "left wrist", "right wrist"] and ZO.real_cameras(None) is None


def test_the_stations_place_is_the_same_wherever_the_robot_stands_at_it():
    """the action frame moves and turns with the robot; the station's frame does not"""
    def reply(yaw, x, y):
        a = math.radians(yaw)
        R = [[math.cos(a), math.sin(a), 0.0], [-math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]]
        return {"frame": {"R": R, "t": [-(R[k][0] * x + R[k][1] * y) for k in range(3)]}}
    a = ZO.request(reply(0, 5.0, 2.0), "", {"station": "s", "u_m": 0.0, "v_m": 0.06, "yaw_deg": 0.0})["station"]
    b = ZO.request(reply(0, 4.94, 2.3), "", {"station": "s", "u_m": -0.3, "v_m": 0.12, "yaw_deg": 0.0})["station"]
    c = ZO.request(reply(-100, 5.0, 2.0), "", {"station": "s", "u_m": 0.0, "v_m": 0.06, "yaw_deg": -100.0})["station"]
    assert a == b == c == {"name": "s", "yaw": 0.0, "at": [5.06, 2.0, 0.0]}
    assert "station" not in ZO.request(reply(0, 0, 0), "", None)


@pytest.fixture()
def room(tmp_path):
    wp = pytest.importorskip("warp")
    wp.init()
    from rua.host2.vision import raycast as RC
    pts, vb, tris, col = [], [], [], []
    _box((0.6, 0, 0.45), (0.3, 1, 0.45), -1, (90, 200, 90), pts, vb, tris, col)                # a bench, its top at z 0.9
    _box((0, 0, 0), (0.02, 0.02, 0.04), 0, (200, 60, 60), pts, vb, tris, col)
    _box((0, 0, 0), (0.02, 0.02, 0.04), 1, (60, 60, 200), pts, vb, tris, col)
    _box((0, 0, 0), (0.05, 0.02, 0.02), 2, (60, 60, 60), pts, vb, tris, col)                   # a hand
    _box((0, 0, 0), (0.1, 0.1, 0.1), 3, (160, 160, 160), pts, vb, tris, col)                   # the robot's trunk
    p = tmp_path / "geom_0123456789abcdef.npz"
    pose = np.array([[0.5, 0.0, 0.94] + Q0, [0.5, 0.6, 0.94] + Q0, [0.38, 0.0, 0.94] + Q0, [0.0, 0.0, 1.2] + Q0], np.float32)
    np.savez(p, pts=np.array(pts, np.float32), vbody=np.array(vb, np.int32), tris=np.array(tris, np.int32), fcol=np.array(col, np.uint8), pose0=pose,
             bodies=np.array(["/World/item", "/World/flask", "/World/Robot/left_hand_index_1_link", "/World/Robot/trunk"]))
    return RC.Scene(str(p), device="cpu"), pose, p


HEAD = {"name": "head", "pos": [0.05, 0.0, 1.4], "quat": [0.0, math.sin(math.radians(22)), 0.0, math.cos(math.radians(22))], "w": 1920, "h": 1080, "hfov_deg": 69.4}      # 44 deg down
IDENT = {"R": np.eye(3).tolist(), "t": [0.0, 0.0, 0.0]}
STATION = {"name": "bench", "at": [0.0, 0.0, 0.0], "yaw": 0.0}
NAMES = {"0": "vial", "1": "flask"}


def ask(room, targets, **more):
    s, pose, _p = room
    return ZO.views(s, pose, {"targets": targets, "frame": IDENT, "robot": [HEAD], "station": STATION, "names": NAMES, **more})


def test_a_cut_out_shows_the_thing_and_has_no_more_pixels_than_the_camera(room):
    cams, info, fixed = ask(room, [ITEM])
    assert len(cams) == 2 and fixed == 2 and len({i["camera"] for i in info}) == 2
    s, pose, _p = room
    im = s.render(pose, cams, 1)
    for c, i in zip(cams, info):
        assert i["of"] == ["vial"] and i["share"][0] > 0.3 and i["hand"] == "left" and c["w"] == c["h"] and c["w"] % 32 == 0 and 256 <= c["w"] <= 512
        native = {"head": 960 / math.tan(math.radians(34.7))}.get(i["camera"], 2048 / math.tan(math.radians(35.6)))
        assert 0.5 * c["w"] / math.tan(math.radians(c["hfov_deg"] / 2)) <= native * 1.001
        red = (im[c["name"]][..., 0].astype(int) - im[c["name"]][..., 1] > 40).sum()
        assert red > 200                                           # the item is really in the picture
        assert ZO.label(i).endswith(":") and "vial" in ZO.label(i) and "left hand" in ZO.label(i) and "hidden" not in ZO.label(i)


def test_directions_in_the_line_are_the_pictures(room):
    s, pose, _p = room
    cams, info, _n = ask(room, [ITEM])
    for c, i in zip(cams, info):                                   # the item moved 2 cm to the "right" goes right in the picture
        def middle(p):
            im = s.render(p, [c], 1)[c["name"]].astype(int)
            ys, xs = np.nonzero(im[..., 0] - im[..., 1] > 40)
            return xs.mean(), ys.mean()
        x0, y0 = middle(pose)
        for way, k, sign in (("right", 0, 1), ("up", 1, -1)):
            p = pose.copy()
            p[0, :3] += 0.02 * np.array(i[way])
            d = np.array(middle(p)) - (x0, y0)
            assert sign * d[k] > 0.4 * 0.2 * i["px_per_100mm"], (i, d)


def test_things_far_apart_get_a_picture_each_the_one_not_in_the_hand_first(room):
    _c, info, _n = ask(room, [ITEM, FAR])
    assert [i["of"] for i in info] == [["vial"], ["flask"]]                   # the hand is 7 cm off: the vial is still to be taken
    s, pose, _p = room
    held = pose.copy()
    held[2, 0] = 0.44
    _c, info, _n = ZO.views(s, held, {"targets": [ITEM, FAR], "frame": IDENT, "robot": [HEAD], "station": STATION, "names": NAMES})
    assert [i["of"] for i in info] == [["flask"], ["vial"]]


def test_a_stations_cameras_are_chosen_once_and_kept(room, monkeypatch):
    s, pose, p = room
    assert ask(room, [ITEM], names={})[2] == 0                      # without the table of names the choice waits
    assert ask(room, [ITEM])[2] == 2
    f = p.with_name("fixed_0123456789abcdef.json")
    kept = json.loads(f.read_text())
    (pair,) = kept.values()
    lab = ZO.lab_cameras()
    for c in pair["cameras"]:
        x, _y, z = c["at_station"]
        assert (z >= (2.0 if x < 0.1 else 1.8) or x >= 0.9) and c["w"] == lab["w"] == 4096
    from rua.host2.vision import raycast as RC
    monkeypatch.setattr(ZO, "_place_pair", lambda *a: pytest.fail("chosen twice"))
    again = RC.Scene(str(p), device="cpu")                          # another program with the same folder
    moved = pose.copy()
    moved[0, 0] = 0.7
    assert [c["pos"] for c in ZO.fixed_pair(again, moved, {"station": STATION})] == [c["pos"] for c in pair["cameras"]]


def test_nothing_with_a_place_gives_no_cut_out(room):
    assert ask(room, [{"name": "x", "why": "nothing in this lab has that name"}]) == ([], [], 0)


class Host:
    """the simulator's side: /rua/vision/poses"""

    def __init__(self, room, targets):
        self.room, self.targets, self.asked = room, targets, []

    def _post(self, path, body=None):
        body = body or {}
        self.asked.append(body)
        r = {"geom": str(self.room[2]), "poses": base64.b64encode(self.room[1].tobytes()).decode(), "cams": [HEAD], "frame": IDENT, "marks": [], "targets": self.targets}
        return {**r, **({"names": NAMES} if body.get("names") else {})}


def _program(room):
    from rua.host2.vision import locate as LO
    from rua.host2.vision import raycast as RC

    def ask_(path, body):
        body = json.loads(json.dumps(body))
        poses = np.frombuffer(base64.b64decode(body["poses"]), np.float32).reshape(-1, 7)
        if path == "/locate":
            return LO.answer(room[0], poses, body)
        shown = {}

        def zoom(P):
            c, shown["views"], shown["fixed"] = ZO.views(room[0], P, {**body["zoom"], "marks": body["marks"]})
            return c
        im = room[0].render(poses, body["cams"], 1, body["marks"], *([zoom] if body.get("zoom") else []))
        return {"images": {k: base64.b64encode(RC.jpeg(v)).decode() for k, v in im.items()}, **({"zoom": shown} if shown else {})}
    return ask_


def test_switch_off_nothing_changes_switch_on_two_pictures_with_their_lines(room, monkeypatch):
    base = {"station": "bench", "u_m": 0.0, "v_m": 0.0, "yaw_deg": 0.0}
    for on, names in (("0", ["head"]), ("1", None)):
        monkeypatch.setenv("RUA_CLOSE_VIEW", on)
        EY.NO_FIXED.clear()
        e = EY.Eyes("http://none")
        monkeypatch.setattr(e, "_ask", _program(room))
        host = Host(room, [ITEM])
        e.about("Pick up vial.", G1D, lambda: base)
        got = e.frames(host)
        if on == "0":
            assert [n for n, _j in got] == names and host.asked == [{}] and e.note is None
        else:
            assert len(got) == 2 and all(n.endswith(":") and j[:2] == b"\xff\xd8" for n, j in got) and e.note == ZO.NOTE
            assert [bool(a.get("names")) for a in host.asked] == [False, True]          # the table of names is asked for once a station
            e.frames(host)
            assert len(host.asked) == 3 and host.asked[-1]["find"] == ["vial"] and host.asked[-1]["cams"][0]["w"] == 1920
            r = e.locate(host, ["vial"])[0]
            assert r["seen"] and any(k.startswith("fixed") for k in r["by"])


def test_a_step_whose_things_have_no_place_gets_the_whole_pictures(room, monkeypatch):
    monkeypatch.setenv("RUA_CLOSE_VIEW", "1")
    e = EY.Eyes("http://none")
    monkeypatch.setattr(e, "_ask", _program(room))
    e.about("Pick up ghost.", G1D, lambda: None)
    assert [n for n, _j in e.frames(Host(room, [{"name": "ghost", "why": "no"}]))] == ["head"]


def test_a_step_that_names_nothing_is_told_of_the_whole_pictures(monkeypatch):
    monkeypatch.setenv("RUA_CLOSE_VIEW", "1")
    e = EY.Eyes("http://none")
    e.about("Do the pick.", G1D, lambda: None)
    assert e.step is None and e.note is None
    e.about("Pick up vial.", G1D, lambda: None)
    assert e.note == ZO.NOTE
    e.about("Pick up vial.", None, lambda: None)                     # a host that does not say which body: as before
    assert e.step is None and e.note is None


def test_a_port_is_in_sight_from_behind_too(room):
    """a disc whose face looks away is not called hidden when nothing stands before it"""
    port = {"name": "port", "kind": "port", "disc": {"c": [0.5, 0.3, 1.0], "n": [1.0, 0.0, 0.0], "r": 0.006}}
    _c, info, _n = ask(room, [port])
    assert all(i["share"][0] > 0.9 and "hidden" not in ZO.label(i) for i in info)


def test_always_two_pictures_whole_ones_when_no_camera_sees_the_thing(room):
    """at a gas cabinet the open door's grip was in one camera's reach and hidden there: one picture, and the note promised two"""
    under = {"name": "vial", "kind": "part", "disc": {"c": [0.6, 0.4, 0.45], "n": [1.0, 0.0, 0.0], "r": 0.03}}              # inside the bench: hidden from all
    away = {"name": "vial", "kind": "part", "disc": {"c": [0.0, 0.0, 6.0], "n": [1.0, 0.0, 0.0], "r": 0.03}}                # high above: in no camera's picture
    for t, word in ((under, "behind something"), (away, "outside of it")):
        c, info, n = ask(room, [t])
        assert n == 2 and len(c) == len(info) == 2 and [x["name"] for x in c] == ["zoom 1", "zoom 2"]
        assert info[0]["camera"] == "head" and all(i.get("whole") for i in info)
        assert (c[0]["w"], c[0]["h"], c[0]["hfov_deg"]) == (512, 288, 69.4) and all(x["w"] % 32 == x["h"] % 32 == 0 and x["w"] * x["h"] >= 65536 for x in c)
        assert ZO.label(info[0]).startswith("head camera, the whole picture (vial: " + word) and ZO.label(info[0]).endswith(":")
    _c, info, _n = ask(room, [{"name": "vial", "kind": "item", "bodies": [0]}])
    assert len(info) == 2 and not any(i.get("whole") for i in info)


def test_a_small_thing_beside_a_big_one_gets_the_second_picture_alone(room):
    """12-23 pours: a 2 mL vial in one cut-out with a litre bottle was 27 pixels large"""
    disc = lambda r: {"name": "vial", "kind": "part", "disc": {"c": [0.5, 0.12, 0.96], "n": [0.0, 0.0, 1.0], "r": r}}  # noqa: E731
    big = {"name": "flask", "kind": "item", "bodies": [0]}
    _c, info, _n = ask(room, [disc(0.006), big])
    assert [i["of"] for i in info] == [["vial", "flask"], ["vial"]] and info[1]["px_per_100mm"] > info[0]["px_per_100mm"]
    _c, info, _n = ask(room, [disc(0.03), big])
    assert [i["of"] for i in info] == [["vial", "flask"], ["vial", "flask"]]


def test_one_blank_cut_out_becomes_the_heads_whole_picture(room, monkeypatch):
    """12-23 trip: work at a cabinet: one camera sees the thing, the next best one a bare wall"""
    real = ZO._seen
    def only_head(scene, eyes, near, P, N, tol):  # noqa: E301
        front, vis = real(scene, eyes, near, P, N, tol)
        vis[1:] = False                                               # the fixed cameras see nothing at all
        return front, vis
    ask(room, [ITEM])                                                # the station's pair is chosen while they still see
    monkeypatch.setattr(ZO, "_seen", only_head)
    c, info, _n = ask(room, [ITEM])
    assert [i["camera"] for i in info] == ["head", "head"] and not info[0].get("whole") and info[1]["whole"] and [x["name"] for x in c] == ["zoom 1", "zoom 2"]


def test_the_message_holds_the_note_and_the_lines(room, monkeypatch):
    monkeypatch.setenv("RUA_CLOSE_VIEW", "1")

    class Two:
        note = None

        def about(self, instruction, body, base):
            self.note, self.got = ZO.NOTE, (instruction, body, base())

        def frames(self, link):
            return [("head camera, cut out around vial:", b"\xff\xd8a"), ("left wrist", b"\xff\xd8b")]
    e = Two()
    s, m, _l = session(eyes=e)
    s.run()
    parts = m.seen[0]["contents"]
    assert ZO.NOTE in parts and SS.CAMERAS_NOTE not in parts and e.got[0] == "Do the pick." and e.got[2]["station"] == "bench"
    k = parts.index("== CAMERAS NOW ==")
    assert parts[k + 1] == "head camera, cut out around vial:" and parts[k + 3] == "left wrist camera:"


def test_the_text_can_leave_the_thing_to_the_pictures(monkeypatch):
    """RUA_PICTURE_TELLS: no word on held / lying / where it is now, in the state, the calls' lines, their values and state(); the default says all"""
    from rua.tests.test_eyes_1222 import Link

    class Host2(Link):
        def info(self):
            return dict(super().info(), body=G1D)

        def state(self):
            s = super().state()
            s["hands"]["left"]["holding"] = "vial_1"
            return s

        def reward(self):
            return {"phi": 0.3, "now": {"what": "pick"}}

    class Two(EY.Eyes):
        def frames(self, link):
            return [("head camera, cut out around vial_1:", b"\xff\xd8a")]
    monkeypatch.setattr(SS, "target_line", lambda now: "[target] vial_1: in the left hand, tilted 40 deg")
    monkeypatch.setenv("RUA_CLOSE_VIEW", "1")
    replies = ("```python\nr = hand('left', 0.5)\nprint(sorted(r), state()['hands']['left'])\n```", "```python\ndone()\n```")
    seen = {}
    for tells, cls in (("", "pick"), ("pick", "pick"), ("pick", "place")):
        monkeypatch.setenv("RUA_PICTURE_TELLS", tells)
        link = Host2(cls)
        m = type("M", (), {})()
        from rua.tests.test_eyes_1222 import Model
        m = Model(replies)
        s = SS.StepSession(link, {"verb_class": cls, "instruction": "Pick up vial_1.", "facts": "- a fact", "state": link.state()}, m, eyes=Two("http://none"))
        s.run()
        seen[tells, cls] = "\n".join(p for p in m.seen[1]["contents"] if isinstance(p, str)), m.seen[1]["system"]
    quiet, sys_ = seen["pick", "pick"]
    assert "holding" not in quiet and "[target" not in quiet and "tilted" not in quiet and "opening 50 mm" in quiet and ZO.NOTE in quiet and "the pictures show it" in quiet and "[target]" not in sys_
    for k in (("", "pick"), ("pick", "place")):
        assert "holding vial_1" in seen[k][0] and "tilted 40 deg" in seen[k][0] and "the pictures show it" not in seen[k][0]


def test_a_cabinets_cameras_see_the_grip_of_the_open_door_too(tmp_path):
    """shut, a door's grip is in sight from the front; open 90 deg, only from the hinge's side: the station's two places are chosen for both"""
    wp = pytest.importorskip("warp")
    wp.init()
    from rua.host2.vision import raycast as RC
    pts, vb, tris, col = [], [], [], []
    _box((0.7, 0, 0.8), (0.23, 0.5, 0.8), -1, (160, 160, 160), pts, vb, tris, col)             # the cabinet, its front at x 0.47
    for y, i in ((-0.25, 0), (0.25, 1)):                                                         # two leaves, each from its hinge to the middle, a bar near the free edge
        _box((-0.01, y, 0.8), (0.01, 0.24, 0.78), i, (120, 120, 120), pts, vb, tris, col)
        _box((-0.045, 1.8 * y, 1.0), (0.01, 0.01, 0.08), i, (40, 40, 40), pts, vb, tris, col)
    p = tmp_path / "geom_00000000000000d0.npz"
    pose = np.array([[0.46, 0.5, 0.0] + Q0, [0.46, -0.5, 0.0] + Q0], np.float32)
    np.savez(p, pts=np.array(pts, np.float32), vbody=np.array(vb, np.int32), tris=np.array(tris, np.int32), fcol=np.array(col, np.uint8), pose0=pose, bodies=np.array(["/World/cab/door_left", "/World/cab/door_right"]))
    door = lambda i, sy: {"name": f"door_{'left' if sy > 0 else 'right'} of cab", "kind": "grip of a moving part", "out": [-1.0, 0.0, 0.0], "box": {"c": [0.415, 0.05 * sy, 1.0], "ax": np.eye(3).tolist(), "h": [0.01, 0.01, 0.08]},  # noqa: E731
                          "swing": {"point": [0.46, 0.5 * sy, 0.0], "axis": [0.0, 0.0, -1.0 * sy], "by": [0.0, math.pi]}}
    parts = [door(0, 1), door(1, -1)]
    st = {"name": "cab", "yaw": 0.0, "at": [0.0, 0.0, 0.0]}
    seen = {}
    for told in (False, True):
        s = RC.Scene(str(p), device="cpu")
        s.path = None
        P_ = parts if told else [{k: v for k, v in q.items() if k != "swing"} for q in parts]
        got = []
        for i, q in enumerate(parts):
            for t in ZO._opened(s, pose, q)[::2]:                                                 # shut, 50 and 100 deg
                now = pose.copy()
                now[i] = t["turned"][1]
                s._pose(now)
                _c, info, n = ZO.views(s, now, {"targets": [{**q, "box": t["box"]}], "parts": P_, "names": {"0": "leaf"}, "frame": IDENT, "station": st, "robot": [HEAD | {"pos": [0.05, 0.0, 1.4 + 9]}]})
                assert n == 2
                got.append(any(max(o["share"]) >= 0.3 and not o.get("whole") for o in info))
        seen[told] = got
    assert seen[True] == [True] * 6 and sum(seen[False]) < 6, seen


def test_a_sliding_part_and_a_part_without_a_hinge_line_do_not_turn(room):
    s, pose, _p = room
    b = {"c": [0.5, 0.0, 0.94], "ax": np.eye(3).tolist(), "h": [0.01, 0.01, 0.01]}
    assert ZO._opened(s, pose, {"name": "x", "box": b}) == [] and ZO._opened(s, pose, {"name": "x", "bodies": [0], "swing": {}}) == []
    assert ZO._opened(s, pose, {"name": "x", "box": b, "swing": {"point": [0.5, 3.0, 0.0], "axis": [0.0, 0.0, 1.0], "by": [0.0, 1.5]}}) == []      # no body hangs at that line


def test_the_grip_says_where_it_goes_as_the_door_opens(monkeypatch):
    from rua.host2.vision import names as N
    from rua.skills import _facts as AF
    g = {"type": "revolute", "v": 0.5, "lo": 0.0, "hi": 1.6, "point": np.array([1.0, 2.0, 0.0]), "axis": np.array([0.0, 0.0, 1.0]), "out": np.array([1.0, 0.0, 0.0]), "grip": {"c": np.zeros(3), "ax": list(np.eye(3)), "h": [0.1] * 3}}
    monkeypatch.setattr(N, "_o0", lambda s: np.array([10.0, 0.0, 0.0]))
    monkeypatch.setattr(AF, "part_geometry", lambda s, k, j, unit=None: g)
    ask_ = lambda key="acids_bases_cabinet": N._handle_target(None, key, "door_joint", "door of cab", "cab")  # noqa: E731
    monkeypatch.delenv("HOST2_DOOR_PLACES", raising=False)
    assert "swing" not in ask_()                                     # HOST2_DOOR_PLACES=0: as before
    monkeypatch.setenv("HOST2_DOOR_PLACES", "1")
    assert "swing" in ask_("nabertherm_l9")                          # 12-23 20:40: every hinged part with a grip, a furnace's door too (cupboards only before)
    r = ask_()
    assert r["swing"]["point"] == [11.0, 2.0, 0.0] and np.allclose(r["swing"]["by"], [-0.5, 1.1]) and json.dumps(r)
    g["type"] = "prismatic"
    assert "swing" not in ask_()


def test_the_robots_own_cameras_are_a_second_choice(monkeypatch):
    for body in (G1D, "unitree_h2plus"):
        monkeypatch.delenv("RUA_ROBOT_CAMERAS", raising=False)
        kit = ZO.real_cameras(body)
        monkeypatch.setenv("RUA_ROBOT_CAMERAS", "own")
        own = ZO.real_cameras(body)
        assert [c["name"] for c in own] == [c["name"] for c in kit] == ["head", "left wrist", "right wrist"] and own != kit
        assert all(c["w"] <= 640 and 80 < c["hfov_deg"] < 140 for c in own), body


def test_a_goal_named_without_its_slot_is_the_slot_the_lab_chose(monkeypatch):
    """"Place vial_2ml_3 at analysis_pad.": the lab chose analysis_pad:P1 (plan "to"); the pictures and locate() show that pad"""
    from types import SimpleNamespace as NS

    from rua.host2.vision import names as N
    s = NS(inner=NS(scene=NS(containers={}, target=lambda loc, cid: None)), step={"verb_class": "place"}, ctx={"container": "vial", "plan": {"to": {"place": "analysis_pad", "position": "P1"}}})
    idx = N.Index(s, ["/World/envs/env_0/RigidObjects_Prop_pad_analysis_pad_P1/base", "/World/envs/env_0/RigidObjects_Prop_pad_analysis_pad_P2/base"])
    monkeypatch.delenv("HOST2_GOAL_SLOT", raising=False)
    assert N._place_target(s, idx, "analysis_pad", N._verb(s)) is None                    # 0: as before
    monkeypatch.setenv("HOST2_GOAL_SLOT", "1")
    assert N._place_target(s, idx, "analysis_pad", N._verb(s)) == {"name": "analysis_pad:P1", "kind": "pad", "bodies": [0]}
    assert N._place_target(s, idx, "other_pad", N._verb(s)) is None


def _rack(tmp_path):
    """a bench with a rack on it: a hole of 24 mm, 100 mm deep, closed all round; the item far to the side"""
    wp = pytest.importorskip("warp")
    wp.init()
    from rua.host2.vision import raycast as RC
    pts, vb, tris, col = [], [], [], []
    _box((0.6, 0, 0.45), (0.3, 1, 0.45), -1, (90, 200, 90), pts, vb, tris, col)
    for c, h in (((0.518, 0, 0.95), (0.006, 0.024, 0.05)), ((0.482, 0, 0.95), (0.006, 0.024, 0.05)), ((0.5, 0.018, 0.95), (0.012, 0.006, 0.05)), ((0.5, -0.018, 0.95), (0.012, 0.006, 0.05))):
        _box(c, h, -1, (240, 240, 240), pts, vb, tris, col)
    _box((0, 0, 0), (0.01, 0.01, 0.05), 0, (200, 60, 60), pts, vb, tris, col)
    _box((0, 0, 0), (0.05, 0.02, 0.02), 1, (60, 60, 60), pts, vb, tris, col)
    pose = np.array([[0.5, 0.6, 0.95] + Q0, [0.1, 0.5, 1.3] + Q0], np.float32)
    p = tmp_path / "geom_00000000000000aa.npz"
    np.savez(p, pts=np.array(pts, np.float32), vbody=np.array(vb, np.int32), tris=np.array(tris, np.int32), fcol=np.array(col, np.uint8), pose0=pose, bodies=np.array(["/World/item", "/World/Robot/left_hand_index_1_link"]))
    return RC.Scene(str(p), device="cpu"), pose


SLOT = {"name": "rack:Q1", "kind": "place (the point an item's base rests at)", "disc": {"c": [0.5, 0.0, 0.902], "n": [0.0, 0.0, 1.0], "r": 0.009}, "out": [0.0, 0.0, 1.0]}
VIAL = {"name": "vial", "kind": "item", "bodies": [0]}


def test_a_racks_slot_is_shown_at_its_opening(tmp_path):
    """the bottom of the hole is behind the rack's wall; marked "slot" (HOST2_GOAL_SLOT) the picture is of the opening, else as before"""
    scene, pose = _rack(tmp_path)
    ask = lambda t: ZO.views(scene, pose, {"targets": t, "frame": IDENT, "robot": [HEAD]})  # noqa: E731
    marked = dict(SLOT, slot=True)
    assert ZO._opening(scene, pose, [VIAL, SLOT]) == [VIAL, SLOT]                                # not marked: the same
    up = ZO._opening(scene, pose, [VIAL, marked])[1]["disc"]["c"]
    assert up[:2] == [0.5, 0.0] and 0.995 <= up[2] <= 1.013                                    # the rack's top is at 1.0
    _c, i, _n = ask([marked])
    assert i[0]["of"] == ["rack:Q1"] and i[0]["share"][0] > 0.9 and "hidden" not in ZO.label(i[0])
    pad = dict(marked, name="pad", disc=dict(SLOT["disc"], c=[0.6, 0.3, 0.9]))
    assert ZO._opening(scene, pose, [pad])[0]["disc"]["c"][2] == 0.9                             # a flat place stays where it is


def test_the_line_says_hidden_when_the_wall_stands_before_the_slot(tmp_path):
    """a hole the search finds no opening of (here: a lid over it): its bottom counts as in sight only when nothing stands 4 mm before it"""
    scene, pose = _rack(tmp_path)
    marked = dict(SLOT, slot=True)
    scene._zoom_open = {("rack:Q1", 0.5, 0.0, 0.9): 0.0}
    p, _n, _w, tol = ZO.points(scene, pose, marked)
    assert tol == 0.004 and ZO.points(scene, pose, SLOT)[3] == 0.014
    front, vis = ZO._seen(scene, np.array([[0.05, 0.0, 1.0]]), 0.02, p, np.zeros_like(p), np.full(len(p), tol))
    assert not vis.any()


def test_the_host_marks_a_slot_only_with_the_switch(monkeypatch):
    from types import SimpleNamespace as NS

    from rua.host2.vision import names as N
    monkeypatch.setattr(N, "_o0", lambda s: np.zeros(3))
    s = NS(inner=NS(scene=NS(containers={}, target=lambda loc, cid: NS(rest_w=(0.5, 0.0, 0.9)) if loc.get("instrument") == "rack" else None)), step={"verb_class": "place"}, ctx={"container": "vial", "plan": {}})
    idx = N.Index(s, [])
    monkeypatch.delenv("HOST2_GOAL_SLOT", raising=False)
    assert "slot" not in N._place_target(s, idx, "rack:Q1", N._verb(s))
    monkeypatch.setenv("HOST2_GOAL_SLOT", "1")
    assert N._place_target(s, idx, "rack:Q1", N._verb(s))["slot"] is True

def test_a_goal_no_camera_sees_gets_the_stations_third_camera(tmp_path, monkeypatch):
    """a place behind a wall on the bench: the head and the pair do not see it; with RUA_THIRD_CAMERA=1 one more camera is chosen for it and kept"""
    wp = pytest.importorskip("warp")
    wp.init()
    from rua.host2.vision import raycast as RC
    pts, vb, tris, col = [], [], [], []
    _box((0.6, 0, 0.45), (0.3, 1, 0.45), -1, (90, 200, 90), pts, vb, tris, col)
    _box((0.5, 0, 1.15), (0.01, 0.3, 0.25), -1, (240, 240, 240), pts, vb, tris, col)             # a wall across the bench, 0.5 m high
    _box((0, 0, 0), (0.01, 0.01, 0.05), 0, (200, 60, 60), pts, vb, tris, col)
    _box((0, 0, 0), (0.05, 0.02, 0.02), 1, (60, 60, 60), pts, vb, tris, col)
    pose = np.array([[0.3, 0.0, 0.95] + Q0, [0.1, 0.5, 1.3] + Q0], np.float32)
    p = tmp_path / "geom_00000000000000bb.npz"
    np.savez(p, pts=np.array(pts, np.float32), vbody=np.array(vb, np.int32), tris=np.array(tris, np.int32), fcol=np.array(col, np.uint8), pose0=pose, bodies=np.array(["/World/item", "/World/Robot/left_hand_index_1_link"]))
    scene = RC.Scene(str(p), device="cpu")
    goal = {"name": "bench:P1", "kind": "place (the point an item's base rests at)", "disc": {"c": [0.56, 0.0, 0.902], "n": [0.0, 0.0, 1.0], "r": 0.015}, "out": [0.0, 0.0, 1.0]}
    q = {"targets": [VIAL, goal], "frame": IDENT, "robot": [HEAD], "station": {"name": "s", "yaw": 0.0, "at": [0.0, 0.0, 0.0]}}
    assert ZO.views(scene, pose, {**q, "third": True})[2] == 0                                    # not before the pair: it waits for the table of names
    other_room = RC.Scene(str(p), device="cpu")
    other_room.path = None
    assert ZO.views(other_room, pose, {**q, "third": True, "no_pair": True, "station": {"name": "bare", "yaw": 0.0, "at": [0.0, 0.0, 0.0]}})[2] == 1        # nothing nameable stands there: no pair, the third all the same
    scene._zoom_fixed["s|0.0,0.0|0"] = [{**HEAD, "name": "fixed left overhead", "pos": [0.0, 0.4, 2.0]}, {**HEAD, "name": "fixed right overhead", "pos": [0.0, -0.4, 2.0]}]
    _c, i, n = ZO.views(scene, pose, q)
    assert n == 2 and all("bench:P1" not in x["of"] or x.get("whole") or x["share"][x["of"].index("bench:P1")] < 0.03 for x in i)
    _c, i, n = ZO.views(scene, pose, {**q, "third": True})
    assert n == 3 and [x for x in i if x["camera"].startswith("third fixed") and x["share"][x["of"].index("bench:P1")] > 0.5]
    got = json.loads((tmp_path / "fixed_00000000000000bb.json").read_text())
    assert [k for k in got] == ["s|0.0,0.0|0|third"] and got["s|0.0,0.0|0|third"]["for"] == "bench:P1"
    other = {**goal, "name": "bench:P9", "disc": {**goal["disc"], "c": [0.56, 0.9, 0.902]}}
    assert ZO.third_camera(scene, pose, {**q, "third": True}, [], []) == scene._zoom_fixed["s|0.0,0.0|0|third"] and ZO.third_camera(scene, pose, q, [], []) == []      # locate() measures with it
    assert ZO.third_camera(scene, pose, {**q, "third": True}, [(other, *ZO.points(scene, pose, other))], [HEAD]) == scene._zoom_fixed["s|0.0,0.0|0|third"]      # one a station
    monkeypatch.setenv("RUA_THIRD_CAMERA", "1")
    r = {"frame": {"R": np.eye(3).tolist(), "t": [0.0, 0.0, 0.0]}}
    assert ZO.request(r, "", None)["third"] is True and "two or three fixed cameras" in ZO.note()
    monkeypatch.setenv("RUA_THIRD_CAMERA", "0")
    assert "third" not in ZO.request(r, "", None) and ZO.note() == ZO.NOTE


def test_a_thing_in_the_hand_gets_no_third_camera(tmp_path):
    scene, pose = _rack(tmp_path)
    q = {"targets": [VIAL], "frame": IDENT, "robot": [HEAD], "third": True, "station": {"name": "s", "yaw": 0.0, "at": [0.0, 0.0, 0.0]}}
    assert ZO.third_camera(scene, pose, q, [(VIAL, *ZO.points(scene, pose, VIAL))], [HEAD]) == []


def test_cameras_hang_only_where_a_lab_can_hang_them(tmp_path):
    """RUA_THIRD_CAMERA=1: not inside a cupboard, with 5 cm of room, at the ceiling or within 0.2 m of something to fasten it to; the pair as well"""
    wp = pytest.importorskip("warp")
    wp.init()
    from rua.host2.vision import raycast as RC
    pts, vb, tris, col = [], [], [], []
    _box((0, 0, 3.0), (3, 3, 0.05), -1, (200, 200, 200), pts, vb, tris, col)                       # the ceiling, its lower side at 2.95
    _box((0.6, 0, 1.0), (0.3, 0.5, 1.0), 0, (240, 240, 240), pts, vb, tris, col)                  # a cupboard, 2 m high
    _box((-1.0, 0, 1.6), (0.2, 0.2, 0.01), -1, (240, 240, 240), pts, vb, tris, col)               # a shelf
    p = tmp_path / "geom_00000000000000cc.npz"
    np.savez(p, pts=np.array(pts, np.float32), vbody=np.array(vb, np.int32), tris=np.array(tris, np.int32), fcol=np.array(col, np.uint8), pose0=np.array([[0, 0, 0] + Q0], np.float32),
             bodies=np.array(["/World/envs/env_0/Articulations_Storage_acids_cabinet/base_link"]))
    scene, pose = RC.Scene(str(p), device="cpu"), np.array([[0, 0, 0] + Q0], np.float32)
    E = np.array([[0.6, 0.0, 1.8], [0.0, 0.0, 2.2], [-1.0, 0.0, 1.45], [-1.0, 0.0, 1.57]])
    assert ZO._in_storage(scene, pose, E).tolist() == [True, False, False, False]
    assert ZO._mount(scene, E[1:]) == ["ceiling", "over", ""]                                    # the last one: 2 cm under the shelf, no room


def test_a_station_without_a_pair_is_told_apart_from_one_whose_names_are_not_asked_yet(room, monkeypatch):
    """The third camera waits for the pair, but not for ever: where nothing nameable stands there is no pair, and the program is told so (also at later steps)."""
    monkeypatch.setenv("RUA_CLOSE_VIEW", "1")
    monkeypatch.setenv("RUA_THIRD_CAMERA", "1")
    EY.NO_FIXED.clear()
    e, sent = EY.Eyes("http://none"), []
    monkeypatch.setattr(e, "_ask", lambda _u, body, *a, **k: (sent.append(body["zoom"]) if "zoom" in body else None) or {"images": {c["name"]: "" for c in body["cams"]}, "zoom": {"fixed": 0, "views": []}})
    e.about("Pick up vial.", G1D, lambda: {"station": "bench", "u_m": 0.0, "v_m": 0.0, "yaw_deg": 0.0})
    host = Host(room, [ITEM])
    e.frames(host)
    e.frames(host)
    EY.NO_FIXED.clear()
    assert [z["no_pair"] for z in sent] == [False, True, True] and all(z["third"] for z in sent)
