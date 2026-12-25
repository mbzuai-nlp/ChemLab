"""(labtask/earlier.py; gate.json "earlier", loop.py --earlier-share): a share of the training tries is told how an earlier try from the same start began and what the robot answered."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "rua/rl_lab")]

from rua.host2.labtask import earlier as E  # noqa: E402
from rua.tests.test_round_overlap_1222 import _gate  # noqa: E402

BLOCK = "r = move('left', [0.655, 0.117, 1.0], fingers='left', palm='forward')\nprint(r)\nprint(hand('left', 'pinch', -1))"
CALLS = ("1. move(left -> [0.655, 0.117, 1.000], fingers left, palm forward): stopped (goal_inside); the left hand is at [0.623, 0.149, 1.000], 45 mm from the goal; there the hand stands clear in the shape pinch open 40 to 55 mm\n"
         "2. hand(left, shape pinch, value -1): stopped (contact): thumb, index stopped on the cabinet; opening 14 mm")
BACK = "[output]\nsecret\n[robot calls]\n" + CALLS + "\n[state after turn 1] left hand [0.234, 0.471, 0.997]\n[target after turn 1] door: now at 65 deg"
SPEC = {"verb_class": "door", "verb": "door", "args": ["c"], "station": "s2", "item": "c", "instruction": "open c", "k": 2}


def _start(x=0.655, y=0.2, grip="its grip centred at", **kw):
    hand = {"xyz": [0.25, y, 1.1], "quat_xyzw": [0, 0, 0, 1], "shape": "open", "opening_m": 0.177, "holding": None}
    return dict({"step_task": f"t/v{x}", "facts": f"- the door of c: {grip} [{x:.3f}, 0.117, 1.000], its middle at [{x + .1:.3f}, 0.300, 1.000], 90 deg asked", "state": {"hands": {"left": hand}, "remaining_steps": 60}}, **kw)


def _items(block=BLOCK, back=BACK):
    return [{"kind": "reply", "turn": 1, "text": f"I go there.\n```python\n{block}\n```"}, {"kind": "result", "turn": 1, "text": back}]


def _teller(tmp_path, monkeypatch, name="d", **g):
    drv, put = _gate(tmp_path, monkeypatch, **dict({"round": 3, "quota_verbs": 2, "state": "run", "pool": 99, "earlier": {"share": 1.0}}, **g))
    drv.p.update(round=g.get("round", 3), ep="L1")
    t = E.Teller(drv, "task_a")
    t.name = name
    return t, drv, put


def test_what_is_told_is_the_block_and_the_robots_own_lines(tmp_path, monkeypatch):
    a, drv, _ = _teller(tmp_path, monkeypatch, "slot1")
    assert a.before(SPEC, _start()) is None                              # nothing on record
    assert a.after(SPEC, _start(), _items()) is True
    t = a.before(SPEC, _start(0.657))
    assert BLOCK in t["text"] and CALLS in t["text"] and t["by"].startswith("slot1|")
    assert "within 2 mm" in t["text"] and "within 1 mm" in t["text"]      # as far apart as they are
    assert t["text"].endswith(CALLS + "\n" + E.OVER)                                      # the bare fact: after the robot's answer only that all was put back, no word on how to begin now
    for word in ("secret", "[target", "[state", "success", "I go there", "reward", "failed", "another way", "This try"):
        assert word not in t["text"]
    b, _, _ = _teller(tmp_path, monkeypatch, "slot2")                    # another simulator of the run reads it too
    assert b.before(SPEC, _start())["by"] == t["by"]


def test_only_the_same_start_of_the_last_rounds(tmp_path, monkeypatch):
    a, drv, put = _teller(tmp_path, monkeypatch)
    a.after(SPEC, _start(), _items())
    assert a.before(SPEC, _start(0.664)) is None                         # 9 mm away
    assert a.before(SPEC, _start(y=0.21)) and a.before(SPEC, _start(y=0.23)) is None      # the robot's own: 15 mm
    assert a.before(SPEC, _start(grip="its handle at")) is None          # other words
    assert a.before(dict(SPEC, k=3), _start()) is None and a.before(dict(SPEC, instruction="open d"), _start()) is None
    assert a.before(SPEC, _start(start="near2")) is None
    put(earlier={"share": 1.0, "tol": 40})                               # a varied room: said where the thing's point was then and is now
    t = a.before(SPEC, _start(0.684, y=0.31, grip="other words, centred at"))["text"]
    assert "from nearly this start: the point the facts name first for it was [0.655, 0.117, 1.000] then, it is [0.684, 0.117, 1.000] now" in t and "within" not in t
    assert t.endswith("\n" + E.ANEW) and "put back" not in t               # nothing was put back there
    assert "within 2 mm" in a.before(SPEC, _start(0.657))["text"]        # the same start is still said to be the same
    assert a.before(SPEC, _start(0.700)) is None
    other = _start(0.684)
    other["state"]["hands"]["left"]["opening_m"] = 0.055                 # the hand begins less open: what it ran into then says little
    assert a.before(SPEC, other) is None
    drv.p["round"] = 6
    assert a.before(SPEC, _start()) is not None
    drv.p["round"] = 7
    assert a.before(SPEC, _start()) is None


def test_only_a_first_move_that_did_not_get_there_is_kept(tmp_path, monkeypatch):
    a, _, _ = _teller(tmp_path, monkeypatch)
    calls = lambda s: "[robot calls]\n" + s + "\n[state after turn 1] x"
    assert E.ran_into(CALLS) and E.ran_into("1. hand(left, shape power, value 1): reached: open\n2. move(left -> [1, 0, 1], fingers forward): refused (IK_UNREACHABLE), nothing moved")
    assert not E.ran_into("1. move(left -> [1, 0, 1], fingers forward): reached\n2. move(left -> [1, 0, 2], fingers forward): refused (X)")
    assert not E.ran_into("1. move(left -> [1, 0, 1], fingers forward): stopped (contact); 4 mm from the goal") and not E.ran_into("1. hand(left, shape pinch, value -1): stopped (contact)")
    assert a.after(SPEC, _start(), _items(back=calls("1. move(left -> [1, 0, 1]): reached"))) is False
    assert a.after(SPEC, _start(), _items(back="[rejected] no code")) is False
    assert a.after(SPEC, _start(), [{"kind": "reply", "turn": 1, "text": "no code here"}, {"kind": "result", "turn": 1, "text": BACK}]) is False
    assert a.after(SPEC, _start(), []) is False and a.after(SPEC, _start(start="held"), _items()) is False
    assert a.after(SPEC, _start(), _items(), told={"by": "x"}) is False   # what is told is what the policy does by itself
    assert a.before(SPEC, _start()) is None


def test_the_share_by_class_the_frozen_policy_and_no_gate_entry(tmp_path, monkeypatch):
    a, drv, put = _teller(tmp_path, monkeypatch)
    a.after(SPEC, _start(), _items())
    put(earlier={"share": {"pick": 1.0}})
    assert a.before(SPEC, _start()) is None
    put(earlier={"share": 0.25})
    n = 0
    for i in range(400):
        drv.p["ep"] = f"L{i}"
        n += a.before(SPEC, _start()) is not None
    assert 70 < n < 130
    put(earlier={"share": 1.0})
    assert a.before(SPEC, _start())
    drv.drawn = (2, "L1", "it_0001")                                     # this try is the older policy's
    assert a.before(SPEC, _start()) is None
    drv.drawn = None
    put(earlier=None)                                                    # an exam's gate, or the setting off: nothing told, nothing written
    assert a.before(SPEC, _start()) is None and a.after(dict(SPEC, k=9), _start(), _items()) is False and not a.of(dict(SPEC, k=9)).exists()


def test_the_point_of_real_facts():
    pick = "- vial_1: 23 mm across. It stands at pad:P1: its middle is at [0.833, 0.175, 0.944], the centre of its base is at [0.833, 0.175, 0.905]"
    door = "- The door: right-handed about the axis [0.0, 0.0, -1.0] through the hinge point [0.72, 0.622, 0.15].\n- Its grip: a box of 200 x 16 x 16 mm centred at [0.655, 0.117, 1.0], its long side"
    place = "- b: It is in the left hand: the centre of its base is at [0.176, 0.263, 1.0].\n- The place c:S3: b's base centre belongs at [0.691, 0.229, 1.398], within 50 mm"
    assert [E.point(t) for t in (pick, door, place, "", None, "nothing here")] == ["[0.833, 0.175, 0.944]", "[0.655, 0.117, 1.0]", "[0.691, 0.229, 1.398]", None, None, None]


def test_a_broken_file_or_disk_never_ends_a_driver(tmp_path, monkeypatch):
    a, _, _ = _teller(tmp_path, monkeypatch)
    d = a.of(SPEC)
    d.mkdir(parents=True)
    (d / "slot9.json").write_text("{half")
    (d / "slot8.json").write_text('{"round": 3}')
    assert a.before(SPEC, _start()) is None
    a.dir = tmp_path / "file"
    a.dir.write_text("not a folder")
    assert a.after(SPEC, _start(), _items()) is False


def _runner(tmp_path, earlier):
    from rua.host2 import step_session as SS
    from rua.host2.labtask import run as LR, scene_port as SP, standin_host as SH
    h = SH.StandInHost(SP.StandInPort(), str(tmp_path), manual="(m)")
    m = SS.StandIn(["```python\nmove('left', [0.5, 0.1, 1.0], fingers='forward', palm='right')\n```", "```python\ndone()\n```"])
    r = LR.HostRunner(h, lambda st: m, out_dir=str(tmp_path / "s"), log=lambda m: None, earlier=earlier)
    r.start("l6_lab1_gc_monitored_ester", None, "pads_bench")
    v = r.run(dict(SPEC, verb_class="pick", verb="pick", item="vial_2", instruction="pick 2"), None)
    return v, "\n".join(p for p in m.seen[0][0] if isinstance(p, str))


def test_the_session_says_it_after_the_cameras_and_the_row_says_again(tmp_path):
    seen = {}
    told = SimpleNamespace(before=lambda spec, start: {"text": "== AN EARLIER TRY OF THIS STEP ==\nXYZ", "by": "slot3|t"}, after=lambda spec, start, items, told: seen.update(items=items, told=told))
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir(), (tmp_path / "c").mkdir()
    v0, first0 = _runner(tmp_path / "a", None)
    v1, first1 = _runner(tmp_path / "b", told)
    v2, first2 = _runner(tmp_path / "c", SimpleNamespace(before=lambda *a: None, after=lambda *a: None))
    assert first0 == first2 and "EARLIER TRY" not in first0 and "start" not in v0 and "earlier" not in v2
    assert v1["start"] == "again" and v1["earlier"] == "slot3|t"
    assert first1.count("== AN EARLIER TRY OF THIS STEP ==") == 1 and first1.index("== THE START") < first1.index("== AN EARLIER TRY")
    assert first1.replace("== AN EARLIER TRY OF THIS STEP ==\nXYZ", "").split() == first0.split()
    assert [x["kind"] for x in seen["items"]][:2] == ["reply", "result"] and seen["told"]["by"] == "slot3|t"


def test_the_loop_writes_the_share_into_the_gate(tmp_path):
    import loop as LP
    for name, more in (("on", ["--earlier-share", "pick=0.5,door=0.25"]), ("off", []), ("far", ["--earlier-share", "0.5", "--earlier-tol", "70"])):
        a = LP.parser().parse_args(["--run", str(tmp_path / name), "--policy", "http://127.0.0.1:1/v1", "--train-cards", "5", *more])
        a.ensure = ""
        lp = LP.Loop(a)
        lp.open(0)
        g = json.loads((tmp_path / name / "gate" / "gate.json").read_text())
        assert g.get("earlier") == {"on": {"share": {"pick": 0.5, "door": 0.25}}, "off": None, "far": {"share": 0.5, "tol": 70.0}}[name]
    assert "earlier_share" in LP.CONTROL and "earlier_tol" in LP.CONTROL


def test_a_told_try_counts_for_no_share_of_the_plain_ones_and_is_no_baseline_of_theirs(tmp_path):
    from rua.rl_lab import reward as RW, textvalue as TV
    from rua.tests.test_rl_nearstart_1222 import row, run_of
    plain = {1: [row(1, 1, [0.0, 0.1, 0.2]), row(2, 1, [0.0, 0.3])], 2: [row(1, 2, [0.0, 0.0, 0.1]), row(2, 2, [0.0, 0.5], ok=True)]}
    more = {s: rs + [row(3, s, [0.0, 0.6, 1.0], ok=True, start=E.START)] for s, rs in plain.items()}
    a, b = RW.score_round(run_of(tmp_path / "a", plain), 0), RW.score_round(run_of(tmp_path / "b", more), 0)
    for k in ("S", "asked", "ok", "by_class"):
        assert a[k] == b[k], k
    assert b["by_start"][E.START]["pick"]["ok"] == 2
    v = lambda start: dict(RW.verb_of(row(1, 1, [0.0, 0.5], start=start)), task="T")  # noqa: E731
    assert RW.turn_record(v(E.START), {}, 0.0)["verb"] != RW.turn_record(v(None), {}, 0.0)["verb"]
    head = "== THE STEP ==\npick\n\n== FACTS ==\n- the vial stands at [0.5, 0.1, 1.0]\n\n== THE START ==\nleft hand open\n\n== CAMERAS ==\nnote"
    say = lambda t: [{"role": "user", "content": t}]  # noqa: E731
    assert TV.words(say(head)) == TV.words(say(head + "\n\n== AN EARLIER TRY OF THIS STEP ==\nmove: stopped [0.9, 0.9, 0.9]"))      # the value that reads the text reads the same start
