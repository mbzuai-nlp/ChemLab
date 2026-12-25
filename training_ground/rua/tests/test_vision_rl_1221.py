"""12-21 night: camera pictures in the step session (rua/host2/vision) and the RL rollout bookkeeping (rua/rl_lab) - no simulator,
no model, no card."""
import json

import numpy as np

from rua.host2 import step_session as SS
from rua.host2.vision import export as EX
from rua.host2.vision import route as VR
from rua.tests.test_localmodel_1220 import START, _Link, _Model


def test_tri_fan_splits_polygons_and_keeps_their_face():
    tris, face = EX.tri_fan([3, 4, 5], list(range(12)))
    assert len(tris) == 1 + 2 + 3 and sorted(face.tolist()) == [0, 1, 1, 2, 2, 2]
    assert [3, 4, 5] in tris.tolist() and [3, 5, 6] in tris.tolist() and [7, 10, 11] in tris.tolist()
    t3, f3 = EX.tri_fan([3, 3], [0, 1, 2, 2, 1, 3])
    assert t3.tolist() == [[0, 1, 2], [2, 1, 3]] and f3.tolist() == [0, 1]


def test_camera_pose_is_link_pose_times_mount():
    s = float(np.sqrt(0.5))
    pos, quat = VR.camera_pose([1.0, 2.0, 3.0, 0.0, 0.0, s, s], {"xyz": [0.1, 0.0, 0.0], "rpy": [0.0, 0.0, 0.0]})   # link yawed +90 deg
    assert np.allclose(pos, [1.0, 2.1, 3.0], atol=1e-6) and np.allclose(quat, [0, 0, s, s], atol=1e-6)
    pos, quat = VR.camera_pose([0, 0, 0, 0, 0, 0, 1], {"xyz": [0, 0, 0], "rpy": [0.0, np.pi / 2, 0.0]})                 # pitched down 90 deg
    assert np.allclose(VR.qrot(quat, [1, 0, 0]), [0, 0, -1], atol=1e-6)


def test_the_default_body_has_three_cameras_on_links_of_its_model():
    cams = VR.cameras_of("unitree_g1d_dex3")
    assert [c["name"] for c in cams] == ["head", "left wrist", "right wrist"]
    urdf = open("rua/bodies/unitree_g1d_dex3/model/g1_d_with_dex3_1.urdf").read()
    assert all(f'<link name="{c["link"]}"' in urdf for c in cams)


class _Eyes:
    def __init__(self):
        self.n = 0

    def frames(self, link):
        self.n += 1
        return [("head", b"JPG%d" % self.n), ("left wrist", b"L"), ("right wrist", b"R")]


def test_step_session_sends_the_newest_pictures_each_turn():
    m = _Model("```python\nstate()\n```")
    seen = []
    gen = m.generate
    m.generate = lambda contents, **kw: (seen.append(list(contents)), gen(contents, **kw))[1]
    m.verb_calls = 2
    eyes = _Eyes()
    r = SS.StepSession(_Link("unitree_g1d_dex3"), START, m, eyes=eyes).run()
    assert r["turns"] == 2 and eyes.n == 2 and "frames_s" in r
    for k, c in enumerate(seen, 1):
        assert SS.CAMERAS_NOTE in c
        i = c.index("== CAMERAS NOW ==")
        assert c[i + 1:i + 7] == ["head camera:", {"jpeg": b"JPG%d" % k}, "left wrist camera:", {"jpeg": b"L"}, "right wrist camera:", {"jpeg": b"R"}]
        assert c[-1].startswith(f"== YOUR TURN {k} ") and sum(isinstance(p, dict) for p in c) == 3     # only the newest pictures


def test_step_session_without_eyes_is_text_only(monkeypatch):
    monkeypatch.delenv("RUA_VISION_URL", raising=False)
    m = _Model("```python\ndone()\n```")
    seen = []
    gen = m.generate
    m.generate = lambda contents, **kw: (seen.append(list(contents)), gen(contents, **kw))[1]
    SS.StepSession(_Link("unitree_g1d_dex3"), START, m).run()
    assert all(isinstance(p, str) for p in seen[0]) and SS.CAMERAS_NOTE not in seen[0]


def test_a_turn_without_its_pictures_is_an_infrastructure_ending():
    class Broken:
        def frames(self, link):
            raise RuntimeError("no renderer")
    r = SS.StepSession(_Link("unitree_g1d_dex3"), START, _Model("```python\ndone()\n```"), eyes=Broken()).run()
    assert r["turns"] == 0 and "camera pictures" in r["error"]


def _episode(d, name, oks, task="t"):
    ep = d / name
    ep.mkdir(parents=True)
    verbs, rows = [], []
    for k, ok in enumerate(oks, 1):
        st = f"{task}/v{k}/base"
        verbs.append({"k": k, "verb_class": "base", "instruction": f"go {k}", "step": k,
                      "verdict": {"success": ok is True, "code": "OK" if ok is True else "NO", "progress": 0.0 if ok in (True, False) else ok, "ep_step": st}})
        rows.append({"messages": [], "reply": "x", "meta": {"step_task": st, "turn": 1, "finish": "stop"}})
    (ep / "labtask.json").write_text(json.dumps({"end": "wall_cap", "verbs": verbs, "commands": []}))
    (ep / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_score_gives_each_call_its_verbs_return_minus_the_rounds_mean(tmp_path):
    from rua.rl_lab import collect as C
    _episode(tmp_path, "ep_1", [True, True])
    _episode(tmp_path, "ep_2", [True, False])
    _episode(tmp_path, "ep_3", [False, False])
    (tmp_path / "ep_4").mkdir()                                              # a driver that never wrote its record
    C.main(["score", "--out", str(tmp_path), "--gamma", "0.5"])
    st = json.loads((tmp_path / "stats.json").read_text())
    assert st["episodes"] == 4 and st["episodes_used"] == 3 and st["by_class"]["base"] == {"attempts": 6, "ok": 3, "rate": 0.5, "codes": {"OK": 3, "NO": 3}}
    rows = [json.loads(x) for x in (tmp_path / "samples.jsonl").read_text().splitlines()]
    ret = {(r["meta"]["ep"], r["meta"]["step_task"]): r["meta"]["verb_return"] for r in rows}
    assert ret[("ep_1", "t/v1/base")] == 1.5 and ret[("ep_2", "t/v1/base")] == 1.0 and ret[("ep_3", "t/v1/base")] == 0.0
    adv = {(r["meta"]["ep"], r["meta"]["step_task"]): r["adv"] for r in rows}
    assert adv[("ep_1", "t/v1/base")] > 0 > adv[("ep_3", "t/v1/base")] and adv[("ep_1", "t/v2/base")] > 0 > adv[("ep_2", "t/v2/base")]
    assert abs(sum(r["adv"] ** 2 for r in rows) / len(rows) - 1.0) < 1e-3   # unit spread over the round


def test_verb_reward_uses_the_judges_progress_when_not_done():
    from rua.rl_lab import collect as C
    assert C.verb_reward({"verdict": {"success": True, "progress": 0.2}}) == 1.0
    assert C.verb_reward({"verdict": {"success": False, "progress": 0.4}}) == 0.2
    assert C.verb_reward({"verdict": {"success": False}}) == 0.0


def test_a_late_turn_is_compared_only_with_verbs_that_got_that_far(tmp_path):
    """Verbs that fail run more turns.  A call at turn 2 is judged against the verbs that reached turn 2, so being late in a
    failing verb is not by itself a minus (the per-verb mean made the model stop looking at the state, 12-21 pilot round 2)."""
    from rua.rl_lab import collect as C
    for name, ok, turns in (("ep_1", True, 1), ("ep_2", True, 1), ("ep_3", True, 1), ("ep_4", False, 2), ("ep_5", False, 2), ("ep_6", False, 2)):
        _episode(tmp_path, name, [ok])
        f = tmp_path / name / "samples.jsonl"
        row = json.loads(f.read_text().splitlines()[0])
        f.write_text("".join(json.dumps(dict(row, meta=dict(row["meta"], turn=t))) + "\n" for t in range(1, turns + 1)))
    C.main(["score", "--out", str(tmp_path)])
    rows = [json.loads(x) for x in (tmp_path / "samples.jsonl").read_text().splitlines()]
    adv = {(r["meta"]["ep"], r["meta"]["turn"]): r["adv"] for r in rows}
    assert adv[("ep_1", 1)] > 0 > adv[("ep_4", 1)]              # turn 1: all six verbs are compared
    assert adv[("ep_4", 2)] == 0 == adv[("ep_6", 2)]            # turn 2: only the three failing ones got there, none is worse than the others


def test_the_policy_client_takes_the_name_the_server_gives(monkeypatch, tmp_path):
    """After a weight swap the server names its model by the merged folder; the client must follow (12-22: every driver stopped)."""
    import io
    from rua.rl_lab import policy as P
    monkeypatch.setattr(P.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(json.dumps({"data": [{"id": "/merged/abc"}]}).encode()))
    import rua.vlm.local_openai as L
    monkeypatch.setattr(L.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(json.dumps({"data": [{"id": "/merged/abc"}]}).encode()))
    p = P.RLPolicy(tmp_path / "o")
    assert p.model == "/merged/abc"
