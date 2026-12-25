"""One try, one policy it counts for: it_0001 was off a server for 45 s, two frozen tries went on with the newest policy and counted as it_0001's.
The client waits for the policy (rl_lab/policy.py STRAY_S); after that the try is played to its end, its row is infra (labtask/gate.py) and counts for nobody."""
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_rl_learner3_1223 as L3  # noqa: E402
import test_rl_trainer_1222 as TR  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def client(tmp_path, monkeypatch, shows, stray_s=30.0):
    """shows: what /v1/models lists, one after the other; the last one stays."""
    p, box = TR._client(tmp_path, monkeypatch, [TR._answer()])
    p.stray_s, box["looks"] = stray_s, 0

    def models():
        box["looks"] += 1
        names = shows.pop(0) if len(shows) > 1 else shows[0]
        return [{"id": "Qwen3.5-9B"}] + [{"id": n, "parent": "Qwen3.5-9B"} for n in names]
    monkeypatch.setattr(p, "_models", models)
    return p, box


def asked(box):
    return [b.get("lora_path") for b in box["bodies"]]


def test_a_frozen_try_waits_for_its_policy(tmp_path, monkeypatch):
    p, box = client(tmp_path, monkeypatch, [["it_0001", "it_0013"], ["it_0013"], [], ["it_0013"], ["it_0001", "it_0013"]])
    p.context(round=13, ep="e", k=4, key="4|x", frozen="it_0001")
    TR._ask(p), TR._ask(p)
    assert asked(box) == ["it_0001", "it_0001"] and p.strayed is None and box["looks"] == 5


def test_it_does_not_wait_for_ever_and_says_that_it_strayed(tmp_path, monkeypatch):
    p, box = client(tmp_path, monkeypatch, [["it_0001", "it_0013"], ["it_0013"]], stray_s=0.05)
    p.context(round=13, ep="e", k=4, key="4|x", frozen="it_0001")
    TR._ask(p), TR._ask(p)
    assert asked(box) == ["it_0001", "it_0013"] and p.strayed == {"asked": "it_0001", "by": "it_0013"} and p.waited_s >= 0.05
    looks = box["looks"]
    TR._ask(p)
    assert box["looks"] == looks + 1                                                          # it waits once a try
    p.context(round=13, ep="e", k=5, key="5|y", frozen=None)
    TR._ask(p)
    assert p.strayed is None and asked(box)[-1] == "it_0013" and box["looks"] == looks + 2    # the next one is a trained try: nothing to wait for


def test_a_trained_try_does_not_go_back_to_an_older_policy(tmp_path, monkeypatch):
    p, box = client(tmp_path, monkeypatch, [["it_0001", "it_0013"], [], ["it_0001"], ["it_0001", "it_0012"], ["it_0001", "it_0012", "it_0014"]])
    p.context(round=13, ep="e", k=4, key="4|x", frozen=None)
    TR._ask(p), TR._ask(p)
    assert asked(box) == ["it_0013", "it_0014"] and p.strayed is None                         # a newer one is how training goes
    p, box = client(tmp_path / "b", monkeypatch, [["it_0001", "it_0013"], ["it_0001"]], stray_s=0.05)
    p.context(round=13, ep="e", k=4, key="4|x", frozen=None)
    TR._ask(p), TR._ask(p)
    assert asked(box) == ["it_0013", "it_0001"] and p.strayed == {"asked": "it_0013", "by": "it_0001"}


def test_the_loop_may_go_back_the_next_try_is_the_older_policys(tmp_path, monkeypatch):
    p, box = client(tmp_path, monkeypatch, [["it_0001", "it_0013"], ["it_0001", "it_0012"]], stray_s=0.05)
    p.context(round=13, ep="e", k=4, key="4|x", frozen=None)
    TR._ask(p)
    p.context(round=13, ep="e", k=5, key="5|y", frozen=None)
    TR._ask(p), TR._ask(p)
    assert asked(box) == ["it_0013", "it_0012", "it_0012"] and p.strayed is None              # played whole by it_0012: its own rows say so


def test_a_frozen_try_between_them_changes_nothing_for_the_trained_ones(tmp_path, monkeypatch):
    p, box = client(tmp_path, monkeypatch, [["it_0001", "it_0013"]])
    for f in (None, "it_0001", None):
        p.context(round=1, ep="e", key="k", frozen=f)
        TR._ask(p)
    assert asked(box) == ["it_0013", "it_0001", "it_0013"] and box["looks"] == 3
    p, box = client(tmp_path / "b", monkeypatch, [[]])                                        # a run that begins with the base model, a server of merged weights
    p.context(round=1, ep="e", key="k")
    TR._ask(p)
    assert asked(box) == [None] and box["looks"] == 1 and p.strayed is None


def test_its_row_counts_for_nobody_and_the_driver_goes_on(tmp_path):
    from rua.rl_lab import reward as RW
    g = L3.gate_of(tmp_path, {"policy": "it_0001", "share": 1.0})
    g.marks({"k": 3, "instruction": "i3"}, NS(step="s"), {})
    e = {"step": "s", "instruction": "i3", "k": 3, "n": 3, "verb_class": "pick", "turns": 5, "verdict": {"success": True, "code": "OK"}, "reward": []}
    g.verb(dict(e, strayed={"asked": "it_0001", "by": "it_0013"}))
    row = json.loads((g.out / "verbs.jsonl").read_text())
    assert row["verdict"] == {"success": True, "code": "OK", "infra": True} and row["frozen"] == "it_0001" and row["strayed"]["by"] == "it_0013"
    assert RW.verb_of(row)["infra"] and g.p["calls_total"] == 5 and g.p["n"] == 4             # the calls were made, the list goes on
    g.verb(e)
    assert not RW.verb_of(json.loads((g.out / "verbs.jsonl").read_text().splitlines()[1]))["infra"]


RUN = """
import sys
from rua.host2 import step_session as SS
from rua.host2.labtask import standin_run as R
class M(SS.StandIn):                                    # every third asked try strays
    strayed, n = None, 0
    def context(self, **kw):
        M.n += 1
        self.strayed = {"asked": "it_0001", "by": "it_0013"} if M.n % 3 == 0 else None
SS.StandIn = M
sys.exit(R.main(sys.argv[1:]))
"""


def test_in_a_whole_run_the_scene_is_not_opened_again_for_it(tmp_path):
    r = subprocess.run([sys.executable, "-B", "-c", RUN, "--task", "l6_lab1_gc_monitored_ester", "--out", str(tmp_path / "o"), "--gate", str(tmp_path / "g"), "--rounds", "9,3"],
                       cwd=REPO, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    rows = [json.loads(x) for x in (tmp_path / "o/verbs.jsonl").read_text().splitlines()]
    tries = [x for x in rows if x.get("kind") != "episode" and x.get("start")]
    bad = [x for x in tries if x.get("strayed")]
    assert len(tries) >= 12 and len(bad) == len(tries) // 3 and all(x["verdict"].get("infra") and x["verdict"]["success"] for x in bad)
    assert not any(x["verdict"].get("infra") for x in tries if not x.get("strayed")) and len({x["ep"] for x in tries}) == 1
