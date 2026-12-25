"""curriculum.py --from: an earlier run's tries fade out of the choice of verbs; its last round counts as the round before the new run's first."""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO)]
from rua.rl_lab import curriculum as C, progress as P  # noqa: E402


def seen(monkeypatch, tmp_path, k):
    run, old = tmp_path / "new", tmp_path / "old"
    for r in (run, old):
        r.mkdir(exist_ok=True)
    (run / "fleet.json").write_text(json.dumps({"slots": {"1": {}}, "driver": {"task": "l6_lab5_parr_hydrogenation"}}))
    rows = {str(old): range(1, 26), str(run): range(1, k)}
    monkeypatch.setattr(P, "tries", lambda r, last=None: [{"task": "l6_lab5_parr_hydrogenation", "n": 3, "cls": "pick", "R": 0.5, "round": x, "of": Path(r).name} for x in rows[str(r)]])
    got = []
    monkeypatch.setattr(C, "worth", lambda ts, verbs: got.extend(ts) or {v["n"]: 0.1 for v in verbs})
    C.plan(run, k, others=[old])
    return sorted((t["of"], t["round"]) for t in got)


def test_the_window_slides_over_both(monkeypatch, tmp_path):
    n = C.LAST
    assert seen(monkeypatch, tmp_path, 1) == [("old", x) for x in range(26 - n, 26)]
    assert seen(monkeypatch, tmp_path, 4) == [("new", x) for x in (1, 2, 3)] + [("old", x) for x in range(26 - n + 3, 26)]
    assert not [x for x in seen(monkeypatch, tmp_path, n + 1) if x[0] == "old"]
