"""RUA_TURNS may give one step of one task its own number of turns ("l6_lab1_gc_monitored_ester:166=36"); every other step keeps its class's."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
T = "l6_lab1_gc_monitored_ester"


@pytest.mark.parametrize("turns, want", [
    ("12,pipette=24", (24, 24, 24)), (f"12,pipette=24,{T}:166=36,{T}:238=36", (36, 24, 36)), (f"12,pipette=24,l6_lab3_calcination:166=36", (24, 24, 24))])
def test_only_the_named_step(monkeypatch, tmp_path, turns, want):
    from rua.host2 import step_session as SS
    from rua.host2.labtask import run as LR
    monkeypatch.setenv("RUA_TURNS", turns)
    seen = []

    class Ses(SS.StepSession):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            seen.append(self.turns)
            raise KeyboardInterrupt

    monkeypatch.setattr(SS, "StepSession", Ses)
    for k in (166, 190, 238):
        c = type("C", (), {"post": lambda s, p, b, k=k: {"ep": "e", "step_task": f"{T}/v{k}/pipette", "verb_class": "pipette", "facts": "", "state": {}, "instruction": "x"}, "get": lambda s, p: {}})()
        r = LR.HostRunner(c, lambda st: SS.StandIn(["```python\ndone()\n```"]), out_dir=str(tmp_path / "s"), log=lambda m: None)
        r.info, r.manuals = {"controls": ["move", "hand", "actuate"]}, {"pipette": "m"}
        with pytest.raises(KeyboardInterrupt):
            r.run({"verb_class": "pipette", "k": k}, None)
    assert tuple(seen) == want
