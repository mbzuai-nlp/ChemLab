"""12-25: HOST2_CAPS_APART stood twice in a cut's start script, :-1 and behind it :-0; the last one wins, so the simulator had 0 while the list of values said 1."""
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def twice(names):
    return sorted(n for n, k in Counter(names).items() if k > 1)


def test_no_switch_stands_twice_in_the_start_script():
    s = re.sub(r"\\\n", " ", (ROOT / "rua/rl_lab/host_up.sh").read_text())
    said = [re.findall(r"(?:^|\s)((?:HOST2|RUA)_[A-Z0-9_]+)=", x) for x in s.splitlines() if not x.lstrip().startswith("#") and "start_host2" in x]
    assert said and max(map(len, said)) > 300
    assert twice(max(said, key=len)) == []


def test_no_value_stands_twice_in_a_cuts_lists():
    for f, pat in (("PLAN_ENV", r"^([A-Z][A-Z0-9_]*)="), ("SWITCHES.txt", r"^([A-Z][A-Z0-9_]*)="), ("SWITCHES.txt", r"^#PLAN ([A-Z][A-Z0-9_]*)=")):
        p = ROOT / f
        if p.is_file():
            assert twice(re.findall(pat, p.read_text(), re.M)) == [], (f, pat)
