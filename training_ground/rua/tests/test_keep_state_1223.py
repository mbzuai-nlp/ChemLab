"""HOST2_KEEP_STATE (rua/host2/keep_state.py): a feedback over 4,000 characters keeps its [state] lines and every call's line; one that fits is not touched."""
import pytest

from rua.host2 import keep_state as KS
from rua.host2 import step_session as SS

STATE = "[state] left hand [0.235, 0.471, 0.997], fingers forward, holding qtube15_1_cap\n[state] right hand [0.21, -0.402, 1.077], holding nothing\n[state] robot at ws_icpe; 81 robot calls left"


def parts(n, out=300, line=260, err=None):
    p = ["[output]\n" + "\n".join(f"{{'control': 'turn', 'i': {i}, " + "x" * out + "}" for i in range(n))]
    if err:
        p.append(err)
    return p + ["[robot calls]\n" + "\n".join(f"{i}. turn(left, about the vertical, angle_deg {i}): " + "y" * line for i in range(1, n + 1)) + "\n[not run] 2 calls after it", STATE]


def test_what_fits_is_not_touched():
    p = parts(3)
    assert KS.fitted(p, 4000) == "\n".join(p) and len("\n".join(p)) < 4000


@pytest.mark.parametrize("n", [7, 9, 12])
def test_the_print_goes_first(n):
    p = parts(n, line=170, err="[stopped] EPISODE_OVER: the episode is over (step_cap) (line 9)")
    t = KS.fitted(p, 4000)
    assert not "\n".join(p)[:4000].endswith("calls left") and len(t) <= 4000           # as it is cut today: the last lines are gone
    assert t.endswith(STATE) and p[2] in t and p[1] in t                               # every call's line whole, the reason of the stop, the state
    assert t.startswith("[output]\n{'control': 'turn', 'i': 0") and "characters of this print left out" in t


def test_then_the_calls_lines_alike():
    p = parts(12, line=600)
    t = KS.fitted(p, 4000)
    assert len(t) <= 4000 and t.endswith(STATE) and "[not run] 2 calls after it" in t
    for i in range(1, 13):
        assert f"\n{i}. turn(left, about the vertical, angle_deg {i}): y" in t
    short = parts(12, line=600)
    short[1] = short[1].replace("5. turn(left, about the vertical, angle_deg 5): " + "y" * 600, "5. hand(left, open): reached")
    assert "\n5. hand(left, open): reached\n" in KS.fitted(short, 4000)                 # a short line is not cut


def test_middle():
    s = "".join(chr(97 + i % 26) for i in range(1000))
    m = KS.middle(s, 300)
    assert len(m) <= 300 and m[:50] == s[:50] and m[-20:] == s[-20:] and KS.middle(s, 1000) == s


def test_no_print_at_all():
    p = parts(12, line=600)[1:]
    t = KS.fitted(p, 4000)
    assert len(t) <= 4000 and t.endswith(STATE) and "\n12. turn(" in t


class _Res:
    rejected = stopped = infra = error = value = None
    wall_s, stdout = 0.1, "p" * 5000


def _snippet(monkeypatch, on):
    monkeypatch.setenv(KS.ENV, on)
    s = SS.StepSession.__new__(SS.StepSession)
    s.tool_wall, s.rejected, s.errors, s.over, s.link, s.state_now = 0.0, 0, 0, None, None, {}

    class Box:
        def run(self, code):
            s.turn["calls"] += [f"move(left -> [0.1, 0.2, {i}]): reached" for i in range(4)]
            return _Res()
    s.box = Box()
    s._not_run_line = lambda: ""
    return s.run_snippet("x")[0]


def test_in_the_session(monkeypatch):
    monkeypatch.setattr(SS, "state_line", lambda st: "robot at a; 9 robot calls left")
    was, now = _snippet(monkeypatch, "0"), _snippet(monkeypatch, "1")
    assert was == ("[output]\n" + "p" * 5000)[:4000]
    assert now.endswith("4. move(left -> [0.1, 0.2, 3]): reached\n[state] robot at a; 9 robot calls left") and len(now) <= 4000
