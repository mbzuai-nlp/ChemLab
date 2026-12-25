"""rua/rl_lab/waypay.py (key "way_pay"): what a way of the hand earned in one thing is added to the credit of the answers that go that way."""
import json
from pathlib import Path

import numpy as np

from rua.rl_lab import waypay as WP

TEXT = """== THE START ==
[state] left hand [0.266, 0.179, 1.150], fingers forward, palm right (ypr [0, 0, -90]), shape open, opening 177 mm, holding {hold}
[state] right hand [0.266, -0.179, 1.150], fingers forward, palm left (ypr [0, 0, 90]), shape open, opening 177 mm, holding nothing
"""


def row(code, hold="nothing", item="vial_1", cls="uncap", ep="e1", k=1, turn=1, adv=0.0, **meta):
    return {"messages": [{"role": "system", "content": "x"}, {"role": "user", "content": [{"type": "text", "text": TEXT.format(hold=hold)}]}], "reply": f"I go.\n```python\n{code}\n```",
            "adv": adv, "meta": dict(ep=ep, k=k, key=f"{k}|Uncap {item}.", turn=turn, item=item, verb_class=cls, step_task="l6_labx/v1/uncap", **meta)}


def way(turned, tilted, hand="left"):
    return f"r = move('{hand}', [0.8, 0.4, 1.21], fingers='forward', palm='down', yaw_deg={45 if turned else 0}, pitch_deg={15 if tilted else 0})\nprint(r['status'])\nif r['status'] == 'reached':\n    print(hand('{hand}', 'nip'))"


def test_the_way_is_read_from_the_code():
    w = WP.way_of(row(way(False, True)))
    assert (w["hand"], w["turn"], w["palm"], w["order"], w["shape"], w["phase"], w["z"]) == ("left", "straight a little down", "down", "one go", "nip", "empty", 1.21)
    assert WP.way_of(row(way(True, False)))["turn"] == "out level" and WP.way_of(row(way(True, False, "right")))["turn"] == "in level"      # (a left hand turned to the left; a right one to the left)
    assert WP.way_of(row("print(state())")) is None and WP.way_of(row("done()")) is None
    assert WP.way_of({"messages": [], "reply": "no code"}) is None and WP.way_of(dict(row(""), reply="no code here")) is None
    assert WP.way_of(row("move('left', [0.8, 0.4, 1.3])", hold="vial_1")) is None                         # carried on as it is held: no way chosen
    assert WP.way_of(row("move('left', [0.8, 0.4, 1.3], fingers='down', palm='back', yaw_deg=40)", hold="vial_1"))["phase"] == "full"
    assert WP.way_of(row("while True:\n    pass")) is None                                                # ends by the sandbox's own clock


def lines(n, item, pay, seed=0, share=.2, rnd=0):
    """n tries, one answer each: turned with probability `share`; pay(turned) + noise."""
    rng = np.random.default_rng([seed, rnd])
    out = []
    for i in range(n):
        t = rng.random() < share
        out.append(WP.line_of(row(way(t, False), item=item, ep=f"e{rnd}_{item}_{i}"), pay(t) + rng.normal(0, .3)))
    return out


def rounds(pays, n=6, share=.2, m=20):
    return [(r, [x for j, (item, pay) in enumerate(pays.items()) for x in lines(n, item, pay, j, share, r)]) for r in range(1, m + 1)]


def test_only_what_belongs_to_the_thing_is_paid():
    flat, turned_good = (lambda t: 0.0), (lambda t: .8 if t else -.2)
    many = {f"{c}_bottle": flat for c in "abcdefgh"}
    w = WP.Ways(rounds({"vial": turned_good, **many}), 1.0)
    now = [*lines(40, "vial", flat, 9, .2, 99), *lines(40, "a_bottle", flat, 9, .2, 99), *lines(9, "new_thing", flat, 9, .5, 99), None]
    e = w.extras(now)
    t = [x["turn"].startswith("out") if x else None for x in now]
    g = lambda a, b, f: float(np.mean([e[i] for i in range(a, b) if t[i] == f]))
    assert g(0, 40, True) - g(0, 40, False) > .4 and g(0, 40, True) > 0 > g(0, 40, False)
    assert abs(g(40, 80, True) - g(40, 80, False)) < .2
    assert e[80:] == [0.0] * 10                                                                            # nothing known of it; no way
    assert abs(sum(e)) < 1e-3                                                                              # the round's credits keep their sum
    same = WP.Ways(rounds({k: turned_good for k in ("vial", *many)}), 1.0)                                    # the whole kind earns so: the credit itself tells it
    e = same.extras(now)
    assert abs(g(0, 40, True) - g(0, 40, False)) < .15


def test_it_ends_when_the_way_is_the_usual_one():
    good = lambda t: .8 if t else -.2
    rare = WP.Ways(rounds({"vial": good, **{f"{c}_bottle": (lambda t: 0.0) for c in "abcdefgh"}}), 1.0)
    old = rounds({"vial": good, **{f"{c}_bottle": (lambda t: 0.0) for c in "abcdefgh"}})
    late = old[:-3] + [(r, [x for x in ls if x["thing"] != "vial"] + lines(6, "vial", good, 0, .97, r)) for r, ls in old[-3:]]
    usual = WP.Ways(late, 1.0)
    now = [WP.line_of(row(way(i == 0, False), item="vial", ep=f"n{i}"), 0.0) for i in range(5)]
    allt = [WP.line_of(row(way(True, False), item="vial", ep=f"n{i}"), 0.0) for i in range(12)]
    assert rare.extras(now)[0] > .3
    assert max(abs(x) for x in usual.extras(allt)) < .1


def test_cut_and_multiple():
    p = rounds({"vial": lambda t: 2.0 if t else -.5, **{f"{c}_bottle": (lambda t: 0.0) for c in "abcdefgh"}})
    now = lines(20, "vial", lambda t: 0.0, 5, .3, 77)
    a, b, c = (WP.Ways(p, m).extras(now) for m in (0.0, .1, 50.0))
    assert not any(a) and max(b) > 0 and max(c) <= 2 * WP.CUT and max(c) > 5 * max(b)


def test_rounds_with_and_without_a_file(tmp_path):
    run = tmp_path / "run"
    for r, ls in rounds({"vial": lambda t: .8 if t else -.2, "x_bottle": lambda t: 0.0}, 5, .3, 12):
        d = run / f"round_{r:04d}"
        d.mkdir(parents=True)
        rng = np.random.default_rng(r)
        with open(d / "samples.jsonl", "w") as f:
            for i in range(12):
                t = bool(rng.random() < .3)
                f.write(json.dumps(row(way(t, False), item="vial" if i % 2 else "x_bottle", ep=f"r{r}_{i}", adv=(.8 if t and i % 2 else 0.0) + .5, way_pay=.5)) + "\n")
    w = WP.before(run, 13, 1.0)
    assert (run / "round_0005" / "ways.jsonl").exists() and len(WP.lines_of(run / "round_0005")) == 12
    assert {x["credit"] for x in WP.lines_of(run / "round_0005")} <= {0.0, .8}                                # the credit without the addition
    now = [WP.line_of(row(way(i < 2, False), item="vial", ep=f"n{i}"), 0.0) for i in range(6)]
    assert w.extras(now)[0] > .05 > w.extras(now)[5]
    new = tmp_path / "new"
    new.mkdir()
    n = WP.gather(run, new / WP.OLD, last=11)
    assert n == 11 * 12 and {json.loads(x)["round"] for x in (new / WP.OLD).read_text().splitlines()} == set(range(-10, 1))
    assert WP.before(new, 1, 1.0).extras(now)[0] > .05
    assert WP.before(new, 26, 1.0).own == {} and WP.before(tmp_path / "none", 5, 1.0).extras(now) == [0.0] * 6


def test_a_round_is_scored_with_it_and_without_it(tmp_path):
    from rua.rl_lab import reward as RL
    from rua.tests import test_rl_reward_1222 as T
    vs = [RL.verb_of(T.row([0.05, 0.3, 1.0], ok=True, cls="uncap", k=k, ep=f"e{k}")) for k in range(1, 9)]
    f = tmp_path / "samples_r0099.jsonl"
    f.write_text("".join(json.dumps({k: v for k, v in row(way(v["k"] < 3, False), item="vial", ep=v["ep"], k=v["k"], turn=t).items() if k != "adv"}) + "\n" for v in vs for t in (1, 2)))

    def go(name, **kw):
        st = RL.score([("d", [dict(v) for v in vs], [], f)], tmp_path / name, **kw)
        return st, [json.loads(x) for x in (tmp_path / name / "samples.jsonl").read_text().splitlines()]
    p = rounds({"vial": lambda t: 1.2 if t else -.3, **{f"{c}_bottle": (lambda t: 0.0) for c in "abcdefgh"}})
    st0, a = go("off")
    st1, b = go("on", way_pay=WP.Ways(p, 1.0))
    assert "way_pay" not in st0 and not (tmp_path / "off" / "ways.jsonl").exists() and not any("way_pay" in r["meta"] for r in a)
    assert (tmp_path / "off" / "turns.json").read_bytes() == (tmp_path / "on" / "turns.json").read_bytes() and st1["S"] == st0["S"] and st1["way_pay"]["rows"] == len(b) == 16
    for x, y in zip(a, b):
        assert abs(max(-RL.ADV_MAX, min(RL.ADV_MAX, x["adv"] + y["meta"].get("way_pay", 0.0))) - y["adv"]) < 2e-5 and x["ret"] == y["ret"]
        assert (y["meta"]["way_pay"] > .3) == (y["meta"]["k"] < 3)
    assert [round(x["credit"], 4) for x in WP.lines_of(tmp_path / "on")] == [round(x["adv"], 4) for x in a]


def test_the_loop_hands_it_on():
    src = (Path(WP.__file__).with_name("loop.py")).read_text(encoding="utf-8")
    assert '"way_pay"' in src.split("CONTROL = ")[1].split("\n")[0] and 'how += ["--way-pay", self.a.way_pay] if self.a.way_pay else []' in src and '"--way-pay"' in src
