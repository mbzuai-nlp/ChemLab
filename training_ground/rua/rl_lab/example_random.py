"""example_random.py PORT [REPLIES]: a random policy on the whole lab task, the smallest use of rua.rl_lab.env (no model, no training)."""
import random
import sys


def random_reply(rng) -> str:
    """One to three random controls of the body, sometimes done()."""
    lines = []
    for _ in range(rng.randint(1, 3)):
        side, xyz = rng.choice(("left", "right")), [round(rng.uniform(a, b), 2) for a, b in ((0.25, 0.75), (-0.45, 0.45), (0.7, 1.4))]
        lines.append("print(" + rng.choice((f"move({side!r}, {xyz})", f"hand({side!r}, {rng.choice(('pinch', 'power'))!r}, value={rng.choice((-1, 1))})",
                                            f"turn({side!r}, [0, 0, 1], {rng.randint(-90, 90)})", f"press({side!r}, {xyz}, [1, 0, 0])", "tuck()")) + ")")
    return "```python\n" + "\n".join(lines + (["done()"] if rng.random() < 0.1 else [])) + "\n```"


class Baseline:
    """The two no-model policies of evaluate.py in the driver's model place: 'random' (above) and 'nothing' (done() at once)."""
    provider, verb_calls, verb_wall_s, max_tokens, session = "baseline", None, None, None, None

    def __init__(self, name, seed=0):
        self.model, self.rng = name, random.Random(seed)

    def generate(self, contents, **_):
        if self.model == "nothing":
            from rua.rl_lab.env import last_turn
            last_turn(self.session)                     # done() at once, and it counts
        return type("Reply", (), {"text": "```python\ndone()\n```" if self.model == "nothing" else random_reply(self.rng)})()


if __name__ == "__main__":
    from rua.rl_lab.env import RuaLabEnv

    rng, total, left = random.Random(0), 0.0, int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
    with RuaLabEnv(port=int(sys.argv[1])) as env:
        obs = env.reset()                               # the whole task from its first command, failed verbs finished by the helper
        while obs is not None and left > 0:
            verb = obs["verb"]                          # obs["messages"]: what a model would be shown
            obs, reward, done, info = env.step(random_reply(rng))
            total, left = total + reward, left - 1
            print(f"{verb['key'][:60]:<60} turn {verb['turn']:>2} reward {reward:+.3f} total {total:.3f}", flush=True)
        print("ended:", env.info.get("episode"))
