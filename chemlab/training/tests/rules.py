"""The rules of an episode (episode_rules.py): outcome, repeats, loops, notices, curriculum and its file, advantages.   python3 tests/rules.py"""
import os
import random
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import episode_rules as V

ok = True


def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print("%-84s %s %s" % (name, "OK" if cond else "FAIL", extra))


close = lambda a, b: abs(a - b) < 1e-9

# ---------------- outcome
check("outcome own submit: 0.5 q + 0.5 pass", close(V.outcome(0.6, True, False), 0.8) and close(V.outcome(0.6, False, False), 0.3))
check("outcome forced ending: pass half x 0.8, q unchanged", close(V.outcome(1.0, True, True), 0.9)
      and close(V.outcome(0.4, False, True), 0.2))
check("outcome q None -> 0, q clipped", close(V.outcome(None, False, False), 0.0) and close(V.outcome(1.7, False, False), 0.5))

# ---------------- repeats
rt = V.RepeatTracker()
F = "\n[exit 0 | lab time 0:01:00 of 2:00:00]"
seq = [("chemlab status", "idle" + F, 0), ("chemlab status", "idle\n[exit 0 | lab time 0:05:00 of 2:00:00]", 0),
       ("chemlab status", "running" + F, 0), ("chemlab pipette a b 1ml", "ok" + F, 0), ("chemlab pipette a b 1ml", "ok" + F, 0),
       ("chemlab run x --bad", "usage" + F, 2), ("chemlab run x --bad", "usage" + F, 2), ("chemlab run x --good", "ok" + F, 0),
       ("chemlab wait 30s", "waited" + F, 0), ("chemlab wait 30s", "waited" + F, 0), ("cat nofile", "No such file" + F, 1),
       ("cat nofile", "No such file" + F, 1), ("chemlab help gc", "help" + F, 0), ("chemlab help gc", "help" + F, 0)]
kinds = [rt.repeat_kind(c, o, e) for c, o, e in seq]
check("repeat (i): read-only query with unchanged reply (lab-time stamps ignored); changed reply free",
      kinds[0] is None and kinds[1] == "ro" and kinds[2] is None and kinds[13] == "ro", kinds)
check("repeat (ii): verbatim resend of a refused / errored command", kinds[6] == "refused" and kinds[11] == "refused", kinds)
check("normal repetition free (pipetting again, chemlab wait, a different fixed command)",
      kinds[4] is None and kinds[7] is None and kinds[9] is None and kinds[5] is None, kinds)

# ---------------- loops
def loop_run(turns, n=5):
    d = V.LoopDetector(n)
    return [d.feed(c, o, dt) for c, o, dt in turns]


same = [("chemlab status gc", "busy\n[exit 0 | lab time 0:%02d:00 of 2:00:00]" % 1, 0.0)] * 5
check("5 identical turns -> loop on the 5th", loop_run(same) == [False] * 4 + [True])
stamps = [("chemlab status gc", "busy at 0:01:0%d\n[exit 0 | lab time 0:01:0%d of 2:00:00]" % (k, k), 0.0) for k in range(5)]
check("replies differing only in lab-time stamps still count", loop_run(stamps)[-1] is True)
moved = [("chemlab status gc", "busy" + F, 0.0)] * 4 + [("chemlab status gc", "busy" + F, 30.0)]
check("lab time advanced -> no loop", not any(loop_run(moved)))
waits = [("chemlab wait 0s", "nothing" + F, 0.0)] * 6
check("wait-type commands exempt", not any(loop_run(waits)))
broken = [("chemlab status gc", "busy" + F, 0.0)] * 4 + [("ls", "a" + F, 0.0)] + [("chemlab status gc", "busy" + F, 0.0)] * 4
check("a different turn resets the count", not any(loop_run(broken)))
diff_reply = [("chemlab status gc", "busy %d" % k + F, 0.0) for k in range(6)]
check("same command, changing reply -> no loop", not any(loop_run(diff_reply)))
check("loop n = 0 -> off", not any(loop_run(same * 2, n=0)))

# ---------------- safety notice
MINOR = {"open_corrosive_or_toxic_outside_hood": "an open corrosive or toxic container outside the fume hood"}
t = V.safety_notice([{"kind": "safety", "rule": "open_corrosive_or_toxic_outside_hood", "container": "bottle_x"}], MINOR)
check("notice text", t == "lab notice: an open corrosive or toxic container outside the fume hood (bottle_x); "
      "see chemlab safety", t)
t2 = V.safety_notice([{"kind": "spill", "container": "beaker_1", "instrument": "balance", "reason": "the bottle overflowed"}], MINOR)
check("spill notice names container and instrument", t2 == "lab notice: a spill (beaker_1, balance): the bottle overflowed; "
      "see chemlab safety", t2)
# the place and the reason / numbers the event carries
t3 = V.safety_notice([{"kind": "safety", "rule": "open_corrosive_or_toxic_outside_hood", "container": "digitube_1", "station": "fume_hood",
                       "where": "digest_rack:T1", "where_note": "beside the fume hood, outside it"}], MINOR)
check("hood notice names the place", t3 == "lab notice: an open corrosive or toxic container outside the fume hood (digitube_1 at "
      "digest_rack:T1 - beside the fume hood, outside it); see chemlab safety", t3)
t4 = V.safety_notice([{"kind": "safety", "rule": "column_flooded", "instrument": "pilodist_pilodist104", "load_ml_h": 2050.3,
                       "capacity_ml_h": 948.7, "pressure_pa": 10000}], {"column_flooded": "the distillation column flooded"})
check("flood notice gives load and limit", t4 == "lab notice: the distillation column flooded (pilodist_pilodist104): load 2050 mL/h "
      "exceeds the limit 949 mL/h at 100 mbar; see chemlab safety", t4)
t5 = V.safety_notice([{"kind": "spill", "container": "evap_flask_250ml", "instrument": "ika_rv10_digital_v",
                       "cause": "condensate ran out of the condenser: no receiving flask"}], MINOR)
check("spill notice gives the cause", t5 == "lab notice: a spill (evap_flask_250ml, ika_rv10_digital_v): condensate ran out of the "
      "condenser: no receiving flask; see chemlab safety", t5)

# ---------------- curriculum
pool = {"a1": 1, "b1": 1, "c2": 2, "l4_x_s1001": 4, "l4_y_s1002": 4, "l4_z_s1003": 4}
cur = V.TaskCurriculum(pool, has_gold=lambda t: t != "l4_z_s1003")
rng = random.Random(0)
check("L4 start state: unlocked 0.5 / 0.75", cur.unlocked("l4_x_s1001") == [0.5, 0.75])
cur.record("a1", 0, 1, [True] * 15 + [False])          # 0.9375
check("L1: one group >= 0.9 is not enough", "a1" not in cur.retired)
ev = cur.record("a1", 0, 1, [True] * 16)
check("L1: two consecutive >= 0.9 -> retired, weight 0", "a1" in cur.retired and ev.get("retired") == "a1"
      and cur.weight("a1", 0) == 0.0)
cur.record("b1", 0, 1, [True] * 16)
cur.record("b1", 0, 1, [True] * 8 + [False] * 8)
cur.record("b1", 0, 1, [True] * 16)
check("L1: >= 0.9 not consecutive -> stays", "b1" not in cur.retired)
picks = {cur.choose("a1", 1, False, rng)[0] for _ in range(50)}
check("a row for a retired L1 task gets another L1 task", picks == {"b1"}, picks)
check("L2 row stays L2", {cur.choose("c2", 2, False, rng)[0] for _ in range(20)} == {"c2"})
ev = cur.record("l4_x_s1001", 0.75, 4, [True] * 16)
check("L4: a pass at a start that is not the lowest unlocked does not unlock", cur.unlocked("l4_x_s1001") == [0.5, 0.75] and not ev.get("unlocked"))
ev = cur.record("l4_x_s1001", 0.5, 4, [True] * 8 + [False] * 8)
check("L4: lowest unlocked start 0.5 at pass 0.5 -> 0.25 unlocked", cur.unlocked("l4_x_s1001") == [0.25, 0.5, 0.75]
      and ev.get("unlocked") == 0.25)
cur.record("l4_x_s1001", 0.25, 4, [True] * 7 + [False] * 9)
check("L4: 0.4375 < 0.5 -> no further unlock", cur.unlocked("l4_x_s1001") == [0.25, 0.5, 0.75])
cur.earliest["l4_y_s1002"] = 0.25
for _ in range(3):
    ev = cur.record("l4_y_s1002", 0.5, 4, [False] * 16)
check("L4: three consecutive all-fail groups -> weight 0.25 at that start and earlier ones, later start 1",
      cur.weight("l4_y_s1002", 0.5) == 0.25 and cur.weight("l4_y_s1002", 0.25) == 0.25 and cur.weight("l4_y_s1002", 0.75) == 1.0
      and ev.get("all_fail_x3"))
cnt = {0.25: 0, 0.5: 0, 0.75: 0}
for _ in range(4000):
    t, s = cur.choose("l4_x_s1001", 4, False, rng)
    if t == "l4_y_s1002":
        cnt[s] += 1
check("... so the task's later start is preferred", cnt[0.75] > 3 * max(cnt[0.5], cnt[0.25]), cnt)
cur.record("l4_y_s1002", 0.75, 4, [True] * 4 + [False] * 12)       # 0.25: in the 0.1-0.9 band
check("prefer pass 0.1-0.9: weight 3", cur.weight("l4_y_s1002", 0.75) == 3.0 and cur.weight("l4_x_s1001", 0.75) == 1.0)
sc = {cur.choose("l4_x_s1001", 4, True, rng) for _ in range(200)}
check("scratch slot: always start 0, any L4 task (gold or not)", {s for _, s in sc} == {0.0}
      and {t for t, _ in sc} == {"l4_x_s1001", "l4_y_s1002", "l4_z_s1003"})
pre = {cur.choose("l4_x_s1001", 4, False, rng) for _ in range(400)}
check("prefix slot: only gold tasks, only unlocked starts > 0", all(t != "l4_z_s1003" and s > 0 and s in cur.unlocked(t)
                                                                    for t, s in pre), sorted(pre))
# annealing
check("annealing: never seen -> process on", cur.process_on("l4_z_s1003", 0.0))
cur.record("l4_z_s1003", 0.0, 4, [True] * 6 + [False] * 10)       # 0.375 > 0.3
check("annealing: last group 0.375 > 0.3 -> process off", not cur.process_on("l4_z_s1003", 0.0))
cur.record("l4_z_s1003", 0.0, 4, [True] * 4 + [False] * 12)       # 0.25
check("annealing: pass rate drops to 0.25 -> process back", cur.process_on("l4_z_s1003", 0.0))
cur.record("l4_z_s1003", 0.0, 4, [True] * 5 + [False] * 11)       # 0.3125
check("annealing is per (task, start)", not cur.process_on("l4_z_s1003", 0.0) and cur.process_on("l4_z_s1003", 0.5))
check("a group with < 2 counted episodes (infra excluded) is not recorded", cur.record("c2", 0, 2, [True]) == {}
      and cur.last("c2", 0) is None)
fd, path = tempfile.mkstemp(suffix=".json")
cur.save(path)
import json
cur2 = V.TaskCurriculum(pool).load(json.load(open(path)))
os.remove(path)
check("state save / load round trip", cur2.to_json() == cur.to_json() and cur2.unlocked("l4_x_s1001") == [0.25, 0.5, 0.75])

# ---------------- LOO + batch std - the numbers the estimator uses (turn_reward_adv.loo_scores)
sys.path.insert(0, HERE)
try:
    import turn_reward_adv as RA
    d, scale = RA.loo_scores({"g1": [1.0, 0.0, 0.0, 0.0], "g2": [0.5, 0.5]}, 0.1)
    check("LOO: d_i = G_i - mean of the others", close(d["g1"][0], 1.0) and close(d["g1"][1], -1 / 3) and d["g2"] == [0.0, 0.0], d)
    allv = d["g1"] + d["g2"]
    m = sum(allv) / len(allv)
    sd = (sum((x - m) ** 2 for x in allv) / (len(allv) - 1)) ** 0.5
    check("batch std over every episode of the batch", close(scale, sd), (scale, sd))
    d2, s2 = RA.loo_scores({"g": [0.30, 0.31, 0.30]}, 0.1)
    check("batch std floor 0.1", close(s2, 0.1), s2)
except ImportError as exc:                                                 # no torch in this python
    print("  (turn_reward_adv not importable here: %r; LOO checked in tests/agent_loop.py)" % exc)
print("ALL OK" if ok else "SOME FAILED")
