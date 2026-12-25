"""When the context is rebuilt: the latest full reply of each help command stays, old turns become short lines.   $VERL_PY tests/context.py"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import chemlab_agent_loop as C


def turn(cmd, out):
    return [{"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "bash",
             "arguments": {"command": cmd}}}]}, {"role": "tool", "content": out}]

desc_old = "mt_xpr204e - balance\n  door(open|close)  shield door\n  tare  zero the reading\n[exit 0 | lab time 0:01:00]"
desc_new = "mt_xpr204e - balance v2\n  door(open|close)\n  tare\n  weigh(g)\n[exit 0 | lab time 0:02:00]"
msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
msgs += turn("chemlab describe mt_xpr204e", desc_old)
msgs += turn("chemlab list", "instruments:\n  mt_xpr204e  balance\n  ika_c_mag  stirrer\n[exit 0 | lab time 0:01:00]")
for i in range(5):
    msgs += turn("chemlab run mt_xpr204e tare", "tared %d\n[exit 0 | lab time 0:0%d:00]" % (i, i))
msgs += turn("chemlab describe mt_xpr204e", desc_new)          # the newer full output of the same command
for i in range(14):
    msgs += turn("echo %d" % i, "%d\n[exit 0 | lab time 0:03:00]" % i)
msgs += turn("chemlab help ika_c_mag", "ika_c_mag - stirrer\n  stir(rpm)\n[exit 0 | lab time 0:03:00]")   # inside the full turns

out = C.elide_messages(msgs, 12, 80)
task = out[1]["content"]
ok = True
def check(name, cond):
    global ok
    ok &= bool(cond); print("%-66s %s" % (name, "OK" if cond else "FAIL"))
check("reference area present", "[reference:" in task)
check("latest describe output kept, older one not", "balance v2" in task and "shield door" not in task)
check("deduplicated: one block per command", task.count("$ chemlab describe mt_xpr204e") == 1)
check("list kept too", "$ chemlab list" in task and "ika_c_mag  stirrer" in task)
check("doc command still in the full turns not repeated in the reference", "$ chemlab help ika_c_mag" not in task)
stubs = [m["content"] for m in out if m.get("_stub") and m.get("role") == "tool"]
check("stubs carry a summary with the listed names", any("summary: mt_xpr204e - balance" in s and "door" in s and "tare" in s
                                                         for s in stubs))
check("summaries are short", all(len(s) <= C.STUB_SUMMARY_CHARS + 120 for s in stubs))
check("12 full turns", sum(1 for m in out if m.get("role") == "tool" and not m.get("_stub")) == 12)
check("ref budget 0 disables the reference area", "[reference:" not in C.elide_messages(msgs, 12, 80, 0)[1]["content"])
print("ALL OK" if ok else "SOME FAILED")
