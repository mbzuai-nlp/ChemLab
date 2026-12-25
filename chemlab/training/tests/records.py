"""What the server writes about an episode, and the cut of a recorded solution, without a lab running:   $LAB_PY tests/records.py
  env_server.end_record: the failed checks, the safety events and spills with their number
  prefix_cut: simple for loops split into one turn an iteration do the same in a shell; what cannot be split; where the cut falls;
  a missing or old plan -> the plain cut
"""
import os, subprocess, sys, types
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import lab_path
lab_path.use()
import env_server as ES
import prefix_cut as PC

ok = True


def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print("%-100s %s %s" % (name, "OK" if cond else "FAIL", extra))


# ---------------------------------------------------------------- A
res = {'checks': [{'check': 'mass', 'ok': True, 'detail': 'fine'},
                  {'check': 'report lod', 'ok': False, 'detail': 'x' * 500},
                  {'check': 'method: dried to constant mass', 'ok': False, 'detail': 'one weighing', 'gate': 'dried'}],
       'safety_events': [{'kind': 'spill', 'container': 'v%d' % i, 'verb': 'pour', 'spilled_kg': 1e-4, 't': i} for i in range(70)]
       + [{'kind': 'safety', 'rule': 'open_container_stored', 'container': 'c1', 'place': 'shelf'},
          {'kind': 'safety', 'rule': 'expected_rule', 'container': 'c2'}],
       'expected_events': ['expected_rule']}
r = ES.end_record(res)
fc = r['failed_checks']
check("failed_checks: only the failed ones, detail cut at 200 chars, gate as bool when the check has one",
      [f['check'] for f in fc] == ['report lod', 'method: dried to constant mass'] and len(fc[0]['detail']) == 200
      and 'gate' not in fc[0] and fc[1]['gate'] is True, fc[1])
check("safety_events: counted events (expected rule left out), first 50 kept, total 71",
      len(r['safety_events']) == 50 and r['safety_events_total'] == 71, r['safety_events_total'])
check("safety event fields: kind / container / verb / t + severity (no bulky fields like spilled_kg)",
      r['safety_events'][0] == {'kind': 'spill', 'container': 'v0', 'verb': 'pour', 't': 0, 'severity': 'minor'}, r['safety_events'][0])
check("no result fields -> empty lists, no error", ES.end_record({'checks': None}) ==
      {'failed_checks': [], 'safety_events': [], 'safety_events_total': 0})


# ---------------------------------------------------------------- B: unroll keeps the shell effect
def bash_state(pieces):
    """Run the pieces one after another in one bash (as the env's persistent shell does); stdout + the variables after."""
    script = '\n'.join(pieces) + '\necho "#STATE"; declare -p i V K M LOG 2>/dev/null\n'
    return subprocess.run(['bash', '-c', script], capture_output=True, text=True).stdout


loops = {
    'literal + break': 'LOG=""\n# a comment\nfor i in 1 2 3 4 5; do\n  LOG="$LOG,$i"\n  M=$((i * 2))\n'
                       '  if [ "$M" -ge 6 ]; then break; fi\n  echo "iter $i"\ndone',
    'seq + continue': 'LOG=""\nfor i in $(seq 1 6); do\n  if [ $((i % 2)) = 0 ]; then continue; fi\n  LOG="$LOG,$i"\ndone',
    'brace, no break': 'LOG=""\nfor K in {2..4}; do\n  LOG="$LOG,$K"\n  echo "K=$K"\ndone',
    'words': 'LOG=""\nfor V in a_b c.d e-f; do\n  LOG="$LOG,$V"\ndone',
}
for name, script in loops.items():
    head, loop = script.split('\n', 1)
    parts = PC.unroll_turn(loop, '7')
    check("unroll %-16s: %s pieces, same output and variables as the loop" % (name, len(parts) if parts else None),
          parts and len(parts) > 1 and bash_state([head, loop]) == bash_state([head] + parts), parts and parts[0][:60])
two = PC.unroll_turn('for i in 1 2 3; do\n  M=$i\n  if [ $i = 1 ]; then break; fi\ndone', '3')
check("break: later iterations are skipped (flag per loop) and keep the loop variable",
      bash_state(two) == bash_state(['for i in 1 2 3; do\n  M=$i\n  if [ $i = 1 ]; then break; fi\ndone']) and '__cut_brk_3' in two[1])
for name, c in {'while': 'while true; do\n  break\ndone', 'nested + break': 'for i in 1 2; do\n  for j in 1 2; do\n    break\n  done\ndone',
                'quoted break': 'for i in 1 2; do\n  echo "break"\ndone', 'variable list': 'for i in $LIST; do\n  echo $i\ndone',
                'break 2': 'for i in 1 2; do\n  if true; then break 2; fi\ndone', 'one line': 'for i in 1 2; do echo $i; done'}.items():
    check("refused: %s" % name, PC.unroll_turn(c, '1') is None)
check("nested loop without break / continue unrolls", PC.unroll_turn('for i in 1 2; do\n  for j in 1 2; do\n    echo $i$j\n  done\ndone', '1')
      is not None)
g = ['r() { :; }', 'for i in 1 2 3; do\n  echo $i\ndone', 'echo end']
u = PC.unroll_gold(g, only={1})
check("unroll_gold: original turn index kept per piece, other turns as they are", [t for t, _ in u] == [0, 1, 1, 1, 2]
      and u[0][1] == g[0] and u[-1][1] == g[2])

# ---------------------------------------------------------------- B: the cut
P = [0, 0, 0, 0.125, 0.125, 0.875, 1.0, 1.0, 1.0]
check("cut_index: shortest prefix with P >= f x final; an atomic jump far over the target -> the boundary before it (nearest, "
      "ties to the crossing)", [PC.cut_index(P, f) for f in (0.25, 0.5, 0.75, 0.1)] == [4, 5, 5, 3])
check("cut_index: one piece always left (f close to 1)", PC.cut_index([0, 1.0], 0.99) == 0 and PC.cut_index([0, 0.5, 1, 1], 0.99) == 2)
check("turn cut = floor(f n) (the cut of ChemLabEnv)", [PC.turns_cut(38, f) for f in (0.25, 0.5, 0.75)] == [9, 19, 28])
tab = {'t1': {'gold_sha': 'abc', 'n_pieces': 8, 'unroll': [3], 'P': P}, 't0': {'gold_sha': 'x', 'n_pieces': 2, 'P': [0, 0, 0]}}
check("plan_for: k from the table; None for a task not in it or without progress",
      PC.plan_for(tab, 't1', 0.5)['k'] == 5 and PC.plan_for(tab, 't1', 0.25)['k'] == 4 and PC.plan_for(tab, 'zz', 0.5) is None and PC.plan_for(tab, 't0', 0.5) is None)


class FakeEp:
    def __init__(self):
        self.cmds, self.budget_s = [], 3600

    def act(self, a):
        self.cmds.append(a['command'])
        return {'action': a, 'observation': 'ok %d' % len(self.cmds), 'stderr': ''}

    def out_of_time(self):
        return False

    def lab_time(self):
        return 60.0


gold = 'r() { :; }\nfor i in 1 2 3; do\n  echo $i\ndone\necho a\necho b'
from chemlab.rl.experts import split_gold
cmds = split_gold(gold)
task = {'id': 'tx', 'gold': gold}
env = types.SimpleNamespace(ep=FakeEp(), max_obs_chars=4000, prefix_plan=None)
default = lambda t, f: ('DEFAULT', f)
check("run_prefix without a plan: the default cut", PC.run_prefix(env, task, 0.5, default) == ('DEFAULT', 0.5)
      and env.prefix_cut_used == 'turns')
env.prefix_plan = {'task_id': 'other', 'frac': 0.5, 'k': 2, 'unroll': [1], 'gold_sha': PC.gold_sha(cmds), 'n_pieces': 6}
check("run_prefix with another task's plan: default, plan used up", PC.run_prefix(env, task, 0.5, default)[0] == 'DEFAULT'
      and env.prefix_plan is None)
env.prefix_plan = {'task_id': 'tx', 'frac': 0.5, 'k': 2, 'unroll': [1], 'gold_sha': 'changed', 'n_pieces': 6}
check("run_prefix with a changed gold: default, turns_fallback", PC.run_prefix(env, task, 0.5, default)[0] == 'DEFAULT'
      and env.prefix_cut_used == 'turns_fallback:gold_changed')
env.prefix_plan = {'task_id': 'tx', 'frac': 0.5, 'k': 3, 'unroll': [1], 'gold_sha': PC.gold_sha(cmds), 'n_pieces': 6}
turns, text = PC.run_prefix(env, task, 0.5, default)
check("run_prefix with a plan: k pieces run (loop split), default wording with n = pieces",
      len(turns) == 3 and env.ep.cmds[1].startswith('for i in 1; do') and env.ep.cmds[2].startswith('for i in 2; do')
      and 'the first 3 of the 6 steps of this task were done for you' in text and env.prefix_cut_used == 'progress', text[:160])
print("ALL OK" if ok else "SOME FAILED")
