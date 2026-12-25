"""Per-episode budgets.  The rules are rl/l6_eval.budgets (L6 design section 5), applied to every level:

* commands  = max(MIN_COMMANDS = 600, 3 x the gold's shell commands)   (at least 600 turns; l6_eval's own floor is 300)
* lab time  = L1-L5: the task's own budget (rl/env.budget_for, what training uses and the checkers expect);
              L6: max(gold + 2 h, 1.5 x gold rounded up to the hour) from the gold reference (l6_eval.gold_reference)
* tokens    = 4 M (input + output) per episode;  wall clock = 6 h
An agent may stop earlier on its own caps (react: max_turns, context) - reported as its end reason.
"""
import json
import os

MIN_COMMANDS = 600            # (rl/l6_eval.MIN_COMMANDS is 300)


def gold_commands(task):
    from chemlab.rl.experts import split_gold
    return len(split_gold(task['gold'])) if task.get('gold') else 0


def l6_gold_ref(task_id, refs_dir):
    """l6_eval.gold_reference (the task's l6.gold_ref, else one unbudgeted gold episode in a subprocess), cached in refs_dir."""
    import fcntl
    from chemlab.rl import l6_eval
    d = os.path.join(refs_dir, task_id)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, '.lock'), 'w') as lk:       # runs in parallel processes share the cache: one gold run per task
        fcntl.flock(lk, fcntl.LOCK_EX)
        return l6_eval.gold_reference(task_id, d, log=lambda m: None)


def budgets_for(task, refs_dir=None, overrides=None):
    from chemlab.rl import l6_eval
    from ..envs.text.env import ref_lab_s, task_budget_s
    if task.get('level') == 6:
        ref = l6_gold_ref(task['id'], refs_dir)
        b = l6_eval.budgets(ref['commands'], ref['lab_s'])
        b['commands'] = max(MIN_COMMANDS, 3 * int(ref['commands']))
        b['ref_lab_s'] = ref['lab_s']
        b['gold_commands'] = ref['commands']
    else:
        n = gold_commands(task)
        b = {'commands': max(MIN_COMMANDS, 3 * n), 'lab_s': task_budget_s(task), 'tokens': l6_eval.TOKEN_CAP,
             'wall_s': l6_eval.WALL_CAP_S, 'ref_lab_s': ref_lab_s(task['id']), 'gold_commands': n}
    b.update(overrides or {})
    return b


if __name__ == '__main__':
    import sys
    from .paths import setup_chemlab
    setup_chemlab()
    from ..envs.text.env import load_task
    print(json.dumps(budgets_for(load_task(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else '/tmp'), indent=1))
