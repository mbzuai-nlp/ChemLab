"""Fast tests of the training-ground harness:  cd chemlab && python -m unittest chemlab.rl.test_rl  (about 20 tests, 15 s)."""
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from . import tools as T
from .env import ChemLabEnv
from .episode import Episode
from .reward import RewardConfig, compute
from .tasks import resolve

L1 = 'l1_antonpaar_autosorb6100__read-pressure.p0-pa__kPa'
READING = '97.15226'                                            # kPa, the default lab's value
L3 = 'ag02_recover_imbalance'
READ_JQ = "chemlab read antonpaar_autosorb6100 pressure.p0_pa --json | jq '.observations[\"pressure.p0_pa\"].value * 0.001'"


class TestTools(unittest.TestCase):
    def test_schema_formats(self):
        self.assertEqual(T.DEFAULT_MODE, 'bash')
        d = T.tool_schema(fmt='openai')                                     # shell-first: bash + submit by default
        self.assertEqual([t['function']['name'] for t in d], ['bash', 'submit'])
        o = T.tool_schema('tools', 'openai')
        self.assertEqual([t['function']['name'] for t in o], ['chemlab', 'write_file', 'read_file', 'submit'])
        a = T.tool_schema('bash', 'anthropic')
        self.assertEqual([t['name'] for t in a], ['bash', 'submit'])
        self.assertIn('input_schema', a[0])
        json.dumps(o)

    def test_parse_bash(self):
        P = T.parse_action                                                  # default mode: bash
        self.assertEqual(P('chemlab list | jq .'), {'tool': 'bash', 'command': 'chemlab list | jq .'})
        self.assertEqual(P('X=1\necho $X'), {'tool': 'bash', 'command': 'X=1\necho $X'})
        self.assertEqual(P('```bash\nchemlab help\n```'), {'tool': 'bash', 'command': 'chemlab help'})
        self.assertEqual(P('submit'), {'tool': 'submit'})
        self.assertEqual(P({'name': 'bash', 'arguments': {'command': 'ls'}}), {'tool': 'bash', 'command': 'ls'})
        self.assertEqual(P({'type': 'tool_use', 'name': 'bash', 'input': {'command': 'pwd'}}), {'tool': 'bash', 'command': 'pwd'})
        self.assertEqual(P({'name': 'chemlab', 'arguments': {'argv': ['list']}})['tool'], 'invalid')   # not a tool of bash mode
        self.assertEqual(P({'name': 'bash', 'arguments': {'command': '  '}})['tool'], 'invalid')
        self.assertEqual(P('   ')['tool'], 'invalid')

    def test_parse_tools(self):
        P = lambda a: T.parse_action(a, mode='tools')                     # noqa: E731
        self.assertEqual(P('chemlab robot goto storage'), {'tool': 'chemlab', 'argv': ['robot', 'goto', 'storage']})
        self.assertEqual(P({'name': 'chemlab', 'arguments': '{"argv": ["list"]}'}), {'tool': 'chemlab', 'argv': ['list']})
        self.assertEqual(P({'type': 'function', 'function': {'name': 'submit', 'arguments': '{}'}}), {'tool': 'submit'})
        self.assertEqual(P({'type': 'tool_use', 'name': 'write_file', 'input': {'path': 'a.txt', 'content': 'x'}})['tool'], 'write_file')
        self.assertEqual(P('write_file report.json\n{"a": 1}'), {'tool': 'write_file', 'path': 'report.json', 'content': '{"a": 1}'})
        self.assertEqual(P('done'), {'tool': 'submit'})
        self.assertEqual(P('ls -l')['tool'], 'invalid')
        self.assertEqual(P('chemlab list | jq .')['tool'], 'chemlab')     # the core refuses the stray words (exit 2)
        self.assertEqual(P('chemlab "unclosed')['tool'], 'invalid')
        self.assertEqual(P({'name': 'bash', 'arguments': {'command': 'ls'}})['tool'], 'invalid')   # not a tool of tool mode
        for a in ({'tool': 'chemlab', 'argv': ['run', 'x', 'set-temp', '85 C']}, {'tool': 'write_file', 'path': 'r.json', 'content': 'a\nb'},
                  {'tool': 'submit'}):
            self.assertEqual(P(T.action_text(a)), a)

    def test_bash_conversion(self):
        b = T.to_bash_action({'tool': 'write_file', 'path': 'r.txt', 'content': 'x\n'})
        self.assertTrue(b['command'].startswith("cat > r.txt <<'CHEMLAB_EOF'"))
        self.assertTrue(T.to_bash_action({'tool': 'write_file', 'path': 'r.json', 'content': '{"a": 1}'})['command'].startswith('printf %s '))


class TestReward(unittest.TestCase):
    def test_compute(self):
        res = {'passed': True, 'score': 0.9, 'lab_time_s': 3600, 'budget_s': 7200, 'invalid': 3, 'checks': [{'ok': True}]}
        r, p = compute(res, RewardConfig(), ref_lab_s=1800)
        self.assertAlmostEqual(r, 0.5 + 0.45 - 0.05 * 0.25 - 0.03)
        r, p = compute(dict(res, safety_events=[{'kind': 'spill'}]))
        self.assertEqual(r, 0.0)
        r, p = compute({'passed': False, 'score': 0.0, 'lab_time_s': 10, 'budget_s': 100, 'invalid': 50})
        self.assertEqual(r, 0.0)                                            # the floor
        r, p = compute({'passed': False, 'score': 0.0, 'lab_time_s': 10, 'budget_s': 100, 'invalid': 50}, RewardConfig(floor=None))
        self.assertLess(r, 0.0)
        r, p = compute(dict(res, passed=False, score=0.4), RewardConfig(), ref_lab_s=1800)
        self.assertAlmostEqual(r, 0.2 - 0.03)                              # no time penalty on a failed episode

    def test_staged(self):
        from ..compile.tasks.common import milestone, progress
        base = {'level': 4, 'lab_time_s': 100, 'budget_s': 1000, 'invalid': 0, 'checks': [{'check': 'a', 'ok': True}]}
        self.assertEqual(compute(dict(base, passed=False, score=0.0, progress=0.0, progress_start=0.0))[0], 0.0)   # NoAct
        r, p = compute(dict(base, passed=False, score=0.0, progress=0.5, progress_start=0.0))
        self.assertAlmostEqual(r, 0.5 * 0.3 * 0.5)                         # progress alone pays beta
        self.assertEqual(p['profile'], 'staged')
        # a wrong method (failed gate) with a perfect score stays below a right method at score 0.4 (beta 0 and the default)
        wrong = dict(base, passed=False, score=1.0, progress=1.0, checks=[{'check': 'm', 'ok': False, 'gate': True}])
        right = dict(base, passed=False, score=0.4, progress=0.4)
        for cfg in (RewardConfig(beta=0.0), RewardConfig()):
            self.assertLess(compute(wrong, cfg)[0], compute(right, cfg)[0])
        # a gate whose step was not reached yet does not count: no score gained yet, or its milestone not reached
        early = dict(base, passed=False, score=0.0, progress=0.4, checks=[{'check': 'm', 'ok': False, 'gate': True}])
        self.assertEqual(compute(early)[1]['gates_failed'], 0)
        ms = [{'name': 'charged', 'met': False, 'open': True}, {'name': 'reacted', 'met': False, 'open': False}]
        tied = dict(base, passed=False, score=0.3, progress=0.2, milestones=ms, checks=[{'check': 'm', 'ok': False, 'gate': 'charged'}])
        self.assertEqual(compute(tied)[1]['gates_failed'], 0)
        ms[0]['met'] = True
        self.assertEqual(compute(tied)[1]['gates_failed'], 1)
        # severe: below any episode without one, not offset by credit; minor: a small cost
        sev = compute(dict(base, passed=False, score=0.9, progress=0.9, safety_events=[{'kind': 'safety', 'rule': 'closed_vessel_overpressure'}]))
        self.assertEqual(sev[0], -0.2)
        self.assertEqual(sev[1]['severe'], 1)
        mi = compute(dict(base, passed=False, score=0.0, progress=0.6, safety_events=[{'kind': 'spill'}] * 5))
        self.assertAlmostEqual(mi[0], max(0.0, 0.5 * 0.3 * 0.6 - 0.15))
        exp = compute(dict(base, passed=True, score=1.0, progress=1.0, expected_events=['spill'], safety_events=[{'kind': 'spill'}]))
        self.assertEqual(exp[0], 1.0)                                      # an expected event does not count
        # a curriculum start: what was there at the start is not the agent's
        self.assertEqual(compute(dict(base, passed=False, score=0.5, score_start=0.5, progress=0.6, progress_start=0.6))[0], 0.0)
        r, _ = compute(dict(base, passed=False, score=0.75, score_start=0.5, progress=0.8, progress_start=0.6))
        self.assertAlmostEqual(r, 0.5 * (0.7 * 0.5 + 0.3 * 0.5))
        # simple levels keep safety -> 0
        self.assertEqual(compute(dict(base, level=2, passed=False, score=0.5, safety_events=[{'kind': 'spill'}]))[0], 0.0)
        # milestones: ordered, transitive, final values
        phi, rows = progress([milestone('a', 1, 1), milestone('b', 1, 0.5), milestone('c', 2, 1), milestone('d', 1, 1, needs=['a'])])
        self.assertAlmostEqual(phi, (1 + 0.5 + 0 + 1) / 5)
        self.assertEqual([r['open'] for r in rows], [True, True, False, True])
        with self.assertRaises(ValueError):
            progress([milestone('a', 1, 1, needs=['z'])])

    def test_safety_tiers_cover_rules(self):
        import re
        from ..world import safety as SAFETY
        names = set()
        for f in (Path(__file__).resolve().parents[1] / 'world').glob('*.py'):
            src = f.read_text()
            names |= set(re.findall(r"event\('safety', rule='([a-z_0-9]+)'", src)) | set(re.findall(r"_flag\('([a-z_0-9]+)'", src))
            names |= set(re.findall(r"rule, extra = '([a-z_0-9]+)'", src))
        self.assertEqual(names - set(SAFETY.SEVERE) - set(SAFETY.MINOR), set())

    def test_curriculum(self):
        import random
        from .curriculum import StartCurriculum
        cur = StartCurriculum(window=4)
        task = {'id': 'l4_x_s1', 'template': 'x', 'level': 4, 'gold': 'true'}
        rng = random.Random(0)
        fs = [cur.start_frac(task, rng) for _ in range(400)]
        self.assertAlmostEqual(fs.count(0.0) / 400, 0.5, delta=0.08)
        self.assertEqual(set(fs), {0.0, 0.75})
        for _ in range(4):
            cur.update(task, 0.75, True)
        self.assertEqual(cur.current(task), 0.5)
        cur.update(task, 0.0, False)                                       # a from-scratch episode does not move the stage
        self.assertEqual(StartCurriculum().load_state(cur.state()).current(task), 0.5)
        self.assertEqual(cur.start_frac(dict(task, level=2), rng), 0.0)


class _Tmp(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='rltest_'))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class TestShell(_Tmp):
    """The persistent terminal (rl/shell.py) in the real sandbox."""

    def test_state_and_framing(self):
        ep = Episode(resolve(L1), self.tmp / 'ep')                         # defaults: bash mode, sandbox, persistent shell
        ep.start()
        try:
            run = lambda c, **kw: ep.act(dict({'tool': 'bash', 'command': c}, **kw))   # noqa: E731
            self.assertEqual(run('X=5; f() { echo "f$1"; }; mkdir -p sub')['exit'], 0)
            t = run('echo "$X"; f 2; cd sub && pwd')
            self.assertEqual(t['stdout'].split('\n')[:2], ['5', 'f2'])
            self.assertTrue(t['stdout'].rstrip().endswith('/work/sub'))
            self.assertTrue(run('pwd')['stdout'].rstrip().endswith('/work/sub'))   # the directory carries over
            run('cd ~')
            self.assertEqual(run('false')['exit'], 1)
            self.assertEqual(run('echo "prev=$?"')['stdout'], 'prev=1\n')  # $? of the previous command, as in a terminal
            self.assertEqual(run('printf "a\\nb"')['stdout'], 'a\nb')    # exact output, no newline added
            t = run('echo out; echo err >&2; exit_code() { return 3; }; exit_code')
            self.assertEqual((t['stdout'], t['stderr'], t['exit']), ('out\n', 'err\n', 3))
            self.assertEqual(run('set -e; false; echo still')['stdout'], 'still\n')   # set -e cannot end the terminal
            self.assertEqual(run('echo "unclosed')['exit'], 2)              # a syntax error, not a shell waiting for input
            self.assertEqual(run('echo $X')['stdout'], '5\n')
            self.assertEqual(run('cat')['stdout'], '')                     # stdin is /dev/null
            t = run(READ_JQ + ' > reading.txt; cat reading.txt')
            self.assertEqual(t['stdout'].strip(), READING)
            self.assertEqual(t['requests'], 1)
            t = run('exit 4')
            self.assertEqual(t['exit'], 4)
            self.assertIn('the shell ended', t['stderr'])
            t = run('echo "X=$X"; pwd')                                     # a new shell: nothing defined, back in the work dir
            self.assertTrue(t['stdout'].startswith('X=\n'))
            self.assertTrue(t['stdout'].rstrip().endswith('/work'))
            t = run('Y=1; for i in 1 2; do sleep 5; done; echo never', timeout_s=1)
            self.assertIn('timed out', t['stderr'])
            self.assertNotIn('never', t['stdout'])                         # the whole command is stopped, as Ctrl-C would
            self.assertEqual(t['exit'], 130)
            self.assertEqual(run('echo "Y=$Y $?"')['stdout'], 'Y=1 130\n')   # the shell survived the timeout
            t = run('while :; do :; done', timeout_s=1)                     # a busy loop of builtins too
            self.assertEqual(t['exit'], 130)
            self.assertEqual(run('break 2; echo no')['stdout'], '')
            self.assertEqual(run('echo "Y=$Y"')['stdout'], 'Y=1\n')
            self.assertEqual(run('ls /proc')['exit'], 2)                    # the sandbox still holds
            self.assertIsNotNone(ep.shell)
            self.assertEqual(ep.shell.starts, 2)
        finally:
            ep.close()
        self.assertIsNone(ep.shell)

    def test_budget_guard(self):
        ep = Episode(resolve(L3), self.tmp / 'ep', budget_s=60)
        ep.start()
        try:
            t = ep.act({'tool': 'bash', 'command': 'for i in 1 2 3 4 5; do chemlab wait 30s; done; echo after'})
            self.assertEqual(t['exit'], 130)                                # stopped once the budget was used up
            self.assertNotIn('after', t['stdout'])
            self.assertIn('lab-time budget is used up', t['stderr'])
            self.assertEqual(ep.budget_refusals, 1)
            self.assertAlmostEqual(ep.lab_time(), 60.0, delta=1.0)
            self.assertEqual(ep.act({'tool': 'bash', 'command': 'chemlab time'})['exit'], 3)
        finally:
            ep.close()

    def test_fresh_shell(self):
        ep = Episode(resolve(L1), self.tmp / 'ep', shell='fresh')
        ep.start()
        try:
            ep.act({'tool': 'bash', 'command': 'X=5'})
            self.assertEqual(ep.act({'tool': 'bash', 'command': 'echo "[$X]"'})['stdout'], '[]\n')
            self.assertIsNone(ep.shell)
        finally:
            ep.close()


class TestSplit(unittest.TestCase):
    def test_split_gold(self):
        from .experts import split_gold
        gold = '\n'.join([
            '#!/bin/bash', 'set -e', '', '# helper', 'r() {', '  chemlab "$@"', '}',
            "X=$(chemlab read a b --json | jq '.v", "  * 2')",
            '# the gold seeds 1, 3 (task making: dropped)', 'echo $X', 'cat > f.txt <<EOF', 'line $X', 'EOF',
            'echo a \\', '  b', 'chemlab x | chemlab y', 'test "${PIPESTATUS[0]}" -eq 3 || exit 1', 'for i in 1 2; do', '  r w $i', 'done'])
        cmds = split_gold(gold)
        self.assertEqual(cmds, ['# helper\nr() {\n  chemlab "$@"\n}', "X=$(chemlab read a b --json | jq '.v\n  * 2')", 'echo $X',
                                'cat > f.txt <<EOF\nline $X\nEOF', 'echo a \\\n  b',
                                'chemlab x | chemlab y\ntest "${PIPESTATUS[0]}" -eq 3 || exit 1', 'for i in 1 2; do\n  r w $i\ndone'])


class TestEpisodeEnv(_Tmp):
    def test_files_confined(self):
        ep = Episode(resolve(L1), self.tmp / 'ep', mode='tools', sandbox=False)
        ep.start()
        try:
            self.assertEqual(ep.act({'tool': 'write_file', 'path': 'r.txt', 'content': 'x'})['exit'], 0)
            for bad in ('../x', '/etc/passwd', '', '.'):
                t = ep.act({'tool': 'write_file', 'path': bad, 'content': 'x'})
                self.assertEqual(t['exit'], 2, bad)
            os.symlink('/etc', str(ep.lab.work / 'link'))
            self.assertEqual(ep.act({'tool': 'read_file', 'path': 'link/hostname'})['exit'], 2)
            self.assertEqual(ep.act({'tool': 'read_file', 'path': 'r.txt'})['stdout'], 'x')
            self.assertEqual(ep.invalid_count(), 5)
        finally:
            ep.close()

    def test_env_l1_shell(self):
        env = ChemLabEnv(run_root=self.tmp / 'runs')                        # the default: bash, persistent shell
        self.assertEqual([t['function']['name'] for t in env.tools()], ['bash', 'submit'])
        obs = env.reset(L1)
        self.assertIn('reading.txt', obs)
        self.assertIn('You work in a terminal', obs)
        o, r, d, i = env.step('P=$(%s)' % READ_JQ)
        self.assertIn('[exit 0 | lab time 0:00:00 of 0:10:00]', o)
        o, r, d, i = env.step({'name': 'bash', 'arguments': {'command': 'echo "$P" > reading.txt'}})
        o, r, d, i = env.step('submit')
        self.assertTrue(d)
        self.assertTrue(i['result']['passed'])
        self.assertAlmostEqual(r, 1.0)
        env.reset(L1)                                                       # a new episode: a new shell, P is gone
        o, r, d, i = env.step('echo "[$P]"')
        self.assertTrue(o.startswith('[]\n'))
        o, r, d, i = env.step('submit')
        self.assertEqual(r, 0.0)
        env.close()

    def test_env_l1_tools_and_noact(self):
        env = ChemLabEnv(mode='tools', run_root=self.tmp / 'runs')          # also accepted: function calls
        obs = env.reset(L1)
        self.assertIn('$ chemlab list', obs)
        o, r, d, i = env.step('chemlab read antonpaar_autosorb6100 pressure.p0_pa')
        self.assertFalse(d)
        self.assertIn('[exit 0 | lab time 0:00:00 of 0:10:00]', o)
        env.step({'name': 'write_file', 'arguments': {'path': 'reading.txt', 'content': READING}})
        o, r, d, i = env.step('submit')
        self.assertTrue(d)
        self.assertEqual(i['done_reason'], 'submit')
        self.assertTrue(i['result']['passed'])
        self.assertAlmostEqual(r, 1.0)
        env.reset(L1)
        o, r, d, i = env.step('submit')
        self.assertEqual(r, 0.0)
        self.assertFalse(i['result']['passed'])
        env.close()

    def test_turn_cap_and_dense(self):
        env = ChemLabEnv(mode='tools', run_root=self.tmp / 'runs', max_turns=3, dense_invalid=True)
        env.reset(L3)
        rs = [env.step('nonsense')[1] for _ in range(2)]
        o, r, d, i = env.step('chemlab time')
        self.assertTrue(d)
        self.assertEqual(i['done_reason'], 'turn_cap')
        self.assertTrue(i['truncated'])
        self.assertEqual(rs, [-0.01, -0.01])
        self.assertAlmostEqual(sum(rs) + r, i['episode_reward'])
        with self.assertRaises(RuntimeError):
            env.step('chemlab time')
        env.close()
        env = ChemLabEnv(run_root=self.tmp / 'runs2', max_turns=2, dense_invalid=True)   # bash: a chemlab usage error is invalid
        env.reset(L3)
        o, r1, d, i = env.step('chemlab nosuchverb')
        self.assertEqual(r1, -0.01)
        o, r2, d, i = env.step({'name': 'chemlab', 'arguments': {'argv': ['list']}})   # not a bash-mode tool
        self.assertTrue(d)
        self.assertEqual(i['result']['invalid'], 2)
        env.close()

    def test_poll_guard_and_curriculum_start(self):
        import time
        env = ChemLabEnv(run_root=self.tmp / 'runs')
        env.reset(L3)
        t0 = time.monotonic()
        o, r, d, i = env.step('for k in $(seq 1 500); do chemlab time >/dev/null; done; echo looped')
        self.assertLess(time.monotonic() - t0, 60)
        self.assertIn('lab clock stood still', o)
        self.assertNotIn('looped', o)                                     # the command was stopped
        self.assertTrue(i['invalid'])
        o, r, d, i = env.step('chemlab time; chemlab wait 5s; chemlab time')   # the guard is per turn and resets as the clock moves
        self.assertNotIn('stood still', o)
        o, r, d, i = env.step('submit')
        self.assertEqual(i['result']['invalid'], 1)
        task = 'l4_acid_base_extraction_1'
        obs = env.reset(task, start_frac=0.5)
        self.assertGreater(env.reset_info['prefix_turns'], 5)
        self.assertIn('curriculum start', obs)
        o, r, d, i = env.step('submit')                                    # nothing of the agent's own: no reward
        self.assertEqual(r, 0.0)
        self.assertGreater(i['result']['progress_start'], 0.0)
        env.close()


class TestExperts(_Tmp):
    def test_shell_form_l1(self):
        from .experts import record_one
        tr = record_one(L1, self.tmp / 'rec', mode='bash')
        self.assertNotIn('error', tr, tr.get('traceback'))
        self.assertEqual(tr['mode'], 'bash')
        self.assertTrue(tr['gold']['passed'])
        self.assertTrue(tr['replay']['same_result'])
        self.assertEqual(tr['replay']['obs_identical'], tr['replay']['obs_total'])
        self.assertEqual([t['action']['tool'] for t in tr['turns']], ['bash', 'submit'])
        self.assertIn('jq', tr['turns'][0]['action']['command'])


class TestRegistry(unittest.TestCase):
    def test_frozen(self):
        from . import registry
        with self.assertRaises(registry.FrozenSplitError):
            registry.build(resplit=True, write=False)
        self.assertEqual(registry.main(['build', '--resplit']), 2)

    def test_new_module_classified(self):
        """A new L4 module (TASKS + TEMPLATES/make) is labelled by the frozen split: a gold on a held-out-class instrument is
        test-only, one on training-class instruments trains."""
        from . import registry
        _, splits = registry.load()
        meta = registry.instruments()
        cs, ms = splits['class_split'], splits['maker_split']
        held_c, held_i = set(cs['heldout']), set(ms['instruments'])
        held = next(i for i in sorted(meta) if meta[i]['class'] in held_c)
        train = [i for i in sorted(meta) if set(meta[i]['classes']) <= set(cs['train']) and i not in held_i][:2]

        def make(tpl, seed):
            ins = [held, train[0]] if tpl == 'uses_heldout' else list(train)
            return {'id': 'l4_%s_s%d' % (tpl, seed), 'level': 4, 'instruments': ins, 'instruction': 'x',
                    'gold': '\n'.join('chemlab describe %s' % i for i in ins)}
        a, b = make('uses_heldout', 1), make('trains', 1)
        self.assertEqual(registry.classify(a, cs, ms)[0], 'test_heldout_class')
        self.assertEqual(registry.classify(b, cs, ms)[0], 'test_iid')
        e = registry.template_entry(make, 'uses_heldout', registry.used_instruments(make('uses_heldout', 1000)), meta, held_c, held_i, 4)
        self.assertFalse(e['trainable'])
        self.assertIn('held-out class', e['why_not'])
        e = registry.template_entry(make, 'trains', registry.used_instruments(make('trains', 1000)), meta, held_c, held_i, 4)
        self.assertTrue(e['trainable'])
        self.assertEqual(e['variant_prefix'], 'l4_trains')
        self.assertFalse(registry.trainable_task(make('uses_heldout', 1234)))
        self.assertTrue(registry.trainable_task(make('trains', 1234)))


class TestSession(unittest.TestCase):
    def test_session_l1(self):
        from ..labtasks.session import Session, SessionError
        d = Path(tempfile.mkdtemp(prefix='rlsess_'))
        try:
            s = Session.start(L1, d)
            self.assertIn('reading.txt', s.intro)
            t = s.cmd('P=$(%s)' % READ_JQ)
            self.assertEqual(t['exit'], 0)
            t = s.cmd('echo "$P" > reading.txt')                            # P is still there: one terminal per session
            self.assertEqual(s.read_file('reading.txt')['stdout'].strip(), READING)
            self.assertEqual(s.status()['turns'], 3)
            self.assertTrue(s.status()['shell_alive'])
            res = s.check()
            self.assertTrue(res['passed'])
            self.assertEqual(res['score'], 1.0)
            with self.assertRaises(SessionError):
                s.cmd('chemlab list')
        finally:
            shutil.rmtree(d, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
