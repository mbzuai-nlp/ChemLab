"""ChemLabEnv's public reset hooks : on_lab_started(lab) right after the lab starts, on_prefix_done(lab, prefix_turns)
once the start state is reached (after a curriculum prefix, or right away without one).  Without an override nothing changes: the first
observation and reset_info are the same as before; an executor attached in on_lab_started sees the prefix's robot verbs, one attached in
on_prefix_done sees none of them.

    cd chemlab/tests_world && python -m unittest test_env_hooks        (about 1 min)
"""
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from chemlab.rl.env import ChemLabEnv                        # noqa: E402
from chemlab.world import executor as EX                     # noqa: E402

TASK = 'l4_evaporation_loss_1'


class Recording(ChemLabEnv):
    def __init__(self, *a, attach=None, **kw):
        super().__init__(*a, **kw)
        self.calls, self.attach, self.mock = [], attach, None

    def on_lab_started(self, lab):
        self.calls.append(('started', lab is self.ep.lab, len(self.ep.turns)))
        if self.attach == 'started':
            self.mock = lab.backend.world.executor = EX.MockExecutor()

    def on_prefix_done(self, lab, prefix_turns):
        self.calls.append(('prefix_done', lab is self.ep.lab, len(prefix_turns)))
        if self.attach == 'prefix_done':
            self.mock = lab.backend.world.executor = EX.MockExecutor()


def env(cls=ChemLabEnv, **kw):
    return cls(mode='bash', sandbox=False, run_root=tempfile.mkdtemp(prefix='chemlab_env_hooks_'), **kw)


def comparable(info):
    return {k: v for k, v in info.items() if k not in ('run_dir', 'load_wall_s')}


class Hooks(unittest.TestCase):
    def test_order_and_no_change_without_override(self):
        a, b = env(), env(Recording)
        for frac in (None, 0.5):
            oa, ob = a.reset(TASK, start_frac=frac), b.reset(TASK, start_frac=frac)
            self.assertEqual(oa, ob)
            self.assertEqual(comparable(a.reset_info), comparable(b.reset_info))
        n = b.reset_info['prefix_turns']
        self.assertGreater(n, 0)
        self.assertEqual(b.calls, [('started', True, 0), ('prefix_done', True, 0), ('started', True, 0), ('prefix_done', True, n)])
        a.close()
        b.close()

    def test_executor_attached_before_or_after_the_prefix(self):
        before, after = env(Recording, attach='started'), env(Recording, attach='prefix_done')
        before.reset(TASK, start_frac=0.5)
        after.reset(TASK, start_frac=0.5)
        self.assertTrue(before.mock.calls)                 # the prefix's robot verbs went through the executor
        self.assertEqual(after.mock.calls, [])             # attached once the prefix was done
        obs, _, _, info = after.step({'tool': 'bash', 'command': 'chemlab robot status'})
        self.assertEqual(info['exit'], 0, obs)
        before.close()
        after.close()


if __name__ == '__main__':
    unittest.main()
