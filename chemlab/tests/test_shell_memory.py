"""The memory limits of the agent's shell (chemlab/sandbox.py, "Memory"): a program that runs away is refused by the kernel and
says so itself, the shell keeps what it had and the lab answers the next command; the limits are settings of the host.

    cd chemlab && python -m unittest discover -s tests -p test_shell_memory.py
"""
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from chemlab import sandbox                              # noqa: E402
from chemlab.glab import GenericLab, single              # noqa: E402
from chemlab.rl.shell import PersistentShell             # noqa: E402

RUNAWAY = "awk 'BEGIN { while (1) s = s s \"0123456789abcdef\" }'; echo \"awk ended with $?\""
HOLD = "awk 'BEGIN { s = sprintf(\"%%%ds\", \"x\"); system(\"sleep 2\") }' & "      # a program that holds so many bytes for 2 s


@unittest.skipUnless(sandbox.memory_limits_act(), 'the memory limits need Linux')
@unittest.skipIf(sandbox.check(), 'the agent sandbox cannot run here')
class ShellMemory(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='shellmem_')
        self.lab = GenericLab(os.path.join(self.tmp, 'run'), single('mt_xpr204e')).start()

    def tearDown(self):
        self.lab.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def answers(self, r):
        self.assertEqual(r.exit_code, 0, r.err)
        self.assertIn('1 instruments', r.out)

    def test_a_runaway_program_is_refused_and_the_lab_goes_on(self):
        sh = PersistentShell(self.lab)
        try:
            sh.run('KEEP=here')
            r = sh.run(RUNAWAY, timeout=60)
            self.assertIn('annot allocate', r.err)                         # awk's own words; nothing is added
            self.assertIn('awk ended with 2', r.out)
            self.assertFalse(r.timed_out)
            self.assertFalse(r.restarted)
            nxt = sh.run('echo "KEEP=$KEEP"; chemlab list')
            self.assertIn('KEEP=here', nxt.out)                            # the same shell
            self.answers(nxt)
        finally:
            sh.close()
        r = self.lab.sh(RUNAWAY, timeout=60)                               # one bash per command
        self.assertIn('annot allocate', r.err)
        self.assertIn('awk ended with 2', r.out)
        self.answers(self.lab.sh('chemlab list'))

    def test_the_limit_of_one_program_is_a_setting(self):
        self.assertEqual(self.lab.sh('ulimit -v; ulimit -Hv').out.split(), ['2097152', '2097152'])
        r = self.lab.sh('ulimit -v unlimited')                             # not to be raised from inside
        self.assertNotEqual(r.exit_code, 0)
        with mock.patch.dict(os.environ, {sandbox.PROGRAM_MEM: '512'}):
            self.assertEqual(self.lab.sh('ulimit -v').out.split(), ['524288'])
        with mock.patch.dict(os.environ, {sandbox.PROGRAM_MEM: '0'}):
            self.assertEqual(self.lab.sh('ulimit -v').out.split(), ['unlimited'])
        with mock.patch.dict(os.environ, {sandbox.PROGRAM_MEM: 'much'}):
            self.assertRaises(ValueError, sandbox.memory_setting, sandbox.PROGRAM_MEM)
        plain = GenericLab(os.path.join(self.tmp, 'plain'), single('mt_xpr204e'), sandbox=False).start()
        try:                                                               # the unsandboxed mode: the same limit, by the shell's own ulimit
            self.assertEqual(plain.sh('ulimit -v').out.split(), ['2097152'])
        finally:
            plain.stop()

    def test_all_programs_of_a_shell_together(self):
        many = 'for i in $(seq 30); do sleep 3 & done; sleep 1; wait; true'
        hold = HOLD % 120000000 * 4 + 'wait; true'
        sh = PersistentShell(self.lab)
        try:
            with mock.patch.dict(os.environ, {sandbox.SHELL_PROGRAMS: '8'}):
                r = sh.run(many, timeout=60)
            self.assertGreaterEqual(r.err.count('Killed'), 22)             # 31 programs, 8 may run
            self.assertFalse(r.restarted)
            with mock.patch.dict(os.environ, {sandbox.SHELL_MEM: '300'}):
                r = sh.run(hold, timeout=60)
            self.assertIn('Killed', r.err)                                 # four programs of 120 MB each: not all may stay
            self.assertFalse(r.restarted)
            with mock.patch.dict(os.environ, {sandbox.SHELL_MEM: '0', sandbox.SHELL_PROGRAMS: '0'}):
                r = sh.run(many + '; ' + hold, timeout=60)
            self.assertNotIn('Killed', r.err)                              # 0 switches a limit off
            self.answers(sh.run('chemlab list'))
        finally:
            sh.close()
        with mock.patch.dict(os.environ, {sandbox.SHELL_PROGRAMS: '8'}):
            r = self.lab.sh(many, timeout=60)
        self.assertGreaterEqual(r.err.count('Killed'), 22)
        self.answers(self.lab.sh('chemlab list'))

    def test_where_the_limits_cannot_act_nothing_changes(self):
        with mock.patch.object(sandbox.sys, 'platform', 'darwin'):         # no RLIMIT_AS that holds, no /proc
            self.assertFalse(sandbox.memory_limits_act())
            self.assertEqual(sandbox.program_limit_prefix(), '')
            self.assertEqual(sandbox.police(os.getpid()), 0)
            with sandbox.watch(mock.Mock(pid=os.getpid(), returncode=None)) as w:
                self.assertIsNone(w._thread)


if __name__ == '__main__':
    unittest.main()
