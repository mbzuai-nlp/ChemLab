"""The Agilent 8697 headspace sampler: an injection that the sampler itself refuses must not break it.

``call agilent_hs8697 sequence.start`` begins a sequence with the lid open (``run agilent_hs8697 start`` asks for a closed lid
first).  The injection at the end of the equilibration is then refused.  The runtime used to lose its whole state at this moment:
every later reading failed with KeyError.  It must log the refused injection, count none, and work again when the lid is closed.

    cd chemlab/tests_compile && python -m unittest test_hs8697_refused_injection
"""
import os
import shlex
import shutil
import unittest

from helpers import tmpdir  # noqa: F401  (puts chemlab on sys.path)
from chemlab.glab import GenericLab, single
from chemlab.labbackend import load_config

HS = 'agilent_hs8697'
PREPARE = ['load v1 --vial 1', 'close lid', 'set-temp 70C --zone oven', 'set-temp 80C --zone loop', 'set-temp 90C --zone transfer',
           'method equilibration=10min']
START = "call agilent_hs8697 sequence.start --vials '[1]'"


class HS8697RefusedInjection(unittest.TestCase):
    def setUp(self):
        self.t = tmpdir()
        self.lab = GenericLab(os.path.join(self.t, 'lab'), single([HS], load_config()))
        for c in PREPARE:
            self.do('run %s %s' % (HS, c))

    def tearDown(self):
        self.lab.stop()
        shutil.rmtree(self.t, ignore_errors=True)

    def do(self, line):
        r = self.lab.core.handle(['chemlab'] + shlex.split(line), 'agent')
        text = (r.out or '') + (r.err or '')
        self.assertEqual(r.exit_code, 0, '%s\n%s' % (line, text[:600]))
        self.assertNotIn('raised', text, line)
        return text

    def count(self):
        return self.do('read %s measurement.count' % HS)

    def test_1_lid_open_refused_and_then_run_again(self):
        self.do('run %s open lid' % HS)
        self.do(START)
        self.do('wait 3600')
        self.assertIn('measurement.count = 0', self.count())
        self.assertIn('failed (PRECONDITION_FAILED)', self.do('read %s hs.logs --json --full' % HS))
        self.assertIn('lid closed false', self.do('run %s status' % HS))
        self.do('run %s close lid' % HS)
        self.do(START)
        self.do('wait 3600')
        self.assertIn('measurement.count = 1', self.count())

    def test_2_lid_closed_injects(self):
        self.do(START)
        self.do('wait 3600')
        self.assertIn('measurement.count = 1', self.count())


if __name__ == '__main__':
    unittest.main()
