"""Three instruments that answered a refusal wrongly in release 2.0.0.

* Agilent 8697: a vial whose injection was refused ended as "completed", its sequence as "Sequence completed" and its job as succeeded.
* Agilent 8890B: ``chromatography.measure`` with the FID set exactly to its ignition minimum (150 C) raised instead of refusing.
* Opentrons Flex: ``quick_transfer.create`` with a well given as an object raised instead of refusing the argument.

    cd chemlab/tests_compile && python -m unittest test_refusals_2_0_1
"""
import json
import os
import shlex
import shutil
import unittest

from helpers import tmpdir  # noqa: F401  (puts chemlab on sys.path)
from chemlab.glab import GenericLab, single
from chemlab.labbackend import load_config

HS, GC, FLEX = 'agilent_hs8697', 'agilent_gc8890b', 'opentrons_flex_single_5_1000ul'


class OneInstrument(unittest.TestCase):
    INST = None

    def setUp(self):
        self.t = tmpdir()
        self.lab = GenericLab(os.path.join(self.t, 'lab'), single([self.INST], load_config()))
        self.runtime = self.lab.core.backend.instruments[self.INST].host.host

    def tearDown(self):
        self.lab.stop()
        shutil.rmtree(self.t, ignore_errors=True)

    def do(self, line, exit_code=0):
        r = self.lab.core.handle(['chemlab'] + shlex.split(line), 'agent')
        text = (r.out or '') + (r.err or '')
        self.assertEqual(r.exit_code, exit_code, '%s\n%s' % (line, text[:600]))
        self.assertNotIn('RUNTIME_EXCEPTION', text, line)
        return text


class HS8697FailedInjection(OneInstrument):
    INST = HS

    def setUp(self):
        super().setUp()
        for c in ('load v1 --vial 1', 'load v2 --vial 2', 'close lid', 'set-temp 70C --zone oven', 'set-temp 80C --zone loop',
                  'set-temp 90C --zone transfer', 'method equilibration=10min gc-cycle=20min'):
            self.do('run %s %s' % (HS, c))

    def events(self):
        return [e['text'] for e in json.loads(self.do('read %s hs.logs --json --full' % HS))['observations']['hs.logs']['value']['event']]

    def test_1_all_injections_refused(self):
        out = self.do('run %s start --vials 1' % HS)
        self.do('run %s open lid' % HS)
        out = self.do('wait job-1 --max 2h')
        self.assertIn('job-1 failed', out)
        self.assertIn('injection failed: tray_01', out)
        ev = self.events()
        self.assertNotIn('Sequence completed', ev)
        self.assertIn('Sequence 1 ended, injection failed: tray_01', ev)
        self.assertIn('job-1', self.do('status job-1'))
        # the next sequence, with the lid closed, is judged by itself
        self.do('run %s close lid' % HS)
        self.do('run %s start --vials 1' % HS)
        self.assertIn('job-2 succeeded', self.do('wait job-2 --max 2h'))
        self.assertEqual(self.events()[0], 'Sequence completed')

    def test_2_one_of_two_refused(self):
        self.do('wait 3h')                                    # the oven is hot: each vial goes in at its own time, 20 min apart
        self.do('run %s start --vials 1,2' % HS)
        for _ in range(60):                                   # until the first vial is injected; the second still equilibrates
            self.do('wait 60')
            if 'measurement.count = 1' in self.do('read %s measurement.count' % HS):
                break
        self.do('run %s open lid' % HS)
        self.assertIn('injection failed: tray_02', self.do('wait job-1 --max 2h'))
        self.assertIn('Sequence 1 ended, injection failed: tray_02', self.events())

    def test_3_good_sequence_is_still_completed(self):
        self.do('run %s start --vials 1,2' % HS)
        self.assertIn('job-1 succeeded', self.do('wait job-1 --max 3h'))
        self.assertIn('Sequence completed', self.events())
        self.assertIn('measurement.count = 2', self.do('read %s measurement.count' % HS))


class GC8890BFlame(OneInstrument):
    INST = GC

    def measure(self, fid_k, exit_code):
        self.do('call %s thermal.set_temperature --zone fid --temperature_K %s' % (GC, fid_k))
        return self.do('call %s chromatography.measure' % GC, exit_code)

    def test_fid_at_its_ignition_minimum(self):
        self.runtime.register_template_sample('flame_vial', composition_kg={'ethanol': 1e-6})
        for c in ('lid.set_angle --angle_rad 1.57', 'sample.load --sample_id flame_vial', 'lid.set_angle --angle_rad 0'):
            self.do('call %s %s' % (GC, c))
        for k in (413.15, 423.15):
            self.assertIn('FID flame does not light', self.measure(k, 3))
        self.assertIn('measurement.count = 0', self.do('read %s measurement.count' % GC))
        self.measure(573.15, 0)
        self.assertIn('measurement.count = 1', self.do('read %s measurement.count' % GC))


class FlexQuickTransferArguments(OneInstrument):
    INST = FLEX

    def test_wrong_types_are_refused(self):
        good = {'name': 'x', 'source_wells': ['src_1'], 'destination_wells': ['dst_1'], 'volume_m3': 1e-7}
        for bad in ({'source_wells': [{'slot_id': 'B3', 'well_index': 'A1'}]}, {'destination_wells': [{'slot_id': 'C2'}]}, {'path': ['single']},
                    {'delay_s': [1]}, {'mix': 3}, {'air_gap_m3': 'a little'}, {'volume_m3': '100 uL'}):
            self.assertIn('INVALID_ARGUMENT', self.do('call %s quick_transfer.create --spec %s' % (FLEX, shlex.quote(json.dumps(dict(good, **bad)))), 3), bad)


del OneInstrument


if __name__ == '__main__':
    unittest.main()
