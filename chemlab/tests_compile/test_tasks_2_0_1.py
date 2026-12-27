"""Judges and texts of the tasks mended in 2.0.1: another right way of doing the work passes, a real miss still fails.

For every mended judge: the recorded solution passes, the right way that release 2.0.0 marked as wrong passes, and a solution that
misses exactly what the check is there for fails on that check.  In-process (no sandbox), about a minute.

    cd chemlab/tests_compile && python -m unittest test_tasks_2_0_1
"""
import json
import os
import shutil
import unittest

from helpers import tmpdir  # noqa: F401  (puts chemlab on sys.path)
from chemlab.compile.tasks.common import run_task
from chemlab.labtasks import find

ENC, OMNIS, KF, ICPE, AA, N = ('buchi_encapsulatorb', 'metrohm_omnis', 'metrohm_899', 'shimadzu_icpe9800', 'jena_contraa800', 'eco_ncld822')


def swap(text, *pairs):
    for a, b in pairs:
        if a not in text:
            raise AssertionError('the recorded solution has no %r' % a)
        text = text.replace(a, b)
    return text


class MendedTasks(unittest.TestCase):
    def setUp(self):
        self.t = tmpdir()

    def tearDown(self):
        shutil.rmtree(self.t, ignore_errors=True)

    def try_(self, tid, solution=None):
        r = run_task(find(tid), os.path.join(self.t, 'try'), solution=solution, sandbox=False)
        return r['passed'], [x['check'] for x in r['checks'] if not x['ok']]

    def right(self, tid, solution=None):
        self.assertEqual(self.try_(tid, solution), (True, []), tid)

    def wrong(self, tid, check, solution):
        ok, lost = self.try_(tid, solution)
        self.assertFalse(ok, tid)
        self.assertTrue(any(check in x for x in lost), (tid, lost))

    # ------------------------------------------------------------------ texts
    def test_texts_say_what_is_judged(self):
        for tid, words in (('thin05_puresolv_valve_door', 'as far as it goes'), ('l2g_thin05_puresolv_valve_door_s1', 'as far as they go'),
                           ('me02_tensile_modulus', '0.02 % to 0.15 % strain'), ('l2g_me02_tensile_modulus_s1', '0.02 % to 0.15 % strain'),
                           ('ti04_recover_kf_method', 'write the error code'), ('l3g_ti04_recover_kf_method_s1', 'write the error code'),
                           ('ba02_recover_reader_starting', 'drive the plate carrier back in'),
                           ('l3g_ba02_recover_reader_starting_s1', 'drive the plate carrier back in')):
            self.assertIn(words, find(tid)['instruction'], tid)
        self.wrong('thin05_puresolv_valve_door', 'left cabinet door open',
                   'chemlab run inert_puresolvmd open gas_isolation_valve\nchemlab call inert_puresolvmd cabinet.set_left_door --angle_rad 1.5')

    # ------------------------------------------------------------------ encapsulator: the pressure in force during the run
    def test_feed_pressure_set_before_the_start(self):
        for tid, mbar in (('fo05_encapsulation', 300), ('l2g_fo05_encapsulation_s1', 150)):
            gold = find(tid)['gold']
            start, feed = 'chemlab run %s start\n' % ENC, 'chemlab run %s feed %dmbar\n' % (ENC, mbar)
            early = 'chemlab call %s air.set_pressure --gauge_pa %d\n'
            valve = 'chemlab call %s valve.set_opening --fraction 1\n' % ENC
            self.assertIn(start + feed, gold.replace("job=$(chemlab run %s start --json | jq -r .job)\n" % ENC, start))
            g = swap(gold, (start + feed, '@@'))
            self.right(tid, g.replace('@@', early % (ENC, mbar * 100) + start + valve))
            self.wrong(tid, 'feed driven at', g.replace('@@', early % (ENC, mbar * 100 + 5000) + start + valve))
            self.wrong(tid, 'feed driven at', g.replace('@@', early % (ENC, mbar * 100 + 5000) + start + valve + feed +
                                                       'chemlab call %s air.set_pressure --gauge_pa %d\n' % (ENC, mbar * 100 + 5000)))

    # ------------------------------------------------------------------ titrators: the refusals that were met are written down
    def test_refusals_met(self):
        run = 'chemlab wait "$(chemlab run %s start --json | jq -r .job)" --max 1h\n'
        fix = 'chemlab run %s connect electrode=electrode_01\n' % OMNIS
        tid = 'ti02_recover_omnis_electrode'
        self.right(tid, fix + run % OMNIS)                                                        # nothing was refused
        self.wrong(tid, 'refused start', 'chemlab run %s start\n' % OMNIS + fix + run % OMNIS)     # refused, not written down
        self.wrong(tid, 'refused start', 'chemlab run %s start\necho "it was refused" > why.txt\n' % OMNIS + fix + run % OMNIS)
        plain = 'chemlab call %s titration.start --json > s.json\n' % OMNIS
        self.right(tid, plain + 'jq -r .error.code s.json > why.txt\n' + fix + run % OMNIS)        # the code this way of asking gives
        self.wrong(tid, 'refused start', plain + 'echo NOT_CONNECTED > why.txt\n' + fix + run % OMNIS)
        self.wrong(tid, 'titration completed', 'chemlab run %s start --json | jq -r .error.code > why.txt\n' % OMNIS)
        tid = 'ti04_recover_kf_method'
        fix = 'chemlab run %s sample 12mg\nchemlab run %s method hold=1s drift-comp=0ug/min\n' % (KF, KF)
        end = "chemlab run %s result --json | jq -r '.result.water_fraction * 100' > percent.txt\n" % KF
        self.right(tid, fix + run % KF + end)
        self.wrong(tid, 'refused start', fix + run % KF + end + 'echo NO_METHOD > why.txt\n')      # no refusal, one made up
        self.wrong(tid, 'refused start', 'chemlab run %s start\n' % KF + fix + run % KF + end)
        plain = 'chemlab call %s coulometry.start --json > s.json\n' % KF
        self.right(tid, plain + 'jq -r .error.code s.json > why.txt\n' + fix + run % KF + end)
        self.wrong(tid, 'refused start', plain + 'chemlab run %s start --json | jq -r .error.code > why.txt\n' % KF + fix + run % KF + end)

    # ------------------------------------------------------------------ two instruments: a result the measuring command printed is read
    def test_result_printed_by_the_measurement(self):
        tid, answer = 'qa10_two_instruments', 'echo %s > higher.txt\n' % ICPE
        both = 'chemlab run %s measure%s\nchemlab run %s measure%s\n'
        self.right(tid, both % (ICPE, ' --wait', AA, ' --wait') + answer)
        self.right(tid, both % (ICPE, ' --wait --json', AA, ' --wait --json') + answer)
        self.right(tid, ''.join('chemlab call %s measurement.start\nchemlab wait 30\nchemlab run %s result\n' % (i, i) for i in (ICPE, AA)) + answer)
        check = 'both results were read'
        self.wrong(tid, check, both % (ICPE, '', AA, '') + 'chemlab wait 60\n' + answer)
        self.wrong(tid, check, both % (ICPE, ' --wait', AA, '') + 'chemlab wait 60\n' + answer)
        self.wrong(tid, check, ''.join('chemlab call %s measurement.start\n' % i for i in (ICPE, AA)) + 'chemlab wait 60\n' + answer)
        self.wrong(tid, check, 'chemlab run %s result\nchemlab run %s result\n' % (ICPE, AA) + both % (ICPE, '', AA, '') + 'chemlab wait 60\n' + answer)

    # ------------------------------------------------------------------ Karl Fischer: the water value read where the 899 shows it
    def test_water_value_shown_by_the_job(self):
        tid = 'l4_dry_dispense_2'
        gold = find(tid)['gold']
        run_task(find(tid), os.path.join(self.t, 'gold'), sandbox=False)
        with open(os.path.join(self.t, 'gold', 'work', 'kf.json')) as f:
            kg = json.load(f)['result']['water_mass_kg']
        # the number is typed in; what counts is whether the 899 showed it after the injection
        typed = "echo '{\"result\": {\"water_mass_kg\": %r}}' > kf.json\n" % kg
        blind = swap(gold, ('rq wait $JOB --max 20min\n', 'chemlab wait 20min\n@@'), ('chemlab run %s result --json > kf.json\n' % KF, typed))
        for show in ('wait $JOB', 'status $JOB', 'run %s status' % KF, 'read %s measurement.water_mass_kg' % KF,
                     'read %s measurement.water_mass_kg --json' % KF):
            self.right(tid, blind.replace('@@', 'chemlab %s\n' % show))
        self.wrong(tid, 'was injected into the 899', blind.replace('@@', ''))
        self.wrong(tid, 'was injected into the 899', swap(blind.replace('@@', ''), ('JOB=$(', 'chemlab read %s measurement.water_mass_kg\nJOB=$(' % KF)))

    # ------------------------------------------------------------------ NO analyser: its display is a reading, on the diluted mixture only
    def test_reading_of_the_display(self):
        tid = 'l4_nox_dilution_2'
        gold = find(tid)['gold']
        ask = "$(chemlab call $N nox.measure --max_points 0 --json | jq '.result.no_mol_mol')"
        shown = "$(chemlab read $N display.no_mol_mol --json | jq '.observations[\"display.no_mol_mol\"].value')"
        self.right(tid, swap(gold, (ask, shown)))
        run_task(find(tid), os.path.join(self.t, 'gold'), sandbox=False)
        with open(os.path.join(self.t, 'gold', 'work', 'report.json')) as f:
            v = json.load(f)
        # the display read on the span standard only, the dilution never looked at
        head = swap(gold[:gold.index('S=0\n')], ('r call $N calibration.span\n', 'r call $N calibration.span\nchemlab read $N display.no_mol_mol\n'))
        tail = gold[gold.index('r call $M gas.set_flow --setpoint_m3_s 0'):]
        self.wrong(tid, 'the analyzer read the diluted mixture', head + "echo '%s' > report.json\n" % json.dumps(v) + tail)

    # ------------------------------------------------------------------ unknown liquid: the IR of a vial filled from the bottle
    def test_infrared_of_a_vial_of_the_unknown(self):
        tid = 'l4_identify_liquid_1'
        gold = find(tid)['gold']
        i, j = gold.index('r robot uncap $U\n'), gold.index('SID=$(')
        fill = gold[gold.index('r robot goto storage\nr robot pick vial_2ml_1\n'):gold.index('r robot goto $ST\n')]
        k = gold.index('r robot pick $U\nr robot place analysis_pad:$UP\n')
        rest = gold[k:].replace('r robot pick $U\nr robot place analysis_pad:$UP\n' + fill,
                                'r robot pick vial_2ml_1\nr robot place analysis_pad:P1\nr robot recap vial_2ml_1\n', 1)
        ir = 'r robot uncap %s\nr robot pick %s\nr run jasco_ftir4700 open lid\nP=$(chemlab robot place jasco_ftir4700:atr); echo "$P"\n'
        vial = gold[:i] + 'r robot uncap $U\n' + fill + ir % ('vial_2ml_1', 'vial_2ml_1') + gold[j:k] + rest
        self.right(tid, vial)
        # no spectrum of the unknown at all: the identity is typed in
        ident = [x for x in gold.split('\n') if x.startswith('IDENT=')]
        self.assertTrue(ident)
        a, b = vial.index('r run jasco_ftir4700 power on\n'), vial.index('case $IDENT in')
        blind = vial[:a] + 'IDENT=%s\n' % find(tid)['variant']['case'] + vial[b:]
        self.wrong(tid, 'the IR spectrum of the unknown', blind)


if __name__ == '__main__':
    unittest.main()
