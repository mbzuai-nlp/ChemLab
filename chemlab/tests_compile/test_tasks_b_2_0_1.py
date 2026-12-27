"""The tensile modulus, the refusals to be written down and the Karl Fischer values of 2.0.1 (second set of mended tasks).

A right way of doing the work passes, a real miss or a guessed number fails.  In-process (no sandbox), about three minutes.

    cd chemlab/tests_compile && python -m unittest test_tasks_b_2_0_1
"""
import json
import os
import shutil
import unittest

from helpers import tmpdir  # noqa: F401  (puts chemlab on sys.path)
from chemlab.compile.tasks import mechanical_world as W
from chemlab.compile.tasks.common import Check, make_lab, run_task
from chemlab.hosts import import_runtime
from chemlab.labtasks import find
from chemlab.labtasks.gen.g_mechanical import STEELS
from chemlab.rl.tasks import resolve

AGS, KF = 'shimadzu_ags10knxd', 'metrohm_899'


def task(tid):
    try:
        return find(tid)
    except KeyError:
        return resolve(tid)


def swap(text, *pairs):
    for a, b in pairs:
        if a not in text:
            raise AssertionError('the recorded solution has no %r' % a)
        text = text.replace(a, b)
    return text


class Tries(unittest.TestCase):
    def setUp(self):
        self.t = tmpdir()

    def tearDown(self):
        shutil.rmtree(self.t, ignore_errors=True)

    def try_(self, tid, solution=None, name='try'):
        r = run_task(task(tid), os.path.join(self.t, name), solution=solution, sandbox=False)
        return r['passed'], [x['check'] for x in r['checks'] if not x['ok']]

    def right(self, tid, solution=None):
        self.assertEqual(self.try_(tid, solution), (True, []), tid)

    def wrong(self, tid, check, solution):
        ok, lost = self.try_(tid, solution)
        self.assertFalse(ok, tid)
        self.assertTrue(any(check in x for x in lost), (tid, lost))


class TensileModulus(Tries):
    def test_the_specimen_is_the_one_of_the_text(self):
        for tid in ['me02_tensile_modulus', 'l2g_me02_tensile_modulus_s1'] + ['l2g_me02_tensile_modulus_s%d' % s for s in range(2, 8)]:
            t = task(tid)
            lab = make_lab(t, os.path.join(self.t, tid), sandbox=False)
            try:
                rt = lab.backend.instruments[AGS].host.host
                area, gauge = rt.sample['initial_area_m2'] * 1e6, rt.sample['gauge_length_m'] * 1e3
                self.assertAlmostEqual(rt.fixture['extensometer_gauge_m'] * 1e3, gauge)
                self.assertIn('a %g mm² cross-section and a %g mm gauge length' % (round(area, 6), round(gauge, 6)), t['instruction'], tid)
                self.assertIn('0.02 % to 0.15 % strain', t['instruction'], tid)
            finally:
                lab.stop()

    def test_the_range_is_straight_for_every_steel(self):
        lib = import_runtime('asset_runtime.shimadzu_ags10knxd').library()
        for s in STEELS + [W.AGS_STEEL]:
            self.assertLess(W.ELASTIC_FIT[1], 0.95 * lib[s]['yield_strength_Pa'] / lib[s]['elastic_modulus_Pa'], s)
            self.assertLess(8e-6 * (lib[s]['yield_strength_Pa'] + 0.05 * 1e9), 4500.0, s)                      # the grips take 5 kN

    def answers(self, tid, script, cases):
        """One run of ``script``, then the judge on every answer: {answer: the check it must lose on, None for a right one}."""
        t = task(tid)
        name = [x for x in t['gold'].split() if x.endswith('.txt')][0]
        lab = make_lab(t, os.path.join(self.t, 'one'), sandbox=False)
        try:
            lab.sh(script, timeout=600)
            for answer, lost in cases.items():
                (lab.work / name).write_text('%s\n' % answer)
                c = Check(t, lab)
                t['check'](c)
                bad = [x['check'] for x in c.items if not x['ok']]
                self.assertEqual(len(bad), 0 if lost is None else 1, (tid, answer, bad))
                self.assertTrue(lost is None or lost in bad[0], (tid, answer, bad))
        finally:
            lab.stop()

    def test_the_steels_own_modulus(self):
        tid = 'me02_tensile_modulus'
        gold, value = task(tid)['gold'], 'elastic modulus of the specimen'
        pull = gold[:gold.index('chemlab run %s analyze' % AGS)]
        read = 'chemlab run %s analyze area=2mm2 gauge=25mm\n' % AGS
        # 147.5: what 2.0.0 asked for; 200, 205, 210: steel out of a textbook
        self.answers(tid, pull + read, {203.7: None, 204: None, 147.5: value, 200: value, 205: value, 210: value, 203.7e9: value, '': value})
        self.answers(tid, pull, {203.7: 'the data of the run'})                                                 # right, but never read
        self.answers(tid, swap(pull, ('time=300s', 'time=10s')) + read, {203.7: 'the specimen broke'})

    def test_the_range_matters(self):
        t = task('l2g_me02_tensile_modulus_s1')
        self.right(t['id'], swap(t['gold'], ('fit-max=0.0015', 'fit-max=0.001')))                                # any part of the straight line
        self.wrong(t['id'], 'elastic modulus of the specimen', swap(t['gold'], ('fit-max=0.0015', 'fit-max=0.004')))     # past the yield point

    def test_a_variant_has_its_own_steel(self):
        t = task('l2g_me02_tensile_modulus_s1')
        k = 1e-9 if 'in GPa' in t['instruction'] else 1e-6
        self.answers(t['id'], t['gold'], {W.steel_modulus_pa() * k: 'elastic modulus of the specimen'})          # the other task's number


class Refusals(Tries):
    CASES = (('ti06_recover_udk_door', 'velp_udk159', 'start', 'acquisition.start', 'close door', 10, 'door.txt'),
             ('ec02_recover_gamry_connections', 'gamry_reference620', 'start', 'electrochem.start',
              'connect working=we_01 reference=ref_01 counter=ce_01', 1, 'why.txt'),
             ('ec06_recover_rrde_enclosure', 'pine_wavevortex10', 'start --time 3s', 'acquisition.start --duration_s 3 --sample_interval_s 0.01',
              'close enclosure', 3, 'why.txt'))

    def test_refusals_that_were_met(self):
        for tid, inst, start, cap, fix, s, note in self.CASES:
            ask = 'chemlab run %s %s --json' % (inst, start)
            mend = 'chemlab run %s %s\nchemlab wait %d\n' % (inst, fix, s)
            run = 'chemlab wait "$(%s | jq -r .job)" --max 2h\n' % ask
            code = ' | jq -r .error.code > %s\n' % note
            plain = 'chemlab call %s %s --json' % (inst, cap)
            shell_code = {'ti06': 'DOOR_OPEN', 'ec02': 'NOT_CONNECTED', 'ec06': 'ENCLOSURE_OPEN'}[tid[:4]]
            self.right(tid, mend + run)                                                                        # nothing was refused
            self.right(tid, ask + code + mend + run)
            self.right(tid, plain + code + mend + run)                                                         # the code this way of asking gives
            self.right(tid, plain + '\n' + ask + code + mend + run)                                            # one fault, two codes, one noted
            self.wrong(tid, 'refused start', ask + '\n' + mend + run)                                          # refused, not written down
            self.wrong(tid, 'refused start', ask + '\necho it was refused > %s\n' % note + mend + run)
            self.wrong(tid, 'refused start', plain + '\necho %s > %s\n' % (shell_code, note) + mend + run)     # a code it never got
            self.wrong(tid, 'refused start', mend + run + 'echo %s > %s\n' % (shell_code, note))                # no refusal, one made up
            self.wrong(tid, 'refused start', ask + code + mend + run + 'echo LID_OPEN >> %s\n' % note)          # a second one made up
            self.right(tid, mend + run + 'echo "it did not refuse" > %s\n' % note)
            self.right(tid, ask + code + mend + run + 'sed -i "s/^/ERROR_CODE: /" %s\n' % note)                # a label is no code
            self.wrong(tid, 'refused start', ask.replace('chemlab run', 'chemlab run --json')[:-7] + '\n' + mend + run)   # options first
            self.wrong(tid, 'succeeded' if tid != 'ec02_recover_gamry_connections' else 'played to the end', ask + code)


class SorbentLimit(Tries):
    def test_the_code_that_was_met(self):
        tid, inst = 'si08_recover_sorbent_limit', 'markes_unityxr'
        on = 'chemlab run %s power on\n' % inst
        ask = 'chemlab run %s method mode=analyze desorb-temp=%%dC recollect=false --json' % inst
        run = '\n' + ask % 350 + '\nchemlab wait "$(chemlab run %s start --json | jq -r .job)" --max 1h\n' % inst
        # the plain call with every argument, as the shell's own request sends it
        plain = (ask % 350 + " | jq -c '.native_calls[0].arguments | .tube_k = 653.15' > a.json\n"
                 'chemlab call %s method.configure --args "$(cat a.json)" --json' % inst)
        for how in (ask % 380 + ' | jq -r .error.code', ask % 380 + ' | jq -r .error.backend.code', plain + ' | jq -r .error.code'):
            self.right(tid, on + how + ' > limit.txt' + run)
        note = 'names the refusal'
        self.wrong(tid, note, on + ask % 380 + run)                                                            # refused, not written down
        self.wrong(tid, note, on + ask % 380 + '\necho INVALID_ARGUMENT > limit.txt' + run)                    # another code
        self.wrong(tid, note, on + 'echo TENAX_TEMPERATURE_LIMIT > limit.txt' + run)                           # never asked, so never met
        self.wrong(tid, note, on + run)
        self.wrong(tid, 'tube desorbed at 350', on + ask % 380 + ' | jq -r .error.code > limit.txt' + run.replace('=350C', '=340C'))


class KarlFischerSiblings(Tries):
    def test_kf_water(self):
        tid = 'l4_kf_water_1'
        gold = task(tid)['gold']
        i = gold.index('  chemlab run %s result --json > kf.json\n' % KF)
        line = gold[i:gold.index('\n', i) + 1]
        self.try_(tid, name='gold')
        with open(os.path.join(self.t, 'gold', 'work', 'report.json')) as f:
            rep = json.load(f)
        # each lot's file is written from its typed values instead of the result command
        typed = ''.join("  [ $1 = %s ] && echo '{\"result\": {\"water_mass_kg\": %r}}' > kf.json\n" % (
            [w for w in x.split()][1], rep[k]['water_percent'] / 100.0 * rep[k]['sample_g'] * 1e-3)
            for k, x in zip(('lot_1', 'lot_2'), [x for x in gold.split('\n') if x.startswith('kf ')])) + '  true\n'
        blind = swap(gold, ('  rq wait $JOB --max 20min\n', '  chemlab wait 20min\n@@'), (line, typed))
        for show in ('wait $JOB', 'status $JOB', 'run %s status' % KF, 'read %s measurement.water_mass_kg' % KF):
            self.right(tid, blind.replace('@@', '  chemlab %s\n' % show))
        self.wrong(tid, 'lot', blind.replace('@@', ''))

    def test_dry_solvent(self):
        tid = 'l4_dry_solvent_kf_2'
        gold = task(tid)['gold']
        i = gold.index('  chemlab run %s result --json | jq' % KF)
        line = gold[i:gold.index('\n', i) + 1]
        self.try_(tid, name='gold')
        typed = ''
        for x in [x.strip() for x in gold.split('\n') if x.strip().startswith('kfppm flask_')]:
            p = os.path.join(self.t, 'gold', 'work', x.split()[3])
            if os.path.exists(p):
                with open(p) as f:
                    typed += '  [ $1 = %s ] && echo %s > $3\n' % (x.split()[1], f.read().strip())
        blind = swap(gold, ('  rq wait $JOB --max 20min\n', '  chemlab wait 20min\n@@'), (line, typed + '  true\n'))
        for show in ('wait $JOB', 'run %s status' % KF):
            self.right(tid, blind.replace('@@', '  chemlab %s\n' % show))
        self.wrong(tid, '', blind.replace('@@', ''))


del Tries


if __name__ == '__main__':
    unittest.main()
