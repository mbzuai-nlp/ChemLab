"""Class-layer regressions for the instrument fixes found while building the world tasks.

E1 balance faults in status and refusals; E2 a boiling Mya 4 zone ends wait-temp with BOILING; E4 the Alicat gas table; E7 the thermal
`door` verb (VD 56 under vacuum: vent first); E9 chromatography `unload`; E12 METHOD_LOCKED / NO_SAMPLE say what blocks and how to clear
it; E13 a red PC 3001 error blocks `start` with its text and remedy."""
import shlex
import unittest

from helpers import tmpdir
from chemlab.glab import GenericLab, single


def lab_of(iid):
    return GenericLab(tmpdir() + '/lab', single([iid]))


def run(lab, cmd):
    r = lab.core.handle(['chemlab'] + shlex.split(cmd), 'agent')
    return r.exit_code, r.out + r.err


def ev_invoke(lab, iid, cap, args, rid):
    r = lab.backend.evaluator_invoke(iid, cap, args, rid)
    assert r.get('status') == 'succeeded', r
    return r


class BalanceFault(unittest.TestCase):
    def test_xpr_fault_shows_in_status_and_refusals_with_the_remedy(self):
        lab = lab_of('mt_xpr204e')
        ev_invoke(lab, 'mt_xpr204e', 'fault.inject', {'code': 'weight_not_determined'}, 'e1-inject')
        code, out = run(lab, 'run mt_xpr204e status')
        self.assertEqual(code, 0)
        self.assertIn('Weight cannot be determined', out)
        self.assertIn('power off', out)
        self.assertNotIn('(stable)', out)
        for cmd in ('run mt_xpr204e weigh', 'run mt_xpr204e tare', 'run mt_xpr204e zero'):
            code, out = run(lab, cmd)
            self.assertEqual(code, 3, out)
            self.assertIn('DEVICE_FAULT', out)
            self.assertIn('power off', out)
        self.assertEqual(run(lab, 'run mt_xpr204e power off')[0], 0)
        self.assertEqual(run(lab, 'run mt_xpr204e power on')[0], 0)
        lab.backend.advance(10)
        code, out = run(lab, 'run mt_xpr204e weigh --stable')
        self.assertEqual(code, 0, out)

    def test_px_system_error_names_the_adapter_route(self):
        lab = lab_of('ohaus_px224e')
        ev_invoke(lab, 'ohaus_px224e', 'fault.inject', {'code': '2.0'}, 'e1-px')
        code, out = run(lab, 'run ohaus_px224e weigh')
        self.assertEqual(code, 3, out)
        self.assertIn('Error 2.0', out)
        self.assertIn('power.connect_adapter --connected false', out)
        code, out = run(lab, 'run ohaus_px224e power off')
        self.assertEqual(code, 3)
        self.assertIn('DEVICE_FAULT', out)


class Mya4Boiling(unittest.TestCase):
    def test_liquid_probe_wait_ends_with_boiling_and_block_wait_notes_it(self):
        lab = lab_of('radleys_mya4')
        b = lab.backend
        b.host_call('radleys_mya4', 'host_set_liquid_boiling_point', instance_id=b.instruments['radleys_mya4'].host.instance_id,
                    zone_index=0, boiling_point_K=373.55)
        for cmd in ('run radleys_mya4 power on', 'run radleys_mya4 set-temp 110C --zone 1', 'run radleys_mya4 heat on --zone 1'):
            self.assertEqual(run(lab, cmd)[0], 0, cmd)
        code, out = run(lab, 'run radleys_mya4 wait-temp --zone 1')
        self.assertEqual(code, 0, out)
        self.assertIn('boiling', out)                                       # block reached, the liquid boils: a note
        run(lab, 'call radleys_mya4 thermal.set_enabled --zone_index 0 --enabled false')
        run(lab, 'call radleys_mya4 thermal.set_probe_mode --zone_index 0 --mode liquid')
        self.assertEqual(run(lab, 'run radleys_mya4 heat on --zone 1')[0], 0)
        t0 = b.now()
        code, out = run(lab, 'run radleys_mya4 wait-temp --zone 1')
        self.assertEqual(code, 3, out)
        self.assertIn('BOILING', out)
        self.assertIn('100.4', out)
        self.assertLess(b.now() - t0, 900)                                  # not the 1 h default


class AlicatGasTable(unittest.TestCase):
    def test_air_is_the_mixture_and_unknown_gases_list_the_table(self):
        lab = lab_of('alicat_mc_1slpm_rev6')
        code, out = run(lab, 'run alicat_mc_1slpm_rev6 select air')
        self.assertEqual(code, 0, out)
        self.assertIn('mix_air', out)
        code, out = run(lab, 'run alicat_mc_1slpm_rev6 select unobtainium')
        self.assertEqual(code, 2)
        self.assertIn('UNKNOWN_GAS', out)
        self.assertIn('nitrogen', out)
        code, out = run(lab, 'run alicat_mc_1slpm_rev6 select ammonia')
        self.assertEqual(code, 3)
        self.assertIn('GAS_NOT_AVAILABLE', out)


class ThermalDoor(unittest.TestCase):
    def test_vd56_door_refuses_under_vacuum_with_the_venting_recipe(self):
        lab = lab_of('binder_vd56')
        b = lab.backend
        self.assertEqual(run(lab, 'run binder_vd56 door open')[0], 0)
        self.assertEqual(run(lab, 'run binder_vd56 door close')[0], 0)
        b.host_call('binder_vd56', 'configure_external_vacuum', instance_id=b.instruments['binder_vd56'].host.instance_id, connected=True,
                    boundary_pressure_pa=1500.0, time_constant_s=120.0, evidence='fix round E test')
        run(lab, 'run binder_vd56 power on')
        run(lab, 'call binder_vd56 pressure.set_setpoint --pressure_Pa 2000')
        b.advance(600)
        code, out = run(lab, 'run binder_vd56 door open')
        self.assertEqual(code, 3, out)
        self.assertIn('UNDER_VACUUM', out)
        self.assertIn('pressure.set_control --enabled false', out)
        run(lab, 'call binder_vd56 pressure.set_control --enabled false')
        b.advance(180)
        code, out = run(lab, 'run binder_vd56 door open')
        self.assertEqual(code, 0, out)

    def test_kbf115_glass_door_opens_outer_first(self):
        lab = lab_of('binder_kbf115')
        code, out = run(lab, 'run binder_kbf115 door open --which glass')
        self.assertEqual(code, 0, out)
        self.assertIn('outer, glass', out)
        code, out = run(lab, 'run binder_kbf115 door close')
        self.assertEqual(code, 0, out)
        self.assertIn('glass, outer', out)


class ChromatographyUnload(unittest.TestCase):
    def test_gc_sample_stays_after_a_run_and_unload_takes_it_out(self):
        from chemlab.compile.tasks.common import make_lab
        from chemlab.compile.tasks import chromatography_tasks as T
        task = T.BY_ID['c02_gc_oven_program']
        lab = make_lab(task, tmpdir() + '/lab', sandbox=False)
        try:
            r = lab.sh(task['gold'], timeout=900)
            self.assertEqual(r.exit_code, 0)
            code, out = run(lab, 'run agilent_gc8890b load mix1')
            self.assertEqual(code, 3, out)
            self.assertIn('SAMPLE_PRESENT', out)
            self.assertIn('run agilent_gc8890b unload', out)
            code, out = run(lab, 'run agilent_gc8890b unload')
            self.assertEqual(code, 0, out)
            self.assertIn('open the oven lid', out)
            self.assertFalse(lab.backend.evaluator_read('agilent_gc8890b', ['sample.loaded'])['observations']['sample.loaded']['value'])
            self.assertEqual(run(lab, 'run agilent_gc8890b load mix1')[0], 0)
        finally:
            lab.stop()


class FllexTexts(unittest.TestCase):
    def test_method_locked_and_no_sample_say_how_to_get_out(self):
        from chemlab.compile.fragments import load_fragments
        frag = [f for f in load_fragments() if f['class'] == 'extraction'][0]
        req = frag['members']['syrris_asiafllex']['requires']
        lock = [r for r in req['method'] if r['code'] == 'METHOD_LOCKED'][0]
        self.assertIn('sample.configured', lock['message'])
        self.assertIn('chemlab robot pick', lock['fix'])
        nos = [r for r in req['start'] if r['code'] == 'NO_SAMPLE'][0]
        self.assertIn('organic_feed', nos['fix'])


class PumpFault(unittest.TestCase):
    def test_red_error_blocks_start_with_its_text(self):
        lab = lab_of('vacuubrand_pc3001_vario_select')
        ev_invoke(lab, 'vacuubrand_pc3001_vario_select', 'fault.inject', {'code': 'pump'}, 'e13-inject')
        code, out = run(lab, 'run vacuubrand_pc3001_vario_select start')
        self.assertEqual(code, 3, out)
        self.assertIn('DEVICE_FAULT', out)
        self.assertIn('Error at pump', out)
        ev_invoke(lab, 'vacuubrand_pc3001_vario_select', 'fault.inject', {'code': 'none'}, 'e13-remedy')
        self.assertEqual(run(lab, 'run vacuubrand_pc3001_vario_select start')[0], 3)     # remedied, not acknowledged yet
        self.assertEqual(run(lab, 'call vacuubrand_pc3001_vario_select fault.acknowledge')[0], 0)
        code, out = run(lab, 'run vacuubrand_pc3001_vario_select start')
        self.assertEqual(code, 0, out)


if __name__ == '__main__':
    unittest.main()
