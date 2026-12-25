"""Class-layer regressions.

F9 the chromatography `method` key split takes the N:1 form its help shows (split=50:1), and a unitless value with a suffix gets a fix
text without an empty unit list; F8 the H-Cube `start` names an empty water reservoir and `status` shows the water."""
import shlex
import unittest

from helpers import tmpdir
from chemlab.compile import units
from chemlab.compile.errors import CompileError
from chemlab.glab import GenericLab, single


def lab_of(iid):
    return GenericLab(tmpdir() + '/lab', single([iid]))


def run(lab, cmd):
    r = lab.core.handle(['chemlab'] + shlex.split(cmd), 'agent')
    return r.exit_code, r.out + r.err


def ev_read(lab, iid, sid):
    r = lab.backend.evaluator_read(iid, [sid])
    o = r['observations'][sid]
    return o.get('value') if isinstance(o, dict) else o


class GcSplitRatio(unittest.TestCase):
    def test_split_takes_the_n_to_1_form(self):
        lab = lab_of('agilent_gc8890b')
        code, out = run(lab, 'help agilent_gc8890b method')
        self.assertIn('50:1', out)                                     # the help shows the form
        for text, want in (('50:1', 50), ('20', 20), ('75 : 1', 75)):
            code, out = run(lab, 'run agilent_gc8890b method "split=%s"' % text)
            self.assertEqual(code, 0, out)
            m = ev_read(lab, 'agilent_gc8890b', 'gc.method')
            self.assertEqual(m['inlet']['split_ratio'], want, (text, m['inlet']))
        for bad in ('1:50', '50:2', 'fifty'):
            code, out = run(lab, 'run agilent_gc8890b method split=%s' % bad)
            self.assertEqual(code, 2, out)
            self.assertIn('BAD_SETTING', out)
            self.assertIn('split=50:1', out)

    def test_unitless_value_with_a_suffix_has_no_empty_unit_list(self):
        with self.assertRaises(CompileError) as e:
            units.parse('50:1', 'number', what='split')
        text = str(e.exception.__dict__)
        self.assertNotIn('in ,', text)
        self.assertIn('plain number', text)


class FllexMembraneAndLimits(unittest.TestCase):
    """F13: the extraction class passes the runtime's limit text for METHOD_ENVELOPE and names a wetted membrane with its remedy."""
    def test_method_envelope_and_wetted_membrane(self):
        lab = lab_of('syrris_asiafllex')
        rt = lab.backend.instruments['syrris_asiafllex'].host.host
        rt.sample = None                                       # fixture: the feeds disconnected (the world bridge does it by a rebuild)
        code, out = run(lab, 'run syrris_asiafllex method aqueous=0.5mL/min organic=0.1mL/min bpr=2bar cmp=100mbar time=2min timeout=30min stop_on_breakthrough=true')
        self.assertEqual(code, 2, out)
        self.assertIn('OUT_OF_RANGE', out)
        self.assertIn('250 uL/min', out)
        rt.wetted = True                                       # fixture: a wetting failure happened
        rt.sample = {'substance_id': 'cas_59-47-2'}
        code, out = run(lab, 'run syrris_asiafllex start')
        self.assertEqual(code, 3, out)
        self.assertIn('MEMBRANE_WETTED', out)
        self.assertIn('membrane.replace', out)


class TextsF11(unittest.TestCase):
    """F11: GC 8890B `unload` says the vial is still in place and how the robot takes it out; the VD 56 venting text matches the runtime."""
    def test_gc_unload_names_the_robot_route(self):
        lab = lab_of('agilent_gc8890b')
        lab.backend.host_call('agilent_gc8890b', 'register_sample', sample_id='vial_7')
        code, out = run(lab, 'run agilent_gc8890b load vial_7')
        self.assertEqual(code, 0, out)
        code, out = run(lab, 'run agilent_gc8890b unload')
        self.assertEqual(code, 0, out)
        self.assertIn('unloaded from agilent_gc8890b', out)
        self.assertIn('chemlab robot pick vial_7', out)
        self.assertNotIn('taken out of', out)

    def test_vd56_venting_text_waits_for_room_pressure(self):
        from chemlab.compile.classes import thermal                         # noqa: F401  (the class config is the source of the text)
        import json
        from pathlib import Path
        cfg = json.loads((Path(__file__).resolve().parents[1] / 'configs/adapters/thermal.json').read_text())
        texts = json.dumps(cfg['members']['binder_vd56'])
        self.assertIn('within 1 mbar (100 Pa)', texts)
        self.assertIn('about 2 minutes', texts)
        self.assertNotIn('wait about a minute', texts)


class HcubeWater(unittest.TestCase):
    """F8: `start` names an empty water reservoir (only when hydrogen is asked for) and `status` shows the water."""
    def test_water_in_status_and_start_requirement(self):
        lab = lab_of('thalesnano_hcube')
        code, out = run(lab, 'run thalesnano_hcube status')
        self.assertEqual(code, 0, out)
        self.assertIn('water reservoir 100 mL', out)
        rt = lab.backend.instruments['thalesnano_hcube'].host.host
        rt.water_kg = 0.0                                      # fixture: the reservoir used up
        code, out = run(lab, 'run thalesnano_hcube start')
        self.assertEqual(code, 3, out)
        self.assertIn('NO_WATER', out)
        self.assertIn('deionised water', out)
        self.assertEqual(run(lab, 'run thalesnano_hcube method h2=0mL/min')[0], 0)
        code, out = run(lab, 'run thalesnano_hcube start')
        self.assertNotIn('NO_WATER', out)


class CryoCubeAlarmWindow(unittest.TestCase):
    """Lead request: a CryoCube set-temp that would leave the alarm window says so and gives the way out (manual p.45)."""

    def test_set_temp_outside_the_alarm_window(self):
        lab = lab_of('eppendorf_cryocubef570n')
        self.addCleanup(lab.stop)
        code, out = run(lab, 'run eppendorf_cryocubef570n set-temp -73C')        # factory limits -70 / -90 C around -80 C
        self.assertEqual(code, 3, out)
        self.assertIn('ALARM_LIMITS_CONFLICT', out)
        self.assertIn('high alarm from the set point +5', out)
        self.assertIn('settings.configure --set_point_k', out)
        self.assertIn('instrument changed: no', out)
        code, out = run(lab, 'call eppendorf_cryocubef570n settings.configure --set_point_k 200.15 --high_alarm_k 210.15 --low_alarm_k 190.15')
        self.assertEqual(code, 0, out)
        self.assertEqual(run(lab, 'run eppendorf_cryocubef570n set-temp -70C')[0], 0)


class PowerOffSetPoint(unittest.TestCase):
    """F6: a set point given to a switched-off instrument is refused by the runtime; the class layer says to switch it on."""

    def test_minispec_set_temp_while_off(self):
        lab = lab_of('bruker_minispecmq20')
        self.addCleanup(lab.stop)
        code, out = run(lab, 'run bruker_minispecmq20 set-temp 30C')
        self.assertEqual(code, 3, out)
        self.assertIn('POWER_OFF', out)
        self.assertIn('power on', out)
        self.assertEqual(run(lab, 'run bruker_minispecmq20 power on')[0], 0)
        self.assertEqual(run(lab, 'run bruker_minispecmq20 set-temp 30C')[0], 0)


if __name__ == '__main__':
    unittest.main()
