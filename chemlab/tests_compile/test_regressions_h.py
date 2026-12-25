"""Class-layer and default-lab regressions.

H14 a value that unit conversion puts a hair above an inclusive limit is sent as the limit (ctx.snap_to_bounds; 6000 rpm on the
spin coater); H10 TAM IV `wait-temp` waits for the instrument's own 'equilibrated' flag; H9 the XPR in standby: status says so, a
door key wakes it, a reading does not; H13 the MP70 `result --json` channel is the printed label; H12 Flex gantry moves and
plunger strokes take lab time; H15 the 5910Ri `speed --rcf` switches the set-point mode to rcf and keeps accel / brake levels;
H17 a panel gesture held S seconds moves the lab clock by S; H19 the Elma timer takes only its detent settings (NOT_A_SETTING);
H23 the default lab's GC 8890B has its FID lit; the default lab's VD 56 vents at power-on (door can be opened)."""
import json
import math
import shlex
import unittest

from helpers import tmpdir
from chemlab.compile.ctx import snap_to_bounds
from chemlab.glab import GenericLab, single


def lab_of(iid, cfg=None):
    return GenericLab(tmpdir() + '/lab', single([iid], cfg) if cfg is not None else single([iid]))


def run(lab, cmd):
    r = lab.core.handle(['chemlab'] + shlex.split(cmd), 'agent')
    return r.exit_code, r.out + r.err


def ev(lab, iid, *sids):
    obs = lab.backend.evaluator_read(iid, list(sids))['observations']
    vals = [o.get('value') if isinstance(o, dict) else o for o in (obs[s] for s in sids)]
    return vals[0] if len(vals) == 1 else vals


def native_calls(lab):
    """The invokes of the latest chemlab command."""
    return [(c['capability'], c['arguments']) for c in lab.core.log.entries[-1]['backend_calls'] if c.get('op') == 'invoke']


class SnapToBounds(unittest.TestCase):
    def test_hair_outside_snaps_to_the_bound_only(self):
        hi = 6000 * 2 * math.pi / 60                                    # the Ossila maximum, 628.3185307179587 rad/s
        schema = {'type': 'object', 'properties': {'w': {'type': 'number', 'minimum': 0, 'maximum': hi}}}
        self.assertEqual(snap_to_bounds(schema, {'w': round(hi, 12)})['w'], hi)
        self.assertEqual(snap_to_bounds(schema, {'w': hi * 1.001})['w'], hi * 1.001)   # really above: left for the range check
        self.assertEqual(snap_to_bounds({'type': 'integer', 'maximum': 9}, 9.0000000001), 9.0000000001)

    def test_spin_coater_takes_its_6000_rpm_maximum(self):
        lab = lab_of('ossila_spincoater')
        code, out = run(lab, 'run ossila_spincoater method speed=6000rpm time=30s')
        self.assertEqual(code, 0, out)
        self.assertIn('6000 rpm', out)


class TamIvSettled(unittest.TestCase):
    def test_wait_temp_ends_when_the_instrument_says_equilibrated(self):
        lab = lab_of('ta_tamiv')
        for cmd in ('run ta_tamiv power on', 'run ta_tamiv set-temp 30C'):
            code, out = run(lab, cmd)
            self.assertEqual(code, 0, out)
        self.assertFalse(ev(lab, 'ta_tamiv', 'thermal.equilibrated'))
        code, out = run(lab, 'run ta_tamiv wait-temp --max 2d')
        self.assertEqual(code, 0, out)
        self.assertIn('reached', out)
        self.assertTrue(ev(lab, 'ta_tamiv', 'thermal.equilibrated'))


class XprStandby(unittest.TestCase):
    def test_status_wake_and_reading(self):
        lab = lab_of('mt_xpr204e')
        code, out = run(lab, 'call mt_xpr204e standby.set --active true')
        self.assertEqual(code, 0, out)
        code, out = run(lab, 'run mt_xpr204e status')
        self.assertIn('standby (display dark', out)
        code, out = run(lab, 'run mt_xpr204e weigh')                     # a reading does not wake it
        self.assertEqual(code, 0, out)
        self.assertTrue(ev(lab, 'mt_xpr204e', 'device.standby'))
        code, out = run(lab, 'run mt_xpr204e door open')                 # a door key on the dark terminal wakes it first
        self.assertEqual(code, 0, out)
        self.assertIn('was in standby', out)
        self.assertFalse(ev(lab, 'mt_xpr204e', 'device.standby'))
        code, out = run(lab, 'run mt_xpr204e status')
        self.assertIn('power on', out)


class Mp70ChannelLabel(unittest.TestCase):
    def test_result_json_channel_is_the_printed_label(self):
        from chemlab.compile.tasks.property_meter_world import config
        lab = lab_of('mt_mp70', config())
        for cmd in ('run mt_mp70 method start=110C end=130C rate=1K/min criterion=transmission', 'run mt_mp70 measure --wait --max 3h'):
            code, out = run(lab, cmd)
            self.assertEqual(code, 0, out)
        code, out = run(lab, 'run mt_mp70 result --channel 2 --json')
        self.assertEqual(code, 0, out)
        js = json.loads(out)
        self.assertEqual((js['result']['channel'], js['result']['native_channel']), (2, 1))
        self.assertIn('channel_2', js)
        self.assertEqual(native_calls(lab), [('melting.measure', {'channel': 1})])


class FlexTiming(unittest.TestCase):
    def test_moves_and_strokes_take_lab_time(self):
        from chemlab.compile.tasks.liquid_lowering import config, FLEX_SLUG
        lab = lab_of(FLEX_SLUG, config())
        t = []
        for cmd in ('home', 'pick-up-tip --rack tiprack200', 'aspirate --volume 50uL --from reservoir:A1', 'dispense --volume 50uL --to plate:A1'):
            code, out = run(lab, 'run %s %s' % (FLEX_SLUG, cmd))
            self.assertEqual(code, 0, out)
            t.append(lab.backend.now())
        self.assertGreater(t[1] - t[0], 0.1)                             # gantry to the tip rack
        self.assertGreater(t[2] - t[1], 50 / 716.0)                      # move + 50 uL at 716 uL/s (200 uL tip)
        self.assertGreater(t[3] - t[2], 50 / 716.0)


class CentrifugeRcf(unittest.TestCase):
    def test_rcf_mode_and_levels(self):
        lab = lab_of('eppendorf_5910ri')
        code, out = run(lab, 'run eppendorf_5910ri speed --rcf 2000g --time 10min')
        self.assertEqual(code, 0, out)
        self.assertIn('2000 x g', out)
        calls = dict(native_calls(lab))
        self.assertEqual(calls['centrifuge.set_point'], {'settings': {'speed_mode': 'rcf'}, 'rcf': 2000.0})
        m = calls['centrifuge.set_method']
        self.assertEqual((m['acceleration_level'], m['braking_level']), (10, 10))   # display 9 = level 10 (not 8)


class PanelHoldMovesTheClock(unittest.TestCase):
    def test_hold_advances_the_lab_by_the_hold(self):
        lab = lab_of('binder_vd56')
        t0 = lab.backend.now()
        code, out = run(lab, 'panel binder_vd56 press key_ok --hold 5')
        self.assertIn(code, (0, 3), out)
        self.assertAlmostEqual(lab.backend.now() - t0, 5.0, places=6)
        t1 = lab.backend.now()
        code, out = run(lab, 'panel binder_vd56 press key_ok')
        self.assertAlmostEqual(lab.backend.now(), t1, places=6)


class ElmaDetents(unittest.TestCase):
    def test_timer_takes_only_its_settings(self):
        lab = lab_of('elma_elmasonics60h')
        run(lab, 'run elma_elmasonics60h power on')
        code, out = run(lab, 'run elma_elmasonics60h time 7min')
        self.assertEqual(code, 2, out)
        self.assertIn('NOT_A_SETTING', out)
        self.assertIn('10 min 00 s', out)
        code, out = run(lab, 'run elma_elmasonics60h time 10min')
        self.assertEqual(code, 0, out)


class DefaultLabStates(unittest.TestCase):
    def test_gc8890b_fid_is_lit(self):
        lab = lab_of('agilent_gc8890b')
        code, out = run(lab, 'run agilent_gc8890b status')
        self.assertIn('ready', out)
        det = ev(lab, 'agilent_gc8890b', 'gc.method')['detector']
        self.assertTrue(all(det[k] for k in ('h2_on', 'air_on', 'makeup_on', 'flame_on')), det)

    def test_vd56_vents_at_power_on(self):
        lab = lab_of('binder_vd56')
        self.assertFalse(ev(lab, 'binder_vd56', 'power.enabled'))                       # standby when not in use (p.49)
        self.assertGreaterEqual(ev(lab, 'binder_vd56', 'pressure.target_pa'), 101325.0)
        for cmd in ('run binder_vd56 power on', 'wait 60', 'call binder_vd56 scene.set_door --angle_rad 1.5'):
            code, out = run(lab, cmd)
            self.assertEqual(code, 0, (cmd, out))
        self.assertFalse(ev(lab, 'binder_vd56', 'vacuum.valve_open'))


class LaterItems(unittest.TestCase):
    """H28: the default lab's Alicat has its factory gas (air) active; H31: FT-IR blank / measure take scan time; H32: the 8890B names
    an unknown sample id and the class passes the runtime's reason on."""
    def test_alicat_factory_gas_active(self):
        lab = lab_of('alicat_mc_1slpm_rev6')
        self.assertEqual(ev(lab, 'alicat_mc_1slpm_rev6', 'gas.selected_id'), 'mix_air')

    def test_ftir_scans_take_lab_time(self):
        iid = 'jasco_ftir4700'
        lab = lab_of(iid)
        lab.backend.host_call(iid, 'register_template_sample', sample_id='s_ea', substance_id='ethyl_acetate', phase='liquid')
        for cmd in ('power on', 'method from=400cm-1 to=4000cm-1 resolution=4cm-1', 'close lid'):
            code, out = run(lab, 'run %s %s' % (iid, cmd))
            self.assertEqual(code, 0, out)
        t0 = lab.backend.now()
        code, out = run(lab, 'run %s blank' % iid)
        self.assertEqual(code, 0, out)
        self.assertAlmostEqual(lab.backend.now() - t0, 20.0, places=6)               # 16 scans at 4 cm-1, 2.0 mm/s mirror
        for cmd in ('open lid', 'load s_ea', 'close lid', 'measure', 'spectrum'):
            code, out = run(lab, 'run %s %s' % (iid, cmd))
            self.assertEqual(code, 0, (cmd, out))
        self.assertAlmostEqual(lab.backend.now() - t0, 40.0, places=6)
        code, out = run(lab, 'call %s measure' % iid)                                  # a direct call starts a scan ...
        self.assertEqual(code, 0, out)
        code, out = run(lab, 'run %s open lid' % iid)                                  # ... and the lid stays shut meanwhile
        self.assertEqual(code, 3, out)
        self.assertIn('scan is running', out)

    def test_gc8890b_unknown_sample_reason(self):
        lab = lab_of('agilent_gc8890b')
        code, out = run(lab, 'run agilent_gc8890b load vial_superseded')
        self.assertEqual(code, 3, out)
        self.assertIn("Unknown sample_id 'vial_superseded'", out)


if __name__ == '__main__':
    unittest.main()
