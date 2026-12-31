"""Instruments late in the lab's day: a measurement started after many hours of lab time ends as one started at the beginning does.

The first three cases ran for ever or stopped with a program error before release 2.0.3; a run that does not end within the time
limit fails the test (signal.alarm, so Linux and macOS only).  The last two guard the quicker copies that the Turbiscan and the
freeze dryer make of their records since 2.0.3: the same content, and still the caller's own.
"""
import copy
import json
import signal
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from asset_runtime import antonpaar_trb as trb                      # noqa: E402
from asset_runtime import bruker_minispecmq20 as minispec           # noqa: E402
from asset_runtime import edinburgh_fls1000tcspc as fls             # noqa: E402
from asset_runtime import microtrac_turbiscanlab as turbiscan       # noqa: E402
import basic40_runtime_vacuum as vacuum                             # noqa: E402

LIMIT_S = 60


class TooLong(BaseException):
    pass


def _late(*_):
    raise TooLong


class LongLabTimes(unittest.TestCase):
    def setUp(self):
        self._old = signal.signal(signal.SIGALRM, _late)
        signal.alarm(LIMIT_S)

    def tearDown(self):
        signal.alarm(0)
        signal.signal(signal.SIGALRM, self._old)

    def _ends(self, runtime, steps, dt):
        try:
            for _ in range(steps):
                runtime.step(dt)
                if runtime.phase != 'running':
                    break
        except TooLong:
            self.fail('the run did not end within %d s of real time' % LIMIT_S)
        self.assertNotEqual(runtime.phase, 'running')

    def test_fls1000_acquisition_ends_at_any_hour(self):
        base = dict(excitation_wavelength_m=375e-9, emission_wavelength_m=375e-9, repetition_hz=500000, time_window_s=2e-6, bins=512,
                    slit_width_m=.001, target_count=50, fit_model='mono')
        for clock, move_m, dt, stop_kind, longest, seed in ((72684.81335193687, 1.1900414239523405e-07, .05, 'total_counts', 1., 2),
                                                            (57053.00736273199, 2.3286144654238664e-08, .2, 'time', 2., 7),
                                                            (428782.8991952255, 2.465774359829145e-07, .5, 'time', .3, 9)):
            method = dict(base, stop_kind=stop_kind, max_acquisition_s=longest)
            r = fls.EdinburghFls1000tcspcRuntime()
            r.invoke('plant.configure', **dict(fls.PLANT_EXAMPLE, source_model='EPL-375', seed=seed))
            r.invoke('sample.load', **fls.IRF_EXAMPLE)
            r.invoke('sample.cover', opened=False)
            r.invoke('power.set', enabled=True)
            r.invoke('source.arm', enabled=True)
            r.invoke('method.configure', **method)
            r.time_s = clock
            r.wavelength = method['emission_wavelength_m'] + move_m      # the monochromator has to move first
            r.slit = method['slit_width_m']
            r.invoke('irf.start')
            self._ends(r, 60, dt)
            self.assertEqual(r.phase, 'succeeded')
            self.assertTrue(r.histograms)

    def test_minispec_ends_when_the_rf_energy_is_used_up(self):
        for clock, dt in ((181., 1.), (36000., .5)):
            r = minispec.BrukerMinispecMq20Runtime()
            for cap, args in (('plant.configure', dict(minispec.PLANT_EXAMPLE, rf_budget_j=.05)), ('solution.register', minispec.SAMPLE_EXAMPLE),
                              ('lid.set', {'opened': True}), ('sample.load', {'sample_id': minispec.SAMPLE_EXAMPLE['sample_id']}),
                              ('lid.set', {'opened': False}), ('power.set', {'enabled': True}),
                              ('method.configure', dict(minispec.METHOD_EXAMPLE, sequence='cpmg', rf_power_w=100., points=64, averages=2,
                                                        echo_spacing_s=.005))):
                r.invoke(cap, **args)
            r.time_s = clock
            r.invoke('acquisition.start')
            self._ends(r, 200, dt)
            self.assertEqual(r.phase, 'failed')
            self.assertLessEqual(r.rf_delivered, r.plant['rf_budget_j'])

    def test_tribometer_back_and_forth_run_late_in_the_day(self):
        for clock, frequency_hz in ((600000., 1.3), (526004.5, 1.3), (700000., 2.6)):
            r = trb.AntonpaarTrbRuntime()
            r.invoke('plant.configure', **trb.PLANT_EXAMPLE)
            r._ticks = round(clock / trb.DT)
            r.time_s = r._ticks * trb.DT
            for cap, args in (('lid.set', {'opened': True}), ('specimen.load', trb.SAMPLE_EXAMPLE), ('pin.load', trb.PIN_EXAMPLE),
                              ('power.set', {'enabled': True}), ('normal_load.set', {'force_n': 2.}), ('radius.set', {'radius_m': .01}),
                              ('drive.configure', dict(trb.DRIVE_EXAMPLE, mode='linear', frequency_hz=frequency_hz, stroke_m=.004)),
                              ('contact.set', {'engaged': True}), ('lid.set', {'opened': False}),
                              ('method.configure', dict(trb.METHOD_EXAMPLE, duration_s=10.)), ('acquisition.start', {})):
                r.invoke(cap, **args)
            self._ends(r, 200, .1)
            self.assertEqual((r.phase, r.error), ('succeeded', None))
            self.assertAlmostEqual(r.elapsed, 10., places=9)

    def test_turbiscan_answers_are_the_callers_own(self):
        r = turbiscan.MicrotracTurbiscanlabRuntime()
        for cap, args in (('plant.configure', turbiscan.PLANT_EXAMPLE), ('sample.set_position', {'distance_m': .105}), ('lid.set', {'opened': True}),
                          ('sample.load', turbiscan.SAMPLE_EXAMPLE), ('lid.set', {'opened': False}), ('sample.set_position', {'distance_m': 0.}),
                          ('power.set', {'enabled': True}),
                          ('method.configure', dict(turbiscan.METHOD_EXAMPLE, duration_s=60., scan_interval_s=8., scan_end_m=.011))):
            r.invoke(cap, **args)
        s = r.session('agent')
        op = s.invoke(instance_id=r.instance_id, capability_id='acquisition.start', arguments={}, request_id='q1')['operation_id']
        r.step(20.)
        for _ in range(2):                                               # while it runs, then after the end
            before = json.dumps([s.poll(op), r._result()], sort_keys=True)
            self.assertEqual(s.poll(op)['result'], r._result())
            for result in (s.poll(op)['result'], r._result()):
                for scan in result['profiles'][:1] + ([result['partial_profile']] if result['partial_profile'] else []):
                    scan['height_m'].append(99.)
                    scan['backscatter_fraction'][:] = []
                result['profiles'].append('changed')
            self.assertEqual(json.dumps([s.poll(op), r._result()], sort_keys=True), before)
            r.step(60.)
        self.assertEqual(r.phase, 'succeeded')

    def test_freeze_dryer_graph_is_copied_whole(self):
        graph = {key: [[float(i), -85. + i] for i in range(1440)] for key in ('condenser_c', 'pressure_mbar', 'sample_c', 'shelf_c')}
        quick = vacuum._lyo_graph_copy(graph)
        self.assertEqual(quick, copy.deepcopy(graph))
        quick['shelf_c'][0][1] = 0.
        quick['sample_c'].append([0., 0.])
        self.assertEqual(graph['shelf_c'][0], [0., -85.])
        self.assertEqual(len(graph['sample_c']), 1440)
        self.assertIsNone(vacuum._lyo_graph_copy(None))
        host = vacuum.LyovaporHost()
        host.create_instance('dryer')
        host._instances['dryer'].state['graph.log'] = graph
        host.step(1.)
        after = host._instances['dryer'].state['graph.log']
        self.assertEqual(after, graph)
        self.assertIsNot(after['shelf_c'], graph['shelf_c'])
        self.assertIsNot(after['shelf_c'][0], graph['shelf_c'][0])


if __name__ == '__main__':
    unittest.main()
