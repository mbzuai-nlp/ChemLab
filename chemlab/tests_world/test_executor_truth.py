"""The physics scene as the only truth (world/executor.py, additions of 2026-12-13), with the MockExecutor.

* ok outcomes with side effects: pick, place, goto, a plugin verb (cylinder valve) and an instrument command that succeed while
  something else moved - the verb's own effect and the side effect are both in the world, the reply ends with
  'physically also: ...', robot.actions has the verb's entry and no physical_failure;
* loose locations: a container set down off its pad rests at loose_bench:L1 (info['rest']); look, look loose_bench and list
  --inventory say so; it is picked from there and placing it elsewhere clears the rest; floor_ / loose_ are no place targets;
* posture: lying (shown, NOT_UPRIGHT for pour / pipette / swirl / uncap), cleared by the robot's own place;
* quiet knock-overs: a capped bottle that tips over is a 'knocked_over' event, an open one with liquid still a 'spill';
* an instrument_call sent as the evaluator (principal 'evaluator');
* text mode: a short session gives exactly the transcript and world recorded before these additions
  (test_executor_truth_baseline.json).

    cd chemlab/tests_world && python -m unittest test_executor_truth        (about 1 min)
"""
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from test_executor import BEAKER, VIAL, WATER, make_lab, run, strip_ids, world_view      # noqa: E402
from test_executor_e2 import BUFFER, IKA, XPR, Base                                       # noqa: E402
from chemlab.world import executor as EX                                                  # noqa: E402

BASELINE = os.path.join(HERE, 'test_executor_truth_baseline.json')


class Common(Base):
    def verbs(self):
        return [a['verb'] for a in self.w.robot.actions]

    def assert_no_failure(self):
        self.assertNotIn(EX.FAILED_VERB, self.verbs())
        self.assertFalse([r for r in self.w.robot.physical_log if not r['outcome']['ok']])


class OkWithSideEffects(Common):
    def test_pick(self):
        self.setup_bench()
        self.script(ok_effect={'pick': {'containers': {VIAL: {'toppled': {}, 'quiet_if_nothing_lost': True}}}})
        n0 = len(self.w.robot.actions)
        r = self.cl('robot', 'pick', BEAKER)
        self.assertIn('ok: holding %s (from bench_pad:P1); physically also: %s was knocked over (it lies at bench_pad:P3)' % (BEAKER, VIAL),
                      r.out)
        self.assertEqual(self.w.robot.holding, BEAKER)                                   # the verb's own effect
        self.assertEqual(self.w.container(VIAL).info.get('posture'), 'lying')            # and the side effect
        self.assertEqual(self.verbs()[n0:], ['pick'])
        self.assert_no_failure()
        ev = self.physical_events()
        self.assertEqual([(e['kind'], e['container'], e['toppled'], e['knocked'], e['physical']['code']) for e in ev],
                         [('knocked_over', VIAL, True, True, 'OK')])
        rec = self.w.robot.physical_log[-1]
        self.assertEqual((rec['verb'], rec['outcome']['ok']), ('pick', True))
        self.assertTrue(rec['applied'] and 'knocked over' in rec['applied'][0])

    def test_place_lands_off_the_pad(self):
        self.setup_bench()
        self.cl('robot', 'pick', BEAKER)
        self.script(ok_effect={'place': {'location': {'loose': {'surface': 'bench', 'near': 'bench_pad:P5', 'near_m': 0.062,
                                                                'xyz': [0.41, -0.22, 0.91]}}}})
        n0 = len(self.w.robot.actions)
        r = self.cl('robot', 'place', 'bench_pad:P5')
        self.assertIn('placed %s at bench_pad:P5; physically also: %s is at loose_bench:L1 (rests loose on the bench, 62 mm from '
                      'bench_pad:P5)' % (BEAKER, BEAKER), r.out)
        c = self.w.container(BEAKER)
        self.assertEqual(c.where(), 'loose_bench:L1')
        self.assertEqual(c.info['rest'], {'xyz': [0.41, -0.22, 0.91], 'surface': 'bench', 'inside_instrument': None,
                                          'near': 'bench_pad:P5', 'note': '', 'near_m': 0.062})
        self.assertEqual(self.verbs()[n0:], ['place'])
        self.assert_no_failure()

    def test_goto(self):
        self.setup_bench()
        self.script(ok_effect={'goto': {'containers': {BUFFER: {'toppled': {}, 'quiet_if_nothing_lost': True}}}})
        n0 = len(self.w.robot.actions)
        r = self.cl('robot', 'goto', 'storage')
        self.assertIn('ok: at the storage (drove 12 s from the bench); physically also: %s was knocked over (it lies at bench_pad:P4, '
                      % BUFFER, r.out)
        self.assertEqual(self.w.robot.station, 'storage')
        self.assertEqual(self.verbs()[n0:], ['goto'])
        self.assert_no_failure()
        ev = self.physical_events()                         # open, with liquid: it lost some - a spill, quiet or not
        self.assertEqual([(e['kind'], e['container'], e['toppled']) for e in ev], [('spill', BUFFER, True)])
        self.assertGreater(sum(ev[0]['spilled_kg'].values()), 0)

    def test_plugin_verb(self):
        self.cl('robot', 'goto', 'storage')
        other = 'beaker_100ml_2'
        self.assertEqual(self.w.station_of(self.w.container(other).location), 'storage')
        self.script(ok_effect={'valve': {'containers': {other: {'toppled': {}, 'quiet_if_nothing_lost': True}}}})
        n0 = len(self.w.robot.actions)
        r = self.cl('robot', 'valve', 'cyl_n2_1', 'open')
        self.assertIn('ok: cylinder valve of cyl_n2_1 open (cylinder 205 bar); physically also: %s was knocked over' % other, r.out)
        from chemlab.world import gas as G
        self.assertTrue(G.network(self.w).cylinder('cyl_n2_1').valve_open)
        self.assertEqual(self.verbs()[n0:], ['valve'])
        self.assert_no_failure()
        self.assertEqual([(e['kind'], e['container']) for e in self.physical_events()], [('knocked_over', other)])

    def test_ok_outcome_carrying_its_effect(self):
        """An ok Outcome with 'effect' (not stripped) is taken as note_ok_effect is."""
        self.setup_bench()
        self.script(fail_verb={'pick': EX.Outcome(True, effect={'containers': {VIAL: {'posture': 'lying'}}})})
        r = self.cl('robot', 'pick', BEAKER)
        self.assertIn('physically also: %s lies on its side at bench_pad:P3' % VIAL, r.out)
        self.assert_no_failure()

    def test_note_dropped_on_failure(self):
        """A failure's own effect is what happened: notes made during that call are dropped."""
        self.setup_bench()

        class Ex(EX.MockExecutor):
            def execute(self, world, verb, args, kwargs, plan):
                EX.note_ok_effect(world, {'containers': {VIAL: {'posture': 'lying'}}})
                return EX.Outcome.failure('PICK_SLIPPED', 'the gripper slipped.')
        self.w.executor = Ex()
        self.cl('robot', 'pick', BEAKER, code='PICK_SLIPPED')
        self.assertNotIn('posture', self.w.container(VIAL).info)
        self.assertEqual(EX.flush_ok_effect(self.w), [])

    def test_instrument_command(self):
        self.setup_bench()
        self.script(ok_instrument_effect={IKA: {'containers': {BEAKER: {'posture': 'lying'}}}})
        r = self.cl('call', IKA, 'heating.set_temperature', '--temperature_k', '343.15')
        self.assertIn('note: physically also: %s lies on its side at bench_pad:P1' % BEAKER, r.out)
        self.assertTrue(any(c.get('capability') == 'heating.set_temperature' for e in self.lab.core.log.entries
                            for c in e['backend_calls']))                                # the command itself went through
        self.assertEqual(self.w.container(BEAKER).info.get('posture'), 'lying')
        rec = [x for x in self.w.robot.physical_log if x['verb'] == EX.INSTRUMENT_VERB and x['phase'] == 'before'][-1]
        self.assertEqual(rec['applied'], ['%s lies on its side at bench_pad:P1' % BEAKER])
        self.assert_no_failure()


class Loose(Common):
    def put_loose(self):
        self.setup_bench()
        self.cl('robot', 'pick', BEAKER)
        self.script(ok_effect={'place': {'location': {'loose': {'surface': 'bench', 'near': 'bench_pad:P5', 'near_m': 0.062}}}})
        self.cl('robot', 'place', 'bench_pad:P5')
        self.script()

    def test_round_trip(self):
        self.put_loose()
        r = self.cl('robot', 'look', BEAKER)
        self.assertIn('where      loose_bench:L1\n', r.out)
        self.assertIn('rests      rests loose on the bench, 62 mm from bench_pad:P5\n', r.out)
        self.assertNotIn('posture', r.out)
        r = self.cl('robot', 'look', 'loose_bench')
        self.assertIn('loose_bench (bench): resting loose at the bench, at no named place', r.out)
        self.assertIn('L1             %-28s rests loose on the bench, 62 mm from bench_pad:P5' % BEAKER, r.out)
        r = self.cl('list', '--inventory', 'bench')
        self.assertIn('loose_bench:L1', r.out)
        self.assertIn('rests loose on the bench, 62 mm from bench_pad:P5', r.out)
        self.assertFalse(self.w.in_hood({'place': 'loose_bench', 'position': 'L1'}))
        self.cl('robot', 'pick', BEAKER)                                                 # picked as from anywhere else
        self.assertEqual(self.w.robot.holding, BEAKER)
        self.cl('robot', 'place', 'loose_bench:L1', code='UNKNOWN_LOCATION')            # not a place to set things down at
        self.cl('robot', 'place', 'bench_pad:P5')
        c = self.w.container(BEAKER)
        self.assertEqual(c.where(), 'bench_pad:P5')
        self.assertNotIn('rest', c.info)
        self.assertNotIn('rests', self.cl('robot', 'look', BEAKER).out)

    def test_floor_is_no_target_either(self):
        self.setup_bench()
        self.script(fail_verb={'pick': EX.drop()})
        self.cl('robot', 'pick', VIAL, code='DROPPED')                                  # floor_bench:F1 exists now
        self.assertEqual(self.w.container(VIAL).where(), 'floor_bench:F1')
        self.assertEqual(self.w.container(VIAL).info.get('posture'), 'lying')
        self.script()
        self.cl('robot', 'pick', VIAL)
        self.cl('robot', 'place', 'floor_bench:F1', code='UNKNOWN_LOCATION')
        self.cl('robot', 'place', 'bench_pad:P3')
        self.assertNotIn('posture', self.w.container(VIAL).info)

    def test_inside_an_instrument(self):
        """Lying loose inside the XPR204E weighing chamber: the balance's door check applies to the pick."""
        self.setup_bench()
        self.cl('run', XPR, 'door', 'open')
        self.cl('robot', 'pick', BEAKER)
        self.script(ok_effect={'place': {'containers': {BEAKER: {
            'location': {'loose': {'surface': 'instrument', 'inside_instrument': XPR, 'note': 'beside the pan'}},
            'posture': 'lying'}}}})
        r = self.cl('robot', 'place', '%s:pan' % XPR)
        self.assertIn('%s is at loose_bench:L1 (lies inside %s (beside the pan))' % (BEAKER, XPR), r.out)
        self.script()
        r = self.cl('robot', 'look', BEAKER)
        self.assertIn('rests      lies inside %s (beside the pan)\n' % XPR, r.out)
        self.assertIn('posture    lies on its side\n', r.out)
        self.cl('run', XPR, 'door', 'close')
        r = self.lab.chemlab('robot', 'pick', BEAKER)
        self.assertEqual(r.exit_code, 3, r.err)                                          # the closed door
        self.cl('run', XPR, 'door', 'open')
        self.cl('robot', 'pick', BEAKER)


class Posture(Common):
    def test_lying_refused_then_set_upright(self):
        self.setup_bench()
        self.script(ok_effect={'pick': {'containers': {BEAKER: {'posture': 'lying'}}}})
        self.cl('robot', 'pick', WATER)
        self.script()
        self.assertIn('posture    lies on its side\n', self.cl('robot', 'look', BEAKER).out)
        r = self.cl('robot', 'pour', '--to', BEAKER, '--volume', '5mL', code='NOT_UPRIGHT')
        self.assertIn('%s lies on its side at bench_pad:P1.' % BEAKER, r.err)
        self.cl('robot', 'place', 'bench_pad:P2')
        self.cl('robot', 'pipette', '--from', BEAKER, '--to', WATER, '--volume', '1mL', code='NOT_UPRIGHT')
        self.cl('robot', 'swirl', BEAKER, code='NOT_UPRIGHT')
        self.script(ok_effect={'pick': {'containers': {VIAL: {'posture': 'lying'}}}})
        self.cl('robot', 'pick', WATER)
        self.cl('robot', 'place', 'bench_pad:P2')
        self.script()
        self.cl('robot', 'uncap', VIAL, code='NOT_UPRIGHT')
        self.cl('robot', 'pick', BEAKER)                                                 # a lying container is picked up
        self.cl('robot', 'place', 'bench_pad:P1')                                        # and set down upright
        self.assertNotIn('posture', self.w.container(BEAKER).info)
        self.assertNotIn('posture', self.cl('robot', 'look', BEAKER).out)
        self.script(ok_effect={'pick': {'containers': {VIAL: {'posture': 'upright'}}}})
        r = self.cl('robot', 'pick', WATER)
        self.assertIn('physically also: %s stands upright at bench_pad:P3' % VIAL, r.out)
        self.cl('robot', 'place', 'bench_pad:P2')
        self.cl('robot', 'uncap', VIAL)
        self.cl('robot', 'pipette', '--from', BEAKER, '--to', VIAL, '--volume', '1mL')


class QuietKnocks(Common):
    def test_capped_quiet_open_spills(self):
        self.setup_bench()
        self.script(fail_verb={'pick': EX.effect({'containers': {VIAL: {'toppled': {}, 'quiet_if_nothing_lost': True},
                                                                  BUFFER: {'toppled': {'quiet_if_nothing_lost': True}}}},
                                                 code='KNOCKED')})
        self.cl('robot', 'pick', BEAKER, code='KNOCKED')
        ev = self.physical_events()
        self.assertEqual([(e['kind'], e['container'], e['toppled']) for e in ev],
                         [('knocked_over', VIAL, True), ('spill', BUFFER, True)])
        self.assertEqual(ev[0]['spilled_kg'], {})

    def test_default_is_a_spill(self):
        self.setup_bench()
        self.script(fail_verb={'pick': EX.effect({'containers': {VIAL: 'toppled'}}, code='KNOCKED')})
        self.cl('robot', 'pick', BEAKER, code='KNOCKED')
        self.assertEqual([(e['kind'], e['container']) for e in self.physical_events()], [('spill', VIAL)])

    def test_quiet_drop(self):
        self.setup_bench()
        self.script(fail_verb={'pick': EX.effect({'dropped': {'container': VIAL, 'quiet_if_nothing_lost': True}}, code='DROPPED')})
        self.cl('robot', 'pick', VIAL, code='DROPPED')
        self.assertEqual([(e['kind'], e['container'], e['dropped']) for e in self.physical_events()], [('knocked_over', VIAL, True)])


class EvaluatorCall(Common):
    def test_principal_evaluator(self):
        b = self.lab.backend
        seen = []
        orig = b.evaluator_invoke

        def spy(iid, cap, args, rid):
            seen.append((iid, cap, dict(args)))
            return orig(iid, cap, args, rid)
        b.evaluator_invoke = spy
        call = {'instrument': XPR, 'capability': 'scene.set_door', 'arguments': {'side': 'right', 'opening_m': 0.03},
                'principal': 'evaluator'}
        self.script(ok_effect={'goto': {'instrument_call': call}})
        r = self.cl('robot', 'goto', 'storage')
        self.assertIn('physically also: %s records where the hand left it (scene.set_door opening_m=0.03, side=right)' % XPR, r.out)
        self.assertEqual(seen, [(XPR, 'scene.set_door', {'side': 'right', 'opening_m': 0.03})])
        k = 'door.right.opening_m'
        self.assertEqual(b.evaluator_read(XPR, [k])['observations'][k]['value'], 0.03)
        e = self.physical_events()[-1]
        self.assertEqual((e['kind'], e['status'], e['physical']['code']), ('instrument_call', 'succeeded', 'OK'))


class TextMode(unittest.TestCase):
    def test_transcript_as_before(self):
        with open(BASELINE) as f:
            base = json.load(f)
        lab = make_lab()
        seq = [tuple(x) for x in base['seq']]
        replies = json.loads(json.dumps(strip_ids(run(lab, seq))))
        self.assertEqual(replies, base['replies'])
        self.assertEqual(json.loads(world_view(lab)), base['world'])
        self.assertEqual(lab.backend.world.robot.physical_log, [])


if __name__ == '__main__':
    unittest.main()
