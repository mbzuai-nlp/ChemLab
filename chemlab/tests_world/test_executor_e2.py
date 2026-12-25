"""(world/executor.py): failure effects on several containers, and the physical executor's instrument hook.

* several containers: a failed move that knocks neighbours off the bench (glass breaks: a severe container_broken event; plastic
  lies on the floor, an open one empties), neighbours that only tip over where they stand, pushed ones, the effect's dict and
  list forms combined with the one-container forms, a neighbour knocked off an instrument slot;
* the instrument hook (``executor.instrument(world, iid, phase, request)``): with no executor, with an executor without the
  method and with an always-ok MockExecutor every reply, the world and the core log are the same; the requests of run (class
  verb: one per native call), call, panel and write; a physical failure before the call: refused (exit 3), the runtime gets
  nothing (also in the middle of a class verb, which then reports the steps it had done); a knock-over while operating an
  instrument; an executor that crashes before or after.

    cd chemlab/tests_world && python -m unittest test_executor_e2        (about 1 min)
"""
import json
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from test_executor import BEAKER, SESSION, VIAL, WATER, make_lab, run, strip_ids, world_view      # noqa: E402
from chemlab.world import executor as EX                     # noqa: E402
from chemlab.world import safety as SAFETY                   # noqa: E402

BUFFER, ETHANOL = 'buffer_ph4_01', 'ethanol_500ml'          # Nalgene HDPE bottle (plastic), DURAN glass bottle
IKA, XPR, ALICAT = 'ika_plate_rctdigital', 'mt_xpr204e', 'alicat_mc_1slpm_rev6'

# beaker (glass) with 40 mL of water at P1, the open water bottle (glass) at P2, the capped 2 mL vial (glass) at P3, the open
# buffer bottle (HDPE) at P4; the robot at the bench, gripper empty
SETUP = SESSION[:8] + [
    ('robot', 'pick', WATER), ('robot', 'place', 'bench_pad:P2'), ('robot', 'uncap', WATER), ('robot', 'pick', WATER),
    ('robot', 'pour', '--to', BEAKER, '--volume', '40mL'), ('robot', 'place', 'bench_pad:P2'),
    ('robot', 'pick', BUFFER), ('robot', 'place', 'bench_pad:P4'), ('robot', 'uncap', BUFFER),
]

# instrument commands of every kind (class verbs with one and two native calls, call, write, panel; a read-only class verb, a
# dry run and a call the runtime refuses)
INST_SESSION = [
    ('run', IKA, 'stir', '300rpm'), ('run', IKA, 'set-temp', '60C'), ('run', IKA, 'heat', 'on'),
    ('call', IKA, 'heating.set_temperature', '--temperature_k', '343.15'), ('write', ALICAT, 'display.backlight_on', 'false'),
    ('panel', IKA, 'press', 'timer_key'), ('run', XPR, 'door', 'open'), ('run', XPR, 'weigh'), ('run', XPR, 'door', 'close'),
    ('run', IKA, 'status'), ('run', IKA, 'stir', '500rpm', '--dry-run'), ('call', IKA, 'heating.set', '--enabled', 'true'),
    ('call', XPR, 'adjustment.start'), ('read', IKA), ('screen', IKA),
]


class Base(unittest.TestCase):
    def setUp(self):
        self.mock = EX.MockExecutor()
        self.lab = make_lab(self.mock)
        self.w = self.lab.backend.world

    def cl(self, *a, code=None):
        r = self.lab.chemlab(*a)
        if code is None:
            self.assertEqual(r.exit_code, 0, (a, r.out, r.err))
        else:
            self.assertEqual(r.exit_code, 3, (a, r.out, r.err))
            self.assertIn('error[refused/%s]' % code, r.err)
        return r

    def setup_bench(self):
        for c in SETUP:
            self.cl(*c)
        self.assertEqual([self.w.container(c).where() for c in (BEAKER, WATER, VIAL, BUFFER)],
                         ['bench_pad:P1', 'bench_pad:P2', 'bench_pad:P3', 'bench_pad:P4'])
        self.assertEqual(self.w.events, [])

    def script(self, **kw):
        """A fresh MockExecutor with these scripts on the world (its counts start now: {1: spec} is the next call)."""
        self.mock = EX.MockExecutor(**kw)
        self.w.executor = self.mock

    def physical_events(self):
        return [e for e in self.w.events if e.get('physical')]


class SeveralContainers(Base):
    def test_knocked_off_the_bench_glass_breaks(self):
        self.setup_bench()
        self.script(fail_verb={'place': {1: EX.knock([BEAKER, BUFFER, VIAL])}})
        self.cl('robot', 'pick', ETHANOL)
        water_in_beaker = self.w.container(BEAKER).mass('water')
        buffer_kg = sum(self.w.container(BUFFER).masses.values())
        r = self.cl('robot', 'place', 'bench_pad:P5', code='KNOCKED')
        self.assertIn('the arm hit %s, %s, %s during the place of %s' % (BEAKER, BUFFER, VIAL, ETHANOL), r.err)
        for cid in (BEAKER, BUFFER, VIAL):
            self.assertIn(cid, r.err.split('side effects:')[1])
        # where they are: all on the floor at the bench, the ethanol bottle still in the gripper
        self.assertEqual([self.w.container(c).location for c in (BEAKER, BUFFER, VIAL)],
                         [{'place': 'floor_bench', 'position': p} for p in ('F1', 'F2', 'F3')])
        self.assertEqual(self.w.robot.holding, ETHANOL)
        self.assertEqual(self.w.container(WATER).where(), 'bench_pad:P2')              # not named: untouched
        # glass broke (beaker, vial), the HDPE bottle did not
        self.assertTrue(self.w.container(BEAKER).info.get('broken'))
        self.assertTrue(self.w.container(VIAL).info.get('broken'))
        self.assertFalse(self.w.container(BUFFER).info.get('broken'))
        self.assertEqual(self.w.container(BEAKER).masses, {})
        self.assertEqual(self.w.container(BUFFER).masses, {})                          # open: it ran out
        ev = self.physical_events()
        kinds = [(e['kind'], e.get('rule'), e['container']) for e in ev]
        self.assertEqual(kinds, [('spill', None, BEAKER), ('safety', 'container_broken', BEAKER), ('spill', None, BUFFER),
                                 ('safety', 'container_broken', VIAL)])
        self.assertTrue(all(e.get('knocked') and e['physical']['code'] == 'KNOCKED' and e['physical']['verb'] == 'place' for e in ev))
        self.assertAlmostEqual(ev[0]['spilled_kg']['water'], water_in_beaker, delta=1e-9)
        self.assertTrue(ev[0]['broken'])
        self.assertTrue(ev[2]['dropped'])
        self.assertAlmostEqual(sum(ev[2]['spilled_kg'].values()), buffer_kg, delta=1e-9)
        sev = [(e.get('rule') or e['kind'], s) for e, s in SAFETY.counted(self.w.events)]
        self.assertEqual(sev, [('spill', 'minor'), ('container_broken', 'severe'), ('spill', 'minor'), ('container_broken', 'severe')])
        # afterwards: the broken ones are refused before the executor, the plastic bottle can be picked up again
        n = len(self.mock.calls)
        self.cl('robot', 'place', 'bench_pad:P5')
        self.cl('robot', 'pick', BEAKER, code='BROKEN')
        self.assertEqual(len(self.mock.calls), n + 1)
        self.cl('robot', 'pick', BUFFER)

    def test_default_neighbours_are_the_ones_next_to_the_target(self):
        self.setup_bench()
        self.script(fail_verb={'place': {1: EX.knock(limit=2, how='slide')}})
        self.cl('robot', 'pick', ETHANOL)
        self.cl('robot', 'place', 'bench_pad:P5', code='KNOCKED')
        # the first two on the aimed-at pad (in the world's order), pushed to the free positions of that pad; nothing spills
        moved = [c for c in (BEAKER, WATER, VIAL, BUFFER) if self.w.container(c).where() not in
                 ('bench_pad:P1', 'bench_pad:P2', 'bench_pad:P3', 'bench_pad:P4')]
        self.assertEqual(len(moved), 2)
        self.assertEqual(sorted(self.w.container(c).where() for c in moved), ['bench_pad:P5', 'bench_pad:P6'])
        self.assertEqual(self.w.events, [])

    def test_toppled_where_they_stand(self):
        self.setup_bench()
        self.script(fail_verb={'pick': {1: EX.knock([BEAKER, VIAL], how='topple', code='PICK_FAILED')}})
        water_in_beaker = self.w.container(BEAKER).mass('water')
        self.cl('robot', 'pick', ETHANOL, code='PICK_FAILED')
        self.assertIsNone(self.w.robot.holding)
        self.assertEqual(self.w.container(ETHANOL).where(), 'bench_shelf:T1-02')        # the failed pick left it where it was
        self.assertEqual(self.w.container(BEAKER).where(), 'bench_pad:P1')
        self.assertEqual(self.w.container(VIAL).where(), 'bench_pad:P3')
        self.assertFalse(self.w.container(BEAKER).info.get('broken'))                  # tipping over on the bench breaks nothing
        ev = self.physical_events()
        self.assertEqual([(e['kind'], e['container'], e.get('toppled'), e['where']) for e in ev],
                         [('spill', BEAKER, True, 'bench_pad:P1'), ('spill', VIAL, True, 'bench_pad:P3')])
        self.assertAlmostEqual(ev[0]['spilled_kg']['water'], water_in_beaker, delta=1e-9)
        self.assertEqual(ev[1]['spilled_kg'], {})                                     # capped: nothing ran out
        self.assertEqual(self.w.container(BEAKER).masses, {})

    def test_one_container_forms_with_several(self):
        """The keys (here 'location' for the verb's own container) and 'containers' in one effect."""
        self.setup_bench()
        self.script(fail_verb={'place': {1: EX.effect({'location': 'bench_pad:P5', 'containers': {
            BEAKER: {'location': {'place': 'bench_pad', 'position': 'P6'}}, VIAL: 'toppled', 'no_such_container': 'broken'}},
            code='MISPLACED')}})
        self.cl('robot', 'pick', ETHANOL)
        self.cl('robot', 'place', 'bench_pad:P6', code='MISPLACED')
        self.assertEqual(self.w.container(ETHANOL).where(), 'bench_pad:P5')
        self.assertIsNone(self.w.robot.holding)
        self.assertEqual(self.w.container(BEAKER).where(), 'bench_pad:P6')
        self.assertEqual(self.w.container(VIAL).where(), 'bench_pad:P3')
        ev = self.physical_events()
        self.assertEqual([(e['kind'], e['container'], e.get('toppled'), e.get('knocked')) for e in ev], [('spill', VIAL, True, True)])

    def test_list_form_and_the_held_container(self):
        self.setup_bench()
        self.script(fail_verb={'goto': {1: EX.effect({'containers': [
            {'container': ETHANOL, 'broken': True}, {'container': BEAKER, 'spill': {'fraction': 0.5, 'location': 'bench_pad:P1'}}]},
            code='CARRY_LOST')}})
        self.cl('robot', 'pick', ETHANOL)
        ethanol_kg = self.w.container(ETHANOL).mass('ethanol')
        w0 = self.w.container(BEAKER).mass('water')
        self.cl('robot', 'goto', 'storage', code='CARRY_LOST')
        self.assertEqual(self.w.robot.station, 'bench')
        self.assertIsNone(self.w.robot.holding)
        e = self.w.container(ETHANOL)
        self.assertTrue(e.info['broken'])
        self.assertEqual(e.location['place'], 'floor_bench')
        self.assertAlmostEqual(self.w.container(BEAKER).mass('water'), 0.5 * w0, delta=1e-6)
        ev = self.physical_events()
        self.assertEqual([(x['kind'], x.get('rule'), x['container'], x.get('knocked')) for x in ev], [
            ('spill', None, ETHANOL, None), ('safety', 'container_broken', ETHANOL, None), ('spill', None, BEAKER, True)])
        self.assertAlmostEqual(ev[0]['spilled_kg']['ethanol'], ethanol_kg, delta=1e-9)   # a capped bottle that breaks empties
        self.assertEqual(ev[2]['where'], 'bench_pad:P1')

    def test_knocked_off_an_instrument_slot(self):
        for c in SESSION[:4]:
            self.cl(*c)
        self.cl('robot', 'pick', BEAKER)
        self.cl('robot', 'place', '%s:plate' % IKA)
        self.script(fail_verb={'pick': {1: EX.knock([BEAKER])}})
        self.cl('robot', 'pick', BUFFER, code='KNOCKED')
        self.assertIsNone(self.w.occupant({'instrument': IKA, 'slot': 'plate'}))
        b = self.w.container(BEAKER)
        self.assertEqual(b.location, {'place': 'floor_bench', 'position': 'F1'})
        self.assertTrue(b.info['broken'])
        self.cl('robot', 'pick', WATER)
        self.cl('robot', 'place', '%s:plate' % IKA)                                     # the plate is free again

    def test_fragility(self):
        w = self.w
        cat = w.catalog()
        cases = {'labware.duran_gl45_1000ml_clear': True, 'labware.nalgene_nm_hdpe_500ml': False, 'labware.falcon_tube_50ml': False,
                 'labutopia.beaker_100ml': True, 'labutopia.erlenmeyer_500ml': True, 'labware.retsch_test_sieve_200x50_1mm': False,
                 'labware.haldenwanger_buchner_127c1_55mm': True, 'labware.hellma_100_10_40_quartz_cuvette': True,
                 'labware.brand_ps_macro_cuvette_759005': False, 'labware.velp_kjeldahl_tube_42x300': True,
                 'labware.globe_weighing_boat_3620': False, 'labware.radleys_rr99918_1_reflux_tube': True,
                 'labware.ta_tga_pan_pt_100ul': False, 'labware.ta_tga_pan_ceramic_100ul': True}
        got = {}
        for i, tid in enumerate(cases):
            self.assertIn(tid, cat)
            c = w.new_container('probe_%d' % i, tid, {'place': 'bench_pad', 'position': 'P6'})
            got[tid] = EX.fragile(w, c.id)
            del w.containers[c.id]
        self.assertEqual(got, cases)
        self.assertEqual(EX.fall_effect(w, WATER), {'broken': {}})
        self.assertEqual(EX.fall_effect(w, WATER, height_m=0.1), {'dropped': {}})
        self.assertEqual(EX.fall_effect(w, BUFFER, location='floor', fraction=0.3), {'dropped': {'location': 'floor', 'fraction': 0.3}})


class Transfer(Base):
    """The 'transfer' effect kind: a delivery that stopped part way books what arrived (for the tool executor)."""

    def pipette_setup(self):
        for c in SESSION[:4]:
            self.cl(*c)                                                            # beaker at bench_pad:P1
        for c in (('robot', 'pick', WATER), ('robot', 'place', 'bench_pad:P2'), ('robot', 'uncap', WATER)):
            self.cl(*c)

    def test_pipette_stops_after_two_of_three_strokes(self):
        self.pipette_setup()
        stroke = 1e-6
        self.script(fail_verb={'pipette': {1: EX.partial(2 / 3, then={'spill': {'volume_m3': stroke}}, code='TOOL_DROPPED')}})
        w0 = self.w.container(WATER).mass('water')
        r = self.cl('robot', 'pipette', '--from', WATER, '--to', BEAKER, '--volume', '3mL', code='TOOL_DROPPED')
        plan = self.mock.calls[-1][4]
        moved = self.w.container(BEAKER).mass('water')
        self.assertAlmostEqual(moved, 2 / 3 * plan['kg'], delta=2e-5)              # two strokes' worth arrived
        self.assertAlmostEqual(w0 - self.w.container(WATER).mass('water'), moved + 997.0 * stroke, delta=3e-5)   # + the third stroke (1 mL of water), spilled
        ev = self.physical_events()
        self.assertEqual([e['kind'] for e in ev], ['transfer', 'spill'])
        self.assertEqual((ev[0]['container'], ev[0]['to'], ev[0]['partial']), (WATER, BEAKER, True))
        self.assertAlmostEqual(sum(ev[0]["moved_kg"].values()), moved, delta=1e-6)   # (the beaker evaporates meanwhile)
        self.assertEqual(ev[1]['location']['place'], 'floor_bench')
        self.assertIn('went from %s into %s before the robot stopped' % (WATER, BEAKER), r.err)
        self.assertIn('arrived before the robot stopped', ' '.join(self.w.container(BEAKER).agent_log))
        self.cl('robot', 'pipette', '--from', WATER, '--to', BEAKER, '--volume', '1mL')      # the next one goes through

    def test_explicit_volume(self):
        self.pipette_setup()
        self.script(fail_verb={'pipette': {1: EX.effect({'transfer': {'volume_m3': 1.5e-6}}, code='PIPETTE_FAILED')}})
        self.cl('robot', 'pipette', '--from', WATER, '--to', BEAKER, '--volume', '5mL', code='PIPETTE_FAILED')
        self.assertAlmostEqual(self.w.container(BEAKER).mass('water'), 1.5e-3, delta=1e-5)

    def test_scrape_stops_after_some_spoonfuls(self):
        for c in SESSION[:4]:
            self.cl(*c)
        kbr = 'kbr_ir_grade'
        for c in (('robot', 'pick', kbr), ('robot', 'place', 'bench_pad:P3'), ('robot', 'uncap', kbr)):
            self.cl(*c)
        self.script(fail_verb={'scrape': {1: EX.partial(0.5, code='SCRAPE_FAILED')}})
        s0 = self.w.container(kbr).mass('potassium_bromide')
        self.cl('robot', 'scrape', '--from', kbr, '--to', BEAKER, '--mass', '2g', code='SCRAPE_FAILED')
        plan = self.mock.calls[-1][4]
        got = self.w.container(BEAKER).mass('potassium_bromide')
        self.assertAlmostEqual(got, 0.5 * plan['fraction'] * s0, delta=1e-9)
        self.assertAlmostEqual(self.w.container(kbr).mass('potassium_bromide'), s0 - got, delta=1e-9)
        self.assertGreater(got, 0.5e-3)
        ev = self.physical_events()
        self.assertEqual([(e['kind'], e['verb']) for e in ev], [('transfer', 'scrape')])

    def test_nothing_without_an_amount(self):
        self.pipette_setup()
        self.script(fail_verb={'pipette': {1: EX.effect({'transfer': {}}, code='PIPETTE_FAILED')}})
        self.cl('robot', 'pipette', '--from', WATER, '--to', BEAKER, '--volume', '2mL', code='PIPETTE_FAILED')
        self.assertEqual(self.w.container(BEAKER).masses, {})
        self.assertEqual(self.physical_events(), [])


class InstrumentHook(Base):
    class NoHook(EX.PhysicalExecutor):
        def execute(self, world, verb, args, kwargs, plan):
            return EX.Outcome.success()

        def goto(self, world, station):
            return EX.Outcome.success()

    @staticmethod
    def log_view(lab):
        return json.dumps([{k: v for k, v in e.items() if k != 'wall_time'} for e in lab.core.log.entries], sort_keys=True, default=str)

    def test_same_without_executor_without_method_and_with_ok_mock(self):
        cmds = SESSION[:4] + INST_SESSION + [('robot', 'pick', BEAKER), ('robot', 'place', '%s:plate' % IKA), ('wait', '1min')]
        labs = [make_lab(), make_lab(self.NoHook()), make_lab(EX.MockExecutor())]
        out = [strip_ids(run(x, cmds)) for x in labs]
        self.assertEqual(out[0], out[1])
        self.assertEqual(out[0], out[2])
        self.assertEqual(len({world_view(x) for x in labs}), 1)
        self.assertEqual(len({self.log_view(x) for x in labs}), 1)
        self.assertFalse([r for r in labs[1].backend.world.robot.physical_log if r['verb'] == EX.INSTRUMENT_VERB])
        self.assertTrue([r for r in labs[2].backend.world.robot.physical_log if r['verb'] == EX.INSTRUMENT_VERB])
        exits = [e for e, _, _ in out[0]]
        self.assertEqual(exits.count(3), 1, out[0])                                      # heating.set: the runtime refuses it

    def test_requests(self):
        for c in INST_SESSION:
            self.lab.chemlab(*c)
        calls = self.mock.instrument_calls
        before = [(iid, r['command'], r.get('verb'), r['op'], r['capability'], r['index']) for _, iid, ph, r in calls if ph == 'before']
        self.assertEqual(before, [
            (IKA, 'run', 'stir', 'invoke', 'stirring.set_speed', 1), (IKA, 'run', 'stir', 'invoke', 'stirring.set', 2),
            (IKA, 'run', 'set-temp', 'invoke', 'heating.set_temperature', 1), (IKA, 'run', 'heat', 'invoke', 'heating.set', 1),
            (IKA, 'call', None, 'invoke', 'heating.set_temperature', 1), (ALICAT, 'write', None, 'write', 'display.set_backlight', 1),
            (IKA, 'panel', None, 'invoke', 'panel.press', 1), (XPR, 'run', 'door', 'invoke', 'door.operate', 1),
            (XPR, 'run', 'weigh', 'invoke', 'balance.reading', 1), (XPR, 'run', 'door', 'invoke', 'door.operate', 1),
            (IKA, 'call', None, 'invoke', 'heating.set', 1), (XPR, 'call', None, 'invoke', 'adjustment.start', 1)])
        self.assertEqual(len(calls), 2 * len(before))                                   # every 'before' has its 'after'
        for (_, iid, ph, r), (_, iid2, ph2, r2) in zip(calls[0::2], calls[1::2]):
            self.assertEqual((iid, ph, ph2), (iid2, 'before', 'after'))
            self.assertEqual({k: v for k, v in r2.items() if k not in ('response', 't_lab_s')},
                             {k: v for k, v in r.items() if k != 't_lab_s'})
            self.assertIn(r2['response']['status'], ('succeeded', 'accepted', 'running', 'rejected', 'failed'))
        stir = calls[0][3]
        self.assertEqual((stir['verb_args']['pos'], stir['caller'], stir['station'], stir['holding'], stir['instrument_station'],
                          stir['bridged'], stir['query']), (['300rpm'], 'agent', 'bench', None, 'bench', True, False))
        self.assertTrue(stir['step'] and stir['request_id'].startswith(stir['agent_request_id'] + '.'))
        call = next(r for _, iid, ph, r in calls if ph == 'before' and r['command'] == 'call')
        self.assertEqual(call['arguments'], {'temperature_k': 343.15})
        write = next(r for _, iid, ph, r in calls if ph == 'before' and r['command'] == 'write')
        self.assertEqual((write['state_id'], write['value'], write['arguments']), ('display.backlight_on', False, {'on': False}))
        panel = next(r for _, iid, ph, r in calls if r['command'] == 'panel')
        self.assertEqual((panel['gesture'], panel['arguments']), ('press', {'key_id': 'timer_key'}) if 'key_id' in panel['arguments']
                         else ('press', panel['arguments']))
        refused = next(r for _, iid, ph, r in calls if ph == 'after' and r['capability'] == 'heating.set' and r['command'] == 'call')
        self.assertEqual((refused['response']['status'], refused['response']['code']), ('rejected', 'INVALID_ARGUMENT'))
        log = [r for r in self.w.robot.physical_log if r['verb'] == EX.INSTRUMENT_VERB]
        self.assertEqual(len(log), len(calls))
        self.assertEqual([r['phase'] for r in log[:2]], ['before', 'after'])

    def test_before_failure_is_not_sent(self):
        self.script(fail_instrument={'%s:door' % XPR: {1: EX.gesture_missed()}})
        def door():
            return self.lab.backend.evaluator_read(XPR, ['door.left.opening_m'])['observations']['door.left.opening_m']['value']
        r = self.cl('run', XPR, 'door', 'open', code='GESTURE_MISSED')
        self.assertIn('the robot did not manage to operate %s (door)' % XPR, r.err)
        self.assertIn('instrument changed: no', r.err)
        self.assertIn('physically: no lab time passed; nothing moved', r.err)
        self.assertEqual(door(), 0.0)
        e = self.lab.core.log.entries[-1]
        self.assertEqual((e['exit'], [c['op'] for c in e['backend_calls'] if c['op'] != 'read']), (3, []))
        rec = self.w.robot.physical_log[-1]
        self.assertEqual((rec['verb'], rec['phase'], rec['outcome']['ok'], rec['applied']), (EX.INSTRUMENT_VERB, 'before', False, []))
        self.cl('run', XPR, 'door', 'open')                                             # the second try reaches the runtime
        self.assertGreater(door(), 0.05)

    def test_failure_in_the_middle_of_a_class_verb(self):
        self.script(fail_instrument={'%s:stirring.set' % IKA: EX.gesture_missed('KNOB_SLIPPED')})
        r = self.cl('run', IKA, 'stir', '300rpm', code='KNOB_SLIPPED')
        self.assertIn('instrument changed: yes - done before the error:', r.err)
        sent = [c['capability'] for c in self.lab.core.log.entries[-1]['backend_calls'] if c['op'] == 'invoke']
        self.assertEqual(sent, ['stirring.set_speed'])                                  # the second native call was not sent
        st = self.lab.backend.evaluator_read(IKA)['observations']
        self.assertFalse(any(k.startswith('stirring.') and k.endswith('running') and (v or {}).get('value') for k, v in st.items()))
        self.cl('run', IKA, 'stir', '300rpm')

    def test_call_write_panel_refused(self):
        self.script(fail_instrument={ALICAT: EX.gesture_missed(), '%s:press' % IKA: EX.gesture_missed(),
                                     '%s:heating.set_temperature' % IKA: {2: EX.gesture_missed()}})
        def backlight():
            return self.lab.backend.evaluator_read(ALICAT, ['display.backlight_on'])['observations']['display.backlight_on']['value']
        on = backlight()
        self.cl('write', ALICAT, 'display.backlight_on', 'false' if on else 'true', code='GESTURE_MISSED')
        self.assertEqual(backlight(), on)
        self.cl('write', ALICAT, 'display.backlight_on', 'false' if on else 'true')
        self.assertEqual(backlight(), not on)
        r = self.cl('panel', IKA, 'press', 'timer_key', code='GESTURE_MISSED')
        self.assertIn('side effects: no lab time passed; nothing moved', r.err)
        self.cl('call', IKA, 'heating.set_temperature', '--temperature_k', '343.15')      # the 1st matching call is fine
        self.cl('run', IKA, 'set-temp', '50C', code='GESTURE_MISSED')                    # the 2nd (a class verb) fails

    def test_knock_while_operating_an_instrument(self):
        self.setup_bench()
        self.script(fail_instrument={IKA: EX.knock([BEAKER], how='topple')})
        sp = lambda: self.lab.backend.evaluator_read(IKA)['observations']                 # noqa: E731
        before = json.dumps(sp(), sort_keys=True, default=str)
        r = self.cl('call', IKA, 'heating.set_temperature', '--temperature_k', '343.15', code='KNOCKED')
        self.assertIn('%s was knocked over (it lies at bench_pad:P1' % BEAKER, r.err)
        self.assertEqual(json.dumps(sp(), sort_keys=True, default=str), before)          # the runtime got nothing
        ev = self.physical_events()
        self.assertEqual([(e['kind'], e['container'], e['toppled'], e['knocked'], e['physical']['verb'], e['physical']['instrument'])
                          for e in ev], [('spill', BEAKER, True, True, EX.INSTRUMENT_VERB, IKA)])

    def door(self, side='left'):
        k = 'door.%s.opening_m' % side
        return self.lab.backend.evaluator_read(XPR, [k])['observations'][k]['value']

    def test_instrument_call_records_where_the_hand_left_the_door(self):
        self.script(fail_instrument={'%s:door' % XPR: EX.effect({'instrument_call': {'capability': 'scene.set_door',
                                                                                     'arguments': {'side': 'left', 'opening_m': 0.062}}},
                                                                 code='GESTURE_FAILED', message='the left door stopped at 62 mm.')})
        r = self.cl('run', XPR, 'door', 'open', code='GESTURE_FAILED')
        self.assertIn('%s records where the hand left it (scene.set_door opening_m=0.062, side=left)' % XPR, r.err)
        self.assertEqual((self.door('left'), self.door('right')), (0.062, 0.0))        # not the commanded "open", not "closed"
        e = self.physical_events()[-1]
        self.assertEqual((e['kind'], e['instrument'], e['capability'], e['status'], e['physical']['code']),
                         ('instrument_call', XPR, 'scene.set_door', 'succeeded', 'GESTURE_FAILED'))
        r = self.cl('run', XPR, 'tare', code='UNSTABLE')                                 # the runtime's interlock sees the open door
        self.assertIn('door', r.err)
        self.assertNotIn('scene.set_door', json.dumps([c for e_ in self.lab.core.log.entries for c in e_['backend_calls']]))   # not the agent's

    def test_instrument_call_refused_changes_nothing(self):
        self.script(fail_instrument={'%s:door' % XPR: EX.effect({'instrument_call': {'capability': 'scene.set_door',
                                                                                     'arguments': {'side': 'left', 'opening_m': 0.5}}},
                                                                 code='GESTURE_FAILED')})
        r = self.cl('run', XPR, 'door', 'open', code='GESTURE_FAILED')
        self.assertIn('did not take scene.set_door', r.err)
        self.assertEqual(self.door('left'), 0.0)

    def test_instrument_call_from_a_robot_verb(self):
        """A failed robot verb whose arm moved a door (the operator's session: no agent caller in a robot verb's plan)."""
        self.script(fail_verb={'goto': {1: EX.effect({'instrument_call': {'instrument': XPR, 'capability': 'scene.set_door',
                                                                          'arguments': {'side': 'right', 'opening_m': 0.03}}},
                                                     code='NAV_TIMEOUT')}})
        self.cl('robot', 'goto', 'storage', code='NAV_TIMEOUT')
        self.assertEqual(self.door('right'), 0.03)

    def test_executor_crash(self):
        class Crash(EX.MockExecutor):
            def __init__(self, phase):
                super().__init__()
                self.phase = phase

            def instrument(self, world, iid, phase, request):
                if phase == self.phase:
                    raise RuntimeError('lost the simulator')
                return super().instrument(world, iid, phase, request)
        self.w.executor = Crash('before')
        r = self.cl('run', XPR, 'door', 'open', code='EXECUTOR_ERROR')
        self.assertIn('lost the simulator', r.err)
        self.w.executor = Crash('after')
        self.cl('run', XPR, 'door', 'open')
        rec = self.w.robot.physical_log[-1]
        self.assertEqual((rec['phase'], rec['outcome']['code']), ('after', 'EXECUTOR_ERROR'))

    def test_random_instrument_failures_leave_the_robot_scripts_alone(self):
        cmds = []
        for i, c in enumerate([c for c in SESSION if c[0] != 'run']):
            cmds.append(c)
            if i % 3 == 2:
                cmds.append(('call', IKA, 'heating.set_temperature', '--temperature_k', '343.15'))

        def outcomes(**kw):
            lab = make_lab(EX.MockExecutor(rate=0.3, seed=7, **kw))
            ex = [e for e, _, _ in run(lab, cmds)]
            log = lab.backend.world.robot.physical_log
            return ex, [(r['verb'], r['outcome']['code']) for r in log if r['verb'] != EX.INSTRUMENT_VERB], \
                [r['outcome']['code'] for r in log if r['verb'] == EX.INSTRUMENT_VERB and r['phase'] == 'before']
        a, b = outcomes(), outcomes(instrument_rate=0.5, instrument_seed=1)
        self.assertEqual(a[1], b[1])                                                     # the robot verbs' draws are the same
        robot = [i for i, c in enumerate(cmds) if c[0] == 'robot']
        self.assertEqual([a[0][i] for i in robot], [b[0][i] for i in robot])
        self.assertEqual(set(a[2]), {'OK'})
        self.assertIn('GESTURE_MISSED', b[2])
        self.assertEqual(sum(1 for x in b[2] if x != 'OK'), sum(1 for i, c in enumerate(cmds) if c[0] == 'call' and b[0][i] == 3))

if __name__ == '__main__':
    unittest.main()
