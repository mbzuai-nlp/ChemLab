"""The physical executor hook (world/executor.py) and the world snapshot (world/snapshot.py).

* no executor: the default; nothing is logged and a robot session is the same as with an always-ok MockExecutor (replies, the
  world's evaluator view, the robot's actions);
* injected failures: a pick slip, a misplace, a drop during a pour, a splash, a broken bottle, a drop while driving, a plugin verb
  (cylinder valve) that fails and is rolled back, an executor that crashes: exit 3 (refused, not an invalid command), the
  executor's message, the world as it physically is, the spill event where it should land, the attempt's lab time;
* snapshot / restore: the same lab back to a point, a fresh lab of the same task going on exactly as the original, and an rl
  Episode (shell form) resumed mid-gold with the same check result and score as the uninterrupted gold.

    cd chemlab/tests_world && python -m unittest test_executor      (about 2 min; needs the agent sandbox for the
                                                                                 episode test)
The sweeps over all L4/L5 golds (no executor and always-ok mock vs `python -m chemlab.labtasks run ID --gold`; snapshot after 25 /
50 / 75 % of the shell turns) are scripts: tests_world/executor_sweeps.py.
"""
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from chemlab.glab import GenericLab, single                 # noqa: E402
from chemlab.labbackend import load_config                   # noqa: E402
from chemlab.world import executor as EX                     # noqa: E402
from chemlab.world import gas as G                           # noqa: E402
from chemlab.world import layout as L                        # noqa: E402
from chemlab.world import snapshot as SNAP                   # noqa: E402
from chemlab.world.world import LabWorld                     # noqa: E402

IDS = ['mt_xpr204e', 'ika_plate_rctdigital', 'alicat_mc_1slpm_rev6']
WATER, BEAKER, VIAL = 'water_ultrapure_1l', 'beaker_100ml_1', 'vial_2ml_1'

# a robot session over most core verbs and three plugin verbs (valve, regulator)
SESSION = [
    ('robot', 'goto', 'storage'), ('robot', 'pick', BEAKER), ('robot', 'goto', 'bench'), ('robot', 'place', 'bench_pad:P1'),
    ('robot', 'goto', 'storage'), ('robot', 'pick', VIAL), ('robot', 'goto', 'bench'), ('robot', 'place', 'bench_pad:P3'),
    ('robot', 'uncap', VIAL),
    ('robot', 'pick', WATER), ('robot', 'place', 'bench_pad:P2'), ('robot', 'uncap', WATER), ('robot', 'pick', WATER),
    ('robot', 'pour', '--to', BEAKER, '--volume', '40mL'), ('robot', 'place', 'bench_pad:P2'), ('robot', 'recap', WATER),
    ('robot', 'swirl', BEAKER, '--time', '20s'), ('robot', 'pipette', '--from', BEAKER, '--to', VIAL, '--volume', '1mL'),
    ('robot', 'recap', VIAL), ('run', 'mt_xpr204e', 'door', 'open'), ('robot', 'pick', BEAKER), ('robot', 'place', 'mt_xpr204e:pan'),
    ('wait', '2min'), ('robot', 'pick', BEAKER), ('robot', 'place', 'ika_plate_rctdigital:plate'), ('wait', '1min'),
    ('robot', 'pick', BEAKER), ('robot', 'place', 'bench_pad:P1'), ('run', 'mt_xpr204e', 'door', 'close'),
    ('robot', 'goto', 'storage'), ('robot', 'valve', 'cyl_n2_1', 'open'), ('robot', 'regulator', 'cyl_n2_1', '2bar'),
    ('robot', 'valve', 'cyl_n2_1', 'close'), ('robot', 'goto', 'bench'),
]


def make_lab(executor=None):
    cfg = single(IDS, load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = {'seed': 3}
    lab = GenericLab(tempfile.mkdtemp(prefix='chemlab_executor_'), cfg, sandbox=False)
    if executor is not None:
        lab.backend.world.executor = executor
    return lab


def world_view(lab):
    w = lab.backend.world
    return json.dumps({'world': w.snapshot(), 'actions': w.robot.actions, 'places': sorted(w.places), 't': lab.backend.now(),
                       'gas': {c: G.network(w).cylinder(c).valve_open for c in ('cyl_n2_1',)}}, sort_keys=True, default=str)


def run(lab, cmds):
    return [(r.exit_code, r.out, r.err) for r in (lab.chemlab(*c) for c in cmds)]


def strip_ids(replies):
    """Replies without the request ids (r-0001 ...), which differ only when one lab ran more requests."""
    import re
    return [(e, re.sub(r'r-\d+', 'r-N', o), re.sub(r'r-\d+', 'r-N', x)) for e, o, x in replies]


class NoExecutor(unittest.TestCase):
    def test_default_is_none_and_nothing_logged(self):
        self.assertIsNone(LabWorld.executor)
        lab = make_lab()
        self.assertIsNone(lab.backend.world.executor)
        out = run(lab, SESSION)
        self.assertTrue(all(e == 0 for e, _, _ in out), [x for x in out if x[0]])
        self.assertEqual(lab.backend.world.robot.physical_log, [])

    def test_ok_mock_gives_the_same_session(self):
        a, b = make_lab(), make_lab(EX.MockExecutor())
        ra, rb = run(a, SESSION), run(b, SESSION)
        self.assertEqual(ra, rb)
        self.assertEqual(world_view(a), world_view(b))
        log = b.backend.world.robot.physical_log
        verbs = [r['verb'] for r in log if r['verb'] != EX.INSTRUMENT_VERB]       # the instrument hook logs there too
        self.assertEqual(len(verbs), len([c for c in SESSION if c[0] == 'robot']))
        self.assertEqual(len(log) - len(verbs), 2 * len([c for c in SESSION if c[0] == 'run']))     # 'before' and 'after'
        self.assertTrue(all(r['outcome']['ok'] for r in log))
        for v in ('goto', 'pick', 'place', 'uncap', 'recap', 'pour', 'swirl', 'pipette', 'valve', 'regulator'):
            self.assertIn(v, verbs)
        pour = next(r['plan'] for r in log if r['verb'] == 'pour')
        self.assertEqual((pour['source'], pour['target'], pour['station']), (WATER, BEAKER, 'bench'))
        self.assertAlmostEqual(pour['volume_m3'], 40e-6, delta=4e-6)
        self.assertAlmostEqual(pour['kg'], 0.04, delta=0.004)
        place = next(r['plan'] for r in log if r['verb'] == 'place' and r['plan']['to'].get('instrument'))
        self.assertEqual(place['to'], {'instrument': 'mt_xpr204e', 'slot': 'pan'})
        valve = next(r['plan'] for r in log if r['verb'] == 'valve')
        self.assertEqual((valve['cylinder'], valve['open'], valve['args']), ('cyl_n2_1', True, ['cyl_n2_1', 'open']))

    def test_validation_comes_first(self):
        mock = EX.MockExecutor(rate=1.0)                 # every executor call would fail
        lab = make_lab(mock)
        r = lab.chemlab('robot', 'pick', 'no_such_thing')
        self.assertIn('UNKNOWN_CONTAINER', r.err)
        r = lab.chemlab('robot', 'goto', 'moon')
        self.assertIn('UNKNOWN_STATION', r.err)
        r = lab.chemlab('robot', 'pick', BEAKER)          # at the bench; the beaker is in storage
        self.assertIn('NOT_AT_STATION', r.err)
        r = lab.chemlab('robot', 'valve', 'cyl_n2_1', 'open')
        self.assertIn('NOT_AT_STATION', r.err)
        self.assertEqual(mock.calls, [])


class Failures(unittest.TestCase):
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

    def fetch_beaker_and_open_water(self):
        for c in SESSION[:4]:
            self.cl(*c)
        self.cl('robot', 'pick', WATER)
        self.cl('robot', 'place', 'bench_pad:P2')
        self.cl('robot', 'uncap', WATER)
        self.cl('robot', 'pick', WATER)

    def test_pick_slip(self):
        self.mock.fail_verb = {'pick': {1: EX.slip()}}
        self.cl('robot', 'goto', 'storage')
        t0, where = self.lab.backend.now(), self.w.container(BEAKER).where()
        r = self.cl('robot', 'pick', BEAKER, code='PICK_SLIPPED')
        self.assertIn('the gripper slipped on %s' % BEAKER, r.err)
        self.assertIn('side effects: the attempt took 15 s of lab time; %s stays at %s' % (BEAKER, where), r.err)
        self.assertEqual(self.w.container(BEAKER).where(), where)
        self.assertIsNone(self.w.robot.holding)
        self.assertAlmostEqual(self.lab.backend.now() - t0, L.DURATION_S['pick'])
        self.assertEqual(self.w.robot.actions[-1]['verb'], EX.FAILED_VERB)
        self.assertEqual(self.lab.core.log.entries[-1]['exit'], 3)        # refused (exit 3), not a usage error (exit 2: invalid)
        self.cl('robot', 'pick', BEAKER)                                   # the second try works
        self.assertEqual(self.w.robot.holding, BEAKER)
        log = self.w.robot.physical_log
        self.assertEqual([(x['verb'], x['outcome']['ok']) for x in log[-2:]], [('pick', False), ('pick', True)])

    def test_misplace(self):
        self.mock.fail_verb = {'place': {1: EX.misplace()}}
        self.cl('robot', 'goto', 'storage')
        self.cl('robot', 'pick', BEAKER)
        self.cl('robot', 'goto', 'bench')
        r = self.cl('robot', 'place', 'bench_pad:P1', code='MISPLACED')
        self.assertIn('%s is at bench_pad:P2' % BEAKER, r.err)
        self.assertEqual(self.w.container(BEAKER).location, {'place': 'bench_pad', 'position': 'P2'})
        self.assertIsNone(self.w.robot.holding)
        self.assertEqual(self.w.events, [])                               # a misplace spills nothing

    def test_misplace_onto_a_taken_position_lands_on_a_free_one(self):
        self.mock.fail_verb = {'place': {2: EX.misplace(to={'place': 'bench_pad', 'position': 'P1'})}}
        for c in SESSION[:8]:                                              # beaker at P1, then the vial aimed at P3
            if c[:2] == ('robot', 'place') and c[2] == 'bench_pad:P3':
                self.cl(*c, code='MISPLACED')
            else:
                self.cl(*c)
        self.assertEqual(self.w.container(VIAL).location, {'place': 'bench_pad', 'position': 'P2'})

    def test_drop_during_pour(self):
        self.mock.fail_verb = {'pour': {1: EX.drop()}}
        self.fetch_beaker_and_open_water()
        water0 = self.w.container(WATER).mass('water')
        r = self.cl('robot', 'pour', '--to', BEAKER, '--volume', '40mL', code='DROPPED')
        self.assertIn('%s slipped out of the gripper during the pour' % WATER, r.err)
        bottle = self.w.container(WATER)
        self.assertEqual(bottle.location, {'place': 'floor_bench', 'position': 'F1'})
        self.assertEqual(self.w.station_of(bottle.location), 'bench')
        self.assertIsNone(self.w.robot.holding)
        self.assertEqual(bottle.masses, {})                               # open: all of it ran out
        self.assertEqual(self.w.container(BEAKER).masses, {})             # nothing arrived
        spills = [e for e in self.w.events if e['kind'] == 'spill']
        self.assertEqual(len(spills), 1)
        e = spills[0]
        self.assertEqual((e['container'], e['location'], e['verb']), (WATER, {'place': 'floor_bench', 'position': 'F1'}, 'pour'))
        self.assertAlmostEqual(e['spilled_kg']['water'], water0)
        self.assertEqual(e['physical']['code'], 'DROPPED')
        self.assertEqual(e['physical']['verb'], 'pour')
        self.assertIn('floor_bench', self.lab.chemlab('robot', 'look', 'floor_bench').out)
        self.cl('robot', 'pick', WATER)                                    # it can be picked up from the floor

    def test_splash_during_pour(self):
        self.mock.fail_verb = {'pour': {1: EX.spill(0.25)}}
        self.fetch_beaker_and_open_water()
        water0 = self.w.container(WATER).mass('water')
        self.cl('robot', 'pour', '--to', BEAKER, '--volume', '40mL', code='SPILLED')
        self.assertAlmostEqual(self.w.container(WATER).mass('water'), 0.75 * water0, delta=1e-5)    # (it evaporates meanwhile)
        self.assertEqual(self.w.robot.holding, WATER)                     # still in the gripper
        e = [e for e in self.w.events if e['kind'] == 'spill'][-1]
        self.assertEqual(e['location']['place'], 'floor_bench')
        self.assertAlmostEqual(e['spilled_kg']['water'], 0.25 * water0, delta=1e-9)
        self.cl('robot', 'pour', '--to', BEAKER, '--volume', '40mL')       # the next pour goes through
        self.assertGreater(self.w.container(BEAKER).mass('water'), 0.035)

    def test_broken_bottle_is_unusable(self):
        self.mock.fail_verb = {'place': {1: EX.broken()}}
        self.cl('robot', 'pick', WATER)
        r = self.cl('robot', 'place', 'bench_pad:P2', code='BROKEN_GLASS')
        self.assertIn('%s broke' % WATER, r.err)
        c = self.w.container(WATER)
        self.assertTrue(c.info.get('broken'))
        self.assertEqual(c.masses, {})                                    # a capped bottle that breaks loses its contents too
        self.assertEqual(c.location['place'], 'floor_bench')
        rules = [(e['kind'], e.get('rule')) for e in self.w.events]
        self.assertIn(('spill', None), rules)
        self.assertIn(('safety', 'container_broken'), rules)
        n = len(self.mock.calls)
        self.cl('robot', 'pick', WATER, code='BROKEN')
        self.assertEqual(len(self.mock.calls), n)                         # refused before the executor

    def test_drop_while_driving_capped(self):
        self.mock.fail_verb = {'goto': {2: EX.drop()}}
        self.cl('robot', 'goto', 'storage')
        self.cl('robot', 'pick', 'ethanol_2_5l')
        t0 = self.lab.backend.now()
        r = self.cl('robot', 'goto', 'bench', code='DROPPED')
        self.assertIn('the attempt took 12 s of lab time', r.err)
        self.assertAlmostEqual(self.lab.backend.now() - t0, L.travel_s('storage', 'bench'))
        c = self.w.container('ethanol_2_5l')
        self.assertEqual(c.location, {'place': 'floor_storage', 'position': 'F1'})
        self.assertEqual(self.w.robot.station, 'storage')                 # it did not get there
        self.assertGreater(c.mass('ethanol'), 1.9)                        # capped: nothing ran out
        e = [e for e in self.w.events if e['kind'] == 'spill'][-1]
        self.assertEqual((e['container'], e['spilled_kg'], e['location']['place']), ('ethanol_2_5l', {}, 'floor_storage'))

    def test_plugin_verb_failure_rolls_back(self):
        self.mock.fail_verb = {'valve': {1: EX.timeout('VALVE_STUCK')}}
        self.cl('robot', 'goto', 'storage')
        net = G.network(self.w)
        n_act, t0 = len(self.w.robot.actions), self.lab.backend.now()
        r = self.cl('robot', 'valve', 'cyl_n2_1', 'open', code='VALVE_STUCK')
        self.assertIn('nothing moved', r.err)
        self.assertFalse(G.network(self.w).cylinder('cyl_n2_1').valve_open)  # rolled back: still closed
        self.assertEqual([a['verb'] for a in self.w.robot.actions[n_act:]], [EX.FAILED_VERB])
        self.assertAlmostEqual(self.lab.backend.now() - t0, G.ROBOT_VALVE_S)
        self.cl('robot', 'valve', 'cyl_n2_1', 'open')
        self.assertTrue(G.network(self.w).cylinder('cyl_n2_1').valve_open)
        self.assertIsNot(net, None)

    def test_executor_crash_is_a_refusal_without_effect(self):
        class Crashing(EX.PhysicalExecutor):
            def execute(self, world, verb, args, kwargs, plan):
                raise RuntimeError('lost the simulator')

            def goto(self, world, station):
                return EX.Outcome.success(sim_s=4.0)
        self.w.executor = Crashing()
        self.cl('robot', 'goto', 'storage')
        self.assertEqual(self.w.robot.physical_sim_s, 4.0)
        where = self.w.container(BEAKER).where()
        r = self.cl('robot', 'pick', BEAKER, code='EXECUTOR_ERROR')
        self.assertIn('lost the simulator', r.err)
        self.assertEqual(self.w.container(BEAKER).where(), where)

    def test_random_failures_are_seeded(self):
        def outcomes(seed):
            lab = make_lab(EX.MockExecutor(rate=0.3, seed=seed))
            return [e for e, _, _ in run(lab, SESSION)], [(r['verb'], r['outcome']['code']) for r in
                                                          lab.backend.world.robot.physical_log]
        a, b = outcomes(7), outcomes(7)
        self.assertEqual(a, b)
        self.assertIn(3, a[0])


class Snapshot(unittest.TestCase):
    def test_rollback_same_lab(self):
        lab = make_lab()
        run(lab, SESSION[:14])
        before = world_view(lab)
        point = SNAP.backend_state(lab.backend)
        run(lab, SESSION[14:])
        self.assertNotEqual(world_view(lab), before)
        SNAP.backend_restore(lab.backend, point)
        self.assertEqual(world_view(lab), before)
        SNAP.backend_restore(lab.backend, point)                           # a snapshot is not used up
        self.assertEqual(world_view(lab), before)

    def test_fresh_lab_goes_on_the_same(self):
        for k in (5, 14, 22):
            a = make_lab()
            ra = run(a, SESSION[:k])
            snap = SNAP.world_snapshot(a)
            ra += run(a, SESSION[k:])
            b = make_lab()
            run(b, [('robot', 'goto', 'workup')])                           # b has a history of its own before the restore
            SNAP.world_restore(b, snap)
            rb = run(b, SESSION[k:])
            self.assertEqual(ra[k:], rb, k)
            self.assertEqual(world_view(a), world_view(b), k)
            self.assertEqual(len(a.core.log.entries), len(b.core.log.entries))

    def test_rollback_keeps_outside_references(self):
        lab = make_lab()
        run(lab, SESSION[:14])
        w = lab.backend.world
        beaker = w.containers[BEAKER]
        rec = []
        orig = w.robot.pick

        def pick(cid, _orig=orig):                # a recorder from outside the world, as labtasks/strict45.record installs one
            rec.append(cid)
            return _orig(cid)
        w.robot.pick = pick
        lab.outside = rec
        point = SNAP.backend_state(lab.backend)
        m0 = beaker.mass('water')
        run(lab, SESSION[14:])
        self.assertTrue(rec)
        SNAP.backend_restore(lab.backend, point)
        self.assertIs(lab.backend.world, w)
        self.assertIs(w.containers[BEAKER], beaker)                       # restored in place: the same objects
        self.assertAlmostEqual(beaker.mass('water'), m0)
        self.assertEqual(rec, [])
        lab.chemlab('robot', 'pick', BEAKER)
        self.assertIs(lab.outside, rec)
        self.assertEqual(rec, [BEAKER])

    def test_task_recorder_comes_along(self):
        from chemlab.labtasks import strict45 as K
        a, b = make_lab(), make_lab()
        for x in (a, b):
            K.record()(x)                          # the checker audit's recorder: wraps bridges and the robot, keeps lab.strict45
        run(a, SESSION[:12])
        snap = SNAP.world_snapshot(a)
        SNAP.world_restore(b, snap)
        run(a, SESSION[12:])
        run(b, SESSION[12:])
        self.assertTrue(a.strict45['transfers'] and a.strict45['env'])
        self.assertEqual(json.dumps(a.strict45, sort_keys=True, default=str), json.dumps(b.strict45, sort_keys=True, default=str))

    def test_snapshot_with_executor_keeps_the_target_executor(self):
        a = make_lab(EX.MockExecutor())
        run(a, SESSION[:6])
        snap = SNAP.world_snapshot(a)
        mock = EX.MockExecutor()
        b = make_lab(mock)
        SNAP.world_restore(b, snap)
        self.assertIs(b.backend.world.executor, mock)
        self.assertEqual(len(b.backend.world.robot.physical_log), 6)       # the log is state: it came along
        run(b, SESSION[6:8])
        self.assertEqual(len(mock.calls), 2)


class EpisodeResume(unittest.TestCase):
    TASK = 'l4_identify_solid_1'

    def test_resume_mid_gold(self):
        from chemlab.rl import experts as X
        from chemlab.rl.tasks import resolve
        sys.path.insert(0, HERE)
        from executor_sweeps import resume_compare
        try:
            from chemlab.sandbox import require
            require()
        except Exception as exc:                                            # noqa: BLE001
            raise unittest.SkipTest('no agent sandbox here: %s' % exc)
        task = resolve(self.TASK)
        n = len(X.split_gold(task['gold']))
        row = resume_compare(task, [n // 2], tempfile.mkdtemp(prefix='chemlab_resume_'))
        self.assertTrue(row['ok'], json.dumps(row, indent=1, default=str)[:3000])


if __name__ == '__main__':
    unittest.main()
