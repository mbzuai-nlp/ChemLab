"""Hoods, cabinets, tube / rack handling, the washer and the autoclave (chemlab/world/bridges_handling.py):
the fume hood's protection follows its real airflow and sash, the biosafety cabinet's workspace rules, the decapper's cap cycles on
world tubes (and a cap swap in Hold Cap mode), the DP5 rack with its barcode registry moved by the PreciseFlex arm, the washer's
residue model per programme, and the autoclave's liquids cycle against the solids cycle.

    cd chemlab/tests_world && python -m unittest test_bridge_handling      (about 1 min)
"""
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from chemlab.glab import GenericLab, single               # noqa: E402
from chemlab.labbackend import load_config                 # noqa: E402

HOOD, BSC, IXC, DP5, PF, PLW, AC = ('esco_efa5uduvw', 'esco_ac24s8', 'azenta_intellixcap_s1_46_0001', 'ziath_dp5_mirage_2023',
                                    'brooks_preciseflex_400', 'miele_plw6111', 'tuttnauer_3870elvd')
TUBE = 'labware.azenta_tube_7p6ml_66_9302'
B100, B250 = 'labware.duran_gl45_100ml_clear', 'labware.duran_gl45_250ml_clear'
NEST = {'z_m': 0.05, 'shoulder_rad': 0.5, 'elbow_rad': -0.8, 'wrist_rad': 0.3}
READER = {'z_m': 0.06, 'shoulder_rad': -0.6, 'elbow_rad': 0.9, 'wrist_rad': 0.0}
HOME = {'z_m': 0.2, 'shoulder_rad': 0.0, 'elbow_rad': 0.0, 'wrist_rad': 0.0}


def make_lab(ids, arm=False):
    cfg = single(ids, load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = {'seed': 1}
    if arm:
        for e in cfg['instruments']:
            if e['id'] == PF:
                e['arm'] = {'home': HOME, 'containers': {'rack_1': {'pose': NEST, 'port': 'deck_nest', 'payload_kg': 0.2}},
                            'ports': {'dp5_reader': {'pose': READER}, 'deck_nest': {'pose': NEST}}, 'tolerance_m': 0.005,
                            'world': {'rack': 'rack_1', 'reader_port': 'dp5_reader'}}
                e['locations'] = {'home': {'joints': HOME}, 'rack_1': {'container_id': 'rack_1', 'constraint_id': 'grip_rack_1', 'joints': NEST},
                                  'deck_nest': {'receiver_port_id': 'deck_nest', 'joints': NEST},
                                  'dp5_reader': {'receiver_port_id': 'dp5_reader', 'joints': READER}}
    return GenericLab(tempfile.mkdtemp(prefix='chemlab_handling_'), cfg, sandbox=False)


class Base(unittest.TestCase):
    IDS = ()
    ARM = False

    def setUp(self):
        self.lab = make_lab(list(self.IDS), self.ARM)
        self.w = self.lab.backend.world

    def cl(self, *a, ok=True):
        r = self.lab.chemlab(*a)
        if ok is True:
            self.assertEqual(r.exit_code, 0, (a, r.out, r.err))
        elif ok is False:
            self.assertNotEqual(r.exit_code, 0, (a, r.out, r.err))
        return r

    def add(self, cid, type_id, where, masses, cap=None):
        return self.w.new_container(cid, type_id, self.w.parse_location(where), masses=masses, cap=cap)

    def put(self, cid, where, ok=True):
        self.cl('robot', 'pick', cid)
        r = self.cl('robot', 'place', where, ok=ok)
        if r.exit_code:
            self.cl('robot', 'place', where.split(':')[0] if where.startswith(('workup_pad', 'hood_pad')) else 'workup_pad')
        return r

    def events(self, *kinds):
        return [e for e in self.w.events if e['kind'] in kinds]


class Hood(Base):
    IDS = (HOOD,)

    def test_protection_follows_airflow_and_sash(self):
        b = self.w.bridges[HOOD]
        self.assertTrue(b.protects()[0])                      # default lab: fan on, sash closed, about 0.7 m/s
        self.add('acid', B100, 'hood_pad:P1', {'water': 0.045, 'hydrochloric_acid': 0.005}, cap='on')
        self.cl('robot', 'goto', 'fume_hood')
        self.cl('run', HOOD, 'fan', 'off')
        self.cl('wait', '30s')
        ok, why, st = b.protects()
        self.assertFalse(ok)
        self.assertEqual(why, 'low_face_velocity')
        self.cl('robot', 'uncap', 'acid')
        self.cl('wait', '5s')
        ev = [e for e in self.events('safety') if e['rule'] == 'open_corrosive_or_toxic_in_hood_not_protecting']
        self.assertGreaterEqual(len(ev), 1)                            # the bridge's event (and the robot's, once the core rule asks the hood)
        self.assertEqual({e['cause'] for e in ev}, {'low_face_velocity'})
        n1 = len(ev)
        self.cl('run', HOOD, 'fan', 'on')
        self.cl('run', HOOD, 'sash', 'safe')
        self.cl('wait', '20s')
        self.assertTrue(b.protects()[0])
        self.cl('run', HOOD, 'sash', 'open', '--hold')
        self.cl('wait', '10s')
        self.assertFalse(b.protects()[0])
        self.assertGreater(len([e for e in self.events('safety') if e['rule'] == 'open_corrosive_or_toxic_in_hood_not_protecting']), n1)

    def test_closed_container_or_harmless_contents_no_event(self):
        self.add('salt', B100, 'hood_pad:P1', {'water': 0.05, 'sodium_chloride': 0.001}, cap='off')
        self.cl('run', HOOD, 'fan', 'off')
        self.cl('wait', '60s')
        self.assertEqual(self.events('safety'), [])


class Cabinet(Base):
    IDS = (BSC,)

    def test_workspace_rules(self):
        self.add('buf', B100, 'workup_pad:P1', {'water': 0.05, 'sodium_chloride': 0.0004}, cap='on')
        self.add('meoh', B100, 'workup_pad:P2', {'methanol': 0.03}, cap='on')
        self.cl('robot', 'goto', 'workup')
        r = self.put('buf', BSC + ':tray:1', ok=False)                 # sash closed
        self.assertIn('SASH_CLOSED', r.out + r.err)
        self.cl('run', BSC, 'sash', 'safe')
        self.put('buf', BSC + ':tray:1')
        self.cl('robot', 'uncap', 'buf')                               # blower off: not ready
        self.cl('wait', '5s')
        rules = [e['rule'] for e in self.events('safety')]
        self.assertEqual(rules, ['biosafety_cabinet_not_ready'])
        self.assertEqual(self.w.bridges[BSC].items['buf'][0], 'open_vessel')
        self.cl('run', BSC, 'fan', 'on')
        self.cl('wait', '200s')
        self.put('meoh', BSC + ':tray:2')
        self.cl('robot', 'uncap', 'meoh')
        self.cl('wait', '5s')
        rules = [e['rule'] for e in self.events('safety')]
        self.assertIn('volatile_or_corrosive_chemical_in_biosafety_cabinet', rules)
        self.assertEqual(rules.count('biosafety_cabinet_not_ready'), 1)  # warmed up, sash safe: the second uncap is fine


class TubesAndRack(Base):
    IDS = (IXC, DP5, PF)
    ARM = True

    def _rack(self, swap=True):
        d = self.w.bridges[DP5]
        for k, well in enumerate(('A1', 'A2', 'A3')):
            self.add('tube_%d' % (k + 1), TUBE, '%s:%s' % (DP5, well), {'water': 0.005, 'sodium_chloride': 1e-4 * (k + 1)}, cap='on')
            d.set_barcode('tube_%d' % (k + 1), 'FX%04d' % (k + 1))
        man = {'A1': 'FX0002', 'A2': 'FX0001', 'A3': 'FX0003'} if swap else {'A1': 'FX0001', 'A2': 'FX0002', 'A3': 'FX0003'}
        d.install_rack('RK1', at='nest:deck_nest', manifest=man)
        b = self.lab.backend
        b.evaluator_invoke(DP5, 'power.set', {'enabled': True}, 't-pow')
        b.evaluator_invoke(DP5, 'configuration.set', {'rack_format': 24, 'identity_matching': True, 'export_format': 'json'}, 't-cfg')
        d.sync()
        return d

    def test_arm_moves_rack_and_reader_catches_swap(self):
        d = self._rack()
        r = self.cl('run', DP5, 'start', ok=False)                    # the rack is on the arm's nest, not on the reader
        self.cl('run', PF, 'power', 'on')
        self.cl('run', PF, 'pick', 'rack_1')
        self.assertEqual(d.rack['at'], 'arm')
        self.cl('robot', 'goto', 'workup')
        r = self.cl('robot', 'pick', 'tube_1', ok=False)
        self.assertIn('RACK_MOVING', r.out + r.err)
        self.cl('run', PF, 'place', 'dp5_reader')
        self.assertEqual(d.rack['at'], 'reader')
        self.cl('run', DP5, 'start')
        self.cl('wait', '5s')
        self.cl('run', DP5, 'result')
        data = self.lab.backend.evaluator_read(DP5, ['results.data'])['observations']['results.data']['value']
        self.assertEqual(data['mismatch_wells'], ['A1', 'A2'])
        # swap the tubes back: the old result stays until the next scan, which then matches
        self.put('tube_1', 'workup_pad:P1')
        data = self.lab.backend.evaluator_read(DP5, ['results.data'])['observations']['results.data']['value']
        self.assertEqual(data['mismatch_wells'], ['A1', 'A2'])
        self.put('tube_2', DP5 + ':A1')
        self.put('tube_1', DP5 + ':A2')
        self.cl('run', DP5, 'start')
        self.cl('wait', '5s')
        data = self.lab.backend.evaluator_read(DP5, ['results.data'])['observations']['results.data']['value']
        self.assertEqual(data['mismatch_wells'], [])
        self.assertEqual(len(d.scans), 2)

    def test_decapper_hold_cap_and_swap(self):
        self._rack(swap=False)
        x = self.w.bridges[IXC]
        self.add('vial', 'labware.agilent_vial_2ml_screw', 'workup_pad:P1', {}, cap='off')
        self.cl('robot', 'goto', 'workup')
        # the tube pushed up on the disc triggers the motor.  Not set for this tube yet: nothing happens
        r = self.put('tube_3', IXC + ':tube')
        self.assertIn('no cycle starts', r.out)
        self.assertEqual(x.cycles, [])
        self.cl('run', IXC, 'configure', 'tube=azenta_7p6ml', 'operation=hold_cap')
        self.cl('run', IXC, 'start')                       # the old way is still accepted
        self.cl('wait', '10s')
        t3 = self.w.containers['tube_3']
        self.assertEqual(t3.cap, 'off')
        self.assertEqual(x.held_cap, 'cap:tube_3')
        self.cl('robot', 'pipette', '--from', 'tube_3', '--to', 'vial', '--volume', '1mL')
        self.put('tube_3', 'workup_pad:P3')
        r = self.put('tube_3', IXC + ':tube')              # the open tube pushed up again: recap with the held cap
        self.assertIn('a recap cycle starts', r.out)
        self.cl('robot', 'pick', 'tube_3', ok=False)       # the jaws are on the cap
        self.cl('wait', '10s')
        self.assertEqual(t3.cap, 'on')
        self.assertIsNone(x.held_cap)
        self.assertEqual([(k['direction'], k['status']) for k in x.cycles], [('decap', 'succeeded'), ('recap', 'succeeded')])
        # decap tube_3 again (hold): set down and pushed up again; then tube_2 (opened by hand) pushed up: it gets tube_3's cap
        self.put('tube_3', 'workup_pad:P3')
        r = self.put('tube_3', IXC + ':tube')
        self.assertIn('a decap cycle starts', r.out)
        self.cl('wait', '10s')
        self.assertEqual(x.held_cap, 'cap:tube_3')
        self.put('tube_3', DP5 + ':A3')
        self.put('tube_2', 'workup_pad:P3')
        self.cl('robot', 'uncap', 'tube_2')
        self.put('tube_2', IXC + ':tube')
        self.cl('wait', '10s')
        t2 = self.w.containers['tube_2']
        self.assertEqual((t2.cap, t2.info.get('cap_id')), ('on', 'cap:tube_3'))
        self.assertEqual([e['rule'] for e in self.events('quality')], ['tube_recapped_with_another_tubes_cap'])
        # a decap cycle on an open tube fails (nothing to grip)
        t1 = self.w.containers['tube_1']
        self.put('tube_2', DP5 + ':A2')
        self.cl('run', IXC, 'configure', 'operation=decap_only')
        self.put('tube_1', 'workup_pad:P3')
        self.cl('robot', 'uncap', 'tube_1')
        self.put('tube_1', IXC + ':tube')
        self.cl('wait', '10s')
        self.assertEqual(x.cycles[-1]['status'], 'failed')
        self.assertEqual(t1.cap, 'off')
        # switched off: the disc does nothing
        self.lab.backend.evaluator_invoke(IXC, 'power.set', {'enabled': False}, 't-off')
        self.put('tube_1', 'workup_pad:P3')
        n = len(x.cycles)
        r = self.put('tube_1', IXC + ':tube')
        self.assertIn('no cycle starts', r.out)
        self.cl('wait', '10s')
        self.assertEqual(len(x.cycles), n)


class Washer(Base):
    IDS = (PLW,)

    def test_refusals(self):
        self.add('wet', 'labutopia.beaker_100ml', 'workup_pad:P1', {'water': 0.02})
        self.add('hex', 'labutopia.erlenmeyer_100ml', 'workup_pad:P2', {'hexane': 3e-4})
        self.add('acid', 'labutopia.beaker_100ml', 'workup_pad:P3', {'hydrochloric_acid': 2e-4, 'water': 2e-4})
        self.add('capped', B100, 'workup_pad:P4', {'calcium_carbonate': 2e-5}, cap='on')
        self.add('ok', 'labutopia.beaker_100ml', 'workup_pad:P5', {'benzoic_acid': 2e-5})
        self.cl('robot', 'goto', 'workup')
        r = self.put('ok', PLW + ':upper:1', ok=False)
        self.assertIn('DOOR_CLOSED', r.out + r.err)
        self.cl('run', PLW, 'open')
        for cid, slot, code in (('wet', 'upper:1', 'NOT_EMPTY'), ('hex', 'lower:1', 'SOLVENT_RESIDUE'), ('acid', 'upper:1', 'ACID_RESIDUE'),
                                ('capped', 'lower:1', 'CAPPED'), ('ok', 'lower:1', 'WRONG_CARRIER')):
            r = self.put(cid, PLW + ':' + slot, ok=False)
            self.assertIn(code, r.out + r.err, cid)
        self.put('ok', PLW + ':upper:1')

    def _run(self, programme):
        self.add('f_oil', 'labutopia.erlenmeyer_100ml', 'workup_pad:P1', {'hexadecane': 3e-5})
        self.add('b_ca', 'labutopia.beaker_100ml', 'workup_pad:P2', {'calcium_carbonate': 5e-5})
        self.add('b_ba', 'labutopia.beaker_100ml', 'workup_pad:P3', {'benzoic_acid': 2e-5})
        self.cl('robot', 'goto', 'workup')
        self.cl('run', PLW, 'open')
        self.put('f_oil', PLW + ':lower:1')
        self.put('b_ca', PLW + ':upper:1')
        self.put('b_ba', PLW + ':upper:2')
        self.cl('run', PLW, 'close')
        self.cl('run', PLW, 'program', programme)
        self.cl('run', PLW, 'start')
        self.cl('wait', '80min')
        self.assertEqual(self.w.bridges[PLW].runs[-1]['status'], 'end')
        return {cid: dict(self.w.containers[cid].masses) for cid in ('f_oil', 'b_ca', 'b_ba')}

    def test_universal_leaves_oil_and_half_the_scale(self):
        m = self._run('universal')
        self.assertAlmostEqual(m['f_oil'].get('hexadecane', 0.0), 3e-5, delta=1e-7)    # not suitable for oils (manual p.32-33)
        self.assertAlmostEqual(m['b_ca'].get('calcium_carbonate', 0.0), 2.5e-5, delta=1e-7)   # "certain inorganic residues": half
        self.assertLess(m['b_ba'].get('benzoic_acid', 0.0), 1e-12)                       # water-soluble at 75 C: gone
        self.assertNotIn('water', m['b_ba'])                                              # dried

    def test_oil_programme_cleans_oil(self):
        m = self._run('oil')
        self.assertLess(m['f_oil'].get('hexadecane', 0.0), 1e-12)
        self.assertAlmostEqual(m['b_ca'].get('calcium_carbonate', 0.0), 5e-5, delta=1e-7)


class Autoclave(Base):
    IDS = (AC,)

    def _cycle(self, programme, cap='off'):
        self.add('buf', B250, 'workup_pad:P1', {'water': 0.150, 'sodium_chloride': 0.0015}, cap=cap)
        self.cl('robot', 'goto', 'workup')
        self.cl('run', AC, 'open')
        self.cl('wait', '5s')
        self.put('buf', AC + ':basket:1')
        m0 = self.w.containers['buf'].contents_kg()
        self.cl('run', AC, 'close')
        self.cl('wait', '5s')
        self.cl('run', AC, 'program', programme)
        self.cl('run', AC, 'start')
        self.cl('wait', '110min')
        return m0, self.w.containers['buf'].contents_kg()

    def test_refusals(self):
        self.add('full', B250, 'workup_pad:P1', {'water': 0.200}, cap='off')
        self.add('tube', 'labware.falcon_tube_50ml', 'workup_pad:P2', {'water': 0.02}, cap='off')
        self.cl('robot', 'goto', 'workup')
        r = self.put('full', AC + ':basket:1', ok=False)
        self.assertIn('LID_CLOSED', r.out + r.err)
        self.cl('run', AC, 'open')
        self.cl('wait', '5s')
        r = self.put('full', AC + ':basket:1', ok=False)
        self.assertIn('OVERFILLED', r.out + r.err)
        r = self.put('tube', AC + ':basket:1', ok=False)
        self.assertIn('NOT_HEAT_PROOF_GLASS', r.out + r.err)

    def test_liquids_cycle_small_loss(self):
        m0, m1 = self._cycle('liquids_121')
        loss = (m0 - m1) / m0
        self.assertGreater(loss, 0.005)
        self.assertLess(loss, 0.05)                                  # a few % (vendor: up to 5 % on the liquids cycle)
        self.assertEqual(self.events('spill', 'safety'), [])

    def test_solids_cycle_boils_over(self):
        m0, m1 = self._cycle('solids_121')
        self.assertTrue(any(e['kind'] == 'spill' and 'boil-over' in e.get('cause', '') for e in self.w.events))
        self.assertGreater((m0 - m1) / m0, 0.04)


if __name__ == '__main__':
    unittest.main()
