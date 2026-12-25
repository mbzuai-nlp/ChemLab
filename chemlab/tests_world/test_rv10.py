"""The IKA RV 10 digital V in the material world (chemlab/world/bridges_rv10.py) with the VACUUBRAND PC 3001 as its vacuum
source: mounting rules, the manual's order (evacuate a cold flask, then lower and turn it: no bump, condensate at the condenser's
efficiency), a one-step pump-down on a charge already at the bath temperature and a still flask in the hot bath (both bump),
a vapour colder than the coolant (nothing condenses), and the runtime readings the bridge keeps in step.

The rotavap glass (scripts/labware/rotavap_glass.py) may not be in the catalog yet: the test then adds the entries the builder
makes (in memory, no files) to the catalog it reads.

    cd chemlab/tests_world && python -m unittest test_rv10      (about 20 s)
"""
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import chemlab.inventory as INV                          # noqa: E402
from chemlab.glab import GenericLab, single               # noqa: E402
from chemlab.labbackend import load_config                 # noqa: E402
from chemlab.world import bridges_rv10 as B                # noqa: E402

IDS = ['ika_rv10_digital_v', 'vacuubrand_pc3001_vario_select']
RV, PUMP = IDS
RBF100 = 'labware.radleys_rr99054_rbf_100ml'


def _rotavap_glass_types():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), 'scripts', 'labware'))
    import rotavap_glass as RG
    out = {}
    for fn in RG.BUILDERS.values():
        a = fn()
        t = dict(a.labware)
        t.pop('interior', None)
        t['interior'] = {k: v for k, v in a.labware['interior'].items() if k != 'volume_table_m_ml'}
        t.update(name_en=a.name_en, name_zh=a.name_zh)
        out[a.asset_type_id] = t
    return out


_orig_catalog = INV._catalog


def _catalog_with_glass():
    c = _orig_catalog()
    types = c.setdefault('types', {})
    if not any(B.RECEIVER_FIT in (t.get('fits') or ()) for t in types.values()):
        for k, v in _rotavap_glass_types().items():
            types.setdefault(k, v)
    return c


def make_lab():
    cfg = single(IDS, load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = {}
    return GenericLab(tempfile.mkdtemp(prefix='chemlab_rv10_'), cfg, sandbox=False)


class RV10(unittest.TestCase):
    def setUp(self):
        INV._catalog = _catalog_with_glass
        self.lab = make_lab()
        self.w = self.lab.backend.world
        self.b = self.w.bridges[RV]
        self.cl('robot', 'goto', 'fume_hood')

    def tearDown(self):
        INV._catalog = _orig_catalog

    def cl(self, *a, ok=True):
        r = self.lab.chemlab(*a)
        if ok:
            self.assertEqual(r.exit_code, 0, (a, r.out, r.err))
        return r

    def flask(self, cid='f1', solvent='ethyl_acetate', ml=40.0, solute=('acetanilide', 0.002)):
        from chemlab.world import substances as S
        m = {solvent: ml * 1e-6 * S.density(solvent)}
        if solute:
            m[solute[0]] = solute[1]
        return self.w.new_container(cid, RBF100, self.w.parse_location('hood_pad:R1'), masses=m)

    def mount(self, cid='f1'):
        self.cl('run', RV, 'lift', 'up', '--wait')
        self.cl('robot', 'pick', cid)
        self.cl('robot', 'place', '%s:flask' % RV)

    def pump(self, mbar):
        self.cl('run', PUMP, 'setpoint', '%dmbar' % mbar)
        self.cl('run', PUMP, 'start')

    def spills(self):
        return [e for e in self.w.events if e['kind'] in ('spill', 'safety')]

    # ------------------------------------------------------------------
    def test_receiver_and_runtime_at_start(self):
        rec = self.w.containers.get(B.RECEIVER_ID)
        self.assertIsNotNone(rec)
        self.assertEqual(rec.location, {'instrument': RV, 'slot': 'receiver'})
        ev = self.b.ev('vacuum.pressure_pa', 'evaporation.remaining_mass_kg')
        self.assertAlmostEqual(ev['vacuum.pressure_pa'], B.P_ATM, delta=1.0)          # open glass: 1 atm, not the default 175 mbar
        rem = ev['evaporation.remaining_mass_kg']                                       # the default lab's ethanol charge is cleared
        self.assertTrue(rem is None or rem < 1e-6, rem)                                  # (ika_rv10 1.3.2 clear_charge: no charge = null)

    def test_runtime_charge_follows_the_flask(self):
        """ika_rv10 1.3.2: the bridge sets the runtime's charge with set_charge (at any time: the bath keeps heating)
        when a flask goes on, and clears it with clear_charge when it comes off."""
        f = self.flask()
        self.cl('run', RV, 'set-temp', '40C', '--heat')
        self.mount()
        ev = self.b.ev('evaporation.remaining_mass_kg', 'thermal.enabled')
        self.assertTrue(ev['thermal.enabled'])                                           # the heating was not stopped for the swap
        # the runtime takes the flask's liquid volume (2 g dissolved acetanilide included) as its one library solvent
        self.assertAlmostEqual(ev['evaporation.remaining_mass_kg'], f.mass('ethyl_acetate'), delta=0.06 * f.mass('ethyl_acetate'))
        self.cl('robot', 'pick', 'f1')
        self.cl('robot', 'place', 'hood_pad:R1')
        self.assertIsNone(self.b.ev('evaporation.remaining_mass_kg')['evaporation.remaining_mass_kg'])

    def test_mount_rules(self):
        self.flask()
        self.cl('run', RV, 'lift', 'down', '--wait')
        self.cl('robot', 'pick', 'f1')
        r = self.cl('robot', 'place', '%s:flask' % RV, ok=False)
        self.assertIn('LIFT_DOWN', r.out + r.err)
        self.cl('run', RV, 'lift', 'up', '--wait')
        self.cl('robot', 'place', '%s:flask' % RV)
        self.pump(240)
        self.cl('wait', '30s')
        r = self.cl('robot', 'pick', 'f1', ok=False)
        self.assertIn('VACUUM_HOLDS', r.out + r.err)
        self.cl('run', PUMP, 'vent')
        self.cl('wait', '30s')
        self.cl('robot', 'pick', 'f1')
        self.assertEqual(self.spills(), [])

    def test_manual_order_no_bump(self):
        f = self.flask()
        solvent0 = f.mass('ethyl_acetate')
        self.cl('run', RV, 'set-temp', '60C', '--heat')
        self.mount()
        self.pump(240)
        self.cl('wait', '1min')
        self.assertAlmostEqual(self.b.ev('vacuum.pressure_pa')['vacuum.pressure_pa'], 24000.0, delta=50.0)
        self.cl('run', RV, 'lift', 'down', '--wait')
        self.cl('run', RV, 'rotate', '150rpm')
        self.cl('wait', '12min')
        self.assertEqual(self.b.bumps, [])
        self.assertEqual(self.spills(), [])
        self.assertLess(f.mass('ethyl_acetate'), 1e-6)
        self.assertAlmostEqual(f.mass('acetanilide'), 0.002, delta=1e-6)
        rec = self.w.containers[B.RECEIVER_ID]
        self.assertAlmostEqual(rec.mass('ethyl_acetate') / solvent0, B.ETA_CONDENSER, delta=0.01)
        self.assertGreater(self.b.ev('recovery.condensate_mass_kg')['recovery.condensate_mass_kg'], 0.5 * solvent0)   # runtime estimate follows

    def test_one_step_pump_down_on_hot_charge_bumps(self):
        f = self.flask()
        self.cl('run', RV, 'set-temp', '60C', '--heat')
        self.cl('wait', '7min')                        # the bath reaches 60 C (3 L water, 1350 W)
        self.mount()
        self.cl('run', RV, 'lift', 'down', '--wait')
        self.cl('run', RV, 'rotate', '150rpm')
        self.cl('wait', '4min')                        # at 1 atm in the 60 C bath: the charge is at the bath temperature
        self.assertGreater(f.temperature_K, 330.0)
        acet0 = f.mass('acetanilide')
        self.pump(240)
        self.cl('wait', '30s')
        self.assertEqual(len(self.b.bumps), 1)
        self.assertGreater(self.b.bumps[0]['superheat_K'], B.BUMP_SUPERHEAT_K)
        self.assertTrue(any(e['kind'] == 'spill' and 'bump' in e.get('cause', '') for e in self.w.events))
        rec = self.w.containers[B.RECEIVER_ID]
        self.assertAlmostEqual(rec.mass('acetanilide'), B.BUMP_SHARE * acet0, delta=1e-7)      # product thrown into the distillate

    def test_stepwise_pump_down_no_bump(self):
        f = self.flask()
        self.cl('run', RV, 'set-temp', '60C', '--heat')
        self.cl('wait', '7min')
        self.mount()
        self.cl('run', RV, 'lift', 'down', '--wait')
        self.cl('run', RV, 'rotate', '150rpm')
        self.cl('wait', '4min')
        self.assertGreater(f.temperature_K, 330.0)
        for p in (600, 450, 350, 290, 240):
            self.pump(p)
            self.cl('wait', '1min')
        # below its bubble point the charge no longer evaporates at the gas-film rate of the whole rotating film
        # (36 g in a minute at 600 mbar, 3 K under the bubble point); it boils at the bath's heat input, ~8-10 g/min at 240 mbar
        self.cl('wait', '3min')
        self.assertEqual(self.b.bumps, [])
        self.assertLess(f.mass('ethyl_acetate'), 1e-6)                                 # it boiled dry, quietly

    def test_still_flask_in_hot_bath_bumps(self):
        self.flask()
        self.cl('run', RV, 'set-temp', '60C', '--heat')
        self.mount()
        self.pump(240)
        self.cl('wait', '1min')
        self.cl('run', RV, 'lift', 'down', '--wait')
        self.cl('wait', '12min')                       # no rotation: delayed boiling (manual p.17)
        self.assertTrue(self.b.bumps)
        self.assertIn('without rotation', self.b.bumps[0]['cause'])

    def test_vapour_below_coolant_does_not_condense(self):
        f = self.flask(solvent='acetone', solute=None)
        a0 = f.mass('acetone')
        self.cl('run', RV, 'set-temp', '60C', '--heat')
        self.mount()
        self.pump(240)                                 # acetone boils at ~19 C there, below the 20 C coolant
        self.cl('wait', '1min')
        self.cl('run', RV, 'lift', 'down', '--wait')
        self.cl('run', RV, 'rotate', '150rpm')
        self.cl('wait', '10min')
        rec = self.w.containers[B.RECEIVER_ID]
        self.assertLess(f.mass('acetone'), 0.05 * a0)
        self.assertLess(rec.mass('acetone'), 0.05 * a0)
        self.assertGreater(self.b.uncondensed_kg.get('acetone', 0.0), 0.9 * a0)

    def test_adapter_and_over_half_full(self):
        self.flask(ml=60.0)                            # 60 mL in a 100 mL flask: more than half (manual p.24)
        self.mount()
        self.assertTrue(any(n.get('adapter') for n in self.b.notes))                    # NS 24/29 through the expansion adapter
        self.assertTrue(any(e.get('rule') == 'rotavap_flask_over_half_full' for e in self.w.events))


if __name__ == '__main__':
    unittest.main()
