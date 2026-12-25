"""The particle and fibre making bridges (world/bridges_form.py) - NanoAssemblr Ignite (cartridge, C / R
syringes, sample and waste tubes; PLGA nanoparticle size from Roces et al. 2020), BUCHI Mini Spray Dryer S-300 (feed, product
classes, product only when cool), BUCHI Encapsulator B-390 (alginate beads gelled by the bath's calcium), Glatt Mini-Glatt (growth
from the runtime's d30, the calibration against Pharmaceutics 15 (2023) 884), Thermo Process 11 (blend record, strand), Linari RT
Advanced (fibre mat on the drum), and what `robot look` shows for each.

    cd chemlab/tests_world && python -m unittest test_bridge_form
"""
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chemlab.glab import GenericLab, single                         # noqa: E402
from chemlab.labbackend import load_config                          # noqa: E402
from chemlab.world import bridges_form as BF                        # noqa: E402
from chemlab.world import powder as W                               # noqa: E402

IGN = BF.IGNITE
VIAL20 = 'labware.agilent_hs_vial_20ml'
BOTTLE250 = 'labware.duran_gl45_250ml_clear'
JAR250 = 'labware.nalgene_wm_hdpe_250ml'
BEAKER100 = 'labutopia.beaker_100ml'


def make_lab(iids, world=None):
    cfg = single(list(iids), load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = dict({'seed': 1}, **(world or {}))
    return GenericLab(tempfile.mkdtemp(prefix='chemlab_a3form_'), cfg, sandbox=False)


class Base(unittest.TestCase):
    IIDS = ()

    def setUp(self):
        self.lab = make_lab(self.IIDS)
        self.w = self.lab.backend.world

    def tearDown(self):
        self.lab.stop()

    def cl(self, *a, ok=True):
        r = self.lab.chemlab(*a)
        if ok is not None:
            self.assertEqual(r.exit_code == 0, ok, (a, r.out, r.err))
        return r

    def new(self, cid, type_id, where, masses=None, cap='off'):
        return self.w.new_container(cid, type_id, self.w.parse_location(where), masses=masses or {}, cap=cap)

    def move(self, cid, to):
        self.cl('robot', 'pick', cid)
        return self.cl('robot', 'place', to)


class NanoparticleModel(unittest.TestCase):
    def test_table_points_and_trends(self):
        z, pdi, notes = BF.plga_z_average('plga_75_25', 3.0, 10.0)
        self.assertAlmostEqual(z * 1e9, 141.0, places=6)
        self.assertEqual(notes, [])
        self.assertGreater(BF.plga_z_average('plga_85_15', 1.0, 10.0)[0], BF.plga_z_average('plga_85_15', 5.0, 10.0)[0])
        self.assertGreater(BF.plga_z_average('plga_85_15', 3.0, 10.0)[0], BF.plga_z_average('plga_50_50', 3.0, 10.0)[0])
        z2, _, notes2 = BF.plga_z_average('plga_50_50', 8.0, 20.0)                  # outside the cited grid: clamped and said so
        self.assertAlmostEqual(z2 * 1e9, 95.0, places=6)
        self.assertEqual(len(notes2), 2)

    def test_psd_reproduces_the_z_average(self):
        p = BF.nanoparticle_psd(150e-9, 0.15)
        q = 4 * math.pi * BF.N_WATER * math.sin(math.radians(BF.DLS_ANGLE_DEG) / 2) / BF.DLS_LAMBDA_M
        self.assertAlmostEqual(BF._rgd_z(p, q) * 1e9, 150.0, delta=0.5)
        self.assertLess(W.d50(p), 150e-9)                        # the mass median lies below the intensity-weighted z-average


class Ignite(Base):
    IIDS = (IGN, 'mt_xpr204e')

    def load(self, frr_c_ml=6.0, r_ml=2.0, grade='plga_50_50'):
        self.new('plga_soln', VIAL20, 'prep_pad:P1', {'acetonitrile': 10e-6 * 786.0, grade: 10e-6 * 10.0})
        self.new('water_vial', VIAL20, 'prep_pad:P2', {'water': 15e-3})
        self.cl('robot', 'goto', 'prep')
        self.cl('call', IGN, 'block.set', '--opened', 'false')         # manual p.90: the cartridge goes in with the block down
        self.move('nxgen_cartridge_1', IGN + ':cartridge')
        self.cl('call', IGN, 'block.set', '--opened', 'true')          # p.91 step 4 / p.94 step 3: then up, for the syringes
        self.move('syringe_10ml_1', 'prep_pad:P3')
        self.cl('robot', 'pipette', '--from', 'water_vial', '--to', 'syringe_10ml_1', '--volume', '%gmL' % frr_c_ml)
        self.move('syringe_10ml_1', IGN + ':syringe_C')
        self.move('syringe_3ml_1', 'prep_pad:P4')
        self.cl('robot', 'pipette', '--from', 'plga_soln', '--to', 'syringe_3ml_1', '--volume', '%gmL' % r_ml)
        self.move('syringe_3ml_1', IGN + ':syringe_R')
        for tube, pad, slot in (('tube_15ml_1', 'P5', 'sample_tube'), ('tube_15ml_2', 'P6', 'waste_tube')):
            self.cl('robot', 'goto', 'storage')
            self.cl('robot', 'pick', tube)
            self.cl('robot', 'goto', 'prep')
            self.cl('robot', 'place', 'prep_pad:' + pad)
            self.cl('robot', 'uncap', tube)
            self.move(tube, '%s:%s' % (IGN, slot))

    def run_(self, flow_ml_min=12.0, frr=3.0, vol_ml=4.0):
        for a in (('block.set', '--opened', 'false'), ('lid.set', '--opened', 'false'), ('power.set', '--enabled', 'true')):
            self.cl('call', IGN, *a)
        self.cl('call', IGN, 'method.configure', '--flow_m3_s', repr(flow_ml_min * 1e-6 / 60), '--flow_ratio_c_r', repr(frr), '--volume_m3',
                repr(vol_ml * 1e-6), '--dilution_ratio', '0', '--start_waste_equiv_m3', '2e-7', '--end_waste_equiv_m3', '5e-8')
        self.cl('call', IGN, 'acquisition.start')
        self.cl('wait', '120')

    def test_run_moves_the_liquids_and_makes_cited_nanoparticles(self):
        self.load()
        r0 = sum(self.w.containers['syringe_3ml_1'].masses.values())
        self.run_()
        tube = self.w.containers['tube_15ml_1']
        z, pdi, _ = BF.plga_z_average('plga_50_50', 3.0, 12.0)
        self.assertGreater(tube.mass('plga_50_50'), 8e-6)
        p = W.get(tube, 'plga_50_50')
        self.assertAlmostEqual(W.d50(p), W.d50(BF.nanoparticle_psd(z, pdi)), delta=2e-9)
        self.assertLess(W.d90(p), 1e-6)
        b = self.w.bridges[IGN]
        self.assertEqual(b.runs[-1]['sample_tube'], 'tube_15ml_1')
        self.assertAlmostEqual(b.runs[-1]['conditions']['frr'], 3.0, places=3)
        # mass balance of the solvent phase: what left the R syringe is in the tubes and the cartridge
        r1 = sum(self.w.containers['syringe_3ml_1'].masses.values())
        got = sum(self.w.containers[k].mass('acetonitrile') + self.w.containers[k].mass('plga_50_50')
                  for k in ('tube_15ml_1', 'tube_15ml_2', 'nxgen_cartridge_1'))
        self.assertAlmostEqual(r0 - r1, got, delta=r0 * 0.05)   # (less what evaporated from the open tubes)

    def test_refusals(self):
        self.cl('call', IGN, 'block.set', '--opened', 'false')
        self.cl('call', IGN, 'lid.set', '--opened', 'false')
        self.cl('robot', 'goto', 'prep')
        self.cl('robot', 'pick', 'nxgen_cartridge_1')
        r = self.cl('robot', 'place', IGN + ':cartridge', ok=False)
        self.assertIn('LID_CLOSED', r.out + r.err)
        self.cl('call', IGN, 'lid.set', '--opened', 'true')
        self.cl('call', IGN, 'block.set', '--opened', 'true')
        r = self.cl('robot', 'place', IGN + ':cartridge', ok=False)    # the cartridge goes in with the block down (p.90)
        self.assertIn('BLOCK_UP', r.out + r.err)
        self.cl('robot', 'place', 'prep_pad:P1')
        self.new('tol', VIAL20, 'prep_pad:P2', {'toluene': 5e-3})
        self.move('syringe_3ml_2', 'prep_pad:P3')
        self.cl('robot', 'pipette', '--from', 'tol', '--to', 'syringe_3ml_2', '--volume', '2mL')
        self.cl('robot', 'pick', 'syringe_3ml_2')
        r = self.cl('robot', 'place', IGN + ':syringe_R', ok=False)
        self.assertIn('INCOMPATIBLE_SOLVENT', r.out + r.err)
        self.cl('call', IGN, 'block.set', '--opened', 'false')
        r = self.cl('robot', 'place', IGN + ':syringe_R', ok=False)    # syringes still need the block up (p.94)
        self.assertIn('BLOCK_DOWN', r.out + r.err)

    def test_loading_order_of_the_manual(self):
        """Cartridge with the block down, syringes with the block up, and out again in the order of p.104."""
        self.load()
        b = self.w.bridges[IGN]
        self.assertTrue(b.rt.block)
        self.assertEqual(b.rt.cartridge.get('cartridge_id'), 'nxgen_cartridge_1')
        self.assertEqual([s is not None for s in b.rt.syringes], [False, True, True])     # the previous user's L syringe is out too
        r = self.cl('robot', 'pick', 'nxgen_cartridge_1', ok=False)                      # block up: the cartridge stays
        self.assertIn('BLOCK_UP', r.out + r.err)
        self.cl('robot', 'pick', 'syringe_3ml_1')
        self.cl('robot', 'place', 'prep_pad:P4')
        self.cl('call', IGN, 'block.set', '--opened', 'false')
        r = self.cl('robot', 'pick', 'syringe_10ml_1', ok=False)                         # block down: the syringes stay
        self.assertIn('BLOCK_DOWN', r.out + r.err)
        self.cl('call', IGN, 'block.set', '--opened', 'true')
        self.cl('robot', 'pick', 'syringe_10ml_1')
        self.cl('robot', 'place', 'prep_pad:P3')
        self.cl('call', IGN, 'block.set', '--opened', 'false')                           # p.104 step 5
        self.cl('robot', 'pick', 'nxgen_cartridge_1')
        self.cl('robot', 'place', 'form_drawer:X9')
        self.assertIsNone(b.rt.cartridge)

    def test_used_cartridge_is_refused(self):
        self.load()
        self.run_()
        self.cl('call', IGN, 'lid.set', '--opened', 'true')            # the block stays down: the cartridge comes out (p.104 step 5)
        self.cl('robot', 'pick', 'nxgen_cartridge_1')
        self.cl('robot', 'place', 'form_drawer:X9')
        self.assertTrue(self.w.containers['nxgen_cartridge_1'].info.get('used_in_run'))
        self.cl('robot', 'pick', 'nxgen_cartridge_1')
        r = self.cl('robot', 'place', IGN + ':cartridge', ok=False)
        self.assertIn('USED_CARTRIDGE', r.out + r.err)


class SprayDryer(Base):
    IIDS = (BF.SPRAY, 'mt_xpr204e')

    def test_mannitol_feed_mass_balance_and_product_only_when_cool(self):
        I = BF.SPRAY
        self.new('feed', BEAKER100, 'prep_pad:P1', {'water': 45e-3, 'mannitol': 5e-3})
        self.cl('robot', 'goto', 'prep')
        self.move('feed', I + ':feed')
        for a in (('power.set', '--enabled', 'true'), ('heating.set', '--inlet_target_k', '423.15'), ('drying.prepare',)):
            self.cl('call', I, *a)
        self.cl('wait', '120')
        self.cl('call', I, 'acquisition.start')
        self.cl('wait', '900')
        self.cl('call', I, 'drying.shutdown')
        self.cl('wait', '60')
        r = self.cl('robot', 'scrape', '--from', 'minispray_collection_vessel', '--to', 'feed', ok=False)       # still hot, aspirator on
        self.assertIn('NOT_READY', r.out + r.err)
        self.cl('wait', '600')
        self.cl('call', I, 'airflow.stop')
        self.cl('call', I, 'vessel.set_lower', '--lower_m', '0.05')
        w = self.w
        parts = ('feed', 'minispray_collection_vessel', 'minispray_spray_cylinder', 'minispray_outlet_filter', 'minispray_in_flight')
        solid = sum(w.containers[k].mass('mannitol') for k in parts) + w.bridges[I].rt.pools['exhaust']['s']
        self.assertAlmostEqual(solid, 5e-3, delta=5e-3 * 0.01)                 # every gram of mannitol is somewhere (exhaust: the runtime's book)
        prod = w.containers['minispray_collection_vessel']
        self.assertGreater(prod.mass('mannitol'), 0.7 * 5e-3)
        p = W.get(prod, 'mannitol')
        self.assertIn('spray-dried', p.get('origin'))
        self.assertTrue(1e-6 < W.d50(p) < 50e-6)
        self.assertIn('collection vessel lowered', self.cl('robot', 'look', I).out)

    def test_feed_refusals(self):
        I = BF.SPRAY
        self.cl('robot', 'goto', 'prep')
        self.new('capped', VIAL20, 'prep_pad:P1', {'water': 10e-3, 'mannitol': 1e-3}, cap='on')
        self.cl('robot', 'pick', 'capped')
        r = self.cl('robot', 'place', I + ':feed', ok=False)
        self.assertIn('CAPPED', r.out + r.err)
        self.cl('robot', 'place', 'prep_pad:P1')
        self.new('organic', VIAL20, 'prep_pad:P2', {'water': 5e-3, 'ethanol': 5e-3})
        self.cl('robot', 'pick', 'organic')
        r = self.cl('robot', 'place', I + ':feed', ok=False)
        self.assertIn('ORGANIC_SOLVENT', r.out + r.err)
        self.cl('robot', 'place', 'prep_pad:P2')
        self.new('slurry', VIAL20, 'prep_pad:P3', {'water': 5e-3, 'mannitol': 3e-3})          # above mannitol's water solubility
        self.cl('robot', 'pick', 'slurry')
        r = self.cl('robot', 'place', I + ':feed', ok=False)
        self.assertIn('UNDISSOLVED_SOLID', r.out + r.err)


class Encapsulator(Base):
    IIDS = (BF.ENCAP, 'mt_xpr204e')

    def test_beads_gel_with_the_bath_calcium(self):
        I = BF.ENCAP
        c = self.new('alg', BOTTLE250, 'prep_pad:P1', {'water': 197e-3, 'sodium_alginate': 3.0e-3})
        c.info['dissolved'] = ['sodium_alginate']
        ca0 = 0.1 * 0.08 * 0.11098
        self.new('bath', BEAKER100, 'prep_pad:P2', {'water': 80e-3, 'calcium_chloride': ca0})
        self.cl('robot', 'goto', 'prep')
        self.cl('call', I, 'air.set_pressure', '--gauge_pa', '0')
        self.cl('wait', '20')
        self.cl('robot', 'pick', 'alg')
        self.cl('robot', 'pour', '--to', 'encapsulator_pressure_bottle', '--volume', '60mL')
        self.cl('robot', 'place', 'prep_pad:P1')
        self.move('bath', I + ':bath')
        for a in (('nozzle.configure', '--diameter_m', '0.0003'), ('air.set_pressure', '--gauge_pa', '40000'),
                  ('vibration.set_frequency', '--frequency_hz', '800'), ('vibration.toggle',), ('electrostatic.set_voltage', '--voltage_v', '1000'),
                  ('electrostatic.toggle',)):
            self.cl('call', I, *a)
        self.cl('wait', '10')
        self.cl('call', I, 'valve.set_opening', '--fraction', '1')
        self.cl('wait', '60')
        self.cl('call', I, 'valve.set_opening', '--fraction', '0')
        self.cl('call', I, 'air.set_pressure', '--gauge_pa', '0')
        self.cl('wait', '900')
        bath = self.w.containers['bath']
        beads = bath.mass('calcium_alginate')
        self.assertGreater(beads, 1e-5)
        p = W.get(bath, 'calcium_alginate')
        self.assertAlmostEqual(W.d50(p), 600e-6, delta=60e-6)        # bead = droplet (6 Q / pi f)^(1/3): ~2x the 300 um nozzle (manual p.16)
        # calcium bookkeeping: the CaCl2 the beads bound = 1/2 per alginate unit (Ca bridges two guluronate units)
        n_units = beads / BF.S.molar_mass('calcium_alginate')
        self.assertAlmostEqual((ca0 - bath.mass('calcium_chloride')) / BF.S.molar_mass('calcium_chloride'), BF.CA_PER_UNIT * n_units,
                               delta=0.02 * BF.CA_PER_UNIT * n_units)
        self.assertIn('bath beaker bath under the nozzle', self.cl('robot', 'look', I).out)


class MiniGlatt(Base):
    IIDS = (BF.GLATT, 'mt_xpr204e')

    def test_growth_follows_the_runtime_and_collection_is_recorded(self):
        I = BF.GLATT
        j = self.new('mcc', JAR250, 'prep_pad:P1', {'microcrystalline_cellulose': 0.10})
        W.set_psd(j, 'microcrystalline_cellulose', W.from_points([(31.3e-6, 0.1), (117e-6, 0.5), (165.4e-6, 0.9)], psi=0.78))
        b = self.new('binder', BOTTLE250, 'prep_pad:P2', {'water': 0.095, 'povidone_k90': 0.005})
        b.info['dissolved'] = ['povidone_k90']
        self.new('out', JAR250, 'prep_pad:P3')
        self.cl('robot', 'goto', 'prep')
        self.cl('robot', 'scrape', '--from', 'mcc', '--to', 'miniglatt_process_cup')
        self.move('binder', I + ':liquid_bottle')
        air = BF.GLATT_CALIB_AIR_NORMAL_M3_S
        for a in (('tower.set', '--opened', 'false'), ('power.set', '--enabled', 'true'),
                  ('method.configure', '--operation', 'granulation', '--spray_position', 'top', '--air_normal_m3_s', repr(air), '--temperature_k',
                   '323.15', '--spray_m3_s', repr(1.2e-6 / 60), '--duration_s', '2700', '--spray_duration_s', '1800'),
                  ('air.set', '--enabled', 'true'), ('heating.set', '--enabled', 'true')):
            self.cl('call', I, *a)
        self.cl('wait', '300')
        br = self.w.bridges[I]
        d0 = br.rt._diameter()
        self.cl('call', I, 'acquisition.start')
        self.cl('wait', '2760')
        g = br.rt._diameter() / d0
        self.assertGreater(g, 1.2)
        cup = self.w.containers['miniglatt_process_cup']
        self.assertAlmostEqual(W.d50(W.get(cup, 'microcrystalline_cellulose')) / 111.35e-6, g, delta=0.06 * g)   # PSD scaled by the d30 ratio
        self.assertLess(cup.mass('water'), 0.005 * cup.mass('microcrystalline_cellulose'))                       # dried after the spray
        self.assertIn('the product container (miniglatt_process_cup) holds powder', self.cl('robot', 'look', I).out)
        r = self.cl('robot', 'scrape', '--from', 'miniglatt_process_cup', '--to', 'out', ok=False)              # tower closed, air on
        self.assertIn('TOWER_CLOSED', r.out + r.err)
        for a in (('air.set', '--enabled', 'false'), ('heating.set', '--enabled', 'false'), ('tower.set', '--opened', 'true')):
            self.cl('call', I, *a)
        self.cl('robot', 'scrape', '--from', 'miniglatt_process_cup', '--to', 'out')
        self.cl('wait', '5')
        self.assertTrue(br.collections)
        self.assertAlmostEqual(br.collections[-1]['d50_m'], W.d50(W.get(self.w.containers['out'], 'microcrystalline_cellulose')), delta=1e-9)
        # mass balance of the carrier: jar + cup + filter + out = 0.10 kg
        tot = sum(self.w.containers[k].mass('microcrystalline_cellulose') for k in ('mcc', 'miniglatt_process_cup', 'miniglatt_filter', 'out'))
        self.assertAlmostEqual(tot, 0.10, delta=1e-6)

    def test_refuses_organic_binder(self):
        self.new('etoh', BOTTLE250, 'prep_pad:P2', {'water': 0.05, 'ethanol': 0.05})
        self.cl('robot', 'goto', 'prep')
        self.cl('robot', 'pick', 'etoh')
        r = self.cl('robot', 'place', BF.GLATT + ':liquid_bottle', ok=False)
        self.assertIn('ORGANIC_SOLVENT', r.out + r.err)


class MiniGlattCalibration(unittest.TestCase):
    """The bridge's host constants reproduce the cited Mini-Glatt outcomes in the runtime itself (GLATT_CALIB_SOURCE): 200 g carrier,
    inlet 50 C, 1.76 mL/min for 60 min + 10 min drying -> d50 x 2.61 (MCC) / x 2.14 (lactose)."""

    def run_runtime(self, sid, d0, rho):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'scripts'))
        from asset_runtime.glatt_miniglatt import GlattMiniglattRuntime, PLANT_EXAMPLE
        h = GlattMiniglattRuntime()
        h.invoke('plant.configure', **PLANT_EXAMPLE)
        h.invoke('kit.configure', micro=False, micro_maximum_kg=.025, accept_host_attachment=True)
        h.world_set_bed(0.2, 0.0, 0.0, rho, d0, BF.GLATT_VOIDAGE, BF.GLATT_PSI, BF.GLATT_AGG[sid], 0.0, source_tag='test',
                        entrainment_s_inv=BF.GLATT_ENTRAINMENT_S_INV)
        h.world_load_liquid(120e-6, 1100.0, 0.22)
        h.invoke('method.configure', operation='granulation', spray_position='top', air_normal_m3_s=BF.GLATT_CALIB_AIR_NORMAL_M3_S,
                 temperature_k=323.15, spray_m3_s=1.76e-6 / 60, duration_s=4200.0, spray_duration_s=3600.0)
        for k, v in (('tower.set', dict(opened=False)), ('power.set', dict(enabled=True)), ('air.set', dict(enabled=True)),
                     ('heating.set', dict(enabled=True))):
            h.invoke(k, **v)
        h.step(600.0)
        a = h._diameter()
        h.invoke('acquisition.start')
        h.step(4201.0)
        return h._diameter() / a

    def test_mcc(self):
        self.assertAlmostEqual(self.run_runtime('microcrystalline_cellulose', 109e-6, 1567.5), BF.GLATT_GROWTH['microcrystalline_cellulose'], delta=0.02)

    def test_lactose(self):
        self.assertAlmostEqual(self.run_runtime('lactose_monohydrate', 250e-6, 1536.6), BF.GLATT_GROWTH['lactose_monohydrate'], delta=0.02)


class Process11(Base):
    IIDS = (BF.EXTRUDER, 'mt_xpr204e')

    def test_blend_extrudes_as_a_strand_of_its_composition(self):
        I = BF.EXTRUDER
        self.new('blend', JAR250, 'prep_pad:P1', {'copovidone': 16e-3, 'paracetamol': 4e-3})
        self.new('catch', BEAKER100, 'prep_pad:P2')
        self.cl('robot', 'goto', 'prep')
        self.cl('robot', 'scrape', '--from', 'blend', '--to', 'process11_feed_hopper')
        self.move('catch', I + ':receiver')
        self.cl('call', I, 'power.set', '--enabled', 'true')
        for z in range(7):
            self.cl('call', I, 'thermal.set_zone', '--zone', str(z), '--temperature_k', '433.15')
        self.cl('call', I, 'die.set_temperature', '--temperature_k', '433.15')
        self.cl('call', I, 'thermal.set_enabled', '--enabled', 'true')
        self.cl('wait', '900')
        omega = 100 * 2 * math.pi / 60
        self.cl('call', I, 'method.configure', '--duration_s', '600', '--speed_rad_s', repr(omega), '--feed_kg_s', repr(0.3 / 3600),
                '--die_radius_m', '0.001', '--die_length_m', '0.005', '--mixing_factor', '1')
        self.cl('call', I, 'drive.set_speed', '--speed_rad_s', repr(omega))
        self.cl('call', I, 'drive.set_enabled', '--enabled', 'true')
        self.cl('call', I, 'acquisition.start')
        self.cl('wait', '700')
        k = self.w.containers['catch']
        tot = k.mass('copovidone') + k.mass('paracetamol')
        self.assertGreater(tot, 0.9 * 20e-3 * 0.95)
        self.assertAlmostEqual(k.mass('paracetamol') / tot, 0.2, delta=0.002)
        p = W.get(k, 'copovidone')
        self.assertEqual(p.get('form'), 'fibre')
        self.assertAlmostEqual(W.d50(p), 2e-3, delta=0.2e-3)
        run = self.w.bridges[I].runs[-1]
        self.assertEqual(run['material'], 'ace_plasdone_s630')
        self.assertAlmostEqual(run['die_target_k'], 433.15, places=2)
        self.assertIn('catch under the die', self.cl('robot', 'look', I).out)

    def test_no_melt_data_is_refused(self):
        self.new('sugar', JAR250, 'prep_pad:P1', {'sucrose': 10e-3})
        self.cl('robot', 'goto', 'prep')
        r = self.cl('robot', 'scrape', '--from', 'sugar', '--to', 'process11_feed_hopper', ok=False)     # check_fill_from (robot R3)
        self.assertIn('NO_MATERIAL_DATA', r.out + r.err)
        self.assertEqual(self.w.containers['process11_feed_hopper'].mass('sucrose'), 0.0)


class RTAdvanced(Base):
    IIDS = (BF.SPINNER, 'mt_xpr204e')

    def test_pvp_fibre_mat_on_the_drum(self):
        I = BF.SPINNER
        self.new('pvp', VIAL20, 'prep_pad:P1', {'ethanol': 13.5e-3, 'povidone_k90': 1.5e-3})
        self.cl('robot', 'goto', 'prep')
        self.move('syringe_10ml_1', 'prep_pad:P3')
        self.cl('robot', 'pipette', '--from', 'pvp', '--to', 'syringe_10ml_1', '--volume', '8mL')
        self.cl('robot', 'pick', 'syringe_10ml_1')
        r = self.cl('robot', 'place', I + ':pump_0', ok=False)
        self.assertIn('DOOR_CLOSED', r.out + r.err)
        self.cl('call', I, 'door.set', '--opened', 'true')
        self.cl('robot', 'place', I + ':pump_0')
        self.cl('call', I, 'door.set', '--opened', 'false')
        self.cl('call', I, 'power.set', '--enabled', 'true')
        q = 1.0e-6 / 3600
        self.cl('call', I, 'method.configure', '--voltage_v', '[13000,13000]', '--flows_m3_s', '[%r,0,0,0,0,0,0,0]' % q, '--rpm', '600',
                '--needle_low_m', '[0.05,0.05]', '--needle_high_m', '[0.45,0.45]', '--gap_m', '[0.15,0.15]', '--duration_s', '1800')
        self.cl('call', I, 'hv.set', '--enabled', 'true')
        self.cl('wait', '10')
        self.cl('call', I, 'acquisition.start')
        self.cl('wait', '1850')
        drum = self.w.containers['linari_collector_drum']
        mat = drum.mass('povidone_k90')
        self.assertGreater(mat, 0.5 * 1e-6 * 1800 / 3600 * 0.1 * 790)          # most of the PVP pumped (0.5 mL of 10 % solution)
        p = W.get(drum, 'povidone_k90')
        self.assertEqual(p.get('form'), 'fibre')
        self.assertTrue(0.1e-6 < W.d50(p) < 5e-6)
        self.assertIn('the drum carries a fibre mat', self.cl('robot', 'look', I).out)


class Looks(Base):
    IIDS = (BF.SPRAY, BF.GLATT, BF.ENCAP, BF.IGNITE, BF.EXTRUDER, BF.SPINNER)

    def test_every_bridge_shows_its_state(self):
        want = {BF.SPRAY: 'aspirator', BF.GLATT: 'tower', BF.ENCAP: 'pressure bottle', BF.IGNITE: 'rotating block',
                BF.EXTRUDER: 'zone temperatures', BF.SPINNER: 'high voltage'}
        for iid, word in want.items():
            self.assertIn(word, self.cl('robot', 'look', iid).out, iid)


if __name__ == '__main__':
    unittest.main()
