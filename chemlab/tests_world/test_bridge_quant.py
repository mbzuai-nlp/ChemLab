"""World/elements.py (formula -> elements, ions, masses, isotopes) and world/bridges_quant.py."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chemlab.world import elements as E                   # noqa: E402
from chemlab.world import substances as S                 # noqa: E402
from chemlab.world.ledger import Container                # noqa: E402


class Elements(unittest.TestCase):
    def test_every_table_formula_matches_its_molar_mass(self):
        # the table's molar masses are rounded in places (argon 39.9, LiCl 42.4): 0.3 % catches a misread formula
        self.assertEqual(E.check_table(tol=0.003), [])
        # descriptive formulas have no composition (other agents add substances: the set may grow, these stay unassigned)
        self.assertLessEqual({'formazin', 'polystyrene_latex', 'calibration_beads_fluorescent', 'protein_ladder_prestained',
                              'hbs_ep_plus_10x'}, set(E.unassigned()))
        for sid, el in (('zinc', 'Zn'), ('indium', 'In'), ('copper', 'Cu')):        # element symbols ending in n are not polymers
            if S.known(sid):
                self.assertEqual(E.composition(sid), {el: 1})

    def test_parser_forms(self):
        self.assertEqual(E.parse_formula('CuSO4·5H2O'), {'Cu': 1, 'S': 1, 'O': 9, 'H': 10})
        self.assertEqual(E.parse_formula('CaSO4·0.5H2O'), {'Ca': 1, 'S': 1, 'O': 4.5, 'H': 1})
        self.assertEqual(E.parse_formula('Na2[Fe(CN)5NO]'), {'Na': 2, 'Fe': 1, 'C': 5, 'N': 6, 'O': 1})
        self.assertEqual(E.parse_formula('(E)-C6H5N=NC6H5'), {'C': 12, 'H': 10, 'N': 2})
        self.assertEqual(E.parse_formula('(C2H5)4N+ I−'), {'C': 8, 'H': 20, 'N': 1, 'I': 1})
        self.assertEqual(E.parse_formula('C6H5C≡CH'), {'C': 8, 'H': 6})
        self.assertEqual(E.parse_formula('(C5H8O2)n'), {'C': 5, 'H': 8, 'O': 2})
        self.assertEqual(E.parse_formula('H2O(g)'), {'H': 2, 'O': 1})
        with self.assertRaises(E.FormulaError):
            E.parse_formula('protein mixture')

    def test_atomic_weights_agree_with_isotopic_compositions(self):
        # CIAAW 2021 abridged values vs the representative compositions (S, Se, Mo differ by up to 1.5e-4 relative: the
        # representative compositions are older than the current standard atomic weights)
        for el, (z, iso) in E.ISOTOPES.items():
            s = sum(x for _, _, x in iso)
            self.assertAlmostEqual(s, 1.0, delta=2e-4, msg=el)
            m = sum(mm * x for _, mm, x in iso) / s
            self.assertLess(abs(m / E.ATOMIC_WEIGHT[el] - 1), 2e-4, el)
        self.assertEqual(set(E.ATOMIC_WEIGHT), set(E.ISOTOPES))

    def test_exact_masses(self):
        self.assertAlmostEqual(E.monoisotopic_mass('C12H10'), 154.07825, places=5)
        self.assertAlmostEqual(E.ion_mz('C12H10', 1, add='H'), 155.08553, places=5)          # [M+H]+
        self.assertAlmostEqual(E.ion_mz('C9H8O4', -1, remove='H'), 179.03498, places=5)      # aspirin [M-H]-
        pat = E.isotope_pattern('C12H10', merge_u=0.01)
        self.assertAlmostEqual(pat[1][1] / pat[0][1], 12 * 0.0107 / 0.9893 + 10 * 0.000115 / 0.999885, places=4)
        self.assertAlmostEqual(E.isotope_ratio('C', 13, 12), 0.0107 / 0.9893, places=9)

    def test_ions_balance(self):
        n = 0
        for sid in S.table():
            r = E.ions(sid)
            if r:
                n += 1
                self.assertEqual(E._ion_balance_problem(sid, *r), '', sid)
        self.assertGreaterEqual(n, 60)
        self.assertEqual(E.auto_ions('Pd(NO3)2'), {'Pd^2+': 1, 'NO3^-': 2})
        self.assertEqual(E.auto_ions('NH4NO3'), {'NH4^+': 1, 'NO3^-': 1})
        self.assertEqual(E.auto_ions('Fe2(SO4)3'), {'Fe^3+': 2, 'SO4^2-': 3})
        self.assertIsNone(E.auto_ions('C6H6'))
        self.assertEqual(E.ion_charge('SO4^2-'), -2)
        self.assertEqual(E.ion_composition('B4O5(OH)4^2-'), {'B': 4, 'O': 9, 'H': 4})

    def test_container_mass_conserved_and_parts(self):
        c = Container('v', 'vial', capacity_m3=50e-6, empty_mass_kg=0.01,
                      masses={'water': 0.010, 'sodium_chloride': 1e-4, 'palladium': 1e-6, 'nitric_acid': 5e-4,
                              'methanol': 2e-4, 'biphenyl': 1e-3})
        tot = sum(E.container_elements(c, 'all').values())
        self.assertAlmostEqual(tot, sum(c.masses.values()), places=12)
        self.assertAlmostEqual(E.container_elements(c, 'solid')['Pd'], 1e-6, places=15)
        self.assertNotIn('Pd', E.container_elements(c, 'liquid'))
        d = E.dissolved_species(c)
        self.assertTrue(d['aqueous'])
        self.assertAlmostEqual(d['ions']['Na^+'], 1e-4 / S.molar_mass('sodium_chloride'), places=12)
        self.assertIn('methanol', d['molecular'])               # in water, methanol is a solute
        self.assertEqual(set(d['solvent_kg']), {'water'})

    def test_register(self):
        try:
            E.register('__t1quant_test__', composition='PdCl2', ions={'Pd^2+': 1, 'Cl^-': 2}, source='test')
            self.assertEqual(E.composition('__t1quant_test__'), {'Pd': 1, 'Cl': 2})
            with self.assertRaises(E.FormulaError):
                E.register('__t1quant_bad__', composition='PdCl2', ions={'Pd^2+': 1, 'Cl^-': 1})
            self.assertNotIn('__t1quant_bad__', E._REGISTERED)    # a refused record is not kept
        finally:
            E._REGISTERED.pop('__t1quant_test__', None)
            E._clear_caches()



# ======================================================================== bridges (world/bridges_quant.py)
import os
import sys
import tempfile

from chemlab.world import bridges_quant as Q              # noqa: E402

QUANT_IDS = ['shimadzu_icpms2030', 'shimadzu_tocl', 'thermo_orbitrapexploris', 'milestone_dma80', 'jena_multix', 'shimadzu_edx7200',
             'leco_onh836', 'seal_aa500', 'elementar_isoprimeprecision']


def make_lab(ids):
    from chemlab.glab import GenericLab, single
    from chemlab.labbackend import load_config
    cfg = single(list(ids), load_config())
    cfg['inventory'] = 'inventory_default.json'
    cfg['world'] = {}
    return GenericLab(tempfile.mkdtemp(prefix='chemlab_quant_'), cfg, sandbox=False)


class Models(unittest.TestCase):
    def C(self, masses, dissolved=()):
        c = Container('v', 'vial', capacity_m3=1e-4, empty_mass_kg=0.05, masses=masses)
        c.info['dissolved'] = set(dissolved)
        return c

    def test_carbon_parts(self):
        c = self.C({'water': 0.1, 'sodium_bicarbonate': 1e-4, 'salicylic_acid': 5e-5, 'toluene': 2e-5}, ('sodium_bicarbonate', 'salicylic_acid'))
        parts, v, solid, how = Q.carbon_parts(c)
        self.assertEqual(how, {'sodium_bicarbonate': 'IC', 'salicylic_acid': 'NPOC', 'toluene': 'POC'})
        fc = E.mass_fractions('salicylic_acid')['C']
        self.assertAlmostEqual(parts['NPOC'], 5e-5 * fc / v, places=9)

    def test_nutrients(self):
        c = self.C({'water': 0.05, 'sodium_nitrate': 1e-5, 'ammonium_chloride': 5e-6}, ('sodium_nitrate', 'ammonium_chloride'))
        comp, v = Q.nutrient_composition(c)
        self.assertAlmostEqual(comp['nitrate_n'], 1e-5 / S.molar_mass('sodium_nitrate') * 0.014007 / v, places=8)
        self.assertAlmostEqual(comp['ammonium_n'], 5e-6 / S.molar_mass('ammonium_chloride') * 0.014007 / v, places=8)

    def test_esi_and_deltas(self):
        self.assertEqual(Q.esi_ions('biphenyl'), [])
        self.assertEqual(Q.esi_ions('acetanilide'), ['[M+H]+'])
        self.assertEqual(Q.esi_ions('benzoic_acid'), ['[M+H]+', '[M-H]-'])
        d = Q.world_deltas({'13C_VPDB': 0.01118, '15N_air': 0.0036764})
        self.assertAlmostEqual(d['13C'], (0.0107 / 0.9893) / 0.01118 - 1, places=9)
        self.assertLess(abs(d['15N']), 0.01)


class QuantBridges(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab = make_lab(QUANT_IDS)
        cls.w = cls.lab.backend.world
        cls.lab.chemlab('robot', 'goto', 'analysis')

    def cl(self, *a, ok=True, code=None):
        r = self.lab.chemlab(*a)
        if ok:
            self.assertEqual(r.exit_code, 0, (a, r.out, r.err))
        else:
            self.assertNotEqual(r.exit_code, 0, (a, r.out))
            if code:
                self.assertIn(code, r.out + r.err)
        return r

    def bottle(self, cid, pos, masses, dissolved=()):
        c = self.w.new_container(cid, 'labware.duran_gl45_100ml_clear', self.w.parse_location(pos), label=cid, masses=masses, cap='off')
        c.info['dissolved'] = set(dissolved)
        return c

    def test_1_rack_and_icpms_probe(self):
        for k in ('qtube15_1', 'qtube50_1', 'dma_boat_1', 'ni_capsule_1', 'xrf_cell_1', 'qtin_capsule_1'):
            self.assertEqual(self.w.containers[k].location.get('place'), Q.RACK, k)
        self.bottle('icp_s', 'analysis_pad:P1', {'water': 0.098, 'nitric_acid': 0.002, 'copper_nitrate': 1e-6}, ('nitric_acid', 'copper_nitrate'))
        self.bottle('tol', 'analysis_pad:P2', {'toluene': 0.05})
        t = 'qtube15_2'
        if self.w.containers[t].cap == 'on':
            self.cl('robot', 'uncap', t)
        self.cl('robot', 'pipette', '--from', 'icp_s', '--to', t, '--volume', '1mL')
        self.cl('robot', 'pick', t)
        self.cl('robot', 'place', 'shimadzu_icpms2030:sample', ok=False, code='TOO_LITTLE_LIQUID')
        self.cl('robot', 'place', 'quant_rack:Q2')
        self.cl('robot', 'pipette', '--from', 'icp_s', '--to', t, '--volume', '9mL')
        self.cl('robot', 'pick', t)
        self.cl('robot', 'place', 'shimadzu_icpms2030:sample')
        b = self.w.bridges['shimadzu_icpms2030']
        reg = [n for n in b.notes if n.get('registered') and n.get('container') == t][-1]
        conc, v, _ = Q.solution_concentrations(self.w.containers[t])
        self.assertAlmostEqual(reg['kg_m3']['Cu'], conc['Cu'], places=12)
        self.assertNotIn('O', reg['kg_m3'])
        self.cl('robot', 'pick', t)
        self.cl('robot', 'place', 'quant_rack:Q2')

    def test_2_dma_kinds_and_burn(self):
        self.bottle('hg_w', 'analysis_pad:P3', {'water': 0.098, 'nitric_acid': 0.002, 'mercury_ii_nitrate': 1e-9}, ('nitric_acid', 'mercury_ii_nitrate'))
        self.cl('robot', 'pipette', '--from', 'hg_w', '--to', 'dma_boat_2', '--volume', '0.2mL')
        self.cl('robot', 'pick', 'dma_boat_2')
        self.cl('robot', 'place', 'milestone_dma80:pos_12', ok=False, code='COVER_CLOSED')
        self.cl('run', 'milestone_dma80', 'open', 'dust_cover')
        self.cl('robot', 'place', 'milestone_dma80:pos_12')
        b = self.w.bridges['milestone_dma80']
        reg = [n for n in b.notes if n.get('registered') and n.get('container') == 'dma_boat_2'][-1]
        self.assertEqual(reg['kind'], 'sample')
        self.assertAlmostEqual(reg['args']['host_mercury_mass_kg'], E.element_kg(dict(self.w.containers['dma_boat_2'].masses))['Hg'], places=18)
        self.cl('robot', 'pick', 'dma_boat_3')
        self.cl('robot', 'place', 'milestone_dma80:pos_13')
        self.assertEqual([n for n in b.notes if n.get('registered') and n.get('container') == 'dma_boat_3'][-1]['kind'], 'blank')
        self.cl('run', 'milestone_dma80', 'close', 'dust_cover')
        self.cl('run', 'milestone_dma80', 'measure', '--slot', '12', '--wait')
        self.assertTrue(self.w.containers['dma_boat_2'].info.get('burnt'))
        self.assertEqual(self.w.containers['dma_boat_2'].masses, {})

    def test_3_multix_needs_acid(self):
        from chemlab.world import elements as EE
        fcl = EE.mass_fractions('chlorophenol_4')['Cl']
        self.bottle('aox_raw', 'analysis_pad:P4', {'water': 0.1, 'chlorophenol_4': 1e-8 / fcl}, ('chlorophenol_4',))
        self.cl('robot', 'pick', 'aox_raw')
        self.cl('robot', 'place', 'jena_multix:sample', ok=False, code='NOT_ACIDIFIED')
        self.cl('robot', 'place', 'analysis_pad:P4')
        self.w.containers['aox_raw'].add('nitric_acid', 2e-4)
        self.w.containers['aox_raw'].info['dissolved'].add('nitric_acid')
        v = Q._liquid_and_volume(self.w.containers['aox_raw'])[2]
        self.cl('robot', 'pick', 'aox_raw')
        self.cl('robot', 'place', 'jena_multix:sample')
        reg = [n for n in self.w.bridges['jena_multix'].notes if n.get('registered')][-1]
        self.assertAlmostEqual(reg['halogen_mol']['Cl'] * 35.45e-3, 1e-8 * min(1.0, Q.AOX_WATER_M3 / v), delta=1e-12)   # 100 mL pass

    def test_4_irms_amount_is_the_capsule(self):
        self.bottle('acn', 'analysis_pad:P5', {'acetanilide': 1e-3})
        self.cl('robot', 'scrape', '--from', 'acn', '--to', 'qtin_capsule_2', '--mass', '0.2mg')
        self.cl('robot', 'recap', 'qtin_capsule_2')
        c = self.w.containers['qtin_capsule_2']
        n_c = E.element_mol(dict(c.masses))['C']
        self.cl('robot', 'pick', 'qtin_capsule_2')
        self.cl('robot', 'place', 'elementar_isoprimeprecision:ea_2')
        self.cl('call', 'elementar_isoprimeprecision', 'sample.inject', '--inlet', '1', '--species', 'CO2', '--sample_id', 'qtin_capsule_2',
                '--amount_mol', '1e-5')
        h = self.lab.backend.instruments['elementar_isoprimeprecision'].host.host
        self.assertAlmostEqual(h.delivered[-1]['amount'], n_c, places=15)
        self.assertEqual(c.masses, {})

    def test_5_orbitrap_ion_registration(self):
        self.bottle('ms_s', 'analysis_pad:P6', {'methanol': 0.06, 'water': 0.02, 'caffeine': 1e-6}, ('caffeine',))
        self.cl('robot', 'uncap', 'qvial_1')
        self.cl('robot', 'pipette', '--from', 'ms_s', '--to', 'qvial_1', '--volume', '1mL')
        self.cl('robot', 'pick', 'qvial_1')
        self.cl('run', 'thermo_orbitrapexploris', 'source', 'on', '--wait')
        self.cl('robot', 'place', 'thermo_orbitrapexploris:sample', ok=False, code='SOURCE_ON')
        self.cl('run', 'thermo_orbitrapexploris', 'source', 'off')
        self.cl('robot', 'place', 'thermo_orbitrapexploris:sample')
        b = self.w.bridges['thermo_orbitrapexploris']
        tid = b.compounds[('caffeine', '[M+H]+')]
        h = self.lab.backend.instruments['thermo_orbitrapexploris'].host.host
        self.assertAlmostEqual(h.templates[tid]['derived_precursor_mz'], E.ion_mz('C8H10N4O2', 1, add='H'), places=6)
        self.cl('call', 'thermo_orbitrapexploris', 'template.read', '--substance_id', tid, ok=False, code='UNKNOWN_TEMPLATE')
        self.cl('robot', 'pick', 'qvial_1')
        self.cl('robot', 'place', 'quant_rack:Q23')

    def test_6_edx_onh_sfa(self):
        self.bottle('xs', 'analysis_pad:P1', {'water': 0.098, 'nitric_acid': 0.002, 'copper_nitrate': 3e-5, 'sodium_nitrate': 1e-5},
                    ('nitric_acid', 'copper_nitrate', 'sodium_nitrate'))
        self.cl('robot', 'pipette', '--from', 'xs', '--to', 'xrf_cell_2', '--volume', '5mL')
        self.cl('robot', 'pick', 'xrf_cell_2')
        self.cl('robot', 'place', 'shimadzu_edx7200:sample')
        reg = [n for n in self.w.bridges['shimadzu_edx7200'].notes if n.get('registered')][-1]
        c = self.w.containers['xrf_cell_2']
        self.assertAlmostEqual(reg['mass_fractions']['Cu'], E.element_kg(dict(c.masses))['Cu'] / c.contents_kg(), places=12)
        self.assertEqual(reg['phase'], 'liquid')
        self.cl('robot', 'pick', 'xrf_cell_2')
        self.cl('robot', 'place', 'quant_rack:Q32')
        self.cl('robot', 'pick', 'ni_capsule_2')
        self.cl('robot', 'place', 'leco_onh836:sample', ok=False)          # the leftover sample of the default lab / head not raised
        self.cl('robot', 'place', 'quant_rack:Q28')
        self.cl('robot', 'pick', 'xs')
        self.cl('robot', 'place', 'seal_aa500:bench')
        reg = [n for n in self.w.bridges['seal_aa500'].notes if n.get('registered')][-1]
        self.assertGreater(reg['composition']['nitrate_n'], 0.0)
        self.assertLessEqual(reg['volume_m3'], Q.SFA_PORTION_M3)


if __name__ == '__main__':
    unittest.main()
