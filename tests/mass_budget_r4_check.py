"""Shared regression check of the 2026-10-27 URDF mass round (outputs/panel_ui/_mass_r4_common.py).

    from mass_budget_r4_check import mass_budget_case
    class MassBudgetR4(mass_budget_case('assets/...', 'outputs/...', documented_kg=35.0)): pass

Checks: every URDF link with a visual mesh has an <inertial> with a positive mass and a positive inertia; the masses are not the
uniform 0.1 kg placeholder; the URDF equals the recorded budget (outputs/.../mass_budget_r4.json); the documented scope of the budget
equals the manufacturer mass; the contract's root simulation_total_mass equals the URDF sum."""
from __future__ import annotations

import json
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def mass_budget_case(asset: str, outrel: str, *, documented_kg: float):
    class Case(unittest.TestCase):
        def setUp(self):
            self.urdf = ET.parse(ROOT / asset / 'model.urdf').getroot()
            self.report = json.loads((ROOT / outrel / 'mass_budget_r4.json').read_text())
            self.contract = json.loads((ROOT / asset / 'asset.contract.json').read_text())

        def masses(self):
            out = {}
            for link in self.urdf.findall('link'):
                m = link.find('inertial/mass')
                if m is not None:
                    out[link.get('name')] = float(m.get('value'))
            return out

        def test_every_visual_link_has_inertial(self):
            for link in self.urdf.findall('link'):
                if link.find('visual') is None:
                    continue
                ine = link.find('inertial')
                self.assertIsNotNone(ine, link.get('name'))
                self.assertGreater(float(ine.find('mass').get('value')), 0, link.get('name'))
                i = ine.find('inertia')
                self.assertTrue(all(float(i.get(k)) > 0 for k in ('ixx', 'iyy', 'izz')), link.get('name'))

        def test_no_uniform_placeholder(self):
            values = set(round(v, 6) for v in self.masses().values())
            self.assertGreater(len(values), 1)

        def test_urdf_equals_budget(self):
            m = self.masses()
            self.assertEqual(set(m), set(self.report['masses_kg']))
            for k, v in self.report['masses_kg'].items():
                self.assertAlmostEqual(m[k], v, places=6, msg=k)
            self.assertAlmostEqual(sum(m.values()), self.report['info']['urdf_total_kg'], places=6)

        def test_documented_scope_is_the_manufacturer_mass(self):
            self.assertAlmostEqual(self.report['info']['documented_scope_kg'], documented_kg, places=6)

        def test_contract_records_the_urdf_total(self):
            root = next(v for v in self.contract['components'].values() if v.get('parent') is None)
            self.assertAlmostEqual(root['properties']['simulation_total_mass']['value'], sum(self.masses().values()), places=5)
            self.assertEqual(root['properties']['simulation_total_mass']['evidence'], 'assumption')
    return Case
