"""Regression test of the CHEM-176 Azenta Automated Roll Heat Sealer (formerly a4S) body rebuilt 2026-10-27 (asset 1.2.3) from the user manual
347598 Rev. E figures (references/manuals/azenta_automated_roll_heat_sealer_a4s/, pages = PDF pages): body envelope = p.66 (230 x 507 x 276 mm,
without the roll), the seal roll sits in the rear notch on support 2 (p.15, p.16, p.31), not on top in the middle; the plate carrier slides
through the bottom-hinged front door into the sealing chamber under the heating block (p.14, p.23-24, p.51); the touch screen leans back
on the front module (p.14).  Reads only the delivered files (OBJ / URDF / manifest / contract)."""
import json
import math
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / 'assets/basic40_batch02/t5_automation/azenta_heat_sealer'


def obj_groups(name):
    """{object name: [(x, y, z), ...]} of meshes/<name>.obj (assembly-zero coordinates)."""
    groups, verts, current = {}, [], None
    for line in (ASSET / 'meshes' / f'{name}.obj').read_text().splitlines():
        if line.startswith('o '):
            current = line[2:].strip()
            groups[current] = []
        elif line.startswith('v '):
            p = tuple(float(v) for v in line[2:].split())
            verts.append(p)
            groups[current].append(p)
    return groups


def bbox(points):
    return [min(p[i] for p in points) for i in range(3)], [max(p[i] for p in points) for i in range(3)]


def all_points(name):
    return [p for pts in obj_groups(name).values() for p in pts]


def rot_x(p, angle, centre):
    y, z = p[1] - centre[1], p[2] - centre[2]
    c, s = math.cos(angle), math.sin(angle)
    return (p[0], centre[1] + c * y - s * z, centre[2] + s * y + c * z)


class Envelope(unittest.TestCase):
    def test_body_matches_manual_p66(self):
        """Housing + flange + front module + feet (no roll, carrier retracted) = 230 x 507 x 276 mm within 0.5 %."""
        lo, hi = bbox(all_points('body') + all_points('front_fascia') + all_points('feet') + all_points('base'))
        size = [hi[i] - lo[i] for i in range(3)]
        for got, want in zip(size, (0.230, 0.507, 0.276)):
            self.assertAlmostEqual(got, want, delta=0.005 * want, msg=size)
        self.assertAlmostEqual(lo[2], 0.0, delta=1e-6)                          # stands on the bench
        man = json.loads((ASSET / 'geometry_manifest.json').read_text())
        lo2, hi2 = man['body_envelope_m']                                         # incl. rear connectors and the side-door screw
        for i, want in enumerate((0.230, 0.507, 0.276)):
            self.assertLess(abs(hi2[i] - lo2[i] - want) / want, 0.02)

    def test_front_module_and_screen(self):
        """Front module protrudes 40 mm in front of the flange; the touch screen glass leans back (~12 deg) with a 3:2 active area."""
        lo, hi = bbox(all_points('front_fascia'))
        self.assertAlmostEqual(lo[1], -0.2535, delta=0.001)
        glass = obj_groups('status_display')['ahs__status_display__01']
        lo_g, hi_g = bbox(glass)
        self.assertGreater(lo_g[2], 0.140)                                        # above the neck with the door
        self.assertGreater(hi_g[1] - lo_g[1], 0.015)                              # leaning: the top is further back than the bottom
        top = [p for p in glass if p[2] > hi_g[2] - 1e-4]
        bottom = [p for p in glass if p[2] < lo_g[2] + 1e-4]
        lean = math.degrees(math.atan2(sum(p[1] for p in top) / len(top) - sum(p[1] for p in bottom) / len(bottom), hi_g[2] - lo_g[2]))
        self.assertTrue(8 < lean < 18, lean)
        width, slant = hi_g[0] - lo_g[0], math.hypot(hi_g[1] - lo_g[1], hi_g[2] - lo_g[2])
        self.assertAlmostEqual(width / slant, 480 / 320, delta=0.03)              # panel spec 480 x 320 px


class Roll(unittest.TestCase):
    def test_roll_in_the_rear_notch_on_support_2(self):
        roll = obj_groups('film_roll')['ahs__film_roll__00']
        lo, hi = bbox(roll)
        cy, cz, r = (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2, (hi[2] - lo[2]) / 2
        self.assertGreater(cy, 0.18)                                              # rear notch, not mid-top (old model: y 0.05, z 0.34)
        self.assertLess(r * 2, 0.140)                                             # a small roll -> support 2 (p.16: < 140 mm)
        self.assertLess(max(abs(lo[0]), abs(hi[0])), 0.062)                       # between the notch walls
        self.assertGreater(lo[2], 0.114)                                          # above the notch floor
        self.assertLess(hi[2], 0.276 + 0.010)                                     # top just above the housing, not standing on it
        man = json.loads((ASSET / 'geometry_manifest.json').read_text())['layout_m']
        self.assertAlmostEqual(cy, man['roll']['axis_y'], delta=1e-4)
        self.assertAlmostEqual(cz, man['roll']['axis_z'], delta=1e-4)
        sup = bbox(all_points('roll_support'))
        self.assertGreater(sup[0][1], 0.19)                                       # both supports at the rear of the notch walls

    def test_notch_is_open(self):
        """No housing collision box reaches into the notch (x +-62 mm, y > 0.0485, z > 0.114)."""
        urdf = ET.parse(ASSET / 'model.urdf').getroot()
        body = next(l for l in urdf.findall('link') if l.get('name') == 'body')
        for co in body.findall('collision'):
            pos = [float(v) for v in co.find('origin').get('xyz').split()]
            size = [float(v) for v in co.find('geometry/box').get('size').split()]
            lo = [pos[i] - size[i] / 2 for i in range(3)]
            hi = [pos[i] + size[i] / 2 for i in range(3)]
            inside = lo[0] < 0.061 and hi[0] > -0.061 and hi[1] > 0.05 and hi[2] > 0.116
            self.assertFalse(inside, (lo, hi))


class Joints(unittest.TestCase):
    def setUp(self):
        self.urdf = ET.parse(ASSET / 'model.urdf').getroot()
        self.joints = {j.get('name'): j for j in self.urdf.findall('joint') if j.get('type') != 'fixed'}

    def test_three_joints(self):
        spec = {'press_joint': ('prismatic', '0 0 -1', 0.074), 'carrier_joint': ('prismatic', '0 1 0', 0.193), 'door_joint': ('revolute', '-1 0 0', 1.745)}
        self.assertEqual(set(self.joints), set(spec))
        for name, (kind, axis, upper) in spec.items():
            j = self.joints[name]
            self.assertEqual((j.get('type'), j.find('axis').get('xyz')), (kind, axis))
            self.assertAlmostEqual(float(j.find('limit').get('upper')), upper, places=3)
        hinge = [float(v) for v in self.joints['door_joint'].find('origin').get('xyz').split()]
        self.assertEqual([round(v, 4) for v in hinge], [0.0, -0.2535, 0.031])

    def test_carrier_in_puts_the_plate_under_the_platen(self):
        travel = 0.193
        seat = bbox(all_points('plate_adapter'))
        plate = bbox(obj_groups('external_plate')['ahs__external_plate__00'])
        platen = bbox(obj_groups('press_head')['ahs__press_head__01'])
        self.assertLess(plate[1][1], -0.2535)                                     # q = 0: plate out in front of the door (loading)
        lo, hi = [plate[0][0], plate[0][1] + travel], [plate[1][0], plate[1][1] + travel]
        self.assertTrue(platen[0][0] <= lo[0] and hi[0] <= platen[1][0] and platen[0][1] <= lo[1] and hi[1] <= platen[1][1], (lo, hi, platen))
        self.assertAlmostEqual(platen[0][2] - seat[1][2], 0.077, places=5)        # runtime contact relation q = .077 - plate height
        carrier_plate = bbox(obj_groups('plate_carriage')['ahs__plate_carriage__00'])
        self.assertLess(carrier_plate[1][1] + travel, -0.055)                    # stays in front of the chamber back wall

    def test_door_open_at_zero_and_closes_into_the_opening(self):
        door = all_points('door')
        lo, hi = bbox(door)
        self.assertLess(hi[2], 0.040)                                             # open: lying under the extended carrier
        hinge = (0.0, -0.2535, 0.031)
        closed = [rot_x(p, -1.745, hinge) for p in door]                          # axis -X, q = 1.745
        lo, hi = bbox(closed)
        self.assertGreater(hi[2], 0.110)
        self.assertLess(abs(lo[1] + 0.2535), 0.001)
        self.assertLess(max(abs(lo[0]), abs(hi[0])), 0.056)                       # fits the opening (x +-56 mm)


class Contract(unittest.TestCase):
    def test_contract_records_the_rebuild(self):
        c = json.loads((ASSET / 'asset.contract.json').read_text())
        self.assertEqual(c['asset_version'], '1.2.3')
        for cid in ('door', 'inspection_door', 'power_switch'):
            self.assertEqual(c['components'][cid]['geometry_status'], 'bound', cid)
        self.assertIn('body_rebuilt_to_manual_figures', [f['id'] for f in c['extensions']['chemistry_lab.fixes']])
        for mid in ('carrier_position', 'door_position'):
            self.assertEqual(c['model_bindings'][mid]['state_id'], 'carrier.position')
        self.assertIn('0.226', c['ports']['film_supply']['frame'])


if __name__ == '__main__':
    unittest.main()
