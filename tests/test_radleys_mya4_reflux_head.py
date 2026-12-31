"""Regression tests of the Mya 4 Reflux Head rebuild (2026-10-27, asset 1.2.6): python3 -m pytest tests/test_radleys_mya4_reflux_head.py -q

The head RR40402 must have the catalogue envelope (500 x 250 x 70 mm, catalogue p.8), one open bore per zone on the zone axis (>= 25 mm
for the 24 mm reflux tube RR99918/1), a front slot that opens the bore when the zone's reflux insert is out and is closed by it, four
separate insert links that match labware.radleys_mya4_reflux_insert (scripts/labware/reflux_ware.py), collision primitives that let a
seated 24 mm tube stand in each bore without contact, and 8.8 kg for head + inserts inside the documented mass budget (station 33.2 +
control pad 2.3 + head 8.8 kg, technical specification Oct 2023 p.2).  The world slots head_1..head_4 (chemlab Mya4Bridge) are named
in the contract."""
import ast
import json
import math
import re
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests'))
from mass_budget_r4_check import mass_budget_case  # noqa: E402

ASSET = ROOT / 'assets/basic40_batch02/t1_thermal/radleys_mya4'
OUTREL = 'outputs/basic40_batch02/t1_thermal/radleys_mya4'
LABWARE = ROOT / 'assets/labware'
MAN = json.loads((ASSET / 'geometry_manifest.json').read_text())
INFO = MAN['reflux_head_rr40402']
M = INFO['model']
if not (ASSET / 'model.urdf').is_file():
    raise unittest.SkipTest('needs the 3D files: python tools/download_assets.py radleys_mya4')
URDF = ET.parse(ASSET / 'model.urdf').getroot()
CONTRACT = json.loads((ASSET / 'asset.contract.json').read_text())
JOINTS = {j.find('child').get('link'): j for j in URDF.findall('joint')}


def _ins_source() -> dict:
    src = (ROOT / 'scripts/labware/reflux_ware.py').read_text()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'INS')
    return {k.arg: ast.literal_eval(k.value) for k in node.value.keywords}


def _labware(path):
    return json.loads((LABWARE / path / 'asset.contract.json').read_text())['extensions']['chemistry_lab.labware']


def _mesh(name, offset=(0, 0, 0)):
    m = trimesh.load(ASSET / f'meshes/{name}.obj', force='mesh', process=False)
    m.apply_translation(offset)
    return m


def _link_T(name):
    T = np.eye(4)
    j = JOINTS.get(name)
    while j is not None:
        o = np.eye(4)
        o[:3, 3] = [float(v) for v in j.find('origin').get('xyz').split()]
        T = o @ T
        j = JOINTS.get(j.find('parent').get('link'))
    return T


def _collision_aabbs(links):
    """World AABBs of the URDF collision primitives of ``links`` (boxes / cylinders, any rpy)."""
    out = []
    for ln in links:
        L = URDF.find(f"link[@name='{ln}']")
        T = _link_T(ln)
        for c in L.findall('collision'):
            o = [float(v) for v in c.find('origin').get('xyz').split()]
            rpy = [float(v) for v in c.find('origin').get('rpy').split()]
            g = list(c.find('geometry'))[0]
            m = (trimesh.creation.box(extents=[float(v) for v in g.get('size').split()]) if g.tag == 'box'
                 else trimesh.creation.cylinder(radius=float(g.get('radius')), height=float(g.get('length')), sections=32))
            Tm = trimesh.transformations.euler_matrix(*rpy)
            Tm[:3, 3] = o
            m.apply_transform(T @ Tm)
            out.append((ln, m.bounds))
    return out


def _tube_hits(aabbs, x, y, r, z0, z1):
    hits = []
    for ln, b in aabbs:
        if b[1][2] <= z0 or b[0][2] >= z1:
            continue
        cx, cy = min(max(x, b[0][0]), b[1][0]), min(max(y, b[0][1]), b[1][1])
        if (cx - x) ** 2 + (cy - y) ** 2 < r * r - 1e-12:
            hits.append(ln)
    return hits


class ReflexHeadGeometry(unittest.TestCase):
    def test_head_link_has_the_catalogue_envelope(self):
        ext = _mesh('reflux_head').extents
        np.testing.assert_allclose(ext, [0.5, 0.25, 0.07], atol=1e-4)
        self.assertEqual(INFO['documented']['dimensions_wxdxh_m'], [0.5, 0.25, 0.07])
        self.assertEqual(INFO['documented']['mass_kg'], 8.8)
        self.assertAlmostEqual(M['top_z_m'] - M['underside_z_m'], M['thickness'], places=9)

    def test_bores_on_the_zone_axes_and_open(self):
        head = _mesh('reflux_head')
        inserts = [_mesh(b['insert_link'], b['insert_origin_m']) for b in INFO['bores']]
        both = trimesh.util.concatenate([head] + inserts)
        zones = [(-0.213, -0.047), (-0.071, -0.047), (0.071, -0.047), (0.213, -0.047)]   # zone_N_block origins of this model
        self.assertEqual([tuple(b['axis_xy_m']) for b in INFO['bores']], zones)
        self.assertGreaterEqual(M['bore_d'], 0.025)
        for b in INFO['bores']:
            x, y = b['axis_xy_m']
            for r in (0.0, 0.0124):
                for a in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                    loc, _, _ = both.ray.intersects_location([[x + r * math.cos(a), y + r * math.sin(a), M['top_z_m'] + 0.05]], [[0, 0, -1]])
                    inside = [p for p in loc if M['underside_z_m'] - 1e-6 < p[2] < M['top_z_m'] + 1e-6]
                    self.assertEqual(inside, [], (b['zone'], r, a))

    def test_front_slot_open_without_insert_and_closed_with_it(self):
        head = _mesh('reflux_head')
        for b in INFO['bores']:
            x, y = b['axis_xy_m']
            ins = _mesh(b['insert_link'], b['insert_origin_m'])
            zi = b['insert_origin_m'][2]
            for dx in (-0.0119, 0.0, 0.0119):
                for z in np.linspace(M['underside_z_m'] + 0.002, M['top_z_m'] - 0.002, 6):
                    loc, _, _ = head.ray.intersects_location([[x + dx, y, z]], [[0, -1, 0]])
                    self.assertEqual(len(loc), 0, (b['zone'], dx, z))          # tube can slide out to the front
                loc, _, _ = ins.ray.intersects_location([[x + dx, y - 1e-4, zi + 0.018]], [[0, -1, 0]])
                self.assertGreater(len(loc), 0, (b['zone'], dx))               # seated insert closes the slot

    def test_inserts_match_the_labware_type(self):
        ins = _ins_source()
        lw = _labware('tools/radleys_mya4_reflux_insert')
        self.assertEqual(INFO['insert_labware']['type_id'], lw['type_id'])
        self.assertEqual([lw['outer'][k] for k in ('width_m', 'depth_m', 'height_m', 'notch_radius_m')], [ins['w'], ins['d'], ins['h'], ins['notch_r']])
        ref = trimesh.util.concatenate([trimesh.load(p, force='mesh', process=False) for p in
                                        sorted((LABWARE / 'tools/radleys_mya4_reflux_insert/meshes').glob('*.obj'))])
        for b in INFO['bores']:
            n = b['zone']
            j = JOINTS[f'reflux_insert_{n}']
            self.assertEqual((j.get('type'), j.find('parent').get('link')), ('fixed', 'reflux_head'))
            origin = [float(v) for v in j.find('origin').get('xyz').split()]
            np.testing.assert_allclose(origin, [b['axis_xy_m'][0], b['axis_xy_m'][1] - ins['d'] / 2, M['top_z_m'] - ins['h']], atol=1e-9)
            mine = _mesh(f'reflux_insert_{n}')
            np.testing.assert_allclose(mine.bounds, ref.bounds, atol=2e-4)
            np.testing.assert_allclose(b['insert_seat_frame_m'], np.array(origin) + lw['frames']['seat']['pos_m'], atol=1e-9)
            np.testing.assert_allclose(b['insert_knob_frame_m'], np.array(origin) + lw['frames']['knob']['pos_m'], atol=1e-9)
            mass = float(URDF.find(f"link[@name='reflux_insert_{n}']/inertial/mass").get('value'))
            self.assertAlmostEqual(mass, lw['empty_mass_kg'], places=9)

    def test_seated_tube_clear_of_the_collision_primitives(self):
        aabbs = _collision_aabbs(['reflux_head'] + [f'reflux_insert_{n}' for n in range(1, 5)])
        head_only = [a for a in aabbs if a[0] == 'reflux_head']
        tube = _labware('glassware/radleys_rr99918_1_reflux_tube')
        r = tube['outer']['tube_outer_diameter_m'] / 2
        for b in INFO['bores']:
            x, y = b['axis_xy_m']
            self.assertEqual(_tube_hits(aabbs, x, y, r, 0.30, 0.43), [], b['zone'])
            self.assertIn(b['insert_link'], _tube_hits(aabbs, x, y - 0.015, r, 0.30, 0.43))          # the seated insert holds the tube
            for d in np.linspace(0, 0.04, 9):                                                          # insert out: the tube leaves to the front
                self.assertEqual(_tube_hits(head_only, x, y - d, r, 0.30, 0.43), [], (b['zone'], d))

    def test_flask_mouth_cap_and_tube_top_relative_to_the_head(self):
        tube = _labware('glassware/radleys_rr99918_1_reflux_tube')
        seat = tube['frames']['flask_mouth_seat']['pos_m'][2]
        cap_top = 0.017 + tube['outer']['cap_height_m'] - seat                       # reflux_ware TUBE cap_z0 + cap_h, above the mouth
        zone_top = 0.221                                                             # zone_N_block top = Matterix zone_0N slot z
        for path in ('glassware/radleys_rr99070_rbf_50ml', 'glassware/radleys_rr99054_rbf_100ml'):
            mouth = zone_top + _labware(path)['frames']['mouth']['pos_m'][2]
            self.assertLess(mouth + cap_top, M['underside_z_m'] - 0.002, path)       # connecting cap below the head
            self.assertGreater(mouth, M['underside_z_m'] - 0.03, path)               # mouth close to the underside (real: ~17 mm)
            top = mouth + tube['frames']['top']['pos_m'][2] - seat
            self.assertGreater(top - M['top_z_m'], 0.015, path)                      # tube top reachable above the head
        self.assertAlmostEqual(M['top_z_m'] + M['pin_h'] - M['underside_z_m'], 0.07, places=9)

    def test_support_tower_carries_the_head(self):
        tower = _mesh('support_posts')
        self.assertAlmostEqual(tower.bounds[1][2], 0.3735, places=3)                 # connector panel top 0.370 + sockets
        lower = [c for c in URDF.findall("link[@name='support_posts']/collision")]
        tops = sorted(float(c.find('origin').get('xyz').split()[2]) + float(c.find('geometry/box').get('size').split()[2]) / 2 for c in lower)
        self.assertAlmostEqual(tops[0], M['underside_z_m'], places=6)                # tab rests on the lower part


class ReflexHeadContract(unittest.TestCase):
    def test_version_fix_and_components(self):
        v = tuple(int(x) for x in CONTRACT['asset_version'].split('.'))
        self.assertGreaterEqual(v, (1, 2, 6))
        self.assertIn('reflux_head_rr40402_rebuild', [f['id'] for f in CONTRACT['extensions']['chemistry_lab.fixes']])
        comps = CONTRACT['components']
        self.assertEqual(comps['reflux_head']['properties']['mass']['value'], 8.8)
        self.assertEqual(comps['reflux_head']['properties']['catalogue_number']['value'], 'RR40402')
        for n in range(1, 5):
            c = comps[f'reflux_insert_{n}']
            self.assertEqual(c['parent'], 'reflux_head')
            self.assertEqual(c['properties']['world_slot']['value'], f'head_{n}')
            self.assertEqual(c['properties']['labware_type']['value'], 'labware.radleys_mya4_reflux_insert')
            self.assertEqual({g['artifact_id'] for g in c['geometry']}, {'model_blend', 'model_urdf'})

    def test_world_bridge_slot_names(self):
        src = (ROOT / 'chemlab/chemlab/world/process_bridges.py').read_text()
        self.assertRegex(src, r"HEADS = \{'head_%d' % i: 'zone_%d' % i for i in range\(1, 5\)\}")
        ext = CONTRACT['extensions']['chemistry_lab.reflux_head']
        self.assertEqual([b['world_slot'] for b in ext['bores']], [f'head_{n}' for n in range(1, 5)])

    def test_head_ports(self):
        ports = CONTRACT['ports']
        for pid in ['reflux_head_coolant_in', 'reflux_head_coolant_out', 'reflux_head_inert_gas_in'] + [f'reflux_head_gas_outlet_{n}' for n in range(1, 5)]:
            self.assertEqual(ports[pid]['component_id'], 'reflux_head', pid)
        xs = [float(re.search(r'\[([-0-9.]+),', ports[f'reflux_head_gas_outlet_{n}']['frame']).group(1)) for n in range(1, 5)]
        self.assertEqual(xs, [b['axis_xy_m'][0] for b in INFO['bores']])

    def test_head_group_is_8_8_kg(self):
        m = {l.get('name'): float(l.find('inertial/mass').get('value')) for l in URDF.findall('link') if l.find('inertial') is not None}
        self.assertAlmostEqual(m['reflux_head'] + sum(m[f'reflux_insert_{n}'] for n in range(1, 5)), 8.8, places=9)
        self.assertAlmostEqual(m['control_panel'] + m['display'], 2.3, places=9)


class MassBudgetR4(mass_budget_case('assets/basic40_batch02/t1_thermal/radleys_mya4', OUTREL, documented_kg=44.3)):
    pass


if __name__ == '__main__':
    unittest.main()
