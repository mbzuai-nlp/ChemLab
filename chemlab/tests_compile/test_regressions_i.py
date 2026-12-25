"""Interface regressions (I1 provenance, I10 Mya 4 reflux note).

I1 agent replies carry no internal provenance: the runtimes' template_source / library paths and hashes / evidence labels / 'synthetic'
flags are left out of every agent reply (generic layer: GenericCore talks to the lab through generic.AgentReplies, describe / help drop
the same fields from the schemas, repository paths become [internal file]); the evaluator keeps the raw replies.  The case: the
TL2300 `chemlab wait op-1` reply showed evidence and template_source = "assets/reactions/hach_tl2300epa_turbidity_library/templates.json".
Set CHEMLAB_FIXI_ALL=1 to scan all 203 instruments of the default config (about 8 min) instead of the listed ones."""
import json
import os
import re
import shlex
import unittest

from helpers import tmpdir
from chemlab.contract_text import example_call
from chemlab.generic import AgentReplies, agent_clean, agent_schema
from chemlab.glab import GenericLab, single
from chemlab.labbackend import load_config

LEAK = re.compile(r'(?<![\w.~/-])(?:assets|references|outputs|scripts)/|template_source|library_sha256')
# instruments whose replies carried most of the provenance in an earlier run
SCAN = ['hach_tl2300epa', 'agilent_gc8890b', 'agilent_hs8697', 'jasco_ftir4700', 'antonpaar_hit300', 'antonpaar_trb', 'biolin_mediuml',
        'magritek_spinsolve80', 'metrohm_914', 'mt_xpr204e', 'antonpaar_monowave400', 'jasco_cpl300', 'ja_alphase', 'alicat_mc_1slpm_rev6',
        'bd_facsariaiii', 'gamry_reference620', 'eppendorf_5910ri', 'antonpaar_dma5002']


def lab_of(ids):
    return GenericLab(tmpdir() + '/lab', single(ids))


def run(lab, cmd):
    r = lab.core.handle(['chemlab'] + shlex.split(cmd), 'agent')
    return r.exit_code, r.out + r.err


class AgentCleanUnit(unittest.TestCase):
    def test_internal_fields_are_left_out(self):
        raw = {'ntu': 18.9, 'evidence': 'measured_or_nominal_reference_with_synthetic_optics', 'heat_capacity_evidence': 'measured_literature',
               'template_source': 'assets/reactions/hach_tl2300epa_turbidity_library/templates.json', 'synthetic': False,
               'synthetic_parts': ['FID sensitivity'], 'library_sha256': {'assets/reactions/spectral_library/gc_retention.json': 'ab' * 32},
               'raw_sha256': 'cd' * 32, 'file': 'outputs/expansion_batch04/t1_thermal/antonpaar_hit300/source_cache/x y.xlsx',
               'quality': 'synthetic_unvalidated_sensors', 'shared_ids': {'spectral_library': 'ethyl_acetate'},
               'provenance_json': '{"basis": "x"}', 'template_json': '{"evidence": "synthetic", "value": 1}',
               'limitations': ['Retention from PubChem XLogP (hplc_uv.json)'], 'name': 'Cod liver oil, synthetic potato peptide'}
        c = agent_clean(raw)
        self.assertEqual(c['ntu'], 18.9)
        for k in ('evidence', 'heat_capacity_evidence', 'template_source', 'synthetic', 'synthetic_parts', 'library_sha256', 'raw_sha256',
                  'file', 'quality', 'shared_ids', 'provenance_json'):
            self.assertNotIn(k, c, k)
        self.assertEqual(c['template_json'], raw['template_json'])               # JSON text is an opaque token (signatures): kept
        self.assertEqual(c['limitations'], ['Retention from PubChem XLogP ([internal file])'])
        self.assertEqual(c['name'], raw['name'])                                  # chemistry words stay
        self.assertIn('template_source', raw)                                     # nothing changed in place

    def test_observations_and_shared_parts(self):
        series = [1.0, 2.0, 3.0]
        raw = {'status': 'succeeded', 'observations': {
            'balance.synthetic': {'value': True}, 'measurement.trace': {'value': series},
            'display.text': {'value': 'PH --- 1 | OFF | SYNTHETIC'}, 'display.status': {'value': 'SYNTHETIC OFF 0 SCANS'},
            'measurement.mass_kg': {'value': None, 'reason': 'No configured or acquired synthetic value'},
            'x.value': {'value': None, 'reason': 'No available configured or synthetic value.'}}}
        c = agent_clean(raw)['observations']
        self.assertNotIn('balance.synthetic', c)
        self.assertIs(c['measurement.trace']['value'], series)                    # unchanged parts are shared, not copied
        self.assertEqual(c['display.text']['value'], 'PH --- 1 | OFF')
        self.assertEqual(c['display.status']['value'], 'OFF 0 SCANS')
        self.assertEqual(c['measurement.mass_kg']['reason'], 'No configured or acquired value')
        self.assertEqual(c['x.value']['reason'], 'No available configured or measured value.')
        clean = {'a': 1, 'b': ['x', {'c': 2}]}
        self.assertIs(agent_clean(clean), clean)

    def test_work_dir_names_are_not_repository_paths(self):
        self.assertEqual(agent_clean({'saved': 'outputs/run1.json', 'path': '/tmp/abs/assets/x.png'}),
                         {'saved': 'outputs/run1.json', 'path': '/tmp/abs/assets/x.png'})

    def test_schema(self):
        s = {'type': 'object', 'properties': {'ntu': {'type': 'number'}, 'template_source': {'type': 'string'}, 'evidence': {'type': 'string'}},
             'required': ['ntu', 'evidence']}
        self.assertEqual(agent_schema(s), {'type': 'object', 'properties': {'ntu': {'type': 'number'}}, 'required': ['ntu']})


class Tl2300Operation(unittest.TestCase):
    """The reply, and the evaluator side unchanged."""

    def test_wait_reply_has_no_provenance(self):
        lab = lab_of(['hach_tl2300epa'])
        self.assertIsInstance(lab.core.backend, AgentReplies)
        code, out = run(lab, 'call hach_tl2300epa verification.read --json')
        self.assertEqual(code, 0, out)
        op, oid = json.loads(out)['operation'], json.loads(out)['operation_id']
        for cmd in ('wait %s --max 120' % op, 'wait %s --json' % op, 'status %s --json' % op):
            code, out = run(lab, cmd)
            self.assertEqual(code, 0, out)
            self.assertIn('ntu', out)
            self.assertNotRegex(out, LEAK)
            self.assertNotIn('evidence', out)
        raw = lab.backend.poll('agent', 'hach_tl2300epa', oid)                    # the lab itself (evaluator / world side): unchanged
        self.assertIn('template_source', raw['result'])
        self.assertIn('evidence', raw['result'])

    def test_class_reply_has_no_provenance(self):
        lab = lab_of(['antonpaar_dma5002'])
        for cmd in ('run antonpaar_dma5002 measure --wait', 'run antonpaar_dma5002 result --json'):
            code, out = run(lab, cmd)
            self.assertEqual(code, 0, out)
            self.assertNotRegex(out, LEAK)
        self.assertNotIn('"evidence"', out)
        self.assertIn('density_kg_m3', out)


class NoProvenanceInAgentReplies(unittest.TestCase):
    """describe (text and --json --full), read (text and --json), every contract example call (--json) and the wait / status of the
    operations they start: no reply contains a repository path, template_source or library_sha256."""

    def test_scan(self):
        if os.environ.get('CHEMLAB_FIXI_ALL'):
            lab = GenericLab(tmpdir() + '/lab', load_config())
        else:
            lab = lab_of(SCAN)
        bad = []
        for iid in lab.backend.instruments:
            cmds = ['describe %s' % iid, 'describe %s --json --full' % iid, 'read %s' % iid, 'read %s --json' % iid]
            for cap, c in sorted(lab.backend.instruments[iid].view.capabilities.items()):
                ex = c.get('example_arguments')
                if isinstance(ex, dict):
                    lines = example_call(iid, cap, ex)
                    cmds.append(((lines[0] if len(lines) == 2 and ex else lines[-1]) + ' --json')[len('chemlab '):])
                    cmds.append('help %s %s' % (iid, cap))
            for cmd in cmds:
                code, out = run(lab, cmd)
                if cmd.startswith('call gamry_reference620 template.read'):
                    continue                    # this library's records list the data files their values were taken from
                if LEAK.search(out):
                    bad.append((cmd, LEAK.search(out).group(0)))
                if cmd.startswith('call ') and code == 0:
                    try:
                        op = json.loads(out).get('operation')
                    except ValueError:
                        op = None
                    if op:
                        for c2 in ('status %s --json' % op, 'wait %s --max 60' % op):
                            if LEAK.search(run(lab, c2)[1]):
                                bad.append((c2, iid))
        self.assertEqual(bad, [])



class Mya4RefluxNote(unittest.TestCase):
    """I10: the class help of the Mya 4 heating verbs names the reflux rule the world applies (manual issue 16 p.23, p.35, p.58-61, p.69)."""

    def test_heating_verbs_name_the_reflux_rule(self):
        lab = lab_of(['radleys_mya4'])
        for verb in ('set-temp', 'heat'):
            code, out = run(lab, 'help radleys_mya4 %s' % verb)
            self.assertEqual(code, 0, out)
            self.assertIn('RR99918/1', out)
            self.assertIn('reflux insert', out)


if __name__ == '__main__':
    unittest.main()
