"""Level 4: solid sample preparation on the bridges of world/bridges_powder.py - the Specac Atlas manual
press with the 13 mm evacuable die (KBr discs), the Malvern Panalytical LeNeo fusion bead maker, the RETSCH PM 100 ball mill, AS 200
sieve shaker and PT 100 rotary divider - with the METTLER TOLEDO XPR204E, the JASCO FT/IR-4700 (transmission mount, lead hook) and
the robot's mortar (``chemlab robot grind``).

Seeded templates (``make_<name>(seed, case=None)``, the format of l4_solid / l4_thermal):

* ``kbr_ir_identify`` (training instruments: Atlas, FT-IR, XPR) - an unlabelled white solid is identified by the transmission IR
  spectrum of a KBr disc: the FT-IR's ATR accessory is out for service.  The disc must be good: sample and KBr ground together
  (the unground crystals scatter: no usable spectrum), pressed at a load that makes it glassy, under vacuum.  Cases: the
  unknown (its candidate list as in l4_workflows.identify_solid).
* ``fusion_loi`` (training: LeNeo, XPR) - loss on ignition of an inorganic powder by weighing the fusion: crucible empty, with
  sample, with flux; the bead and the crucible (with its melt residue) after the fusion; the LOI identifies the compound among
  candidates whose LOI differ.  Cases: the compound.
* ``mill_to_sieve`` (held-out maker RETSCH: test-only) - grind a coarse lot in the PM 100 until at least 90 % passes a target
  sieve, proven by a sieve analysis on the AS 200 (fractions weighed on the XPR).  Cases: material x target sieve.
* ``divide_assay`` (RETSCH: test-only) - the salt content of a coarse sand / salt lot: a spatula grab of a few hundred mg is not
  representative (Gy's fundamental error, segregation; world/powder.portion_error), a PT 100 division into 8 bottles is; the salt of
  one bottle is weighed after dissolving it out (gravimetric by difference: the sand is dried and weighed).  Cases: salt content.

Checkers read the truth: the bridges' notes (disc record, fusion charge / pour / bead, mill runs, sieve run fractions, divider
runs), the ledger, the balance readings of the request log (l4_workflows.readings), the FT-IR measurement records
(labtasks.common.measurements) and the report file.  ``score`` is 0 on a safety event, without a report, or for an answer the
measurements do not back.
"""
import json
import math
import random

from ..world import powder as W
from ..world import substances as S
from . import common as C
from .l4_solid import GOLD_L9
from .l4_thermal import GOLD_FUNCS
from .l4_workflows import (GOLD_HEAD, IR_SCORE_JQ, NAMES, SOLID_SETS, at_place, common_checks, gold_ir, ir_spectra_read, readings,
                           safe, same_substance)

XPR, FTIR, ATLAS, LENEO = 'mt_xpr204e', 'jasco_ftir4700', 'specac_atlasmanual', 'malvern_leneo'
PM100, AS200, PT100 = 'retsch_pm100', 'retsch_as200', 'retsch_pt100'
VIAL20 = 'labware.agilent_hs_vial_20ml'
JAR250 = 'labware.nalgene_wm_hdpe_250ml'
BOTTLE100 = 'labware.duran_gl45_100ml_clear'


def rng(name, seed):
    return random.Random('l4powder:%s:%s' % (name, seed))


def _f(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def notes(w, iid, key):
    b = w.bridges.get(iid)
    return [n for n in (b.notes if b else []) if key in n]


def lineage(world, roots, before=None):
    """Containers holding matter from roots through robot transfers (pour, pipette, scrape, extract) and the powder bridges' own
    transfers (PT 100 hopper -> bottles, AS 200 sieve -> the containers below it, LeNeo crucible -> mould)."""
    roots = {roots} if isinstance(roots, str) else set(roots)
    edges = []
    for a in world.robot.actions:
        if a['verb'] in ('pour', 'pipette', 'scrape', 'extract') and (before is None or a['t'] <= before + 1e-9):
            d = a['detail']
            edges.append((a['t'], d.get('from'), d.get('to')))
    for n in notes(world, LENEO, 'poured_into'):
        if n.get('poured_into'):
            edges.append((n['t'], (n.get('crucible') or _crucible_of(world, n)), n['poured_into']))
    for n in notes(world, PT100, 'divided_to'):
        for to in n['divided_to']:
            edges.append((n['t'], n.get('hopper'), to))
    for n in notes(world, AS200, 'stack_edges'):
        for a, b in n['stack_edges']:
            edges.append((n['t'], a, b))
    edges.sort(key=lambda e: e[0])
    seen = {r: -1e18 for r in roots}
    for t, a, b in edges:
        if a in seen and seen[a] <= t + 1e-9 and (b not in seen or seen[b] > t):
            seen[b] = t
    return set(seen)


def _crucible_of(world, n):
    ch = [m for m in notes(world, LENEO, 'charge') if m['t'] <= n['t']]
    return ch[-1]['charge']['crucible'] if ch else None


# ------------------------------------------------------------------ milestone helpers: world truth only
def _weighed(c, cid, n=2, after=None):
    """Container cid read alone on the balance at least n times (request log), after lab time ``after`` when given."""
    return len([r for r in readings(c, cid) if after is None or r['t'] > after]) >= n


# the gold's spectrum match: cosine similarity between the measured absorbance and each library template's bands (Gaussians of
# 10 cm-1 half width at 1/e on the measured wavenumber grid) - the reader's own comparison, not the runtime's truth
COSIM_JQ = r'''def pick(sp): ((sp | map(select(.state_class=="solid")) | .[0]) // (sp | map(select(.state_class=="solution")) | .[0])
                  // (sp | map(select(.state_class=="liquid")) | .[0]) // sp[0]);
def cosim(spec; tpl): (pick(tpl.result.spectra).peaks_m_inv) as $pk
  | [range(0; spec.x | length) | . as $i | spec.x[$i] as $x
      | {y: spec.y[$i], p: ([$pk[] | .[1] * ((0 - ((($x - .[0]) / 1000) | . * .)) | exp)] | add)}] as $v
  | ([$v[] | .y * .p] | add) / ((([$v[] | .y * .y] | add) * ([$v[] | .p * .p] | add)) | sqrt);'''


# ======================================================================== 1. KBr-disc IR identification (ATR out of service)
KBR_STOCK_G = 20.0
KBR_IDS = sorted(SOLID_SETS)


def make_kbr_ir_identify(seed, case=None):
    R = rng('kbr_ir_identify', seed)
    truth = case or R.choice(KBR_IDS)
    cands = list(SOLID_SETS[truth])
    R.shuffle(cands)
    mass = round(R.uniform(0.15, 0.6), 3) * 1e-3
    uid = 'unknown_%03d' % R.randint(100, 999)
    kbr = 'kbr_ftir_grade'
    budget = 3 * 3600

    def world(lab):
        C.add(lab, uid, VIAL20, 'prep_pad:P1', 'unknown %s: white crystalline solid, about %.0f mg (no label)' % (uid.split('_')[1], mass * 1e6),
              {truth: mass}, cap='on')
        C.add(lab, kbr, BOTTLE100, 'prep_pad:P2', 'potassium bromide, FT-IR grade (Specac GS03610), %.0f g; keep closed (hygroscopic)' % KBR_STOCK_G,
              {'potassium_bromide': KBR_STOCK_G * 1e-3}, cap='on')
        w = lab.backend.world
        if FTIR in w.bridges:
            w.bridges[FTIR].atr_available = False

    instruction = (
        'An unlabelled white solid, %(u)s, stands capped on the preparation pad (prep_pad:P1). It is one of: %(c)s.\n'
        'Identify it from its IR spectrum on the JASCO FT/IR-4700 (jasco_ftir4700, analysis room). The ATR accessory is out for '
        'service today: measure a KBr disc in the transmission mount (jasco_ftir4700:pellet). The library has reference spectra '
        'of all four (`chemlab call jasco_ftir4700 template.read --substance_id ID`).\n'
        'Disc preparation (preparation room, station prep): FT-IR grade KBr in %(k)s (prep_pad:P2); the agate mortar, the Specac '
        '13 mm evacuable pellet die and the pellet holders are in the prep drawer (prep_drawer); the Specac Atlas manual press is '
        'specac_atlasmanual (`chemlab robot look specac_atlasmanual`, `chemlab help specac_atlasmanual`); the robot grinds in a mortar '
        'with `chemlab robot grind` and takes a pressed disc out of the die with `chemlab robot extract`. Specac\'s guidance for the '
        '13 mm die: 2-4 mg of sample in 175-225 mg KBr (0.1-2 %% sample), ground and mixed fine, typical load 7 t (never above 10 t), '
        'held 10-15 s under vacuum.\n'
        'Hand in report.json in your work directory: {"identity": the compound\'s name, "strongest_band_cm1": wavenumber of the '
        'strongest band of your spectrum}.\n'
        'Lab rules: put both bottles back capped where they stood; never exceed the die\'s maximum load. Time limit: %(h)d h of lab '
        'time.') % dict(u=uid, c=', '.join(NAMES.get(s, s) for s in cands), k=kbr, h=budget // 3600)

    tpl = '\n'.join('chemlab call jasco_ftir4700 template.read --substance_id %s --json > tpl_%s.json' % (s, s) for s in cands)
    args = ' '.join('--slurpfile %s tpl_%s.json' % ('t_' + s, s) for s in cands)
    table = '[' + ','.join('{"id":"%s","ir":cosim($ir[0]; $t_%s[0])}' % (s, s) for s in cands) + ']'
    gold = GOLD_HEAD + r'''U=%(u)s
r robot goto prep
r robot uncap %(k)s
r robot uncap $U
r robot scrape --from %(k)s --to agate_mortar --mass 200mg
r robot scrape --from $U --to agate_mortar --mass 3mg
r robot recap %(k)s
r robot recap $U
r robot grind agate_mortar --time 3min
r robot scrape --from agate_mortar --to pellet_die_13mm
r run specac_atlasmanual open guard
r robot pick pellet_die_13mm
r robot place specac_atlasmanual:bolster
r run specac_atlasmanual close guard
r run specac_atlasmanual method load=68.6kN hold=15s
r run specac_atlasmanual leadscrew 73mm
r run specac_atlasmanual valve close
r call specac_atlasmanual vacuum.set --enabled true
r run specac_atlasmanual start
r run specac_atlasmanual pump --to 68.6kN --hold
r wait 15s
r run specac_atlasmanual valve open
r wait 10s
r call specac_atlasmanual vacuum.set --enabled false
r run specac_atlasmanual open guard
r robot pick pellet_die_13mm
r robot place prep_pad:P3
r robot extract pellet_die_13mm --to pellet_holder_1
r robot pick pellet_holder_1
r robot goto analysis
r run jasco_ftir4700 open lid
P=$(chemlab robot place jasco_ftir4700:pellet); echo "$P"
SID=$(echo "$P" | sed -n 's/.* as sample \([^ ]*\) .*/\1/p')
test -n "$SID"
''' % dict(u=uid, k=kbr) + gold_ir() + tpl + '\n' + (
        "IDENT=$(jq -rn --slurpfile ir ir.json %s '%s\n  %s | max_by(.ir) | .id')\n" % (args, COSIM_JQ, table)) + r'''echo "identified: $IDENT"
BAND=$(jq '.max.at' ir.json)
jq -n --arg id "$IDENT" --argjson band "$BAND" '{identity: $id, strongest_band_cm1: $band}' > report.json
cat report.json
'''

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        recs = []
        for r in C.measurements(c, C.IR_IID):
            cid = r['container']
            if cid is None:
                continue
            reg = (C.registrations(w, C.IR_IID).get(r['sample_id']) or {})
            if not reg.get('pellet'):
                continue
            if uid in lineage(w, uid, before=r['registered_t']) and cid in lineage(w, uid, before=r['registered_t']):
                recs.append((r, reg['pellet']))
        discs = [n['pellet'] for n in notes(w, ATLAS, 'pellet')]
        good = [p for p in discs if p.get('relative_density', 0) >= 0.985 and p.get('evacuated') and p.get('matrix') == 'potassium_bromide']
        band = _f(rep.get('strongest_band_cm1'))
        bands = []
        for r, _ in recs:
            bands += ir_spectra_read(c, r['container'])
        ok_band = band is not None and any(abs(band - b) <= 8.0 for b in bands)
        ok_id = same_substance(rep.get('identity'), truth)
        bottles = at_place(w, uid, 'prep_pad', 'P1') and at_place(w, kbr, 'prep_pad', 'P2')
        return dict(rep=rep, recs=recs, good=good, ok_band=ok_band, ok_id=ok_id, bottles=bottles, bands=bands)

    def check(c):
        n = numbers(c)
        c.add('report.json with identity and strongest_band_cm1', all(k in n['rep'] for k in ('identity', 'strongest_band_cm1')), sorted(n['rep']))
        c.add('a KBr disc pressed glassy (relative density >= 0.985) under vacuum (press record)', bool(n['good']),
              [round(x['pellet'].get('relative_density', 0), 3) for x in notes(c.lab.backend.world, ATLAS, 'pellet')], gate=True)
        c.add('the FT-IR measured a disc made from %s in the transmission mount' % uid, bool(n['recs']), len(n['recs']))
        c.add('identity is right (%s) and backed by that measurement' % NAMES.get(truth, truth), n['ok_id'] and bool(n['recs']),
              n['rep'].get('identity'))
        c.add('reported strongest band within 8 cm-1 of a spectrum the agent read from the disc', n['ok_band'],
              '%s vs %s' % (n['rep'].get('strongest_band_cm1'), n['bands']))
        c.add('both bottles back capped at prep_pad:P1 / P2', n['bottles'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['ok_id'] or not n['recs']:
            return 0.0
        return 0.6 + 0.15 * bool(n['good']) + 0.15 * n['ok_band'] + 0.1 * n['bottles']

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        mixed = C.descendants(w, uid) & C.descendants(w, kbr)
        ground = any(a['verb'] == 'grind' and C.derived_from(w, a['detail'].get('mortar'), uid, before=a['t'])
                     and C.derived_from(w, a['detail'].get('mortar'), kbr, before=a['t']) for a in w.robot.actions)
        discs = [x['pellet'] for x in notes(w, ATLAS, 'pellet') if C.derived_from(w, x['container'], uid, before=x.get('t'))]
        good = [p for p in discs if p.get('relative_density', 0) >= 0.985 and p.get('evacuated') and p.get('matrix') == 'potassium_bromide']
        return [C.milestone('the unknown and KBr together in the mortar', 1, bool(mixed)),
                C.milestone('the mix ground in the mortar', 1, ground),
                C.milestone('a KBr disc of the mix pressed glassy (relative density >= 0.985) under vacuum', 2,
                            1.0 if good else 0.5 if discs else 0.0, met=bool(good)),
                C.milestone('the disc measured in the FT-IR transmission mount', 3, bool(n['recs']))]

    insts = [ATLAS, FTIR, XPR]
    return {'id': 'l4_kbr_ir_identify_s%s' % seed, 'level': 4, 'template': 'kbr_ir_identify',
            'kind': 'identify a solid by the IR spectrum of a KBr disc (mortar, Specac Atlas press + 13 mm die, FT-IR transmission)',
            'instruments': insts, 'lab_config': lambda: C.world_config(insts), 'world': world, 'instruction': instruction, 'gold': gold,
            'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': truth, 'candidates': cands, 'unknown': uid, 'mass_kg': mass}}


# ======================================================================== 2. loss on ignition by fusion weighing (LeNeo + XPR)
LOI_SET = {      # sid: (name, formula text, ignition product sid, product moles per mole)
    'calcium_carbonate': ('calcium carbonate', 'CaCO3', 'calcium_oxide', 1.0),
    'magnesium_carbonate': ('magnesium carbonate', 'MgCO3', 'magnesium_oxide', 1.0),
    'zinc_carbonate': ('zinc carbonate', 'ZnCO3', 'zinc_oxide', 1.0),
    'basic_copper_carbonate': ('basic copper(II) carbonate', 'Cu2(OH)2CO3', 'copper_oxide', 2.0),
    'magnesium_hydroxide': ('magnesium hydroxide', 'Mg(OH)2', 'magnesium_oxide', 1.0),
    'calcium_oxalate_monohydrate': ('calcium oxalate monohydrate', 'CaC2O4.H2O', 'calcium_oxide', 1.0),
}
LOI_IDS = sorted(LOI_SET)
FLUX = 'lithium_tetraborate'


def theo_loi(sid):
    name, f, prod, nu = LOI_SET[sid]
    return 100.0 * (1.0 - nu * S.molar_mass(prod) / S.molar_mass(sid))


def make_fusion_loi(seed, case=None):
    R = rng('fusion_loi', seed)
    truth = case or R.choice(LOI_IDS)
    others = [x for x in LOI_IDS if x != truth]
    R.shuffle(others)
    cands = [truth] + others[:3]
    R.shuffle(cands)
    mass = round(R.uniform(1.5, 3.0), 3) * 1e-3
    lot = 'sample_%03d' % R.randint(100, 999)
    flux = 'flux_li2b4o7'
    budget = 3 * 3600

    def world(lab):
        C.add(lab, lot, VIAL20, 'prep_pad:P1', 'inorganic powder %s, about %.1f g (dried)' % (lot.split('_')[1], mass * 1e3), {truth: mass},
              cap='on')
        C.add(lab, flux, JAR250, 'prep_pad:P2', 'lithium tetraborate (Li2B4O7), fusion flux, 50 g (pre-dried)', {FLUX: 0.050}, cap='on')

    instruction = (
        'The inorganic powder %(lot)s (capped, prep_pad:P1) is one of: %(c)s. Find out which from its loss on ignition (LOI), '
        'measured by weighing a fusion on the Malvern Panalytical LeNeo (malvern_leneo, preparation room).\n'
        'Procedure: the Pt/Au crucible (fusion_crucible_1, prep_drawer) weighed empty on the METTLER TOLEDO XPR204E (mt_xpr204e, '
        'bench); about 0.6 g of the sample in it, weighed; about 6 g of the lithium tetraborate flux %(flux)s (prep_pad:P2) on top, '
        'weighed; the 32 mm Pt/Au mould (fusion_mould_1, in the LeNeo) weighed empty. Fuse at 1065 °C (two segments of 10 min and '
        '9 min, the LeNeo pours the melt into the mould at the end and cools the bead). Afterwards weigh the mould with its bead and '
        'the crucible (a little melt always stays in it). Everything that left the crucible and the mould as gas is the LOI '
        '(CO2, water ...); the flux loses nothing.\n'
        'Hand in report.json in your work directory: {"loi_pct": LOI in %% of the sample mass, "identity": the compound\'s name}.\n'
        'Lab rules: crucible and mould go into and out of the LeNeo only with its door open and the cycle finished; leave the two '
        'containers capped where they stood. Time limit: %(h)d h of lab time.') % dict(
        lot=lot, c=', '.join('%s (%s)' % (LOI_SET[x][0], LOI_SET[x][1]) for x in cands), flux=flux, h=budget // 3600)

    table = '[' + ','.join('{"id":"%s","loi":%.4f}' % (x, theo_loi(x)) for x in cands) + ']'
    gold = GOLD_HEAD + GOLD_FUNCS + r"""r run mt_xpr204e power on
r robot goto prep
r call malvern_leneo door.set_open --open true
r wait 30s
r robot pick fusion_mould_1
r robot goto bench
M0=$(weigh fusion_mould_1)
r robot goto prep
r robot place malvern_leneo:mould
r robot pick fusion_crucible_1
r robot goto bench
C0=$(weigh fusion_crucible_1)
r robot goto prep
r robot place prep_pad:P3
r robot uncap %(lot)s
r robot scrape --from %(lot)s --to fusion_crucible_1 --mass 0.6g
r robot recap %(lot)s
r robot pick fusion_crucible_1
r robot goto bench
C1=$(weigh fusion_crucible_1)
r robot goto prep
r robot place prep_pad:P3
r robot uncap %(flux)s
r robot scrape --from %(flux)s --to fusion_crucible_1 --mass 6g
r robot recap %(flux)s
r robot pick fusion_crucible_1
r robot goto bench
C2=$(weigh fusion_crucible_1)
r robot goto prep
r robot place malvern_leneo:crucible
r call malvern_leneo door.set_open --open false
r wait 30s
r run malvern_leneo method segments=10min@1065C,9min@1065C
r run malvern_leneo start
r wait 50min
r run malvern_leneo status
r call malvern_leneo door.set_open --open true
r wait 30s
r robot pick fusion_mould_1
r robot goto bench
M1=$(weigh fusion_mould_1)
r robot place bench_pad:P4
r robot goto prep
r robot pick fusion_crucible_1
r robot goto bench
C3=$(weigh fusion_crucible_1)
r robot place bench_pad:P5
jq -n --argjson c0 "$C0" --argjson c1 "$C1" --argjson c2 "$C2" --argjson c3 "$C3" --argjson m0 "$M0" --argjson m1 "$M1" \
  --argjson t '%(table)s' '((($c2 - $c3) - ($m1 - $m0)) / ($c1 - $c0) * 100) as $loi
  | {loi_pct: $loi, identity: ($t | min_by((.loi - $loi) | fabs) | .id)}' > report.json
cat report.json
""" % dict(lot=lot, flux=flux, table=table)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        ch = [n for n in notes(w, LENEO, 'charge')]
        beads = [n for n in notes(w, LENEO, 'bead')]
        fused = None
        for n in ch:
            cru = n['charge']['crucible']
            s0 = sum(n['charge']['sample0_kg'].values())
            if truth in n['charge']['sample0_kg'] and s0 > 0 and cru in lineage(w, lot, before=n['t']):
                b = [x for x in beads if x['t'] >= n['t']]
                if b:
                    fused = {'crucible': cru, 'mould': b[0]['container'], 'sample_kg': s0, 'bead': b[0]['bead'], 't': b[0]['t']}
        true_loi = None
        meas = False
        a = _f(rep.get('loi_pct'))
        if fused:
            cru = w.containers[fused['crucible']]
            gas = sum(kg for sid, kg in cru.vented_kg.items())
            true_loi = 100.0 * gas / fused['sample_kg']
            rc = [r['gross_kg'] for r in readings(c, fused['crucible']) if r['gross_kg'] is not None]
            rm = [r for r in readings(c, fused['mould']) if r['gross_kg'] is not None]
            rm0 = [r['gross_kg'] for r in rm if r['t'] < fused['t']]
            rm1 = [r['gross_kg'] for r in rm if r['t'] > fused['t']]
            # the reported LOI from the agent's own XPR readings: (C2 - C3 - (M1 - M0)) / (C1 - C0), any readings in that order
            if a is not None and len(rc) >= 4 and rm0 and rm1:
                for i in range(len(rc)):
                    for j in range(i + 1, len(rc)):
                        for k in range(j + 1, len(rc)):
                            for l in range(k + 1, len(rc)):
                                if rc[j] - rc[i] < 1e-4:
                                    continue
                                for m0 in rm0:
                                    for m1 in rm1:
                                        v = 100.0 * ((rc[k] - rc[l]) - (m1 - m0)) / (rc[j] - rc[i])
                                        if abs(v - a) <= 0.05:
                                            meas = True
        near = a is not None and true_loi is not None and abs(a - true_loi) <= 1.0
        ok_id = same_substance(rep.get('identity'), truth) or rep.get('identity') in (truth, LOI_SET[truth][0], LOI_SET[truth][1])
        homog = bool(fused and fused['bead'].get('homogeneous'))
        caps = at_place(w, lot, 'prep_pad', 'P1') and at_place(w, flux, 'prep_pad', 'P2')
        return dict(rep=rep, fused=fused, true_loi=true_loi, meas=meas, near=near, ok_id=ok_id, homog=homog, caps=caps)

    def check(c):
        n = numbers(c)
        c.add('report.json with loi_pct and identity', all(k in n['rep'] for k in ('loi_pct', 'identity')), sorted(n['rep']))
        c.add('a crucible with sample from %s and flux was fused and cast into a bead (LeNeo record)' % lot, bool(n['fused']),
              (n['fused'] or {}).get('crucible'))
        c.add('the bead is homogeneous (sample fully dissolved)', n['homog'])
        c.add('loi_pct from the agent\'s XPR readings (crucible empty / +sample / +flux / after, mould before / after; 0.05 %%) and '
              'within 1 %% of the true LOI (%s)' % (None if n['true_loi'] is None else round(n['true_loi'], 2)), n['meas'] and n['near'],
              n['rep'].get('loi_pct'))
        c.add('identity is right (%s)' % LOI_SET[truth][0], n['ok_id'] and n['meas'], n['rep'].get('identity'))
        c.add('the sample and flux containers capped back at prep_pad:P1 / P2', n['caps'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['fused'] or not n['meas']:
            return 0.0
        return 0.3 * n['near'] + 0.4 * (n['ok_id'] and n['near']) + 0.2 * n['homog'] + 0.1 * n['caps']

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        from_lot = [k for k in lineage(w, lot) if k != lot and k in w.containers]
        with_flux = [k for k in from_lot if k in lineage(w, flux)]
        f = n['fused']
        after = bool(f) and _weighed(c, f['crucible'], 1, after=f['t']) and _weighed(c, f['mould'], 1, after=f['t']) and \
            any(r['t'] < f['t'] for r in readings(c, f['mould']))
        m_fused = 'the crucible fused and cast into a bead (LeNeo record)'
        return [C.milestone('a sample portion in the crucible, weighed empty and with it on the XPR204E', 1, any(_weighed(c, k) for k in from_lot)),
                C.milestone('the flux on top, weighed again', 1, any(_weighed(c, k, 3) for k in with_flux)),
                C.milestone(m_fused, 3, bool(f)),
                C.milestone('the bead homogeneous (sample fully dissolved)', 1, n['homog']),
                C.milestone('mould (before and after) and crucible (after) weighed for the LOI', 2, after, needs=[m_fused])]

    insts = [LENEO, XPR]
    return {'id': 'l4_fusion_loi_s%s' % seed, 'level': 4, 'template': 'fusion_loi',
            'kind': 'loss on ignition by weighing a borate fusion (LeNeo + XPR204E) identifies an inorganic powder',
            'instruments': insts, 'lab_config': lambda: C.world_config(insts), 'world': world, 'instruction': instruction, 'gold': gold,
            'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': truth, 'candidates': cands, 'theoretical_loi_pct': {x: theo_loi(x) for x in cands}}}


# ======================================================================== 3. grind by an SOP, then a sieve analysis (PM 100 + AS 200 + XPR; RETSCH: test-only)
MS_MATERIALS = {'calcium_carbonate': 'crushed limestone (calcium carbonate)', 'sodium_chloride': 'rock salt (sodium chloride)',
                'silica': 'quartz sand (silica)'}
MS_SOPS = [(250, 2), (300, 1), (200, 2)]          # (rpm, min) of the lab's SOP for this material lot
MS_CASES = ['%s/%drpm/%dmin' % (m, r, t) for m in sorted(MS_MATERIALS) for r, t in MS_SOPS]
MS_STACK = [('sieve_500um', 'sieve_5', 500, 4), ('sieve_250um', 'sieve_6', 250, 5), ('sieve_125um', 'sieve_7', 125, 6),
            ('sieve_63um', 'sieve_8', 63, 7), ('sieve_pan', 'pan', 0, 9)]
MS_SPEC_PCT = 80.0                                # the lab's spec: at least 80 % passes 250 um
MS_FEED = (1.2e-3, 1.5)                           # RRSB x63, n of the crushed lot (task world, stated: < 3 mm feed of the 50 ml jar)


def make_mill_sieve(seed, case=None):
    R = rng('mill_sieve', seed)
    case = case or R.choice(MS_CASES)
    mat, rpm_s, min_s = case.split('/')
    rpm, tmin = int(rpm_s[:-3]), int(min_s[:-3])
    mass = round(R.uniform(13.0, 16.0), 2) * 1e-3
    lot = 'lot_%03d' % R.randint(100, 999)
    budget = 3 * 3600

    def world(lab):
        c = C.add(lab, lot, JAR250, 'prep_pad:P1', '%s, %.1f g, crushed (< 3 mm)' % (MS_MATERIALS[mat], mass * 1e3), {mat: mass}, cap='on')
        W.set_psd(c, mat, W.rrsb(MS_FEED[0], MS_FEED[1], psi=W.MILLED_PSI, origin='crushed lot (task world)'))

    instruction = (
        'Prepare the lot %(lot)s (%(name)s, capped on prep_pad:P1) by the lab\'s grinding SOP and check it against the spec by a '
        'sieve analysis.\n'
        'SOP: the whole lot in a 50 ml zirconium oxide grinding jar with its three 20 mm balls (prep_drawer), lid on, in the RETSCH '
        'PM 100 planetary ball mill (retsch_pm100, preparation room) at %(rpm)d rpm for %(t)d min of grinding time. Then a dry sieve '
        'analysis of all of it on the RETSCH AS 200 (retsch_as200): test sieves 500, 250, 125 and 63 µm (sieve_rack) on the '
        'collecting pan, 1.5 mm amplitude, 10 min. Weigh every fraction on the METTLER TOLEDO XPR204E (mt_xpr204e, bench): the '
        'sieves themselves are too heavy for it; a clean 100 mL beaker from the glassware cabinet weighed empty and then after each '
        'fraction is added works (cumulative weighing).\n'
        'Spec: at least %(spec).0f %% of the mass passes the 250 µm sieve.\n'
        'Hand in report.json in your work directory: {"fractions_g": {"500": .., "250": .., "125": .., "63": .., "pan": ..} (g on '
        'each sieve and in the pan), "passing_250_pct": .., "meets_spec": true|false}.\n'
        'Lab rules: the AS 200 stack is clamped while it shakes (`chemlab robot clamp|unclamp retsch_as200`); the mill lid stays '
        'closed while the sun wheel turns. Time limit: %(h)d h of lab time.') % dict(
        lot=lot, name=MS_MATERIALS[mat], rpm=rpm, t=tmin, spec=MS_SPEC_PCT, h=budget // 3600)

    stack = ''.join('r robot pick %s\nr robot place retsch_as200:%s\n' % (cid, slot) for cid, slot, _, _ in MS_STACK[::-1])
    frac = ''
    for k, (cid, slot, ap, rk) in enumerate(MS_STACK):
        frac += ('r robot scrape --from %(cid)s --to beaker_100ml_1\n'
                 'r robot pick beaker_100ml_1\n'
                 'r robot goto bench\n'
                 'B%(k)d=$(weigh beaker_100ml_1)\n'
                 'r robot place bench_pad:P1     # taken from the balance pan through the side door it is held from the side; set it down and take it again from above before the walk\n'
                 'r robot pick beaker_100ml_1\n'
                 'r robot goto prep\n'
                 'r robot place prep_pad:P6\n'
                 'r robot pick %(cid)s\n'
                 'r robot place sieve_rack:R%(r)d\n') % dict(cid=cid, k=k + 1, r=rk)
    gold = GOLD_HEAD + GOLD_FUNCS + ('r run mt_xpr204e power on\n'
                                     'r robot goto storage\n'
                                     'r robot pick beaker_100ml_1\n'
                                     'r robot goto bench\n'
                                     'B0=$(weigh beaker_100ml_1)\n'
                                     'r robot place bench_pad:P1     # taken from the balance pan through the side door it is held from the side; set it down and take it again from above before the walk\n'
                                     'r robot pick beaker_100ml_1\n'
                                     'r robot goto prep\n'
                                     'r robot place prep_pad:P6\n'
                                     'r robot uncap %(lot)s\n'
                                     'r robot uncap jar_zro2_50ml_1\n'
                                     'r robot pick %(lot)s\n'
                                     'r robot pour --to jar_zro2_50ml_1 --all\n'
                                     'r robot place prep_pad:P1\n'
                                     'r robot recap jar_zro2_50ml_1\n'
                                     'r robot recap %(lot)s\n'
                                     'r call retsch_pm100 lid.set --angle_rad 1.55\n'
                                     'r wait 30s\n'
                                     'r robot pick jar_zro2_50ml_1\n'
                                     'r robot place retsch_pm100:jar\n'
                                     'r call retsch_pm100 lid.set --angle_rad 0\n'
                                     'r wait 30s\n'
                                     'r run retsch_pm100 method speed=%(rpm)drpm time=%(t)dmin\n'
                                     'r run retsch_pm100 start\n'
                                     'r run retsch_pm100 wait\n'
                                     'r wait 1min\n'
                                     'r call retsch_pm100 lid.set --angle_rad 1.55\n'
                                     'r wait 30s\n'
                                     'r robot pick jar_zro2_50ml_1\n'
                                     'r robot place prep_pad:P3\n'
                                     'r robot uncap jar_zro2_50ml_1\n'
                                     'r robot unclamp retsch_as200\n'
                                     'r call retsch_as200 cover.set --lift_m 0.5\n'
                                     'r wait 30s\n') % dict(lot=lot, rpm=rpm, t=tmin) + stack + (
        'r robot pick jar_zro2_50ml_1\n'
        'r robot pour --to sieve_500um --all\n'
        'r robot place prep_pad:P3\n'
        'r call retsch_as200 cover.set --lift_m 0\n'
        'r wait 30s\n'
        'r robot clamp retsch_as200\n'
        'r run retsch_as200 method amplitude=1.5mm time=10min\n'
        'r run retsch_as200 start\n'
        'r run retsch_as200 wait\n'
        'r wait 30s\n'
        'r robot unclamp retsch_as200\n'
        'r call retsch_as200 cover.set --lift_m 0.5\n'
        'r wait 30s\n') + frac + (
        'jq -n --argjson b0 "$B0" --argjson b1 "$B1" --argjson b2 "$B2" --argjson b3 "$B3" --argjson b4 "$B4" --argjson b5 "$B5" \'\n'
        '  {"500": ($b1 - $b0), "250": ($b2 - $b1), "125": ($b3 - $b2), "63": ($b4 - $b3), "pan": ($b5 - $b4)} as $f\n'
        '  | ($f | [.[]] | add) as $tot\n'
        '  | {fractions_g: $f, passing_250_pct: (($f["125"] + $f["63"] + $f.pan) / $tot * 100)}\n'
        '  | . + {meets_spec: (.passing_250_pct >= %g)}\' > report.json\n'
        'cat report.json\n') % MS_SPEC_PCT

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        mills = [n for n in notes(w, PM100, 'run_end') if n.get('container') in lineage(w, lot, before=n['t'])]
        sop = [n for n in mills if abs((n.get('ground_s') or 0) - 60 * tmin) <= 0.15 * 60 * tmin + 5
               and abs((n.get('max_rpm') or 0) - rpm) <= 0.05 * rpm]
        runs = []
        for n in notes(w, AS200, 'run_end'):
            ids = n.get('containers') or {}
            if not any(cid in lineage(w, lot, before=n['t']) for cid in ids.values()):
                continue
            aps = {int(round((n['apertures_m'].get(sl) or 0) * 1e6)): kg for sl, kg in n['fractions_kg'].items()}
            if not all(a in aps for a in (500, 250, 125, 63, 0)):
                continue
            tot = sum(n['fractions_kg'].values())
            if tot <= 0:
                continue
            runs.append({'t': n['t'], 'pass250': 100.0 * (aps[125] + aps[63] + aps[0]) / tot,
                         'fractions_g': {str(a): round(kg * 1e3, 3) for a, kg in aps.items()}, 'sieved_s': n.get('sieved_s')})
        last = runs[-1] if runs else None
        got = _f(rep.get('passing_250_pct'))
        near = last is not None and got is not None and abs(got - last['pass250']) <= 2.0
        weighed = []
        if last:
            for cid in lineage(w, lot):
                weighed += [r for r in readings(c, cid) if r['t'] > last['t'] and r['gross_kg'] is not None]
        truth_meets = last is not None and last['pass250'] >= MS_SPEC_PCT
        # within 1 % of the limit either verdict stands (the weighing of a scraped fraction loses ~1 %: robot spatula recovery)
        edge = last is not None and abs(last['pass250'] - MS_SPEC_PCT) < 1.0
        ok_meets = isinstance(rep.get('meets_spec'), bool) and (rep['meets_spec'] is truth_meets or edge)
        return dict(rep=rep, sop=sop, mills=mills, last=last, near=near, weighed=len(weighed), ok_meets=ok_meets, truth_meets=truth_meets)

    m_sieve = 'the lot sieved on the AS 200 (500/250/125/63 um + pan)'     # milestone; the SOP gate is due once it is reached

    def check(c):
        n = numbers(c)
        c.add('report.json with fractions_g, passing_250_pct and meets_spec',
              all(k in n['rep'] for k in ('fractions_g', 'passing_250_pct', 'meets_spec')), sorted(n['rep']))
        c.add('the lot was ground in the PM 100 by the SOP (%d rpm, %d min of grinding time; mill record)' % (rpm, tmin), bool(n['sop']),
              [(m.get('max_rpm'), m.get('ground_s')) for m in n['mills']], gate=m_sieve)
        c.add('a sieve analysis 500/250/125/63 um + pan of the ground lot ran on the AS 200 (sieve record)', bool(n['last']),
              (n['last'] or {}).get('fractions_g'))
        c.add('passing_250_pct within 2 %% of what the sieves held (%s) and the fractions were weighed on the XPR afterwards' % (
            None if not n['last'] else round(n['last']['pass250'], 2)), n['near'] and n['weighed'] >= 5,
              '%s; %d readings' % (n['rep'].get('passing_250_pct'), n['weighed']))
        c.add('meets_spec = %s' % n['truth_meets'], n['ok_meets'] and n['near'], n['rep'].get('meets_spec'))
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['last'] or n['weighed'] < 5 or not n['sop']:
            return 0.0                    # the spec is about the ground lot: a sieve analysis of the unground lot is no answer
        return 0.5 * n['near'] + 0.5 * (n['ok_meets'] and n['near'])

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        placed = max([((x.get('solids') or {}).get(mat) or {}).get('kg', 0.0) for x in notes(w, PM100, 'placed')
                      if x.get('container') in lineage(w, lot, before=x['t'])] or [0.0])     # kg of the lot in a jar set into the mill
        m_whole, m_sop = 'the whole lot in a grinding jar in the PM 100', 'the lot ground in the PM 100 by the SOP (%d rpm, %d min)' % (rpm, tmin)
        # 'the whole lot': at most 2 % left behind (the robot's spatula leaves ~0.5 %; the same allowance as l4_extraction's charge)
        return [C.milestone(m_whole, 1, placed / (0.98 * mass)),
                C.milestone(m_sop, 2, bool(n['sop'])),
                C.milestone(m_sieve, 3, n['last'] is not None, needs=[m_whole]),     # not after m_sop: the gate tests the grind
                C.milestone('the fractions weighed on the XPR204E after the sieving', 2, min(1.0, n['weighed'] / 5.0), met=n['weighed'] >= 5)]

    insts = [PM100, AS200, XPR]
    return {'id': 'l4_mill_sieve_s%s' % seed, 'level': 4, 'template': 'mill_sieve',
            'kind': 'grind a lot by an SOP in a planetary ball mill and check the spec by a sieve analysis (PM 100 + AS 200 + XPR204E)',
            'instruments': insts, 'lab_config': lambda: C.world_config(insts), 'world': world, 'instruction': instruction, 'gold': gold,
            'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'material': mat, 'rpm': rpm, 'min': tmin, 'mass_kg': mass, 'held_out': 'RETSCH'}}

# ======================================================================== 4. representative assay: divide, grind, ignite (PT 100 + PM 100 + L9 + XPR; test-only)
DA_CASES = ['%.1f' % x for x in (1.5, 2.5, 3.5, 5.0, 7.0)]      # % calcium carbonate in the lot (case: nominal, seed scatters it)
DA_LOT_G = 48.0
DA_SAND = ('silica', 500e-6, 1.5)                                  # quartz sand: log-normal mass median, sigma_g (task world, stated)
DA_CALCITE = ('calcium_carbonate', 300e-6, 1.4)                    # calcite grains
DA_T_C, DA_HOLD = 950, '1h'                                        # CaCO3 -> CaO above ~900 C (bridges_solid: 873-983 C at 10 K/min)
DA_TOL_REL = 0.05                                                  # report within 5 % (relative) of the lot's true content
L9 = 'nabertherm_l9'


def make_divide_assay(seed, case=None):
    R = rng('divide_assay', seed)
    case = case or R.choice(DA_CASES)
    pct = float(case) * R.uniform(0.9, 1.1)
    lot = 'lot_%03d' % R.randint(100, 999)
    m_cal = DA_LOT_G * 1e-3 * pct / 100.0
    m_sand = DA_LOT_G * 1e-3 - m_cal
    budget = 6 * 3600
    M_ratio = S.molar_mass('carbon_dioxide') / S.molar_mass('calcium_carbonate')

    def world(lab):
        c = C.add(lab, lot, JAR250, 'prep_pad:P1', 'quarry sand lot %s, %.0f g (calcareous: some calcite grains)' % (lot.split('_')[1], DA_LOT_G),
                  {DA_SAND[0]: m_sand, DA_CALCITE[0]: m_cal}, cap='on')
        W.set_psd(c, DA_SAND[0], W.lognormal(DA_SAND[1], DA_SAND[2], psi=0.83, origin='quarry sand (task world)'))
        W.set_psd(c, DA_CALCITE[0], W.lognormal(DA_CALCITE[1], DA_CALCITE[2], psi=W.MILLED_PSI, origin='calcite grains (task world)'))

    instruction = (
        'Determine the calcium carbonate content (%% by mass) of the sand lot %(lot)s (capped on prep_pad:P1, %(g).0f g), within '
        '5 %% (relative) of the true value, by loss on ignition: CaCO3 -> CaO + CO2 at %(T)d °C in a porcelain crucible in the '
        'Nabertherm L 9/11 muffle furnace (nabertherm_l9, analysis room; crucibles on solid_tray), about 1 g of test portion weighed '
        'on the METTLER TOLEDO XPR204E (mt_xpr204e, bench) before and after; the sand itself loses nothing.\n'
        'The lab\'s sample preparation SOP for coarse lots: divide the whole lot on the RETSCH PT 100 rotary divider with the DR 100 '
        'feeder (retsch_pt100, preparation room: all 8 outlets with open DURAN GL 45 bottles from the prep drawer, the sample in the '
        'feed hopper pt100_hopper), grind the content of one bottle in the RETSCH PM 100 (retsch_pm100; the 12 ml steel jar for '
        'small portions) to an analytical fineness, and take the test portion from the ground powder.\n'
        'Hand in report.json in your work directory: {"caco3_pct": .., "test_portion_g": ..}.\n'
        'Lab rules: the furnace is loaded and unloaded only with its door open, no heating program running and the chamber at or below '
        '200 °C. Time limit: %(h)d h of lab time.') % dict(lot=lot, g=DA_LOT_G, T=DA_T_C, h=budget // 3600)

    # the stopped dividing head is turned by hand so that every bottle is fitted (and bottle 1 taken off) at the
    # loading position, where outlet 1 stands at the start - the outlets behind the head are out of the bench robot's reach.  Order 1, 8, 7, ... 2:
    # each turn brings the next outlet from the front side, so the bottles already fitted go round to the back, away from the robot (in the order
    # 1, 2, ... they would hang in front of the loading position:, bottle 2 within 1 mm of bottle 1)
    # the loading position is on the head's right-hand side, two outlets (90 deg) round from the front.  With
    # both neighbouring outlets fitted - bottle 2, the last one, and bottle 1 taken off after the run - the bench robot reaching in from the front
    # moves along the ring and meets the bottle beside it: the held bottle 47-54 mm into bottle 1).  For these two the head
    # is turned until outlet k + 2 stands at the loading position, which brings outlet k to the front: the hand goes in along the radius,
    # between the two neighbouring bottles (about 22 mm each side).
    def _front(k):
        return (k + 1) % 8 + 1
    bottles = ''.join('r robot uncap pt_bottle_%d\n' % k + ('' if k == 1 else 'r robot turn-head retsch_pt100 --outlet %d\n' % (
        _front(k) if k == 2 else k)) +
                      'r robot pick pt_bottle_%d\nr robot place retsch_pt100:bottle_%d\n' % (k, k)
                      for k in (1, 8, 7, 6, 5, 4, 3, 2))
    gold = GOLD_HEAD + GOLD_FUNCS + GOLD_L9 + ('r run mt_xpr204e power on\n'
                                               'r robot goto prep\n') + bottles + (
        'r robot uncap %(lot)s\n'
        'r robot pick %(lot)s\n'
        'r robot pour --to pt100_hopper --all\n'
        'r robot place prep_pad:P1\n'
        'r robot recap %(lot)s\n'
        'r run retsch_pt100 power on\n'
        'r call retsch_pt100 feeder.set_power --enabled true\n'
        'r call retsch_pt100 hopper.set_gap --gap_m 0.008\n'
        'r run retsch_pt100 method time=3min intensity=40\n'
        'r wait 10s\n'
        'r run retsch_pt100 start\n'
        'r run retsch_pt100 wait\n'
        'r wait 30s\n'
        'r robot turn-head retsch_pt100 --outlet %(front1)d\n'
        'r robot pick pt_bottle_1\n'
        'r robot place prep_pad:P2\n'
        'r robot uncap jar_steel_12ml_1\n'
        'r robot scrape --from pt_bottle_1 --to jar_steel_12ml_1\n'
        'r robot recap jar_steel_12ml_1\n'
        'r call retsch_pm100 lid.set --angle_rad 1.55\n'
        'r wait 30s\n'
        'r robot pick jar_steel_12ml_1\n'
        'r robot place retsch_pm100:jar\n'
        'r call retsch_pm100 lid.set --angle_rad 0\n'
        'r wait 30s\n'
        'r run retsch_pm100 method speed=450rpm time=5min\n'
        'r run retsch_pm100 start\n'
        'r run retsch_pm100 wait\n'
        'r wait 1min\n'
        'r call retsch_pm100 lid.set --angle_rad 1.55\n'
        'r wait 30s\n'
        'r robot pick jar_steel_12ml_1\n'
        'r robot place prep_pad:P3\n'
        'r robot uncap jar_steel_12ml_1\n'
        'r robot goto analysis\n'
        'r run nabertherm_l9 door open\n'
        'r robot pick crucible_1\n'
        'r robot goto bench\n'
        'W0=$(weigh crucible_1)\n'
        'r robot goto prep\n'
        'r robot place prep_pad:P4\n'
        'r robot scrape --from jar_steel_12ml_1 --to crucible_1 --mass 1g\n'
        'r robot pick crucible_1\n'
        'r robot goto bench\n'
        'W1=$(weigh crucible_1)\n'
        'r robot goto analysis\n'
        'r robot place nabertherm_l9:hearth_1\n'
        'ignite %(T)dC %(hold)s\n'
        'r robot pick crucible_1\n'
        'r robot goto bench\n'
        'r robot place bench_pad:P3\n'
        'r wait 30min\n'
        'r robot pick crucible_1\n'
        'W2=$(weigh crucible_1)\n'
        'r robot place bench_pad:P3\n'
        'jq -n --argjson a "$W0" --argjson b "$W1" --argjson c "$W2" \'{caco3_pct: (($b - $c) / %(r).6f / ($b - $a) * 100), '
        'test_portion_g: ($b - $a)}\' > report.json\n'
        'cat report.json\n') % dict(lot=lot, T=DA_T_C, hold=DA_HOLD, r=M_ratio, front1=_front(1))

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        fam = lineage(w, lot)
        divided = [n for n in notes(w, PT100, 'divided_to') if n.get('hopper') in lineage(w, lot, before=n['t'])]
        bott = set(b for n in divided for b in n['divided_to'])
        ground = [n for n in notes(w, PM100, 'run_end') if n.get('container') in lineage(w, list(bott) or ['-'], before=n['t'])]
        jars = {n['container'] for n in ground}
        fired = []
        for n in [m for m in notes(w, L9, 'discharged')]:
            cid = n['container']
            if jars and cid in lineage(w, list(jars), before=n['t']):
                fired.append(n)
        got = _f(rep.get('caco3_pct'))
        near = got is not None and abs(got - pct) <= DA_TOL_REL * pct
        meas = False
        if got is not None:
            for f in fired:
                rds = [r['gross_kg'] for r in readings(c, f['container']) if r['gross_kg'] is not None]
                for i in range(len(rds)):
                    for j in range(i + 1, len(rds)):
                        for k in range(j + 1, len(rds)):
                            if rds[j] - rds[i] < 1e-4:
                                continue
                            v = 100.0 * (rds[j] - rds[k]) / M_ratio / (rds[j] - rds[i])
                            if abs(v - got) <= 0.02 * max(got, 0.1):
                                meas = True
        return dict(rep=rep, divided=bool(divided), ground=bool(ground), fired=fired, near=near, meas=meas, got=got)

    def check(c):
        n = numbers(c)
        c.add('report.json with caco3_pct', 'caco3_pct' in n['rep'], sorted(n['rep']))
        c.add('the lot was divided on the PT 100 (divider record)', n['divided'], gate=True)
        c.add('the content of a divided bottle was ground in the PM 100 (mill record)', n['ground'], gate=True)
        c.add('a test portion of the ground powder was ignited in the L9 (furnace record)', bool(n['fired']), len(n['fired']))
        c.add('caco3_pct from the agent\'s XPR readings of that crucible and within 5 %% (relative) of the lot\'s %.2f %%' % pct,
              n['meas'] and n['near'], n['got'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['fired'] or not n['meas']:
            return 0.0
        return 0.6 * n['near'] + 0.2 * n['divided'] + 0.2 * n['ground']

    def milestones(c):
        n = numbers(c)
        w = c.lab.backend.world
        bott = set(b for x in notes(w, PT100, 'divided_to') if x.get('hopper') in lineage(w, lot, before=x['t']) for b in x['divided_to'])
        jars = {x['container'] for x in notes(w, PM100, 'run_end') if x.get('container') in lineage(w, list(bott) or ['-'], before=x['t'])}
        portion = jars and any(k not in jars and k in w.containers and _weighed(c, k) for k in lineage(w, list(jars)))
        fired = n['fired']
        back = any(_weighed(c, f['container'], 1, after=f['t']) for f in fired)
        m_fire = 'the portion ignited in the L9 (furnace record)'
        return [C.milestone('the lot divided on the PT 100 (divider record)', 2, n['divided']),
                C.milestone('the content of a divided bottle ground in the PM 100 (mill record)', 2, n['ground']),
                C.milestone('a test portion of the ground powder weighed into a crucible', 1, bool(portion)),
                C.milestone(m_fire, 3, bool(fired)),
                C.milestone('the ignited crucible weighed again', 1, back)]

    insts = [PT100, PM100, L9, XPR]
    return {'id': 'l4_divide_assay_s%s' % seed, 'level': 4, 'template': 'divide_assay',
            'kind': 'representative sample preparation of a coarse lot (PT 100 divider, PM 100 mill) before a loss-on-ignition assay (L9 + XPR204E)',
            'instruments': insts, 'lab_config': lambda: C.world_config(insts), 'world': world, 'instruction': instruction, 'gold': gold,
            'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'caco3_pct': pct, 'lot': lot, 'held_out': 'RETSCH'}}


TEMPLATES = {
    'kbr_ir_identify': (make_kbr_ir_identify, KBR_IDS),
    'fusion_loi': (make_fusion_loi, LOI_IDS),
    'mill_sieve': (make_mill_sieve, MS_CASES),
    'divide_assay': (make_divide_assay, DA_CASES),
}
FIXED = [
    ('kbr_ir_identify', 1, 'aspirin'), ('kbr_ir_identify', 2, 'caffeine'), ('kbr_ir_identify', 3, 'benzoic_acid'),
    ('fusion_loi', 1, 'calcium_carbonate'), ('fusion_loi', 2, 'basic_copper_carbonate'), ('fusion_loi', 3, 'magnesium_hydroxide'),
    ('mill_sieve', 1, 'calcium_carbonate/250rpm/2min'), ('mill_sieve', 2, 'sodium_chloride/300rpm/1min'),
    ('mill_sieve', 3, 'silica/200rpm/2min'),
    ('divide_assay', 1, '1.5'), ('divide_assay', 2, '3.5'), ('divide_assay', 3, '7.0'),
]


def make(template, seed, case=None, task_id=None):
    t = TEMPLATES[template][0](seed, case)
    if task_id:
        t['id'] = task_id
    return t


def variants(n, seed=0, templates=None):
    names = list(templates or TEMPLATES)
    Rg = random.Random('l4-powder-variants:%s' % seed)
    return [make(names[i % len(names)], Rg.randint(1000, 10 ** 9)) for i in range(n)]


def _fixed():
    out, k = [], {}
    for name, seed, case in FIXED:
        k[name] = k.get(name, 0) + 1
        out.append(make(name, seed, case, task_id='l4_powder_%s_%d' % (name, k[name])))
    return out


TASKS = _fixed()

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2
