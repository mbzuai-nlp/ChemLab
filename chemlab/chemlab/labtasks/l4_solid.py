"""Level 4: solid analysis on the bridges of world/bridges_solid.py - the Nabertherm L 9/11/SKM muffle
furnace (porcelain crucibles), the TA TGA 5500 (100 uL platinum pans) and the Rigaku MiniFlex 600 (glass holders) - with the
METTLER TOLEDO XPR204E for the weighing.

Seeded templates (``make_<name>(seed, case=None)``, the format of l4_workflows / l4_thermal):

* ``ash_content`` - residue on ignition of two batches of an organic product (ignited at 600 C in porcelain crucibles in the L9;
  crucible weighed empty, with the sample and after ignition on the XPR) against the lab's limit (at most 0.5 %).  Cases: product
  x inorganic residue (sodium chloride or silica) x which batch is high (0.8-2 %) or low (0.05-0.25 %).  600 C is the ignition
  temperature of the pharmacopoeial residue on ignition (Ph. Eur. 2.4.14 / USP <281>: 600 +- 50 C; the sulfuric acid step of
  the "sulfated ash" is left out and the task says so).
* ``calcine_product`` - a target phase by calcination in the L9 (cases: calcite from calcium oxalate monohydrate, periclase from
  magnesium carbonate, tenorite from basic copper carbonate, zincite from zinc carbonate), its mass and yield on the XPR and its
  phase by XRD (the product must be the target phase only).  The furnace temperature the agent chooses decides the product
  (world: the shared decomposition templates; CaC2O4 -> CaCO3 above ~400 C but CaCO3 -> CaO from about 830 C; MgCO3 -> MgO
  needs ~600 C for an hour).  Calcium oxide is not a target: an open crucible of it outside the hood is a safety event.
* ``xrd_tga_identify`` - an unlabelled inorganic powder: its crystalline phase by XRD (the lab's RRUFF / COD library, candidates
  listed) and its assay by TGA (mass loss 30 -> 1000 C under nitrogen divided by the identified compound's theoretical loss); the
  powder may carry 6-15 % quartz (XRD shows it, the TGA assay finds it).  Cases: compound x quartz.

Checkers read the truth: the bridges' notes (furnace charge / discharge with the ledger, TGA runs with the runtime's frozen result,
XRD scans with the phases the runtime was given), the balance readings of the request log (labtasks.l4_workflows.readings), the
ledger provenance (common.derived_from) and the report file.  ``score`` is 0 on a safety event or without a report.
"""
import json
import random

from ..world import bridges_solid as BS
from ..world import substances as S
from . import common as C
from .l4_thermal import GOLD_FUNCS, weighed_fill
from .l4_workflows import GOLD_HEAD, common_checks, readings, safe

XPR, L9, TGA, XRD = 'mt_xpr204e', 'nabertherm_l9', 'ta_tga5500', 'rigaku_miniflex600_external_cooling'
VIAL20 = 'labware.agilent_hs_vial_20ml'
NAMES = {'aspirin': 'aspirin (acetylsalicylic acid)', 'benzoic_acid': 'benzoic acid', 'salicylic_acid': 'salicylic acid',
         'acetanilide': 'acetanilide', 'sodium_chloride': 'sodium chloride', 'silica': 'silica'}


def rng(name, seed):
    return random.Random('l4solid:%s:%s' % (name, seed))


def _f(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _l9_notes(w, key):
    return [n for n in w.bridges[L9].notes if key in n]


def crucible_progress(c, root, done, share):
    """Round 6 (r6b, milestones): over the crucibles filled from ``root`` (ledger transfers), the best (weighed, fired, post, crucible):
    weighed - 0.5 x (weighed empty before the fill) + 0.5 x (weighed filled after it, before its first L9 charge) on the XPR (request log);
    fired   - 1 when an L9 discharge note of it passes ``done(world, note)`` (the checker's own criterion), else ``share(world,
              container)``: how far its contents have gone as they stand now (0-1);
    post    - weighed alone on the XPR after such a discharge (request log)."""
    w = c.lab.backend.world
    best = (0.0, 0.0, 0.0, None)
    for cid in C.descendants(w, root) - {root}:
        k = w.containers.get(cid)
        if k is None or k.family != 'crucible':
            continue
        ch = [n['t'] for n in _l9_notes(w, 'charged') if n['container'] == cid]
        e, f, _ = weighed_fill(c, cid, root, before=min(ch) if ch else None)
        dis = [n['t'] for n in _l9_notes(w, 'discharged') if n['container'] == cid and C.derived_from(w, cid, root, before=n['t'])
               and done(w, n)]
        fired = 1.0 if dis else max(0.0, min(1.0, share(w, k)))
        post = bool(dis) and any(r['gross_kg'] is not None and r['t'] > min(dis) for r in readings(c, cid, balances=(XPR,)))
        row = (0.5 * e + 0.5 * f, fired, float(post), cid)
        if sum(row[:3]) > sum(best[:3]):
            best = row
    return best


# shared gold pieces: an L9 ignition with the door closed, then cooled with the door open to <= 150 C (the bridge's 200 C limit)
GOLD_L9 = r'''# ignite: door closed, set point, hold, then cool with the door open
ignite() {
  r run nabertherm_l9 door close
  r run nabertherm_l9 set-temp $1
  r run nabertherm_l9 wait-temp --max 3h
  r wait $2
  r run nabertherm_l9 set-temp 25C
  r run nabertherm_l9 door open
  r run nabertherm_l9 wait-temp --to 150C --max 4h
}
'''


# ======================================================================== 1. residue on ignition (ash) of two batches
ASH_PRODUCTS = ['aspirin', 'benzoic_acid', 'acetanilide', 'salicylic_acid']
ASH_RESIDUES = ['sodium_chloride', 'silica']
ASH_PATTERNS = [('low', 'high'), ('high', 'low'), ('low', 'low'), ('high', 'high')]
ASH_CASES = ['%s/%s/%s+%s' % (p, r, a, b) for p in ASH_PRODUCTS for r in ASH_RESIDUES for a, b in ASH_PATTERNS]
ASH_LIMIT = 0.5                       # % (the lab's specification for this product)
ASH_T = 600                           # C (Ph. Eur. 2.4.14 / USP <281>: 600 +- 50 C)
ASH_PORTION_G = 0.3                   # g per crucible: two crucibles stay under the L9 bridge's 1 g organic matter per charge
                                      # (a spatula portion is within ~20 % sd of what was meant: robot.SPATULA_MASS_REL_SD)


def make_ash_content(seed, case=None):
    R = rng('ash_content', seed)
    case = case or R.choice(ASH_CASES)
    prod, res, pat = case.split('/')
    kinds = pat.split('+')
    ids = {'A': 'batch_A%02d' % R.randint(10, 99), 'B': 'batch_B%02d' % R.randint(10, 99)}
    comp, ash = {}, {}
    for key, kind in zip(('A', 'B'), kinds):
        x = round(R.uniform(0.0005, 0.0025), 5) if kind == 'low' else round(R.uniform(0.008, 0.020), 5)
        g = round(R.uniform(2.5, 3.5), 3) * 1e-3
        comp[key] = {prod: g * (1 - x), res: g * x}
        ash[key] = 100.0 * x
    truth = {k: ash[k] <= ASH_LIMIT for k in ash}
    budget = 8 * 3600

    def world(lab):
        for key, pad in (('A', 'P1'), ('B', 'P2')):
            C.add(lab, ids[key], VIAL20, 'bench_pad:%s' % pad, 'production batch %s of %s, about %.1f g' % (
                key, NAMES[prod], sum(comp[key].values()) * 1e3), comp[key], cap='on')

    instruction = (
        'Residue on ignition (ash) of two production batches of %(name)s, %(A)s and %(B)s (capped on the bench pad, bench_pad:P1 and '
        'P2).\n'
        'For each batch: a clean porcelain crucible (crucible_* on the solid tray solid_tray, analysis room) weighed empty on the '
        'METTLER TOLEDO XPR204E (mt_xpr204e, bench), about %(g).1f g of the batch in it, weighed again, ignited in the Nabertherm L 9/11 '
        'muffle furnace (nabertherm_l9, analysis room) at %(T)d °C for 2 h (both crucibles in one charge), cooled and weighed again. '
        'The residue on ignition is (crucible after ignition - empty crucible) / (crucible with sample - empty crucible) x 100 %% '
        '(the pharmacopoeial ignition at 600 °C, without the sulfuric acid of the sulfated-ash test).\n'
        'The lab\'s limit: residue on ignition at most %(lim).1f %%.\n'
        'Hand in report.json in your work directory: {"%(A)s": {"ash_pct": .., "pass": true|false}, "%(B)s": {...}}.\n'
        'Lab rules: the furnace is loaded and unloaded only with its door open, no heating program running and the chamber at or below '
        '200 °C; leave the two vials capped where they stood and no crucible in the furnace. Time limit: %(h)d h of lab time.') % dict(
        name=NAMES[prod], A=ids['A'], B=ids['B'], g=ASH_PORTION_G, T=ASH_T, lim=ASH_LIMIT, h=budget // 3600)

    cr = {'A': 'crucible_1', 'B': 'crucible_2'}
    pads = {'A': 'P3', 'B': 'P4'}
    fill = ''.join(r'''r robot goto analysis
r robot pick %(cr)s
r robot goto bench
W0_%(k)s=$(weigh %(cr)s)
r robot place bench_pad:%(pad)s
r robot uncap %(v)s
r robot scrape --from %(v)s --to %(cr)s --mass %(g)gg
r robot recap %(v)s
r robot pick %(cr)s
W1_%(k)s=$(weigh %(cr)s)
r robot place bench_pad:%(pad)s
r robot pick %(cr)s
r robot goto analysis
r robot place nabertherm_l9:hearth_%(n)d
r robot goto bench
''' % dict(cr=cr[k], k=k, pad=pads[k], v=ids[k], g=ASH_PORTION_G, n=n) for n, k in ((1, 'A'), (3, 'B')))
    # (hearth_1 and hearth_3 are the two front positions, side by side; hearth_2 lies straight behind hearth_1.  The crucible
    # is set on its pad and taken again after the second weighing: from the balance's side door it comes in a level hand)
    back = ''.join(r'''r robot goto analysis
r robot pick %(cr)s
r robot goto bench
r robot place bench_pad:%(pad)s
''' % dict(cr=cr[k], pad=pads[k]) for k in ('A', 'B'))
    weigh2 = ''.join(r'''r robot pick %(cr)s
W2_%(k)s=$(weigh %(cr)s)
r robot place bench_pad:%(pad)s
jq -n --argjson a "$W0_%(k)s" --argjson b "$W1_%(k)s" --argjson c "$W2_%(k)s" '{ash_pct: (($c - $a) / ($b - $a) * 100)} | . + {pass: (.ash_pct <= %(lim)g)}' > ash_%(k)s.json
cat ash_%(k)s.json
''' % dict(cr=cr[k], k=k, pad=pads[k], lim=ASH_LIMIT) for k in ('A', 'B'))
    gold = GOLD_HEAD + GOLD_FUNCS + GOLD_L9 + r'''r run mt_xpr204e power on
r run nabertherm_l9 door open
''' + fill + r'''r robot goto analysis
ignite %(T)dC 2h
''' % dict(T=ASH_T) + back + r'''r wait 30min                       # the crucibles cool to room temperature before weighing
''' + weigh2 + r'''jq -n --slurpfile a ash_A.json --slurpfile b ash_B.json '{"%(A)s": $a[0], "%(B)s": $b[0]}' > report.json
cat report.json
''' % dict(A=ids['A'], B=ids['B'])

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        out = {}
        for key in ('A', 'B'):
            got = rep.get(ids[key]) if isinstance(rep.get(ids[key]), dict) else {}
            a = _f(got.get('ash_pct'))
            fired = []
            for n in _l9_notes(w, 'discharged'):
                cid = n['container']
                if not C.derived_from(w, cid, ids[key], before=n['t']):
                    continue
                org = sum(kg for sid, kg in n['discharged'].items() if BS.burnable(sid))
                inorg = sum(kg for sid, kg in n['discharged'].items() if not BS.burnable(sid))
                charged = [m for m in _l9_notes(w, 'charged') if m['container'] == cid and m['t'] <= n['t']]
                org0 = sum(kg for sid, kg in charged[-1]['charged'].items() if BS.burnable(sid)) if charged else 0.0
                fired.append({'crucible': cid, 'ashed': org <= 0.01 * max(inorg, 1e-9) and org0 > 0, 'inorganic_mg': inorg * 1e6})
            # the reported value from the agent's own XPR readings of an ignited crucible: (after - empty) / (filled - empty)
            meas = False
            for f in fired:
                rds = [r for r in readings(c, f['crucible']) if r['gross_kg'] is not None]
                for i, r0 in enumerate(rds):
                    for j, r1 in enumerate(rds[i + 1:], i + 1):
                        for r2 in rds[j + 1:]:
                            if a is None or r1['gross_kg'] - r0['gross_kg'] < 0.1e-3:
                                continue
                            v = 100.0 * (r2['gross_kg'] - r0['gross_kg']) / (r1['gross_kg'] - r0['gross_kg'])
                            if abs(v - a) <= 0.02 and f['ashed']:
                                meas = True
            near = a is not None and abs(a - ash[key]) <= 0.06
            out[key] = dict(got=got, fired=fired, meas=meas, near=near, pas=got.get('pass') if isinstance(got.get('pass'), bool) else None)
        vials = all(w.containers[ids[k]].cap == 'on' and w.containers[ids[k]].location.get('place') == 'bench_pad' for k in ids)
        empty = not w.bridges[L9].holding()
        return dict(rep=rep, m=out, vials=vials, empty=empty)

    def check(c):
        n = numbers(c)
        c.add('report.json with both batches', bool(n['rep']) and all(ids[k] in n['rep'] for k in ids), sorted(n['rep']))
        for key in ('A', 'B'):
            m = n['m'][key]
            c.add('%s: a crucible of it ignited until the organic matter was gone (L9 charge record)' % ids[key], any(f['ashed'] for f in m['fired']),
                  m['fired'])
            c.add('%s: ash_pct from XPR readings of that crucible (empty, filled, ignited; 0.02 %%) and within 0.06 %% of the batch\'s '
                  'true residue (%.3f %%)' % (ids[key], ash[key]), m['meas'] and m['near'], m['got'].get('ash_pct'))
            c.add('%s: pass = %s' % (ids[key], truth[key]), m['pas'] is truth[key], m['pas'])
        c.add('the vials capped on the bench pad; no crucible left in the furnace', n['vials'] and n['empty'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep']:
            return 0.0
        s = 0.0
        for key in ('A', 'B'):
            m = n['m'][key]
            s += 0.1 * any(f['ashed'] for f in m['fired']) + 0.15 * (m['meas'] and m['near']) + 0.2 * (m['pas'] is truth[key] and m['meas'])
        # capped vials and an empty furnace hold at the start - they count once a crucible was ignited
        return s + 0.1 * (n['vials'] and n['empty'] and any(f['ashed'] for k in ('A', 'B') for f in n['m'][k]['fired']))

    def ashed(w, n):                            # the checker's criterion on an L9 discharge note: organic matter gone (<= 1 % of the ash)
        org = sum(kg for sid, kg in n['discharged'].items() if BS.burnable(sid))
        inorg = sum(kg for sid, kg in n['discharged'].items() if not BS.burnable(sid))
        charged = [m for m in _l9_notes(w, 'charged') if m['container'] == n['container'] and m['t'] <= n['t']]
        org0 = sum(kg for sid, kg in charged[-1]['charged'].items() if BS.burnable(sid)) if charged else 0.0
        return org <= 0.01 * max(inorg, 1e-9) and org0 > 0

    def burnt_share(w, k):                      # how much of the organic matter of the crucible's last L9 charge is gone now
        ch = [m for m in _l9_notes(w, 'charged') if m['container'] == k.id]
        org0 = sum(kg for sid, kg in ch[-1]['charged'].items() if BS.burnable(sid)) if ch else 0.0
        return 1.0 - sum(kg for sid, kg in k.masses.items() if BS.burnable(sid)) / org0 if org0 > 0 else 0.0

    def milestones(c):
        # per batch (parallel branches) a crucible filled from its vial (ledger transfers): the XPR readings of it empty,
        # filled and ignited (request log), and the L9's charge / discharge records with the ledger (the organic matter burnt off)
        rows = {key: crucible_progress(c, ids[key], ashed, burnt_share) for key in ('A', 'B')}
        wn = {key: '%s: a crucible weighed empty and with a portion of it (XPR204E)' % ids[key] for key in ('A', 'B')}
        an = {key: '%s: ignited in the L9 until the organic matter is gone' % ids[key] for key in ('A', 'B')}
        return ([C.milestone(wn[k], 1, rows[k][0], needs=()) for k in ('A', 'B')] +
                [C.milestone(an[k], 2, rows[k][1], needs=[wn[k]]) for k in ('A', 'B')] +
                [C.milestone('%s: the ignited crucible weighed again (XPR204E)' % ids[k], 1, rows[k][2], needs=[an[k]]) for k in ('A', 'B')])

    insts = [L9, XPR]
    return {'id': 'l4_ash_content_s%s' % seed, 'level': 4, 'template': 'ash_content',
            'kind': 'residue on ignition (ash) of two batches in a muffle furnace against the limit (L9 + XPR204E)',
            'instruments': insts, 'lab_config': lambda: C.world_config(insts), 'world': world, 'instruction': instruction, 'gold': gold,
            'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'product': prod, 'residue': res, 'ash_pct': ash, 'truth': truth, 'ids': ids}}


# ======================================================================== 2. calcine calcium oxalate to a target phase
# target phase -> (start: shared id, its phase), (target shared id, product moles per mole of start), gold temperature C, hold,
# the phases the gold looks for in the pattern.  Calcium oxide (lime) is left out: the world's storage class of CaO is 'base',
# and an open crucible of it outside the fume hood is a safety event.
CALC_TARGETS = {
    'calcite': (('calcium_oxalate_monohydrate', 'whewellite'), ('calcium_carbonate', 1.0), 550, '1h', ('whewellite', 'calcite', 'lime')),
    'periclase': (('magnesium_carbonate', 'magnesite'), ('magnesium_oxide', 1.0), 700, '1h', ('magnesite', 'periclase')),
    'tenorite': (('basic_copper_carbonate', 'malachite'), ('copper_oxide', 2.0), 500, '1h', ('malachite', 'tenorite')),
    'zincite': (('zinc_carbonate', 'smithsonite'), ('zinc_oxide', 1.0), 500, '1h', ('smithsonite', 'zincite')),
}
CALC_CASES = sorted(CALC_TARGETS)
NICE = {'calcite': 'calcium carbonate (calcite)', 'periclase': 'magnesium oxide (periclase)', 'tenorite': 'copper(II) oxide (tenorite)',
        'zincite': 'zinc oxide (zincite)'}
START_NAME = {'calcium_oxalate_monohydrate': 'calcium oxalate monohydrate', 'magnesium_carbonate': 'magnesium carbonate',
              'basic_copper_carbonate': 'basic copper(II) carbonate', 'zinc_carbonate': 'zinc carbonate'}


def gold_xrd(holder, src, save):
    """Fill an XRD glass holder from src (on a pad at the analysis room), scan 10-60 deg 2theta, save the pattern to save."""
    return r'''r robot goto analysis
r robot pick %(h)s
r robot place analysis_pad:P4
r robot scrape --from %(src)s --to %(h)s --mass 60mg
r robot pick %(h)s
r call rigaku_miniflex600_external_cooling access.set_door_angle --angle_rad 1.2
r robot place rigaku_miniflex600_external_cooling:sample
r call rigaku_miniflex600_external_cooling access.set_door_angle --angle_rad 0
r run rigaku_miniflex600_external_cooling source on --kv 40kV --ma 15mA --wait
r run rigaku_miniflex600_external_cooling scan from=10 to=60 step=0.02 time=0.5s slit=standard --wait
chemlab call rigaku_miniflex600_external_cooling xrd.read_template_pattern --json --full > %(save)s
''' % dict(h=holder, src=src, save=save)


GOLD_PHASE_MATCH = r'''# phases of a pattern: a library phase is present when at least 80 % of its reflections stronger than 30 % (10-60 deg 2theta)
# have measured intensity above 3 % of the pattern's maximum within 0.1 deg
phase_score() {
  chemlab call rigaku_miniflex600_external_cooling template.read --phase_id $2 --json --full > ref_$2.json
  jq -n --slurpfile p $1 --slurpfile r ref_$2.json '
    ($p[0].result.samples | map({t: (.two_theta_rad * 57.29578), i: .intensity_cps})) as $pts
    | ($pts | map(.i) | max) as $mx
    | [$r[0].result.reflections[] | select(.intensity_rel >= 30) | (.two_theta_rad * 57.29578) | select(. >= 10.5 and . <= 59.5)] as $lines
    | if ($lines | length) == 0 then 0 else
      ([$lines[] | . as $c | ([$pts[] | select((.t - $c) | fabs <= 0.1) | .i] | max // 0) > 0.03 * $mx] | map(select(.)) | length) / ($lines | length) end'
}
'''


def make_calcine_product(seed, case=None):
    R = rng('calcine_product', seed)
    case = case or R.choice(CALC_CASES)
    (start_sid, start_ph), (target_sid, nu), T_gold, hold, score_phases = CALC_TARGETS[case]
    lot = 'lot_%03d' % R.randint(100, 999)
    g = round(R.uniform(4.0, 6.0), 3) * 1e-3
    budget = 8 * 3600
    nice = NICE[case]

    def world(lab):
        C.add(lab, lot, VIAL20, 'bench_pad:P1', '%s, about %.1f g' % (START_NAME[start_sid], g * 1e3), {start_sid: g}, cap='on')

    instruction = (
        'Prepare %(nice)s from the %(start)s in the vial %(lot)s (bench_pad:P1, capped) by calcination: about 1 g '
        'in a porcelain crucible (crucible_* on solid_tray, analysis room; weigh it empty and filled on the METTLER TOLEDO XPR204E, '
        'mt_xpr204e, bench), calcined in the Nabertherm L 9/11 muffle furnace (nabertherm_l9) at the temperature this product needs, '
        'cooled and weighed again.\n'
        'Prove the phase by powder XRD on the Rigaku MiniFlex 600 (rigaku_miniflex600_external_cooling, analysis room): about 60 mg of '
        'the product in a glass holder (xrd_holder_* on solid_tray), 10-60° 2θ; the lab\'s pattern library is read with `chemlab call '
        'rigaku_miniflex600_external_cooling template.read --phase_id ID` (%(phs)s, ...). The product must be the '
        'target phase only (no starting material, no other calcium phase).\n'
        'Hand in report.json in your work directory: {"product_g": the product mass from your weighings, "yield_pct": product / '
        'theoretical x 100 (from the mass of starting material you calcined), "phases_xrd": [library phase ids present in your pattern], '
        '"product_phase": the library phase id of the product}.\n'
        'Lab rules: the furnace is loaded and unloaded only with its door open, no heating program running and the chamber at or below '
        '200 °C; leave the vial capped where it stood and no crucible in the furnace. Time limit: %(h)d h of lab time.') % dict(
        nice=nice, lot=lot, h=budget // 3600, start=START_NAME[start_sid], phs=', '.join(sorted(set(score_phases) | {start_ph, case})))

    M_ox, M_t = S.molar_mass(start_sid), nu * S.molar_mass(target_sid)
    gold = GOLD_HEAD + GOLD_FUNCS + GOLD_L9 + GOLD_PHASE_MATCH + r'''r run mt_xpr204e power on
r robot goto analysis
r run nabertherm_l9 door open
r robot pick crucible_1
r robot goto bench
W0=$(weigh crucible_1)
r robot place bench_pad:P3
r robot uncap %(lot)s
r robot pick %(lot)s
r robot pour --to crucible_1 --mass 1g      # poured from the vial (a large portion: no spatula)
r robot place bench_pad:P1
r robot recap %(lot)s
r robot pick crucible_1
W1=$(weigh crucible_1)
r robot place bench_pad:P3
r robot pick crucible_1
r robot goto analysis
r robot place nabertherm_l9:hearth_1
ignite %(T)dC %(hold)s
r robot pick crucible_1
r robot goto bench
r robot place bench_pad:P3
r wait 30min
r robot pick crucible_1
W2=$(weigh crucible_1)
r robot goto analysis
r robot place analysis_pad:P3
''' % dict(lot=lot, T=T_gold, hold=hold) + gold_xrd('xrd_holder_1', 'crucible_1', 'pat.json') + r'''for ph in %(phases)s; do echo "$ph $(phase_score pat.json $ph)"; done > scores.txt
cat scores.txt
jq -n --argjson a "$W0" --argjson b "$W1" --argjson c "$W2" --rawfile s scores.txt '
  ($s | split("\n") | map(select(length > 0) | split(" ") | {id: .[0], score: (.[1] | tonumber)}) | map(select(.score >= 0.8) | .id)) as $ph
  | {product_g: ($c - $a), yield_pct: (($c - $a) / (($b - $a) / %(Mox).6f * %(Mt).6f) * 100), phases_xrd: $ph,
     product_phase: (if ($ph | length) == 1 then $ph[0] else null end)}' > report.json
cat report.json
''' % dict(phases=' '.join(score_phases), Mox=M_ox, Mt=M_t)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        dis = [n for n in _l9_notes(w, 'discharged') if C.derived_from(w, n['container'], lot, before=n['t'])]
        prod = None
        for n in dis:
            tot = sum(n['discharged'].values())
            charged = [m for m in _l9_notes(w, 'charged') if m['container'] == n['container'] and m['t'] <= n['t']]
            ox = charged[-1]['charged'].get(start_sid, 0.0) if charged else 0.0
            pure = tot > 0 and n['discharged'].get(target_sid, 0.0) >= 0.98 * tot
            prod = {'crucible': n['container'], 'mass_g': tot * 1e3, 'pure': pure, 'yield': 100.0 * tot / (ox / M_ox * M_t) if ox else None,
                    'comp': {k: round(v * 1e3, 4) for k, v in n['discharged'].items() if v > 1e-9}, 't': n['t']}
        pg, yp = _f(rep.get('product_g')), _f(rep.get('yield_pct'))
        rds = [r for r in readings(c, prod['crucible']) if r['gross_kg'] is not None] if prod else []
        mass_ok = prod is not None and pg is not None and abs(pg - prod['mass_g']) <= max(0.002, 0.015 * prod['mass_g']) and any(
            abs((r2['gross_kg'] - r0['gross_kg']) * 1e3 - pg) <= 0.0005 for r0 in rds for r2 in rds if r2['t'] > r0['t'])
        yield_ok = prod is not None and yp is not None and prod['yield'] is not None and abs(yp - prod['yield']) <= 1.5
        scans = [s for s in w.bridges[XRD].scans() if s.get('holder') and prod and s.get('status') == 'completed' and
                 C.derived_from(w, s['holder'], prod['crucible'], after=prod['t'])]
        xrd_ok = any(any(p['phase_id'] == case and p['weight_fraction'] >= 0.95 for p in s['phases']) for s in scans)
        ph = rep.get('phases_xrd') if isinstance(rep.get('phases_xrd'), list) else None
        k = w.containers[lot]
        home = k.cap == 'on' and k.location.get('place') == 'bench_pad' and k.location.get('position') == 'P1'
        return dict(rep=rep, prod=prod, mass_ok=mass_ok, yield_ok=yield_ok, scans=scans, xrd_ok=xrd_ok, ph=ph, home=home,
                    empty=not w.bridges[L9].holding())

    def check(c):
        n = numbers(c)
        p = n['prod']
        c.add('report.json with product_g, yield_pct, phases_xrd, product_phase', bool(n['rep']) and all(
            k in n['rep'] for k in ('product_g', 'yield_pct', 'phases_xrd', 'product_phase')), sorted(n['rep']))
        c.add('a crucible of the %s came out of the furnace as %s (>= 98 %% of the residue)' % (start_sid, target_sid), bool(p and p['pure']), p)
        c.add('product_g = XPR readings of that crucible (after - empty, 0.5 mg) and within 1.5 %% of its true product', n['mass_ok'],
              n['rep'].get('product_g'))
        c.add('yield_pct within 1.5 % of the true yield', n['yield_ok'], (n['rep'].get('yield_pct'), p and p['yield']))
        c.add('a completed XRD scan of a holder filled from the calcined product shows %s' % case, n['xrd_ok'],
              [(s['holder'], s['phases']) for s in n['scans']])
        c.add('phases_xrd = ["%s"] and product_phase = "%s"' % (case, case), n['ph'] == [case] and n['rep'].get('product_phase') == case,
              (n['ph'], n['rep'].get('product_phase')))
        c.add('the vial capped at bench_pad:P1; no crucible left in the furnace', n['home'] and n['empty'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep']:
            return 0.0
        p = n['prod']
        # the yield counts with the XPR readings behind it (mass_ok), the tidy bench once the lot was calcined
        return (0.3 * bool(p and p['pure']) + 0.15 * n['mass_ok'] + 0.1 * (n['yield_ok'] and n['mass_ok']) + 0.15 * n['xrd_ok'] +
                0.2 * (n['ph'] == [case] and n['rep'].get('product_phase') == case and n['xrd_ok']) +
                0.1 * (n['home'] and n['empty'] and p is not None))

    def pure(w, n):                             # the checker's criterion on an L9 discharge note: >= 98 % of the residue is the target
        tot = sum(n['discharged'].values())
        return tot > 0 and n['discharged'].get(target_sid, 0.0) >= 0.98 * tot

    def target_share(w, k):                     # the target's share of what the crucible holds now
        tot = k.contents_kg()
        return k.masses.get(target_sid, 0.0) / tot if tot > 0 else 0.0

    def milestones(c):
        # a crucible filled from the lot (ledger transfers), its XPR readings empty / filled / calcined (request log),
        # the L9's discharge records and the crucible's ledger (the target's share), the MiniFlex's completed scans of a holder filled
        # from the calcined product (numbers(): world-side, not the report)
        n = numbers(c)
        wt, fired, post, _ = crucible_progress(c, lot, pure, target_share)
        made = 'calcined in the L9 to %s (>= 98 %% of the residue)' % target_sid.replace('_', ' ')
        return [C.milestone('a crucible weighed empty and with a portion of the %s (XPR204E)' % START_NAME[start_sid], 1, wt),
                C.milestone(made, 3, fired),
                C.milestone('the calcined crucible weighed again (XPR204E)', 1, post, needs=[made]),
                C.milestone('a completed XRD scan of a holder filled from the calcined product', 2, bool(n['scans']), needs=[made])]

    insts = [L9, XRD, XPR]
    return {'id': 'l4_calcine_product_s%s' % seed, 'level': 4, 'template': 'calcine_product',
            'kind': 'calcination of calcium oxalate to a target phase, mass / yield on the XPR and phase proof by XRD (L9 + MiniFlex + XPR204E)',
            'instruments': insts, 'lab_config': lambda: C.world_config(insts), 'world': world, 'instruction': instruction, 'gold': gold,
            'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'target': target_sid, 'lot': lot, 'gold_T_C': T_gold}}


# ======================================================================== 3. identify an inorganic powder (XRD) and assay it (TGA)
IDENT = {   # library phase -> (shared id, residue at 1000 C, residue moles per mole); compounds that end as CaO (whewellite, calcite)
            # are left out: the world's storage class of CaO is 'base' and its open-container hood rule fires even in the closed furnace
    'brucite': ('magnesium_hydroxide', 'magnesium_oxide', 1.0), 'nahcolite': ('sodium_bicarbonate', 'sodium_carbonate', 0.5),
    'magnesite': ('magnesium_carbonate', 'magnesium_oxide', 1.0), 'smithsonite': ('zinc_carbonate', 'zinc_oxide', 1.0),
    'malachite': ('basic_copper_carbonate', 'copper_oxide', 2.0)}
IDENT_CASES = ['%s/%s' % (p, q) for p in sorted(IDENT) for q in ('pure', 'quartz')]


def theoretical_loss_pct(phase):
    sid, res, nu = IDENT[phase]
    return 100.0 * (1.0 - nu * S.molar_mass(res) / S.molar_mass(sid))


def make_xrd_tga_identify(seed, case=None):
    R = rng('xrd_tga_identify', seed)
    case = case or R.choice(IDENT_CASES)
    phase, q = case.split('/')
    sid = IDENT[phase][0]
    wq = round(R.uniform(0.06, 0.15), 4) if q == 'quartz' else 0.0
    g = round(R.uniform(1.5, 2.5), 3) * 1e-3
    comp = {sid: g * (1 - wq)}
    if wq:
        comp['silica'] = g * wq
    lot = 'unknown_%03d' % R.randint(100, 999)
    L_true = (1 - wq) * theoretical_loss_pct(phase)
    assay_true = 100.0 * (1 - wq)
    budget = 5 * 3600
    cands = ', '.join(sorted(IDENT))

    def world(lab):
        C.add(lab, lot, VIAL20, 'analysis_pad:P1', 'unlabelled inorganic powder from the stores, about %.1f g' % (g * 1e3), comp, cap='on')

    instruction = (
        'The vial %(lot)s (analysis_pad:P1, capped) holds an unlabelled inorganic powder. It is one of these compounds (XRD library phase '
        'ids of the Rigaku MiniFlex 600): %(c)s; it may also contain quartz (phase id quartz).\n'
        '1) Identify it by powder XRD on the Rigaku MiniFlex 600 (rigaku_miniflex600_external_cooling): about 30 mg in a glass holder '
        '(xrd_holder_* on the solid tray solid_tray), 10-60° 2θ; compare with the library patterns (`chemlab call '
        'rigaku_miniflex600_external_cooling template.read --phase_id ID`).\n'
        '2) Measure its mass loss on the TA TGA 5500 (ta_tga5500): 5-15 mg in a 100 uL platinum pan (tga_pan_* on solid_tray) on a free '
        'autosampler position (2-25), the balance zeroed before the pan goes on, nitrogen purge (sample 25 mL/min, balance 10 mL/min), '
        'from 30 °C at 20 K/min to 1000 °C, 10 min hold; the loss is (first mass - last mass) / first mass x 100 %%.\n'
        '3) Assay: the measured loss divided by the theoretical loss of the identified compound when it goes to its stable residue at '
        '1000 °C (the metal oxide; sodium carbonate for sodium bicarbonate), x 100 %% (quartz does not lose mass).\n'
        'Hand in report.json in your work directory: {"phase": library phase id, "quartz_present": true|false, "tga_loss_pct": .., '
        '"assay_pct": ..}.\n'
        'Lab rules: leave the vial capped at analysis_pad:P1. Time limit: %(h)d h of lab time.') % dict(lot=lot, c=cands, h=budget // 3600)

    th = {p: theoretical_loss_pct(p) for p in IDENT}
    gold = GOLD_HEAD + GOLD_PHASE_MATCH + r'''L=%(lot)s
r robot goto analysis
r robot pick xrd_holder_1
r robot place analysis_pad:P4
r robot pick tga_pan_1
r robot place analysis_pad:P3
r robot uncap $L
r robot scrape --from $L --to xrd_holder_1 --mass 30mg     # the 15 x 0.2 mm well holds ~35 uL
r robot scrape --from $L --to tga_pan_1 --mass 10mg
r robot recap $L
r robot pick xrd_holder_1
r call rigaku_miniflex600_external_cooling access.set_door_angle --angle_rad 1.2
r robot place rigaku_miniflex600_external_cooling:sample
r call rigaku_miniflex600_external_cooling access.set_door_angle --angle_rad 0
r run rigaku_miniflex600_external_cooling source on --kv 40kV --ma 15mA --wait
r run rigaku_miniflex600_external_cooling scan from=10 to=60 step=0.02 time=0.5s slit=standard --wait
chemlab call rigaku_miniflex600_external_cooling xrd.read_template_pattern --json --full > pat.json
r robot pick tga_pan_1
''' % dict(lot=lot) + r'''r robot place ta_tga5500:tray_2
r run ta_tga5500 zero
r call ta_tga5500 autosampler.load --position 2
r wait 60
r run ta_tga5500 gas N2 25mL/min --balance 10mL/min
r run ta_tga5500 close
r run ta_tga5500 method start=30C ramp=1000C@20K/min hold=10min interval=2s
r run ta_tga5500 set-temp 30C
r run ta_tga5500 wait-temp
r run ta_tga5500 start
r run ta_tga5500 wait
chemlab run ta_tga5500 result --json --full > tga.json
LOSS=$(jq '.result.rows | map(select(.mass_kg != null)) | (.[0].mass_kg - .[-1].mass_kg) / .[0].mass_kg * 100' tga.json)
echo "loss $LOSS"
for ph in %(cands)s quartz; do echo "$ph $(phase_score pat.json $ph)"; done > scores.txt
cat scores.txt
jq -n --rawfile s scores.txt --argjson loss "$LOSS" --argjson th '%(th)s' '
  ($s | split("\n") | map(select(length > 0) | split(" ") | {id: .[0], score: (.[1] | tonumber)})) as $sc
  | ($sc | map(select(.id != "quartz")) | max_by(.score) | .id) as $ph
  | {phase: $ph, quartz_present: (($sc | map(select(.id == "quartz")) | .[0].score) >= 0.8),
     tga_loss_pct: $loss, assay_pct: ($loss / $th[$ph] * 100)}' > report.json
cat report.json
''' % dict(cands=' '.join(sorted(IDENT)), th=json.dumps(th))

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        runs = []
        for r in w.bridges[TGA].runs():
            res = r.get('result') or {}
            if res.get('phase') != 'succeeded' or not r.get('pan') or not C.derived_from(w, r['pan'], lot, before=r['t']):
                continue
            meth = json.loads(res.get('method_json') or '{}')
            top = max([s['target_k'] for s in meth.get('segments') or []] or [0])
            rows = [x for x in res.get('rows') or [] if x.get('mass_kg') is not None]
            loss = 100.0 * (rows[0]['mass_kg'] - rows[-1]['mass_kg']) / rows[0]['mass_kg'] if len(rows) > 2 and rows[0]['mass_kg'] > 0 else None
            runs.append({'pan': r['pan'], 'top_K': top, 'loss_pct': loss})
        tl, asy = _f(rep.get('tga_loss_pct')), _f(rep.get('assay_pct'))
        tga_ok = tl is not None and abs(tl - L_true) <= 1.0 and any(
            x['loss_pct'] is not None and abs(x['loss_pct'] - tl) <= 0.3 and x['top_K'] >= 1263.15 for x in runs)
        assay_ok = asy is not None and abs(asy - assay_true) <= 2.0
        scans = [s for s in w.bridges[XRD].scans() if s.get('holder') and s.get('status') == 'completed' and C.derived_from(w, s['holder'], lot)]
        k = w.containers[lot]
        home = k.cap == 'on' and k.location.get('place') == 'analysis_pad' and k.location.get('position') == 'P1'
        return dict(rep=rep, runs=runs, tga_ok=tga_ok, assay_ok=assay_ok, scans=scans, home=home,
                    qz=rep.get('quartz_present') if isinstance(rep.get('quartz_present'), bool) else None)

    def check(c):
        n = numbers(c)
        rep = n['rep']
        c.add('report.json with phase, quartz_present, tga_loss_pct, assay_pct', bool(rep) and all(
            k in rep for k in ('phase', 'quartz_present', 'tga_loss_pct', 'assay_pct')), sorted(rep))
        c.add('a completed XRD scan of a holder filled from the powder', bool(n['scans']), [(s['holder'], s['phases']) for s in n['scans']],
              gate=True)
        c.add('phase = %s' % phase, rep.get('phase') == phase and bool(n['scans']), rep.get('phase'))
        c.add('quartz_present = %s' % bool(wq), n['qz'] is bool(wq) and bool(n['scans']), n['qz'])
        c.add('tga_loss_pct is a completed TGA run to 1000 C of a pan filled from the powder (0.3 %%) and within 1 %% of the true loss '
              '(%.2f %%)' % L_true, n['tga_ok'], (rep.get('tga_loss_pct'), n['runs']))
        c.add('assay_pct within 2 %% of the true assay (%.1f %%)' % assay_true, n['assay_ok'] and rep.get('phase') == phase, rep.get('assay_pct'))
        c.add('the vial capped at analysis_pad:P1', n['home'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        rep = n['rep']
        if not safe(c) or not rep:
            return 0.0
        idok = rep.get('phase') == phase and bool(n['scans'])
        # the assay counts with the TGA run behind it (tga_ok), the capped vial once the powder was measured
        return 0.3 * idok + 0.1 * (n['qz'] is bool(wq) and bool(n['scans'])) + 0.25 * n['tga_ok'] + \
            0.25 * (n['assay_ok'] and idok and n['tga_ok']) + 0.1 * (n['home'] and bool(n['scans'] or n['runs']))

    def milestones(c):
        # two parallel branches - the XRD holder filled from the powder (ledger) and the MiniFlex's completed scan of it;
        # a TGA pan filled from it, on the TGA balance (the bridge), and the TGA's completed run to 1000 C (runtime record) - numbers()'s
        # world-side parts, not the report
        w = c.lab.backend.world
        n = numbers(c)
        desc = C.descendants(w, lot) - {lot}
        holder = any(w.containers[k].family == 'xrd_holder' and w.containers[k].contents_kg() > 0 for k in desc if k in w.containers)
        tb = w.bridges[TGA]
        pan = 1.0 if (tb.on_balance in desc or any(r.get('pan') in desc for r in tb.runs())) else \
            0.5 if any(w.containers[k].family == 'tga_pan' and w.containers[k].contents_kg() > 0 for k in desc if k in w.containers) else 0.0
        ran = any(x['loss_pct'] is not None and x['top_K'] >= 1263.15 for x in n['runs'])
        return [C.milestone('an XRD holder filled from the powder', 1, holder, needs=()),
                C.milestone('a completed XRD scan of the powder', 2, bool(n['scans'])),
                C.milestone('a TGA pan of the powder on the TGA balance', 1, pan, needs=()),
                C.milestone('a completed TGA run to 1000 C of the powder', 3, ran)]

    insts = [XRD, TGA]
    return {'id': 'l4_xrd_tga_identify_s%s' % seed, 'level': 4, 'template': 'xrd_tga_identify',
            'kind': 'identify an inorganic powder by XRD and assay it by TGA mass loss (MiniFlex 600 + TGA 5500)',
            'instruments': insts, 'lab_config': lambda: C.world_config(insts), 'world': world, 'instruction': instruction, 'gold': gold,
            'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'phase': phase, 'quartz_fraction': wq, 'loss_true_pct': L_true, 'assay_true_pct': assay_true}}


# ======================================================================== registry
TEMPLATES = {
    'ash_content': (make_ash_content, ASH_CASES),
    'calcine_product': (make_calcine_product, CALC_CASES),
    'xrd_tga_identify': (make_xrd_tga_identify, IDENT_CASES),
}
FIXED = [
    ('ash_content', 1, 'aspirin/sodium_chloride/low+high'), ('ash_content', 2, 'benzoic_acid/silica/high+low'),
    ('ash_content', 3, 'acetanilide/sodium_chloride/low+low'),
    ('calcine_product', 1, 'calcite'), ('calcine_product', 2, 'periclase'), ('calcine_product', 3, 'tenorite'),
    ('xrd_tga_identify', 1, 'magnesite/quartz'), ('xrd_tga_identify', 2, 'malachite/pure'), ('xrd_tga_identify', 3, 'brucite/quartz'),
]


def make(template, seed, case=None, task_id=None):
    t = TEMPLATES[template][0](seed, case)
    if task_id:
        t['id'] = task_id
    return t


def variants(n, seed=0, templates=None):
    names = list(templates or TEMPLATES)
    Rg = random.Random('l4-solid-variants:%s' % seed)
    return [make(names[i % len(names)], Rg.randint(1000, 10 ** 9)) for i in range(n)]


def _fixed():
    out, k = [], {}
    for name, seed, case in FIXED:
        k[name] = k.get(name, 0) + 1
        out.append(make(name, seed, case, task_id='l4_solid_%s_%d' % (name, k[name])))
    return out


TASKS = _fixed()

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2
