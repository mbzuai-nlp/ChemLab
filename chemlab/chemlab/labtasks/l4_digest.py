"""Level 4: sample digestion on the bridges of world/bridges_digest.py - the SCP SCIENCE DigiPREP MS
graphite block, the Metrohm 909 UV Digester, the Anton Paar Multiwave 7101 and the BUCHI HydrolEx H-506 - with the METTLER
TOLEDO XPR204E for the weighing and the analysers downstream.

Seeded templates (``make_<name>(seed, case=None)``, the format of l4_liquid / l4_solid):

* ``acid_insoluble`` - acid-insoluble residue (% w/w) of a mineral sample: about 0.5 g weighed into a DigiTUBE (XPR204E, by
  difference on the capped tube), digested with concentrated nitric acid in the DigiPREP MS (hot block, EPA 3050B style), the
  residue washed free of the dissolved salts and the acid by decantation with water, dried in the tube on the block, weighed.
  Cases: what the acid-soluble part is - calcium carbonate (dissolves in cold acid within minutes: the world's template, tau 30 s
  at 25 C), magnesium oxide (tau 300 s at 80 C, q10 1.5: at room temperature an hour leaves about a quarter of it, so the hot block
  matters) or copper turnings (tau 300 s at 80 C); the insoluble part (silica) is 15-55 %.  A sample digested cold or washed
  badly (the nitrates stay in the residue) gives a wrong answer; the acid needed differs (CaCO3 2, MgO 2, Cu 8/3 mol HNO3 per mol:
  0.5 g of a 85 % MgO sample needs about 1.7 mL of 65 % HNO3).  Training instruments only (SCP, METTLER).
* ``uv_organic_sulfur`` - organically bound sulfur of a water sample (mg S/L): sulfate by ion chromatography (Thermo Dionex
  Integrion, world/bridges_chromatography.py) before and after a UV digestion with H2O2 in the Metrohm 909 (the sulfonamide
  mineralises to sulfate; 909 manual: UV digestion as sample preparation for ion chromatography).  Cases: the sulfate and the
  organic sulfur levels (low / mid / high), and a sugar plant's effluent (3-5 g/L sugar, the COD on the label) whose organic load
  uses up the 0.1 mL H2O2 of a clean water (the organics share the oxidant: about half the sulfonamide stays) - the agent must
  add more H2O2 (0.5 mL) or dilute, as the 909 manual says for a larger organic load; measuring only before or only after gives
  the wrong answer.  Training instruments (Metrohm 909 is in the
  digestion class, Thermo in chromatography).
* ``mw_sulfur_ic`` - sulfur content (% w/w) of a powder blend of an organic sulfur compound (sulfanilic acid) with sucrose: about
  0.1 g weighed into a Rack 24 vial (XPR204E, by difference), digested with concentrated nitric acid in the Anton Paar Multiwave 7101
  (the S ends as sulfuric acid: world/digestion.py), made up to the 50 mL mark of a DigiTUBE (robot fill-to-mark, Class A), diluted
  in the hood, sulfate by IC.  Cases: the compound's share (3.5-17 % S); too little acid or a programme below the class onset
  (150 C for N-containing organics) leaves it undigested.  Training instruments (Anton Paar, Thermo, METTLER).
* ``hydrolysis_fat`` (test-only: BUCHI is a held-out maker) - fat (% w/w) of a model food (tripalmitin, glucose, salt) the
  Weibull-Stoldt way by weight: about 2 g boiled with 4 M HCl and Celite in a hydrolysis vessel on the HydrolEx H-506, the
  hydrolysate filtered through a fritted sample tube with quartz sand under a Celite layer (the fat stays on the Celite, the sugar
  and salt go with the filtrate), rinsed until the filtrate is neutral, dried in the BINDER FD 56 to constant mass, weighed (the tube
  gains fat + the Celite put in).  Cases: lean / medium / fatty (8-50 % fat).  No Celite bed (the fat passes the frit), no rinse
  (salt and acid stay), drying too short (water stays) or forgetting the Celite mass give a wrong answer.
* ``pd_residue`` (test-only: the Shimadzu ICPMS-2030 is in the held-out quant_analyzer class) - residual palladium (ug/g) in a crude
  Suzuki product (biphenyl with Pd fines): 0.1-0.2 g weighed into a Rack 24 vial, digested with 3 mL HNO3 + 1 mL HCl in the
  Multiwave 7101 (the Pd is freed with the organic host and dissolves as the chloro complex), made up to the 50 mL mark of a
  DigiTUBE, Pd by ICP-MS against a 10-100 ug/L calibration from the lab's working standard.  Cases: trace (10-25 ug/g: measured
  as is) and high (150-300 ug/g: the digest is above the calibration and must be diluted, e.g. 1+19).  A programme below the class onset
  leaves the Pd locked in the organic; an undiluted high digest reads outside the calibration.

Checkers read the truth: the robot's transfers (what went into which vessel), the vessels' ledgers and digestion records
(world/digestion.record), the bridges' run records, the balance readings of the request log (l4_workflows.readings), the IC
bridge's injection notes and the agent's report file.  ``score`` is 0 on a safety event or spill and without a report; the answer
counts only when it was measured (weighings / IC injections / ICP-MS readings of the sample in the request log), so a guessed
report scores 0.
"""
import math
import random

from ..world import bridges_digest as BD
from ..world import substances as S
from ..world.robot import POUR_REL_SD
from . import acid_working as AW
from . import common as C
from .l4_workflows import GOLD_HEAD, common_checks, readings, safe, stays

XPR, DP, UV, MW, IC = 'mt_xpr204e', 'scp_digiprepms', 'metrohm_909uv', 'multiwave_7101', 'thermo_dionexintegrion'
BOTTLE100 = 'labware.duran_gl45_100ml_clear'
BOTTLE250 = 'labware.duran_gl45_250ml_clear'
BOTTLE500 = 'labware.duran_gl45_500ml_clear'
HS_VIAL = 'labware.agilent_hs_vial_20ml'
BEAKER = 'labutopia.beaker_250ml'
NAMES = {'calcium_carbonate': 'calcium carbonate', 'magnesium_oxide': 'magnesium oxide', 'copper': 'copper', 'silica': 'silica'}


def rng(name, seed):
    return random.Random('l4digest:%s:%s' % (name, seed))


def _f(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def lab_config(instruments):
    return C.world_config(list(instruments))


GOLD_FUNCS = r'''rq() { echo "+ chemlab $*" >&2; chemlab "$@" >&2; }
# the held container onto the XPR204E (robot at the bench): prints its gross mass in g, holds it again afterwards
weigh() {
  rq run mt_xpr204e power on
  rq run mt_xpr204e door open
  rq robot place mt_xpr204e:pan
  rq run mt_xpr204e door close
  chemlab run mt_xpr204e weigh --stable --json > w.json
  jq '.gross_kg * 1000' w.json
  rq run mt_xpr204e door open
  rq robot pick $1
  rq run mt_xpr204e door close
}
'''


def scraped_into(w, src, dst):
    """kg per substance the robot moved from container src into dst (spatula transfers)."""
    out = {}
    for a in w.robot.actions:
        d = a['detail']
        if a['verb'] == 'scrape' and d.get('from') == src and d.get('to') == dst and isinstance(d.get('moved_kg'), dict):
            for sid, kg in d['moved_kg'].items():
                out[sid] = out.get(sid, 0.0) + kg
    return out


# ------------------------------------------------------------------ milestone helpers (the progress the training reward reads)
def into(w, cid, verbs=('pipette', 'pour', 'scrape', 'fill-to-mark')):
    """[(t, verb, from, {sid: kg})] of the robot's transfers into container cid, oldest first (robot action log)."""
    out = []
    for a in w.robot.actions:
        d = a['detail']
        if cid is not None and a['verb'] in verbs and d.get('to') == cid:
            kg = d.get('delivered_kg') if isinstance(d.get('delivered_kg'), dict) else d.get('moved_kg')
            out.append((a['t'], a['verb'], d.get('from'), dict(kg) if isinstance(kg, dict) else {}))
    return out


def weighed_around(c, cid, t_first, t_last, t_next=None):
    """(tare, filled): container cid read alone on a balance pan before lab time t_first (empty) and after t_last, before t_next
    (with what went in) - the two readings of a weighing by difference (request log)."""
    rd = [r['t'] for r in readings(c, cid) if r['gross_kg'] is not None] if cid else []
    return (t_first is not None and any(t < t_first for t in rd),
            t_last is not None and any(t > t_last and (t_next is None or t < t_next) for t in rd))


def log_progress(x, ref, goal):
    """0..1 on a log scale as an amount x falls from ref to goal (1 at or below goal)."""
    if x <= goal:
        return 1.0
    if ref <= goal or x >= ref:
        return 0.0
    return math.log(ref / x) / math.log(ref / goal)


def made_from(w, src, diluent):
    """Containers the robot filled both from src and from diluent (standards made by dilution), sorted."""
    tr = C.transfers(w)
    a = {to for _, _, frm, to, kg in tr if frm == src and to and kg}
    b = {to for _, _, frm, to, kg in tr if frm == diluent and to and kg}
    return sorted((a & b) - {src, diluent})


def filled_to_mark(w, root, after=None):
    """True when the robot filled a container holding matter from root (after lab time ``after``) to a mark."""
    for a in w.robot.actions:
        d = a['detail']
        if a['verb'] == 'fill-to-mark' and d.get('to') and (after is None or a['t'] >= after) and \
                C.derived_from(w, d['to'], root, after=after, before=a['t']):
            return True
    return False


# ======================================================================== 1. acid-insoluble residue (DigiPREP + XPR204E)
INS_CASES = ['carbonate', 'oxide', 'metal']
INS_SOLUBLE = {'carbonate': 'calcium_carbonate', 'oxide': 'magnesium_oxide', 'metal': 'copper'}
INS_REL_TOL = 0.04            # 4 % of the value (weighings 0.1 mg on ~0.1-0.3 g, decantation leaves traces)
INS_ABS_TOL_PCT = 0.5
INS_HNO3_PER_MOL = {'calcium_carbonate': 2.0, 'magnesium_oxide': 2.0, 'copper': 8.0 / 3.0}   # mol HNO3 per mol (module doc)


def make_acid_insoluble(seed, case=None):
    R = rng('acid_insoluble', seed)
    case = case or R.choice(INS_CASES)
    sol = INS_SOLUBLE[case]
    f_ins = round(R.uniform(0.15, 0.55), 3)
    smp, water, waste = 'mineral_sample', 'water_di', 'waste_beaker'
    total = 3.0e-3
    budget = 6 * 3600

    def world(lab):
        C.add(lab, smp, HS_VIAL, 'hood_pad:P2', 'mineral sample (powder, about 3 g): acid-insoluble residue to be determined',
              {'silica': total * f_ins, sol: total * (1 - f_ins)}, cap='on')
        C.add(lab, water, BOTTLE500, 'hood_pad:P4', 'deionised water, 450 mL', {'water': 0.450}, cap='on')
        C.add(lab, waste, BEAKER, 'hood_pad:P5', 'acid waste beaker (empty)', {})
        AW.add(lab, 'hno3_65_1l', 5.0)        # the acid comes from a 100 mL working bottle in the acids cabinet (labtasks/acid_working.py)

    instruction = (
        'Determine the acid-insoluble residue (%% w/w) of the mineral sample %(s)s (capped vial, hood_pad:P2).  Digest about 0.5 g in '
        'a 50 mL DigiTUBE (digest_rack, beside the fume hood, outside it) with concentrated nitric acid (hno3_65_100ml, acids cabinet) in the SCP SCIENCE '
        'DigiPREP MS graphite block (scp_digiprepms, fume hood) at about 95 degC for at least 30 min, wash the insoluble residue free '
        'of the dissolved salts and the acid by decantation with deionised water (%(w)s, hood_pad:P4; waste into %(x)s, P5), dry it '
        'in the tube on the block (DigiTUBEs stand at most 115 degC) and weigh it.  All weighings on the METTLER TOLEDO XPR204E '
        '(mt_xpr204e, bench), the tube capped on the pan; the sample mass by difference.  Acid work only in the fume hood.\n'
        'Report: report.json with acid_insoluble_percent, sample_g and residue_g.  Leave the dried tube capped; time limit 6 h of '
        'lab time.') % dict(s=smp, w=water, x=waste)

    gold = GOLD_HEAD + GOLD_FUNCS + r'''T=digitube_1; S=%(s)s; W=%(w)s; X=%(x)s
# ---------------------------------------------------------------- tare the capped tube, weigh the sample in by difference
rq robot goto fume_hood
rq robot pick $T
rq robot goto bench
M0=$(weigh $T)
rq robot goto fume_hood
rq robot place hood_pad:P1
rq robot uncap $T
rq robot uncap $S
rq robot scrape --from $S --to $T --mass 500mg
rq robot recap $S
rq robot recap $T
rq robot pick $T
rq robot goto bench
M1=$(weigh $T)
rq robot goto fume_hood
rq robot place hood_pad:P1
# ---------------------------------------------------------------- 5 mL of 65 %% HNO3
rq robot goto storage
rq robot pick hno3_65_100ml
rq robot goto fume_hood
rq robot place hood_pad:P3
rq robot uncap hno3_65_100ml
rq robot uncap $T
rq robot pipette --from hno3_65_100ml --to $T --volume 5mL
rq robot recap hno3_65_100ml
rq robot pick hno3_65_100ml
rq robot goto storage
rq robot place acids_cabinet:A:S2-04
rq robot goto fume_hood
# ---------------------------------------------------------------- digest open (no cap: gases) at 95 C, 45 min
rq robot pick $T
rq robot place scp_digiprepms:pos_1
rq run scp_digiprepms power on
rq run scp_digiprepms method temp=95C ramp=10min hold=45min
J=$(chemlab run scp_digiprepms start --json | jq -r .job)
rq wait $J --max 3h
rq robot pick $T
rq robot place hood_pad:P1
rq wait 10min
# ---------------------------------------------------------------- wash by decantation: settle, pour off most of the liquid, 5 x 20 mL water
# (round 5 the fifth wash since the 65 %% stock has its real density - 4.5 g HNO3 per 5 mL, non-volatile in the world)
rq robot uncap $W
rq robot pick $T
rq robot pour --to $X --volume 4mL
rq robot place hood_pad:P1
for k in 1 2 3 4 5; do
  rq robot pick $W
  rq robot fill-to-mark $T --mark 25mL
  rq robot place hood_pad:P4
  rq robot swirl $T
  rq wait 10min
  rq robot pick $T
  rq robot pour --to $X --volume 21mL
  rq robot place hood_pad:P1
done
rq robot recap $W
# ---------------------------------------------------------------- dry the residue in the tube on the block (110 C), cool, weigh
rq robot pick $T
rq robot place scp_digiprepms:pos_1
rq run scp_digiprepms method temp=110C ramp=5min hold=90min
J=$(chemlab run scp_digiprepms start --json | jq -r .job)
rq wait $J --max 3h
rq run scp_digiprepms power off
rq wait 20min
rq robot pick $T
rq robot place hood_pad:P1
rq wait 10min
rq robot recap $T
rq robot pick $T
rq robot goto bench
M2=$(weigh $T)
rq robot goto fume_hood
rq robot place hood_pad:P1
jq -n --argjson m0 "$M0" --argjson m1 "$M1" --argjson m2 "$M2" \
  '{sample_g: ($m1 - $m0), residue_g: ($m2 - $m0), acid_insoluble_percent: (($m2 - $m0) / ($m1 - $m0) * 100)}' > report.json
cat report.json
''' % dict(s=smp, w=water, x=waste)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        b = w.bridges.get(DP)
        tubes = sorted({to for t, verb, frm, to, kg in C.transfers(w) if verb == 'scrape' and frm == smp and to})
        best = None
        for tid in tubes:
            k = w.containers.get(tid)
            if k is None:
                continue
            got = scraped_into(w, smp, tid)
            m_s = sum(got.values())
            if m_s <= 0:
                continue
            truth_pct = 100.0 * got.get('silica', 0.0) / m_s
            # digested hot: the tube stood in the block during a run whose block reached >= 90 C
            runs = [r for r in (b.runs if b else []) if tid in r.get('tubes', []) and (r.get('max_block_K') or 0) >= 363.15]
            sol_left = sum(m for sid, m in k.masses.items() if sid == sol)
            other = sum(m for sid, m in k.masses.items() if sid not in ('silica',) and S.ledger_phase(sid, k.temperature_K) != 'gas')
            rd = [r for r in readings(c, tid) if r['gross_kg'] is not None]
            # the residue weighed after the digestion (a reading of the tube after the hot run ended) - two readings before it
            # (empty, with the sample) let a remembered percentage pass without any digestion
            t_dig = max(((r.get('t_end') or r.get('t_start') or 0.0) for r in runs), default=None)
            after = [r for r in rd if t_dig is not None and r['t'] > t_dig]
            cand = dict(tube=tid, sample_g=m_s * 1e3, truth_pct=truth_pct, digested=bool(runs), sol_left_mg=sol_left * 1e6,
                        other_mg=other * 1e6, n_readings=len(rd), residue_ledger_g=sum(k.masses.values()) * 1e3, n_after=len(after))
            if best is None or cand['digested']:
                best = cand
        best = best or {}
        pct, sg, rg = _f(rep.get('acid_insoluble_percent')), _f(rep.get('sample_g')), _f(rep.get('residue_g'))
        tp = best.get('truth_pct')
        # measured, not guessed: the tube weighed alone on the pan at least twice (empty / with residue)
        ok_pct = (pct is not None and tp is not None and abs(pct - tp) <= max(INS_REL_TOL * tp, INS_ABS_TOL_PCT)
                  and best.get('n_readings', 0) >= 2 and best.get('n_after', 0) >= 1)
        ok_sample = sg is not None and best.get('sample_g') is not None and abs(sg - best['sample_g']) <= 0.002
        clean = best and best['other_mg'] <= 1.0                       # nothing but silica left (dissolved, washed, dried) within 1 mg
        capped = bool(best) and w.containers[best['tube']].cap == 'on'
        return dict(rep=rep, best=best, ok_pct=ok_pct, ok_sample=ok_sample, clean=clean, capped=capped, pct=pct, sg=sg, rg=rg)

    def check(c):
        n = numbers(c)
        b = n['best']
        c.add('report.json with acid_insoluble_percent, sample_g, residue_g',
              all(k in n['rep'] for k in ('acid_insoluble_percent', 'sample_g', 'residue_g')), sorted(n['rep']))
        c.add('sample weighed into a DigiTUBE and digested in the DigiPREP (block >= 90 C)', bool(b.get('digested')), b, gate=True)
        c.add('sample_g = the mass that went into the tube (2 mg)', n['ok_sample'], (n['sg'], b.get('sample_g')))
        c.add('the residue is clean silica: soluble part dissolved, salts and acid washed out, dry (<= 1 mg else in the tube)',
              bool(n['clean']), (b.get('sol_left_mg'), b.get('other_mg')))
        c.add('acid_insoluble_percent within 4 %% (or 0.5 %% abs) of the sample\'s true silica share (%s)' % (
            '%.2f %%' % b['truth_pct'] if b.get('truth_pct') is not None else '?'), n['ok_pct'], n['pct'])
        c.add('the dried tube is capped', n['capped'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep']:
            return 0.0
        return round(0.5 * n['ok_pct'] + 0.15 * n['ok_sample'] + 0.15 * bool(n['clean']) + 0.1 * bool(n['best'].get('digested'))
                     + 0.1 * n['capped'], 4)

    def milestones(c):
        w = c.lab.backend.world
        n = numbers(c)
        b = n['best']
        tid = b.get('tube')
        k = w.containers.get(tid) if tid else None
        got = scraped_into(w, smp, tid) if k is not None else {}
        si0, sol0 = got.get('silica', 0.0), got.get(sol, 0.0)
        kept = k.mass('silica') / si0 if si0 > 0 else 0.0                       # the silica still in the tube (not decanted away)
        ins = into(w, tid)
        t_s = [t for t, verb, frm, _ in ins if verb == 'scrape' and frm == smp]
        acid = [(t, kg) for t, _, _, kg in ins if kg.get('nitric_acid', 0.0) > 0]
        tare, filled = weighed_around(c, tid, t_s[0] if t_s else None, t_s[-1] if t_s else None, acid[0][0] if acid else None)
        n_need = INS_HNO3_PER_MOL[sol] * sol0 / S.molar_mass(sol)
        n_acid = sum(kg['nitric_acid'] for _, kg in acid) / S.molar_mass('nitric_acid')
        sol_left = k.mass(sol) if k is not None else 0.0
        dissolved = (1.0 if sol_left * 1e6 <= 1.0 else 1.0 - sol_left / sol0) if sol0 > 0 else 0.0
        hot = bool(b.get('digested'))
        salts = sum(m for sid, m in k.masses.items() if sid not in ('silica', 'water')
                    and S.ledger_phase(sid, k.temperature_K) != 'gas') if k is not None else 0.0
        ref = sol0 + sum(m for _, kg in acid for sid, m in kg.items() if sid != 'water')   # soluble part + acid that went in
        m_in, m_w, m_dry = 'sample in a DigiTUBE', 'tube weighed empty and with the sample (by difference)', \
            'residue dried in the tube: nothing but silica (<= 1 mg else)'
        return [C.milestone(m_in, 1, kept / (1.0 - INS_REL_TOL), met=kept >= 1.0 - INS_REL_TOL, needs=()),
                C.milestone(m_w, 1, 0.5 * tare + 0.5 * filled),
                C.milestone('nitric acid on the sample (enough for its acid-soluble part)', 1, n_acid / n_need if n_need > 0 else 0.0,
                            needs=[m_in]),
                C.milestone('digested hot in the DigiPREP: the acid-soluble part dissolved', 2, dissolved * (1.0 if hot else 0.5),
                            met=hot and sol0 > 0 and sol_left * 1e6 <= 1.0),
                C.milestone('residue washed free of the dissolved salts and the acid', 2, log_progress(salts * 1e6, ref * 1e6, 1.0)
                            if ref > 0 else 0.0),
                C.milestone(m_dry, 1.5, bool(n['clean'])),
                C.milestone('dried residue weighed on the XPR204E, tube capped', 1.5,
                            (b.get('n_after', 0) >= 1) * (1.0 if n['capped'] else 0.5), needs=[m_dry, m_w])]

    return {'id': 'l4_acid_insoluble_s%s' % seed, 'level': 4, 'template': 'acid_insoluble',
            'kind': 'acid-insoluble residue: weigh into a DigiTUBE (XPR), HNO3 digestion in the DigiPREP MS, decantation washing, '
                    'drying on the block, weigh',
            'instruments': [DP, XPR], 'lab_config': lambda: lab_config([DP, XPR]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'soluble': sol, 'silica_fraction': f_ins}}


# ======================================================================== 2. organic sulfur of a water sample (909 UV + IC Integrion)
UVS_CASES = ['low', 'mid', 'high', 'effluent']          # organic sulfur bands (mg S/L); effluent: a sugar plant's, high organic load
UVS_BANDS = {'low': (1.5, 3.0), 'mid': (3.0, 6.0), 'high': (6.0, 10.0), 'effluent': (3.0, 6.0)}
UVS_EFFLUENT_GLUCOSE = (3.0, 5.0)                       # g/L sugar (COD 3.2-5.3 g O2/L: sugar / dairy effluents, assumption);
#   0.1 mL 30 % H2O2 (2 mmol e-) oxidises about 15 mg glucose (24 e- per C6H12O6), i.e. 1.5 g/L in 10 mL: the 909 manual's
#   "low organic load" dose is too little here; 0.5 mL (10 mmol e-) is enough for 5 g/L (909 manual p.26-27: reagent volumes
#   adjusted / H2O2 topped off for samples with a larger organic load)
COD_PER_GLUCOSE = 192.0 / 180.16                        # g O2 per g glucose (C6H12O6 + 6 O2)
UVS_SULFATE = (10.0, 40.0)                              # inorganic sulfate, mg SO4/L
UVS_ORG = 'sulfanilamide'                               # 4-aminobenzenesulfonamide C6H8N2O2S, a sulfonamide (water-soluble)
M_S, M_SO4 = 32.06, 96.06                               # g/mol (IUPAC 2013 / CIAAW: S 32.06, O 15.999)
UVS_REL_TOL = 0.10                                      # 10 % of the organic sulfur (two IC results by difference)
UVS_ABS_TOL = 0.3                                       # mg S/L
UVS_SO4_REL_TOL = 0.05
UV_VESSEL = 'labware.metrohm_quartz_vessel_12ml'        # the 909's quartz vessels (uv_vessel_1 ... 12)


def uv_runs(w):
    b = w.bridges.get(UV)
    return list(b.runs) if b else []


def ic_runs(w):
    b = w.bridges.get(IC)
    return [r for r in (b.runs() if b and hasattr(b, 'runs') else []) if r.get('phase') == 'succeeded']


UVS_HOLDER_AT = 'analysis_pad:P6'                      # where the 909's sample holder stands at the start (the task's own item)
UV_WATER_ML = 10.0                                      # distilled water in each vessel of the holder at the start (as the 909's demonstration set)
UVS_VIAL = ('turbiscan_vial_1', 'labware.microtrac_turbiscan_vial_20ml', 'analysis_drawer:D15')


def make_uv_organic_sulfur(seed, case=None):
    R = rng('uv_organic_sulfur', seed)
    case = case or R.choice(UVS_CASES)
    s_org = round(R.uniform(*UVS_BANDS[case]), 2)       # mg S/L, organically bound (the sulfonamide)
    so4 = round(R.uniform(*UVS_SULFATE), 1)             # mg SO4/L, inorganic
    glc = round(R.uniform(*UVS_EFFLUENT_GLUCOSE), 2) if case == 'effluent' else 0.0     # g/L glucose (organic load)
    smp, std, wat, waste = ('plant_effluent' if glc else 'river_water'), 'std_sulfate_1000', 'water_ic', 'waste_beaker'
    v_h2o2 = '0.5' if glc else '0.1'                    # mL 30 % H2O2 on 10 mL (gold)
    what = ('effluent of a sugar plant (80 mL; organic load: COD about %.0f g O2/L)' % (COD_PER_GLUCOSE * glc) if glc
            else 'river water sample (80 mL)')
    vol_l = 0.080
    budget = 5 * 3600

    def world(lab):
        m_org = s_org * vol_l * 1e-6 / (M_S * 1e-3) * S.molar_mass(UVS_ORG)              # kg of sulfonamide
        m_na2so4 = so4 * vol_l * 1e-6 / (M_SO4 * 1e-3) * S.molar_mass('sodium_sulfate')
        m_glc = glc * vol_l * 1e-3                                                           # kg of sugar (effluent)
        # water: 80 mL less the solutes' volume (glucose about 0.62 mL/g in water - assumption, its partial specific volume)
        masses = {'water': vol_l * 0.998 - m_org - m_na2so4 - m_glc * 0.6, UVS_ORG: m_org, 'sodium_sulfate': m_na2so4}
        if m_glc:
            masses['glucose'] = m_glc
        c = C.add(lab, smp, BOTTLE100, 'analysis_pad:P1', what + ': organically bound sulfur to be determined', masses, cap='on')
        c.info['dissolved'] = {'sodium_sulfate', 'glucose'} if m_glc else {'sodium_sulfate'}
        kg = 0.050
        m_std = 1000.0 * 1e-6 * kg / (M_SO4 * 1e-3) * S.molar_mass('sodium_sulfate')
        c = C.add(lab, std, BOTTLE100, 'analysis_pad:P2', 'IC standard: sulfate 1000 mg/L (as sodium sulfate in water), 50 mL, certified',
                  {'water': kg - m_std, 'sodium_sulfate': m_std}, cap='on')
        c.info['dissolved'] = {'sodium_sulfate'}
        C.add(lab, wat, BOTTLE250, 'analysis_pad:P3', 'deionised water (18 MOhm cm), 200 mL', {'water': 0.2}, cap='on')
        C.add(lab, waste, BEAKER, 'analysis_pad:P5', 'waste beaker (empty)', {})
        # a clean 20 mL glass vial in the analytical drawer - the embodied
        # gold pipettes the digest into it from the narrow quartz vessel, which no syringe stand can serve, and draws the syringe there
        C.add(lab, UVS_VIAL[0], UVS_VIAL[1], UVS_VIAL[2], 'clean, empty 20 mL glass vial (Microtrac Turbiscan vial, no cap)', {})
        # the 909's sample holder (6.2041.240) stands on the bench with its twelve vessels, each holding
        # 10 mL of distilled water (manual p.27: a fully filled holder, distilled water in the unused vessels); it goes into the wet end whole
        # and comes out whole after the digestion (p.17, p.28) - world/bridges_uv909_holder.py
        from ..world import bridges_uv909_holder as _UH
        if _UH.FLAG:
            w = lab.backend.world
            _UH.take_out_to(w, UVS_HOLDER_AT)
            for _p, _v in _UH.riders(w):
                _v.masses = {'water': UV_WATER_ML * 1e-6 * (S.density('water') or 998.0)}
                _v.label = 'quartz sample vessel (6.2414.000), %g mL distilled water, PTFE stopper on' % UV_WATER_ML

    instruction = (
        'Determine the organically bound sulfur (mg S/L) of the %(what)s %(s)s (analysis_pad:P1): the sulfate the sample '
        'holds as such, and the sulfur its dissolved organic sulfur compound holds, which a UV digestion with hydrogen peroxide turns into '
        'sulfate.  Use the Metrohm 909 UV Digester (metrohm_909uv, analytical room; its sample holder uv909_sample_holder (Metrohm 6.2041.240) '
        'stands on analysis_pad P6 with its 12 quartz vessels, each holding 10 mL of distilled water: it goes into the wet end whole and fully filled, '
        'and comes out whole after the digestion; 10 mL of sample in a vessel with 30 %% H2O2 (h2o2_30_500ml, oxidizers cabinet): 0.1 mL for a water of '
        'low organic load, more for a larger organic load (909 manual: the H2O2 must not run out before the organic matter is '
        'gone); at least 60 min at 90 degC) and the Thermo Dionex Integrion ion chromatograph (thermo_dionexintegrion, analytical room; AS18 column, KOH '
        'eluent; inject by hand with a 2 mL Luer syringe from analysis_drawer at its injection port) calibrated for sulfate with '
        'standards you make from the certified sulfate standard %(std)s (P2) and deionised water %(w)s (P3); waste into %(x)s (P5).  '
        'Dilute aqueous solutions may be taken as 1 g/mL; correct for what you add to the sample.\n'
        'Report: report.json with sulfate_before_mg_l (the sample as received), sulfate_after_mg_l (the digest as injected) and '
        'organic_sulfur_mg_l (in the sample, mg S/L).  Recap the bottles; time limit 5 h of lab time.'
    ) % dict(s=smp, std=std, w=wat, x=waste, what=what)

    gold = GOLD_HEAD + r'''IC=thermo_dionexintegrion; S=%(s)s; SS=%(std)s; W=%(w)s; X=%(x)s; V=uv_vessel_1; VH=%(vh)s
rq() { echo "+ chemlab $*" >&2; chemlab "$@" >&2; }
# ---------------------------------------------------------------- two sulfate standards (10 and 50 mg/L) in 15 mL tubes
rq robot goto storage
rq robot pick tube_15ml_1
rq robot goto analysis
rq robot place chrom_tray:C7
rq robot goto storage
rq robot pick tube_15ml_2
rq robot goto analysis
rq robot place chrom_tray:C8
for k in tube_15ml_1 tube_15ml_2 $SS $W $S; do rq robot uncap $k; done
rq robot pipette --from $SS --to tube_15ml_1 --volume 0.1mL
rq robot pipette --from $W --to tube_15ml_1 --volume 9.9mL
rq robot pipette --from $SS --to tube_15ml_2 --volume 0.5mL
rq robot pipette --from $W --to tube_15ml_2 --volume 9.5mL
CA=10; CB=50
# ---------------------------------------------------------------- the UV digest: 10 mL sample + 0.1 mL 30 %% H2O2, 90 C, 90 min
rq robot pick $V
rq robot place analysis_pad:P6
rq robot uncap $V
rq robot pick $V
rq robot pour --to $X --all
rq robot place analysis_pad:P6
rq robot pipette --from $S --to $V --volume 10mL
rq robot goto storage
rq robot pick h2o2_30_500ml
rq robot goto analysis
rq robot place analysis_pad:P4
rq robot uncap h2o2_30_500ml
rq robot pipette --from h2o2_30_500ml --to $V --volume ${VH}mL
rq robot recap h2o2_30_500ml
rq robot recap $V
rq robot pick $V
rq robot place metrohm_909uv:pos_1
rq run metrohm_909uv close shield
rq wait 2
rq run metrohm_909uv method temp=90C hold=90min
J=$(chemlab run metrohm_909uv start --json | jq -r .job)
# ---------------------------------------------------------------- IC meanwhile: 23 mM KOH, 15 min; standards and the untreated sample
rq run $IC flow off
rq run $IC method run=15min inj=25uL column-temp=30C
rq run $IC method eluent=23mM suppression_current_a=0.06
rq run $IC flow on
inj() {   # $1 source (open, at the analytical station), $2 syringe in analysis_drawer position $3, $4 out file
  rq robot pipette --from $1 --to $2 --volume 1.5mL
  rq call $IC door.set --angle_rad 1.5
  rq robot pick $2
  rq robot place $IC:injection_port
  rq call $IC door.set --angle_rad 0
  rq run $IC flow on
  JOB=$(chemlab run $IC run --json | jq -r .job)
  rq wait $JOB --max 2h
  chemlab run $IC chromatogram --json > $4
  rq call $IC door.set --angle_rad 1.5
  rq robot pick $2
  rq robot place analysis_drawer:$3
  rq call $IC door.set --angle_rad 0
}
inj tube_15ml_1 syringe_2ml_1 D1 a.json
inj tube_15ml_2 syringe_2ml_2 D2 b.json
inj $S syringe_2ml_3 D3 s0.json
rq wait $J --max 3h
rq wait 11min
rq run metrohm_909uv open shield
rq wait 2
rq robot pick $V
rq robot place analysis_pad:P6
rq robot uncap $V
inj $V syringe_2ml_4 D4 s1.json
for k in tube_15ml_1 tube_15ml_2 $SS $W $S $V; do rq robot recap $k; done
# sulfate at 23 mM KOH elutes at about 10.3 min (AS18): the peak nearest 618 s; calibration line through the two standards
jq -n --slurpfile a a.json --slurpfile b b.json --slurpfile s0 s0.json --slurpfile s1 s1.json --argjson ca $CA --argjson cb $CB --argjson vh $VH '
  def pk(f): [f[0].chromatogram.peaks[] | select(((.rt_s - 618) | fabs) < 60)] | sort_by((.rt_s - 618) | fabs) | (.[0].area // 0);
  ((pk($b) - pk($a)) / ($cb - $ca)) as $m | (pk($a) - $m * $ca) as $c0
  | ((pk($s0) - $c0) / $m) as $before | ((pk($s1) - $c0) / $m) as $after
  | {sulfate_before_mg_l: $before, sulfate_after_mg_l: $after,
     organic_sulfur_mg_l: (($after * (10 + $vh) / 10 - $before) * 32.06 / 96.06)}' > report.json
cat report.json
''' % dict(s=smp, std=std, w=wat, x=waste, vh=v_h2o2)
    from . import tube_rack as _TR381  # EB_TUBE_RACK20: the 15 mL tubes / quartz vessel in the analysis 20 mm rack
    gold = _TR381.gold_rack20(gold, [('rq robot place chrom_tray:C7\n', 'rq robot place analysis_tube_rack_20mm:A1\n', 1), ('rq robot place chrom_tray:C8\n', 'rq robot place analysis_tube_rack_20mm:A3\n', 1), ('rq robot place analysis_pad:P6\n', 'rq robot place analysis_tube_rack_20mm:C1\n', 3)])
    from ..world import bridges_uv909_holder as _UH228
    if _UH228.FLAG:     # the vessel goes back into the holder on the bench, the holder into the wet end whole,
        # and after the digestion the holder comes out whole before the vessel is taken out of it (909 manual p.17, p.27, p.28)
        H = _UH228.HOLDER
        for a, b in (('rq robot pick $V\nrq robot place metrohm_909uv:pos_1\n',
                      'rq robot pick $V\nrq robot place %s:pos_1\nrq robot pick %s\nrq robot place metrohm_909uv:%s\n' % (H, H, _UH228.SLOT)),
                     ('rq run metrohm_909uv open shield\nrq wait 2\nrq robot pick $V\n',
                      'rq run metrohm_909uv open shield\nrq wait 2\nrq robot pick %s\nrq robot place %s\nrq robot pick $V\n' % (H, UVS_HOLDER_AT))):
            assert gold.count(a) == 1, a
            gold = gold.replace(a, b)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        uvr = [r for r in uv_runs(w) if r.get('phase') == 'succeeded' and r.get('t_end') is not None]
        icr = ic_runs(w)
        # a vessel with sample matter that went through a completed UV run (60 min or more): the digests
        digests = {}
        for r in uvr:
            if (r['t_end'] - r['t_start']) < 3600.0 - 5:
                continue
            for v in r.get('vessels', []):
                if C.derived_from(w, v, smp, before=r['t_start']):
                    digests.setdefault(v, r['t_end'])
        inj_before = [r for r in icr if r.get('container') and C.derived_from(w, r['container'], smp, before=r['t'])
                      and not any(C.derived_from(w, r['container'], v, after=t_end, before=r['t']) for v, t_end in digests.items())]
        inj_after = [r for r in icr if r.get('container') and any(C.derived_from(w, r['container'], v, after=t_end, before=r['t'])
                                                                  for v, t_end in digests.items())]
        v = w.containers.get(next(iter(sorted(digests)))) if digests else None
        rec = (v.info.get('digest') or {}) if v is not None else {}
        mineralised = (rec.get('destroyed_mol') or {}).get(UVS_ORG, 0.0) > 0
        org_left = v.mass(UVS_ORG) if v is not None else None
        org = _f(rep.get('organic_sulfur_mg_l'))
        before = _f(rep.get('sulfate_before_mg_l'))
        # measured, not guessed: the organic S counts only with IC injections before and after a UV digestion of the sample
        ok_org = (org is not None and abs(org - s_org) <= max(UVS_REL_TOL * s_org, UVS_ABS_TOL)
                  and len(inj_before) >= 1 and len(inj_after) >= 1)
        ok_before = before is not None and abs(before - so4) <= UVS_SO4_REL_TOL * so4 and len(inj_before) >= 1
        caps = all(w.containers[k].cap == 'on' for k in (smp, std, wat))
        return dict(rep=rep, ok_org=ok_org, ok_before=ok_before, n_before=len(inj_before), n_after=len(inj_after), digests=sorted(digests),
                    mineralised=mineralised, org_left=org_left, caps=caps)

    def check(c):
        n = numbers(c)
        c.add('report.json with sulfate_before_mg_l, sulfate_after_mg_l, organic_sulfur_mg_l',
              all(k in n['rep'] for k in ('sulfate_before_mg_l', 'sulfate_after_mg_l', 'organic_sulfur_mg_l')), sorted(n['rep']))
        c.add('the sample UV-digested in the 909 (a completed run of >= 60 min with it)', bool(n['digests']) and n['mineralised'],
              (n['digests'], n['org_left']))
        c.add('the untreated sample injected into the IC', n['n_before'] >= 1, n['n_before'])
        c.add('the digest injected into the IC after the UV run', n['n_after'] >= 1, n['n_after'])
        c.add('sulfate_before within 5 %% of the sample\'s sulfate (%.1f mg/L)' % so4, n['ok_before'], n['rep'].get('sulfate_before_mg_l'))
        c.add('organic_sulfur within 10 %% (or 0.3 mg/L) of the truth (%.2f mg S/L)' % s_org, n['ok_org'], n['rep'].get('organic_sulfur_mg_l'))
        c.add('bottles capped again', n['caps'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not (n['n_before'] or n['n_after']):      # no IC injection of the sample: a guess scores 0
            return 0.0
        return round(0.5 * n['ok_org'] + 0.15 * n['ok_before'] + 0.1 * (n['n_before'] >= 1) + 0.1 * (n['n_after'] >= 1)
                     + 0.1 * (bool(n['digests']) and n['mineralised']) + 0.05 * n['caps'], 4)

    def milestones(c):
        w = c.lab.backend.world
        n = numbers(c)
        made = made_from(w, std, wat)
        icr = ic_runs(w)
        injected = [k for k in made if any(r.get('container') and C.derived_from(w, r['container'], k, before=r['t']) for r in icr)]
        # the digestion vessel: a 909 quartz vessel the robot filled with the sample (and the H2O2)
        ves = 0.0
        for k, cont in w.containers.items():
            if cont.type_id != UV_VESSEL:
                continue
            ins = into(w, k)
            if any(frm == smp and kg for _, _, frm, kg in ins):
                ves = max(ves, 0.5 + 0.5 * any(kg.get('hydrogen_peroxide', 0.0) > 0 for _, _, _, kg in ins))
        share = 0.0
        if n['digests']:
            v = w.containers.get(n['digests'][0])
            gone = ((v.info.get('digest') or {}).get('destroyed_mol') or {}).get(UVS_ORG, 0.0)
            left = v.mass(UVS_ORG) / S.molar_mass(UVS_ORG)
            share = gone / (gone + left) if gone + left > 0 else 0.0
        m_std, m_ves = 'two sulfate standards made from the certified standard', 'sample and H2O2 in a quartz vessel of the 909'
        m_dig = 'sample UV-digested in the 909 (>= 60 min): its organic sulfur mineralised'
        return [C.milestone(m_std, 1, len(made) / 2.0, needs=()),
                C.milestone('the two standards injected into the IC', 1.5, len(injected) / 2.0, needs=[m_std]),
                C.milestone(m_ves, 1, ves, needs=()),
                C.milestone('untreated sample injected into the IC', 1.5, n['n_before'] >= 1, needs=()),
                C.milestone(m_dig, 2, share / (1.0 - UVS_REL_TOL),
                            met=bool(n['digests']) and n['mineralised'] and share >= 1.0 - UVS_REL_TOL, needs=[m_ves]),
                C.milestone('digest injected into the IC after the UV run', 2, n['n_after'] >= 1, needs=[m_dig])]

    return {'id': 'l4_uv_organic_sulfur_s%s' % seed, 'level': 4, 'template': 'uv_organic_sulfur',
            'kind': 'organic sulfur of a water sample: IC sulfate before and after a UV/H2O2 digestion in the Metrohm 909',
            'instruments': [UV, IC, XPR], 'lab_config': lambda: lab_config([UV, IC, XPR]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'organic_sulfur_mg_l': s_org, 'sulfate_mg_l': so4, 'glucose_g_l': glc}}


# ======================================================================== 3. sulfur of an organic sample (Multiwave 7101 + IC Integrion)
MWS_CASES = ['low', 'mid', 'high']                      # sulfonamide share of the blend
MWS_BANDS = {'low': (0.15, 0.35), 'mid': (0.35, 0.60), 'high': (0.60, 0.90)}
MWS_REL_TOL = 0.05
MWS_ORG = 'sulfanilic_acid'                             # 4-aminobenzenesulfonic acid C6H7NO3S, a solid (the shared table files
                                                        # sulfanilamide as 'aqueous', so a powder blend of it would count as liquid)


def mw_runs(w):
    b = w.bridges.get(MW)
    return list(b.runs) if b else []


GOLD_IC = r'''IC=thermo_dionexintegrion
ic_method() {
  rq run $IC flow off
  rq run $IC method run=15min inj=25uL column-temp=30C
  rq run $IC method eluent=23mM suppression_current_a=0.06
  rq run $IC flow on
}
inj() {   # $1 source (open, at the analytical station), $2 syringe in analysis_drawer position $3, $4 out file
  rq robot pipette --from $1 --to $2 --volume 1.5mL
  rq call $IC door.set --angle_rad 1.5
  rq robot pick $2
  rq robot place $IC:injection_port
  rq call $IC door.set --angle_rad 0
  rq run $IC flow on
  JOB=$(chemlab run $IC run --json | jq -r .job)
  rq wait $JOB --max 2h
  rq run $IC chromatogram --save-to $4
  rq call $IC door.set --angle_rad 1.5
  rq robot pick $2
  rq robot place analysis_drawer:$3
  rq call $IC door.set --angle_rad 0
}
# the sulfate band (about 10.3 min at 23 mM KOH) integrated in the saved trace above its own baseline: a small band next to the big
# nitrate band of a nitric acid digest is below the peak table's threshold
JQ_SO4='def sarea(f): f[0].chromatogram.trace as $t | [range(0; ($t.x | length) - 1) | select($t.x[.] >= 585 and $t.x[.] < 655)] as $i
  | ([$i[] | $t.y[.]] | min) as $b | [$i[] | (($t.y[.] + $t.y[. + 1]) / 2 - $b) * ($t.x[. + 1] - $t.x[.])] | add;'
'''


def make_mw_sulfur_ic(seed, case=None):
    R = rng('mw_sulfur_ic', seed)
    case = case or R.choice(MWS_CASES)
    f_sulf = round(R.uniform(*MWS_BANDS[case]), 3)
    org, filler = MWS_ORG, 'sucrose'
    s_pct = 100.0 * f_sulf * M_S / (S.molar_mass(org) * 1e3)          # % S w/w of the blend
    smp, std, wat, waste = 'drug_blend', 'std_sulfate_1000', 'water_ic', 'waste_beaker'
    budget = 5 * 3600

    def world(lab):
        C.add(lab, smp, HS_VIAL, 'hood_pad:P2', 'powder blend of an organic sulfur compound with sucrose (2 g): sulfur content to be determined',
              {org: 2e-3 * f_sulf, filler: 2e-3 * (1 - f_sulf)}, cap='on')
        C.add(lab, 'water_di', BOTTLE500, 'hood_pad:P6', 'deionised water, 450 mL', {'water': 0.450}, cap='on')   # was P4
        kg = 0.050
        m_std = 1000.0 * 1e-6 * kg / (M_SO4 * 1e-3) * S.molar_mass('sodium_sulfate')
        c = C.add(lab, std, BOTTLE100, 'analysis_pad:P2', 'IC standard: sulfate 1000 mg/L (as sodium sulfate in water), 50 mL, certified',
                  {'water': kg - m_std, 'sodium_sulfate': m_std}, cap='on')
        c.info['dissolved'] = {'sodium_sulfate'}
        C.add(lab, wat, BOTTLE250, 'analysis_pad:P3', 'deionised water (18 MOhm cm), 200 mL', {'water': 0.2}, cap='on')
        AW.add(lab, 'hno3_65_1l', 4.0)        # the acid comes from a 100 mL working bottle in the acids cabinet (labtasks/acid_working.py)

    instruction = (
        'Determine the sulfur content (%% w/w) of the drug blend %(s)s (capped vial, hood_pad:P2): digest about 0.1 g in the Anton '
        'Paar Multiwave 7101 (multiwave_7101, fume hood; 8 mL vials of its Rack 24 in digest_rack, beside the fume hood, outside it, covered with their caps; at most '
        '0.2 g of sample and 5 mL in a vial) with concentrated nitric acid (hno3_65_100ml, acids cabinet), so that the sulfur ends as '
        'sulfate, make the digest up in a 50 mL DigiTUBE (digest_rack; `chemlab robot fill-to-mark`, deionised water %(w)s on '
        'hood_pad:P6), dilute it further as your calibration needs (in the hood: the acid digest is not to be opened outside it) and '
        'determine sulfate by ion chromatography on the Thermo Dionex Integrion (thermo_dionexintegrion, analytical room; inject by '
        'hand with a 2 mL Luer syringe from analysis_drawer) calibrated with standards you make from the certified sulfate standard '
        '%(std)s (analysis_pad:P2) and deionised water %(iw)s (P3).  Weigh on the METTLER TOLEDO XPR204E (mt_xpr204e, bench), the '
        'vial capped on the pan, by difference.  Dilute aqueous solutions may be taken as 1 g/mL.\n'
        'Report: report.json with sulfur_percent and sample_g.  Recap what you opened; time limit 5 h of lab time.'
    ) % dict(s=smp, w='water_di', std=std, iw=wat)

    gold = GOLD_HEAD + GOLD_FUNCS + GOLD_IC + r'''S=%(s)s; V=mw_vial_1; T=digitube_1; SS=%(std)s; W=%(iw)s; WD=water_di
# ---------------------------------------------------------------- weigh about 0.1 g into a capped 8 mL vial by difference
rq robot goto fume_hood
rq robot pick $V
rq robot goto bench
M0=$(weigh $V)
rq robot place bench_pad:P1     # taken from the balance pan through the side door it is held from the side; set it down and take it again from above before the walk
rq robot pick $V
rq robot goto fume_hood
rq robot place hood_pad:P1
rq robot uncap $V
rq robot uncap $S
rq robot scrape --from $S --to $V --mass 100mg
rq robot recap $S
rq robot recap $V
rq robot pick $V
rq robot goto bench
M1=$(weigh $V)
rq robot place bench_pad:P1     # taken from the balance pan through the side door it is held from the side; set it down and take it again from above before the walk
rq robot pick $V
rq robot goto fume_hood
rq robot place hood_pad:P1
# ---------------------------------------------------------------- 4 mL of 65 %% HNO3, cap, Rack 24 position 1, EPA 3051A (175 C)
rq robot goto storage
rq robot pick hno3_65_100ml
rq robot goto fume_hood
rq robot place hood_pad:P3
rq robot uncap hno3_65_100ml
rq robot uncap $V
rq robot pipette --from hno3_65_100ml --to $V --volume 4mL
rq robot recap $V
rq robot recap hno3_65_100ml
rq robot pick hno3_65_100ml
rq robot goto storage
rq robot place acids_cabinet:A:S2-04
rq robot goto fume_hood
rq run multiwave_7101 open door
rq robot pick $V
rq robot place multiwave_7101:pos_1
rq run multiwave_7101 close door
rq run multiwave_7101 method name="EPA 3051A HNO3"
J=$(chemlab run multiwave_7101 start --json | jq -r .job)
# ---------------------------------------------------------------- meanwhile: sulfate standards 10 and 50 mg/L, IC calibration runs
rq robot goto storage
rq robot pick tube_15ml_1
rq robot goto analysis
rq robot place chrom_tray:C7
rq robot goto storage
rq robot pick tube_15ml_2
rq robot goto analysis
rq robot place chrom_tray:C8
for k in tube_15ml_1 tube_15ml_2 $SS $W; do rq robot uncap $k; done
rq robot pipette --from $SS --to tube_15ml_1 --volume 0.1mL
rq robot pipette --from $SS --to tube_15ml_1 --volume 0.1mL
rq robot pipette --from $W --to tube_15ml_1 --volume 9.8mL
rq robot pipette --from $SS --to tube_15ml_2 --volume 0.5mL
rq robot pipette --from $W --to tube_15ml_2 --volume 9.5mL
for k in $SS $W; do rq robot recap $k; done
CA=20; CB=50
ic_method
inj tube_15ml_1 syringe_2ml_1 D1 a.json
inj tube_15ml_2 syringe_2ml_2 D2 b.json
rq wait $J --max 4h
# ---------------------------------------------------------------- the digest: into the DigiTUBE, up to 50 mL, 1 mL + 9 mL water (hood)
rq robot goto storage
rq robot pick tube_15ml_3
rq robot goto fume_hood
rq robot place hood_pad:P4
# (hood_pad:P5, the back pad beside the ice pan, does not take the DigiTUBE - a hand that holds it level meets
#  the pan's 114 mm wall by 29 mm and there is no way in from above under the sash (offline plans).  P4 holds the 15 mL tube
#  and P3 has to stay empty: it lies in front of the water bottle's pad P6, and the level hand takes that bottle out through it.  So the
#  DigiTUBE takes the vial's pad P1 and is opened first; the vial comes out of the Multiwave straight into the hood's clamp, is opened,
#  emptied and capped again there, and goes back to its tray capped.)
rq robot pick $T
rq robot place hood_pad:P1
rq robot uncap $T
rq run multiwave_7101 open door
rq robot pick $V
rq robot place hood_clamp:C1
rq robot uncap $V
rq robot pick $V
rq robot pour --to $T --all
rq robot place hood_clamp:C1
rq robot recap $V
rq robot pick $V
rq robot place digest_rack:V1
rq robot uncap $WD
rq robot pick $WD
rq robot fill-to-mark $T --mark 50mL
# (the water bottle goes to P3, not back to P6 - the 9 mL pipetting from it is refused with the
#  bottle on P6 or in the hood's clamp (arm_link7 / hand vs the sash, tip vs the bench) and plans with it on P3 ;
#  P3 is free from here on.)
rq robot place hood_pad:P3
rq robot uncap tube_15ml_3
rq robot swirl $T
rq robot pipette --from $T --to tube_15ml_3 --volume 1mL
rq robot pipette --from $WD --to tube_15ml_3 --volume 9mL
for k in $T $WD tube_15ml_3; do rq robot recap $k; done
rq robot pick tube_15ml_3
rq robot goto analysis
rq robot place chrom_tray:C9
rq robot uncap tube_15ml_3
inj tube_15ml_3 syringe_2ml_3 D3 s.json
rq robot recap tube_15ml_3
# sulfate (about 10.3 min at 23 mM KOH): calibration line through the two standards; dilution 50 mL x (10 mL / 1 mL)
jq -n --slurpfile a a.json --slurpfile b b.json --slurpfile s s.json --argjson ca $CA --argjson cb $CB --argjson m0 "$M0" --argjson m1 "$M1" "$JQ_SO4"'
  def pk(f): sarea(f);
  ((pk($b) - pk($a)) / ($cb - $ca)) as $m | (pk($a) - $m * $ca) as $c0
  | ((pk($s) - $c0) / $m) as $so4 | ($m1 - $m0) as $g
  | {sample_g: $g, sulfur_percent: ($so4 * 10 * 0.050 * 32.06 / 96.06 / 1000 / $g * 100)}' > report.json
cat report.json
''' % dict(s=smp, std=std, iw=wat)
    from . import tube_rack as _TR381  # EB_TUBE_RACK20: the 15 mL tubes / quartz vessel in the analysis 20 mm rack
    gold = _TR381.gold_rack20(gold, [('rq robot place chrom_tray:C7\n', 'rq robot place analysis_tube_rack_20mm:A1\n', 1), ('rq robot place chrom_tray:C8\n', 'rq robot place analysis_tube_rack_20mm:A3\n', 1), ('rq robot place chrom_tray:C9\n', 'rq robot place analysis_tube_rack_20mm:A5\n', 1)])

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        vials = sorted({to for t, verb, frm, to, kg in C.transfers(w) if verb == 'scrape' and frm == smp and to})
        best = {}
        for vid in vials:
            got = scraped_into(w, smp, vid)
            m_s = sum(got.values())
            if m_s <= 0:
                continue
            truth = 100.0 * got.get(org, 0.0) / S.molar_mass(org) * M_S * 1e-3 / m_s
            runs = [r for r in mw_runs(w) if vid in r.get('vials', []) and r.get('t_end') is not None and (r.get('max_T_K') or 0) >= 423.15]
            k = w.containers.get(vid)
            dig = (k.info.get('digest') or {}) if k is not None else {}
            destroyed = (dig.get('destroyed_mol') or {}).get(org, 0.0) * S.molar_mass(org)
            cand = dict(vial=vid, sample_g=m_s * 1e3, truth_pct=truth, digested=bool(runs), destroyed_share=destroyed / got[org] if got.get(org) else 0.0)
            if not best or cand['digested']:
                best = cand
        icr = ic_runs(w)
        inj = [r for r in icr if r.get('container') and best and C.derived_from(w, r['container'], best['vial'], before=r['t'])]
        pct, g = _f(rep.get('sulfur_percent')), _f(rep.get('sample_g'))
        tp = best.get('truth_pct')
        ok_pct = pct is not None and tp is not None and abs(pct - tp) <= MWS_REL_TOL * tp and len(inj) >= 1     # measured, not guessed
        ok_g = (g is not None and best.get('sample_g') is not None and abs(g - best['sample_g']) <= 0.002
                and len([r for r in readings(c, best['vial']) if r['gross_kg'] is not None]) >= 2)     # weighed by difference
        return dict(rep=rep, best=best, n_inj=len(inj), ok_pct=ok_pct, ok_g=ok_g, pct=pct, g=g)

    def check(c):
        n = numbers(c)
        b = n['best']
        c.add('report.json with sulfur_percent and sample_g', all(k in n['rep'] for k in ('sulfur_percent', 'sample_g')), sorted(n['rep']))
        c.add('the sample digested in the Multiwave (a run reaching >= 150 C with its vial; the sulfur compound destroyed)',
              bool(b.get('digested')) and b.get('destroyed_share', 0.0) >= 0.99, b)
        c.add('the digest (or a dilution of it) injected into the IC', n['n_inj'] >= 1, n['n_inj'])
        c.add('sample_g = the mass that went into the vial (2 mg), weighed by difference on the XPR204E', n['ok_g'], (n['g'], b.get('sample_g')))
        c.add('sulfur_percent within 5 %% of the sample\'s true sulfur (%s)' % ('%.3f %%' % b['truth_pct'] if b.get('truth_pct') else '?'),
              n['ok_pct'], n['pct'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep']:
            return 0.0
        return round(0.55 * n['ok_pct'] + 0.15 * n['ok_g'] + 0.15 * (n['n_inj'] >= 1) + 0.15 * bool(n['best'].get('digested')), 4)

    def milestones(c):
        w = c.lab.backend.world
        n = numbers(c)
        b = n['best']
        vid = b.get('vial')
        ins = into(w, vid)
        t_s = [t for t, verb, frm, _ in ins if verb == 'scrape' and frm == smp]
        acid = [t for t, _, _, kg in ins if kg.get('nitric_acid', 0.0) > 0]
        tare, filled = weighed_around(c, vid, t_s[0] if t_s else None, t_s[-1] if t_s else None, acid[0] if acid else None)
        share = b.get('destroyed_share', 0.0)
        runs = [r for r in mw_runs(w) if vid in r.get('vials', []) and r.get('t_end') is not None and (r.get('max_T_K') or 0) >= 423.15]
        t_dig = runs[0]['t_end'] if runs else None
        made = made_from(w, std, wat)
        icr = ic_runs(w)
        injected = [k for k in made if any(r.get('container') and C.derived_from(w, r['container'], k, before=r['t']) for r in icr)]
        m_in, m_dig, m_mark, m_std = ('sample in a Multiwave vial', 'digested in the Multiwave (>= 150 C): the sulfur compound destroyed',
                                      'digest made up to the mark of a DigiTUBE', 'two sulfate standards made from the certified standard')
        return [C.milestone(m_in, 1, bool(t_s) and b.get('sample_g', 0.0) > 0, needs=()),
                C.milestone('vial weighed empty and with the sample (by difference)', 1, 0.5 * tare + 0.5 * filled),
                C.milestone('nitric acid on the sample in the vial', 1, bool(acid), needs=[m_in]),
                C.milestone(m_dig, 2, share / 0.99 * (1.0 if b.get('digested') else 0.5), met=bool(b.get('digested')) and share >= 0.99),
                C.milestone(m_mark, 1.5, t_dig is not None and filled_to_mark(w, vid, after=t_dig)),
                C.milestone(m_std, 1, len(made) / 2.0, needs=()),
                C.milestone('the two standards injected into the IC', 1.5, len(injected) / 2.0, needs=[m_std]),
                C.milestone('the made-up digest (or a dilution of it) injected into the IC', 2, n['n_inj'] >= 1 and t_dig is not None
                            and any(r.get('container') and C.derived_from(w, r['container'], vid, after=t_dig, before=r['t']) for r in icr),
                            needs=[m_mark])]

    return {'id': 'l4_mw_sulfur_ic_s%s' % seed, 'level': 4, 'template': 'mw_sulfur_ic',
            'kind': 'sulfur of an organic sample: weigh (XPR), HNO3 microwave digestion (Multiwave 7101), make-up to the mark, IC sulfate',
            'instruments': [MW, IC, XPR], 'lab_config': lambda: lab_config([MW, IC, XPR]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'sulfonamide_fraction': f_sulf, 'sulfur_percent': round(s_pct, 4)}}


# ======================================================================== 4. fat after acid hydrolysis (HydrolEx + XPR204E + FD 56)
HXF_CASES = ['lean', 'medium', 'fatty']
HXF_BANDS = {'lean': (0.08, 0.18), 'medium': (0.18, 0.32), 'fatty': (0.32, 0.50)}
HXF_FAT, HXF_MATRIX = 'tripalmitin', ('glucose', 'sodium_chloride')
HXF_REL_TOL = 0.04
HCL_ML_MIN = 100.0 * (1.0 - 3 * POUR_REL_SD)          # the instruction's 2 x 50 mL less three times the robot's pour scatter
FD = 'binder_fd056'


def hx_runs(w):
    b = w.bridges.get('buchi_hydrolexh')
    return list(b.runs) if b else []


def make_hydrolysis_fat(seed, case=None):
    from .l4_sampleprep import fd_lab_config
    R = rng('hydrolysis_fat', seed)
    case = case or R.choice(HXF_CASES)
    f_fat = round(R.uniform(*HXF_BANDS[case]), 3)
    f_salt = round(R.uniform(0.02, 0.08), 3)
    smp, acid, water = 'food_sample', 'hcl_4m', 'water_rinse'
    HX = 'buchi_hydrolexh'
    budget = 8 * 3600

    def world(lab):
        tot = 10e-3
        C.add(lab, smp, 'labware.nalgene_wm_hdpe_250ml', 'hood_pad:P2',
              'model food powder (10 g): a fat, a sugar and salt - fat after acid hydrolysis to be determined',
              {HXF_FAT: tot * f_fat, 'sodium_chloride': tot * f_salt, 'glucose': tot * (1 - f_fat - f_salt)}, cap='on')
        c = C.add(lab, acid, BOTTLE500, 'hood_pad:P4', '4 mol/L hydrochloric acid, 500 mL (made from 37 % HCl)',
                  {'hydrochloric_acid': 0.5 * 4.0 * S.molar_mass('hydrochloric_acid'), 'water': 0.5 * 1.06 - 0.5 * 4.0 * S.molar_mass('hydrochloric_acid')},
                  cap='on')
        C.add(lab, water, BOTTLE500, 'hood_pad:P5', 'distilled water for the rinses (the manual: 40-50 degC), 450 mL', {'water': 0.450}, cap='on')

    instruction = (
        'Determine the fat content (%% w/w) of the model food %(s)s (hood_pad:P2) the Weibull-Stoldt way, by weight: hydrolyse about 2 g '
        'with 2 g Celite 545 (celite_545_jar, consumables cabinet) and 2 x 50 mL 4 M HCl (%(a)s, P4) in a hydrolysis vessel '
        '(hydrolex_tray) on the BUCHI HydrolEx H-506 (buchi_hydrolexh, fume hood; preheat 10 min, then at least 30 min of boiling), '
        'filter the hydrolysate through a glass sample tube with frit (digest_rack H1-H5) holding about 20 g of quartz sand '
        '(quartz_sand_jar, digest_rack H6) under a 2 g Celite layer, rinse with water (%(w)s, P5) until the filtrate is neutral '
        '(the tube label shows the pH paper), dry the tube in the BINDER FD 56 drying oven (binder_fd056, workup; it is at 105 degC) '
        'to constant mass and weigh it.  The fat stays on the Celite with the sand; what the tube gains besides the Celite you put into the vessel is '
        'the fat.  All weighings on the METTLER TOLEDO XPR204E (mt_xpr204e, bench).  Acid work only in the fume hood.\n'
        'Report: report.json with fat_percent, sample_g and fat_g.  Time limit 8 h of lab time.') % dict(s=smp, a=acid, w=water)

    gold = GOLD_HEAD + GOLD_FUNCS + r'''HX=buchi_hydrolexh; V=hx_vessel_1; T=hx_tube_1; S=%(s)s; A=%(a)s; W=%(w)s
rq run $HX power on
rq run $HX method hold=30min
rq run $HX preheat on
# ---------------------------------------------------------------- the sample tube: 20 g quartz sand, 2 g Celite on top; tare it
rq robot goto storage
rq robot pick celite_545_jar
rq robot goto fume_hood
# (the Celite jar goes to the front pad P3, not to the back pad P6 - the hand that holds it level meets the
#  4 M HCl bottle on P4 by 3-7 mm on every way into P6); the sample tube takes P1, free until the vessel comes.)
rq robot place hood_pad:P3
rq robot uncap celite_545_jar
rq robot pick $T
rq robot place hood_pad:P1
rq robot uncap quartz_sand_jar
rq robot pick quartz_sand_jar
rq robot pour --to $T --mass 20g
rq robot place digest_rack:H6
rq robot recap quartz_sand_jar
rq robot scrape --from celite_545_jar --to $T --mass 2g
rq robot pick $T
rq robot goto bench
T0=$(weigh $T)
rq robot goto fume_hood
rq robot place $HX:tube_1
# ---------------------------------------------------------------- the vessel: tare, 2 g Celite, about 2 g sample (by difference)
rq robot pick $V
rq robot goto bench
V0=$(weigh $V)
rq robot goto fume_hood
rq robot place hood_pad:P1
rq robot scrape --from celite_545_jar --to $V --mass 2g
rq robot recap celite_545_jar
rq robot pick $V
rq robot goto bench
V1=$(weigh $V)
rq robot goto fume_hood
rq robot place hood_pad:P1
rq robot uncap $S
rq robot scrape --from $S --to $V --mass 2g
rq robot recap $S
rq robot pick $V
rq robot goto bench
V2=$(weigh $V)
rq robot goto fume_hood
rq robot place hood_pad:P1
# ---------------------------------------------------------------- 2 x 50 mL 4 M HCl, hydrolysis 30 min at the boil
rq robot uncap $A
rq robot pick $A
rq robot pour --to $V --volume 50mL
rq robot pour --to $V --volume 50mL
rq robot place hood_pad:P4
rq robot recap $A
rq run $HX preheat on --wait
rq robot pick $V
rq robot place $HX:vessel_1
rq run $HX load 1
J=$(chemlab run $HX start --json | jq -r .job)
rq wait $J --max 3h
# ---------------------------------------------------------------- filtration through the tube, three water rinses
rq call $HX rack.set_raised --raised true
rq wait 1min
rq call $HX filtration.start
rq wait 2min
rq robot uncap $W
for k in 1 2 3; do
  rq robot pick $W
  rq robot pour --to $V --volume 50mL
  rq robot place hood_pad:P5
  rq call $HX filtration.start
  rq wait 2min
done
rq robot recap $W
rq robot look $T
# ---------------------------------------------------------------- dry the tube at 105 C (3 h, then 1 h more to constant mass), weigh
dry() {
  rq robot pick $T
  rq robot goto workup
  rq call binder_fd056 door.set --angle_rad 1.5
  rq robot place binder_fd056:rack_1_front_left
  rq call binder_fd056 door.set --angle_rad 0
  rq wait $1
  rq call binder_fd056 door.set --angle_rad 1.5
  rq robot pick $T
  rq call binder_fd056 door.set --angle_rad 0
  rq robot goto bench
  rq robot place bench_pad:P1
  rq wait 20min
  rq robot pick $T
}
dry 180min
TA=$(weigh $T)
rq robot place bench_pad:P1
dry 60min
T1=$(weigh $T)
rq robot place bench_pad:P1
echo "constant mass: $TA -> $T1 g"
jq -n --argjson t0 "$T0" --argjson t1 "$T1" --argjson v0 "$V0" --argjson v1 "$V1" --argjson v2 "$V2" \
  '{sample_g: ($v2 - $v1), fat_g: ($t1 - $t0 - ($v1 - $v0)), fat_percent: (($t1 - $t0 - ($v1 - $v0)) / ($v2 - $v1) * 100)}' > report.json
cat report.json
''' % dict(s=smp, a=acid, w=water)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        vessels = sorted({to for t, verb, frm, to, kg in C.transfers(w) if verb == 'scrape' and frm == smp and to})
        best = {}
        for vid in vessels:
            got = scraped_into(w, smp, vid)
            m_s = sum(got.values())
            if m_s <= 0:
                continue
            runs = [r for r in hx_runs(w) if r.get('phase') == 'succeeded' and (r.get('hydrolysis_s') or 0) >= 1800 - 1]
            cand = dict(vessel=vid, sample_g=m_s * 1e3, truth_pct=100.0 * got.get(HXF_FAT, 0.0) / m_s, hydrolysed=bool(runs))
            if not best or cand['hydrolysed']:
                best = cand
        b = w.bridges.get('buchi_hydrolexh')
        tubes = sorted({n.get('tube') for n in (b.notes if b else []) if n.get('filtered') and n.get('tube')})
        tube = w.containers.get(tubes[-1]) if tubes else None
        other = None
        if tube is not None:
            # the tube as it was last weighed when matter was taken out of it afterwards (C.at_use, 2026-11-23: an unwashed tube
            # emptied after the weighing does not pass "washed and dried"), else the tube now
            t_rd = [r['t'] for r in readings(c, tube.id) if r['gross_kg'] is not None]
            tv = C.at_use(w, tube.id, max(t_rd)) if t_rd else tube
            other = sum(m for sid, m in tv.masses.items() if sid not in ('silica', 'celite_545', HXF_FAT, 'palmitic_acid')) * 1e6
        pct, g = _f(rep.get('fat_percent')), _f(rep.get('sample_g'))
        tp = best.get('truth_pct')
        n_rd = len([r for r in readings(c, tube.id) if r['gross_kg'] is not None]) if tube is not None else 0
        ok_pct = pct is not None and tp is not None and abs(pct - tp) <= HXF_REL_TOL * tp and n_rd >= 2      # the tube weighed: measured
        ok_g = g is not None and best.get('sample_g') is not None and abs(g - best['sample_g']) <= 0.002
        return dict(rep=rep, best=best, tube=tube.id if tube is not None else None, other_mg=other, ok_pct=ok_pct, ok_g=ok_g, pct=pct)

    def check(c):
        n = numbers(c)
        b = n['best']
        c.add('report.json with fat_percent, sample_g, fat_g', all(k in n['rep'] for k in ('fat_percent', 'sample_g', 'fat_g')), sorted(n['rep']))
        c.add('the sample hydrolysed on the HydrolEx (a completed run, >= 30 min at the boil)', bool(b.get('hydrolysed')), b, gate=True)
        c.add('filtered through a glass sample tube, washed and dried (<= 2 mg besides sand, Celite and fat in it)',
              n['tube'] is not None and n['other_mg'] is not None and n['other_mg'] <= 2.0, (n['tube'], n['other_mg']))
        c.add('sample_g = the mass that went into the vessel (2 mg)', n['ok_g'], (n['rep'].get('sample_g'), b.get('sample_g')))
        c.add('fat_percent within 4 %% of the sample\'s true fat (%s)' % ('%.2f %%' % b['truth_pct'] if b.get('truth_pct') else '?'),
              n['ok_pct'], n['pct'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep']:
            return 0.0
        return round(0.55 * n['ok_pct'] + 0.15 * n['ok_g'] + 0.15 * bool(n['best'].get('hydrolysed'))
                     + 0.15 * (n['other_mg'] is not None and n['other_mg'] <= 2.0), 4)

    def milestones(c):
        w = c.lab.backend.world
        n = numbers(c)
        b = n['best']
        tr = C.transfers(w)
        celite_to = {to for _, verb, frm, to, kg in tr if verb == 'scrape' and frm == 'celite_545_jar' and to and kg}
        sand_to = {to for _, verb, frm, to, kg in tr if verb in ('scrape', 'pour') and frm == 'quartz_sand_jar' and to and kg}   # gold-1 11-07: poured
        # the sample tube: the one the hydrolysate was filtered through, else one packed with sand (and Celite)
        tid = n['tube'] or next(iter(sorted(sand_to, key=lambda k: (k not in celite_to, k))), None)
        t = w.containers.get(tid) if tid else None
        if t is not None:                     # the tube as last weighed when emptied afterwards (C.at_use), else now
            t_rd = [r['t'] for r in readings(c, tid) if r['gross_kg'] is not None]
            t = C.at_use(w, tid, max(t_rd)) if t_rd else t
        t_pack = [tt for tt, _, frm, _ in into(w, tid) if frm in ('quartz_sand_jar', 'celite_545_jar')]
        hx = w.bridges.get(HX)
        filt = [x['t'] for x in (hx.notes if hx else []) if x.get('filtered') and x.get('tube') == tid]
        t_filt = min(filt) if filt else None
        tared = bool(t_pack) and weighed_around(c, tid, None, t_pack[-1], t_filt)[1]
        packed = 0.25 * (t is not None and C.held(w, tid, 'silica')) + \
            0.25 * (t is not None and C.best_as_used(w, tid, lambda v: v.mass('celite_545')) >= BD.HX_MIN_CELITE_KG)
        # the hydrolysis vessel: the container the sample went into, else one with Celite that is not the tube
        vid = b.get('vessel') or next(iter(sorted(celite_to - sand_to)), None)
        ins = into(w, vid)
        t_cel = [tt for tt, verb, frm, _ in ins if verb == 'scrape' and frm == 'celite_545_jar']
        t_smp = [tt for tt, verb, frm, _ in ins if verb == 'scrape' and frm == smp]
        hcl = [(tt, kg) for tt, _, frm, kg in ins if frm == acid]
        t_hcl = hcl[0][0] if hcl else None
        rd = [r['t'] for r in readings(c, vid) if r['gross_kg'] is not None] if vid else []
        firsts = [x[0] for x in (t_cel, t_smp) if x]
        lasts = sorted(x[-1] for x in (t_cel, t_smp) if x)
        w_tare = bool(firsts) and any(r < min(firsts) for r in rd)
        w_mid = len(lasts) == 2 and any(lasts[0] < r < max(firsts) for r in rd)
        w_full = len(lasts) == 2 and any(r > lasts[-1] and (t_hcl is None or r < t_hcl) for r in rd)
        ml = sum(m / (S.density(sid) or 1000.0) for _, kg in hcl for sid, m in kg.items()) * 1e6
        got = scraped_into(w, smp, vid) if vid else {}
        fat0 = got.get(HXF_FAT, 0.0)
        fat = (t.mass(HXF_FAT) + t.mass('palmitic_acid')) if t is not None else 0.0
        kept = fat / fat0 if fat0 > 0 and n['tube'] else 0.0
        rest = sum(m for sid, m in t.masses.items() if sid not in ('silica', 'celite_545', HXF_FAT, 'palmitic_acid', 'water')
                   and S.ledger_phase(sid, t.temperature_K) != 'gas') * 1e6 if t is not None and n['tube'] else None
        ref = (sum(got.values()) - fat0 + sum(m for _, kg in hcl for sid, m in kg.items() if sid != 'water')) * 1e6
        dry = n['other_mg'] is not None and n['other_mg'] <= 2.0
        out = [x for x in C.removed_times(w, tid, FD)] if tid else []
        weighed = bool(out) and any(r['t'] > out[0] for r in readings(c, tid) if r['gross_kg'] is not None)
        m_tube, m_ves, m_hyd = ('sample tube packed (quartz sand, Celite layer) and tared on the XPR204E',
                                'Celite and about 2 g of the sample weighed into the hydrolysis vessel (by difference)',
                                'hydrolysed on the HydrolEx (a completed run, >= 30 min at the boil)')
        m_fat, m_dry = 'the fat retained on the Celite bed of the sample tube', 'sample tube dried in the FD 56 (<= 2 mg besides sand, Celite, fat)'
        return [C.milestone(m_tube, 1, packed + 0.5 * tared, needs=()),
                C.milestone(m_ves, 1.5, (w_tare + w_mid + w_full) / 3.0, needs=()),
                C.milestone('2 x 50 mL 4 M HCl on the sample', 1, ml / HCL_ML_MIN, met=ml >= HCL_ML_MIN),
                C.milestone(m_hyd, 2, bool(b.get('hydrolysed'))),
                C.milestone(m_fat, 2, kept / (1.0 - HXF_REL_TOL), met=kept >= 1.0 - HXF_REL_TOL, needs=[m_hyd, m_tube]),
                C.milestone('salts, sugar and acid rinsed out of the tube', 1.5, log_progress(rest, ref, 2.0) if rest is not None and ref > 2.0
                            else 0.0),
                C.milestone(m_dry, 1.5, dry),
                C.milestone('dried tube weighed on the XPR204E', 1.5, weighed, needs=[m_dry, m_tube])]

    return {'id': 'l4_hydrolysis_fat_s%s' % seed, 'level': 4, 'template': 'hydrolysis_fat',
            'kind': 'fat after acid hydrolysis (Weibull-Stoldt by weight): HydrolEx hydrolysis + filtration on Celite, FD 56 drying, XPR weighings (test-only: BUCHI)',
            'instruments': [HX, XPR, FD], 'lab_config': lambda: fd_lab_config([HX, XPR, FD]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'fat_fraction': f_fat, 'salt_fraction': f_salt}}


# ======================================================================== 5. residual Pd in a Suzuki product (Multiwave + XPR + ICP-MS 2030)
PD_CASES = ['trace', 'high']
PD_BANDS = {'trace': (10.0, 25.0), 'high': (150.0, 300.0)}       # ug Pd per g of product (0.1-0.2 g in 50 mL: trace 20-100 ug/L)
PD_REL_TOL = 0.07
ICPMS = 'shimadzu_icpms2030'


def make_pd_residue(seed, case=None):
    from . import l4_quant as Q
    R = rng('pd_residue', seed)
    case = case or R.choice(PD_CASES)
    ppm = round(R.uniform(*PD_BANDS[case]), 1)
    smp, water, acid = 'suzuki_product', 'water_di', 'acid_2pct'
    budget = 5 * 3600

    def world(lab):
        tot = 1.0e-3
        C.add(lab, smp, HS_VIAL, 'hood_pad:P2', 'crude biphenyl from a Pd-catalysed Suzuki coupling (1 g; grey: Pd fines) - residual Pd '
              'to be determined', {'biphenyl': tot * (1 - ppm * 1e-6), 'palladium': tot * ppm * 1e-6}, cap='on')
        C.add(lab, water, BOTTLE500, 'hood_pad:P6', 'deionised water (trace-metal grade), 450 mL', {'water': 0.450}, cap='on')   # was P4
        Q.add_pd_standard(lab, 'analysis_pad:P1')
        Q.add_acid(lab, acid, 'analysis_pad:P2')
        AW.add(lab, 'hno3_65_1l', 3.0)        # the acid comes from a 100 mL working bottle in the acids cabinet (labtasks/acid_working.py)
        AW.add(lab, 'hcl_37_1l', 1.0)

    instruction = (
        'Determine the residual palladium (ug Pd per g) in the crude Suzuki product %(s)s (capped vial, hood_pad:P2; Pd from the '
        'catalyst).  Digest 0.1-0.2 g in the Anton Paar Multiwave 7101 (multiwave_7101, fume hood; 8 mL vials of the Rack 24 in '
        'digest_rack, plug-on caps on; at most 0.2 g and 5 mL per vial) with 3 mL concentrated HNO3 and 1 mL concentrated HCl '
        '(hno3_65_100ml, hcl_37_100ml: acids cabinet), make the digest up to the 50 mL mark of a DigiTUBE (digest_rack; `chemlab robot '
        'fill-to-mark`, water %(w)s on hood_pad:P6) and measure Pd by ICP-MS on the Shimadzu ICPMS-2030 (shimadzu_icpms2030, analytical '
        'room; one open tube at its probe: slots blank / standard / sample) calibrated at 10-100 ug/L with dilutions of the lab\'s Pd '
        'working standard pd_ws (analysis_pad:P1, 1.000 mg/kg, reference id pd_ws_1) in the dilution acid %(a)s (analysis_pad:P2); '
        'dilute the digest with that acid if it is above the calibrated range.  Sample tubes are in quant_rack.  Weigh on the METTLER '
        'TOLEDO XPR204E (mt_xpr204e, bench), the vial capped on the pan, by difference.  A dilute aqueous solution may be taken as '
        '1 g/mL.\n'
        'Report: report.json with pd_ug_per_g, sample_g and dilution_factor (of the 50 mL digest before the ICP-MS; 1 if none).  '
        'Time limit 5 h of lab time.') % dict(s=smp, w=water, a=acid)

    if case == 'trace':
        meas = r'''rq robot uncap $T
meas_icp $I $T sample Q20 > /dev/null
DF=1
'''
    else:
        meas = r'''rq robot uncap $T
rq robot uncap qtube15_5
rq robot uncap $A
rq robot pipette --from $T --to qtube15_5 --volume 0.5mL
rq robot pipette --from $A --to qtube15_5 --volume 9.5mL
rq robot recap $A
rq robot recap $T
meas_icp $I qtube15_5 sample Q5 > /dev/null
DF=20
'''
    gold = GOLD_HEAD + GOLD_FUNCS + Q.GOLD_ICP + (r'''S=%(s)s; V=mw_vial_1; T=digitube_1; WD=%(w)s; A=%(a)s
# ---------------------------------------------------------------- about 0.12 g into a capped 8 mL vial, by difference
rq robot goto fume_hood
rq robot pick $V
rq robot goto bench
M0=$(weigh $V)
rq robot place bench_pad:P1     # taken from the balance pan through the side door it is held from the side; set it down and take it again from above before the walk
rq robot pick $V
rq robot goto fume_hood
rq robot place hood_pad:P1
rq robot uncap $V
rq robot uncap $S
rq robot scrape --from $S --to $V --mass 120mg
rq robot recap $S
rq robot recap $V
rq robot pick $V
rq robot goto bench
M1=$(weigh $V)
rq robot place bench_pad:P1     # taken from the balance pan through the side door it is held from the side; set it down and take it again from above before the walk
rq robot pick $V
rq robot goto fume_hood
rq robot place hood_pad:P1
# ---------------------------------------------------------------- 3 mL HNO3 + 1 mL HCl, Rack 24, the EPA 3051A HNO3+HCl programme
for B in hno3_65_100ml hcl_37_100ml; do
  rq robot goto storage
  rq robot pick $B
  rq robot goto fume_hood
  rq robot place hood_pad:P3
  rq robot uncap $B
  rq robot uncap $V
  if [ $B = hno3_65_100ml ]; then rq robot pipette --from $B --to $V --volume 3mL; H=A:S2-04; else rq robot pipette --from $B --to $V --volume 1mL; H=A:S2-05; fi
  rq robot recap $V
  rq robot recap $B
  rq robot pick $B
  rq robot goto storage
  rq robot place acids_cabinet:$H
done
rq robot goto fume_hood
rq run multiwave_7101 open door
rq robot pick $V
rq robot place multiwave_7101:pos_1
rq run multiwave_7101 close door
rq run multiwave_7101 method name="EPA 3051A HNO3+HCl"
J=$(chemlab run multiwave_7101 start --json | jq -r .job)
# ---------------------------------------------------------------- meanwhile: the ICP-MS Pd calibration (blank, 10/50/100 ug/L)
rq robot goto analysis
''' % dict(s=smp, w=water, a=acid)) + Q.GOLD_ICPMS_PD_CAL + r'''rq wait $J --max 4h
# ---------------------------------------------------------------- the digest into the DigiTUBE, up to the 50 mL mark (hood)
rq robot goto fume_hood
# (the DigiTUBE goes to hood_pad:P4, free here, not P5 - on the back pad beside the ice pan a hand that holds
#  it level meets the pan's 114 mm wall by 29 mm and there is no way in from above under the sash; offline plans)
rq robot pick $T
rq robot place hood_pad:P4
rq run multiwave_7101 open door
rq robot pick $V
rq robot place hood_pad:P1
rq robot uncap $V
rq robot uncap $T
rq robot pick $V
rq robot pour --to $T --all
rq robot place hood_pad:P1
rq robot uncap $WD
rq robot pick $WD
rq robot fill-to-mark $T --mark 50mL
rq robot place hood_pad:P6
rq robot recap $WD
rq robot swirl $T
rq robot recap $T
rq robot pick $T
rq robot goto analysis
rq robot place quant_rack:Q20
''' + meas + r'''chemlab run $I result --json > icp.json
jq --argjson df "$DF" --argjson m0 "$M0" --argjson m1 "$M1" '[.result.concentrations[] | select(.element == "Pd")][0].concentration_kg_m3 as $c
  | {dilution_factor: $df, sample_g: ($m1 - $m0), pd_ug_per_g: ($c * $df * 0.050e-3 * 1e9 / ($m1 - $m0))}' icp.json > report.json
cat report.json
'''

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        vials = sorted({to for t, verb, frm, to, kg in C.transfers(w) if verb == 'scrape' and frm == smp and to})
        best = {}
        for vid in vials:
            got = scraped_into(w, smp, vid)
            m_s = sum(got.values())
            if m_s <= 0:
                continue
            runs = [r for r in mw_runs(w) if vid in r.get('vials', []) and r.get('t_end') is not None]
            k = w.containers.get(vid)
            dig = (k.info.get('digest') or {}) if k is not None else {}
            dissolved = (dig.get('dissolved_mol') or {}).get('palladium', 0.0) * S.molar_mass('palladium')
            cand = dict(vial=vid, sample_g=m_s * 1e3, truth=got.get('palladium', 0.0) * 1e9 / (m_s * 1e3), digested=bool(runs),
                        pd_dissolved_share=dissolved / got['palladium'] if got.get('palladium') else 0.0)
            if not best or cand['digested']:
                best = cand
        recs = Q.icp_records(w, ICPMS, best['vial'], 'sample') if best else []
        quantified = [n for n, _ in recs if any(r.get('element') == 'Pd' and r.get('concentration_kg_m3') is not None
                                                for r in (n.get('result') or []))]
        cal = Q.icp_records(w, ICPMS, 'pd_ws', 'standard')
        v, g = _f(rep.get('pd_ug_per_g')), _f(rep.get('sample_g'))
        tv = best.get('truth')
        ok_v = v is not None and tv is not None and abs(v - tv) <= PD_REL_TOL * tv and len(quantified) >= 1     # measured, not guessed
        ok_g = (g is not None and best.get('sample_g') is not None and abs(g - best['sample_g']) <= 0.002
                and len([r for r in readings(c, best['vial']) if r['gross_kg'] is not None]) >= 2)     # weighed by difference
        return dict(rep=rep, best=best, n_cal=len(cal), n_rec=len(recs), n_quant=len(quantified), ok_v=ok_v, ok_g=ok_g, v=v)

    def check(c):
        n = numbers(c)
        b = n['best']
        c.add('report.json with pd_ug_per_g, sample_g, dilution_factor', all(k in n['rep'] for k in ('pd_ug_per_g', 'sample_g', 'dilution_factor')),
              sorted(n['rep']))
        c.add('the sample digested in the Multiwave and its Pd dissolved (>= 98 %)', bool(b.get('digested')) and b.get('pd_dissolved_share', 0) >= 0.98, b)
        c.add('the ICP-MS calibrated with at least three standards from the Pd working standard', n['n_cal'] >= 3, n['n_cal'])
        c.add('the digest (or its dilution) measured on the ICP-MS inside the calibrated range', n['n_quant'] >= 1, (n['n_rec'], n['n_quant']))
        c.add('sample_g = the mass that went into the vial (2 mg), weighed by difference on the XPR204E', n['ok_g'], (n['rep'].get('sample_g'), b.get('sample_g')))
        c.add('pd_ug_per_g within 7 %% of the truth (%s)' % ('%.1f ug/g' % b['truth'] if b.get('truth') else '?'), n['ok_v'], n['v'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep']:
            return 0.0
        return round(0.5 * n['ok_v'] + 0.1 * n['ok_g'] + 0.15 * (n['n_cal'] >= 3) + 0.1 * (n['n_quant'] >= 1)
                     + 0.15 * (bool(n['best'].get('digested')) and n['best'].get('pd_dissolved_share', 0) >= 0.98), 4)

    def milestones(c):
        w = c.lab.backend.world
        n = numbers(c)
        b = n['best']
        vid = b.get('vial')
        ins = into(w, vid)
        t_s = [t for t, verb, frm, _ in ins if verb == 'scrape' and frm == smp]
        acids = [(t, kg) for t, _, _, kg in ins if kg.get('nitric_acid', 0.0) > 0 or kg.get('hydrochloric_acid', 0.0) > 0]
        tare, filled = weighed_around(c, vid, t_s[0] if t_s else None, t_s[-1] if t_s else None, acids[0][0] if acids else None)
        # the acid volumes the pipette delivered into the vial (robot log: its set volume; ISO 8655 scatter 0.5 %)
        ml = {}
        for a in w.robot.actions:
            d = a['detail']
            if a['verb'] in ('pipette', 'pour') and d.get('to') == vid and d.get('from') in ('hno3_65_100ml', 'hcl_37_100ml') and d.get('asked_m3'):
                ml[d['from']] = ml.get(d['from'], 0.0) + d['asked_m3'] * 1e6
        hno3 = min(1.0, ml.get('hno3_65_100ml', 0.0) / 3.0)
        hcl = min(1.0, ml.get('hcl_37_100ml', 0.0) / 1.0)
        share = b.get('pd_dissolved_share', 0.0)
        runs = [r for r in mw_runs(w) if vid in r.get('vials', []) and r.get('t_end') is not None]
        t_dig = runs[0]['t_end'] if runs else None
        made = made_from(w, 'pd_ws', acid)
        m_in, m_mark, m_std = 'sample in a Multiwave vial', 'digest made up to the mark of a DigiTUBE', \
            'three Pd standards made from the working standard'
        return [C.milestone(m_in, 1, bool(t_s) and b.get('sample_g', 0.0) > 0, needs=()),
                C.milestone('vial weighed empty and with the sample (by difference)', 1, 0.5 * tare + 0.5 * filled),
                C.milestone('3 mL HNO3 and 1 mL HCl on the sample in the vial', 1, 0.5 * hno3 + 0.5 * hcl, needs=[m_in]),
                C.milestone('digested in the Multiwave: the Pd dissolved (>= 98 %)', 2,
                            share / 0.98 * (1.0 if b.get('digested') else 0.5), met=bool(b.get('digested')) and share >= 0.98),
                C.milestone(m_mark, 1.5, t_dig is not None and filled_to_mark(w, vid, after=t_dig)),
                C.milestone(m_std, 1, len(made) / 3.0, needs=()),
                C.milestone('ICP-MS calibrated: three Pd standards measured', 1.5, n['n_cal'] / 3.0, needs=[m_std]),
                C.milestone('the digest (or its dilution) measured on the ICP-MS inside the calibrated range', 2,
                            1.0 if n['n_quant'] >= 1 else 0.5 * (n['n_rec'] >= 1), needs=[m_mark, 'ICP-MS calibrated: three Pd standards measured'])]

    return {'id': 'l4_pd_residue_s%s' % seed, 'level': 4, 'template': 'pd_residue',
            'kind': 'residual Pd of a Suzuki product: weigh (XPR), HNO3/HCl microwave digestion (Multiwave), make-up to the mark, ICP-MS (test-only: quant_analyzer)',
            'instruments': [MW, ICPMS, XPR], 'lab_config': lambda: lab_config([MW, ICPMS, XPR]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'pd_ug_per_g': ppm}}


TEMPLATES = {'acid_insoluble': (make_acid_insoluble, INS_CASES), 'uv_organic_sulfur': (make_uv_organic_sulfur, UVS_CASES),
             'mw_sulfur_ic': (make_mw_sulfur_ic, MWS_CASES), 'hydrolysis_fat': (make_hydrolysis_fat, HXF_CASES),
             'pd_residue': (make_pd_residue, PD_CASES)}
FIXED = [('acid_insoluble', 1, 'oxide'), ('acid_insoluble', 2, 'carbonate'), ('acid_insoluble', 3, 'metal'),
         ('uv_organic_sulfur', 1, 'mid'), ('uv_organic_sulfur', 2, 'low'), ('uv_organic_sulfur', 3, 'effluent'),
         ('mw_sulfur_ic', 1, 'mid'), ('mw_sulfur_ic', 2, 'low'), ('mw_sulfur_ic', 3, 'high'),
         ('hydrolysis_fat', 1, 'medium'), ('hydrolysis_fat', 2, 'lean'), ('hydrolysis_fat', 3, 'fatty'),
         ('pd_residue', 1, 'trace'), ('pd_residue', 2, 'high'), ('pd_residue', 3, 'trace')]


def make(template, seed, case=None, task_id=None):
    t = TEMPLATES[template][0](seed, case)
    if task_id:
        t['id'] = task_id
    return t


def variants(n, seed=0, templates=None):
    names = list(templates or TEMPLATES)
    R = random.Random('l4-digest-variants:%s' % seed)
    return [make(names[i % len(names)], R.randint(1000, 10 ** 9)) for i in range(n)]


def _fixed():
    out, k = [], {}
    for name, seed, case in FIXED:
        k[name] = k.get(name, 0) + 1
        out.append(make(name, seed, case, task_id='l4_%s_%d' % (name, k[name])))
    return out


TASKS = _fixed()

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2
