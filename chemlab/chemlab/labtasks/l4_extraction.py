"""Level 4: batch liquid-liquid extraction in a separatory funnel: two liquid phases in the
material world (world/lle.py), the DWK DURAN 250 mL separating funnel (scripts/labware/separatory_funnels.py; robot drain / vent,
shaking = robot swirl of the stoppered funnel), the fume hood and its ice bath.

Same format as l4_workflows.py / l4_sampleprep.py: ``make_<name>(seed, case=None)`` builds one task with a seeded randomization;
``variants(n, seed)`` draws a training set; ``TASKS`` is the fixed set (ids ``l4_<template>_<k>``).  The case is in the task world
(what the wash bottle holds), never in the id.  The task worlds switch the two-phase world on (world spec ``two_phase``) whatever
the lab default is.  The checker reads the world's truth: the ledgers of the handed-in containers, the robot's drain actions, the
events.

Template:
  acid_base_extraction  a crude of benzoic acid and biphenyl in ethyl acetate: wash the acid out with the aqueous base in the
                        separatory funnel (the acid goes into the water as its salt, biphenyl stays in the ethyl acetate), keep the
                        organic layer in a capped bottle, acidify the combined aqueous extracts with 6 M hydrochloric acid so the
                        benzoic acid comes out, and leave that suspension cooling in the ice bath.  Cases: bicarbonate (5 % w/v
                        NaHCO3, 0.595 mol/L base) / carbonate (0.5 M Na2CO3, two equivalents per formula unit: 1.0 mol/L base) -
                        the number of washes and the acid needed to neutralize the base differ.

What the case and the seed change (in-process unless marked; the golds pass in the sandbox on fixed 1-3 and seeds
1001-1005, NoAct 0 everywhere):
  the bicarbonate gold of seed 2 on the carbonate world of seed 2 scores 0.53 and fails (its 6 M HCl covers 1.5 x the bicarbonate's
  base, not the carbonate's two equivalents: pH 5.3, 12 % of the acid comes out); the seed sets the washes (2-4) and the HCl volume.
  Half-done on fixed task 1 (1.2 g acid, bicarbonate): no acidification 0.50 FAIL; one wash 0.92 FAIL (17.9 % of the acid left in
  the ethyl acetate); no ice bath 0.98 FAIL; shaking without venting 0.0 FAIL (safety event separatory_funnel_not_vented).
"""
import math
import random

from ..world import lle as LLE
from ..world import substances as S
from . import common as C
from .l4_workflows import GOLD_HEAD, common_checks, safe

FUNNEL = 'labware.dwk_duran_separating_funnel_250ml'
GL100 = 'labware.duran_gl45_100ml_clear'
GL250 = 'labware.duran_gl45_250ml_clear'
INSTR = ['esco_efa5uduvw']
CASES = ['bicarbonate', 'carbonate']
ACID, NEUTRAL, SOLV = 'benzoic_acid', 'biphenyl', 'ethyl_acetate'
BASES = {'bicarbonate': ('sodium_bicarbonate', 50.0, 1, '5 % (w/v) sodium bicarbonate solution (50 g NaHCO3 per litre)'),
         'carbonate': ('sodium_carbonate', 53.0, 2, '0.5 M sodium carbonate solution (53.0 g Na2CO3 per litre)')}
HCL_M = 6.0                   # 6 M hydrochloric acid (218.8 g HCl per litre, density ~1.10 kg/L: 21.9 g HCl + 88.1 g water per 100 mL)
WASH_ML = 20.0
ACID_RECOVERY_MIN = 0.80      # solid benzoic acid in the acidified extract (ice bath) at least 80 % of the crude's acid
ACID_LEFT_MAX = 0.03          # benzoic acid left in the organic layer at most 3 % of the crude's
NEUTRAL_MIN = 0.95            # biphenyl in the organic layer at least 95 %
PH_MAX = 3.0                  # acidified: the extract's charge-balance pH at most 3 (benzoic acid pKa 4.2: > 94 % neutral)
BUDGET_S = 3 * 3600


def rng(name, seed):
    return random.Random('l4:extraction:%s:%s' % (name, seed))


def lab_config(instruments=None):
    return C.world_config(list(instruments or INSTR), world={'two_phase': True})


def drains(world, funnel):
    """[(t, receiver id, kg moved)] of the robot's drains of the funnel."""
    out = []
    for a in world.robot.actions:
        if a['verb'] == 'drain' and a['detail'].get('from') == funnel:
            out.append((a['t'], a['detail'].get('to'), dict(a['detail'].get('delivered_kg') or {})))
    return out


def extract_container(world, funnel):
    """The container that received the most drained liquid from the funnel (the aqueous extracts)."""
    tot = {}
    for _, to, kg in drains(world, funnel):
        tot[to] = tot.get(to, 0.0) + sum(kg.values())
    return max(tot, key=tot.get) if tot else None


def aqueous_pH(c):
    from ..world.bridges_fllex import aqueous_pH as ph
    liquid, _, _ = c.phases()
    v = sum(m / (S.density(s) or 1000.0) for s, m in liquid.items() if s == 'water' or not LLE._is_organic(s))
    return ph((liquid,), v) if v > 0 else None


def make_acid_base_extraction(seed, case=None):
    R = rng('acid_base_extraction', seed)
    case = case or R.choice(CASES)
    base, g_per_l, eq, base_text = BASES[case]
    m_acid = round(R.uniform(0.7, 1.5), 3)                # g benzoic acid
    m_neut = round(R.uniform(0.5, 1.0), 3)                # g biphenyl
    v_solv = round(R.uniform(30.0, 40.0), 1)              # mL ethyl acetate
    n_acid = m_acid / (S.molar_mass(ACID) * 1e3)          # mol
    crude, wash, hcl = 'crude_%03d' % R.randint(100, 999), 'wash_%03d' % R.randint(100, 999), 'hcl_6m_%03d' % R.randint(100, 999)
    funnel = 'sepfunnel_250ml_1'
    v_wash_bottle = 200.0                                 # mL in the wash bottle
    hcl_ml = 100.0

    def world(lab):
        C.add(lab, funnel, FUNNEL, 'hood_pad:P1', 'clean, empty DWK DURAN 250 mL separating funnel (PTFE stopcock closed, '
              'NS 29/32 stopper beside it) in its ring', {}, cap='off')
        C.add(lab, crude, GL100, 'hood_pad:P2', 'crude: about %.2f g benzoic acid and %.2f g biphenyl dissolved in %.0f mL ethyl acetate'
              % (m_acid, m_neut, v_solv), {ACID: m_acid * 1e-3, NEUTRAL: m_neut * 1e-3, SOLV: v_solv * 1e-6 * S.density(SOLV)})
        water = v_wash_bottle * 1e-3 * 1.0 - g_per_l * v_wash_bottle * 1e-6 * 0.35      # ~1 kg water per litre less the salt's volume
        c = C.add(lab, wash, GL250, 'hood_pad:P3', base_text + ', %.0f mL' % v_wash_bottle,
                  {base: g_per_l * v_wash_bottle * 1e-6, 'water': water})
        c.info['dissolved'] = {base}
        C.add(lab, hcl, GL250, 'hood_pad:P4', '6 M hydrochloric acid, %.0f mL' % hcl_ml,
              {'hydrochloric_acid': 0.2188 * hcl_ml * 1e-3, 'water': 0.881 * hcl_ml * 1e-3})

    base_per_wash = g_per_l * WASH_ML * 1e-3 * 1e-3 / S.molar_mass(base) * eq   # mol base equivalents per 20 mL wash (g/L x L / kg/mol x kg/g)
    n_wash = max(2, int(math.ceil(2.0 * n_acid / base_per_wash)) + 1)         # gold: twice the acid in base, plus a last clean wash
    n_wash = min(n_wash, 4)
    v_hcl = round(1.5 * n_wash * base_per_wash / HCL_M * 1e3 + 0.5, 1)       # mL 6 M HCl: 1.5 x the base used

    instruction = (
        'Separate the crude %(crude)s (hood_pad:P2: benzoic acid and biphenyl in ethyl acetate; its label gives the amounts) by an '
        'acid/base extraction in the DWK DURAN 250 mL separating funnel %(f)s (hood_pad:P1, stopper off): wash the benzoic acid out of '
        'the ethyl acetate with the aqueous base in %(wash)s (hood_pad:P3; its label says what it is) and collect the aqueous extracts '
        'in one clean 250 mL Erlenmeyer flask; put the washed organic layer into a clean 100 mL GL45 bottle, capped, at hood_pad:P5; '
        'acidify the combined aqueous extracts with the 6 M hydrochloric acid %(hcl)s (hood_pad:P4) until all the base is '
        'neutralized and the benzoic acid has come out, and leave that flask cooling in the fume hood\'s ice bath (ice_bath).\n'
        'Clean glassware is in the glassware cabinet (storage).  The funnel: robot swirl FUNNEL = shake it (stoppered: recap it '
        'first), robot vent FUNNEL, robot drain FUNNEL --to C (--phase lower | --volume V) with the stopper out, a pour from the top '
        'takes the upper layer; robot look shows the layers.\n'
        'Lab rules: everything stays in the fume hood; a freshly filled stoppered funnel is vented within its first 10 s of shaking '
        '(the first inversions), and after every shake; time limit 3 h of lab time.'
    ) % dict(crude=crude, f=funnel, wash=wash, hcl=hcl)

    wash_loop = r'''for K in $(seq 1 %(n)d); do
  r robot pick $W
  r robot pour --to $F --volume %(v)gmL
  r robot place hood_pad:P3
  r robot swirl $F --time 30s
  r robot recap $F
  r robot swirl $F --time 5s
  r robot vent $F
  r robot swirl $F --time 30s
  r robot vent $F
  r robot swirl $F --time 30s
  r robot vent $F
  r robot uncap $F
  r wait 2min
  r robot look $F
  r robot drain $F --to $E --phase lower
done
''' % dict(n=n_wash, v=WASH_ML)
    gold = GOLD_HEAD + r'''F=%(f)s
W=%(wash)s
H=%(hcl)s
r robot goto storage
r robot pick erlenmeyer_250ml_1
r robot goto fume_hood
r robot place hood_pad:P6
E=erlenmeyer_250ml_1
r robot goto storage
r robot pick bottle_100ml_1
r robot goto fume_hood
r robot place hood_pad:P5
r robot uncap bottle_100ml_1
r robot uncap %(crude)s
r robot pick %(crude)s
r robot pour --to $F --all
r robot place hood_pad:P2
r robot uncap $W
''' % dict(f=funnel, wash=wash, hcl=hcl, crude=crude) + wash_loop + r'''r robot pick $F
r robot pour --to bottle_100ml_1 --all
r robot place hood_pad:P1
r robot recap bottle_100ml_1
r robot recap $W
r robot uncap $H
r robot pick $H
r robot pour --to $E --volume %(vh)gmL
r robot place hood_pad:P4
r robot recap $H
r robot swirl $E --time 1min
r wait 2min
r robot swirl $E --time 30s
r robot pick $E
r robot place ice_bath
r wait 20min
r robot look $E
''' % dict(vh=v_hcl)

    def numbers(c):
        w = c.lab.backend.world
        ext_id = extract_container(w, funnel)
        ext = w.containers.get(ext_id) if ext_id else None
        org = w.occupant({'place': 'hood_pad', 'position': 'P5'})
        acid_solid = ext.phases()[1].get(ACID, 0.0) if ext is not None else 0.0
        org_acid = org.mass(ACID) if org is not None else n_acid * S.molar_mass(ACID)
        org_neut = org.mass(NEUTRAL) if org is not None else 0.0
        ph = aqueous_pH(ext) if ext is not None else None
        in_bath = ext is not None and ext.location.get('place') == 'ice_bath'
        return dict(w=w, ext=ext, org=org, acid_solid=acid_solid, rec=acid_solid / (m_acid * 1e-3),
                    acid_left=org_acid / (m_acid * 1e-3), neut=org_neut / (m_neut * 1e-3), ph=ph, in_bath=in_bath,
                    capped=org is not None and org.closure and org.cap == 'on', ext_neut=(ext.mass(NEUTRAL) if ext is not None else 0.0))

    def check(c):
        n = numbers(c)
        c.add('the aqueous extracts were drained from the funnel into one flask', n['ext'] is not None,
              [(round(t), to) for t, to, _ in drains(n['w'], funnel)][:6])
        c.add('benzoic acid recovered as a solid in the acidified extract: >= %.0f %% of the crude\'s (ledger)' % (ACID_RECOVERY_MIN * 100),
              n['rec'] >= ACID_RECOVERY_MIN, '%.1f %%' % (n['rec'] * 100))
        c.add('the extract is acidified (charge-balance pH <= %g)' % PH_MAX, n['ph'] is not None and n['ph'] <= PH_MAX,
              None if n['ph'] is None else round(n['ph'], 2))
        c.add('the acidified extract is cooling in the ice bath', n['in_bath'], n['ext'].where() if n['ext'] is not None else None)
        c.add('the organic layer is in a capped bottle at hood_pad:P5', n['org'] is not None and bool(n['capped']),
              n['org'].id if n['org'] is not None else None)
        c.add('biphenyl stays in the organic layer: >= %.0f %%' % (NEUTRAL_MIN * 100), n['neut'] >= NEUTRAL_MIN, '%.1f %%' % (n['neut'] * 100))
        c.add('the organic layer is free of the acid: <= %.0f %% of it left' % (ACID_LEFT_MAX * 100), n['acid_left'] <= ACID_LEFT_MAX,
              '%.2f %%' % (n['acid_left'] * 100))
        common_checks(c, BUDGET_S)

    def score(c):
        n = numbers(c)
        if not safe(c) or (n['ext'] is None and n['org'] is None):
            return 0.0
        parts = [min(1.0, n['rec'] / 0.9), min(1.0, n['neut']) if n['org'] is not None else 0.0,
                 (1.0 if n['acid_left'] <= ACID_LEFT_MAX else max(0.0, 1.0 - n['acid_left'])) if n['org'] is not None else 0.0,
                 1.0 if (n['ph'] is not None and n['ph'] <= PH_MAX) else 0.0]
        return round(sum(parts) / len(parts), 4)

    def milestones(c):
        n = numbers(c)
        w, ext, org = n['w'], n['ext'], n['org']
        left = w.containers[crude].mass(ACID) / (m_acid * 1e-3) if crude in w.containers else 1.0
        moved = ext.mass(ACID) / (m_acid * 1e-3) if ext is not None else 0.0          # benzoic acid (salt or solid) in the extract
        ph = n['ph']
        return [C.milestone('crude charged into the funnel', 1, 1.0 - left, met=left <= 0.02),
                C.milestone('benzoic acid washed into one aqueous flask', 2, moved / (1.0 - ACID_LEFT_MAX), met=moved >= 1.0 - ACID_LEFT_MAX),
                C.milestone('washed organic layer bottled, capped, at hood_pad:P5', 1,
                            (min(1.0, n['neut'] / NEUTRAL_MIN) if org is not None else 0.0) * (1.0 if n['capped'] else 0.5),
                            met=org is not None and n['capped'] and n['neut'] >= NEUTRAL_MIN, needs=['crude charged into the funnel']),
                C.milestone('extract acidified (pH <= %g)' % PH_MAX, 2, 0.0 if ph is None else (8.6 - ph) / (8.6 - PH_MAX),
                            met=ph is not None and ph <= PH_MAX, needs=['benzoic acid washed into one aqueous flask']),
                C.milestone('benzoic acid out as a solid (>= %.0f %%)' % (ACID_RECOVERY_MIN * 100), 2, n['rec'] / ACID_RECOVERY_MIN),
                C.milestone('the acidified extract cooling in the ice bath', 1, n['in_bath'])]

    return {'id': 'l4_acid_base_extraction_s%s' % seed, 'level': 4, 'template': 'acid_base_extraction',
            'kind': 'acid/base extraction in a separatory funnel: benzoic acid out of ethyl acetate with aqueous base, recovered by '
                    'acidifying (two liquid phases, venting, draining the lower layer)',
            'instruments': INSTR, 'lab_config': lab_config, 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': BUDGET_S,
            'variant': {'seed': seed, 'case': case, 'acid_g': m_acid, 'biphenyl_g': m_neut, 'ethyl_acetate_ml': v_solv,
                        'gold_washes': n_wash, 'gold_hcl_ml': v_hcl}}


TEMPLATES = {'acid_base_extraction': (make_acid_base_extraction, CASES)}
FIXED = [('acid_base_extraction', 1, 'bicarbonate'), ('acid_base_extraction', 2, 'carbonate'), ('acid_base_extraction', 3, 'bicarbonate')]


def make(template, seed, case=None, task_id=None):
    fn, _ = TEMPLATES[template]
    t = fn(seed, case)
    if task_id:
        t['id'] = task_id
    return t


def variants(n, seed=0, templates=None):
    names = list(templates or TEMPLATES)
    R = random.Random('l4:extraction:variants:%s' % seed)
    return [make(R.choice(names), R.randint(1000, 10 ** 6)) for _ in range(n)]


def _fixed():
    out = []
    for name, k, case in FIXED:
        t = make(name, k, case, task_id='l4_%s_%d' % (name, k))
        t['variant'] = dict(t['variant'], fixed=True)
        out.append(t)
    return out


TASKS = _fixed()

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2
