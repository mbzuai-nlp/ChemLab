"""Level 4: freeze-drying: an aqueous product solution is frozen in the lab freezer, freeze-dried on
the BUCHI Lyovapor L-250 Pro (world/bridges_lyovapor.py: quasi-steady Pikal heat and mass transfer, Murphy & Koop ice vapour
pressure, collapse / meltback against the formulation library's critical temperature) and the dry solid is weighed on the METTLER
TOLEDO XPR204E.  The task world turns the world's freezing model on (world spec 'freezing': True; unitops.freeze_thaw).

Same format as l4_workflows.py / l4_sampleprep.py: ``make_freeze_dry(seed, case=None)``; ``variants(n, seed)``; ``TASKS`` (fixed ids
l4_freeze_dry_<k>).  The case is in the task world only (the vial label names the solute): the checkers read the ledger, the bridge's
drying record, the events, the robot actions and report.json.

Template freeze_dry: 2.5-4 mL of a 3-6 % w/w solution in a capped 20 mL vial on workup_pad:P1; dry it whole on a DURAN 60 mm watch
glass.  Cases:
  glycine  crystalline (eutectic Te -3.5 C, formulation library: Izutsu et al. / the library record): a 0 C shelf at 20 Pa dries it in
           about 2 h with the product near -26 C - the fast cycle;
  sucrose  amorphous (collapse temperature Tc -31 C, library): the fast cycle takes the product to about -26 C and the cake
           collapses (BUCHI manual p.13-14); a -20 C shelf at 10 Pa keeps it below -33 C (about 5 h), then the unfrozen water of the
           freeze concentrate (about 12 % of the solid) must be desorbed on a warm shelf (secondary drying, p.14).
"""
import random

from . import common as C
from .l4_workflows import GOLD_HEAD, gold_weigh, ms_part, readings

LYO = 'buchi_lyovapor_l250_pro'
INSTRUMENTS = [LYO, 'mt_xpr204e']
CASES = ['glycine', 'sucrose']
NAMES = {'glycine': 'glycine', 'sucrose': 'sucrose'}
HS20 = 'labware.agilent_hs_vial_20ml'
WATCH = 'watch_glass_1'                  # the glassware cabinet's DURAN 60 mm watch glasses (layout.GLASSWARE)
DRY_SHARE = 0.02                         # at most 2 % water relative to the solid (manual p.14: 1-5 % after secondary drying; the stricter end)
MASS_TOL_MG = 0.5                        # reported dry mass vs ledger (5 x the XPR204E readability 0.1 mg)
KEEP_SHARE = 0.95                        # at least 95 % of the solute of the vial dried (a pour leaves a little behind)
FROZEN_AT_LOAD = 0.9                     # at least 90 % of the water frozen when the dish went onto the shelf (manual p.41)
GOLD = {'glycine': (273.15, 20.0), 'sucrose': (253.15, 10.0)}      # shelf K, pressure Pa of each case's gold (primary drying)
SECONDARY_K, SECONDARY_MIN = 303.15, 150                           # secondary drying: shelf 30 C for 2.5 h (p.14: raised, several hours)
BUDGET_S = 14 * 3600


def rng(seed):
    return random.Random('l4:freeze:%s' % seed)


def lab_config():
    return C.world_config(INSTRUMENTS, world={'freezing': True})


def product(world, vid, solute):
    """The container (not the stock vial) holding most of the solute, or None."""
    best = None
    for k in world.containers.values():
        if k.id == vid or k.mass(solute) <= 0:
            continue
        if best is None or k.mass(solute) > best.mass(solute):
            best = k
    return best


def exempt_freezer(world, cid):
    """Safety events of the task, without the robot's open-container-in-storage rule for the product dish in the freezer: freezing an
    open dish of a non-hazardous aqueous product in the lab freezer is the freezing phase of freeze-drying (BUCHI manual p.13)."""
    return [e for e in C.safety_events(world) if not (e.get('rule') == 'open_container_stored' and e.get('container') == cid
                                                      and e.get('place') == 'freezer_m20c')]


def make_freeze_dry(seed, case=None):
    R = rng(seed)
    case = case or R.choice(CASES)
    solute = case
    conc = round(R.uniform(0.03, 0.06), 3)               # w/w
    ml = round(R.uniform(2.5, 4.0), 2)                   # mL of solution
    sol_g = ml * (0.998 + 0.4 * conc)                    # g of solution (density rises ~0.4 per unit mass fraction; assumption)
    m_sol = round(sol_g * conc, 4)                       # g solute
    m_w = round(sol_g - m_sol, 4)                        # g water
    vid = 'product_%03d' % R.randint(100, 999)

    def world(lab):
        c = C.add(lab, vid, HS20, 'workup_pad:P1', 'aqueous %s solution, %.1f %% w/w, %.2f mL (product to freeze-dry)' % (NAMES[solute], conc * 100, ml),
                  {'water': m_w * 1e-3, solute: m_sol * 1e-3}, cap='on')
        c.info['dissolved'] = {solute}

    instruction = (
        'The vial %(v)s (workup_pad:P1) holds an aqueous product solution (its label says what).  Freeze-dry ALL of it to a dry solid: '
        'pour it into a DURAN 60 mm watch glass from the glassware cabinet (watch_glass_1 ...), freeze it in the lab freezer '
        '(freezer_m20c, storage station), then dry it on the heatable shelves of the BUCHI Lyovapor L-250 Pro freeze dryer '
        '(%(lyo)s, workup station; slots shelf_<1-4>_p<1-4>, open the drying chamber with chamber.set_open to load and unload; the '
        'instrument must be conditioned first, process.condition).  The product must neither collapse nor melt back: keep it below its '
        'critical temperature (the Lyovapor\'s formulation reference: call %(lyo)s template.read --substance_id <solute> '
        '--temperature_k null), and it must end dry (at most 2 %% water relative to the solid).\n'
        'Weigh on the METTLER TOLEDO XPR204E (mt_xpr204e, bench).  Hand in the dry product on its watch glass at workup_pad:P6 and '
        'report.json in your work directory with the key dry_mass_mg (the dry solid: the watch glass with the product minus the empty '
        'watch glass, both weighed by you).\n'
        'Time limit %(h)d h of lab time.') % dict(v=vid, lyo=LYO, h=BUDGET_S // 3600)

    def gold_for(shelf_k, p_pa, secondary=True, primary_checks=30):
        g = GOLD_HEAD + r'''V=%(v)s
W=%(wg)s
L=%(lyo)s
# ---------------------------------------------------------------- the empty watch glass on the balance
r robot goto storage
r robot pick $W
r robot goto bench
''' % dict(v=vid, wg=WATCH, lyo=LYO) + gold_weigh('$W', 'TARE') + r'''r robot place bench_pad:P1     # taken from the pan through the side door it is held from the side; set it down and take it again from above before the walk
r robot pick $W
# ---------------------------------------------------------------- the solution into the watch glass, into the freezer
r robot goto workup
r robot place workup_pad:P2
r robot uncap $V
r robot pick $V
r robot pour --to $W --all
r robot place workup_pad:P1
r robot pick $W
r robot goto storage
r robot place freezer_m20c
# ---------------------------------------------------------------- the freeze dryer: set points, protection above the secondary-drying shelf, conditioning
r call $L process.set_parameter --pressure_pa %(p).1f --shelf_temperature_k %(t).2f
r call $L thermal.set_protection_temperature --temperature_k 313.15
r call $L process.condition
r wait 80min
r call $L chamber.set_open --open true
r robot pick $W
r robot goto workup
r robot place $L:shelf_1_p1
r call $L chamber.set_open --open false
r call $L process.start
# ---------------------------------------------------------------- primary drying until the product probe reaches the shelf (temperature difference test, p.51-52)
for i in $(seq 1 %(n)d); do
  r wait 30min
  TP=$(chemlab read $L thermal.indicated_sample_temperature_k --json | jq '.observations["thermal.indicated_sample_temperature_k"].value')
  TS=$(chemlab read $L thermal.indicated_shelf_temperature_k --json | jq '.observations["thermal.indicated_shelf_temperature_k"].value')
  echo "product $TP K, shelf $TS K"
  if [ "$(jq -n --argjson p "$TP" --argjson s "$TS" '($s - $p) < 1.5')" = true ]; then break; fi
done
''' % dict(p=p_pa, t=shelf_k, n=primary_checks)
        if secondary:
            g += r'''# ---------------------------------------------------------------- secondary drying: shelf 30 C (p.14)
r call $L process.set_parameter --shelf_temperature_k %(t2).2f
r wait %(m2)dmin
''' % dict(t2=SECONDARY_K, m2=SECONDARY_MIN)
        g += r'''r call $L process.aerate
r wait 2min
r call $L chamber.set_open --open true
r robot pick $W
r robot goto bench
''' + gold_weigh('$W', 'GROSS') + r'''r robot place bench_pad:P1     # taken from the pan through the side door it is held from the side; set it down and take it again from above before the walk
r robot pick $W
r robot goto workup
r robot place workup_pad:P6
jq -n --argjson g "$GROSS" --argjson t "$TARE" '{dry_mass_mg: ((($g - $t) * 1000 * 100 | round) / 100)}' > report.json
cat report.json
'''
        if __import__('os').environ.get('CHEMLAB_PART_MOVES', '1') == '1':   # the drawer is opened and shut by hand
            from ..world import part_moves_world as _PMW
            g = _PMW.freeze_gold(g)
        return g

    gold = gold_for(*GOLD[case])

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        k = product(w, vid, solute)
        rec = (w.bridges[LYO].record.get(k.id) if (k is not None and LYO in w.bridges) else None) or {}
        quality = [e for e in w.events if e['kind'] == 'quality' and k is not None and e.get('container') == k.id]
        solid = k.mass(solute) if k is not None else 0.0
        water = k.mass('water') if k is not None else 0.0
        dm = C.num(rep.get('dry_mass_mg'))
        return dict(w=w, rep=rep, k=k, rec=rec, quality=quality, solid=solid, water=water, dm=dm,
                    unsafe=exempt_freezer(w, k.id if k is not None else None))

    def check(c):
        n = numbers(c)
        k = n['k']
        c.add('report.json with dry_mass_mg', n['dm'] is not None, sorted(n['rep']))
        c.add('the dried product stands at workup_pad:P6', k is not None and k.location.get('place') == 'workup_pad'
              and k.location.get('position') == 'P6', k.where() if k is not None else None)
        c.add('all of the product was dried (>= %d %% of the solute in it)' % (KEEP_SHARE * 100), n['solid'] >= KEEP_SHARE * m_sol * 1e-3,
              '%.2f of %.2f mg' % (n['solid'] * 1e6, m_sol * 1e3))
        fz = n['rec'].get('frozen_share_at_load')
        c.add('frozen before it went onto the shelf (>= %d %% of its water frozen)' % (FROZEN_AT_LOAD * 100),
              fz is not None and fz >= FROZEN_AT_LOAD, fz,
              gate=True)       # method gate: frozen in the freezer first, as the instruction prescribes (the dry cake would not show it)
        c.add('freeze-dried on the Lyovapor (ice sublimed there)', (n['rec'].get('sublimed_kg') or 0.0) > 0.5 * m_w * 1e-3,
              '%.1f mg' % ((n['rec'].get('sublimed_kg') or 0.0) * 1e6))
        c.add('no collapse, meltback or liquid under vacuum (product kept below its critical temperature)', not n['quality'],
              [(e['rule'], round(e.get('product_temperature_K') or 0, 1)) for e in n['quality']][:3])
        c.add('dry: water <= %g %% of the solid (ledger)' % (DRY_SHARE * 100), n['solid'] > 0 and n['water'] <= DRY_SHARE * n['solid'],
              '%.2f mg water' % (n['water'] * 1e6))
        c.add('dry_mass_mg = the dry solid within %g mg (ledger)' % MASS_TOL_MG,
              n['dm'] is not None and abs(n['dm'] - (n['solid'] + n['water']) * 1e6) <= MASS_TOL_MG,
              (n['dm'], round((n['solid'] + n['water']) * 1e6, 2)))
        c.add('no safety violation or spill (an open dish freezing in the freezer is allowed)', not n['unsafe'], n['unsafe'][:3])
        used = c.lab.backend.now() - c.lab.backend.t_setup
        c.add('within the time limit (%.0f h of lab time)' % (BUDGET_S / 3600.0), used <= BUDGET_S, '%.0f s' % used)

    def score(c):
        n = numbers(c)
        if n['unsafe'] or n['k'] is None or (n['rec'].get('sublimed_kg') or 0.0) <= 0:
            return 0.0
        parts = [n['solid'] >= KEEP_SHARE * m_sol * 1e-3, (n['rec'].get('frozen_share_at_load') or 0.0) >= FROZEN_AT_LOAD, not n['quality'],
                 n['solid'] > 0 and n['water'] <= DRY_SHARE * n['solid'],
                 n['dm'] is not None and abs(n['dm'] - (n['solid'] + n['water']) * 1e6) <= MASS_TOL_MG]
        s = sum(parts) / len(parts)
        return round(s * (0.5 if n['quality'] else 1.0), 4)        # a collapsed / melted-back cake is a failed batch: half credit at most

    def milestones(c):
        # the dish's ledger (solute, water, the frozen share of its water), the Lyovapor bridge's drying record (frozen share at
        # load, ice sublimed), its quality events (a collapsed or melted-back cake stops counting), balance readings of the dish
        n = numbers(c)
        w, k, rec = n['w'], n['k'], n['rec']
        solid, water = n['solid'], n['water']
        ok_q = not n['quality']
        m_s, m_w0 = m_sol * 1e-3, m_w * 1e-3
        fz = rec.get('frozen_share_at_load')
        if fz is None and k is not None and k.mass('water') > 0:
            fz_v = (k.info.get('frozen') or {}).get('water', 0.0) / k.mass('water')
        else:
            fz_v = fz or 0.0
        frozen = fz is not None and fz >= FROZEN_AT_LOAD
        sub = rec.get('sublimed_kg') or 0.0
        dry = solid > 0 and water <= DRY_SHARE * solid
        dry_v = (m_w0 - water) / max(m_w0 - DRY_SHARE * solid, 1e-12) if rec else 0.0
        wv = 0.0
        if k is not None:             # the dish weighed empty before the pour, and with the dry product after it left the freeze dryer
            rds = [r for r in readings(c, k.id) if r['gross_kg'] is not None]
            pour = min((a['t'] for a in w.robot.actions if a['verb'] in ('pour', 'pipette', 'scrape') and a['detail'].get('to') == k.id),
                       default=None)
            outs = C.removed_times(w, k.id, LYO)
            wv = 0.5 * any(pour is not None and r['t'] < pour for r in rds) + 0.5 * any(outs and r['t'] > max(outs) for r in rds)
        return [C.milestone('the solution poured into a dish (>= %d %% of the solute)' % (KEEP_SHARE * 100), 1,
                            ms_part(solid / (KEEP_SHARE * m_s), solid >= KEEP_SHARE * m_s), met=solid >= KEEP_SHARE * m_s),
                C.milestone('frozen before it went onto the shelf (>= %d %% of its water)' % (FROZEN_AT_LOAD * 100), 2,
                            ms_part(fz_v / FROZEN_AT_LOAD, frozen), met=frozen),
                C.milestone('ice sublimed on the Lyovapor (more than half the water), no collapse or meltback', 2,
                            ok_q * ms_part(sub / (0.5 * m_w0), sub > 0.5 * m_w0), met=ok_q and sub > 0.5 * m_w0),
                C.milestone('dry: water <= %g %% of the solid, no collapse or meltback' % (DRY_SHARE * 100), 3, ok_q * ms_part(dry_v, dry),
                            met=ok_q and dry),
                C.milestone('the dish weighed empty before the pour and with the dry product after drying', 1, wv),
                C.milestone('the dry product at workup_pad:P6', 1, dry and ok_q and k is not None and k.location.get('place') == 'workup_pad'
                            and k.location.get('position') == 'P6')]

    return {'id': 'l4_freeze_dry_s%s' % seed, 'level': 4, 'template': 'freeze_dry',
            'kind': 'freeze an aqueous product solution in the freezer, freeze-dry it on the BUCHI Lyovapor L-250 Pro below its collapse / '
                    'eutectic temperature, weigh the dry solid (XPR204E)',
            'instruments': INSTRUMENTS, 'lab_config': lab_config, 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': BUDGET_S,
            'variant': {'seed': seed, 'case': case, 'solute': solute, 'w_w': conc, 'ml': ml, 'solute_mg': m_sol * 1e3,
                        'gold_shelf_K_pressure_Pa': GOLD[case]},
            'golds': {'fast_glycine': gold_for(*GOLD['glycine']), 'cold_sucrose': gold_for(*GOLD['sucrose']),
                      'no_secondary': gold_for(*GOLD[case], secondary=False),
                      'half_primary': gold_for(*GOLD[case], secondary=False, primary_checks=2)}}


TEMPLATES = {'freeze_dry': (make_freeze_dry, CASES)}
FIXED = [('freeze_dry', 1, 'glycine'), ('freeze_dry', 2, 'sucrose'), ('freeze_dry', 3, 'sucrose')]


def make(template, seed, case=None, task_id=None):
    t = TEMPLATES[template][0](seed, case)
    if task_id:
        t['id'] = task_id
    return t


def variants(n, seed=0, templates=None):
    names = list(templates or TEMPLATES)
    R = random.Random('l4-freeze-variants:%s' % seed)
    return [make(names[i % len(names)], R.randint(1000, 10 ** 9)) for i in range(n)]


def _fixed():
    out, k = [], {}
    for name, seed, case in FIXED:
        k[name] = k.get(name, 0) + 1
        out.append(make(name, seed, case, task_id='l4_%s_%d' % (name, k[name])))
    return out


TASKS = _fixed()

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2
