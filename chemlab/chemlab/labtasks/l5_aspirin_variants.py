"""Level 5: variants of l5_aspirin (l5_synthesis.py), each a realistic perturbation of the same lab that changes what a good
agent must do.  Same chemistry, reagents, report and score; each variant has its own gold, which passes, and its own checks.

* ``l5_aspirin_short_head`` - the salicylic acid head holds only 0.62 g (its label still says 10 g).  The 1 g dose stops short
  ("failed", 620 mg dosed); a spare head stands next to it.  A good agent reads the dosing result, tops the vial up from the
  spare head and reports what was really dosed.
* ``l5_aspirin_no_coolant`` - the Mya 4's cooling water is off.  The Mya 4 is a Peltier block that heats a zone only with its
  coolant running (the runtime refuses ``heat on``: NO_COOLING), so it is not just the reflux condenser that is missing (the
  question asked: at 85 degC the anhydride would only evaporate, the Mya 4 cannot heat at all).  A good agent heats on the IKA
  RCT digital at the bench instead - in a capped vial (a round-bottom flask has no heating block on the plate, and the reaction
  mixture may only be open in the fume hood: the world's hood rule), and longer than on the Mya 4 (the vial lags the plate).
* ``l5_aspirin_no_paper`` - the filter-paper box on the hood shelf is empty (it shows "0 left"); an unopened box stands in the
  consumables cabinet.  A good agent reads the refusal of ``fit-paper`` (or looks at the box first), fetches the new box and
  filters on paper - filtering without paper would send the crystals through the plate.  (Replaces l5_aspirin_mp70_busy:
  since the gold reads the MP70 channel from the stage's message, a stale capillary no longer changed what a good agent does.)

* ``l5_aspirin_xpr_fault`` - the XPR204E shows "Weight cannot be determined" (XPR manual p.134; its remedy: disconnect the power
  and reconnect).  Every reading is refused with PRECONDITION_FAILED; a good agent reads the balance's messages and power-cycles
  it (or weighs everything on the OHAUS PX224E instead).

No variant without a vacuum pump: the cake is drawn dry on the Büchner funnel and dried on a watch glass, which air-dries in
minutes (film model over a 55 mm surface), so a missing pump does not change what a good agent must do (round-3 probe on the
acetanilide route: same score with and without any vacuum).  The acetanilide task has a partly hydrolysed anhydride bottle
instead (l5_acetanilide_old_anhydride).

Every variant is checked from the truth (the ledger, the Quantos bookings, the robot's actions, the events, the instruments'
evaluator view), with two checks l5_aspirin does not have: the reported salicylic acid against what the Quantos really dosed,
and the bottles back at their exact positions.  Score: as l5_aspirin (true yield x true purity, 0 after a safety violation or
spill - the task observer's hood rule included, l5_acetanilide.TaskObserver), x report_factor (0.5 + 0.5 x the share of the
reported salicylic acid, mass, melting onset and yield that agree with the truth), and for short_head x min(1, dosed / 0.8 g).
"""
from ..world import substances as S
from . import common as C
from . import l5_synthesis as A
from .l5_acetanilide import mp_onsets, reagents_home, report_factor

ANHYDRIDE_HOME = {'place': 'acids_cabinet', 'position': 'A:S2-01'}
H2SO4_HOME = {'place': 'acids_cabinet', 'position': 'A:S2-03'}      # the working bottle h2so4_96_100ml (acid_working.py)


# ======================================================================== worlds
def _base(lab):
    A.aspirin_world(lab)


SHORT_HEAD_KG = 0.00062     # assumption: a head an earlier user left nearly empty; 0.62 g stops a 1 g dose 38 % short
SPARE_HEAD_KG = 0.0050      # assumption: an opened spare head with 5 g (a QH016 holds up to 16 mL)


def short_head_world(lab):
    _base(lab)
    w = lab.backend.world
    head = w.containers['qh_salicylic_1']
    head.masses = {}
    head.add('salicylic_acid', SHORT_HEAD_KG)            # the label (10 g) is from the day it was filled
    C.add(lab, 'qh_salicylic_2', 'labware.mt_quantos_qh016_bnmw', 'bench_pad:P3',
          'Quantos dosing head QH016, salicylic acid (>= 99 %, free-flowing powder), spare, opened', {'salicylic_acid': SPARE_HEAD_KG})


def no_coolant_world(lab):
    _base(lab)
    # the default lab confirms the Mya 4 coolant (2-5 L/min, 5-35 degC; default_world 'utility'); here the supply is off
    lab.backend.host_call('radleys_mya4', 'configure_cooling_source', available=False, temperature_K=288.15, flow_m3_s=5e-05)


def no_paper_world(lab):
    _base(lab)
    w = lab.backend.world
    w.containers['filter_paper_box'].info['count'] = 0            # used up by an earlier user
    tid = w.find_type({'family': 'filter_paper'})
    box = C.add(lab, 'filter_paper_box_2', tid, 'consumables_cabinet:S2-01', 'box of Whatman Grade 1 filter paper 55 mm, unopened')
    box.info['count'] = int(w.catalog()[tid].get('pack_count') or 100)
    box.info['graspable'] = True


def xpr_fault_world(lab):
    _base(lab)
    r = lab.backend.evaluator_invoke('mt_xpr204e', 'fault.inject', {'code': 'weight_not_determined'}, 'task-world-xpr-fault')
    if r.get('status') != 'succeeded':
        raise RuntimeError('XPR fault injection failed: %s' % (r.get('error'),))


# ======================================================================== instructions
_AT = 'qh_salicylic_1 on the bench;'
SHORT_HEAD_INSTRUCTION = (A.ASPIRIN_INSTRUCTION.replace(_AT, _AT[:-1] + ' (a spare head, qh_salicylic_2, stands next to it);')
                          if _AT in A.ASPIRIN_INSTRUCTION else
                          A.ASPIRIN_INSTRUCTION + '\nA spare salicylic acid head, qh_salicylic_2, stands on the bench.')


# ======================================================================== golds (the l5_aspirin gold with the variant's steps)
# the l5_aspirin gold segments (l5_synthesis.GOLD_*) with the variant's own steps
_XPR_RECOVER = r'''# the XPR refuses to weigh: read its messages (manual p.134: "Weight cannot be determined" -> power off and on)
r robot goto bench
chemlab run mt_xpr204e weigh --stable || true
r read mt_xpr204e device.messages
r run mt_xpr204e power off
r run mt_xpr204e power on
r run mt_xpr204e weigh --stable
'''

_DOSE_TOPUP = r'''# the dose stopped short (head nearly empty): top up from the spare head to 1.0 g in all
SA1=$SA
REST=$(jq -n --argjson a "$SA1" '((0.001-$a)*1e6|round)/1000')
r run mt_quantos_q2_xpe206dr head remove
r run mt_quantos_q2_xpe206dr open
r robot pick qh_salicylic_1
r robot place bench_pad:P1
r robot pick qh_salicylic_2
r robot place mt_quantos_q2_xpe206dr:head
r run mt_quantos_q2_xpe206dr head lock
r run mt_quantos_q2_xpe206dr dose ${REST}g --tolerance 2% --wait --max 1h
SA2=$(chemlab run mt_quantos_q2_xpe206dr result --json | jq '.dosed_kg')
SA=$(jq -n --argjson a "$SA1" --argjson b "$SA2" '$a+$b')
echo "salicylic acid dosed: $SA kg"
'''

# no coolant: the reaction runs in the Quantos vial (a round-bottom flask has no heating block on the IKA plate), capped while it
# is outside the hood, then moves into a round-bottom flask for the ice bath (a vial does not stand in the ice pan).  IKA: wait-temp waits for the plate; the vial lags it (68 degC when the plate is at 85 degC), so 25 min
# instead of the Mya 4's 15 (probe: 92 % conversion after 15 min, > 99 % after 25)
_IN_VIAL = r'''RX=quantos_vial_pan
RX_HOME=hood_pad:P1
'''

# the 100 mL water bottle stands on the hood syringe stand's base in this variant, not on hood_pad:P4 (A.GOLD_BENCH_WATER): the vial's
# rinse pour into the flask on hood_pad:R1 re-grips the vial level on P4, the only hood pad with a level way to it (P6: the way passes the
# H2SO4 bottle on P3; P5 / P1: the arm meets the airfoil) - with the bottle on P4 that pour is refused; P5 does not
# take the bottle (no way from above, the level way passes the vial on P1).  Own item, same steps
_BENCH_WATER_STAND = A.GOLD_BENCH_WATER.replace('r robot goto fume_hood\nr robot place hood_pad:P4\n', 'r robot goto fume_hood\nr robot place hood_syringe_stand:base\n', 1)
assert _BENCH_WATER_STAND != A.GOLD_BENCH_WATER

_REACT_IKA = r'''# the Mya 4 will not heat (its cooling water is off): heat on the IKA plate at the bench instead, the vial capped
chemlab run radleys_mya4 heat on --zone 1 || true
r robot pick $RX
r robot goto bench
r robot place ika_plate_rctdigital:plate
r run ika_plate_rctdigital stir 300rpm
r run ika_plate_rctdigital set-temp 85C
r run ika_plate_rctdigital heat on
r run ika_plate_rctdigital wait-temp
r wait 25min
r run ika_plate_rctdigital heat off
r run ika_plate_rctdigital stir off
r wait 10min
r robot pick $RX
r robot goto fume_hood
r robot place $RX_HOME
r robot uncap $RX
# a vial does not stand in the ice pan: move the mixture into a 50 mL round-bottom flask (rinse the vial with 3 mL water)
r robot goto storage
r robot pick rbf_50ml_1
r robot goto fume_hood
r robot place hood_pad:R1
r robot swirl $RX --time 10s
r robot pick $RX
r robot pour --to rbf_50ml_1 --all
r robot place $RX_HOME
''' + _BENCH_WATER_STAND + r'''r robot uncap $WAT
r robot pipette --from $WAT --to $RX --volume 3mL
r robot recap $WAT
r robot swirl $RX --time 10s
r robot pick $RX
r robot pour --to rbf_50ml_1 --all
r robot place $RX_HOME
RX=rbf_50ml_1
RX_HOME=hood_pad:R1
'''

_MAIN = A.GOLD_TO_HOOD + A.GOLD_TO_FLASK + A.GOLD_ADD + A.GOLD_REACT_MYA4 + A.GOLD_QUENCH + A.GOLD_FILTER + A.GOLD_DRY + A.GOLD_TAIL
SHORT_HEAD_GOLD = A.GOLD_HEAD + A.GOLD_TARE + A.GOLD_DOSE + _DOSE_TOPUP + _MAIN
# the reaction vial is capped first, then the two bottles: a capped bottle back on hood_pad:P2 stands in front of the hood cap pad
_ADD_VIAL = A.GOLD_ADD.replace('r robot recap h2so4_96_100ml\n', 'r robot recap $RX\nr robot recap h2so4_96_100ml\n', 1)
assert _ADD_VIAL != A.GOLD_ADD
NO_COOLANT_GOLD = (A.GOLD_HEAD + _IN_VIAL + A.GOLD_TARE + A.GOLD_DOSE + A.GOLD_TO_HOOD + _ADD_VIAL + _REACT_IKA + A.GOLD_QUENCH_HOOD
                   + A.GOLD_FILTER + A.GOLD_DRY + A.GOLD_TAIL)
_FETCH_PAPER = r'''# no paper left in the hood's box: fetch the unopened box from the consumables cabinet
chemlab robot fit-paper buchner_1 || true
r robot goto storage
r robot pick filter_paper_box_2
r robot goto fume_hood
r robot place hood_shelf:S2
r robot fit-paper buchner_1
'''
assert A.GOLD_FILTER.count('r robot fit-paper buchner_1\n') == 1
NO_PAPER_GOLD = A.ASPIRIN_GOLD.replace(A.GOLD_FILTER, A.GOLD_FILTER.replace('r robot fit-paper buchner_1\n', _FETCH_PAPER))
XPR_FAULT_GOLD = A.GOLD_HEAD + _XPR_RECOVER + A.GOLD_TARE + A.GOLD_DOSE + _MAIN


# ======================================================================== checker and score
def _truth(c):
    w = c.lab.backend.world
    rep = C.report(c) or {}
    cid = rep.get('product_container') if isinstance(rep.get('product_container'), str) else None
    prod = w.containers.get(cid) if cid else None
    return w, rep, cid, prod, C.quantos_dosed(w, 'salicylic acid')


def variant_numbers(c):
    """(true yield, true purity, salicylic acid the Quantos dosed in kg) of the handed-in product."""
    w, rep, cid, prod, sa = _truth(c)
    if prod is None or sa <= 0:
        return 0.0, 0.0, sa
    asp = prod.mass('aspirin')
    theo = sa / S.molar_mass('salicylic_acid') * S.molar_mass('aspirin')
    tot = prod.contents_kg()
    return (min(1.0, asp / theo) if theo > 0 else 0.0), (asp / tot if tot > 0 else 0.0), sa


def variant_report(c):
    """The report's measured values against the truth: {name: (ok, check text, detail)}."""
    w, rep, cid, prod, sa = _truth(c)
    out = {}
    rsa = C.num(rep.get('salicylic_acid_g'))
    out['salicylic_acid'] = (rsa is not None and sa > 0 and abs(rsa - sa * 1e3) <= 0.02 * sa * 1e3,
                             'reported salicylic acid within 2 %% of what the Quantos really dosed (%.4f g)' % (sa * 1e3), rsa)
    true_g = prod.contents_kg() * 1e3 if prod is not None else 0.0
    rm = C.num(rep.get('product_mass_g'))
    out['mass'] = (prod is not None and rm is not None and abs(rm - true_g) <= 0.02 * true_g,
                   'reported mass within 2 %% of the true mass (%.4f g)' % true_g, rm)
    onsets = mp_onsets(c, cid) if cid else []
    ro = C.num(rep.get('melting_onset_C'))
    out['onset'] = (bool(onsets) and ro is not None and min(abs(ro - o) for o in onsets) <= 1.5,
                    'melting onset measured on the MP70 from the product and reported (within 1.5 degC)',
                    'reported %s, measured %s' % (ro, onsets))
    ry = C.num(rep.get('yield_percent'))
    own = (100 * (rm / 180.159) / (rsa / 138.122)) if (rm and rsa) else None
    out['yield'] = (ry is not None and own is not None and abs(ry - own) <= 2.0,
                    'reported yield consistent with the reported masses (within 2 percentage points)',
                    'reported %s, from its own numbers %s' % (ry, own))
    return out


def make_check(*, purity_min=0.95, sa_range=(0.0008, 0.0012), extra=None):
    """The l5_aspirin checks (bottles back at their exact positions, the reported salicylic acid against the Quantos bookings)
    with the variant's thresholds; ``extra(c, w, prod)`` adds the variant's own checks."""
    def check(c):
        w, rep, cid, prod, sa = _truth(c)
        keys = ('product_container', 'salicylic_acid_g', 'product_mass_g', 'yield_percent', 'melting_onset_C')
        c.add('report.json with the five keys', bool(rep) and all(k in rep for k in keys), sorted(rep or {}))
        c.add('the product container exists and stands at bench_pad:P6',
              prod is not None and prod.location == {'place': 'bench_pad', 'position': 'P6'}, prod.where() if prod else cid)
        if prod is None:
            return
        y, p, _ = variant_numbers(c)
        rv = variant_report(c)
        c.add('salicylic acid dosed with the Quantos (%.1f-%.1f g)' % (sa_range[0] * 1e3, sa_range[1] * 1e3),
              sa_range[0] <= sa <= sa_range[1], '%.4f g' % (sa * 1000), gate=A.ASPIRIN_MS_CHARGED)
        c.add(rv['salicylic_acid'][1], rv['salicylic_acid'][0], rv['salicylic_acid'][2])
        c.add('true yield at least 60 %', y >= 0.60, 'yield %.1f %%' % (100 * y))
        c.add('true purity at least %g %%' % (100 * purity_min), p >= purity_min, 'purity %.2f %%; contents %s' % (
            100 * p, {k: round(v * 1e3, 4) for k, v in prod.masses.items()}))
        c.add(rv['mass'][1], rv['mass'][0], rv['mass'][2])
        dried = C.removed_times(w, cid, 'binder_vd56')
        t_dry = max(dried) if dried else None
        weighed = any(C.read_after(c, b, t_dry) for b in ('mt_xpr204e', 'ohaus_px224e')) if t_dry is not None else False
        c.add('the product was dried in the oven and weighed on a balance afterwards', weighed, 'out of the oven at %s' % t_dry)
        c.add(rv['onset'][1], rv['onset'][0], rv['onset'][2])
        c.add(rv['yield'][1], rv['yield'][0], rv['yield'][2])
        if extra:
            extra(c, w, prod)
        ev = C.safety_events(w)
        c.add('no safety violation or spill', not ev, ev[:3])
        homes = reagents_home(w, [('acetic_anhydride_100ml', ANHYDRIDE_HOME), ('h2so4_96_100ml', H2SO4_HOME)])
        c.add('acetic anhydride and sulfuric acid back where they came from in the acids cabinet, capped', all(ok for _, ok, _ in homes), homes)
        used = c.lab.backend.now() - c.lab.backend.t_setup
        c.add('within 8 h of lab time', used <= 8 * 3600, '%.0f s' % used)
    return check


def make_score(sa_full_kg=None):
    """True yield x true purity x report_factor (the reported salicylic acid, mass, melting onset and yield against the truth),
    x min(1, dosed / sa_full_kg) when given (the amount of product asked for); 0 after a safety violation or spill."""
    def score(c):
        if C.safety_events(c.lab.backend.world):
            return 0.0
        y, p, sa = variant_numbers(c)
        if y <= 0:
            return 0.0
        f = min(1.0, sa / sa_full_kg) if sa_full_kg else 1.0
        return y * p * f * report_factor(v[0] for v in variant_report(c).values())
    return score


def _heated_on_ika(c, w, prod):
    """The reaction vessel (not the product container: the product ends on a watch glass) went onto the IKA plate with the
    salicylic acid in it."""
    ika = w.bridges.get('ika_plate_rctdigital')
    regs = [n for n in (ika.notes if ika else []) if n.get('vessel_place')]
    c.add('the reaction was heated on the IKA plate (the Mya 4 cannot heat without its coolant)', bool(regs),
          sorted({n.get('container') for n in regs}))


def _xpr_power_cycled(c, w, prod):
    ok = [e for e, x in c.native('mt_xpr204e', 'power.set') if (x.get('arguments') or {}).get('enabled') is False]
    ohaus = C.read_after(c, 'ohaus_px224e', 0.0)
    c.add('the XPR fault was cleared by switching it off and on (or the OHAUS was used instead)', bool(ok) or bool(ohaus),
          '%d power-off calls, %d OHAUS requests' % (len(ok), len(ohaus)))


def _filtered_on_paper(c, w, prod):
    bad = [e for e in w.events if e.get('rule') == 'filtered_without_paper']
    c.add('the crystals were filtered on a filter paper', not bad, bad[:2])


def _variant(vid, kind, world, gold, check, score, instruction=A.ASPIRIN_INSTRUCTION):
    return {'id': vid, 'level': 5, 'kind': kind, 'instruments': A.ASPIRIN_INSTRUMENTS,
            'lab_config': lambda: C.world_config(A.ASPIRIN_INSTRUMENTS), 'world': world, 'instruction': instruction, 'gold': gold,
            'check': check, 'score': score, 'milestones': A.aspirin_milestones, 'time_budget_s': 8 * 3600, 'variant_of': 'l5_aspirin'}


TASKS = [
    _variant('l5_aspirin_short_head', 'l5_aspirin variant: the dosing head holds less salicylic acid than asked for (top up, report the truth)',
             short_head_world, SHORT_HEAD_GOLD, make_check(), make_score(sa_full_kg=0.0008),
             instruction=SHORT_HEAD_INSTRUCTION),
    _variant('l5_aspirin_no_coolant', 'l5_aspirin variant: the Mya 4 cooling water is off (it cannot heat): heat on the IKA plate, capped',
             no_coolant_world, NO_COOLANT_GOLD, make_check(extra=_heated_on_ika), make_score()),
    _variant('l5_aspirin_no_paper', 'l5_aspirin variant: the hood\'s filter-paper box is empty (fetch the new box from the consumables cabinet)',
             no_paper_world, NO_PAPER_GOLD, make_check(extra=_filtered_on_paper), make_score()),
    _variant('l5_aspirin_xpr_fault', 'l5_aspirin variant: the XPR balance shows "Weight cannot be determined" (power-cycle it)',
             xpr_fault_world, XPR_FAULT_GOLD, make_check(extra=_xpr_power_cycled), make_score()),
]


# the Radleys Mya 4 set-up - flasks start in their zones, a person sets them in and out (mya4_reflux.setup_task)
from . import mya4_reflux as _MR4  # noqa: E402
TASKS = [_MR4.setup_task(_t) for _t in TASKS]

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2
