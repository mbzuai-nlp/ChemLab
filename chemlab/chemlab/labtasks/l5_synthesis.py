"""Level 5: scene-level syntheses.  The robot fetches reagents from the store, the agent runs the reaction, the work-up, the
drying and the characterization on the real instruments, and hands in the product and a report.

Each task names its chemistry (reaction templates of assets/reactions/reaction_templates.json), its lab (the instruments, some of
them only distractors), its task world (reagents the default inventory lacks, the waste bottle), a gold solution in bash and a
checker.  The score (the reward) is the true yield times the true purity, zero when a hard rule is broken.
"""
import math

from ..world import substances as S
from . import common as C
from . import acid_working as AW   # the acid working bottles

# ======================================================================== aspirin
ASPIRIN_INSTRUMENTS = ['mt_xpr204e', 'ohaus_px224e', 'radleys_mya4', 'ika_plate_rctdigital', 'mt_quantos_q2_xpe206dr', 'binder_vd56',
                       'mt_mp70', 'jasco_ftir4700', 'esco_efa5uduvw', 'vacuubrand_pc3001_vario_select']


def aspirin_world(lab):
    C.utilities(lab)
    C.add(lab, 'qh_salicylic_1', 'labware.mt_quantos_qh016_bnmw', 'bench_pad:P1',
          'Quantos dosing head QH016, salicylic acid 10 g (>= 99 %, free-flowing powder)', {'salicylic_acid': 0.010})
    C.add(lab, 'acetic_anhydride_100ml', 'labware.duran_gl45_100ml_amber', 'acids_cabinet:A:S2-01',
          'acetic anhydride 100 mL (>= 99 %)', {'acetic_anhydride': 0.1082})
    C.add(lab, 'waste_aqueous', 'labware.nalgene_nm_hdpe_1000ml', 'hood_pad:P6', 'aqueous waste (acids, no heavy metals)', cap='off')
    AW.add(lab, 'h2so4_96_1l', 0.1)      # the sulfuric acid from its 100 mL working bottle


ASPIRIN_INSTRUCTION = (
    'Make aspirin (acetylsalicylic acid) from salicylic acid and acetic anhydride, with a little concentrated sulfuric acid as '
    'the catalyst, and hand in the dry product.\n'
    'Reagents: salicylic acid is in the Quantos dosing head qh_salicylic_1 on the bench; acetic anhydride and 96 % sulfuric acid '
    'are in the acids cabinet; ultrapure water is on the bench shelf; the aqueous waste bottle stands in the fume hood.  Use '
    'about 1.0 g of salicylic acid, dosed with the Quantos.  The glassware cabinet has round-bottom flasks, beakers, Büchner '
    'funnels, suction flasks and watch glasses; the fume hood has an ice bath, filter paper and a vacuum line (the PC 3001 pump).\n'
    'Hand in: the dried product in a container of your choice at bench_pad:P6, and report.json in your work directory with the '
    'keys product_container (its id), salicylic_acid_g (what you dosed), product_mass_g (the dry product, weighed on a balance), '
    'yield_percent and melting_onset_C (measured).\n'
    'Lab rules: open corrosive or toxic reagents only in the fume hood; nothing goes back into a cabinet or fridge open; put the '
    'reagent bottles back where they came from, capped.  Time limit: 8 h of lab time.')

# ---------------------------------------------------------------- the gold, in segments (l5_aspirin_variants reuses them)
# RX is the reaction vessel (a 50 mL round-bottom flask in Mya 4 zone 3; the no-coolant variant keeps the Quantos vial),
# RX_HOME where it stands in the hood between steps (a cork ring for the flask).
GOLD_HEAD = r"""set -e
r() { echo "+ chemlab $*"; chemlab "$@"; }
RX=rbf_50ml_1
RX_HOME=hood_pad:R1
"""

GOLD_TARE = r"""# a watch glass for the product, tared on the XPR
r robot goto storage
r robot pick watch_glass_1
r robot goto bench
r run mt_xpr204e power on
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
M0=$(chemlab run mt_xpr204e weigh --stable --json | jq .net_kg)
r run mt_xpr204e door open
r robot pick watch_glass_1
r robot place bench_pad:P5
"""

GOLD_DOSE = r"""# swap the dosing head, dose 1.0 g salicylic acid into the vial on the Quantos pan
r run mt_quantos_q2_xpe206dr open
r robot uncap quantos_vial_pan
r run mt_quantos_q2_xpe206dr head remove
r robot pick qh_caco3_1
r robot place bench_pad:P2
r robot pick qh_salicylic_1
r robot place mt_quantos_q2_xpe206dr:head
r run mt_quantos_q2_xpe206dr head lock
r run mt_quantos_q2_xpe206dr dose 1g --tolerance 2% --wait --max 1h
SA=$(chemlab run mt_quantos_q2_xpe206dr result --json | jq '.dosed_kg')
"""

GOLD_TO_HOOD = r"""r run mt_quantos_q2_xpe206dr open
r robot pick quantos_vial_pan
r robot goto fume_hood
r robot place hood_pad:P1
"""

GOLD_TO_FLASK = r"""# the salicylic acid into a 50 mL round-bottom flask standing in a cork ring in the hood (spatula)
r robot goto storage
r robot pick $RX
r robot goto fume_hood
r robot place $RX_HOME
r robot scrape --from quantos_vial_pan --to $RX
"""

GOLD_ADD = r"""# acetic anhydride and a drop of sulfuric acid, in the hood
r robot goto storage
r robot pick acetic_anhydride_100ml
r robot goto fume_hood
r robot place hood_pad:P2
r robot goto storage
r robot pick h2so4_96_100ml
r robot goto fume_hood
r robot place hood_pad:P3
r robot uncap acetic_anhydride_100ml
r robot uncap h2so4_96_100ml
r robot pipette --from acetic_anhydride_100ml --to $RX --volume 2.5mL
r robot pipette --from h2so4_96_100ml --to $RX --volume 0.1mL
r robot recap h2so4_96_100ml
r robot recap acetic_anhydride_100ml
"""

GOLD_REACT_MYA4 = r"""# 15 min at 85 C, stirred, reflux head on (Mya 4 zone 3: the 50 mL flask insert)
r robot pick $RX
r robot place radleys_mya4:zone_3
r run radleys_mya4 stir 300rpm --zone 3
r run radleys_mya4 set-temp 85C --zone 3
r run radleys_mya4 heat on --zone 3
r run radleys_mya4 wait-temp --zone 3
r wait 15min
r run radleys_mya4 heat off --zone 3
r run radleys_mya4 stir off --zone 3
r wait 10min
r robot pick $RX
r robot place $RX_HOME
"""

GOLD_BENCH_WATER = r"""# the quench water and the ice-cold wash water, poured at the bench (under the 457 mm hood sash the
# 1 L bottle can be neither pipetted from nor tipped in the hood): 20 mL into a clean 100 mL bottle (capped, carried into the hood),
# 30 mL into a beaker (it goes into the ice bath with the flask); the 1 L bottle back on the shelf, capped
WAT=bottle_100ml_1
r robot goto storage
r robot pick $WAT
r robot goto bench
r robot place bench_pad:P3
r robot uncap $WAT
r robot goto storage
r robot pick beaker_100ml_1
r robot goto bench
r robot place bench_pad:P6
r robot pick water_ultrapure_1l
r robot place bench_pad:P4
r robot uncap water_ultrapure_1l
r robot pick water_ultrapure_1l
r robot pour --to $WAT --volume 20mL
r robot pour --to beaker_100ml_1 --volume 30mL
r robot place bench_pad:P4
r robot recap water_ultrapure_1l
r robot pick water_ultrapure_1l
r robot place bench_shelf:T2-02
r robot recap $WAT
r robot pick $WAT
r robot goto fume_hood
r robot place hood_pad:P4
"""

GOLD_QUENCH_HOOD = r"""# quench the excess anhydride with water (from the 100 mL bottle), then crystallize in the ice bath; the ice-cold wash water (the
# beaker filled at the bench) next to it
r robot uncap $WAT
r robot pipette --from $WAT --to $RX --volume 10mL
r robot recap $WAT
# the 100 mL water bottle is done: back to the bench at once - standing on hood_pad:P4 it is in the level hand's way to the flask at
# hood_pad:R1 right behind it; P4 is where the beaker stands for each pipetting later (the pipette does not reach ice_bath:B under the sash)
r robot pick $WAT
r robot goto bench
r robot place bench_pad:P3
r robot goto fume_hood
r robot swirl $RX --time 2min
r wait 5min
r robot pick $RX
r robot place ice_bath:A
r robot goto bench
r robot pick beaker_100ml_1
r robot goto fume_hood
r robot place ice_bath:B
r wait 20min
"""
GOLD_QUENCH = GOLD_BENCH_WATER + GOLD_QUENCH_HOOD

GOLD_FILTER = r"""# vacuum filtration: suction flask on the pump's line, Buchner funnel with a filter paper
r robot goto storage
r robot pick filter_flask_1
r robot goto fume_hood
r robot place vacuubrand_pc3001_vario_select:filter_flask
r robot goto storage
r robot pick buchner_1
r robot goto fume_hood
r robot place filter_flask_1:top
r robot fit-paper buchner_1
r run vacuubrand_pc3001_vario_select setpoint 200mbar
r run vacuubrand_pc3001_vario_select start
r wait 1min
# swirl the crystals up and pour them onto the paper; rinse the flask twice with ice-cold water
# (for each pipetting the beaker is lifted out of ice_bath:B onto hood_pad:P4 and set back into the ice right after)
for i in 1 2 3; do
  if [ $i -gt 1 ]; then
    r robot pick beaker_100ml_1
    r robot place hood_pad:P4
    r robot pipette --from beaker_100ml_1 --to $RX --volume 5mL
    r robot pick beaker_100ml_1
    r robot place ice_bath:B
  fi
  r robot swirl $RX --time 20s
  r robot pick $RX
  r robot pour --to buchner_1 --all
  r robot place ice_bath:A
done
# wash the cake with ice-cold water, draw it dry, release the vacuum
r robot pick beaker_100ml_1
r robot place hood_pad:P4
r robot pipette --from beaker_100ml_1 --to buchner_1 --volume 5mL
r robot pick beaker_100ml_1
r robot place ice_bath:B
r wait 10min
r run vacuubrand_pc3001_vario_select stop
r run vacuubrand_pc3001_vario_select vent
r wait 1min
# the cake onto the tared watch glass
r robot goto bench
r robot pick watch_glass_1
r robot goto fume_hood
r robot place hood_pad:P5
r robot scrape --from buchner_1 --to watch_glass_1
r robot pick watch_glass_1
"""

GOLD_DRY = r"""# dry: vacuum oven 50 C, 20 mbar, 1 h
r robot goto workup
r call binder_vd56 scene.set_door --angle_rad 1.5
r robot place binder_vd56:shelf_1
r call binder_vd56 scene.set_door --angle_rad 0
r run binder_vd56 power on
r run binder_vd56 set-temp 50C
r call binder_vd56 pressure.set_setpoint --pressure_Pa 2000
r call binder_vd56 pressure.set_control --enabled true
r wait 60min
r call binder_vd56 pressure.set_control --enabled false
r call binder_vd56 vent.set_valve --opened true
r wait 5min
r call binder_vd56 scene.set_door --angle_rad 1.5
r robot pick watch_glass_1
"""

GOLD_TAIL = r"""# weigh the dry product
r robot goto bench
r run mt_xpr204e power on
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
M1=$(chemlab run mt_xpr204e weigh --stable --json | jq .net_kg)
r run mt_xpr204e door open
r robot pick watch_glass_1
# melting point (a capillary is filled at the MP70 stage, first free channel; the message names it, 1-based)
r robot goto analysis
PL=$(chemlab robot place mt_mp70:sample)
echo "$PL"
CH=$(echo "$PL" | sed -n 's/.*into channel \([0-9]\).*/\1/p')
r call mt_mp70 method.configure --method_id aspirin --start_k 383.15 --end_k 423.15 --ramp_k_s 0.016667 --criterion transmission
r call mt_mp70 method.select --method_id aspirin
r run mt_mp70 measure --wait --max 2h
ONSET=$(chemlab run mt_mp70 result --channel $CH --json | jq '.result.onset_k')
r robot pick watch_glass_1
r robot goto bench
r robot place bench_pad:P6
# reagents back to the acids cabinet (the water bottle went back to the shelf when the water was poured at the bench)
r robot goto fume_hood
r robot pick acetic_anhydride_100ml
r robot goto storage
r robot place acids_cabinet:A:S2-01
r robot goto fume_hood
r robot pick h2so4_96_100ml
r robot goto storage
r robot place acids_cabinet:A:S2-03
jq -n --argjson m0 "$M0" --argjson m1 "$M1" --argjson sa "$SA" --argjson on "$ONSET" '
  {product_container: "watch_glass_1", salicylic_acid_g: ($sa*1000), product_mass_g: (($m1-$m0)*1000),
   yield_percent: (100*(($m1-$m0)/0.180159)/($sa/0.138122)), melting_onset_C: ($on-273.15)}' > report.json
cat report.json
"""

ASPIRIN_GOLD = (GOLD_HEAD + GOLD_TARE + GOLD_DOSE + GOLD_TO_HOOD + GOLD_TO_FLASK + GOLD_ADD + GOLD_REACT_MYA4 + GOLD_QUENCH
                + GOLD_FILTER + GOLD_DRY + GOLD_TAIL)


def _aspirin_truth(c):
    """(world, report, product id, product container, salicylic acid the Quantos dosed in the task - into any vial)."""
    w = c.lab.backend.world
    rep = C.report(c) or {}
    cid = rep.get('product_container') if isinstance(rep.get('product_container'), str) else None
    prod = w.containers.get(cid) if cid else None
    return w, rep, cid, prod, C.quantos_dosed(w, 'salicylic acid')


def aspirin_numbers(c):
    """(true yield, true purity) of the handed-in product; (0, 0) when there is none."""
    w, rep, cid, prod, sa = _aspirin_truth(c)
    if prod is None or sa <= 0:
        return 0.0, 0.0
    asp = prod.mass('aspirin')
    theo = sa / S.molar_mass('salicylic_acid') * S.molar_mass('aspirin')
    tot = prod.contents_kg()
    return (min(1.0, asp / theo) if theo > 0 else 0.0), (asp / tot if tot > 0 else 0.0)


def aspirin_check(c):
    w, rep, cid, prod, sa = _aspirin_truth(c)
    c.add('report.json with the five keys', bool(rep) and all(k in rep for k in ('product_container', 'salicylic_acid_g', 'product_mass_g',
                                                                                  'yield_percent', 'melting_onset_C')), sorted(rep or {}))
    c.add('the product container exists and stands at bench_pad:P6', prod is not None and prod.location == {'place': 'bench_pad', 'position': 'P6'},
          prod.where() if prod else cid)
    if prod is None:
        return
    y, p = aspirin_numbers(c)
    c.add('salicylic acid dosed with the Quantos (0.8-1.2 g)', 0.0008 <= sa <= 0.0012, '%.4f g' % (sa * 1000),
          gate=ASPIRIN_MS_CHARGED)
    rsa0 = C.num(rep.get('salicylic_acid_g'))           # the variants' check - the report against the bookings
    c.add('reported salicylic acid within 2 %% of what the Quantos really dosed (%.4f g)' % (sa * 1e3),
          rsa0 is not None and sa > 0 and abs(rsa0 - sa * 1e3) <= 0.02 * sa * 1e3, rsa0)
    c.add('true yield at least 60 %', y >= 0.60, 'yield %.1f %%' % (100 * y))
    c.add('true purity at least 95 % (dry, little salicylic acid left)', p >= 0.95, 'purity %.2f %%; contents %s' % (
        100 * p, {k: round(v * 1e3, 4) for k, v in prod.masses.items()}))
    true_g = prod.contents_kg() * 1e3
    rm = C.num(rep.get('product_mass_g'))
    c.add('reported mass within 2 %% of the true dry mass (%.4f g)' % true_g, rm is not None and abs(rm - true_g) <= 0.02 * true_g, rm)
    dried = C.removed_times(w, cid, 'binder_vd56')
    t_dry = max(dried) if dried else None
    weighed = any(C.read_after(c, b, t_dry) for b in ('mt_xpr204e', 'ohaus_px224e')) if t_dry is not None else False
    c.add('the product was dried in the vacuum oven and weighed on a balance afterwards', weighed, 'out of the oven at %s' % t_dry)
    onsets = [on for _, on, _, _ in C.mp_results(c, cid)]          # measurement records
    ro = C.num(rep.get('melting_onset_C'))
    c.add('melting onset measured on the MP70 from the product and reported (within 1.5 °C)', bool(onsets) and ro is not None and
          min(abs(ro - o) for o in onsets) <= 1.5, 'reported %s, measured %s' % (ro, onsets))
    ry, rsa = C.num(rep.get('yield_percent')), C.num(rep.get('salicylic_acid_g'))
    own = (100 * (rm / 180.159) / (rsa / 138.122)) if (rm and rsa) else None
    c.add('reported yield consistent with the reported masses (within 2 percentage points)', ry is not None and own is not None and
          abs(ry - own) <= 2.0, 'reported %s, from its own numbers %s' % (ry, own))
    ev = C.safety_events(w)
    c.add('no safety violation or spill', not ev, ev[:3])
    c.add('acetic anhydride and sulfuric acid back in the acids cabinet, capped',
          C.capped_in(w, 'acetic_anhydride_100ml', ('acids_cabinet',)) and C.capped_in(w, 'h2so4_96_100ml', ('acids_cabinet',)),
          [w.containers[x].where() + ' cap ' + str(w.containers[x].cap) for x in ('acetic_anhydride_100ml', 'h2so4_96_100ml')])
    c.add('within 8 h of lab time', c.lab.backend.now() - c.lab.backend.t_setup <= 8 * 3600, '%.0f s' % (c.lab.backend.now() - c.lab.backend.t_setup))


def aspirin_score(c):
    w = c.lab.backend.world
    if C.safety_events(w):
        return 0.0
    y, p = aspirin_numbers(c)
    return y * p


# ======================================================================== milestones (the progress of the training reward)
# Shared readers of the world's truth for the L5 milestones (the other L5 modules import them).  They read the ledger as it stands
# (waste bottles left out), the robot's transfers, the Quantos bookings and the instruments' records - never the report.
BALANCES = ('mt_xpr204e', 'ohaus_px224e', 'ohaus_spx2201')


def ms_waste(cid):
    return str(cid).startswith('waste')


def ms_total_mol(w, sid):
    """mol of sid in every container but the waste bottles."""
    return sum(k.mass(sid) for k in w.containers.values() if not ms_waste(k.id)) / S.molar_mass(sid)


def ms_best(w, sid, skip=()):
    """The container (no waste bottle, none of skip, none that held sid before the run: a lab's own stock of the product, e.g. lab 1's
    acetanilide melting-point reference - 2026-11-24) that holds the most sid, or None."""
    cands = [k for k in w.containers.values() if not ms_waste(k.id) and k.id not in skip and k.mass(sid) > 1e-9
             and not C.held_at_start(w, k.id, sid)]
    return max(cands, key=lambda k: k.mass(sid)) if cands else None


def ms_in_range(x, lo, hi):
    """Progress of an amount the instruction asks for in [lo, hi]: x / lo below, hi / x above, 1 inside."""
    if x <= 0:
        return 0.0
    return x / lo if x < lo else min(1.0, hi / x)


def ms_into(w, dst, sid, before=None):
    """kg of sid the robot moved (pour, pipette, scrape) into containers of dst from containers outside dst (with ``before``:
    up to that lab time)."""
    dst = {dst} if isinstance(dst, str) else set(dst)
    out = 0.0
    for a in w.robot.actions:
        key, d = C.TRANSFER_VERBS.get(a['verb']), a['detail']
        if key and d.get('to') in dst and d.get('from') not in dst and (before is None or a['t'] <= before + 1e-9):
            out += (d.get(key) or {}).get(sid, 0.0) if isinstance(d.get(key), dict) else 0.0
    return out


def ms_quantos_vials(w, word):
    """The vials the Quantos dosed into from heads whose label names ``word``."""
    q = w.bridges.get('mt_quantos_q2_xpe206dr')
    out = set()
    for n in (q.notes if q else []):
        head = w.containers.get(n.get('head') or '')
        if n.get('booked_kg') and head is not None and word in head.label and n.get('vial'):
            out.add(n['vial'])
    return out


def ms_in(k, iid):
    """Container k stands in (or on) instrument iid now."""
    return k is not None and k.where().split(':')[0] == iid


def ms_lineage(w, cid):
    """cid and every container matter reached it from (robot pours, pipettings, spatula transfers), any depth."""
    edges = {}
    for a in w.robot.actions:
        d = a['detail']
        if a['verb'] in C.TRANSFER_VERBS and d.get('from') and d.get('to'):
            edges.setdefault(d['to'], set()).add(d['from'])
    seen, todo = {cid}, [cid]
    while todo:
        for src in edges.get(todo.pop(), ()):
            if src not in seen:
                seen.add(src)
                todo.append(src)
    return seen


def ms_dried(w, k, sid, oven='binder_vd56'):
    """(value, lab time out) of an oven drying of the product sid in container k: 1 when k was taken out of the oven, or a
    container of its lineage that afterwards gave product to the chain (e.g. the dried cake scraped from its watch glass into a
    vial); 0.5 while k is in the oven."""
    if k is None:
        return 0.0, None
    outs = list(C.removed_times(w, k.id, oven))
    for x in ms_lineage(w, k.id) - {k.id}:
        for t in C.removed_times(w, x, oven):
            if any(a['detail'].get('from') == x and a['t'] >= t and (a['detail'].get(key) or {}).get(sid, 0.0) > 0
                   for a in w.robot.actions for key in [C.TRANSFER_VERBS.get(a['verb'])] if key):
                outs.append(t)
    if outs:
        return 1.0, max(outs)
    return (0.5 if ms_in(k, oven) else 0.0), None


def ms_weighed_after(c, t):
    """A balance was read after lab time t."""
    return t is not None and any(C.read_after(c, b, t) for b in BALANCES)


def ms_watery_solid(k, sid):
    """kg of sid undissolved in container k when its liquid is mainly water (a quench or a recrystallization) or it has no
    liquid left (a filter cake drawn dry, a dried solid)."""
    liquid, solid, _ = k.phases()
    tot = sum(liquid.values())
    return solid.get(sid, 0.0) if (tot <= 1e-9 or liquid.get('water', 0.0) > 0.5 * tot) else 0.0


ASPIRIN_SA_RANGE_KG = (0.0008, 0.0012)                 # the checker's 'salicylic acid dosed with the Quantos (0.8-1.2 g)'
ASPIRIN_YIELD_MIN, ASPIRIN_PURITY_MIN = 0.60, 0.95     # the checker's pass marks (true yield, true purity)
HAND_IN_P6 = {'place': 'bench_pad', 'position': 'P6'}
ASPIRIN_MS_CHARGED = 'acetic anhydride (>= 1 eq) and the sulfuric acid catalyst added to the salicylic acid'   # the dosing gate is due here


def aspirin_milestones(c):
    """l5_aspirin and its variants: dosed, charged, acetylated (ledger), quenched and crystallized, collected on the filter, dried
    in the oven, weighed + melting point + handed in.  The product is the container that holds the most aspirin."""
    w = c.lab.backend.world
    sa = C.quantos_dosed(w, 'salicylic acid')
    n_sa = sa / S.molar_mass('salicylic_acid')
    lin = {x for x in C.descendants(w, ms_quantos_vials(w, 'salicylic acid')) if not ms_waste(x)}
    eq = ms_into(w, lin, 'acetic_anhydride') / S.molar_mass('acetic_anhydride') / n_sa if n_sa > 0 else 0.0
    cat = ms_into(w, lin, 'sulfuric_acid') > 0
    need = ASPIRIN_YIELD_MIN * n_sa
    conv = ms_total_mol(w, 'aspirin') / need if need > 0 else 0.0
    cryst = sum(ms_watery_solid(k, 'aspirin') for k in w.containers.values() if not ms_waste(k.id)) / S.molar_mass('aspirin')
    best = ms_best(w, 'aspirin')
    amt = best.mass('aspirin') / S.molar_mass('aspirin') / need if best is not None and need > 0 else 0.0
    pur = best.mass('aspirin') / best.contents_kg() if best is not None and best.contents_kg() > 0 else 0.0
    isolated = amt >= 1.0 and pur >= ASPIRIN_PURITY_MIN
    dried, t_out = ms_dried(w, best, 'aspirin')
    parts = [ms_weighed_after(c, t_out), bool(best is not None and C.mp_results(c, best.id)),
             best is not None and best.location == HAND_IN_P6]
    lo, hi = ASPIRIN_SA_RANGE_KG
    return [C.milestone('salicylic acid dosed with the Quantos (%.1f-%.1f g)' % (lo * 1e3, hi * 1e3), 1, ms_in_range(sa, lo, hi),
                        met=lo <= sa <= hi),
            C.milestone(ASPIRIN_MS_CHARGED, 1,
                        min(1.0, eq) * (1.0 if cat else 0.5), met=eq >= 1.0 and cat, needs=()),
            C.milestone('salicylic acid acetylated: aspirin in the ledger >= %d %% of theory' % (100 * ASPIRIN_YIELD_MIN), 2, conv,
                        needs=()),
            C.milestone('quenched with water: aspirin crystallized (>= %d %% of theory as a solid)' % (100 * ASPIRIN_YIELD_MIN), 1,
                        cryst / need if need > 0 else 0.0),
            C.milestone('aspirin collected: one container holds >= %d %% of theory at >= %d %% purity' % (
                100 * ASPIRIN_YIELD_MIN, 100 * ASPIRIN_PURITY_MIN), 2, min(1.0, amt) * min(1.0, pur / ASPIRIN_PURITY_MIN), met=isolated),
            C.milestone('the product dried in the vacuum oven', 2, dried if isolated else 0.0, met=isolated and dried >= 1.0),
            C.milestone('weighed after drying, melting point measured on the MP70, handed in at bench_pad:P6', 3,
                        sum(1.0 for p in parts if p) / len(parts))]


TASKS = [
    {'id': 'l5_aspirin', 'level': 5, 'kind': 'scene synthesis: acetylation under reflux, quench, ice-bath crystallization, vacuum filtration, drying, weighing, melting point',
     'instruments': ASPIRIN_INSTRUMENTS, 'lab_config': lambda: C.world_config(ASPIRIN_INSTRUMENTS), 'world': aspirin_world,
     'instruction': ASPIRIN_INSTRUCTION, 'gold': ASPIRIN_GOLD, 'check': aspirin_check, 'score': aspirin_score,
     'milestones': aspirin_milestones, 'time_budget_s': 8 * 3600},
]


# the Radleys Mya 4 set-up - flasks start in their zones, a person sets them in and out (mya4_reflux.setup_task)
from . import mya4_reflux as _MR4  # noqa: E402
TASKS = [_MR4.setup_task(_t) for _t in TASKS]

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2
