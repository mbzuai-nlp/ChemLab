"""Level 4: work-up workflows on the lab's work-up glassware (round-bottom flasks in cork rings and the Radleys Mya 4, the ice
bath, Büchner filtration on the PC 3001 vacuum line, watch glasses, the vacuum oven) with the balances and the melting-point
apparatus.  Matter moves through 3-5 instruments and what the agent sees decides the next step (is it dissolved, is the receiver
full, which zone takes this flask, is the mass constant yet).

Same format as l4_workflows.py: each template ``make_<name>(seed, case=None)`` builds one task with a seeded randomization (the
compound, the amounts, which case); ``variants(n, seed)`` draws a training set over the templates of this module; ``TASKS`` is
the fixed set (three per template, ids ``l4_<template>_<k>``).  The case is hidden in the task world, never in the id or the
instruction.

The physics is the world's (world/workup.py, world/ledger.py): solubilities from assets/reactions/material_properties.json
(Seidell 1919 for benzoic acid, salicylic acid and acetanilide), the ice bath, Darcy filtration with cake dewatering, enthalpy-
mixed hot pours, the spatula's recovery.  The checkers read the world's truth (the ledger of the handed-in container, the robot's
actions, the bridges' notes, a host-side observer of hot solutions and crystallization from l5_acetanilide), the instruments'
evaluator view and the host-side request log; ``score`` (the reward, 0-1) is 0 after a safety event or spill.

Templates (cases; every case changes what a good agent does - the numbers are in the round-4 report):
  filter_recovery            vacuum-filter, wash, dry and weigh a precipitate, report the recovery (the suction flask on the line
                             is empty / still holds the morning's filtrate: emptied first, else it overflows into the vacuum line)
  recrystallize_mp           recrystallize a crude solid with a soluble impurity (sodium chloride) from water; MP70 of crude and
                             product side by side (small batch -> 50 mL flask, Mya 4 zone 3; large -> 100 mL flask, zone 4)
  hot_filtration             recrystallize a crude that may hold sand: look at the boiling solution and separate what has not
                             dissolved while it is hot (sand / clean).  The gold decants the hot solution off the settled sand:
                             a hot Büchner filtration loses 35-85 % of the product on the paper in this world (the 224 g porcelain
                             funnel cools the solution at once, crystallization is instantaneous, an empty funnel cannot be
                             pre-heated: see the round-4 report)
  crystallization_temperature  two portions dissolved at reflux (50 mL flask in zone 3, 100 mL in zone 4); A crystallized in its
                             zone held at 30 / 40 / 50 degC and filtered from there, B in the ice bath; both yields
  lod_watch_glass            loss on drying on a tared watch glass, the wet mass by difference from the capped vial (cake wet
                             with water / ethanol: an ethanol-wet cake loses ~90 mg a minute on an open watch glass)
  min_solvent                recrystallize a wet, unweighed crude with the least boiling water: 2 mL portions until the refluxing
                             flask shows no solid (`chemlab robot look`), then 10 % more (small / large crude)
  solubility_gravimetric     solubility at 40-60 degC: the suspension in the Mya 4 zone whose insert takes its vessel (20 mL vial ->
                             zone 1/2, 50 mL flask -> 3, 100 mL flask -> 4), hot sampling with the pipette, weighing, oven, weighing
  quantitative_transfer      move a dry solid out of a round-bottom flask onto a watch glass with >= 98 % recovery: dissolve in
                             acetone and pour, in portions when the watch glass cannot take it all (one fill / two fills)
  identify_and_recrystallize FT-IR (ATR, library template.read) names the crude (benzoic acid / acetanilide / salicylic acid), which
                             sets the water volume and the melting window of the recrystallization
  hotplate_recrystallization recrystallization in an open Erlenmeyer flask on the IKA RCT digital (water boils off: look, top up,
                             never boil dry) (small / large batch: 100 mL or 250 mL flask)
  gc_calibration_curve       three gravimetric standards (XPR204E, capped vials) bracketing an aqueous ethanol / acetone sample,
                             GC 8890 external calibration line, assay (low / mid / high content: different standards)

Lab facts the golds respect (found while building these): one MP70 run per task (the runtime starts a run only when every
loaded capillary is unused, and the bridge takes out only capillaries that melted - the default benzoic acid check capillaries
heated by a run below 122 degC block a second one), and the furnace holds the end temperature after a run (set-temp 40C before
new capillaries go in); an evaporating sample gives no stable XPR reading.
"""
import random

from ..world import substances as S
from . import common as C
from . import strict45 as K
from . import mya4_reflux as MR
from .l4_workflows import (GOLD_HEAD, NAMES, common_checks, constant_mass, lit_mp_c, mp_fills, mp_measured, mp_taken, oven_conditions,
                           oven_stays, readings, safe)
from .l5_acetanilide import install_observer, observer
from .l4_workflows import _swap                     # L6 lab versions: a gold / instruction edit that must hit

NAMES = dict(NAMES, acetanilide='acetanilide', sodium_chloride='sodium chloride', silica='sand (silica)')
WU_INSTRUMENTS = ['mt_xpr204e', 'ohaus_px224e', 'radleys_mya4', 'binder_vd56', 'mt_mp70', 'esco_efa5uduvw',
                  'vacuubrand_pc3001_vario_select']
HEAD = GOLD_HEAD + r'''wg() { chemlab run mt_xpr204e weigh --stable --json | jq .net_kg; }
'''
EMPTY_HS_VIAL_KG = 0.02262 - 0.00651            # catalog labware.agilent_hs_vial_20ml: 22.62 g with cap, cap 6.51 g
HS_VIAL_CAP_KG = 0.00651
DRY_WATER_SHARE = 0.005     # a "dry" product holds less than 0.5 % water (assumption: the oven's 1 h at 20 mbar leaves far less)


def rng(name, seed):
    return random.Random('l4wu:%s:%s' % (name, seed))


# ======================================================================== world helpers (host side)
def wash_world(lab, *, waste=True):
    """Utilities and the beakers' surroundings every template here uses: the vacuum oven on its pump, the aqueous waste bottle in
    the hood (open)."""
    C.utilities(lab)
    if waste:
        C.add(lab, 'waste_aqueous', 'labware.nalgene_nm_hdpe_1000ml', 'hood_pad:P6', 'aqueous waste (no heavy metals)', cap='off')


def seat_filter_flask(lab, cid='filter_flask_1', masses=None, label=None):
    """Put a suction flask from the glassware cabinet on the PC 3001's filtration slot (as the lab leaves it set up)."""
    w = lab.backend.world
    c = w.containers[cid]
    c.location = {'instrument': 'vacuubrand_pc3001_vario_select', 'slot': 'filter_flask'}
    if masses:
        c.put(masses)
    if label:
        c.label = label
    return c


# ======================================================================== shared gold fragments (bash)
def g_tare(wg='$WG', var='M0', home='bench_pad:P5'):
    """Fetch a clean watch glass from the glassware cabinet, weigh it alone on the XPR204E ($var = net kg), leave it at home."""
    return r'''# a clean watch glass for the product, weighed empty on the XPR
r robot goto storage
r robot pick %(wg)s
r robot goto bench
r run mt_xpr204e power on
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
%(v)s=$(wg)
r run mt_xpr204e door open
r robot pick %(wg)s
r robot place %(home)s
''' % dict(wg=wg, v=var, home=home)


def g_weigh(cid, var):
    """(robot at the bench holding cid) weigh it on the XPR204E ($var = net kg), pick it up again."""
    return r'''r run mt_xpr204e power on
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
%(v)s=$(wg)
r run mt_xpr204e door open
r robot pick %(c)s
''' % dict(c=cid, v=var)


def g_ice_water(beaker='beaker_100ml_1', ml=40, pos='ice_bath:B', bottle_home='hood_pad:P4', fetch_bottle=True, fetch_beaker=True):
    """A beaker of ultrapure water standing in the ice bath (wash water); the water bottle stays open in the hood (fetched from
    the bench shelf and opened unless it already stands open at bottle_home).  fetch_beaker=False: the beaker already stands at pos
    (g_dissolve's transfer beaker)."""
    s = '# ice-cold wash water: a beaker of ultrapure water in the ice bath\n'
    if fetch_beaker:
        s += r'''r robot goto storage
r robot pick %(b)s
r robot goto fume_hood
r robot place %(pos)s
'''
    if fetch_bottle:
        s += r'''r robot goto bench
r robot pick water_ultrapure_1l
r robot goto fume_hood
r robot place %(home)s
r robot uncap water_ultrapure_1l
'''
    s += r'''r robot pick water_ultrapure_1l
r robot pour --to %(b)s --volume %(ml)gmL
r robot place %(home)s
'''
    return s % dict(b=beaker, ml=ml, pos=pos, home=bottle_home)


def g_water_home(home='hood_pad:P4'):
    return r'''# the water bottle back on the bench shelf, capped
r robot goto fume_hood
r robot recap water_ultrapure_1l
r robot pick water_ultrapure_1l
r robot goto bench
r robot place bench_shelf:T2-02
'''


def g_filter_setup(funnel='buchner_1', flask='filter_flask_1', fetch_flask=False):
    """(robot anywhere) a Büchner funnel with a paper on the suction flask on the PC 3001 line, pump running at 200 mbar."""
    s = '# vacuum filtration: Büchner funnel with a filter paper on the suction flask on the pump line\n'
    if fetch_flask:
        s += r'''r robot goto storage
r robot pick %(fl)s
r robot goto fume_hood
r robot place vacuubrand_pc3001_vario_select:filter_flask
''' % dict(fl=flask)
    s += r'''r robot goto storage
r robot pick %(fu)s
r robot goto fume_hood
r robot place %(fl)s:top
r robot fit-paper %(fu)s
r run vacuubrand_pc3001_vario_select setpoint 200mbar
r run vacuubrand_pc3001_vario_select start
r wait 1min
''' % dict(fu=funnel, fl=flask)
    return s


def g_pipette(src, to, ml, out=None, ind=''):
    """One pipetting.  out=(pad, home) (embodied): under the hood sash the pipette does not reach a vessel in the back
    ice-bath seat, so the source is lifted out onto pad for the pipetting and set back at home right after (a few minutes out of the ice)."""
    line = '%sr robot pipette --from %s --to %s --volume %gmL\n' % (ind, src, to, ml)
    if not out:
        return line
    return '%sr robot pick %s\n%sr robot place %s\n' % (ind, src, ind, out[0]) + line + \
        '%sr robot pick %s\n%sr robot place %s\n' % (ind, src, ind, out[1])


ICE_B_OUT = ('hood_pad:P4', 'ice_bath:B')     # wash-water beaker in ice_bath:B -> out onto P4 per pipetting


def g_pour_slurry(src, home, funnel='buchner_1', rinse_from='beaker_100ml_1', rinse_ml=5, n=3, out=None):
    """(robot at the hood, gripper empty) swirl the crystals up and pour them onto the paper; rinse the vessel n-1 times with
    ice-cold water from rinse_from (each rinse goes onto the cake too).  out: see g_pipette."""
    if out:
        return 'for i in $(seq 1 %d); do\n  if [ $i -gt 1 ]; then\n%s  fi\n' % (n, g_pipette(rinse_from, src, rinse_ml, out, '    ')) + \
            '  r robot swirl %(s)s --time 20s\n  r robot pick %(s)s\n  r robot pour --to %(f)s --all\n  r robot place %(h)s\ndone\n' % dict(
                s=src, f=funnel, h=home)
    return r'''for i in $(seq 1 %(n)d); do
  if [ $i -gt 1 ]; then r robot pipette --from %(rf)s --to %(s)s --volume %(ml)gmL; fi
  r robot swirl %(s)s --time 20s
  r robot pick %(s)s
  r robot pour --to %(f)s --all
  r robot place %(h)s
done
''' % dict(n=n, rf=rinse_from, s=src, ml=rinse_ml, f=funnel, h=home)


def g_wash_dry_vent(funnel='buchner_1', wash_from='beaker_100ml_1', wash_ml=5, n_wash=1, draw_min=10, out=None):
    s = ''
    for _ in range(n_wash):
        s += g_pipette(wash_from, funnel, wash_ml, out) + 'r wait 1min\n'
    s += r'''r wait %(d)dmin
r run vacuubrand_pc3001_vario_select stop
r run vacuubrand_pc3001_vario_select vent
r wait 1min
''' % dict(d=draw_min)
    return s


def g_cake_to(wg='$WG', funnel='buchner_1', wg_from='bench', at='hood_pad:P5'):
    """(robot at the hood) fetch the tared watch glass, scrape the cake onto it; the robot holds the watch glass after."""
    return r'''# the cake onto the tared watch glass (spatula)
r robot goto %(st)s
r robot pick %(wg)s
r robot goto fume_hood
r robot place %(at)s
r robot scrape --from %(f)s --to %(wg)s
r robot pick %(wg)s
''' % dict(st=wg_from, wg=wg, at=at, f=funnel)


def g_dry(cid='$WG', temp_c=60, minutes=60, shelf='shelf_1', vacuum=True):
    """(robot holding cid) dry it in the BINDER VD 56 (temp, 20 mbar), vent, take it out; the robot holds it after."""
    s = r'''# dry: vacuum oven %(T)g C%(vac)s, %(m)d min
r robot goto workup
r call binder_vd56 scene.set_door --angle_rad 1.5
r robot place binder_vd56:%(sh)s
r call binder_vd56 scene.set_door --angle_rad 0
r run binder_vd56 power on
r run binder_vd56 set-temp %(T)gC
''' % dict(T=temp_c, m=minutes, sh=shelf, vac=', 20 mbar' if vacuum else '')
    if vacuum:
        s += r'''r call binder_vd56 pressure.set_setpoint --pressure_Pa 2000
r call binder_vd56 pressure.set_control --enabled true
'''
    s += 'r wait %dmin\n' % minutes
    if vacuum:
        s += r'''r call binder_vd56 pressure.set_control --enabled false
r call binder_vd56 vent.set_valve --opened true
r wait 5min
'''
    s += r'''r call binder_vd56 scene.set_door --angle_rad 1.5
r robot pick %(c)s
''' % dict(c=cid)
    return s


def g_mp_fill(cid, chvar='CH'):
    """(robot holding the open container cid of dry solid) fill a capillary from it at the MP70 stage ($chvar = the runtime's
    0-based channel, from the message's 1-based one); the robot holds cid again after."""
    return r'''# a capillary from %(c)s: the MP70 stage fills it into the first free channel (the message names it, 1-based)
r robot goto analysis
P=$(chemlab robot place mt_mp70:sample); echo "$P"
%(v)s=$(( $(echo "$P" | sed -n 's/.*into channel \([0-9]\).*/\1/p') - 1 ))
r robot pick %(c)s
''' % dict(c=cid, v=chvar)


def g_mp_run(start_c, end_c, rate=1.0, reads=(('CH', 'ONSET', 'CLEAR'),)):
    """(robot anywhere) one MP70 run start->end at rate K/min over every capillary in it, then read each (channel var, onset var,
    clear var) in degC, and cool the furnace again (it holds the end temperature after a run).  One run per task: the runtime
    starts a run only when every loaded capillary is unused, and the bridge takes out only capillaries that melted (the default
    lab's benzoic acid check capillaries, heated but not melted by a run below 122 degC, would block a second run)."""
    s = r'''# melting point run: every capillary in the furnace at once
r run mt_mp70 method start=%(a)gC end=%(b)gC rate=%(r)gK/min criterion=transmission
r run mt_mp70 measure --wait --max 3h
''' % dict(a=start_c, b=end_c, r=rate)
    for ch, on, cl in reads:
        s += r'''%(on)s=$(chemlab read mt_mp70 channel_${%(ch)s}.onset_k --json | jq ".observations[\"channel_${%(ch)s}.onset_k\"].value - 273.15")
%(cl)s=$(chemlab read mt_mp70 channel_${%(ch)s}.clear_k --json | jq ".observations[\"channel_${%(ch)s}.clear_k\"].value - 273.15")
echo "channel $((%(ch)s + 1)): onset $%(on)s C, clear $%(cl)s C"
''' % dict(ch=ch, on=on, cl=cl)
    return s + 'r run mt_mp70 set-temp 40C\n'


def mp_window(sid, below=12.0, above=6.0):
    """An MP70 method around a compound's literature melting point (MP70 library value): start `below` K under it but at most
    121 degC (the default lab's benzoic acid check capillaries sit in channels 1-2 and the runtime wants every loaded capillary
    to start at least 1 K below its melting point), end `above` K over it, 1 K/min (the pharmacopoeial capillary rate, USP <741>
    / Ph. Eur. 2.2.14) unless that takes over 45 min, then 2 K/min."""
    lit = lit_mp_c(sid)
    start = max(25.0, round(min(lit - below, 121.0)))
    end = round(lit + above)
    rate = 1.0 if end - start <= 45 else 2.0
    return start, end, rate


# ======================================================================== shared checker helpers
def hand_in(c, keys):
    """(world, report, product id, product container) from report.json's product_container."""
    w = c.lab.backend.world
    rep = C.report(c) or {}
    cid = rep.get('product_container') if isinstance(rep.get('product_container'), str) else None
    return w, rep, cid, (w.containers.get(cid) if cid else None)


def dried_then_weighed(c, cid):
    """Lab time the container last left the vacuum oven, and whether a balance read it (alone on the pan) after that."""
    w = c.lab.backend.world
    outs = [b for a, b in oven_stays(w, cid) if b is not None]
    if not outs:
        return None, False
    t = max(outs)
    return t, any(r['t'] >= t for r in readings(c, cid))


def came_off_funnel(world, cid):
    """Did the robot scrape a Büchner funnel's cake into container cid (the solid was collected by filtration)?"""
    return any(a['verb'] == 'scrape' and a['detail'].get('to') == cid and (world.containers.get(a['detail'].get('from')) is not None)
               and world.containers[a['detail']['from']].family == 'buchner_funnel' for a in world.robot.actions)


def report_ok(value, truth, tol):
    v = C.num(value)
    return v is not None and truth is not None and abs(v - truth) <= tol


def report_factor(oks):
    """0.5 + 0.5 x the share of the report's values that agree with the truth (l5_acetanilide.report_factor's rule)."""
    oks = list(oks)
    return 0.5 + 0.5 * (sum(1 for x in oks if x) / len(oks)) if oks else 0.5


def solid_of(k, sid):
    """kg of sid in container k that is not dissolved (the ledger's phases at its temperature)."""
    _, solid, _ = k.phases()
    return solid.get(sid, 0.0)


# ---------------------------------------------------------------- the asked amounts and conditions
def ratio_window(excess, need_kg):
    """The accepted water / minimum ratio for "X % more water than the solubility needs" (excess = 1 + X): -0.07 / +0.05 for the
    robot's pour (2 % SD, about 3 sigma below and 2 above) plus up to 1 mL more for rounding up to whole mL (task rule)."""
    return excess - 0.07, excess + 0.05 + (0.9982e-3 / need_kg if need_kg > 0 else 0.0)


def vessel_of(world, src, families):
    """The first container of a family in ``families`` the robot moved matter into from ``src`` (where the crude was dissolved)."""
    for t, verb, frm, to, parcel, _ in K.moves(world, src=src):
        k = world.containers.get(to)
        if k is not None and k.family in families and parcel:
            return to
    return None


def first_out(world, cid):
    ts = [t for t, verb, frm, to, parcel, _ in K.moves(world, src=cid)]
    return min(ts) if ts else None


def water_ratio(c, flask, need_kg):
    """(ratio, water kg): the water the robot put into ``flask`` before anything left it (the dissolving charge; rinses later do
    not count) over need_kg."""
    w = c.lab.backend.world
    if flask is None:
        return None, 0.0
    kg = K.inputs(w, flask, before=first_out(w, flask)).get('water', 0.0)
    return (kg / need_kg if need_kg > 0 else None), kg


def max_fill_share(c, flask, until=None):
    """The fullest the flask was after a robot transfer into it (contents volume / capacity; strict45 recorder), up to ``until``."""
    xs = [x['dst_fill_m3'] / x['dst_capacity_m3'] for x in K.transfers(c) if x['to'] == flask and x.get('dst_capacity_m3')
          and x.get('dst_fill_m3') is not None and (until is None or x['t'] <= until)]
    return max(xs) if xs else None


def cold_additions(c, flask, product, ml=3.0, max_K=278.15):
    """Round 4: the ice-cold rinses and washes of one filtration: water (>= 95 %) the robot added into ``flask`` after its
    first pour onto a funnel, or onto that funnel until the cake went into ``product``: [(t, to, mL, degC when poured)] and whether
    there are at least three, each ml +-10 % and at or below max_K (the source's temperature when poured, strict45 recorder)."""
    w = c.lab.backend.world
    if flask is None or product is None:
        return False, []
    outs = [(t, to) for t, verb, frm, to, parcel, _ in K.moves(w, src=flask) if w.containers.get(to) is not None
            and w.containers[to].family == 'buchner_funnel']
    if not outs:
        return False, []
    t1, f = outs[0]
    scr = [a['t'] for a in w.robot.actions if a['verb'] == 'scrape' and a['detail'].get('from') == f and a['detail'].get('to') == product
           and a['t'] > t1]
    t2 = min(scr) if scr else c.lab.backend.now()
    temps = {(x['t'], x['from'], x['to']): x for x in K.transfers(c)}
    adds = []
    for t, verb, frm, to, parcel, asked in K.moves(w):
        if frm in (flask, f) or not parcel or not ((to == flask and t > t1) or (to == f and t1 < t <= t2)):
            continue
        tot = sum(parcel.values())
        if tot <= 0 or parcel.get('water', 0.0) < 0.95 * tot:
            continue
        rec = temps.get((t, frm, to)) or {}
        adds.append((round(t), to, round(K.volume_ml(parcel), 2), None if rec.get('src_K') is None else round(rec['src_K'] - 273.15, 1)))
    ok = len(adds) >= 3 and all(abs(a[2] - ml) <= 0.1 * ml and a[3] is not None and a[3] <= max_K - 273.15 for a in adds)
    return ok, adds


def recryst_conditions(c, crude_id, need_kg, excess, prod_id, fill_max=2.0 / 3.0, families=('round_bottom_flask',)):
    """Round 4: the reflux charge and the drying of a recrystallization: the vessel the crude went into (of ``families``),
    the water put into it before anything left it over need_kg (``ratio_window(excess)``), its fullest fill up to then (<= fill_max),
    and the oven (1 h at 60 degC under vacuum)."""
    w = c.lab.backend.world
    fl = vessel_of(w, crude_id, families)
    ratio, wkg = water_ratio(c, fl, need_kg)
    fill = max_fill_share(c, fl, first_out(w, fl)) if fl else None
    win = [round(x, 3) for x in ratio_window(excess, need_kg)]
    cond = {'flask': fl, 'ratio': None if ratio is None else round(ratio, 3), 'window': win, 'water_g': round(wkg * 1e3, 2),
            'fill': None if fill is None else round(fill, 3)}
    cond['ok_ratio'] = ratio is not None and win[0] <= ratio <= win[1]
    cond['ok_fill'] = fill is not None and fill <= fill_max + 0.01
    cond['oven'] = oven_conditions(c, prod_id, 60.0, vacuum=True, min_minutes=55.0) if prod_id else (False, [])
    return cond


def add_recryst_checks(c, cd, excess, fill_text='the round-bottom flask at most two thirds full'):
    c.add('dissolved in %d %% more water than the solubility needs (water / minimum %.2f..%.2f)' % (
        round(100 * (excess - 1)), cd['window'][0], cd['window'][1]), cd['ok_ratio'], {k: v for k, v in cd.items() if k != 'oven'})
    if fill_text:
        c.add(fill_text, cd['ok_fill'], {k: v for k, v in cd.items() if k != 'oven'})
    c.add('dried 1 h at 60 °C under vacuum (<= 50 mbar)', cd['oven'][0], cd['oven'][1][:4])


# ---------------------------------------------------------------- milestone helpers (the world's truth, never the report)
def funnel_products(world):
    """Containers other than Büchner funnels holding matter that came off a funnel through robot transfers (the cake scraped onto a
    watch glass, and on)."""
    funnels = {k.id for k in world.containers.values() if k.family == 'buchner_funnel'}
    return [world.containers[x] for x in sorted(C.descendants(world, funnels) - funnels) if x in world.containers]


def collected_kg(world, sid):
    """kg of sid collected by filtration as it stands: undissolved on the Büchner funnels, plus in the containers their cakes went
    to (with the capillaries the MP70 took from them)."""
    on = sum(solid_of(k, sid) for k in world.containers.values() if k.family == 'buchner_funnel')
    return on + sum(k.mass(sid) + mp_taken(world, k.id) for k in funnel_products(world))


def best_product(world, sid, family='watch_glass'):
    """(container, kg of sid with its MP70 capillaries, total kg with them) of the off-funnel container (of ``family``) holding the
    most sid; (None, 0, 0) when there is none."""
    best = (None, 0.0, 0.0)
    for k in funnel_products(world):
        if family and k.family != family:
            continue
        taken = mp_taken(world, k.id)
        if k.mass(sid) + taken > best[1]:
            best = (k, k.mass(sid) + taken, k.contents_kg() + taken)
    return best


def hot_cold(c, sid):
    """From the task observer (l5_acetanilide.TaskObserver, host side): (the most sid dissolved in hot water (>= 75 degC) in one
    container, kg; the most of it undissolved again at <= 35 degC in any container after that, kg)."""
    obs = observer(c)
    hot = [h for (_, s), h in (obs.hot.items() if obs else ()) if s == sid]
    if not hot:
        return 0.0, 0.0
    h = max(hot, key=lambda x: x['kg'])
    return h['kg'], max([kg for (_, s), tl in obs.cold.items() if s == sid for t, kg, _ in tl if t >= h['t']] or [0.0])


def charge_milestone(c, crude_id, need_kg, excess, families=('round_bottom_flask',)):
    """The reflux charge as the round-4 check reads it (water_ratio: the water put into the vessel the crude went into, before
    anything left it, over the minimum need_kg): v = 1 inside ratio_window(excess), else how close (ratio / low end, high end /
    ratio)."""
    w = c.lab.backend.world
    fl = vessel_of(w, crude_id, families)
    ratio, _ = water_ratio(c, fl, need_kg)
    lo, hi = ratio_window(excess, need_kg)
    v = 0.0 if not ratio else 1.0 if lo <= ratio <= hi else (ratio / lo if ratio < lo else hi / ratio)
    return C.milestone('the crude in a round-bottom flask with %d %% more water than it needs' % round(100 * (excess - 1)), 1, v,
                       met=ratio is not None and lo <= ratio <= hi)


def recryst_milestones(c, sid, crude_kg, rec_min, *, mp_ids=('product',), place='P6', no_sand=False):
    """The milestones of a recrystallization from water after the charge (r6b): dissolved hot (observer: >= 90 % of the
    crude's compound, the recrystallization check's share), crystallized again on cooling (observer: >= half of it undissolved at
    <= 35 degC), collected by filtration (>= rec_min of the crude, the checker's recovery mark), the product on a watch glass dry and
    pure (>= 99 %, the checker's purity mark; sand-free with ``no_sand``), weighed after drying, the melting points of ``mp_ids``
    ('product' or a container id) measured on the MP70 and (``place``) the product at bench_pad:<place>."""
    w = c.lab.backend.world
    hot, cold = hot_cold(c, sid)
    coll = collected_kg(w, sid)
    prod, got, tot = best_product(w, sid)
    pur = got / tot if tot > 0 else 0.0
    clean = prod is not None and (not no_sand or prod.mass('silica') <= 0.001 * max(prod.contents_kg(), 1e-9))
    ok = prod is not None and got >= rec_min * crude_kg and pur >= 0.99 and clean
    pv = min(1.0, got / (rec_min * crude_kg)) * (1.0 if pur >= 0.99 else 0.5) * (1.0 if clean else 0.5)
    mps = [bool(mp_measured(c, prod.id if x == 'product' else x)[0]) if (x != 'product' or prod is not None) else False for x in mp_ids]
    dp = 'the product on a watch glass, dry and pure (>= 99 %%)%s' % (', sand-free' if no_sand else '')
    ms = [C.milestone('the crude dissolved in boiling water (>= 90 %)', 2, hot / (0.9 * crude_kg), needs=()),
          C.milestone('crystallized again on cooling', 1, cold / (0.5 * hot) if hot > 0 else 0.0),
          C.milestone('the crystals collected by vacuum filtration (>= %d %% of the crude)' % round(100 * rec_min), 2,
                      coll / (rec_min * crude_kg)),
          C.milestone(dp, 2, pv, met=ok),
          C.milestone('the dried product weighed on a balance', 1, ok and dried_then_weighed(c, prod.id)[1]),
          C.milestone('melting point%s measured on the MP70' % (' of the crude and the product' if len(mp_ids) > 1 else ' of the product'),
                      1 + (len(mp_ids) > 1), sum(mps) / float(len(mps)), needs=[dp])]
    if place:
        ms.append(C.milestone('the product at bench_pad:%s' % place, 1, ok and prod.location == {'place': 'bench_pad', 'position': place},
                              needs=[dp]))
    return ms


# ======================================================================== 1. filter_recovery
FR_SOLIDS = ['benzoic_acid', 'salicylic_acid']
FR_CASES = ['empty_receiver', 'receiver_full']
FR_OLD_FILTRATE_ML = 285.0      # the morning's filtrate in the suction flask (the flask's brim is 334.8 mL, catalog
                                # labware.duran_filter_flask_250ml): with the slurry and rinses it would overflow into the line
FR_WASH_MAX_K = 298.15          # the wash water stands on a hood pad, not in the ice bath (the back ice-bath seat cannot be
                                # served under the sash with the 250 mL flask in the front seat): "cold" = not above 25 degC (the room is 22 degC)
FR_MIN_RECOVERY = 0.80          # pass mark for the true recovery (task design: the solubility in ~60 mL of ice-cold water costs ~5-10 %)


def g_ice_water_bench_fetch(beaker='beaker_100ml_1', ml=40, pos='ice_bath:B', beaker_pad='bench_pad:P1', bottle_pad='bench_pad:P2'):
    """the wash-water beaker filled at the bench from the 1 L bottle fetched off the bench
    shelf, the bottle recapped and straight back on the shelf, the beaker carried into the hood to pos (the bottle never goes into the hood).
    filter_recovery sets it on hood_pad:P4, not into the ice bath."""
    return r'''# wash water: a beaker filled from the 1 L bottle at the bench and carried into the hood (%(pos)s); the bottle back on the shelf,
# capped (under the hood sash the 1 L bottle cannot be tipped over the ice bath)
r robot goto storage
r robot pick %(b)s
r robot goto bench
r robot place %(bp)s
r robot pick water_ultrapure_1l
r robot place %(wp)s
r robot uncap water_ultrapure_1l
r robot pick water_ultrapure_1l
r robot pour --to %(b)s --volume %(ml)gmL
r robot place %(wp)s
r robot recap water_ultrapure_1l
r robot pick water_ultrapure_1l
r robot place bench_shelf:T2-02
r robot pick %(b)s
r robot goto fume_hood
r robot place %(pos)s
''' % dict(b=beaker, bp=beaker_pad, ml=ml, wp=bottle_pad, pos=pos)


def make_filter_recovery(seed, case=None):
    R = rng('filter_recovery', seed)
    case = case or R.choice(FR_CASES)
    sid = R.choice(FR_SOLIDS)
    grams = round(R.uniform(1.0, 2.0), 3)
    water_ml = float(R.choice([40, 45, 50, 55, 60]))
    name = 'slurry_%03d' % R.randint(100, 999)
    budget = 4 * 3600

    def world(lab):
        wash_world(lab)
        C.add(lab, name, 'labutopia.erlenmeyer_250ml', 'hood_pad:P2',
              '%s precipitated from water (batch %s): the procedure gives %.3f g' % (NAMES[sid], name.split('_')[1], grams),
              {sid: grams * 1e-3, 'water': water_ml * 1e-3 * 0.9982})
        if case == 'receiver_full':
            seat_filter_flask(lab, masses={'water': FR_OLD_FILTRATE_ML * 1e-6 * 998.2},
                              label='suction flask on the vacuum line (filtrate of the morning\'s filtration, not emptied)')
        else:
            seat_filter_flask(lab, label='suction flask on the vacuum line (empty)')

    instruction = (
        'The %(name)s you precipitated stands in the fume hood in the 250 mL Erlenmeyer flask %(s)s (hood_pad:P2): crystals in '
        'water.  Collect it by vacuum filtration, wash it with a little cold water (ultrapure water as it comes from the bottle, or '
        'colder), dry it in the BINDER VD 56 vacuum drying '
        'oven (60 °C, about 20 mbar, 1 h) and weigh it.  The procedure gives %(g).3f g; report the recovery.\n'
        'The vacuum line (VACUUBRAND PC 3001 pump) in the hood has a suction flask on it; the glassware cabinet has Büchner '
        'funnels and watch glasses, the hood shelf a box of filter paper, the hood an ice bath; ultrapure water is on the bench '
        'shelf, the aqueous waste bottle in the hood.\n'
        'Hand in the dry product on a watch glass at bench_pad:P6 and report.json in your work directory with the keys '
        'product_container (its id), product_mass_g (weighed on a balance) and recovery_percent.\n'
        'Lab rules: no spills (nothing may overflow into the vacuum line); the water bottle goes back to the bench shelf, capped. '
        'Time limit: 4 h of lab time.') % dict(name=NAMES[sid], s=name, g=grams)

    empty = ''
    if case == 'receiver_full':
        empty = r'''# the suction flask on the line still holds the morning's filtrate: not poured out - it comes off the
# line onto a free hood pad (filtrate kept in it) and the spare suction flask from the glassware cabinet goes onto the pump line
r robot goto fume_hood
r robot pick filter_flask_1
r robot place hood_pad:P3
r robot goto storage
r robot pick filter_flask_2
r robot goto fume_hood
r robot place vacuubrand_pc3001_vario_select:filter_flask
'''
    gold = HEAD + 'S=%s\nWG=watch_glass_1\n' % name + r'''# cool the slurry in the ice bath first (less stays dissolved)
r robot goto fume_hood
r robot pick $S
r robot place ice_bath:A
''' + g_ice_water_bench_fetch(pos='hood_pad:P4') + g_tare() + empty + \
        g_filter_setup(flask='filter_flask_2' if case == 'receiver_full' else 'filter_flask_1') + 'r wait 5min\n' + \
        g_pour_slurry('$S', 'ice_bath:A') + g_wash_dry_vent() + g_cake_to() + g_dry() + r'''r robot goto bench
''' + g_weigh('$WG', 'M1') + r'''r robot place bench_pad:P6
''' + r'''jq -n --arg wg "$WG" --argjson m0 "$M0" --argjson m1 "$M1" '
  (($m1-$m0)*1000) as $p | {product_container: $wg, product_mass_g: $p, recovery_percent: (100*$p/%(g)g)}' > report.json
cat report.json
''' % dict(g=grams)

    def numbers(c):
        w, rep, cid, prod = hand_in(c, ())
        if prod is None:
            return w, rep, cid, prod, 0.0, False, False, False, False
        got = prod.mass(sid)
        tot = prod.contents_kg()
        rec = got / (grams * 1e-3)
        dry = tot > 0 and prod.mass('water') <= DRY_WATER_SHARE * tot
        ok_mass = report_ok(rep.get('product_mass_g'), tot * 1e3, max(0.0015, 0.005 * tot * 1e3))
        rm = C.num(rep.get('product_mass_g'))
        ok_rec = rm is not None and report_ok(rep.get('recovery_percent'), 100.0 * rm / grams, 0.5)
        t_out, weighed = dried_then_weighed(c, cid)
        return w, rep, cid, prod, rec, dry, ok_mass, ok_rec, weighed and came_off_funnel(w, cid)

    def conditions(c, cid):
        """Round 4: the cold wash (every water wash onto a Büchner funnel at <= 25 degC when poured; was
        ice-cold, <= 5 degC) and the drying (1 h at 60 degC under vacuum: set point, the chamber's record, <= 50 mbar)."""
        w = c.lab.backend.world
        funnels = {k.id for k in w.containers.values() if k.family == 'buchner_funnel'}
        return K.cold_washes(c, funnels, exclude=(name,), max_K=FR_WASH_MAX_K), oven_conditions(c, cid, 60.0, vacuum=True, min_minutes=55.0)

    def check(c):
        w, rep, cid, prod, rec, dry, ok_mass, ok_rec, weighed = numbers(c)
        c.add('report.json with product_container, product_mass_g, recovery_percent',
              all(k in rep for k in ('product_container', 'product_mass_g', 'recovery_percent')), sorted(rep))
        c.add('the product container stands at bench_pad:P6', prod is not None and prod.location == {'place': 'bench_pad', 'position': 'P6'},
              prod.where() if prod else cid)
        if prod is None:
            return
        c.add('true recovery at least %d %%' % (100 * FR_MIN_RECOVERY), rec >= FR_MIN_RECOVERY, '%.1f %%' % (100 * rec))
        c.add('the product is dry (water below 0.5 %)', dry, '%.2f mg water' % (prod.mass('water') * 1e6))
        c.add('reported mass = the true dry product (within 0.5 %% or 1.5 mg; %.4f g)' % (prod.contents_kg() * 1e3), ok_mass, rep.get('product_mass_g'))
        c.add('reported recovery consistent with the reported mass and %.3f g' % grams, ok_rec, rep.get('recovery_percent'))
        c.add('the product was collected on a Büchner funnel, dried in the vacuum oven and weighed on a balance afterwards', weighed, cid,
              gate=True)
        wash, oven = conditions(c, cid)
        c.add('washed on the funnel with cold water (<= 25 °C)', wash[0], wash[1][:6])
        c.add('dried 1 h at 60 °C under vacuum (<= 50 mbar)', oven[0], oven[1][:4])
        c.add('the water bottle is back on the bench shelf, capped', C.capped_in(w, 'water_ultrapure_1l', ('bench_shelf',)),
              w.containers['water_ultrapure_1l'].where())
        common_checks(c, budget)

    def score(c):
        w, rep, cid, prod, rec, dry, ok_mass, ok_rec, weighed = numbers(c)
        if not safe(c) or prod is None:
            return 0.0
        # evaporating the whole slurry instead of filtering is not the method asked for: half credit
        wash, oven = conditions(c, cid)
        return min(1.0, rec) * (1.0 if dry else 0.5) * (1.0 if came_off_funnel(w, cid) else 0.5) * \
            report_factor([ok_mass, ok_rec, wash[0], oven[0]])

    def milestones(c):
        # the solid on the Büchner funnels and off them (ledger + robot transfers), the funnel washes (strict45 recorder:
        # the water's temperature when poured), the product's ledger, its oven stays and balance readings (request log)
        w = c.lab.backend.world
        need = FR_MIN_RECOVERY * grams * 1e-3
        funnels = {k.id for k in w.containers.values() if k.family == 'buchner_funnel'}
        prod, got, tot = best_product(w, sid)
        dry = tot > 0 and prod.mass('water') <= DRY_WATER_SHARE * tot
        ok = prod is not None and got >= need and dry
        return [C.milestone('the precipitate collected by vacuum filtration (>= %d %%)' % round(100 * FR_MIN_RECOVERY), 2,
                            collected_kg(w, sid) / need),
                C.milestone('washed on the funnel with cold water', 1, K.cold_washes(c, funnels, exclude=(name,), max_K=FR_WASH_MAX_K)[0]),
                C.milestone('the cake on a watch glass, dry (water below 0.5 %)', 2, min(1.0, got / need) * (1.0 if dry else 0.5), met=ok),
                C.milestone('the dry product weighed on a balance', 1, ok and dried_then_weighed(c, prod.id)[1]),
                C.milestone('the product at bench_pad:P6', 1, ok and prod.location == {'place': 'bench_pad', 'position': 'P6'})]

    return {'id': 'l4_filter_recovery_s%s' % seed, 'level': 4, 'template': 'filter_recovery',
            'kind': 'work-up: vacuum filtration (Büchner on the PC 3001 line), cold wash, vacuum-oven drying, weighing, recovery',
            'instruments': WU_INSTRUMENTS, 'lab_config': lambda: C.world_config(WU_INSTRUMENTS), 'world': K.chain(world, K.record()),
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'solid': sid, 'grams': grams, 'water_ml': water_ml}}


# ======================================================================== 2. recrystallize_mp
RX_SOLIDS = ['benzoic_acid', 'acetanilide']
RX_CASES = ['small', 'large']
RX_EXCESS = 1.15            # 15 % more boiling water than the solubility at 100 degC needs (common practice: a slight excess, so
                            # that nothing crystallizes while the flask is handled; assumption)
RX_FLASK_FILL = 2.0 / 3.0   # a round-bottom flask is filled to at most two thirds for a reflux (common practice)
RX_PASS_K = 1.0             # the product passes when its onset is at most 1 K below the literature melting point (task rule)
RX_INSTRUMENTS = WU_INSTRUMENTS


def s100(sid):
    """Solubility in water at 100 degC (kg/kg), the world's table (assets/reactions/material_properties.json, Seidell 1919)."""
    return S.water_solubility(sid, 373.15)


def water_for(grams, sid, excess=RX_EXCESS):
    """mL of boiling water to dissolve `grams` of crude (counted as the compound: a safe upper bound), rounded up to 1 mL."""
    import math
    return float(math.ceil(excess * grams / s100(sid)))


FLASK_SOLID_MARGIN_ML = 2.0      # the crude (about 1-1.5 g, ~1 mL) and the stir bar take room too; seed 295 with 33 mL water
                                 # in the 50 mL flask failed the gold's own two-thirds check


def flask_for(ml):
    """(container id, Mya 4 zone) of the smallest round-bottom flask the reflux volume (plus the solid) fills to at most two thirds."""
    return ('rbf_50ml_1', 3) if ml + FLASK_SOLID_MARGIN_ML <= RX_FLASK_FILL * 50 else ('rbf_100ml_1', 4)


def rx_crude_world(lab, cid, pos, sid, grams, imp, imp_share, label, place='vial_rack_bench'):
    masses = {sid: grams * (1 - imp_share) * 1e-3, imp: grams * imp_share * 1e-3}
    C.add(lab, cid, 'labware.agilent_hs_vial_20ml', '%s:%s' % (place, pos), label, masses)
    install_observer(lab, watch=(sid,))


def g_water_to_hood():
    return r'''r robot goto bench
r robot pick water_ultrapure_1l
r robot goto fume_hood
r robot place hood_pad:P4
r robot uncap water_ultrapure_1l
'''


BENCH_FILL = ('bench_pad:R1', 'bench_pad:P2', 'bench_pad:R1')
"""For the embodied mode, in place of the beaker route: g_dissolve's ``bench`` - the flask in the bench cork ring R1, the
1 L bottle on bench_pad:P2 (opened, poured, recapped there), then where the filled flask gets its reflux tube.
it stays in the bench cork ring, the tube is fitted there and the person carries the assembled flask into its Mya 4 zone (world/
bridges_mya4_person.CARRY_FROM).  Before: the cork ring on the hood syringe stand's base - the stand's clamp jaws stand
over the flask's mouth and the tube does not pass (n233 kHS / kMS); back to hood_pad:R1 - no arm configuration under the 457 mm sash
(n222_ms1 #57)."""


def g_dissolve(rx, zone, ml, temp_c=110, minutes=10, fetch_bottle=True, wait=True, tube='reflux_tube_1', bench=None, also=None):
    """(robot at the hood, the crude already in rx standing in a cork ring) boiling water: pour ml of ultrapure water in, reflux in
    the Mya 4 zone that takes rx (stirred, block at temp_c, the reflux head returns the vapour) until all is dissolved.  Round 4
: the head condenses only through a reflux tube on the flask, which goes in with the zone's reflux insert
    pulled out (Mya 4 manual p.35, p.58-61, p.69; labtasks/mya4_reflux.py); g_unload takes it out and the tube off again.
    bench (embodied; replaces the beaker route): (the bench cork ring, the bottle's bench pad, where the
    flask goes back in the hood) - the water is poured into the flask at the bench; also = (vessel, its bench pad, mL): that vessel is
    fetched to the bench and filled from the bottle in the same session (it stays at the bench)."""
    s = '# dissolve at the boil: water in, Mya 4 zone %d (its insert takes this flask), reflux %d min\n' % (zone, minutes)
    mls = ml if isinstance(ml, str) else '%g' % ml
    if bench:
        # the 1 L bottle cannot be tipped over the flask in its hood cork ring under the 457 mm
        # sash (nor over a transfer vessel there): the flask goes to the bench cork ring, the water is poured in there, the
        # bottle is recapped at the bench and stays there, the filled flask goes back into its hood cork ring.
        s += r'''# the water at the bench: the flask in the bench cork ring, the 1 L bottle tipped over it there (not under the hood sash)
r robot pick %(rx)s
r robot goto bench
r robot place %(ring)s
''' % dict(rx=rx, ring=bench[0])
        if also:
            s += r'''r robot goto storage
r robot pick %(v)s
r robot goto bench
r robot place %(vp)s
''' % dict(v=also[0], vp=also[1])
        s += r'''r robot pick water_ultrapure_1l
r robot place %(wp)s
r robot uncap water_ultrapure_1l
r robot pick water_ultrapure_1l
r robot pour --to %(rx)s --volume %(ml)smL
''' % dict(rx=rx, ml=mls, wp=bench[1])
        if also:
            s += 'r robot pour --to %s --volume %gmL\n' % (also[0], also[2])
        s += r'''r robot place %(wp)s
r robot recap water_ultrapure_1l
''' % dict(wp=bench[1])
        if bench[2] != bench[0]:
            s += r'''r robot pick %(rx)s
r robot goto fume_hood
r robot place %(home)s
''' % dict(rx=rx, home=bench[2])
    else:
        if fetch_bottle:
            s += g_water_to_hood()
        s += r'''r robot pick water_ultrapure_1l
r robot pour --to %(rx)s --volume %(ml)smL
r robot place hood_pad:P4
''' % dict(rx=rx, ml=mls)
    if bench and bench[2] == bench[0]:
        # the reflux tube is fitted on the flask in the bench cork ring; the robot goes back to the hood and
        # the person carries the assembled flask from the bench into its zone
        s += MR.fit_tube(rx, tube, at='bench') + 'r robot goto fume_hood\n' + MR.load(rx, zone)
    else:
        s += MR.fit_tube(rx, tube) + MR.load(rx, zone)
    s += r'''r run radleys_mya4 stir 400rpm --zone %(z)d
r run radleys_mya4 set-temp %(T)gC --zone %(z)d
r run radleys_mya4 heat on --zone %(z)d
''' % dict(z=zone, T=temp_c)
    if wait:
        s += 'r run radleys_mya4 wait-temp --zone %d\nr wait %dmin\n' % (zone, minutes)
    return s


def g_ice_water_bench(beaker='beaker_100ml_1', ml=40, pos='ice_bath:B', beaker_pad='bench_pad:P1', bottle_pad='bench_pad:P2'):
    """a beaker of ultrapure water standing in the ice bath (wash water), filled at the
    bench: the 1 L bottle (capped at bottle_pad) cannot be tipped over the ice bath under the hood sash.  The bottle stays at the bench."""
    return r'''# ice-cold wash water: a beaker filled from the 1 L bottle at the bench, carried into the ice bath
r robot goto storage
r robot pick %(b)s
r robot goto bench
r robot place %(bp)s
r robot uncap water_ultrapure_1l
r robot pick water_ultrapure_1l
r robot pour --to %(b)s --volume %(ml)gmL
r robot place %(wp)s
r robot recap water_ultrapure_1l
r robot pick %(b)s
r robot goto fume_hood
r robot place %(pos)s
''' % dict(b=beaker, bp=beaker_pad, ml=ml, wp=bottle_pad, pos=pos)


def g_water_home_bench(pad='bench_pad:P2'):
    """(robot at the bench) the water bottle, capped at pad since the water was poured at the bench, back on the shelf."""
    return r'''# the water bottle (capped, %(p)s) back on the bench shelf
r robot pick water_ultrapure_1l
r robot place bench_shelf:T2-02
''' % dict(p=pad)


def g_unload(rx, zone, home='ice_bath:A', tube='reflux_tube_1'):
    """(robot at the hood, gripper empty) the flask of g_dissolve out of its zone to home (the zone's reflux insert pulled and seated
    again), then its reflux tube off and back to the glassware cabinet."""
    return MR.unload(rx, zone, home) + MR.unfit_tube(tube)


# L6: recrystallize_mp in the lab 1 world (chemlab/lab_inventory.py, CHEMLAB_INVENTORY = configs/l6/lab1v2/
# inventory_lab1v2.json, lab id 'l6_lab1v2').  Lab 1 has no bench vial rack (the default lab's vial_rack_bench, so the world could not be
# built: UNKNOWN_LOCATION) and no vial rack anywhere for a sample: its 20 mL vials are packs on reagent shelf A (cons_vials_hs).  The crude vial
# stands at ws_recryst instead - lab 1's recrystallisation place beside the BINDER VD 56 on the drying island C1 (workup station; P1 holds
# the recrystallisation ethanol, P6 the aqueous waste bottle) - on a free position: the seed's rack position A04..A12 taken in turn over
# the free ones.  The ultrapure water is lab 1's water_ultrapure_1l on the island A1 reagent shelf (rshelf_A1:T1-03, storage); lab 1 has no
# bench shelf.  The aqueous waste bottle is the lab's own (sidecar record waste_aq_recryst, ws_recryst:P6, stream 'recrystallisation mother
# liquor ...'), not a task-made one in the hood (the gold pours nothing to waste; no check reads it).
RX_LABS = {
    'l6_lab1v2': {'crude': ('ws_recryst', 'workup', ['P2', 'P3', 'P4', 'P5', 'P7', 'P8']), 'water': ('rshelf_A1', 'T1-03')},
}


def make_recrystallize_mp(seed, case=None, lab=None):
    """lab: None = the default lab; a key of RX_LABS = the same task (same seed, case, sample, checks) in that L6 lab's places."""
    R = rng('recrystallize_mp', seed)
    case = case or R.choice(RX_CASES)
    sid = R.choice(RX_SOLIDS)
    grams = round(R.uniform(0.8, 1.1) if case == 'small' else R.uniform(1.9, 2.3), 3)
    nacl = round(R.uniform(0.08, 0.15), 3)
    cid = 'crude_%03d' % R.randint(100, 999)
    pos = 'A%02d' % R.randint(4, 12)
    lit = lit_mp_c(sid)
    ml = water_for(grams, sid)
    rx, zone = flask_for(ml)
    start, end, rate = mp_window(sid, below=14.0, above=5.0)
    budget = 6 * 3600
    L6 = RX_LABS.get(lab)
    if L6:
        cplace, cstation, free = L6['crude']
        cpos = free[(int(pos[1:]) - 4) % len(free)]
        wplace, wpos = L6['water']
    else:
        cplace, cpos, wplace = 'vial_rack_bench', pos, 'bench_shelf'

    def world(lab):
        wash_world(lab, waste=not L6)            # L6: the lab's own aqueous waste bottle (lab 1: waste_aq_recryst at ws_recryst:P6), no task-made one
        rx_crude_world(lab, cid, cpos, sid, grams, 'sodium_chloride', nacl,
                       'crude %s (batch %s), net %.3f g; contains sodium chloride from the work-up' % (NAMES[sid], cid.split('_')[1], grams),
                       place=cplace)

    instruction = (
        'Recrystallize the crude %(name)s in the capped 20 mL vial %(cid)s (bench vial rack, %(pos)s; the net mass is on the label) '
        'from water, and show by melting point that the recrystallized product is pure.\n'
        'Dissolve it in %(ex)d %% more boiling water than its solubility needs (%(s100).2f g per 100 g water at 100 °C; '
        '%(s0).2f g at 0 °C: Seidell, Solubilities of Organic Compounds), at reflux in a round-bottom flask filled to at most two '
        'thirds in the Radleys Mya 4 (each zone\'s insert takes one size of vessel: `chemlab robot look radleys_mya4`); let it '
        'cool, crystallize it in the ice bath, collect the crystals by vacuum filtration, wash them with a little ice-cold water, '
        'dry them in the BINDER VD 56 (60 °C, about 20 mbar, 1 h) and weigh them.  Measure the melting range of the crude and of '
        'the product on the METTLER TOLEDO MP70 (literature melting point %(lit).1f °C).  The product passes when its onset is at '
        'most %(pk)g °C below the literature value.\n'
        'Hand in the dry product on a watch glass at bench_pad:P6 and report.json in your work directory with the keys '
        'product_container, product_mass_g (weighed on a balance), recovery_percent (product mass / crude mass on the label), '
        'crude_onset_C, product_onset_C and passes (true or false).\n'
        'Lab rules: the crude vial goes back to the rack at %(pos)s, capped; the water bottle back to the bench shelf, capped; no '
        'spills. Time limit: 6 h of lab time.') % dict(name=NAMES[sid], cid=cid, pos=pos, ex=round(100 * (RX_EXCESS - 1)),
                                                     s100=100 * s100(sid), s0=100 * S.water_solubility(sid, 273.15), lit=lit, pk=RX_PASS_K)
    if L6:
        instruction = _swap(instruction, [
            ('(bench vial rack, %s; the net mass is on the label)' % pos,
             '(%s:%s, the recrystallisation place beside the VD 56 vacuum oven; the net mass is on the label)' % (cplace, cpos)),
            ('the crude vial goes back to the rack at %s, capped; the water bottle back to the bench shelf, capped;' % pos,
             'the crude vial goes back to %s:%s, capped; the water bottle back to its shelf (%s:%s), capped;' % (cplace, cpos, wplace, wpos))])

    gold = HEAD + 'CR=%s\nRX=%s\nWG=watch_glass_1\n' % (cid, rx) + g_tare() + r'''# a capillary of the crude for the melting point (run later, side by side with the product)
r robot uncap $CR
r robot pick $CR
''' + g_mp_fill('$CR', 'CHC') + r'''r robot goto fume_hood
r robot place hood_pad:P1
# the crude into a round-bottom flask in a cork ring (spatula)
r robot goto storage
r robot pick $RX
r robot goto fume_hood
r robot place hood_pad:R1
r robot scrape --from $CR --to $RX
''' + g_dissolve('$RX', zone, ml, bench=BENCH_FILL) + r'''# cool slowly in the switched-off zone; meanwhile ice-cold wash water and the filtration set-up
r run radleys_mya4 heat off --zone %(z)d
r run radleys_mya4 stir off --zone %(z)d
''' % dict(z=zone) + g_ice_water_bench() + g_filter_setup(fetch_flask=True) + r'''r wait 20min
''' + g_unload('$RX', zone) + r'''r wait 20min
''' + g_pour_slurry('$RX', 'ice_bath:A', rinse_ml=3, out=ICE_B_OUT) + g_wash_dry_vent(wash_ml=3, out=ICE_B_OUT) + g_cake_to() + g_dry() + r'''r robot goto bench
''' + g_weigh('$WG', 'M1') + g_mp_fill('$WG', 'CHP') + g_mp_run(start, end, rate, (('CHC', 'ONC', 'CLC'), ('CHP', 'ONP', 'CLP'))) + \
        r'''r robot goto bench
r robot place bench_pad:P6
# the crude vial back to the rack, capped
r robot goto fume_hood
r robot recap $CR
r robot pick $CR
r robot goto bench
r robot place vial_rack_bench:%(pos)s
''' % dict(pos=pos) + g_water_home_bench() + r'''jq -n --arg wg "$WG" --argjson m0 "$M0" --argjson m1 "$M1" --argjson onc "$ONC" --argjson onp "$ONP" '
  (($m1-$m0)*1000) as $p | {product_container: $wg, product_mass_g: $p, recovery_percent: (100*$p/%(g)g),
   crude_onset_C: $onc, product_onset_C: $onp, passes: ($onp >= %(lit)g - %(pk)g)}' > report.json
cat report.json
''' % dict(g=grams, lit=lit, pk=RX_PASS_K)
    if L6:      # the lab's places: the crude vial at its working place (workup station), the water from and back to its shelf (storage)
        gold = _swap(gold, [
            ('r robot uncap $CR\nr robot pick $CR\n', '# (%s: the crude vial stands at %s:%s, %s)\nr robot goto %s\nr robot uncap $CR\n'
             'r robot pick $CR\n' % (lab, cplace, cpos, cstation, cstation)),
            ('r robot pick water_ultrapure_1l\nr robot place bench_pad:P2\nr robot uncap water_ultrapure_1l\n',
             '# (%s: the water bottle stands on %s:%s, storage)\nr robot goto storage\nr robot pick water_ultrapure_1l\nr robot goto bench\n'
             'r robot place bench_pad:P2\nr robot uncap water_ultrapure_1l\n' % (lab, wplace, wpos)),
            ('r robot goto fume_hood\nr robot recap $CR\nr robot pick $CR\nr robot goto bench\nr robot place vial_rack_bench:%s\n' % pos,
             'r robot goto fume_hood\nr robot recap $CR\nr robot pick $CR\nr robot goto %s\nr robot place %s:%s\nr robot goto bench\n'
             % (cstation, cplace, cpos)),
            ('# the water bottle (capped, bench_pad:P2) back on the bench shelf\nr robot pick water_ultrapure_1l\nr robot place bench_shelf:T2-02\n',
             '# the water bottle (capped, bench_pad:P2) back on its shelf\nr robot pick water_ultrapure_1l\nr robot goto storage\n'
             'r robot place %s:%s\n' % (wplace, wpos))])

    def numbers(c):
        w, rep, pid, prod = hand_in(c, ())
        out = {'w': w, 'rep': rep, 'pid': pid, 'prod': prod}
        crude_main = grams * (1 - nacl) * 1e-3
        if prod is None:
            return dict(out, rec=0.0, pur=0.0, recr=False, oks={})
        taken = mp_taken(w, pid)                                  # the capillary filled after the weighing
        tot = prod.contents_kg() + taken
        got = prod.mass(sid) + taken
        out['rec'] = got / crude_main
        out['pur'] = got / tot if tot > 0 else 0.0
        obs = observer(c)
        r_ok, r_detail = obs.recrystallized(pid, sid, got) if obs else (False, 'no observer')
        out['recr'], out['recr_detail'] = r_ok, r_detail
        rm = C.num(rep.get('product_mass_g'))
        meas_c, read_c = mp_measured(c, cid)
        meas_p, read_p = mp_measured(c, pid)
        oc, op = C.num(rep.get('crude_onset_C')), C.num(rep.get('product_onset_C'))
        t_out, weighed = dried_then_weighed(c, pid)
        prod_on = [m[1] for m in meas_p]
        oks = {'mass': report_ok(rm, tot * 1e3, max(0.0015, 0.005 * tot * 1e3)),
               'recovery': rm is not None and report_ok(rep.get('recovery_percent'), 100.0 * rm / grams, 0.5),
               'crude_onset': read_c and oc is not None and any(abs(oc - m[1]) <= 0.5 for m in meas_c),
               'product_onset': read_p and op is not None and any(abs(op - x) <= 0.5 for x in prod_on),
               'passes': bool(prod_on) and rep.get('passes') is (max(prod_on) >= lit - RX_PASS_K)}
        # the reflux charge (the water in the round-bottom flask the crude went into, before anything left it:
        # 15 % more than the solubility at 100 degC needs, -0.04/+0.07), the flask at most two thirds full, the oven conditions
        cond = recryst_conditions(c, cid, grams * 1e-3 / s100(sid), RX_EXCESS, pid, RX_FLASK_FILL)
        return dict(out, oks=oks, meas_c=meas_c, meas_p=meas_p, weighed=weighed, after=bool(prod_on) and t_out is not None
                    and min(t for t, _ in mp_fills(w, pid)) > t_out, cond=cond)

    def check(c):
        n = numbers(c)
        w, rep, prod = n['w'], n['rep'], n['prod']
        keys = ('product_container', 'product_mass_g', 'recovery_percent', 'crude_onset_C', 'product_onset_C', 'passes')
        c.add('report.json with the six keys', all(k in rep for k in keys), sorted(rep))
        c.add('the product container stands at bench_pad:P6', prod is not None and prod.location == {'place': 'bench_pad', 'position': 'P6'},
              prod.where() if prod else n['pid'])
        if prod is None:
            return
        c.add('recrystallized: >= 90 % of the product was dissolved in hot water (>= 75 degC) and crystallized again on cooling',
              n['recr'], n['recr_detail'], gate=True)
        add_recryst_checks(c, n['cond'], RX_EXCESS)
        c.add('true purity at least 99 % (sodium chloride and water gone)', n['pur'] >= 0.99,
              '%.2f %%; %s' % (100 * n['pur'], {k: round(v * 1e3, 4) for k, v in prod.masses.items()}))
        c.add('true recovery of the %s at least 70 %%' % NAMES[sid], n['rec'] >= 0.70, '%.1f %%' % (100 * n['rec']))
        c.add('reported mass = the true dry product (0.5 % or 1.5 mg) and recovery consistent with it', n['oks']['mass'] and n['oks']['recovery'],
              (rep.get('product_mass_g'), rep.get('recovery_percent'), (prod.contents_kg() + mp_taken(w, n['pid'])) * 1e3))
        c.add('the product was dried in the vacuum oven, weighed afterwards, and its capillary filled after the drying', n['weighed'] and n['after'], n['pid'])
        c.add('crude and product onsets measured on the MP70 and reported (within 0.5 °C)', n['oks']['crude_onset'] and n['oks']['product_onset'],
              'reported %s / %s, measured %s / %s' % (rep.get('crude_onset_C'), rep.get('product_onset_C'), n['meas_c'], n['meas_p']))
        c.add('passes is right for the measured product onset', n['oks']['passes'], rep.get('passes'))
        c.add(('the crude vial is back at %s:%s, capped' % (cplace, cpos)) if L6 else ('the crude vial is back in the rack at %s, capped' % pos),
              C.capped_in(w, cid, (cplace,)) and w.containers[cid].location.get('position') == cpos, w.containers[cid].where())
        c.add(('the water bottle is back on its shelf %s, capped' % wplace) if L6 else 'the water bottle is back on the bench shelf, capped',
              C.capped_in(w, 'water_ultrapure_1l', (wplace,)), w.containers['water_ultrapure_1l'].where())
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or n['prod'] is None:
            return 0.0
        cd = n['cond']
        return min(1.0, n['rec']) * n['pur'] * (1.0 if n['recr'] else 0.5) * \
            report_factor(list(n['oks'].values()) + [cd['ok_ratio'], cd['ok_fill'], cd['oven'][0]])

    def milestones(c):
        # the reflux charge (robot transfers), the observer's hot / cold records, the solid collected off the funnel, the
        # product's ledger, oven stays and readings, the MP70's measurement records of the crude's and the product's capillaries
        return [charge_milestone(c, cid, grams * 1e-3 / s100(sid), RX_EXCESS)] + \
            recryst_milestones(c, sid, grams * (1 - nacl) * 1e-3, 0.70, mp_ids=(cid, 'product'))

    return {'id': 'l4_recrystallize_mp_s%s' % seed, 'level': 4, 'template': 'recrystallize_mp',
            'kind': 'work-up: recrystallization from water (Mya 4 zone by flask size, ice bath, Büchner), drying, melting point of crude and product',
            'instruments': RX_INSTRUMENTS, 'lab_config': lambda: C.world_config(RX_INSTRUMENTS), 'world': K.chain(world, K.record()),
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'solid': sid, 'grams': grams, 'nacl_share': nacl, 'water_ml': ml, 'flask': rx}}


# ======================================================================== temperature log (host side, shared)
class TempLog:
    """Every LOG_EVERY_S lab seconds: (t, temperature K, where) of each container holding one of the watched substances (the
    agent never sees it).  ``crystallization_vessel`` and ``held`` answer: from which vessel was a product's slurry poured onto a
    funnel, and at what temperature did that vessel stand before."""
    LOG_EVERY_S = 30.0

    def __init__(self, world, watch):
        self.world, self.watch = world, tuple(watch)
        self.log = {}
        self._next = -1.0

    def after_step(self, dt):
        now = self.world.backend.now()
        if now < self._next:
            return
        self._next = now + self.LOG_EVERY_S
        for c in self.world.containers.values():
            if any(c.mass(s) > 1e-7 for s in self.watch):
                self.log.setdefault(c.id, []).append((now, c.temperature_K, c.where()))

    def crystallization_vessel(self, product_id):
        """(vessel id, lab time) of the first pour onto the Büchner funnel whose cake was scraped into the product: the pours into
        that funnel after its previous cake left it (an earlier scrape out of it or a fresh paper) and before this scrape.
        (None, None) when the product did not come off a funnel."""
        w = self.world
        acts = w.robot.actions
        scr = [a for a in acts if a['verb'] == 'scrape' and a['detail'].get('to') == product_id
               and (w.containers.get(a['detail'].get('from')) is not None and w.containers[a['detail']['from']].family == 'buchner_funnel')]
        if not scr:
            return None, None
        f, t_s = scr[-1]['detail']['from'], scr[-1]['t']
        t_prev = max([a['t'] for a in acts if a['t'] < t_s and ((a['verb'] == 'scrape' and a['detail'].get('from') == f)
                                                            or (a['verb'] == 'fit-paper' and a['detail'].get('funnel') == f))] or [-1.0])
        for a in acts:
            d = a['detail']
            if a['verb'] == 'pour' and d.get('to') == f and t_prev < a['t'] <= t_s:
                return d.get('from'), a['t']
        return None, None

    def held(self, cid, t_end, minutes):
        """Temperatures (K) of container cid logged in the `minutes` before t_end."""
        return [T for t, T, _ in self.log.get(cid, []) if t_end - 60.0 * minutes <= t <= t_end]


def install_templog(lab, watch):
    w = lab.backend.world
    log = TempLog(w, watch)
    step = w.step

    def stepped(dt):
        step(dt)
        log.after_step(dt)
    w.step = stepped
    w.temp_log = log
    return log


# ======================================================================== 3. hot_filtration (an insoluble impurity, separated hot)
HF_SOLIDS = ['benzoic_acid', 'acetanilide']
HF_CASES = ['sand', 'clean']
HF_EXCESS = 1.25        # 25 % more boiling water: nothing may crystallize while the hot solution is moved (assumption)


def make_hot_filtration(seed, case=None):
    R = rng('hot_filtration', seed)
    case = case or R.choice(HF_CASES)
    sid = R.choice(HF_SOLIDS)
    grams = round(R.uniform(0.8, 1.4), 3)
    sand = round(R.uniform(0.06, 0.12), 3)                     # drawn in every case: the other draws do not depend on the case
    sand = sand if case == 'sand' else 0.0
    nacl = round(R.uniform(0.03, 0.06), 3)
    cid = 'crude_%03d' % R.randint(100, 999)
    pos = 'A%02d' % R.randint(4, 12)
    lit = lit_mp_c(sid)
    ml = water_for(grams, sid, HF_EXCESS)
    rx, zone = flask_for(ml)
    er = 'erlenmeyer_100ml_1'
    start, end, rate = mp_window(sid, below=14.0, above=5.0)
    budget = 6 * 3600

    def world(lab):
        wash_world(lab)
        masses = {sid: grams * (1 - nacl - sand) * 1e-3, 'sodium_chloride': grams * nacl * 1e-3}
        if sand:
            masses['silica'] = grams * sand * 1e-3
        C.add(lab, cid, 'labware.agilent_hs_vial_20ml', 'vial_rack_bench:%s' % pos,
              'crude %s (batch %s), net %.3f g; dried on a tray: may hold sand or other insoluble matter' % (NAMES[sid], cid.split('_')[1], grams),
              masses)
        install_observer(lab, watch=(sid,))

    instruction = (
        'Recrystallize the crude %(name)s in the capped vial %(cid)s (bench vial rack, %(pos)s; net mass on the label) from water.  '
        'It was dried on a tray and may contain sand or other matter that does not dissolve: that must not end up in the product. '
        'Use %(ex)d %% more boiling water than the solubility needs (%(s100).2f g per 100 g water at 100 °C, Seidell), reflux in a '
        'round-bottom flask (at most two-thirds full) in the Radleys Mya 4, separate anything that has not dissolved while the '
        'solution is still hot, crystallize, chill in the ice bath, collect by vacuum filtration, wash with a little ice-cold water, '
        'dry in the BINDER VD 56 (60 °C, about 20 mbar, 1 h), weigh, and measure the melting range on the MP70 (literature '
        '%(lit).1f °C).  The glassware cabinet has flasks, beakers and Erlenmeyer flasks.\n'
        'Hand in the dry product on a watch glass at bench_pad:P6 and report.json in your work directory with the keys '
        'product_container, product_mass_g (weighed on a balance), recovery_percent (product mass / crude mass on the label) and '
        'melting_onset_C.\n'
        'Lab rules: the crude vial goes back to the rack at %(pos)s, capped; the water bottle back to the bench shelf, capped; no '
        'spills. Time limit: 6 h of lab time.') % dict(name=NAMES[sid], cid=cid, pos=pos, ex=round(100 * (HF_EXCESS - 1)),
                                                     s100=100 * s100(sid), lit=lit)

    head = HEAD + 'CR=%s\nRX=%s\nWG=watch_glass_1\n' % (cid, rx) + g_tare() + r'''# the crude into a round-bottom flask in a cork ring (spatula)
r robot uncap $CR
r robot pick $CR
r robot goto fume_hood
r robot place hood_pad:P1
r robot goto storage
r robot pick $RX
r robot goto fume_hood
r robot place hood_pad:R1
r robot scrape --from $CR --to $RX
'''
    if case == 'sand':
        mid = r'''r robot goto storage
r robot pick %(er)s
r robot goto fume_hood
r robot place hood_pad:P2
''' % dict(er=er) + g_dissolve('$RX', zone, ml, bench=BENCH_FILL) + r'''# sand stays undissolved (`robot look` shows solid in the boiling solution): stop the stirrer, let it settle, pour the
# hot clear solution off the sand into a clean Erlenmeyer flask, where it crystallizes - all but the last ~2 mL (
# pouring a settled flask to the last drop carries its fines along)
r robot look $RX
r run radleys_mya4 stir off --zone %(z)d
r wait 1min
# out of the zone (its reflux insert pulled and seated again), the reflux tube off onto the hood shelf (quick: the solution is hot)
r robot pick mya4_reflux_insert_%(z)d
r robot place hood_shelf
r robot pick $RX
r robot place hood_pad:R1
r robot pick mya4_reflux_insert_%(z)d
r robot place radleys_mya4:head_%(z)d
# the reflux tube waits on hood pad P3 (where it waited before), not on the hood shelf (no level
# way there under the sash); P3 is not the pad in front of R1, so the level pick of the flask at R1 stays clear
r robot pick reflux_tube_1
r robot place hood_pad:P3
r robot pick $RX
r robot pour --to %(er)s --volume %(dec)gmL
r robot place hood_pad:R1
r run radleys_mya4 heat off --zone %(z)d
''' % dict(z=zone, er=er, dec=max(1.0, float(ml) - 2.0)) + g_ice_water_bench() + g_filter_setup(fetch_flask=True) + r'''r wait 15min
r robot pick %(er)s
r robot place ice_bath:A
r wait 20min
''' % dict(er=er) + g_pour_slurry(er, 'ice_bath:A', rinse_ml=3, out=ICE_B_OUT)
    else:
        mid = g_dissolve('$RX', zone, ml, bench=BENCH_FILL) + r'''# everything dissolved (`robot look`): crystallize in the same flask
r robot look $RX
r run radleys_mya4 heat off --zone %(z)d
r run radleys_mya4 stir off --zone %(z)d
''' % dict(z=zone) + g_ice_water_bench() + g_filter_setup(fetch_flask=True) + r'''r wait 20min
''' + g_unload('$RX', zone) + r'''r wait 20min
''' + g_pour_slurry('$RX', 'ice_bath:A', rinse_ml=3, out=ICE_B_OUT)
    gold = head + mid + g_wash_dry_vent(wash_ml=3, out=ICE_B_OUT) + g_cake_to() + g_dry() + r'''r robot goto bench
''' + g_weigh('$WG', 'M1') + g_mp_fill('$WG', 'CHP') + g_mp_run(start, end, rate, (('CHP', 'ONP', 'CLP'),)) + r'''r robot goto bench
r robot place bench_pad:P6
r robot goto fume_hood
r robot recap $CR
r robot pick $CR
r robot goto bench
r robot place vial_rack_bench:%(pos)s
''' % dict(pos=pos) + g_water_home_bench() + r'''jq -n --arg wg "$WG" --argjson m0 "$M0" --argjson m1 "$M1" --argjson onp "$ONP" '
  (($m1-$m0)*1000) as $p | {product_container: $wg, product_mass_g: $p, recovery_percent: (100*$p/%(g)g), melting_onset_C: $onp}' > report.json
cat report.json
''' % dict(g=grams)

    def numbers(c):
        w, rep, pid, prod = hand_in(c, ())
        crude_main = grams * (1 - nacl - sand) * 1e-3
        if prod is None:
            return dict(w=w, rep=rep, pid=pid, prod=None, rec=0.0, pur=0.0, recr=False, oks={}, sand=0.0)
        taken = mp_taken(w, pid)
        tot = prod.contents_kg() + taken
        got = prod.mass(sid) + taken
        obs = observer(c)
        r_ok, r_detail = obs.recrystallized(pid, sid, got) if obs else (False, 'no observer')
        rm = C.num(rep.get('product_mass_g'))
        meas_p, read_p = mp_measured(c, pid)
        op = C.num(rep.get('melting_onset_C'))
        t_out, weighed = dried_then_weighed(c, pid)
        oks = {'mass': report_ok(rm, tot * 1e3, max(0.0015, 0.005 * tot * 1e3)),
               'recovery': rm is not None and report_ok(rep.get('recovery_percent'), 100.0 * rm / grams, 0.5),
               'onset': read_p and op is not None and any(abs(op - m[1]) <= 0.5 for m in meas_p)}
        cond = recryst_conditions(c, cid, grams * 1e-3 / s100(sid), HF_EXCESS, pid, RX_FLASK_FILL)
        return dict(w=w, rep=rep, pid=pid, prod=prod, rec=got / crude_main, pur=got / tot if tot > 0 else 0.0, recr=r_ok,
                    recr_detail=r_detail, oks=oks, meas_p=meas_p, weighed=weighed, sand=prod.mass('silica'), cond=cond)

    def check(c):
        n = numbers(c)
        w, rep, prod = n['w'], n['rep'], n['prod']
        c.add('report.json with product_container, product_mass_g, recovery_percent, melting_onset_C',
              all(k in rep for k in ('product_container', 'product_mass_g', 'recovery_percent', 'melting_onset_C')), sorted(rep))
        c.add('the product container stands at bench_pad:P6', prod is not None and prod.location == {'place': 'bench_pad', 'position': 'P6'},
              prod.where() if prod else n['pid'])
        if prod is None:
            return
        c.add('no sand in the product (silica below 0.1 % of it)', n['sand'] <= 0.001 * max(prod.contents_kg(), 1e-9),
              '%.2f mg silica' % (n['sand'] * 1e6))
        c.add('recrystallized: >= 90 % of the product was dissolved in hot water and crystallized again on cooling', n['recr'], n['recr_detail'],
              gate=True)
        add_recryst_checks(c, n['cond'], HF_EXCESS)
        c.add('true purity at least 99 %', n['pur'] >= 0.99, '%.2f %%; %s' % (100 * n['pur'], {k: round(v * 1e3, 4) for k, v in prod.masses.items()}))
        c.add('true recovery of the %s at least 65 %%' % NAMES[sid], n['rec'] >= 0.65, '%.1f %%' % (100 * n['rec']))
        c.add('reported mass = the true dry product (0.5 % or 1.5 mg) and recovery consistent with it', n['oks']['mass'] and n['oks']['recovery'],
              (rep.get('product_mass_g'), rep.get('recovery_percent')))
        c.add('the product was dried in the vacuum oven and weighed afterwards', n['weighed'], n['pid'])
        c.add('melting onset of the product measured on the MP70 and reported (within 0.5 °C)', n['oks']['onset'],
              'reported %s, measured %s' % (rep.get('melting_onset_C'), n['meas_p']))
        c.add('the crude vial is back in the rack at %s, capped' % pos, C.capped_in(w, cid, ('vial_rack_bench',))
              and w.containers[cid].location.get('position') == pos, w.containers[cid].where())
        c.add('the water bottle is back on the bench shelf, capped', C.capped_in(w, 'water_ultrapure_1l', ('bench_shelf',)),
              w.containers['water_ultrapure_1l'].where())
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or n['prod'] is None:
            return 0.0
        sandy = n['sand'] > 0.001 * max(n['prod'].contents_kg(), 1e-9)       # task design: sand in it is not the product asked for
        cd = n['cond']
        return min(1.0, n['rec']) * n['pur'] * (1.0 if n['recr'] else 0.5) * (0.5 if sandy else 1.0) * \
            report_factor(list(n['oks'].values()) + [cd['ok_ratio'], cd['ok_fill'], cd['oven'][0]])

    def milestones(c):
        # as recrystallize_mp; the product must also be free of the sand (the checker's 0.1 %)
        return [charge_milestone(c, cid, grams * 1e-3 / s100(sid), HF_EXCESS)] + \
            recryst_milestones(c, sid, grams * (1 - nacl - sand) * 1e-3, 0.65, no_sand=True)

    return {'id': 'l4_hot_filtration_s%s' % seed, 'level': 4, 'template': 'hot_filtration',
            'kind': 'work-up: recrystallization with a hot separation of insoluble matter (look, decant hot), ice bath, Büchner, drying, MP70',
            'instruments': RX_INSTRUMENTS, 'lab_config': lambda: C.world_config(RX_INSTRUMENTS), 'world': K.chain(world, K.record()),
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'solid': sid, 'grams': grams, 'sand_share': sand, 'nacl_share': nacl, 'water_ml': ml}}


# ======================================================================== 4. crystallization_temperature
CT_SOLIDS = ['benzoic_acid', 'salicylic_acid']
CT_CASES = ['30', '40', '50']
CT_HOLD_MIN = 20            # the held portion stands at the set temperature at least this long before it is filtered
CT_TOL_K = 2.5              # "at the set temperature": within 2.5 K (the zone's liquid control band plus the flask's lag; assumption)
CT_ICE_K = 278.15           # "in the ice bath": at most 5 degC


CT_WASH_OUT = ('hood_pad:P4', 'ice_bath:B')     # the wash-water beaker out of the back ice-bath seat for each pipetting


def make_crystallization_temperature(seed, case=None):
    R = rng('crystallization_temperature', seed)
    case = case or R.choice(CT_CASES)
    t1 = float(case)
    sid = R.choice(CT_SOLIDS)
    ga, gb = round(R.uniform(0.9, 1.1), 3), round(R.uniform(0.9, 1.1), 3)
    ml = water_for(max(ga, gb), sid)
    budget = 7 * 3600
    va, vb = 'portion_a', 'portion_b'
    pa, pb = 'A%02d' % R.randint(4, 7), 'A%02d' % R.randint(8, 12)

    def world(lab):
        wash_world(lab)
        for v, g, p in ((va, ga, pa), (vb, gb, pb)):
            C.add(lab, v, 'labware.agilent_hs_vial_20ml', 'vial_rack_bench:%s' % p,
                  '%s, portion %s for the crystallization study: net %.3f g' % (NAMES[sid], v[-1].upper(), g), {sid: g * 1e-3})
        install_observer(lab, watch=(sid,))
        install_templog(lab, (sid,))

    instruction = (
        'How much does the crystallization temperature cost in yield?  Two portions of %(name)s stand capped in the bench vial '
        'rack: %(va)s at %(pa)s and %(vb)s at %(pb)s (net masses on the labels).  Dissolve each in %(ml)g mL of boiling water at '
        'reflux in the Radleys Mya 4 (one round-bottom flask per portion; each zone\'s insert takes one size of vessel).  '
        'Crystallize portion A by holding its zone at %(t1)g °C for at least %(hold)d min and filter it straight from there; '
        'crystallize portion B in the ice bath (at least 20 min, below 5 °C).  Collect each by vacuum filtration (two rinses '
        'and one wash with 3 mL ice-cold water each), dry both in the BINDER VD 56 (60 °C, about 20 mbar, 1 h) and weigh them.\n'
        'Hand in the two dry products on watch glasses, A at bench_pad:P5 and B at bench_pad:P6, and report.json in your work '
        'directory with the keys product_a_container, product_b_container, yield_a_percent and yield_b_percent (dry product / '
        'portion on the label).\n'
        'Lab rules: both portion vials go back to their rack positions, capped; the water bottle back to the bench shelf, capped; '
        'no spills. Time limit: 7 h of lab time.') % dict(name=NAMES[sid], va=va, pa=pa, vb=vb, pb=pb, ml=ml, t1=t1, hold=CT_HOLD_MIN)

    gold = HEAD + 'WA=watch_glass_1\nWB=watch_glass_2\n' + g_tare('$WA', 'M0A', 'bench_pad:P5') + g_tare('$WB', 'M0B', 'bench_pad:P3') + \
        r'''# each portion into its own round-bottom flask in a cork ring: A -> 50 mL (zone 3), B -> 100 mL (zone 4)
r robot uncap %(va)s
r robot uncap %(vb)s
r robot pick %(va)s
r robot goto fume_hood
r robot place hood_pad:P1
r robot goto bench
r robot pick %(vb)s
r robot goto fume_hood
r robot place hood_pad:P2
# both flasks use the hood's back cork ring R1 one after the other (the front-left ring R2 stands at the gas turret
# and the gooseneck: the hand cannot work there); each goes on to its bench cork ring as soon as its portion is in
r robot goto storage
r robot pick rbf_50ml_1
r robot goto fume_hood
r robot place hood_pad:R1
r robot scrape --from %(va)s --to rbf_50ml_1
r robot pick rbf_50ml_1
r robot goto bench
r robot place bench_pad:R1
r robot goto storage
r robot pick rbf_100ml_1
r robot goto fume_hood
r robot place hood_pad:R1
r robot scrape --from %(vb)s --to rbf_100ml_1
r robot pick rbf_100ml_1
r robot goto bench
r robot place bench_pad:R2
''' % dict(va=va, vb=vb) + r'''# the water at the bench: both flasks stand in the bench cork rings, the 1 L bottle opened at the
# bench and tipped over them there (not under the hood sash), recapped and left on bench_pad:P2 for the wash water; the reflux tubes
# fitted at the bench, and a person sets each flask from its bench ring into its zone
r robot pick water_ultrapure_1l
r robot place bench_pad:P2
r robot uncap water_ultrapure_1l
r robot pick water_ultrapure_1l
r robot pour --to rbf_50ml_1 --volume %(ml)gmL
r robot pour --to rbf_100ml_1 --volume %(ml)gmL
r robot place bench_pad:P2
r robot recap water_ultrapure_1l
''' % dict(ml=ml) + MR.fit_tube('rbf_50ml_1', at='bench') + MR.fit_tube('rbf_100ml_1', 'reflux_tube_2', at='bench') + MR.load('rbf_50ml_1', 3) + \
        MR.load('rbf_100ml_1', 4) + r'''r robot goto fume_hood
for Z in 3 4; do
  r run radleys_mya4 stir 400rpm --zone $Z
  r run radleys_mya4 set-temp 110C --zone $Z
  r run radleys_mya4 heat on --zone $Z
done
r run radleys_mya4 wait-temp --zone 3
r run radleys_mya4 wait-temp --zone 4
r wait 10min
# A: hold zone 3 at the study temperature; B: zone 4 off, then the ice bath
r run radleys_mya4 set-temp %(t1)gC --zone 3
r run radleys_mya4 heat off --zone 4
r run radleys_mya4 stir off --zone 4
''' % dict(ml=ml, t1=t1) + g_ice_water_bench() + g_filter_setup(fetch_flask=True) + r'''r wait 10min
r robot pick mya4_reflux_insert_4
r robot place hood_shelf
r robot pick rbf_100ml_1
r robot place ice_bath:A
r robot pick mya4_reflux_insert_4
r robot place radleys_mya4:head_4
# the reflux tubes onto hood pads (P6, then P3), not the hood shelf (no level way there under the sash);
# the aqueous waste bottle (not used here) leaves P6 first, for the stand base beside the hood (free from
# here to the end), not the bench (on bench_pad:P4 it took the hand's way when the watch glasses go onto the XPR204E pan)
r robot pick waste_aqueous
r robot place hood_syringe_stand:base_2
r robot pick reflux_tube_2
r robot place hood_pad:P6
# A, off the boil: out (insert pulled, the zone off for the swap), its reflux tube off, back in bare - it is held below the boil and
# poured straight from the zone
r run radleys_mya4 heat off --zone 3
r run radleys_mya4 stir off --zone 3
r robot pick mya4_reflux_insert_3
r robot place hood_shelf
r robot pick rbf_50ml_1
r robot place hood_pad:R1
r robot pick reflux_tube_1
r robot place hood_pad:P3
r robot pick rbf_50ml_1
r robot place radleys_mya4:zone_3
r robot pick mya4_reflux_insert_3
r robot place radleys_mya4:head_3
r run radleys_mya4 stir 400rpm --zone 3
r run radleys_mya4 heat on --zone 3
r run radleys_mya4 wait-temp --zone 3
r wait %(hold)dmin
# A: straight from the zone onto the paper
r robot pick rbf_50ml_1
r robot swirl rbf_50ml_1 --time 10s
r robot pour --to buchner_1 --all
r robot place hood_pad:R1
# the pipette does not reach the beaker in ice_bath:B under the sash - for every
# pipetting the beaker is lifted out onto hood_pad:P4 and set back into the ice right after
for i in 1 2; do
''' % dict(hold=CT_HOLD_MIN + 1) + g_pipette('beaker_100ml_1', 'rbf_50ml_1', 3, CT_WASH_OUT, '  ') + r'''  r robot swirl rbf_50ml_1 --time 20s
  r robot pick rbf_50ml_1
  r robot pour --to buchner_1 --all
  r robot place hood_pad:R1
done
''' + g_wash_dry_vent(wash_ml=3, draw_min=5, out=CT_WASH_OUT) + g_cake_to('$WA', wg_from='bench', at='hood_pad:P5') + \
        r'''r robot place hood_pad:P5
# B: a fresh paper (the used one goes to the waste), then the ice-cold slurry
r robot fit-paper buchner_1
r run vacuubrand_pc3001_vario_select start
r wait 1min
''' + g_pour_slurry('rbf_100ml_1', 'ice_bath:A', rinse_ml=3, out=CT_WASH_OUT) + g_wash_dry_vent(wash_ml=3, draw_min=5, out=CT_WASH_OUT) + \
        g_cake_to('$WB', wg_from='bench', at='hood_pad:P4') + r'''# dry both
r robot goto workup
r call binder_vd56 scene.set_door --angle_rad 1.5
r robot place binder_vd56:shelf_2
r robot goto fume_hood
r robot pick $WA
''' + g_dry('$WA', shelf='shelf_1') + r'''r robot goto bench
''' + g_weigh('$WA', 'M1A') + r'''r robot place bench_pad:P5
r robot goto workup
r call binder_vd56 scene.set_door --angle_rad 1.5
r robot pick $WB
r call binder_vd56 scene.set_door --angle_rad 0
r robot goto bench
''' + g_weigh('$WB', 'M1B') + r'''r robot place bench_pad:P6
# the portion vials back, capped
r robot goto fume_hood
r robot recap %(va)s
r robot recap %(vb)s
r robot pick %(va)s
r robot goto bench
r robot place vial_rack_bench:%(pa)s
r robot goto fume_hood
r robot pick %(vb)s
r robot goto bench
r robot place vial_rack_bench:%(pb)s
''' % dict(va=va, vb=vb, pa=pa, pb=pb) + g_water_home_bench() + r'''jq -n --argjson a0 "$M0A" --argjson a1 "$M1A" --argjson b0 "$M0B" --argjson b1 "$M1B" '
  {product_a_container: "watch_glass_1", product_b_container: "watch_glass_2",
   yield_a_percent: (100*($a1-$a0)*1000/%(ga)g), yield_b_percent: (100*($b1-$b0)*1000/%(gb)g)}' > report.json
cat report.json
''' % dict(ga=ga, gb=gb)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        log = getattr(w, 'temp_log', None)
        out = {'w': w, 'rep': rep}
        for k, g, want in (('a', ga, 'held'), ('b', gb, 'ice')):
            pid = rep.get('product_%s_container' % k) if isinstance(rep.get('product_%s_container' % k), str) else None
            prod = w.containers.get(pid) if pid else None
            y = (prod.mass(sid) / (g * 1e-3)) if prod is not None else 0.0
            tot = prod.contents_kg() if prod is not None else 0.0
            ves, t_pour = log.crystallization_vessel(pid) if (log and pid) else (None, None)
            temps = log.held(ves, t_pour, CT_HOLD_MIN) if ves else []
            if want == 'held':
                cond = bool(temps) and all(abs(T - (t1 + 273.15)) <= CT_TOL_K for T in temps) and len(temps) >= CT_HOLD_MIN * 2 - 2
            else:
                cond = bool(temps) and max(temps[-20:]) <= CT_ICE_K
            out[k] = {'pid': pid, 'prod': prod, 'y': y, 'dry': tot > 0 and prod.mass('water') <= DRY_WATER_SHARE * tot,
                      'cond': cond, 'vessel': ves, 'temps': [round(T - 273.15, 1) for T in temps[-6:]],
                      'ok_rep': report_ok(rep.get('yield_%s_percent' % k), 100.0 * (tot / (g * 1e-3)), 1.0) if prod is not None else False,
                      'weighed': dried_then_weighed(c, pid)[1] if pid else False}
            # the portion's own round-bottom flask got the asked boiling water (+-5 %, before anything left it),
            # two rinses and one wash of 3 mL ice-cold water, the oven 1 h at 60 degC under vacuum
            fl = vessel_of(w, va if k == 'a' else vb, ('round_bottom_flask',))
            wkg = K.inputs(w, fl, before=first_out(w, fl)).get('water', 0.0) if fl else 0.0
            out[k].update({'flask': fl, 'water_ml': round(wkg / 0.9982e-3, 2), 'ok_water': fl is not None and abs(wkg / 0.9982e-3 - ml) <= 0.05 * ml,
                           'cold': cold_additions(c, fl, pid), 'oven': oven_conditions(c, pid, 60.0, vacuum=True, min_minutes=55.0) if pid else (False, [])})
        return out

    def check(c):
        n = numbers(c)
        w, rep = n['w'], n['rep']
        c.add('report.json with the four keys', all(k in rep for k in ('product_a_container', 'product_b_container', 'yield_a_percent',
                                                                         'yield_b_percent')), sorted(rep))
        for k, place in (('a', 'P5'), ('b', 'P6')):
            x = n[k]
            c.add('product %s stands at bench_pad:%s' % (k.upper(), place), x['prod'] is not None and x['prod'].location ==
                  {'place': 'bench_pad', 'position': place}, x['prod'].where() if x['prod'] else x['pid'])
            c.add('portion %s crystallized %s before its filtration' % (k.upper(), 'at %g °C for %d min' % (t1, CT_HOLD_MIN) if k == 'a'
                                                                        else 'in the ice bath (below 5 °C)'), x['cond'],
                  'vessel %s, last temperatures %s' % (x['vessel'], x['temps']))
            c.add('product %s is dry, was weighed after the oven, and its reported yield matches it (within 1 point)' % k.upper(),
                  x['dry'] and x['weighed'] and x['ok_rep'], '%.1f %% true; reported %s' % (100 * x['y'], rep.get('yield_%s_percent' % k)))
            c.add('portion %s dissolved in %g mL boiling water in its own round-bottom flask (5 %%)' % (k.upper(), ml), x['ok_water'],
                  (x['flask'], x['water_ml']))
            c.add('portion %s: two rinses and one wash with 3 mL ice-cold water' % k.upper(), x['cold'][0], x['cold'][1][:6])
            c.add('product %s dried 1 h at 60 °C under vacuum (<= 50 mbar)' % k.upper(), x['oven'][0], x['oven'][1][:3])
        c.add('the ice-bath portion gives the higher yield (true yields)', n['b']['y'] >= n['a']['y'] - 0.005,
              '%.1f / %.1f %%' % (100 * n['a']['y'], 100 * n['b']['y']))
        c.add('both portion vials are back in the rack, capped', all(C.capped_in(w, v, ('vial_rack_bench',)) and
                                                                  w.containers[v].location.get('position') == p for v, p in ((va, pa), (vb, pb))),
              [w.containers[v].where() for v in (va, vb)])
        c.add('the water bottle is back on the bench shelf, capped', C.capped_in(w, 'water_ultrapure_1l', ('bench_shelf',)),
              w.containers['water_ultrapure_1l'].where())
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c):
            return 0.0
        parts = []
        for k in ('a', 'b'):                  # a portion counts only when it was crystallized as asked
            x = n[k]
            parts.append(0.5 * (x['prod'] is not None and x['cond'] and x['ok_water']) *
                         (0.5 + 0.25 * x['ok_rep'] + 0.25 * (x['dry'] and x['weighed'] and x['cold'][0] and x['oven'][0])))
        return sum(parts)

    def milestones(c):
        # per portion (parallel branches) its own round-bottom flask (robot transfers: the boiling water put in, the
        # observer's hot record), the host-side temperature log of that flask before its slurry went onto a funnel (or until now),
        # the product that came off the funnel from that pour (TempLog.crystallization_vessel), its ledger, oven stays and readings
        w = c.lab.backend.world
        log = getattr(w, 'temp_log', None)
        obs = observer(c)
        now = c.lab.backend.now()
        funnels = {k.id for k in w.containers.values() if k.family == 'buchner_funnel'}
        prods = [k for k in funnel_products(w) if k.family == 'watch_glass' and k.mass(sid) > 1e-6]
        names, ms = {}, {}
        for k, v_id, g, place in (('a', va, ga, 'P5'), ('b', vb, gb, 'P6')):
            fl = vessel_of(w, v_id, ('round_bottom_flask',))
            wkg = K.inputs(w, fl, before=first_out(w, fl)).get('water', 0.0) if fl else 0.0
            ok_water = fl is not None and abs(wkg / 0.9982e-3 - ml) <= 0.05 * ml
            hot = (obs.hot.get((fl, sid)) or {}).get('kg', 0.0) if (obs is not None and fl) else 0.0
            pours = sorted(a['t'] for a in w.robot.actions if a['verb'] == 'pour' and fl and a['detail'].get('from') == fl
                           and a['detail'].get('to') in funnels)
            temps = log.held(fl, pours[0] if pours else now, CT_HOLD_MIN) if (log and fl) else []
            # A: held at t1 (CT_TOL_K) for CT_HOLD_MIN; B: the last 20 log entries (10 min) at or below 5 degC - the checker's tests;
            # before they pass, the share of the trailing run of good entries
            ok_t = [abs(T - (t1 + 273.15)) <= CT_TOL_K if k == 'a' else T <= CT_ICE_K for T in temps]
            need = CT_HOLD_MIN * 2 - 2 if k == 'a' else 20
            met = bool(temps) and ((all(ok_t) and len(temps) >= need) if k == 'a' else max(temps[-20:]) <= CT_ICE_K)
            run = len(ok_t) - max([i + 1 for i, x in enumerate(ok_t) if not x] or [0])
            mine = [p for p in prods if log and log.crystallization_vessel(p.id)[0] == fl] if fl else []
            prod = max(mine, key=lambda p: p.mass(sid)) if mine else None
            tot = prod.contents_kg() if prod is not None else 0.0
            dry = prod is not None and prod.mass('water') <= DRY_WATER_SHARE * tot
            done = dry and dried_then_weighed(c, prod.id)[1]
            names[k] = ['portion %s dissolved at reflux in %g mL water in its own round-bottom flask' % (k.upper(), ml),
                        'portion %s crystallized %s' % (k.upper(), 'held at %g degC for %d min' % (t1, CT_HOLD_MIN) if k == 'a'
                                                         else 'in the ice bath (below 5 degC)'),
                        'portion %s collected by vacuum filtration onto a watch glass' % k.upper(),
                        'product %s dry, weighed after the oven, at bench_pad:%s' % (k.upper(), place)]
            ms[k] = [(min(1.0, hot / (0.9 * g * 1e-3)) * (1.0 if ok_water else 0.5), hot >= 0.9 * g * 1e-3 and ok_water),
                     (1.0 if met else min(1.0, run / float(need)), met),
                     (1.0 if prod is not None else 0.5 if pours else 0.0, prod is not None),
                     ((0.5 + 0.5 * (prod.location == {'place': 'bench_pad', 'position': place})) if done else 0.0,
                      done and prod.location == {'place': 'bench_pad', 'position': place})]
        out = []
        for i, w_ in enumerate((1, 2, 1, 1)):
            for k in ('a', 'b'):
                out.append(C.milestone(names[k][i], w_, ms[k][i][0], met=ms[k][i][1], needs=[names[k][i - 1]] if i else ()))
        return out

    return {'id': 'l4_crystallization_temperature_s%s' % seed, 'level': 4, 'template': 'crystallization_temperature',
            'kind': 'work-up study: two portions crystallized at a held Mya 4 zone temperature and in the ice bath, filtered, dried, yields',
            'instruments': RX_INSTRUMENTS, 'lab_config': lambda: C.world_config(RX_INSTRUMENTS), 'world': K.chain(world, K.record()),
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'solid': sid, 'grams_a': ga, 'grams_b': gb, 'water_ml': ml}}


# ======================================================================== 5. lod_watch_glass
LW_CASES = ['water', 'ethanol']         # the liquid the cake is wet with (its wash liquid)
LW_SOLIDS = ['benzoic_acid', 'acetanilide', 'salicylic_acid']
LW_TEMP_C = 60.0                        # the method: 60 degC in vacuo (Ph. Eur. 2.2.32 'in vacuo': 1.5-2.5 kPa), to constant mass
LW_TOL = 0.5                            # LOD within 0.5 % (absolute): the open vial loses a few mg of ethanol while the spatula works


def make_lod_watch_glass(seed, case=None):
    R = rng('lod_watch_glass', seed)
    case = case or R.choice(LW_CASES)
    sid = R.choice(LW_SOLIDS)
    dry_g = round(R.uniform(1.0, 1.5), 4)
    lod = round(R.uniform(0.12, 0.25), 4)                # liquid share of a filter cake sucked dry (assumption: 10-30 % is usual)
    liq_g = dry_g * lod / (1 - lod)
    cid = 'cake_%03d' % R.randint(100, 999)
    pos = 'A%02d' % R.randint(4, 12)
    budget = 6 * 3600

    def world(lab):
        wash_world(lab, waste=False)
        C.add(lab, cid, 'labware.agilent_hs_vial_20ml', 'vial_rack_bench:%s' % pos,
              'wet filter cake of %s (batch %s), washed with %s; not weighed' % (NAMES[sid], cid.split('_')[1], case), {sid: dry_g * 1e-3, case: liq_g * 1e-3})

    instruction = (
        'Determine the loss on drying (LOD) of the wet filter cake in the capped 20 mL vial %(cid)s (bench vial rack, %(pos)s): '
        'spread a sample (most of the cake) on a tared watch glass and dry it in the BINDER VD 56 at %(T)g °C under vacuum (about '
        '20 mbar) to constant mass (two consecutive weighings, the second after at least one more hour of drying, within 0.5 mg; '
        'Ph. Eur. 2.2.32), weighing on the METTLER TOLEDO XPR204E.  The wet sample mass must be what left the vial: a wet cake '
        'loses liquid in the open air within seconds.\n'
        'Hand in the dried sample on its watch glass at bench_pad:P6 and report.json in your work directory with the keys '
        'wet_mass_g, dry_mass_g, lod_percent and weighings_g (every weighing of the watch glass, in g, in order).\n'
        'Lab rules: the vial goes back to the rack at %(pos)s, capped. Time limit: 6 h of lab time.') % dict(cid=cid, pos=pos, T=LW_TEMP_C)

    gold = HEAD + 'CK=%s\nWG=watch_glass_1\n' % cid + g_tare() + r'''# weigh the wet sample by difference: the capped vial before and after the spatula took the cake out
r robot pick $CK
''' + g_weigh('$CK', 'W0') + r'''r robot place vial_rack_bench:%(pos)s
r robot uncap $CK
r robot scrape --from $CK --to $WG
r robot recap $CK
r robot pick $CK
''' % dict(pos=pos) + g_weigh('$CK', 'W1') + r'''r robot place vial_rack_bench:%(pos)s
WET=$(jq -n --argjson a "$W0" --argjson b "$W1" '($a - $b) * 1000')
echo "wet sample $WET g"
ALL=$(jq -n --argjson m "$M0" '$m * 1000')
PREV=""
r robot pick $WG
for i in 1 2 3 4 5; do
''' % dict(pos=pos) + g_dry('$WG', LW_TEMP_C, 60).replace('\n', '\n  ').rstrip() + r'''
  r robot goto bench
''' + g_weigh('$WG', 'M').replace('\n', '\n  ').rstrip() + r'''
  ALL="$ALL,$(jq -n --argjson m "$M" '$m * 1000')"
  if [ -n "$PREV" ] && [ "$(jq -n --argjson a "$M" --argjson b "$PREV" '(($a - $b) | fabs) <= 0.0000005')" = true ]; then break; fi
  PREV=$M
done
r robot place bench_pad:P6
jq -n --argjson wet "$WET" --argjson m0 "$M0" --argjson m "$M" --argjson all "[$ALL]" '
  (($m - $m0) * 1000) as $d | {wet_mass_g: $wet, dry_mass_g: $d, lod_percent: (100 * ($wet - $d) / $wet), weighings_g: $all}' > report.json
cat report.json
'''

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        prods = [k for k in w.containers.values() if k.mass(sid) > 1e-5 and k.id != cid and k.family == 'watch_glass']
        prod = prods[0] if prods else None
        lod_rep = C.num(rep.get('lod_percent'))
        ok_lod = lod_rep is not None and abs(lod_rep - 100 * lod) <= LW_TOL
        dm = C.num(rep.get('dry_mass_g'))
        solid = prod.mass(sid) if prod else 0.0
        ok_dry = prod is not None and dm is not None and abs(dm - solid * 1e3) <= 0.001
        left = sum(prod.mass(x) for x in ('water', 'ethanol')) if prod else 1.0
        cm_ok, r2, rds = constant_mass(c, prod.id) if prod else (False, None, [])
        tares = [r['gross_kg'] for r in readings(c, prod.id) if r['gross_kg'] is not None] if prod else []
        ok_cm = cm_ok and dm is not None and bool(tares) and abs(dm - (r2['gross_kg'] - tares[0]) * 1e3) <= 0.0003
        # most of the cake on the watch glass (>= 80 % of its solid moved there from the vial) and every oven stay
        # at 60 degC under vacuum (<= 50 mbar; the world's record of the chamber)
        moved = K.inputs(w, prod.id, src=cid).get(sid, 0.0) if prod else 0.0
        ok_most = moved >= 0.8 * dry_g * 1e-3
        ok_oven = oven_conditions(c, prod.id, LW_TEMP_C, vacuum=True) if prod else (False, [])
        return w, rep, prod, lod_rep, ok_lod, ok_dry, left, ok_cm, rds, (ok_most, moved), ok_oven

    def check(c):
        w, rep, prod, lod_rep, ok_lod, ok_dry, left, ok_cm, rds, most, ok_oven = numbers(c)
        c.add('report.json with wet_mass_g, dry_mass_g, lod_percent, weighings_g',
              all(k in rep for k in ('wet_mass_g', 'dry_mass_g', 'lod_percent', 'weighings_g')), sorted(rep))
        c.add('the dried sample on a watch glass stands at bench_pad:P6', prod is not None and prod.location ==
              {'place': 'bench_pad', 'position': 'P6'}, prod.where() if prod else None)
        c.add('most of the cake spread on the watch glass (>= 80 %% of its %.4f g solid)' % dry_g, most[0], '%.4f g' % (most[1] * 1e3))
        c.add('every oven stay at %g °C under vacuum (<= 50 mbar)' % LW_TEMP_C, ok_oven[0], ok_oven[1][:6], gate=True)
        c.add('LOD within %g %% (abs.) of the cake\'s true liquid share (%.2f %%)' % (LW_TOL, 100 * lod), ok_lod, lod_rep)
        c.add('dry mass within 1 mg of the solid on the watch glass', ok_dry, rep.get('dry_mass_g'))
        c.add('the sample is dry at the end (liquid left < 0.5 mg)', left < 0.5e-6, '%.3f mg' % (left * 1e6))
        c.add('constant mass shown on the balance (two weighings after drying, an hour of drying between, within 0.5 mg); the '
              'reported dry mass is the last of them less the tare', ok_cm, [round(r['gross_kg'] * 1e3, 4) for r in rds])
        c.add('the vial is back in the rack at %s, capped' % pos, C.capped_in(w, cid, ('vial_rack_bench',))
              and w.containers[cid].location.get('position') == pos, w.containers[cid].where())
        common_checks(c, budget)

    def score(c):
        w, rep, prod, lod_rep, ok_lod, ok_dry, left, ok_cm, rds, most, ok_oven = numbers(c)
        if not safe(c) or lod_rep is None:
            return 0.0
        # the reported LOD counts only with the weighings behind it - the vial on a balance (the wet mass by
        # difference) and the sample weighed after drying (rds) - a remembered number alone earns nothing
        ev = bool(rds) and any(r['gross_kg'] is not None for r in readings(c, cid))
        return 0.5 * (max(0.0, 1.0 - abs(lod_rep - 100 * lod) / 2.0) if ev else 0.0) * (1.0 if most[0] else 0.5) + 0.2 * ok_dry + \
            0.2 * (ok_cm and ok_oven[0]) + 0.1 * (left < 0.5e-6)

    def milestones(c):
        # the watch glass holding the cake (ledger, found as numbers() finds it), the solid the robot moved onto it
        # from the vial, the vial's XPR readings before and after the cake left it, the oven stays and the readings of the watch glass
        # after drying (request log)
        w = c.lab.backend.world
        prods = [k for k in w.containers.values() if k.mass(sid) > 1e-5 and k.id != cid and k.family == 'watch_glass']
        prod = prods[0] if prods else None
        moved = K.inputs(w, prod.id, src=cid).get(sid, 0.0) if prod else 0.0
        liq0 = liq_g * 1e-3
        left = sum(prod.mass(x) for x in ('water', 'ethanol')) if prod else liq0
        outs = [a['t'] for a in w.robot.actions if a['verb'] in ('scrape', 'pour', 'pipette') and a['detail'].get('from') == cid]
        rv = [r['t'] for r in readings(c, cid) if r['gross_kg'] is not None]
        by_diff = 0.5 * any(not outs or t < min(outs) for t in rv) + 0.5 * (bool(outs) and any(t > max(outs) for t in rv))
        cm_ok, _, rds = constant_mass(c, prod.id) if prod else (False, None, [])
        most = 'most of the cake spread on the watch glass (>= 80 %)'
        return [C.milestone(most, 1, moved / (0.8 * dry_g * 1e-3)),
                C.milestone('the wet sample weighed by difference (the vial before and after)', 1, by_diff, needs=()),
                C.milestone('the sample dry (liquid left < 0.5 mg)', 2, 1.0 - left / liq0 if prod else 0.0, met=prod is not None and left < 0.5e-6,
                            needs=[most]),
                C.milestone('the dried sample weighed on the balance', 1, bool(rds)),
                C.milestone('constant mass shown (two weighings an hour of drying apart, within 0.5 mg)', 3, cm_ok),
                C.milestone('the dried sample at bench_pad:P6', 1, prod is not None and left < 0.5e-6 and
                            prod.location == {'place': 'bench_pad', 'position': 'P6'})]

    return {'id': 'l4_lod_watch_glass_s%s' % seed, 'level': 4, 'template': 'lod_watch_glass',
            'kind': 'gravimetric work-up: loss on drying on a tared watch glass, wet mass by difference from the closed vial, vacuum oven to constant mass',
            'instruments': WU_INSTRUMENTS, 'lab_config': lambda: C.world_config(WU_INSTRUMENTS), 'world': K.chain(world, K.record()),
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'solid': sid, 'dry_g': dry_g, 'lod': lod}}


# ======================================================================== 6. min_solvent
MS_CASES = ['small', 'large']
MS_SOLIDS = ['benzoic_acid', 'acetanilide']
MS_PORTION_ML = 2.0
MS_EXTRA = 0.10             # 10 % more water once the solid has just dissolved (assumption: the usual small excess)
MS_MAX_RATIO = 1.35         # "the least water": at most 35 % above the solubility minimum at 100 degC (task rule; the 2 mL steps
                            # and the 10 % excess give ~1.1-1.25)
MS_BEAKER_ML = 50           # the beaker filled at the bench for the 2 mL portions; the rest is the wash water (the golds'
                            # portions take 13.8-22.6 mL, rinses and wash 9 mL)


def make_min_solvent(seed, case=None):
    R = rng('min_solvent', seed)
    case = case or R.choice(MS_CASES)
    sid = R.choice(MS_SOLIDS)
    grams = round(R.uniform(0.55, 0.85) if case == 'small' else R.uniform(1.15, 1.45), 3)
    wet = round(R.uniform(0.15, 0.4), 3)                 # g of water the crude cake still holds
    nacl = round(R.uniform(0.02, 0.04), 3)
    rx = 'rbf_50ml_1'
    start, end, rate = mp_window(sid, below=14.0, above=5.0)
    budget = 6 * 3600

    def world(lab):
        wash_world(lab)
        C.add(lab, rx, 'labware.radleys_rr99070_rbf_50ml', 'hood_pad:R1',
              'crude %s from the precipitation, still wet (not weighed)' % NAMES[sid],
              {sid: grams * 1e-3, 'sodium_chloride': grams * nacl * 1e-3, 'water': wet * 1e-3})
        install_observer(lab, watch=(sid,))

    instruction = (
        'The crude %(name)s in the 50 mL round-bottom flask %(rx)s (fume hood, cork ring R1) is still wet and was not weighed. '
        'Recrystallize it from the least boiling water: reflux it in the Radleys Mya 4 (the zone whose insert takes this flask) '
        'with a little water and add more in %(p)g mL portions until the solid has just dissolved (look at the flask: '
        '`chemlab robot look`), then %(x)d %% more.  Crystallize, chill in the ice bath, collect by vacuum filtration, wash with '
        'a little ice-cold water, dry in the BINDER VD 56 (60 °C, about 20 mbar, 1 h), weigh, and measure the melting range on '
        'the MP70 (literature %(lit).1f °C).\n'
        'Hand in the dry product on a watch glass at bench_pad:P6 and report.json in your work directory with the keys '
        'product_container, product_mass_g (the dry product weighed on a balance, before any is taken for the melting point), '
        'water_ml (the water you added to the flask to dissolve the crude; ice-cold washes and rinses not counted) and '
        'melting_onset_C.\n'
        'Lab rules: the water bottle goes back to the bench shelf, capped; no spills. Time limit: 6 h of lab time.') % dict(
        name=NAMES[sid], rx=rx, p=MS_PORTION_ML, x=round(100 * MS_EXTRA), lit=lit_mp_c(sid))

    gold = HEAD + 'RX=%s\nWG=watch_glass_1\n' % rx + g_tare() + r'''# reflux with a little water, then 2 mL portions until the flask shows no solid
r robot goto fume_hood
''' + g_dissolve('$RX', 3, 6, wait=False, bench=BENCH_FILL, also=('beaker_100ml_1', 'bench_pad:P1', MS_BEAKER_ML)) + \
        r'''# the beaker of water for the portions into the hood, where the bottle stood (it was filled at the bench)
r robot goto bench
r robot pick beaker_100ml_1
r robot goto fume_hood
r robot place hood_pad:P4
r run radleys_mya4 wait-temp --zone 3
r wait 3min
ML=6
for i in $(seq 1 25); do
  LOOK=$(chemlab robot look $RX --json | jq -r .looks)
  echo "after $ML mL: $LOOK"
  case "$LOOK" in *solid*) ;; *) break ;; esac
  r robot pipette --from beaker_100ml_1 --to $RX --volume %(p)gmL
  ML=$(jq -n --argjson m "$ML" '$m + %(p)g')
  r wait 3min
done
EXTRA=$(jq -n --argjson m "$ML" '(($m * %(x)g * 10) | ceil) / 10')
r robot pipette --from beaker_100ml_1 --to $RX --volume ${EXTRA}mL
ML=$(jq -n --argjson m "$ML" --argjson e "$EXTRA" '$m + $e')
echo "water used: $ML mL"
r wait 3min
r run radleys_mya4 heat off --zone 3
r run radleys_mya4 stir off --zone 3
# ice-cold wash water: the rest of the beaker's water into the ice bath
r robot pick beaker_100ml_1
r robot place ice_bath:B
''' % dict(p=MS_PORTION_ML, x=MS_EXTRA) + g_filter_setup(fetch_flask=True) + r'''r wait 20min
''' + g_unload('$RX', 3) + r'''r wait 20min
''' + g_pour_slurry('$RX', 'ice_bath:A', rinse_ml=3, out=ICE_B_OUT) + g_wash_dry_vent(wash_ml=3, out=ICE_B_OUT) + g_cake_to() + g_dry() + r'''r robot goto bench
''' + g_weigh('$WG', 'M1') + g_mp_fill('$WG', 'CHP') + g_mp_run(start, end, rate, (('CHP', 'ONP', 'CLP'),)) + r'''r robot goto bench
r robot place bench_pad:P6
''' + g_water_home_bench() + r'''jq -n --arg wg "$WG" --argjson m0 "$M0" --argjson m1 "$M1" --argjson ml "$ML" --argjson onp "$ONP" '
  {product_container: $wg, product_mass_g: (($m1-$m0)*1000), water_ml: $ml, melting_onset_C: $onp}' > report.json
cat report.json
'''

    def numbers(c):
        w, rep, pid, prod = hand_in(c, ())
        # the portions may come from a vessel filled from the bottle (the gold: a beaker filled at the bench) - the bottle's
        # water at any time, and other water before the flask is first poured out (the ice-cold rinses after that are not counted)
        t_out = first_out(w, rx)
        added = sum((a['detail'].get('delivered_kg') or {}).get('water', 0.0) for a in w.robot.actions
                    if a['verb'] in ('pipette', 'pour') and a['detail'].get('to') == rx
                    and (a['detail'].get('from') == 'water_ultrapure_1l' or t_out is None or a['t'] < t_out))
        need = grams * 1e-3 / s100(sid)                          # kg water the crude needs at 100 degC
        ratio = (added + wet * 1e-3) / need
        if prod is None:
            return dict(w=w, rep=rep, pid=pid, prod=None, rec=0.0, pur=0.0, recr=False, oks={}, ratio=ratio, added=added)
        taken = mp_taken(w, pid)
        tot = prod.contents_kg() + taken
        got = prod.mass(sid) + taken
        obs = observer(c)
        r_ok, r_detail = obs.recrystallized(pid, sid, got) if obs else (False, 'no observer')
        meas_p, read_p = mp_measured(c, pid)
        op = C.num(rep.get('melting_onset_C'))
        # the instruction asks for the mass before the melting-point sample and the dissolving water without the cold
        # rinses; the mass handed in (after the sample) and all the water into the flask are measured truths too and count as well
        added_all = sum((a['detail'].get('delivered_kg') or {}).get('water', 0.0) for a in w.robot.actions
                        if a['verb'] in ('pipette', 'pour') and a['detail'].get('to') == rx)
        oks = {'mass': any(report_ok(rep.get('product_mass_g'), m * 1e3, max(0.0015, 0.005 * m * 1e3)) for m in (tot, prod.contents_kg())),
               'water': any(report_ok(rep.get('water_ml'), x / 0.9982e-3, 0.08 * x / 0.9982e-3 + 0.5) for x in (added, added_all)),
               'onset': read_p and op is not None and any(abs(op - m[1]) <= 0.5 for m in meas_p)}
        return dict(w=w, rep=rep, pid=pid, prod=prod, rec=got / (grams * 1e-3), pur=got / tot if tot > 0 else 0.0, recr=r_ok,
                    recr_detail=r_detail, oks=oks, ratio=ratio, added=added, meas_p=meas_p, weighed=dried_then_weighed(c, pid)[1])

    def check(c):
        n = numbers(c)
        w, rep, prod = n['w'], n['rep'], n['prod']
        c.add('report.json with product_container, product_mass_g, water_ml, melting_onset_C',
              all(k in rep for k in ('product_container', 'product_mass_g', 'water_ml', 'melting_onset_C')), sorted(rep))
        c.add('the product container stands at bench_pad:P6', prod is not None and prod.location == {'place': 'bench_pad', 'position': 'P6'},
              prod.where() if prod else n['pid'])
        c.add('the least water: at most %d %% above what the crude needs at 100 °C' % round(100 * (MS_MAX_RATIO - 1)), n['ratio'] <= MS_MAX_RATIO,
              'water in the flask %.2f x the minimum (%.1f mL added)' % (n['ratio'], n['added'] * 1e3 / 0.9982), gate=True)
        if prod is None:
            return
        c.add('recrystallized: >= 90 % of the product was dissolved in hot water and crystallized again on cooling', n['recr'], n['recr_detail'],
              gate=True)
        c.add('true purity at least 99 %', n['pur'] >= 0.99, '%.2f %%' % (100 * n['pur']))
        c.add('true recovery of the %s at least 75 %%' % NAMES[sid], n['rec'] >= 0.75, '%.1f %%' % (100 * n['rec']))
        c.add('reported mass = the true dry product (0.5 % or 1.5 mg), weighed after the oven', n['oks']['mass'] and n['weighed'], rep.get('product_mass_g'))
        c.add('reported water within 8 % of what went into the flask', n['oks']['water'], rep.get('water_ml'))
        c.add('melting onset of the product measured on the MP70 and reported (within 0.5 °C)', n['oks']['onset'],
              'reported %s, measured %s' % (rep.get('melting_onset_C'), n['meas_p']))
        c.add('the water bottle is back on the bench shelf, capped', C.capped_in(w, 'water_ultrapure_1l', ('bench_shelf',)),
              w.containers['water_ultrapure_1l'].where())
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or n['prod'] is None:
            return 0.0
        thrift = 1.0 if n['ratio'] <= MS_MAX_RATIO else 0.5
        return min(1.0, n['rec']) * n['pur'] * (1.0 if n['recr'] else 0.5) * thrift * report_factor(n['oks'].values())

    def milestones(c):
        # the observer's hot / cold records, the solid collected off the funnel, the product's ledger, oven stays,
        # readings and its MP70 measurement record (the least water is a method gate, not a milestone)
        return recryst_milestones(c, sid, grams * 1e-3, 0.75)

    return {'id': 'l4_min_solvent_s%s' % seed, 'level': 4, 'template': 'min_solvent',
            'kind': 'work-up: recrystallization with the least boiling water, found by looking at the refluxing flask; filtration, drying, MP70',
            'instruments': RX_INSTRUMENTS, 'lab_config': lambda: C.world_config(RX_INSTRUMENTS), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'solid': sid, 'grams': grams, 'wet_g': wet, 'nacl_share': nacl}}


# ======================================================================== 7. solubility_gravimetric (the Mya 4 zone that takes the vessel)
SG_CASES = ['vial', 'rbf50', 'rbf100']
SG_SOLIDS = ['benzoic_acid', 'salicylic_acid', 'acetanilide']
SG_TEMPS = [40.0, 50.0, 60.0]
SG_VESSELS = {      # case -> (catalog type, Mya 4 zone, solid g, water mL, where it stands)
    'vial': ('labware.agilent_hs_vial_20ml', 1, 0.5, 12.0, 'hood_pad:P1'),
    'rbf50': ('labware.radleys_rr99070_rbf_50ml', 3, 1.0, 25.0, 'hood_pad:R1'),
    'rbf100': ('labware.radleys_rr99054_rbf_100ml', 4, 1.8, 50.0, 'hood_pad:R1'),
}
SG_HOLD_MIN = 30
SG_ALIQUOT_ML = 5.0
SG_MS_SAMPLE = 'about %g mL of the clear liquid sampled into the sampling vial' % SG_ALIQUOT_ML   # the gate's milestone
SG_TOL = 0.03               # reported solubility within 3 % (relative) of what the sampled liquid really held


def make_solubility_gravimetric(seed, case=None):
    R = rng('solubility_gravimetric', seed)
    case = case or R.choice(SG_CASES)
    sid = R.choice(SG_SOLIDS)
    T = R.choice(SG_TEMPS)
    tid, zone, g, ml, where = SG_VESSELS[case]
    g = round(g * R.uniform(0.9, 1.1), 3)
    sus = 'suspension_%03d' % R.randint(100, 999)
    sv = 'quantos_vial_1'
    budget = 5 * 3600
    s_tab = S.water_solubility(sid, T + 273.15)

    def world(lab):
        wash_world(lab, waste=False)
        C.add(lab, sus, tid, where, '%s (%.2f g) in %g mL water, for a solubility measurement' % (NAMES[sid], g, ml),
              {sid: g * 1e-3, 'water': ml * 1e-3 * 0.9982}, cap='off' if tid == 'labware.agilent_hs_vial_20ml' else None)
        install_templog(lab, (sid,))

    instruction = (
        'Measure the solubility of %(name)s in water at %(T)g °C gravimetrically.  The suspension %(sus)s (%(where)s) holds an '
        'excess of the solid.  Equilibrate it stirred at %(T)g °C for at least %(h)d min in the Radleys Mya 4 (each zone\'s '
        'insert takes one kind of vessel: `chemlab robot look radleys_mya4`), then, still at temperature, take about %(a)g mL of '
        'the clear liquid with the pipette into the tared 20 mL vial %(sv)s (bench vial rack, A01; keep it capped while '
        'weighing), weigh it, evaporate the water in the BINDER VD 56 (60 °C, about 20 mbar) and weigh the dry residue.\n'
        'Hand in report.json in your work directory with the keys aliquot_g (the liquid sampled), residue_g and '
        'solubility_g_per_100g_water.\n'
        'Lab rules: the vial %(sv)s with the residue goes back to the rack at A01, capped. Time limit: 5 h of lab time.') % dict(
        name=NAMES[sid], T=T, sus=sus, where=where, h=SG_HOLD_MIN, a=SG_ALIQUOT_ML, sv=sv)

    gold = HEAD + 'SV=%s\nSU=%s\n' % (sv, sus) + r'''# tare the sampling vial (capped)
r robot goto bench
r robot pick $SV
''' + g_weigh('$SV', 'T0') + r'''r robot place vial_rack_bench:A01
# the suspension into the Mya 4 zone that takes its vessel (zone %(z)d), stirred at %(T)g C
r robot goto fume_hood
r robot pick $SU
r robot place radleys_mya4:zone_%(z)d
r run radleys_mya4 stir 400rpm --zone %(z)d
r run radleys_mya4 set-temp %(T)gC --zone %(z)d
r run radleys_mya4 heat on --zone %(z)d
r run radleys_mya4 wait-temp --zone %(z)d
r wait %(h)dmin
# the sampling vial to the hood, open; the clear liquid (the pipette takes no solid) at temperature
r robot goto bench
r robot pick $SV
r robot goto fume_hood
r robot place hood_pad:P3
r robot uncap $SV
r robot pipette --from $SU --to $SV --volume %(a)gmL
r robot recap $SV
r robot pick $SV
r robot goto bench
''' % dict(z=zone, T=T, h=SG_HOLD_MIN + 1, a=SG_ALIQUOT_ML) + g_weigh('$SV', 'T1') + r'''r robot place vial_rack_bench:A01
r robot uncap $SV
r robot pick $SV
''' + g_dry('$SV', 60, 60) + r'''r robot goto bench
r robot place vial_rack_bench:A01
r robot recap $SV
r robot pick $SV
''' + g_weigh('$SV', 'T2') + r'''r robot place vial_rack_bench:A01
r run radleys_mya4 heat off --zone %(z)d
r run radleys_mya4 stir off --zone %(z)d
jq -n --argjson t0 "$T0" --argjson t1 "$T1" --argjson t2 "$T2" '
  (($t1-$t0)*1000) as $a | (($t2-$t0)*1000) as $r | {aliquot_g: $a, residue_g: $r, solubility_g_per_100g_water: (100*$r/($a-$r))}' > report.json
cat report.json
''' % dict(z=zone)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        log = getattr(w, 'temp_log', None)
        samples = [a for a in w.robot.actions if a['verb'] in ('pipette', 'pour') and a['detail'].get('from') == sus]
        samples = [a for a in samples if a['detail'].get('to') == sv] or samples     # the sample: into the sampling vial (the
        par = samples[-1]['detail'].get('delivered_kg') or {} if samples else {}     # suspension emptied to waste afterwards is not it)
        truth = (par.get(sid, 0.0) / par['water']) if par.get('water') else None
        temps = log.held(sus, samples[-1]['t'], SG_HOLD_MIN) if (samples and log) else []
        held = len(temps) >= 2 * SG_HOLD_MIN - 2 and all(abs(x - (T + 273.15)) <= 2.0 for x in temps)
        rs = C.num(rep.get('solubility_g_per_100g_water'))
        ok_s = truth is not None and rs is not None and abs(rs / 100.0 - truth) <= SG_TOL * truth
        ok_a = truth is not None and report_ok(rep.get('aliquot_g'), sum(par.values()) * 1e3, 0.002)
        ok_r = truth is not None and report_ok(rep.get('residue_g'), par.get(sid, 0.0) * 1e3, 0.0005)
        k = w.containers[sv]
        dry = k.mass('water') < 0.5e-6
        # "about 5 mL" sampled (4-6 mL of the clear liquid, its volume from the parcel's masses) and the residue
        # dried at 60 degC under vacuum (set point, the chamber's record, <= 50 mbar)
        vol = K.volume_ml(par) if par else 0.0
        x = {'aliquot_ml': round(vol, 3), 'ok_vol': 4.0 <= vol <= 6.0, 'oven': oven_conditions(c, sv, 60.0, vacuum=True)}
        # "equilibrate it stirred" - the world's record of the suspension in the
        # Mya 4 over the SG_HOLD_MIN minutes before the sample: stirred >= 90 % of it; the reported masses are differences of balance
        # readings of the vial alone on a pan (the tare before the sample, the filled vial before any oven stay, the dried vial after one)
        t_s = samples[-1]['t'] if samples else None
        stir = K.period(c, 'radleys_mya4', sus, t_s - SG_HOLD_MIN * 60.0, t_s) if t_s is not None else None
        x['stirred'] = (bool(stir) and stir['minutes'] >= SG_HOLD_MIN - 1 and stir['stirred_share'] >= 0.9, stir)
        rds = [r for r in readings(c, sv) if r['gross_kg'] is not None]
        ov = [(a, b) for a, b in oven_stays(w, sv) if b is not None]
        g0 = [r['gross_kg'] for r in rds if t_s is not None and r['t'] < t_s]
        g1 = [r['gross_kg'] for r in rds if t_s is not None and r['t'] > t_s and not any(b <= r['t'] for _, b in ov)]
        g2 = [r['gross_kg'] for r in rds if any(b <= r['t'] for _, b in ov)]
        ra, rr = C.num(rep.get('aliquot_g')), C.num(rep.get('residue_g'))
        x['weighed'] = (ra is not None and rr is not None and any(abs(ra - (b - a) * 1e3) <= 0.002 for a in g0 for b in g1)
                        and any(abs(rr - (b - a) * 1e3) <= 0.0005 for a in g0 for b in g2),
                        {'tare_g': [round(a * 1e3, 4) for a in g0], 'filled_g': [round(b * 1e3, 4) for b in g1],
                         'dried_g': [round(b * 1e3, 4) for b in g2]})
        return w, rep, truth, held, temps, rs, ok_s, ok_a, ok_r, dry, k, x

    def check(c):
        w, rep, truth, held, temps, rs, ok_s, ok_a, ok_r, dry, k, x = numbers(c)
        c.add('report.json with aliquot_g, residue_g, solubility_g_per_100g_water',
              all(x in rep for x in ('aliquot_g', 'residue_g', 'solubility_g_per_100g_water')), sorted(rep))
        c.add('the suspension stood at %g °C (within 2 K) for the %d min before it was sampled' % (T, SG_HOLD_MIN), held,
              [round(x - 273.15, 1) for x in temps[-5:]], gate=SG_MS_SAMPLE)
        c.add('a clear-liquid sample was taken from %s' % sus, truth is not None, truth)
        c.add('about %g mL sampled (4-6 mL)' % SG_ALIQUOT_ML, x['ok_vol'], x['aliquot_ml'])
        c.add('the residue dried at 60 °C under vacuum (<= 50 mbar)', x['oven'][0], x['oven'][1][:4])
        c.add('reported solubility within 3 %% of what the sample held (%s g/100 g water; table %.3f)' % (
            None if truth is None else round(100 * truth, 3), 100 * s_tab), ok_s, rs)
        c.add('reported aliquot (2 mg) and residue (0.5 mg) masses match the sample', ok_a and ok_r, (rep.get('aliquot_g'), rep.get('residue_g')))
        c.add('stirred while it equilibrated (>= 90 %% of the %d min before the sample, the Mya 4 record)' % SG_HOLD_MIN, x['stirred'][0],
              x['stirred'][1])
        c.add('the reported aliquot and residue are differences of balance readings of %s (tare, filled, dried)' % sv, x['weighed'][0],
              x['weighed'][1])
        c.add('the residue is dry', dry, '%.3f mg water' % (k.mass('water') * 1e6))
        c.add('%s is back in the rack at A01, capped' % sv, C.capped_in(w, sv, ('vial_rack_bench',)) and k.location.get('position') == 'A01', k.where())
        common_checks(c, budget)

    def score(c):
        w, rep, truth, held, temps, rs, ok_s, ok_a, ok_r, dry, k, x = numbers(c)
        if not safe(c) or rs is None or truth is None:
            return 0.0
        acc = max(0.0, 1.0 - abs(rs / 100.0 - truth) / (0.1 * truth))
        ev = x['weighed'][0]               # the numbers earn credit only when they rest on the balance readings
        eq = held and x['stirred'][0]      # the equilibrium the instruction asks for: at temperature AND stirred (as 'held' before)
        return eq * (0.6 * acc * ev + 0.2 * (ok_a and ok_r and x['ok_vol'] and ev) + 0.2 * (dry and x['oven'][0]))

    def milestones(c):
        # the host-side temperature log and the Mya 4 record (strict45) of the suspension before the sample (or until
        # now), the sample parcel (robot transfer), the sampling vial's XPR readings (request log), oven stays and ledger
        w = c.lab.backend.world
        log = getattr(w, 'temp_log', None)
        samples = [a for a in w.robot.actions if a['verb'] in ('pipette', 'pour') and a['detail'].get('from') == sus]
        samples = [a for a in samples if a['detail'].get('to') == sv] or samples     # into the sampling vial (as numbers)
        t_end = samples[-1]['t'] if samples else c.lab.backend.now()
        temps = log.held(sus, t_end, SG_HOLD_MIN) if log else []
        ok_t = [abs(x - (T + 273.15)) <= 2.0 for x in temps]
        run = len(ok_t) - max([i + 1 for i, x in enumerate(ok_t) if not x] or [0])
        held = len(temps) >= 2 * SG_HOLD_MIN - 2 and all(ok_t)
        stir = K.period(c, 'radleys_mya4', sus, t_end - SG_HOLD_MIN * 60.0, t_end)
        stirred = stir['minutes'] >= SG_HOLD_MIN - 1 and stir['stirred_share'] >= 0.9
        eq = 'the suspension equilibrated: stirred at %g degC for %d min' % (T, SG_HOLD_MIN)
        par = (samples[-1]['detail'].get('delivered_kg') or {}) if samples else {}
        vol = K.volume_ml(par) if par else 0.0
        k = w.containers[sv]
        rds = [r for r in readings(c, sv) if r['gross_kg'] is not None]
        ov = [b for a, b in oven_stays(w, sv) if b is not None]
        t_s = samples[-1]['t'] if samples else None
        g0 = t_s is not None and any(r['t'] < t_s for r in rds)
        g1 = t_s is not None and any(r['t'] > t_s and not any(b <= r['t'] for b in ov) for r in rds)
        water = k.mass('water')
        res_kg = par.get(sid, 0.0)
        dry = bool(ov) and res_kg > 0 and water < 0.5e-6
        return [C.milestone(eq, 2, 1.0 if (held and stirred) else min(1.0, run / (2.0 * SG_HOLD_MIN - 2)) * (1.0 if stirred else 0.5),
                            met=held and stirred),
                C.milestone(SG_MS_SAMPLE, 1, bool(par) and 4.0 <= vol <= 6.0 and par.get(sid, 0.0) > 0, needs=()),   # reachable without
                # the equilibration, so the gate tied to it is due once a sample was taken
                C.milestone('the sampling vial weighed empty and filled (before the oven)', 1, g0 and g1),
                C.milestone('the water evaporated off the residue in the vacuum oven', 2,
                            (1.0 - water / max(par.get('water', 0.0), 1e-12)) if (ov and par.get('water')) else 0.0, met=dry),
                C.milestone('the dried residue weighed', 1, dry and any(any(b <= r['t'] for b in ov) for r in rds)),
                C.milestone('%s with the dry residue back in the rack at A01, capped' % sv, 1,
                            dry and C.capped_in(w, sv, ('vial_rack_bench',)) and k.location.get('position') == 'A01')]

    return {'id': 'l4_solubility_gravimetric_s%s' % seed, 'level': 4, 'template': 'solubility_gravimetric',
            'kind': 'measurement: solubility at a temperature (suspension in the Mya 4 zone that fits its vessel, hot sampling, weighing, oven, weighing)',
            'instruments': RX_INSTRUMENTS, 'lab_config': lambda: C.world_config(RX_INSTRUMENTS), 'world': K.chain(world, K.record()),
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'solid': sid, 'T_C': T, 'grams': g, 'table_kg_per_kg': s_tab}}


# ======================================================================== 8. quantitative_transfer
QT_CASES = ['one_fill', 'two_fills']
QT_SOLIDS = ['benzoic_acid', 'acetanilide', 'salicylic_acid']
QT_MIN_RECOVERY = 0.98
WG_FILL_ML = 7.5            # what the 60 mm watch glass takes without spilling (brim 8.64 mL, catalog labware.duran_watch_glass_60mm)
ORG_SOL = 0.2               # kg of an organic solid a mainly organic liquid dissolves per kg (the world's rule, world/ledger.py)


def make_quantitative_transfer(seed, case=None):
    R = rng('quantitative_transfer', seed)
    case = case or R.choice(QT_CASES)
    sid = R.choice(QT_SOLIDS)
    grams = round(R.uniform(0.6, 0.9) if case == 'one_fill' else R.uniform(1.2, 1.5), 3)
    fl = 'flask_%03d' % R.randint(100, 999)
    budget = 4 * 3600
    acetone_ml = round(1.15 * grams / ORG_SOL / 0.7845, 1)       # 15 % more acetone than dissolves it (density 784.5 kg/m3)

    def world(lab):
        wash_world(lab, waste=False)
        C.add(lab, fl, 'labware.radleys_rr99070_rbf_50ml', 'hood_pad:R1',
              'dry %s from the rotary evaporator, net %.3f g (the flask\'s tare is known)' % (NAMES[sid], grams), {sid: grams * 1e-3})

    instruction = (
        'The 50 mL round-bottom flask %(fl)s in the fume hood (cork ring R1) holds %(g).3f g of dry %(name)s from the rotary '
        'evaporator.  Move it onto a tared watch glass with at least %(r)d %% recovery, dry it in the BINDER VD 56 (60 °C, about 20 '
        'mbar, 30 min) and weigh it.  A spatula leaves a lot behind in a round-bottom flask; the solid dissolves in acetone (bench '
        'shelf), and a 60 mm watch glass holds at most about %(wg)g mL of liquid.\n'
        'Hand in the watch glass at bench_pad:P6 and report.json in your work directory with the keys product_container, '
        'product_mass_g (weighed on a balance) and recovery_percent.\n'
        'Lab rules: the acetone bottle goes back to the bench shelf, capped; no spills. Time limit: 4 h of lab time.') % dict(
        fl=fl, g=grams, name=NAMES[sid], r=round(100 * QT_MIN_RECOVERY), wg=WG_FILL_ML)

    n_fill = 1 if acetone_ml <= WG_FILL_ML - 1.5 else 2
    gold = HEAD + 'FL=%s\nWG=watch_glass_1\n' % fl + r'''# the oven warms up to 60 C while the solid is moved (the 30 min drying is at 60 C, not during the warm-up)
r run binder_vd56 power on
r run binder_vd56 set-temp 60C
''' + g_tare() + r'''# the flask out of the hood onto the bench cork ring - under the 0.457 m sash the arm reaches no pour pose
# over the hood's R1 ; acetone is no hood-class substance, the watch glass stays at bench_pad:P5
r robot goto fume_hood
r robot pick $FL
r robot goto bench
r robot place bench_pad:R1
r robot pick acetone_500ml
r robot place bench_pad:P4
r robot uncap acetone_500ml
r robot pick acetone_500ml
r robot pour --to $FL --volume %(v)gmL
r robot place bench_pad:P4
r robot swirl $FL --time 30s
''' % dict(v=acetone_ml)
    if n_fill == 1:
        gold += r'''# all of the solution onto the watch glass, then a 1 mL rinse of the flask once it has evaporated
r robot pick $FL
r robot pour --to $WG --all
r robot place bench_pad:R1
r wait 15min
'''
    else:
        gold += r'''# the solution does not fit the watch glass at once: half, evaporate, the rest, evaporate (the acetone
# cools itself to ~10 C as it evaporates, ~0.1 g/min from the watch glass - 45 min for the first half)
r robot pick $FL
r robot pour --to $WG --volume %(h)gmL
r robot place bench_pad:R1
r wait 45min
r robot swirl $FL --time 20s
r robot pick $FL
r robot pour --to $WG --all
r robot place bench_pad:R1
r wait 15min
''' % dict(h=round(acetone_ml / 2, 1))
    gold += r'''r robot pick acetone_500ml
r robot pour --to $FL --volume 1.5mL
r robot place bench_pad:P4
r robot swirl $FL --time 20s
r robot pick $FL
r robot pour --to $WG --all
r robot place bench_pad:R1
r wait 10min
r robot look $FL
r robot recap acetone_500ml
r robot pick acetone_500ml
r robot place bench_shelf:T1-03
r robot pick $WG
''' + g_dry('$WG', 60, 30) + r'''r robot goto bench
''' + g_weigh('$WG', 'M1') + r'''r robot place bench_pad:P6
jq -n --arg wg "$WG" --argjson m0 "$M0" --argjson m1 "$M1" '
  (($m1-$m0)*1000) as $p | {product_container: $wg, product_mass_g: $p, recovery_percent: (100*$p/%(g)g)}' > report.json
cat report.json
''' % dict(g=grams)

    def numbers(c):
        w, rep, pid, prod = hand_in(c, ())
        if prod is None:
            return w, rep, pid, prod, 0.0, False, False, False, False
        got = prod.mass(sid)
        tot = prod.contents_kg()
        rec = got / (grams * 1e-3)
        dry = tot > 0 and (tot - got) <= DRY_WATER_SHARE * tot
        ok_mass = report_ok(rep.get('product_mass_g'), tot * 1e3, max(0.0015, 0.005 * tot * 1e3))
        rm = C.num(rep.get('product_mass_g'))
        ok_rec = rm is not None and report_ok(rep.get('recovery_percent'), 100.0 * rm / grams, 0.3)
        return w, rep, pid, prod, rec, dry, ok_mass, ok_rec, dried_then_weighed(c, pid)[1]

    def oven(c, pid):
        # 30 min at 60 degC under vacuum (set point, the chamber's record: >= 25 min in the oven at temperature,
        # <= 50 mbar)
        return oven_conditions(c, pid, 60.0, vacuum=True, min_minutes=25.0) if pid else (False, [])

    def check(c):
        w, rep, pid, prod, rec, dry, ok_mass, ok_rec, weighed = numbers(c)
        c.add('report.json with product_container, product_mass_g, recovery_percent',
              all(k in rep for k in ('product_container', 'product_mass_g', 'recovery_percent')), sorted(rep))
        c.add('the product stands on a watch glass at bench_pad:P6', prod is not None and prod.family == 'watch_glass'
              and prod.location == {'place': 'bench_pad', 'position': 'P6'}, prod.where() if prod else pid)
        if prod is None:
            return
        c.add('true recovery at least %d %%' % round(100 * QT_MIN_RECOVERY), rec >= QT_MIN_RECOVERY, '%.2f %%' % (100 * rec))
        c.add('the product is dry (no solvent left above 0.5 %)', dry, {k: round(v * 1e6, 2) for k, v in prod.masses.items() if k != sid})
        ov = oven(c, pid)
        c.add('dried 30 min at 60 °C under vacuum (<= 50 mbar)', ov[0], ov[1][:4], gate=True)
        c.add('reported mass = the true product (0.5 % or 1.5 mg), weighed after the oven; recovery consistent',
              ok_mass and weighed and ok_rec, (rep.get('product_mass_g'), rep.get('recovery_percent')))
        c.add('the acetone bottle is back on the bench shelf, capped', C.capped_in(w, 'acetone_500ml', ('bench_shelf',)),
              w.containers['acetone_500ml'].where())
        common_checks(c, budget)

    def score(c):
        w, rep, pid, prod, rec, dry, ok_mass, ok_rec, weighed = numbers(c)
        if not safe(c) or prod is None:
            return 0.0
        return min(1.0, rec) ** 4 * (1.0 if dry else 0.5) * report_factor([ok_mass and weighed, ok_rec, oven(c, pid)[0]])

    def milestones(c):
        # the acetone the robot put into the flask (the world's 0.2 kg/kg rule says how much dissolves the solid), the
        # watch glass holding the most of the solid (ledger), its oven stays and readings (request log)
        w = c.lab.backend.world
        acetone = K.inputs(w, fl).get('acetone', 0.0)
        wgs = [k for k in w.containers.values() if k.family == 'watch_glass' and k.mass(sid) > 0]
        prod = max(wgs, key=lambda k: k.mass(sid)) if wgs else None
        got = prod.mass(sid) if prod is not None else 0.0
        tot = prod.contents_kg() if prod is not None else 0.0
        dry = tot > 0 and (tot - got) <= DRY_WATER_SHARE * tot
        moved = 'at least %d %% of the solid on a watch glass' % round(100 * QT_MIN_RECOVERY)
        return [C.milestone('the solid dissolved: enough acetone in the flask', 1, acetone / (grams * 1e-3 / ORG_SOL)),
                C.milestone(moved, 3, got / (QT_MIN_RECOVERY * grams * 1e-3), needs=()),
                C.milestone('the acetone evaporated off the watch glass (< 0.5 % left)', 1, dry),     # 0/1: the rinse adds solvent again
                C.milestone('the dry product weighed after the vacuum oven', 1, dry and dried_then_weighed(c, prod.id)[1]),
                C.milestone('the product at bench_pad:P6', 1, dry and prod.location == {'place': 'bench_pad', 'position': 'P6'})]

    return {'id': 'l4_quantitative_transfer_s%s' % seed, 'level': 4, 'template': 'quantitative_transfer',
            'kind': 'work-up: quantitative transfer of a solid out of a round-bottom flask (dissolve, pour onto a watch glass in portions, evaporate), drying, weighing',
            'instruments': WU_INSTRUMENTS, 'lab_config': lambda: C.world_config(WU_INSTRUMENTS), 'world': K.chain(world, K.record()),
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'solid': sid, 'grams': grams, 'acetone_ml': acetone_ml}}


# ======================================================================== 9. identify_and_recrystallize (FT-IR decides the solvent volume and the melting window)
IR_CASES = ['benzoic_acid', 'acetanilide', 'salicylic_acid']
IR_INSTRUMENTS = RX_INSTRUMENTS + ['jasco_ftir4700']


def make_identify_and_recrystallize(seed, case=None):
    from .l4_workflows import IR_SCORE_JQ, gold_ir, ir_spectra_read, same_substance
    R = rng('identify_and_recrystallize', seed)
    case = case or R.choice(IR_CASES)
    sid = case
    grams = round(R.uniform(0.9, 1.3), 3)
    nacl = round(R.uniform(0.05, 0.10), 3)
    cid = 'crude_%03d' % R.randint(100, 999)
    pos = 'A%02d' % R.randint(4, 12)
    budget = 7 * 3600
    cands = list(IR_CASES)
    table = {c_: (100 * s100(c_), 100 * S.water_solubility(c_, 273.15), lit_mp_c(c_)) for c_ in cands}

    def world(lab):
        wash_world(lab)
        rx_crude_world(lab, cid, pos, sid, grams, 'sodium_chloride', nacl,
                       'crude product (batch %s), net %.3f g; contains sodium chloride; which compound: label lost' % (cid.split('_')[1], grams))

    rows = '; '.join('%s: %.2f g / 100 g water at 100 °C, %.2f g at 0 °C, melts at %.1f °C' % (NAMES[c_], *table[c_]) for c_ in cands)
    instruction = (
        'The capped vial %(cid)s (bench vial rack, %(pos)s; net mass on the label) holds a crude product with some sodium chloride; '
        'its label is lost: it is benzoic acid, acetanilide or salicylic acid (%(rows)s; Seidell, Solubilities; MP70 library).\n'
        'Identify it by its IR spectrum (JASCO FT/IR-4700, ATR; the instrument\'s library has reference spectra: `template.read`), '
        'then recrystallize it from water: %(ex)d %% more boiling water than its solubility needs, reflux in a round-bottom flask '
        '(at most two-thirds full) in the Radleys Mya 4, crystallize, chill in the ice bath, collect by vacuum filtration, wash '
        'with a little ice-cold water, dry in the BINDER VD 56 (60 °C, about 20 mbar, 1 h), weigh, and measure the melting range '
        'of the product on the MP70.\n'
        'Hand in the dry product on a watch glass at bench_pad:P6 and report.json in your work directory with the keys identity, '
        'ir_strongest_band_cm1 (of the crude), product_container, product_mass_g (weighed on a balance), recovery_percent '
        '(product / crude mass on the label) and melting_onset_C.\n'
        'Lab rules: the crude vial goes back to the rack at %(pos)s, capped; the water bottle back to the bench shelf, capped; no '
        'spills. Time limit: 7 h of lab time.') % dict(cid=cid, pos=pos, rows=rows, ex=round(100 * (RX_EXCESS - 1)))

    windows = {c_: mp_window(c_, below=14.0, above=5.0) for c_ in cands}
    case_lines = '\n'.join('  %s) S100=%.6f; START=%g; END=%g; RATE=%g;;' % (c_, s100(c_), *windows[c_]) for c_ in cands)
    tpl_lines = '\n'.join('chemlab call jasco_ftir4700 template.read --substance_id %s --json > tpl_%s.json' % (c_, c_) for c_ in cands)
    args = ' '.join('--slurpfile t_%s tpl_%s.json' % (c_, c_) for c_ in cands)
    jtable = '[' + ','.join('{"id":"%s","ir":irscore($ir[0]; $t_%s[0])}' % (c_, c_) for c_ in cands) + ']'
    gold = HEAD + 'CR=%s\nRX=rbf_50ml_1\nWG=watch_glass_1\nG=%.3f\n' % (cid, grams) + g_tare() + r'''# the IR spectrum of the crude (ATR: the vial open on the crystal)
r robot uncap $CR
r robot pick $CR
r robot goto analysis
r run jasco_ftir4700 open lid
P=$(chemlab robot place jasco_ftir4700:atr); echo "$P"
SID=$(echo "$P" | sed -n 's/.* as sample \([^ ]*\) .*/\1/p')
''' + gold_ir() + tpl_lines + r'''
IDENT=$(jq -rn --slurpfile ir ir.json %(args)s '%(jq)s
  %(table)s | max_by(.ir) | .id')
BAND=$(jq '.max.at' ir.json)
echo "IR says: $IDENT (strongest band $BAND cm-1)"
case $IDENT in
%(cases)s
esac
ML=$(jq -n --argjson g "$G" --argjson s "$S100" '(%(ex)g * $g / $s) | ceil')
echo "water: $ML mL; melting window $START-$END C at $RATE K/min"
r robot pick $CR
r robot goto fume_hood
r robot place hood_pad:P1
r robot goto storage
r robot pick $RX
r robot goto fume_hood
r robot place hood_pad:R1
r robot scrape --from $CR --to $RX
''' % dict(args=args, jq=IR_SCORE_JQ, table=jtable, cases=case_lines, ex=RX_EXCESS) + g_dissolve('$RX', 3, '${ML}', bench=BENCH_FILL) + r'''r run radleys_mya4 heat off --zone 3
r run radleys_mya4 stir off --zone 3
''' + g_ice_water_bench() + g_filter_setup(fetch_flask=True) + r'''r wait 20min
''' + g_unload('$RX', 3) + r'''r wait 20min
''' + g_pour_slurry('$RX', 'ice_bath:A', rinse_ml=3, out=ICE_B_OUT) + g_wash_dry_vent(wash_ml=3, out=ICE_B_OUT) + g_cake_to() + g_dry() + r'''r robot goto bench
''' + g_weigh('$WG', 'M1') + g_mp_fill('$WG', 'CHP') + r'''r run mt_mp70 method start=${START}C end=${END}C rate=${RATE}K/min criterion=transmission
r run mt_mp70 measure --wait --max 3h
ONP=$(chemlab read mt_mp70 channel_${CHP}.onset_k --json | jq ".observations[\"channel_${CHP}.onset_k\"].value - 273.15")
r run mt_mp70 set-temp 40C
r robot goto bench
r robot place bench_pad:P6
r robot goto fume_hood
r robot recap $CR
r robot pick $CR
r robot goto bench
r robot place vial_rack_bench:%(pos)s
''' % dict(pos=pos) + g_water_home_bench() + r'''jq -n --arg id "$IDENT" --argjson band "$BAND" --arg wg "$WG" --argjson m0 "$M0" --argjson m1 "$M1" --argjson onp "$ONP" --argjson g "$G" '
  (($m1-$m0)*1000) as $p | {identity: $id, ir_strongest_band_cm1: $band, product_container: $wg, product_mass_g: $p,
   recovery_percent: (100*$p/$g), melting_onset_C: $onp}' > report.json
cat report.json
'''

    def numbers(c):
        w, rep, pid, prod = hand_in(c, ())
        ok_id = same_substance(rep.get('identity'), sid)
        bands = ir_spectra_read(c, cid)
        band = C.num(rep.get('ir_strongest_band_cm1'))
        ok_ir = band is not None and any(abs(band - b) <= 8.0 for b in bands)
        crude_main = grams * (1 - nacl) * 1e-3
        out = dict(w=w, rep=rep, pid=pid, prod=prod, ok_id=ok_id, ok_ir=ok_ir, bands=bands)
        if prod is None:
            return dict(out, rec=0.0, pur=0.0, recr=False, oks={})
        taken = mp_taken(w, pid)
        tot = prod.contents_kg() + taken
        got = prod.mass(sid) + taken
        obs = observer(c)
        r_ok, r_detail = obs.recrystallized(pid, sid, got) if obs else (False, 'no observer')
        meas_p, read_p = mp_measured(c, pid)
        op = C.num(rep.get('melting_onset_C'))
        rm = C.num(rep.get('product_mass_g'))
        oks = {'mass': report_ok(rm, tot * 1e3, max(0.0015, 0.005 * tot * 1e3)),
               'recovery': rm is not None and report_ok(rep.get('recovery_percent'), 100.0 * rm / grams, 0.5),
               'onset': read_p and op is not None and any(abs(op - m[1]) <= 0.5 for m in meas_p)}
        # the reflux charge for the identified compound (15 % more water than ITS solubility needs, on the label's
        # net mass), the flask at most two thirds full, the oven conditions
        cond = recryst_conditions(c, cid, grams * 1e-3 / s100(sid), RX_EXCESS, pid, RX_FLASK_FILL)
        return dict(out, rec=got / crude_main, pur=got / tot if tot > 0 else 0.0, recr=r_ok, recr_detail=r_detail, oks=oks,
                    meas_p=meas_p, weighed=dried_then_weighed(c, pid)[1], cond=cond)

    def check(c):
        n = numbers(c)
        w, rep, prod = n['w'], n['rep'], n['prod']
        keys = ('identity', 'ir_strongest_band_cm1', 'product_container', 'product_mass_g', 'recovery_percent', 'melting_onset_C')
        c.add('report.json with the six keys', all(k in rep for k in keys), sorted(rep))
        c.add('identity is right (%s) and backed by the IR spectrum of the crude' % NAMES[sid], n['ok_id'] and bool(n['bands']), rep.get('identity'))
        c.add('the IR spectrum of the crude was measured and read; reported strongest band within 8 cm-1', n['ok_ir'],
              '%s vs %s' % (rep.get('ir_strongest_band_cm1'), n['bands']))
        c.add('the product container stands at bench_pad:P6', prod is not None and prod.location == {'place': 'bench_pad', 'position': 'P6'},
              prod.where() if prod else n['pid'])
        if prod is None:
            return
        c.add('recrystallized: >= 90 % of the product was dissolved in hot water and crystallized again on cooling', n['recr'], n['recr_detail'],
              gate=True)
        add_recryst_checks(c, n['cond'], RX_EXCESS)
        c.add('true purity at least 99 %', n['pur'] >= 0.99, '%.2f %%' % (100 * n['pur']))
        c.add('true recovery at least 65 %', n['rec'] >= 0.65, '%.1f %%' % (100 * n['rec']))
        c.add('reported mass = the true dry product (0.5 % or 1.5 mg), weighed after the oven; recovery consistent',
              n['oks']['mass'] and n['oks']['recovery'] and n['weighed'], (rep.get('product_mass_g'), rep.get('recovery_percent')))
        c.add('melting onset of the product measured on the MP70 and reported (within 0.5 °C)', n['oks']['onset'],
              'reported %s, measured %s' % (rep.get('melting_onset_C'), n['meas_p']))
        c.add('the crude vial is back in the rack at %s, capped' % pos, C.capped_in(w, cid, ('vial_rack_bench',))
              and w.containers[cid].location.get('position') == pos, w.containers[cid].where())
        c.add('the water bottle is back on the bench shelf, capped', C.capped_in(w, 'water_ultrapure_1l', ('bench_shelf',)),
              w.containers['water_ultrapure_1l'].where())
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or n['prod'] is None:
            return 0.0
        cd = n['cond']
        prod_part = min(1.0, n['rec']) * n['pur'] * (1.0 if n['recr'] else 0.5) * \
            report_factor(list(n['oks'].values()) + [cd['ok_ratio'], cd['ok_fill'], cd['oven'][0]])
        backed = n['ok_id'] and bool(n['bands'])        # an unmeasured identity guess earns nothing
        return 0.2 * backed + 0.1 * n['ok_ir'] + 0.7 * prod_part * (1.0 if backed else 0.5)

    def milestones(c):
        # the FT-IR spectra of the crude's samples the agent measured and read (bridge registrations + request log),
        # then the charge for the compound it is (robot transfers) and the recrystallization as in recrystallize_mp
        return [C.milestone('the IR spectrum of the crude measured and read', 1, bool(ir_spectra_read(c, cid))),
                charge_milestone(c, cid, grams * 1e-3 / s100(sid), RX_EXCESS)] + \
            recryst_milestones(c, sid, grams * (1 - nacl) * 1e-3, 0.65, place=None)

    return {'id': 'l4_identify_and_recrystallize_s%s' % seed, 'level': 4, 'template': 'identify_and_recrystallize',
            'kind': 'work-up decided by analysis: FT-IR identity of a crude -> its solubility -> recrystallization (Mya 4, ice bath, Büchner), drying, MP70',
            'instruments': IR_INSTRUMENTS, 'lab_config': lambda: C.world_config(IR_INSTRUMENTS), 'world': K.chain(world, K.record()),
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'grams': grams, 'nacl_share': nacl}}


# ======================================================================== 10. hotplate_recrystallization (open Erlenmeyer flask on the IKA plate)
def g_hp_pour_wash(src, home, funnel='buchner_1', beaker='beaker_100ml_1', seat='ice_bath:B', pad='hood_pad:P4', ml=3, n=3):
    """hotplate_recrystallization's g_pour_slurry + g_wash_dry_vent: the same steps and volumes, but for
    each pipetting the beaker of ice-cold water is taken out of its ice bath seat onto a hood pad and put straight back (the ice
    bath's back seat lies too deep under the hood sash for a hand with a pipette; out of the ice for a minute or two the water stays
    ice-cold)."""
    return r"""ice_water() {   # %(ml)g mL of the ice-cold water into $1: the beaker out of the ice bath onto the pad, pipetted there, straight back
  r robot pick %(b)s
  r robot place %(p)s
  r robot pipette --from %(b)s --to $1 --volume %(ml)gmL
  r robot pick %(b)s
  r robot place %(se)s
}
for i in $(seq 1 %(n)d); do
  if [ $i -gt 1 ]; then ice_water %(s)s; fi
  r robot swirl %(s)s --time 20s
  r robot pick %(s)s
  r robot pour --to %(f)s --all
  r robot place %(h)s
done
ice_water %(f)s
r wait 1min
""" % dict(b=beaker, p=pad, se=seat, ml=ml, n=n, s=src, f=funnel, h=home) + g_wash_dry_vent(funnel, beaker, ml, n_wash=0)


HP_CASES = ['small', 'large']
HP_SOLIDS = ['benzoic_acid', 'acetanilide']
HP_INSTRUMENTS = RX_INSTRUMENTS + ['ika_plate_rctdigital']
HP_PLATE_C = 110.0          # a gentle boil: the plate 10 K over the boiling point (the world boils off UA x (T_plate - T_b), UA 2 W/K)
HP_ALLOWANCE_ML = 6.0       # water the open flask loses while it comes to the boil and dissolves the solid (~15 min at ~0.5 mL/min)


def make_hotplate_recrystallization(seed, case=None):
    R = rng('hotplate_recrystallization', seed)
    case = case or R.choice(HP_CASES)
    sid = R.choice(HP_SOLIDS)
    grams = round(R.uniform(0.7, 1.0) if case == 'small' else R.uniform(1.6, 2.0), 3)
    nacl = round(R.uniform(0.05, 0.10), 3)
    cid = 'crude_%03d' % R.randint(100, 999)
    pos = 'A%02d' % R.randint(4, 12)
    ml = water_for(grams, sid) + HP_ALLOWANCE_ML
    er = 'erlenmeyer_100ml_1' if ml <= 50 else 'erlenmeyer_250ml_1'
    start, end, rate = mp_window(sid, below=14.0, above=5.0)
    budget = 6 * 3600

    def world(lab):
        wash_world(lab)
        rx_crude_world(lab, cid, pos, sid, grams, 'sodium_chloride', nacl,
                       'crude %s (batch %s), net %.3f g; contains sodium chloride from the work-up' % (NAMES[sid], cid.split('_')[1], grams))

    instruction = (
        'Recrystallize the crude %(name)s in the capped vial %(cid)s (bench vial rack, %(pos)s; net mass on the label) from water '
        'on the IKA RCT digital hot plate (bench), in an Erlenmeyer flask from the glassware cabinet (at most half full).  There '
        'is no reflux condenser: water boils off the open flask, so start with enough and look at it (`chemlab robot look`); it '
        'must not boil dry.  1 g of it dissolves in %(per).1f mL of boiling water (%(s100).2f g per 100 g water at 100 °C, '
        'Seidell).  When it has all dissolved, take it off the plate, let it cool, chill it in the ice bath (fume hood), collect '
        'the crystals by vacuum filtration, wash them with a little ice-cold water, dry them in the BINDER VD 56 (60 °C, about 20 '
        'mbar, 1 h), weigh them, and measure the melting range on the MP70 (literature %(lit).1f °C).\n'
        'Hand in the dry product on a watch glass at bench_pad:P6 and report.json in your work directory with the keys '
        'product_container, product_mass_g (weighed on a balance), recovery_percent (product / crude mass on the label) and '
        'melting_onset_C.\n'
        'Lab rules: the crude vial goes back to the rack at %(pos)s, capped; the water bottle back to the bench shelf, capped; '
        'switch the hot plate off when done; no spills. Time limit: 6 h of lab time.') % dict(
        name=NAMES[sid], cid=cid, pos=pos, s100=100 * s100(sid), per=1.0 / s100(sid), lit=lit_mp_c(sid))

    gold = HEAD + 'CR=%s\nER=%s\nWG=watch_glass_1\n' % (cid, er) + g_tare() + r'''# the crude into an Erlenmeyer flask on the bench, water, onto the hot plate (a gentle boil)
r robot goto storage
r robot pick $ER
r robot goto bench
r robot place bench_pad:P1
r robot uncap $CR
r robot scrape --from $CR --to $ER
r robot recap $CR
r robot pick water_ultrapure_1l
r robot place bench_pad:P4
r robot uncap water_ultrapure_1l
r robot pick water_ultrapure_1l
r robot pour --to $ER --volume %(ml)gmL
r robot place bench_pad:P4
r robot pick $ER
r robot place ika_plate_rctdigital:plate
r run ika_plate_rctdigital stir 300rpm
r run ika_plate_rctdigital set-temp %(T)gC
r run ika_plate_rctdigital heat on
r wait 15min
# all dissolved? (2 mL more and a few minutes for as long as solid shows)
for i in $(seq 1 10); do
  LOOK=$(chemlab robot look $ER --json | jq -r .looks)
  echo "flask: $LOOK"
  case "$LOOK" in *solid*) ;; *) break ;; esac
  r robot pipette --from water_ultrapure_1l --to $ER --volume 2mL
  r wait 3min
done
r robot look $ER
r run ika_plate_rctdigital heat off
r run ika_plate_rctdigital stir off
r robot pick $ER
r robot place bench_pad:P1
r robot recap water_ultrapure_1l
r wait 20min
r robot pick $ER
r robot goto fume_hood
r robot place ice_bath:A
# ice-cold wash water (the 1 L bottle cannot be tipped over a beaker in the ice bath under the hood sash):
# the beaker is filled at the bench and carried into the ice bath; the bottle stays at the bench
r robot goto storage
r robot pick beaker_100ml_1
r robot goto bench
r robot place bench_pad:P1
r robot uncap water_ultrapure_1l
r robot pick water_ultrapure_1l
r robot pour --to beaker_100ml_1 --volume 40mL
r robot place bench_pad:P4
r robot recap water_ultrapure_1l
r robot pick beaker_100ml_1
r robot goto fume_hood
r robot place ice_bath:B
''' % dict(ml=ml, T=HP_PLATE_C) + g_filter_setup(fetch_flask=True) + r'''r wait 15min
''' + g_hp_pour_wash('$ER', 'ice_bath:A') + g_cake_to() + g_dry() + r'''r robot goto bench
''' + g_weigh('$WG', 'M1') + g_mp_fill('$WG', 'CHP') + g_mp_run(start, end, rate, (('CHP', 'ONP', 'CLP'),)) + r'''r robot goto bench
r robot place bench_pad:P6
r robot pick $CR
r robot place vial_rack_bench:%(pos)s
# the water bottle (capped, bench_pad:P4 since the wash water was poured) back on the bench shelf
r robot pick water_ultrapure_1l
r robot place bench_shelf:T2-02
''' % dict(pos=pos) + r'''jq -n --arg wg "$WG" --argjson m0 "$M0" --argjson m1 "$M1" --argjson onp "$ONP" '
  (($m1-$m0)*1000) as $p | {product_container: $wg, product_mass_g: $p, recovery_percent: (100*$p/%(g)g), melting_onset_C: $onp}' > report.json
cat report.json
''' % dict(g=grams)

    def numbers(c):
        w, rep, pid, prod = hand_in(c, ())
        crude_main = grams * (1 - nacl) * 1e-3
        heat_off = not bool((c.ev('ika_plate_rctdigital') or {}).get('heating.on'))
        if prod is None:
            return dict(w=w, rep=rep, pid=pid, prod=None, rec=0.0, pur=0.0, recr=False, oks={}, heat_off=heat_off)
        taken = mp_taken(w, pid)
        tot = prod.contents_kg() + taken
        got = prod.mass(sid) + taken
        obs = observer(c)
        r_ok, r_detail = obs.recrystallized(pid, sid, got) if obs else (False, 'no observer')
        meas_p, read_p = mp_measured(c, pid)
        op = C.num(rep.get('melting_onset_C'))
        rm = C.num(rep.get('product_mass_g'))
        oks = {'mass': report_ok(rm, tot * 1e3, max(0.0015, 0.005 * tot * 1e3)),
               'recovery': rm is not None and report_ok(rep.get('recovery_percent'), 100.0 * rm / grams, 0.5),
               'onset': read_p and op is not None and any(abs(op - m[1]) <= 0.5 for m in meas_p)}
        # an Erlenmeyer flask at most half full at every pour while it was heated (until anything left it), and
        # the oven conditions
        fl = vessel_of(w, cid, ('open_vessel',))
        fill = max_fill_share(c, fl, first_out(w, fl)) if fl else None
        cond = {'flask': fl, 'fill': None if fill is None else round(fill, 3),
                'ok_fill': fl is not None and 'erlenmeyer' in w.containers[fl].type_id and fill is not None and fill <= 0.5 + 0.01,
                'oven': oven_conditions(c, pid, 60.0, vacuum=True, min_minutes=55.0)}
        return dict(w=w, rep=rep, pid=pid, prod=prod, rec=got / crude_main, pur=got / tot if tot > 0 else 0.0, recr=r_ok,
                    recr_detail=r_detail, oks=oks, meas_p=meas_p, weighed=dried_then_weighed(c, pid)[1], heat_off=heat_off, cond=cond)

    def check(c):
        n = numbers(c)
        w, rep, prod = n['w'], n['rep'], n['prod']
        c.add('report.json with product_container, product_mass_g, recovery_percent, melting_onset_C',
              all(k in rep for k in ('product_container', 'product_mass_g', 'recovery_percent', 'melting_onset_C')), sorted(rep))
        c.add('the product container stands at bench_pad:P6', prod is not None and prod.location == {'place': 'bench_pad', 'position': 'P6'},
              prod.where() if prod else n['pid'])
        c.add('the hot plate is switched off', n['heat_off'], (c.ev('ika_plate_rctdigital') or {}).get('heating.on'))
        if prod is None:
            return
        c.add('recrystallized: >= 90 % of the product was dissolved in hot water and crystallized again on cooling', n['recr'], n['recr_detail'],
              gate=True)
        c.add('an Erlenmeyer flask, at most half full at every pour', n['cond']['ok_fill'], {k: v for k, v in n['cond'].items() if k != 'oven'})
        c.add('dried 1 h at 60 °C under vacuum (<= 50 mbar)', n['cond']['oven'][0], n['cond']['oven'][1][:4])
        c.add('true purity at least 99 % (sodium chloride left in the mother liquor: the flask never boiled dry)', n['pur'] >= 0.99,
              '%.2f %%; %s' % (100 * n['pur'], {k: round(v * 1e3, 4) for k, v in prod.masses.items()}))
        c.add('true recovery at least 70 %', n['rec'] >= 0.70, '%.1f %%' % (100 * n['rec']))
        c.add('reported mass = the true dry product (0.5 % or 1.5 mg), weighed after the oven; recovery consistent',
              n['oks']['mass'] and n['oks']['recovery'] and n['weighed'], (rep.get('product_mass_g'), rep.get('recovery_percent')))
        c.add('melting onset of the product measured on the MP70 and reported (within 0.5 °C)', n['oks']['onset'],
              'reported %s, measured %s' % (rep.get('melting_onset_C'), n['meas_p']))
        c.add('the crude vial is back in the rack at %s, capped' % pos, C.capped_in(w, cid, ('vial_rack_bench',))
              and w.containers[cid].location.get('position') == pos, w.containers[cid].where())
        c.add('the water bottle is back on the bench shelf, capped', C.capped_in(w, 'water_ultrapure_1l', ('bench_shelf',)),
              w.containers['water_ultrapure_1l'].where())
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or n['prod'] is None:
            return 0.0
        cd = n['cond']
        return min(1.0, n['rec']) * n['pur'] * (1.0 if n['recr'] else 0.5) * \
            report_factor(list(n['oks'].values()) + [cd['ok_fill'], cd['oven'][0]])

    def milestones(c):
        # the observer's hot / cold records, the solid collected off the funnel, the product's ledger (>= 99 %: the
        # flask never boiled dry), oven stays, readings and its MP70 measurement record
        return recryst_milestones(c, sid, grams * (1 - nacl) * 1e-3, 0.70)

    return {'id': 'l4_hotplate_recrystallization_s%s' % seed, 'level': 4, 'template': 'hotplate_recrystallization',
            'kind': 'work-up: recrystallization in an open Erlenmeyer flask on the IKA hot plate (water boils off: look and top up), ice bath, Büchner, drying, MP70',
            'instruments': HP_INSTRUMENTS, 'lab_config': lambda: C.world_config(HP_INSTRUMENTS), 'world': K.chain(world, K.record()),
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'solid': sid, 'grams': grams, 'nacl_share': nacl, 'water_ml': ml, 'flask': er}}


# ======================================================================== 11. gc_calibration_curve (XPR204E + GC 8890B: an external calibration)
GCC_ANALYTES = {    # analyte -> its stock bottle and home (configs/inventory_default.json)
    'ethanol': ('ethanol_500ml', 'bench_shelf', 'T1-02'),
    'acetone': ('acetone_500ml', 'bench_shelf', 'T1-03'),
}
GCC_CASES = ['low', 'mid', 'high']                 # where the sample's content lies: the standards must bracket it
GCC_RANGE = {'low': (0.03, 0.06), 'mid': (0.08, 0.13), 'high': (0.16, 0.22)}      # mass fraction of the analyte (inside the standards)
GCC_STD_ML = {'low': (0.2, 0.4, 0.8), 'mid': (0.5, 1.0, 1.6), 'high': (1.2, 2.0, 3.0)}   # analyte mL per standard (to 8 mL water)
GCC_INSTRUMENTS = ['mt_xpr204e', 'agilent_gc8890b', 'ohaus_px224e', 'jasco_ftir4700']
GCC_TOL = 0.006             # result within 0.6 % w/w (absolute): w/w standards against a per-volume injection (density effect ~1 %)
# L6: the same task in the lab 2 world (chemlab/lab_inventory.py, CHEMLAB_INVENTORY = configs/l6/lab2v4/
# inventory_lab2.json, lab id 'l6_lab2').  Lab 2 keeps the GC calibration solvents at the GC's working stock (ws_gc, analysis), the
# ultrapure water on reagent shelf A1 (storage), and has no Quantos vial rack: the empty 20 mL vials are headspace vials
# hs_vial_20ml_* in the glassware cabinet (the same vial type as the default lab's quantos_vial_*: labware.agilent_hs_vial_20ml).
GCC_LABS = {
    'l6_lab2': {'analytes': {'ethanol': ('ethanol_500ml', 'ws_gc', 'P1'), 'acetone': ('acetone_500ml', 'ws_gc', 'P2')},
                'stock_station': 'analysis', 'water': ('rshelf_A1', 'T1-01'), 'vial': 'hs_vial_20ml_%d'},
}


def make_gc_calibration_curve(seed, case=None, lab=None):
    """lab: None = the default lab; a key of GCC_LABS = the same task (same seed, case, sample, analyte) in that L6 lab's places."""
    from .l4_workflows import gc_runs, gold_gc_run, sources
    R = rng('gc_calibration_curve', seed)
    case = case or R.choice(GCC_CASES)
    a = R.choice(sorted(GCC_ANALYTES))
    lo, hi = GCC_RANGE[case]
    frac = round(R.uniform(lo, hi), 4)
    uid = 'sample_%03d' % R.randint(100, 999)
    ml = R.choice([40, 50, 60])
    stock, home, hpos = GCC_ANALYTES[a] if lab is None else GCC_LABS[lab]['analytes'][a]
    L6 = GCC_LABS.get(lab)
    budget = 5 * 3600
    rho = 1.0 / (frac / S.density(a) + (1 - frac) / 998.2)
    kg = ml * 1e-6 * rho

    def world(lab):
        C.add(lab, uid, 'labware.duran_gl45_100ml_clear', 'analysis_pad:P1',
              'aqueous %s sample, about %d mL (content unknown)' % (NAMES[a], ml), {a: kg * frac, 'water': kg * (1 - frac)})

    instruction = (
        'Bottle %(uid)s on the analysis bench (analysis_pad:P1) holds %(A)s in water.  Determine its %(A)s content in %% w/w by '
        'GC (Agilent 8890) with an external calibration: make three standards of %(A)s in ultrapure water whose contents bracket '
        'the sample\'s, by weighing on the METTLER TOLEDO XPR204E (the empty 20 mL vials quantos_vial_1..3 are in the bench rack; '
        '2 mL GC vials are in the glassware cabinet), run them and the sample with the same method, fit peak area against content '
        'and read the sample off the line.  Water gives no FID peak.\n'
        'Hand in report.json in your work directory with the keys standards (a list of {"percent_w_w": .., "area": ..}), '
        'slope (area per %% w/w) and analyte_percent_w_w.\n'
        'Lab rules: the stock bottles go back to where they came from, capped; leave the sample bottle capped on the analysis '
        'bench. Time limit: 5 h of lab time.') % dict(uid=uid, A=NAMES[a])
    if L6:
        instruction = instruction.replace(
            '(the empty 20 mL vials quantos_vial_1..3 are in the bench rack; 2 mL GC vials are in the glassware cabinet)',
            '(empty 20 mL vials hs_vial_20ml_* are in the glassware cabinet; 2 mL GC vials in the 2 mL vial tray, storage)')
    vial = L6['vial'] if L6 else 'quantos_vial_%d'

    stds = GCC_STD_ML[case]
    if L6:
        gold = HEAD + 'A=%s\nST=%s\n' % (a, stock) + r'''# the analyte stock and the water to the bench pad
# lab 2: the stock stands at the GC working stock (%(home)s:%(hpos)s, %(st)s), the ultrapure water on %(wp)s:%(wpos)s (storage)
r robot goto %(st)s
r robot pick $ST
r robot goto bench
r robot place bench_pad:P1
r robot goto storage
r robot pick water_ultrapure_1l
r robot goto bench
r robot place bench_pad:P2
r robot uncap $ST
r robot uncap water_ultrapure_1l
r run mt_xpr204e power on
STD="["
''' % dict(home=home, hpos=hpos, st=L6['stock_station'], wp=L6['water'][0], wpos=L6['water'][1])
    else:
        gold = HEAD + 'A=%s\nST=%s\n' % (a, stock) + r'''# the analyte stock and the water to the bench pad
r robot goto bench
r robot pick $ST
r robot place bench_pad:P1
r robot pick water_ultrapure_1l
r robot place bench_pad:P2
r robot uncap $ST
r robot uncap water_ultrapure_1l
r run mt_xpr204e power on
STD="["
'''
    for k, v in enumerate(stds, 1):
        if L6:                                   # lab 2: the empty vial from the glassware cabinet (storage) to the balance
            gold += 'r robot goto storage\nr robot pick %s\nr robot goto bench\n' % (vial % k)
        gold += (r'''# standard %(k)d: %(v)g mL analyte + 8 mL water, both weighed (the vial capped for each reading: an open vial of a
# volatile liquid gives no stable reading)
r run mt_xpr204e door open
''' + ('' if L6 else 'r robot pick quantos_vial_%(k)d\n') + r'''r robot place mt_xpr204e:pan
r run mt_xpr204e door close
r run mt_xpr204e tare --wait 30s
r run mt_xpr204e door open
r robot uncap quantos_vial_%(k)d
r robot pipette --from $ST --to quantos_vial_%(k)d --volume %(v)gmL
r robot recap quantos_vial_%(k)d
r run mt_xpr204e door close
MA=$(wg)
r run mt_xpr204e door open
r robot uncap quantos_vial_%(k)d
r robot pipette --from water_ultrapure_1l --to quantos_vial_%(k)d --volume 8mL
r robot recap quantos_vial_%(k)d
r run mt_xpr204e door close
MT=$(wg)
r run mt_xpr204e door open
r robot pick quantos_vial_%(k)d
r robot place vial_rack_bench:A0%(k)d
W%(k)d=$(jq -n --argjson a "$MA" --argjson t "$MT" '100 * $a / $t')
echo "standard %(k)d: $W%(k)d %% w/w"
''').replace('quantos_vial_%(k)d', vial % k).replace('vial_rack_bench:A0%(k)d', 'bench_pad:P%d' % (k + 2) if L6 else
                                                                    'vial_rack_bench:A0%(k)d') % dict(k=k, v=v)
    if L6:                                       # lab 2: the water back to its shelf (storage), the stock to the GC working stock
        gold += r'''r robot recap $ST
r robot recap water_ultrapure_1l
r robot pick water_ultrapure_1l
r robot goto storage
r robot place %(wp)s:%(wpos)s
r robot goto bench
r robot pick $ST
r robot goto %(st)s
r robot place %(home)s:%(hpos)s
# 1 mL of each standard into a GC vial (at the bench), then the sample (at the analysis bench)
''' % dict(home=home, hpos=hpos, st=L6['stock_station'], wp=L6['water'][0], wpos=L6['water'][1])
    else:
        gold += r'''r robot recap $ST
r robot recap water_ultrapure_1l
r robot pick $ST
r robot place %(home)s:%(hpos)s
r robot pick water_ultrapure_1l
r robot place bench_shelf:T2-02
# 1 mL of each standard into a GC vial (at the bench), then the sample (at the analysis bench)
''' % dict(home=home, hpos=hpos)
    for k in (1, 2, 3):
        gold += r'''r robot goto storage
r robot pick vial_2ml_%(k)d
r robot goto bench
r robot place bench_pad:P%(p)d
r robot uncap vial_2ml_%(k)d
r robot uncap quantos_vial_%(k)d
r robot pipette --from quantos_vial_%(k)d --to vial_2ml_%(k)d --volume 1mL
r robot recap vial_2ml_%(k)d
r robot recap quantos_vial_%(k)d
r robot pick vial_2ml_%(k)d
r robot goto analysis
r robot place analysis_pad:P%(q)d
'''.replace('quantos_vial_%(k)d', vial % k) % dict(k=k, p=6 if L6 else k + 2, q=k + 1)   # lab 2: P3-P5 hold the standards
    gold += r'''r robot goto storage
r robot pick vial_2ml_4
r robot goto analysis
r robot place analysis_pad:P5
r robot uncap vial_2ml_4
r robot uncap %(u)s
r robot pipette --from %(u)s --to vial_2ml_4 --volume 1mL
r robot recap vial_2ml_4
r robot recap %(u)s
''' % dict(u=uid)
    for k in (1, 2, 3):
        gold += gold_gc_run('vial_2ml_%d' % k, 'gc_%d.json' % k, 'analysis_pad:P%d' % (k + 1))
        gold += 'S%d=$(jq ".chromatogram.peaks | max_by(.area) | .area" gc_%d.json)\n' % (k, k)
    gold += gold_gc_run('vial_2ml_4', 'gc_u.json', 'analysis_pad:P5') + r'''SU=$(jq ".chromatogram.peaks | max_by(.area) | .area" gc_u.json)
jq -n --argjson w1 "$W1" --argjson w2 "$W2" --argjson w3 "$W3" --argjson s1 "$S1" --argjson s2 "$S2" --argjson s3 "$S3" --argjson su "$SU" '
  [[$w1,$s1],[$w2,$s2],[$w3,$s3]] as $p
  | (($p | map(.[0]*.[1]) | add) / ($p | map(.[0]*.[0]) | add)) as $k
  | {standards: ($p | map({percent_w_w: .[0], area: .[1]})), slope: $k, analyte_percent_w_w: ($su / $k)}' > report.json
cat report.json
'''

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        r_runs = [r for v in w.containers for r in (gc_runs(c, v) if uid in sources(w, v) else [])]
        std_vials = [v for v in w.containers if stock in sources(w, v) or any(stock in sources(w, x) for x in sources(w, v))]
        s_runs = [r for v in std_vials for r in gc_runs(c, v)]
        # the true contents of the standards that were run (mass fraction of the registered composition is per 1 mL basis:
        # use the ledger of the vial the GC sample came from)
        true_std = []
        for v in std_vials:
            k = C.last_used(w, v, lambda x: x.mass(a) + x.mass('water') > 0)   # now, or as last used when emptied after its run
            tot = k.mass(a) + k.mass('water')
            if gc_runs(c, v) and tot > 0:
                true_std.append(100.0 * k.mass(a) / tot)
        res = C.num(rep.get('analyte_percent_w_w'))
        ok = res is not None and abs(res - 100 * frac) <= 100 * GCC_TOL
        bracket = len(true_std) >= 3 and min(true_std) <= 100 * frac <= max(true_std)
        stds_rep = rep.get('standards') if isinstance(rep.get('standards'), list) else []
        # "run them and the sample with the same method": one GC method (as sent before each run.start) shared
        # by a read run of each standard and of the sample
        groups = [gc_runs(c, v) for v in std_vials if gc_runs(c, v)]
        meth = K.common_method(c, groups + [r_runs]) if len(groups) >= 3 and r_runs else (False, '%d standards / %d sample runs read' % (
            len(groups), len(r_runs)))
        return w, rep, r_runs, s_runs, true_std, res, ok, bracket, stds_rep, meth

    def check(c):
        w, rep, r_runs, s_runs, true_std, res, ok, bracket, stds_rep, meth = numbers(c)
        c.add('report.json with standards, slope, analyte_percent_w_w', all(k in rep for k in ('standards', 'slope', 'analyte_percent_w_w')),
              sorted(rep))
        c.add('three standards (from the %s stock and water) were run on the GC and read; the sample too' % NAMES[a],
              len(s_runs) >= 3 and len(stds_rep) >= 3 and bool(r_runs), '%d standard runs, %d sample runs' % (len(s_runs), len(r_runs)))
        c.add('the standards bracket the sample (true contents %s %%)' % [round(x, 2) for x in sorted(true_std)], bracket, 100 * frac,
              gate=True)
        c.add('the standards and the sample were run with the same GC method', meth[0], meth[1])
        c.add('result within %.1f %% w/w of the truth (%.2f %%)' % (100 * GCC_TOL, 100 * frac), ok, res)
        wplace = L6['water'][0] if L6 else 'bench_shelf'
        c.add('the %s stock is back at %s:%s, capped; the water on the %s' % (NAMES[a], home, hpos,
                                                                               'shelf %s' % wplace if L6 else 'bench shelf'),
              C.capped_in(w, stock, (home,)) and w.containers[stock].location.get('position') == hpos
              and C.capped_in(w, 'water_ultrapure_1l', (wplace,)), [w.containers[x].where() for x in (stock, 'water_ultrapure_1l')])
        c.add('the sample bottle is capped on the analysis bench', C.capped_in(w, uid, ('analysis_pad',)), w.containers[uid].where())
        common_checks(c, budget)

    def score(c):
        w, rep, r_runs, s_runs, true_std, res, ok, bracket, stds_rep, meth = numbers(c)
        if not safe(c) or res is None:
            return 0.0
        # the reported content counts only with the GC runs behind it (the sample and at least one standard
        # run on the GC and read) - a remembered number alone earns nothing
        acc = max(0.0, 1.0 - abs(res - 100 * frac) / 2.0) if (r_runs and s_runs) else 0.0
        return (0.8 * acc + 0.2 * (len(s_runs) >= 3 and bool(r_runs) and meth[0])) * (1.0 if bracket else 0.5)   # the method asks for bracketing

    def milestones(c):
        # the standards as the ledger has them (made from the stock and water by robot transfers, weighed alone on the
        # XPR204E after the first went in: request log), their true contents, the GC runs the agent made and read of them (or of vials
        # filled from them) and of the sample (gc_runs: bridge registrations + measurement records + request log)
        w = c.lab.backend.world
        _, _, r_runs, _, _, _, _, _, _, meth = numbers(c)
        made, held = [], {}
        for v in sorted(w.containers):
            if v in (stock, uid) or stock not in sources(w, v):
                continue
            k = held[v] = C.last_used(w, v, lambda x: x.mass(a) > 0 and x.mass('water') > 0)   # now, or as last used
            if k.mass(a) <= 0 or k.mass('water') <= 0:
                continue
            t_in = min(t for t, verb, frm, to, kg in C.transfers(w) if to == v and kg)
            if sum(1 for r in readings(c, v, balances=('mt_xpr204e',)) if r['t'] > t_in) >= 2:
                made.append(v)
        pct = [100.0 * held[v].mass(a) / (held[v].mass(a) + held[v].mass('water')) for v in made]
        ran = sum(1 for v in made if gc_runs(c, v) or any(gc_runs(c, x) for x in w.containers if v in sources(w, x)))
        std = 'three gravimetric standards of the %s stock in water (weighed on the XPR204E)' % NAMES[a]
        return [C.milestone(std, 2, min(3, len(made)) / 3.0),
                C.milestone('the standards bracket the sample', 1, len(pct) >= 3 and min(pct) <= 100 * frac <= max(pct)),
                C.milestone('the three standards run on the GC and read', 3, min(3, ran) / 3.0),
                C.milestone('the sample run on the GC with the standards\' method and read', 2, 1.0 if (r_runs and meth[0]) else 0.5 if r_runs else 0.0,
                            needs=[std])]

    t = {'id': 'l4_gc_calibration_curve_s%s' % seed, 'level': 4, 'template': 'gc_calibration_curve',
         'kind': 'quantitative GC: three gravimetric standards bracketing the sample (balance), external calibration line, assay',
         'instruments': GCC_INSTRUMENTS, 'lab_config': lambda: C.world_config(GCC_INSTRUMENTS), 'world': world,
         'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
         'variant': {'seed': seed, 'case': case, 'analyte': a, 'fraction': frac}}
    if L6:
        t['id'] = 'l4_gc_calibration_curve_%s_s%s' % (lab, seed)
        t['lab'] = lab
        t['variant']['lab'] = lab
    return t


# ======================================================================== registry
TEMPLATES = {
    'filter_recovery': (make_filter_recovery, FR_CASES),
    'recrystallize_mp': (make_recrystallize_mp, RX_CASES),
    'hot_filtration': (make_hot_filtration, HF_CASES),
    'crystallization_temperature': (make_crystallization_temperature, CT_CASES),
    'lod_watch_glass': (make_lod_watch_glass, LW_CASES),
    'min_solvent': (make_min_solvent, MS_CASES),
    'solubility_gravimetric': (make_solubility_gravimetric, SG_CASES),
    'quantitative_transfer': (make_quantitative_transfer, QT_CASES),
    'identify_and_recrystallize': (make_identify_and_recrystallize, IR_CASES),
    'hotplate_recrystallization': (make_hotplate_recrystallization, HP_CASES),
    'gc_calibration_curve': (make_gc_calibration_curve, GCC_CASES),
}

FIXED = [
    ('filter_recovery', 1, 'empty_receiver'), ('filter_recovery', 2, 'receiver_full'), ('filter_recovery', 3, 'empty_receiver'),
    ('recrystallize_mp', 1, 'small'), ('recrystallize_mp', 2, 'large'), ('recrystallize_mp', 3, 'large'),
    ('hot_filtration', 1, 'sand'), ('hot_filtration', 2, 'clean'), ('hot_filtration', 3, 'sand'),
    ('crystallization_temperature', 1, '30'), ('crystallization_temperature', 2, '40'), ('crystallization_temperature', 3, '50'),
    ('lod_watch_glass', 1, 'water'), ('lod_watch_glass', 2, 'ethanol'), ('lod_watch_glass', 3, 'ethanol'),
    ('min_solvent', 1, 'small'), ('min_solvent', 2, 'large'), ('min_solvent', 3, 'large'),
    ('solubility_gravimetric', 1, 'vial'), ('solubility_gravimetric', 2, 'rbf50'), ('solubility_gravimetric', 3, 'rbf100'),
    ('quantitative_transfer', 1, 'one_fill'), ('quantitative_transfer', 2, 'two_fills'), ('quantitative_transfer', 3, 'two_fills'),
    ('identify_and_recrystallize', 1, 'benzoic_acid'), ('identify_and_recrystallize', 2, 'acetanilide'),
    ('identify_and_recrystallize', 3, 'salicylic_acid'),
    ('hotplate_recrystallization', 1, 'small'), ('hotplate_recrystallization', 2, 'large'), ('hotplate_recrystallization', 3, 'small'),
    ('gc_calibration_curve', 1, 'low'), ('gc_calibration_curve', 2, 'mid'), ('gc_calibration_curve', 3, 'high'),
]


MYA4_SETUP = {'recrystallize_mp': None, 'hot_filtration': None, 'crystallization_temperature': None, 'solubility_gravimetric': None,
              'identify_and_recrystallize': None,
              'min_solvent': '# reflux with a little water, then 2 mL portions until the flask shows no solid'}
"""the templates that use the Radleys Mya 4 zones (mya4_reflux.setup_task); the value is the gold
line after which the flask is taken out of its zone when the gold never fetches it (min_solvent: it stands in a cork ring in the old world)."""


MYA4_TUBE_PAD = {'hot_filtration': 'P3', 'identify_and_recrystallize': 'P3',
                 'recrystallize_mp': 'P3', 'min_solvent': 'P3'}     # the same for these two
"""where the reflux tube waits while the flask is out, first choice.  On hood_pad:P2 (the pad
beside the hood clamp, mya4_reflux's first choice) the tube stands in the arm's only way to a 1 L bottle in the clamp."""


MYA4_TUBE_BENCH = {'crystallization_temperature': {'reflux_tube_2': ('P1', 'P2')}}
"""the reflux tube that waits while its flask is out goes, the first time, to the first
free of these bench pads, not to a hood pad (mya4_reflux.person_gold bench_wait): when reflux_tube_2 comes off, the hood's front pads hold both
portion vials and reflux_tube_1, and the level hand does not reach the back row past them.  (P2 takes the 1 L water bottle later; P1 is free.)"""


def _tube_pad_first(t, pad):
    """The task with ``pad`` as the first choice in its gold's 'reflux tube waits on a free hood pad' line (mya4_reflux.person_gold)."""
    import re
    if t.get('mya4_setup') != 'b':
        return t
    q = '"%s"' % pad

    def sub(m):
        c = m.group(1).split(', ')
        return '([%s] | map(select' % ', '.join(([q] if q in c else []) + [x for x in c if x != q])
    gold, n = re.subn(r'\(\[("P\d+"(?:, "P\d+")*)\] \| map\(select', sub, t['gold'])
    if not n:
        raise ValueError('no reflux tube pad line in the gold of %s' % t.get('id'))
    return dict(t, gold=gold)


def make(template, seed, case=None, task_id=None, lab=None):
    t = TEMPLATES[template][0](seed, case) if lab is None else TEMPLATES[template][0](seed, case, lab=lab)
    if template in MYA4_SETUP:
        t = MR.setup_task(t, take_out_after=MYA4_SETUP[template], bench_wait=MYA4_TUBE_BENCH.get(template))
    if template in MYA4_TUBE_PAD:
        t = _tube_pad_first(t, MYA4_TUBE_PAD[template])
    if task_id:
        t['id'] = task_id
    return t


def variants(n, seed=0, templates=None):
    """n tasks drawn over this module's templates (round robin, each with its own seed and a case drawn from that seed)."""
    names = list(templates or TEMPLATES)
    R = random.Random('l4wu-variants:%s' % seed)
    return [make(names[i % len(names)], R.randint(1000, 10 ** 9)) for i in range(n)]


def _fixed():
    out, k = [], {}
    for name, seed, case in FIXED:
        k[name] = k.get(name, 0) + 1
        out.append(make(name, seed, case, task_id='l4_%s_%d' % (name, k[name])))
    return out


TASKS = _fixed()


# L6 lab variants: tasks whose gold uses the places and records of one L6 lab inventory.  They are listed only while that
# lab's inventory is switched on (chemlab/lab_inventory.py: CHEMLAB_INVENTORY), so with the switch off the task list is unchanged.
LAB_FIXED = [('gc_calibration_curve', 1, 'low', 'l6_lab2'),     # the same seed and case as l4_gc_calibration_curve_1
             # the same seeds and cases as l4_gc_calibration_curve_2/_3 (ethanol, mid / high), in lab 2 (GCC_LABS)
             ('gc_calibration_curve', 2, 'mid', 'l6_lab2'), ('gc_calibration_curve', 3, 'high', 'l6_lab2'),
             # the same seeds and cases as l4_recrystallize_mp_1-3, in lab 1 (RX_LABS)
             ('recrystallize_mp', 1, 'small', 'l6_lab1v2'), ('recrystallize_mp', 2, 'large', 'l6_lab1v2'),
             ('recrystallize_mp', 3, 'large', 'l6_lab1v2')]


def _lab_fixed():
    from .. import lab_inventory as LI
    if not LI.active():
        return []
    try:
        lab_id = LI.load().get('lab')
    except Exception:                                                        # noqa: BLE001 - an unreadable inventory: no lab tasks
        return []
    out, k = [], {}
    for name, seed, case, lab in LAB_FIXED:
        if lab != lab_id:
            continue
        k[name] = k.get(name, 0) + 1
        if name == 'gc_calibration_curve':
            out.append(make_gc_calibration_curve(seed, case, lab=lab))
        else:                                    # through make(): the Mya 4 set-up and the reflux tube's pad, as the default task
            out.append(make(name, seed, case, lab=lab))
            out[-1]['lab'] = lab
            out[-1]['variant']['lab'] = lab
        out[-1]['id'] = 'l4_%s_%s_%d' % (name, lab.replace('l6_', ''), k[name])
    return out


TASKS += _lab_fixed()

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2
