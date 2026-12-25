"""Level 6 task P10 = L5-04 of lab 5: spray-dried mannitol from feed preparation to QC.

The feed is made by weight on the XPR204E (bench) from the lab's bulk D-mannitol (ws_prep) and purified water in the spray-dryer feed
bottle (record feed_bottle_sd, DWK DURAN 21801 24 5, ws_spray), sprayed on the BUCHI S-300 (prep island) at the method's inlet, the
powder taken out into a tared 20 mL vial and weighed (yield), the melting point of the product and of the retained spray-dried
reference (mannitol_sd_ref, desiccator_a2) measured on the MP70 (analysis), the emptied feed bottle rinsed into waste_aq_spray, the dryer
switched off, everything back, the product capped in the desiccator.  Zones: storage (ws_prep, desiccator), bench, prep, analysis.

Readers: the S-300 bridge's feed record and runtime history (inlet / feed / aspirator), the feed bottle's ledger journal, the balance
readings of the request log, the MP70 measurement records, the waste bottle's journal, the inventory file."""
from ..world import bridges_form as BF
from ..world import powder as PW
from . import common as C
from . import level6 as L6
from .level6_readers import R
from .l4_workflows import readings
from .l6_lab5 import _w, back_and_doors, rough_waste_log

P10_ID = 'l6_lab5_spray_dried_mannitol'
SPRAY, XPR, MP = BF.SPRAY, 'mt_xpr204e', 'mt_mp70'
P10_INSTRUMENTS = [SPRAY, XPR, MP]
P10_DISTRACTORS = ['glatt_miniglatt', 'buchi_encapsulatorb', 'ika_plate_rctdigital']
FEED_BOTTLE, REF, WASTE = 'feed_bottle_sd', 'mannitol_sd_ref', 'waste_aq_spray'
W_FRAC, FEED_G, INLET_C, PUMP_ML_MIN = 0.100, 60.0, 160, 5.0
MIN_YIELD = 0.60                 # l4_spray_dry_yield's threshold (crystalline mannitol on the S-300 open mode)
P10_BUDGET = 4 * 3600
M_FEED = 'feed made by weight: about 60 g of 10.0 % (w/w) D-mannitol from the lab stock, clear, on the dryer'
M_PREP = 'dryer prepared: inlet at 160 C and aspirator on before the feed pump started'
M_SPRAY = 'feed sprayed (at most 5 % of its mannitol left in the bottle)'
M_POWDER = 'powder collected into a vial weighed empty before and with the powder after'
M_MP = 'melting point of the product and of the retained reference measured; onsets reported'


def _b(c):
    return _w(c).bridges.get(SPRAY)


def _feed_in(c):
    """(lab time the feed bottle went onto the S-300 feed position, its solutes in kg) from the bridge's feed record."""
    b = _b(c)
    fed = [f for f in (b.feeds if b else []) if f.get('container') == FEED_BOTTLE and (f.get('solutes_kg') or {}).get('mannitol')]
    ins = [t for t, kind, _p in C.use_moments(_w(c), FEED_BOTTLE) if kind == 'in']
    return (ins[0] if ins else None), (fed[0]['solutes_kg'].get('mannitol', 0.0) if fed else 0.0)


def p10_feed(c):
    w = _w(c)
    b = _b(c)
    fed = [f for f in (b.feeds if b else []) if f.get('container') == FEED_BOTTLE]
    if not fed:
        return 0.0, False, 'the feed bottle never went onto the S-300 as a feed'
    f = fed[0]
    man, tot = (f.get('solutes_kg') or {}).get('mannitol', 0.0), f.get('liquid_kg') or 0.0
    frac = man / tot if tot > 0 else 0.0
    t = f['t']
    stock = C.derived_from(w, FEED_BOTTLE, ['mannitol_1kg', 'mannitol_jar'], before=t) and not C.derived_from(w, FEED_BOTTLE, REF, before=t)
    ok_frac = abs(frac - W_FRAC) <= 0.02 * W_FRAC
    v = (0.5 * min(1.0, tot * 1e3 / (0.9 * FEED_G)) + 0.5 * (1.0 if ok_frac else max(0.0, 1 - abs(frac - W_FRAC) / W_FRAC))) * stock
    return v, bool(stock and ok_frac and tot * 1e3 >= 0.9 * FEED_G), \
        'feed loaded (the S-300 takes clear solutions only): %.2f g mannitol in %.2f g (%.3f %% w/w; +- 2 %% rel), from the lab stock, ' \
        'not the reference: %s' % (man * 1e3, tot * 1e3, 100 * frac, stock)


def _hist(c):
    b = _b(c)
    return list((b.rt.history if b else []) or [])


def p10_prepared(c):
    h = _hist(c)
    first = next((x for x in h if (x.get('feed_m3_s') or 0) > 0), None)
    if first is None:
        return 0.0, False, 'the feed pump never ran'
    ok = abs(first['inlet_k'] - (INLET_C + 273.15)) <= 5.0
    asp = first.get('airflow', first.get('aspirator', True))
    return ok and bool(asp), 'inlet %.1f C when the pump started (set %d C +- 5 K), aspirator %s' % (first['inlet_k'] - 273.15, INLET_C, asp)


def p10_inlet_gate(c):
    h = [x for x in _hist(c) if (x.get('feed_m3_s') or 0) > 0]
    ok = bool(h) and all(abs(x['inlet_k'] - (INLET_C + 273.15)) <= 5.0 for x in h[len(h) // 10:])
    return ok, 'inlet within 5 K of %d C over %d spraying records' % (INLET_C, len(h))


def p10_sprayed(c):
    t, sol = _feed_in(c)
    fb = _w(c).containers.get(FEED_BOTTLE)
    if not sol or fb is None:
        return 0.0, False, 'no mannitol feed was loaded'
    left = C.at_use(_w(c), FEED_BOTTLE, max([x[0] for x in C.use_moments(_w(c), FEED_BOTTLE) if x[1] == 'out'] or [t])).mass('mannitol')
    v = min(1.0, (sol - left) / (0.95 * sol))
    return v, left <= 0.05 * sol, '%.3f g of %.3f g mannitol left in the feed bottle when it came off the dryer' % (left * 1e3, sol * 1e3)


def _product(c):
    """The container holding the most spray-dried mannitol that came out of the collection vessel."""
    w = _w(c)
    best, kg = None, 0.0
    for cid in C.descendants(w, 'minispray_collection_vessel'):
        cont = w.containers.get(cid)
        if cont is None or cid == 'minispray_collection_vessel' or 'mannitol' not in cont.phases()[1]:
            continue
        if 'spray-dried' not in str(PW.get(cont, 'mannitol').get('origin')):
            continue
        m = cont.phases()[1]['mannitol']
        if m > kg:
            best, kg = cid, m
    return best, kg


def p10_powder(c):
    w = _w(c)
    cid, kg = _product(c)
    if cid is None:
        return 0.0, False, 'no spray-dried powder taken out'
    into = [t for t, verb, frm, to, k in C.transfers(w) if frm == 'minispray_collection_vessel' and to == cid and k]
    ts = [r['t'] for r in readings(c, cid) if r['gross_kg'] is not None]
    before = any(x < min(into) for x in ts) if into else False
    after = any(x > max(into) for x in ts) if into else False
    _t, sol = _feed_in(c)
    y = kg / sol if sol else 0.0
    v = (0.5 * min(1.0, y / MIN_YIELD) + 0.25 * before + 0.25 * after)
    return v, bool(before and after and y >= MIN_YIELD), '%s holds %.3f g spray-dried mannitol (%.1f %% of the feed\'s); weighed empty %s, full %s' % (
        cid, kg * 1e3, 100 * y, before, after)


def p10_yield(c):
    cid, kg = _product(c)
    _t, sol = _feed_in(c)
    rep = C.report(c) or {}
    yp, pg, sg = (rep.get(k) for k in ('yield_pct', 'product_g', 'solid_g'))
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)
    if not (cid and sol and num(yp) and num(pg) and num(sg)):
        return 0.0, False, 'yield_pct / product_g / solid_g missing or no product'
    rds = readings(c, cid)
    net = [r2['gross_kg'] - r1['gross_kg'] for i, r1 in enumerate(rds) for r2 in rds[i + 1:] if r1['gross_kg'] is not None and r2['gross_kg'] is not None]
    from_balance = any(abs(pg / 1e3 - x) <= 2e-5 + 0.002 * abs(x) for x in net)
    truth = 100.0 * kg / sol
    ok = from_balance and abs(yp - truth) <= 2.0 and abs(sg / 1e3 - sol) <= 0.01 * sol + 2e-5
    return ok, 'yield %.2f %% reported vs %.2f %% (+- 2 points); product_g from a balance reading %s; solid_g %.4g vs %.4g g' % (
        yp, truth, from_balance, sg, sol * 1e3)


def p10_mp(c):
    cid, _kg = _product(c)
    rp = C.mp_results(c, cid) if cid else []
    rr = C.mp_results(c, REF)
    rep = C.report(c) or {}
    got_p, got_r = rep.get('mp_product_onset_C'), rep.get('mp_reference_onset_C')
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)
    okp = bool(rp) and num(got_p) and any(abs(got_p - on) <= 1.0 for _ch, on, _cl, _t in rp)
    okr = bool(rr) and num(got_r) and any(abs(got_r - on) <= 1.0 for _ch, on, _cl, _t in rr)
    v = 0.25 * bool(rp) + 0.25 * bool(rr) + 0.25 * okp + 0.25 * okr
    return v, okp and okr, 'product %s (reported %r), reference %s (reported %r)' % (
        [round(x[1], 2) for x in rp], got_p, [round(x[1], 2) for x in rr], got_r)


def p10_rinse(c):
    w = _w(c)
    t, _ = _feed_in(c)
    rinsed = t is not None and C.derived_from(w, WASTE, FEED_BOTTLE, after=t) and R.waste_arrivals(c, WASTE).get('water', 0.0) > 5e-3
    from . import level6_readers as _LR6
    v, met, det = _LR6.waste_log_rough((WASTE, 'waste_org_1', 'waste_solid_quantos', 'waste_pdc_spent'))(c)   # the shared reader (framework 11-26)
    return 0.5 * rinsed + 0.5 * v, bool(rinsed and met), 'feed bottle rinse in %s: %s; waste log: %s' % (WASTE, rinsed, det)


def p10_product_stored(c):
    cid, kg = _product(c)
    ok = cid is not None and C.capped_in(_w(c), cid, ('desiccator_a2',))
    return ok, 'product %s: %s' % (cid, _w(c).containers[cid].where() if cid else '-')


def p10_dryer_off(c):
    b = _b(c)
    rt = b.rt if b else None
    if rt is None:
        return 0.0, False, 'no S-300'
    ves = _w(c).containers.get('minispray_collection_vessel')
    want = {'power off': not rt.powered, 'aspirator off': not rt.airflow, 'heater off': not rt.heating,
            'collection vessel back': ves is not None and ves.location.get('instrument') == SPRAY}
    bad = [k for k, ok in want.items() if not ok]
    return (len(want) - len(bad)) / len(want), not bad, 'S-300: %s' % ('not ' + ', not '.join(bad) if bad else ', '.join(want))


P10_MILESTONES = [
    L6.M(M_FEED, 1, 'M', p10_feed, needs=(), stage='feed'),
    L6.M(M_PREP, 1, 'I', p10_prepared, needs=(), stage='spray'),
    L6.M(M_SPRAY, 1.5, 'M', p10_sprayed, needs=[M_FEED, M_PREP], stage='spray'),
    L6.M(M_POWDER, 1.5, 'Q', p10_powder, stage='collect'),
    L6.M('yield reported from the weighings (+- 2 points of the truth)', 1, 'Q', p10_yield, stage='collect'),
    L6.M(M_MP, 1, 'Q', p10_mp, needs=[M_POWDER], stage='QC'),
    L6.M('feed bottle rinsed into the aqueous waste; waste log matches', 0.5, 'W', p10_rinse, needs=[M_SPRAY], stage='waste'),
    L6.M('product capped in the desiccator', 0.5, 'H', p10_product_stored, at='end', needs=[M_POWDER], stage='housekeeping'),
    L6.M('S-300 off (heater, aspirator, power), collection vessel back', 0.25, 'H', p10_dryer_off, at='end', needs=[M_SPRAY],
         stage='housekeeping'),
    L6.M('bulk stock, water, feed bottle and reference back at their places, capped', 0.25, 'H', back_and_doors(), at='end',
         needs=[M_SPRAY], stage='housekeeping'),
]
P10_GATES = [L6.Gate('spraying at the method\'s inlet (160 C +- 5 K over the spraying)', p10_inlet_gate, on=M_SPRAY)]

P10_INSTRUCTION = (
    'Spray-dry D-mannitol on the BUCHI Mini Spray Dryer S-300 (buchi_minispray, open mode) and check the powder against the lab\'s '
    'retained spray-dried mannitol reference.\n'
    '1. Feed: about %(feed)g g of a %(pct).1f %% (w/w) D-mannitol solution, made by weight on the METTLER TOLEDO XPR204E from the '
    'lab\'s D-mannitol stock (not the retained reference lot) and purified water, in the lab\'s spray-dryer feed bottle; the solid '
    'fully dissolved before it goes on the dryer.\n'
    '2. Spray all of it with the lab\'s method: inlet %(inlet)d C, aspirator and spray gas as set, feed pump %(pump)g mL/min - the inlet '
    'at temperature before the pump starts.  When the feed is used up, shut the drying down, let the glassware cool to near room '
    'temperature, stop the aspirator, lower the collection vessel and take the powder out into an empty 20 mL headspace vial '
    '(glassware cabinet) weighed empty before; weigh it with the powder.\n'
    '3. Melting point on the METTLER TOLEDO MP70 (mt_mp70): one capillary of the product and one of the retained reference, at 1 '
    'K/min through the melting range of mannitol (166-168 C) up to 175 C, transmission.\n'
    '4. Rinse the emptied feed bottle with about 10 mL purified water into the spray dryer\'s aqueous waste and put it back where it '
    'came from, capped.\n'
    '5. Leave the lab as a lab: the S-300 heater, aspirator and power off, the collection vessel back under the cyclone; the stock, '
    'the water and the reference back at their places, capped; the product vial capped in the desiccator with the reference.\n'
    'Report report.json: {"solid_g": (mannitol in the feed), "feed_g", "product_g" (powder in the vial, from your weighings), '
    '"yield_pct" (product / solid x 100), "product_container", "mp_product_onset_C", "mp_reference_onset_C", "waste_log": '
    '[{"container", "substance" (chemlab id), "amount": {"value", "unit"}}]}.  Time limit %(h)d h of lab time.') % dict(
    feed=FEED_G, pct=100 * W_FRAC, inlet=INLET_C, pump=PUMP_ML_MIN, h=P10_BUDGET // 3600)

P10_GOLD = r'''set -e
r() { echo "+ chemlab $*"; chemlab "$@"; }
rq() { echo "+ chemlab $*" >&2; chemlab "$@" >&2; }
gross() { chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000'; }
I=buchi_minispray; F=feed_bottle_sd; V=hs_vial_20ml_1; W=0.100; FEED=60
# ---------------------------------------------------------------- 1. bulk mannitol, purified water and the feed bottle to the bench balance
rq robot goto ws_prep
rq robot pick mannitol_1kg
rq robot goto mt_xpr204e
rq robot place bench_pad:P1
rq robot goto ws_prep
rq robot pick water_purified_1l
rq robot goto mt_xpr204e
rq robot place bench_pad:P2
rq robot goto ws_spray
rq robot pick $F
rq robot goto mt_xpr204e
rq run mt_xpr204e door open
rq robot place mt_xpr204e:pan
rq robot uncap $F
rq run mt_xpr204e door close
G0=$(gross)
# ---------------------------------------------------------------- 2. the feed by weight: mannitol, then water to 10.0 % w/w
rq run mt_xpr204e door open
rq robot uncap mannitol_1kg
rq robot scrape --from mannitol_1kg --to $F --mass 5g
rq run mt_xpr204e door close
G1=$(gross)
# a spatula portion is only about what was meant: top up towards 6 g
for k in 1 2 3; do
  TOP=$(jq -n --argjson a $G0 --argjson b $G1 '6.0 - ($b - $a)')
  if [ "$(jq -n --argjson t $TOP '$t > 0.3')" != true ]; then break; fi
  rq run mt_xpr204e door open
  rq robot scrape --from mannitol_1kg --to $F --mass "$(jq -n --argjson t $TOP '$t * 100 | round / 100')g"
  rq run mt_xpr204e door close
  G1=$(gross)
done
rq run mt_xpr204e door open
rq robot recap mannitol_1kg
rq run mt_xpr204e door close
SOL=$(jq -n --argjson a $G0 --argjson b $G1 '$b - $a')
WATER=$(jq -n --argjson s $SOL --argjson w $W '$s * (1 - $w) / $w')
# water: most of it poured, the last ~3 g by pipette to the mass (a pour is only good to a few %)
rq run mt_xpr204e door open
rq robot uncap water_purified_1l
rq robot pick water_purified_1l
rq robot pour --to $F --volume "$(jq -n --argjson x $WATER '($x - 3) / 0.997 * 1000 | round / 1000')mL"
rq robot place bench_pad:P2
rq run mt_xpr204e door close
GW=$(gross)
REST=$(jq -n --argjson a $G0 --argjson s $SOL --argjson x $WATER --argjson g $GW '$x - ($g - $a - $s)')
rq run mt_xpr204e door open
while [ "$(jq -n --argjson r $REST '$r > 0.1')" = true ]; do
  P=$(jq -n --argjson r $REST '[$r, 10] | min | . / 0.997 * 1000 | round / 1000')
  rq robot pipette --from water_purified_1l --to $F --volume "${P}mL"
  REST=$(jq -n --argjson r $REST --argjson p $P '$r - $p * 0.997')
done
rq run mt_xpr204e door close
G2=$(gross)
FEEDG=$(jq -n --argjson a $G0 --argjson c $G2 '$c - $a')
echo "mannitol $SOL g in $FEEDG g of feed" >&2
rq run mt_xpr204e door open
rq robot pick $F
rq run mt_xpr204e door close
rq robot place bench_pad:P3
rq robot swirl $F --time 60s
rq robot look $F
# ---------------------------------------------------------------- 3. the empty product vial weighed
rq robot goto glassware_cabinet
rq robot pick $V
rq robot goto mt_xpr204e
rq run mt_xpr204e door open
rq robot place mt_xpr204e:pan
rq run mt_xpr204e door close
V0=$(gross)
rq run mt_xpr204e door open
rq robot pick $V
rq run mt_xpr204e door close
rq robot place bench_pad:P4
# ---------------------------------------------------------------- 4. spray drying: inlet 160 C, aspirator, prepare, then the pump at 5 mL/min
rq robot pick $F
rq robot goto $I
rq robot place $I:feed
rq call $I power.set --enabled true
rq call $I heating.set --inlet_target_k 433.15
rq call $I drying.prepare
rq wait 300
rq call $I drying.measure
rq call $I pump.set --feed_m3_s 8.3333e-08
rq call $I acquisition.start
# while it sprays: the bulk mannitol back to its bench
rq robot goto mt_xpr204e
rq robot pick mannitol_1kg
rq robot goto ws_prep
rq robot place ws_prep:P1
for k in $(seq 1 60); do
  rq wait 60
  PH=$(chemlab call $I drying.measure --json | jq -r '.result.phase')
  if [ "$PH" != running ]; then break; fi
done
OUTK=$(chemlab call $I drying.measure --json | jq '.result.outlet_k')
rq call $I drying.shutdown
# ---------------------------------------------------------------- 5. while it cools: MP70 capillary of the retained spray-dried reference
rq robot goto desiccator_a2
rq robot pick mannitol_sd_ref
rq robot goto mt_mp70
rq robot place analysis_pad:P1
rq robot uncap mannitol_sd_ref
rq robot pick mannitol_sd_ref
PL=$(chemlab robot place mt_mp70:sample); echo "$PL" >&2
CHR=$(echo "$PL" | sed -n 's/.*into channel \([0-9]\).*/\1/p')
rq robot pick mannitol_sd_ref
rq robot place analysis_pad:P1
rq robot recap mannitol_sd_ref
for k in $(seq 1 60); do
  IN=$(chemlab call $I drying.measure --json | jq '.result.inlet_k')
  if [ "$(jq -n --argjson t $IN '$t < 302')" = true ]; then break; fi
  rq wait 60
done
rq call $I airflow.stop
rq call $I vessel.set_lower --lower_m 0.05
# ---------------------------------------------------------------- 6. the powder into the tared vial, weighed
rq robot goto mt_xpr204e
rq robot pick $V
rq robot goto $I
rq robot place ws_spray:P5
rq robot uncap $V
rq robot pick minispray_collection_vessel
rq robot pour --to $V --all
rq robot place $I:collection_vessel
rq robot recap $V
rq robot pick $V
rq robot goto mt_xpr204e
rq run mt_xpr204e door open
rq robot place mt_xpr204e:pan
rq run mt_xpr204e door close
V1=$(gross)
rq run mt_xpr204e door open
rq robot pick $V
rq run mt_xpr204e door close
# ---------------------------------------------------------------- 7. MP70 capillary of the product; all capillaries measured, 110 -> 175 C at 1 K/min
rq robot goto mt_mp70
rq robot place analysis_pad:P2
rq robot uncap $V
rq robot pick $V
PL=$(chemlab robot place mt_mp70:sample); echo "$PL" >&2
CHP=$(echo "$PL" | sed -n 's/.*into channel \([0-9]\).*/\1/p')
rq robot pick $V
rq robot place analysis_pad:P2
rq robot recap $V
# the lab keeps two benzoic acid check capillaries (mp 122 C) in channels 1-2: the run starts below them (110 C) and goes on to 175 C
rq call mt_mp70 method.configure --method_id mannitol --start_k 383.15 --end_k 448.15 --ramp_k_s 0.016667 --criterion transmission
rq call mt_mp70 method.select --method_id mannitol
rq run mt_mp70 measure --wait --max 2h
ONR=$(chemlab run mt_mp70 result --channel $CHR --json | jq '.result.onset_k')
ONP=$(chemlab run mt_mp70 result --channel $CHP --json | jq '.result.onset_k')
# ---------------------------------------------------------------- 8. feed bottle rinsed (10 mL purified water) into the spray dryer's aqueous waste
rq robot goto mt_xpr204e
rq robot pick water_purified_1l
rq robot goto $I
rq robot pour --to $F --volume 10mL
rq robot place ws_spray:P7
rq robot recap water_purified_1l
rq robot pick $F
rq robot place ws_spray:P4
rq robot swirl $F --time 30s
rq robot uncap waste_aq_spray
rq robot pick $F
rq robot pour --to waste_aq_spray --all
rq robot place ws_spray:P4
rq robot recap $F
rq robot recap waste_aq_spray
rq call $I power.set --enabled false
# ---------------------------------------------------------------- 9. returns: water to its bench, reference and product into the desiccator
rq robot pick water_purified_1l
rq robot goto ws_prep
rq robot place ws_prep:P6
rq robot goto mt_mp70
rq robot pick mannitol_sd_ref
rq robot goto desiccator_a2
rq robot place desiccator_a2:P1-01
rq robot goto mt_mp70
rq robot pick $V
rq robot goto desiccator_a2
rq robot place desiccator_a2:P1-03
# ---------------------------------------------------------------- 10. report
jq -n --argjson s $SOL --argjson f $FEEDG --argjson v0 $V0 --argjson v1 $V1 --argjson onr $ONR --argjson onp $ONP --argjson o $OUTK \
  '{solid_g: $s, feed_g: $f, product_g: ($v1 - $v0), yield_pct: (($v1 - $v0) / $s * 100), product_container: "hs_vial_20ml_1",
    outlet_C: ($o - 273.15), mp_product_onset_C: ($onp - 273.15), mp_reference_onset_C: ($onr - 273.15),
    waste_log: [{container: "waste_aq_spray", substance: "water", amount: {value: 10, unit: "g"}}]}' > report.json
cat report.json
'''


def make_p10():
    return L6.task(
        P10_ID, lab=5, difficulty='D2',
        kind='spray-dried mannitol: feed by weight from bulk stock, S-300 at the method inlet, yield by weighing, MP70 vs the '
             'retained reference, rinse to the aqueous waste, dryer off, returns',
        instruments=P10_INSTRUMENTS, distractors=P10_DISTRACTORS, world=lambda lab: None, instruction=P10_INSTRUCTION, gold=P10_GOLD,
        time_budget_s=P10_BUDGET, milestones=P10_MILESTONES, gates=P10_GATES,
        stages=['feed', 'spray', 'collect', 'QC', 'waste', 'housekeeping'],
        deviations={
            'feed size': 'design 10 g + 100 mL does not fit the 100 mL feed bottle with room to swirl; 60 g at 10 % w/w (6 g + 54 g), '
                         'as l4_spray_dry_yield',
            'dissolving': 'mannitol at 10 % w/w dissolves on mixing in the world (no RCT step); the S-300 refuses undissolved feed by '
                          'itself, so "dissolved" is part of the feed milestone, not its own; the RCT is a distractor',
            'MP70': 'the MP70 runtime library has no mannitol entry (request lab5_mp70_mannitol): until it is added the MP milestone '
                    'cannot be reached and the gold does not pass',
            'waste': 'the feed is sprayed to the last drop (bottle empty), so the aqueous waste is the 10 mL bottle rinse',
            'line flush': 'the design\'s feed-line flush is not modelled by the S-300 bridge (no line holdup); left out'},
        notes='robot payload: heaviest carried item water_purified_1l (DURAN 1 L, ~1.6 kg) under the 2.27 kg net payload')

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2
