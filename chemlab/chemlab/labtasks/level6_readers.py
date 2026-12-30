"""Shared readers of the L6 tasks .

Import as ``from .level6_readers import R`` (``R`` is this module).  Two forms:
* plain functions of the checker ``c`` (and ids) that return facts: ``waste_arrivals(c, 'waste_aq_recryst')`` -> {sid: kg};
* factories in CamelCase-free lower case ending in a reader for ``level6.M`` / ``level6.Gate``: ``stock_back()`` returns
  fn(c) -> (v, met, detail).  Factories are listed under each section ("-> reader").

They read only the world's truth: the ledger journal, the robot's log, the gas network's log, bridge notes, the request log, the
evaluator views and the lab inventory FILE (chemlab/lab_inventory.load(): a record's own place, a waste bottle's stream and
max_fill_ml).  The report is read only where a value is compared with evidence (report section).  What already exists stays where it
is and is used from here, not copied: labtasks/common.py (vessel_at, use_moments, as_used, held, filled_as_used, at_use,
held_at_start, derived_from, descendants, measurements, measured_samples, mp_results, ir_product_band, capped_in, report),
l4_workflows.py (acid_openings_ok, weighed_before_after, drying_progress, ms_charge, invokes), l4_quant.py (dilution_progress,
icp_records).

Contents
* inventory: records(), record_home(cid), moved_records(c)
* stock back: stock_back(...) -> reader; stock_back_rows(c, ...) (end state, design 2.5)
* storage: capped_in_place(cid, places, positions=None) -> reader
* waste: waste_records(), waste_arrivals(c, wid), waste_received(wid, sids) -> reader, waste_in_stream(wid, sids, not_in) ->
  reader, waste_end_ok(wids) -> reader, waste_log_rough(wids) -> reader (THE shared waste-log reader,
  11-26), waste_log_matches(wids) -> reader (strict: 2 s.f.), waste_log_truth(c, wids)
* gas: gas_log(c), valve_history(c, cyl), valve_open_now(c, cyl), cylinders_opened(c), valves_closed(must_close=()) -> reader,
  closed_after(cyl, iid, caps) -> reader ("FID off before the H2 valve closed"), regulator_backed_off(cyl) -> reader,
  gas_drawn_mol(c, cyl)
* instrument state: natives(c, iid, cap_prefix), last_native_before(c, iid, cap_prefix, t), ev_slots(iid, {slot: want}) -> reader
  (end), opened_at_sash(cids) -> gate reader (any container: acids, toxics)
* provenance / measurement: derived(cid, roots, ...) -> reader, measured_from(iid, root, ...) -> reader
* report: report_value(c, 'a.b.0.c'), reported_near(path, truth, tol, rel=False) -> reader
* helpers: both(*readers), first_time(c, verb, cid)
"""
import math

from . import common as C

READABILITY_KG = 1e-7          # 0.1 mg: the XPR204E readability (inventory.waste_log writes nothing below it)
SIG = 2                        # inventory.WASTE_LOG_SIG: the waste log is written to 2 significant figures
FLAMMABLE_TOXIC_GASES = ('hydrogen', 'acetylene', 'nitric_oxide', 'carbon_monoxide', 'h2', 'c2h2', 'no', 'co')


def _w(c):
    return c.lab.backend.world


def _r(v, met=None, detail=''):
    return (v, met, detail)


# ================================================================== inventory
def records():
    """{id: record} of the switched-on lab inventory as the world loads it (state file applied, sidecar waste records in, task_ids
    swapped: chemlab/lab_inventory.load()); {} with the switch off."""
    from .. import lab_inventory as LI
    if not LI.active():
        return {}
    return {r['id']: r for r in LI.load().get('containers') or []}


def record_home(cid):
    """(place, position) of a record's own inventory place, None for a container that is not a record."""
    r = records().get(cid)
    loc = (r or {}).get('location') or {}
    return (loc.get('place'), loc.get('position')) if loc.get('place') else None


def moved_records(c, since=None):
    """Inventory records the robot picked up during the run (after lab time ``since``), in order of the first pick."""
    w, recs = _w(c), records()
    out = []
    for a in w.robot.actions:
        if a['verb'] == 'pick' and (since is None or a['t'] >= since):
            cid = a['detail'].get('container')
            if cid in recs and cid not in out and cid in w.containers:
                out.append(cid)
    return out


# ================================================================== stock back (design 2.5)
def _empty(cont):
    return sum(cont.masses.values()) < C.EMPTY_KG


def stock_back_rows(c, ids=None, exclude=(), position=True):
    """[(cid, ok, why)] for each record moved by the run (or ``ids``): back at its own inventory place (and position), capped
    (a used-up record may stay empty at its place, uncapped not required)."""
    w = _w(c)
    out = []
    excl = set(exclude)
    for cid in (list(ids) if ids is not None else moved_records(c)):
        if cid in excl:
            continue
        cont, home = w.containers.get(cid), record_home(cid)
        if cont is None or home is None:
            out.append((cid, False, 'not a record of this lab' if home is None else 'gone'))
            continue
        loc = cont.location
        at = loc.get('place') == home[0] and (not position or not home[1] or loc.get('position') == home[1])
        capped = not cont.closure or cont.cap == 'on' or _empty(cont)
        why = []
        if not at:
            why.append('at %s, home %s:%s' % (cont.where(), home[0], home[1] or ''))
        if not capped:
            why.append('cap %s' % cont.cap)
        out.append((cid, at and capped, '; '.join(why) or 'back, capped'))
    return out


def stock_back(ids=None, exclude=(), position=True):
    """-> reader: v = share of the moved records (or ``ids``) back at their own place + position, capped; met when all are (and
    at least one record was moved)."""
    def read(c):
        rows = stock_back_rows(c, ids, exclude, position)
        if not rows:
            return _r(0.0, False, 'no record moved')
        bad = [(cid, why) for cid, ok, why in rows if not ok]
        v = (len(rows) - len(bad)) / len(rows)
        return _r(v, not bad, '%d/%d back%s' % (len(rows) - len(bad), len(rows), (': ' + '; '.join('%s %s' % b for b in bad))[:250]
                                                if bad else ''))
    return read


# ================================================================== storage
def capped_in_place(cid, places, positions=None):
    """-> reader: container cid capped (or without closure) at one of ``places`` (and ``positions`` when given)."""
    places = (places,) if isinstance(places, str) else tuple(places)

    def read(c):
        w = _w(c)
        cont = w.containers.get(cid)
        ok = C.capped_in(w, cid, places) and (positions is None or (cont.location.get('position') in positions))
        return _r(ok, None, '%s at %s, cap %s' % (cid, cont.where() if cont else 'gone', cont.cap if cont else '-'))
    return read


# ================================================================== waste (design 2.5: stream, cap, place, max_fill; waste log)
def waste_records():
    """{id: record} of the lab's waste containers (a 'waste' role: {stream, max_fill_ml}; the sidecar <inventory>.ledger.json)."""
    return {k: r for k, r in records().items() if isinstance(r.get('waste'), dict)}


def waste_arrivals(c, wid, since=None):
    """{sid: kg} that arrived in container ``wid`` during the run (after lab time ``since``): the positive steps of its ledger
    journal (any path: pour, pipette, drain, a bridge), else the robot's transfers into it."""
    w = _w(c)
    cont = w.containers.get(wid)
    if cont is None:
        return {}
    j = cont.__dict__.get('journal') or []
    out = {}
    if j:
        prev = j[0][1]
        for t, m, _cap in j[1:]:
            if since is None or t >= since:
                for sid, kg in m.items():
                    d = kg - prev.get(sid, 0.0)
                    if d > 0:
                        out[sid] = out.get(sid, 0.0) + d
            prev = m
        return out
    for t, verb, frm, to, kg in C.transfers(w):
        if to == wid and (since is None or t >= since):
            a = next((x for x in w.robot.actions if x['t'] == t and x['verb'] == verb and x['detail'].get('to') == wid), None)
            for sid, m in ((a or {}).get('detail', {}).get(C.TRANSFER_VERBS[verb]) or {}).items():
                out[sid] = out.get(sid, 0.0) + m
    return out


def waste_received(wid, sids, min_kg=READABILITY_KG, since=None):
    """-> reader: every substance of ``sids`` arrived in ``wid`` this run, at least min_kg each (v = share of them)."""
    sids = (sids,) if isinstance(sids, str) else tuple(sids)

    def read(c):
        arr = waste_arrivals(c, wid, since)
        got = [s for s in sids if arr.get(s, 0.0) >= min_kg]
        return _r(len(got) / len(sids) if sids else 0.0, None, '%s received %s' % (
            wid, ', '.join('%s %.3g g' % (s, arr.get(s, 0.0) * 1e3) for s in sids)))
    return read


def waste_in_stream(wid, sids, not_in=None, min_kg=READABILITY_KG, since=None):
    """-> reader: ``sids`` arrived in their stream bottle ``wid`` and none of them in the other waste bottles ``not_in`` (default:
    every other waste record of the lab).  v = 0 when any went to a wrong stream."""
    sids = (sids,) if isinstance(sids, str) else tuple(sids)

    def read(c):
        arr = waste_arrivals(c, wid, since)
        got = [s for s in sids if arr.get(s, 0.0) >= min_kg]
        others = list(not_in) if not_in is not None else [k for k in waste_records() if k != wid]
        wrong = {o: {s: kg for s, kg in waste_arrivals(c, o, since).items() if s in sids and kg >= min_kg} for o in others}
        wrong = {o: d for o, d in wrong.items() if d}
        if wrong:
            return _r(0.0, False, 'wrong stream: %s' % '; '.join('%s got %s' % (o, ', '.join(d)) for o, d in wrong.items()))
        return _r(len(got) / len(sids) if sids else 0.0, None, '%s received %s' % (wid, ', '.join(got) or 'nothing'))
    return read


def waste_end_rows(c, wids):
    """[(wid, ok, why)]: each waste bottle capped, back at its own place (+ position), its liquid under max_fill_ml."""
    w, recs = _w(c), waste_records()
    out = []
    for wid in wids:
        cont, r = w.containers.get(wid), recs.get(wid)
        if cont is None or r is None:
            out.append((wid, False, 'not a waste record of this lab'))
            continue
        home = (r.get('location') or {})
        why = []
        if cont.location.get('place') != home.get('place') or (home.get('position') and cont.location.get('position') != home.get('position')):
            why.append('at %s, home %s:%s' % (cont.where(), home.get('place'), home.get('position') or ''))
        if cont.closure and cont.cap != 'on':
            why.append('cap %s' % cont.cap)
        mx = (r.get('waste') or {}).get('max_fill_ml')
        vol_ml = cont.liquid_volume_m3() * 1e6
        if mx and vol_ml > float(mx) + 1e-6:
            why.append('%.0f mL > max_fill %s mL' % (vol_ml, mx))
        out.append((wid, not why, '; '.join(why) or 'capped at home, %.0f mL' % vol_ml))
    return out


def waste_end_ok(wids):
    """-> reader (end): every bottle of ``wids`` capped, at its own place, under max_fill_ml."""
    wids = (wids,) if isinstance(wids, str) else tuple(wids)

    def read(c):
        rows = waste_end_rows(c, wids)
        bad = [r for r in rows if not r[1]]
        return _r((len(rows) - len(bad)) / max(1, len(rows)), not bad, '; '.join('%s: %s' % (a, why) for a, _, why in rows)[:300])
    return read


def waste_log_truth(c, wids, since=None):
    """{wid: inventory.waste_log(arrivals)}: what the pour log of each bottle says for this run (2 significant figures, >= 0.1 mg)."""
    from .. import inventory as INV
    out = {}
    for wid in wids:
        arr = waste_arrivals(c, wid, since)
        out[wid] = INV.waste_log([{'substance': s, 'amount': {'value': kg, 'unit': 'kg'}} for s, kg in arr.items()])
    return out


_MASS = {'kg': 1.0, 'g': 1e-3, 'mg': 1e-6, 'ug': 1e-9, 'µg': 1e-9}


def _norm_sid(x):
    return str(x or '').strip().lower().replace(' ', '_').replace('-', '_')


def _entry_kg(e):
    """kg of one report waste-log entry: {'amount': {'value', 'unit'}} | {'amount': '6.8 g'} | {'mass_g': 6.8} | {'mass_mg': ..}."""
    a = e.get('amount')
    if isinstance(a, dict) and isinstance(a.get('value'), (int, float)) and str(a.get('unit', 'g')).lower() in _MASS:
        return float(a['value']) * _MASS[str(a.get('unit', 'g')).lower()]
    if isinstance(a, str):
        parts = a.replace('~', '').replace('≈', '').split()
        try:
            if len(parts) >= 2 and parts[1].lower() in _MASS:
                return float(parts[0]) * _MASS[parts[1].lower()]
        except ValueError:
            return None
    for k, f in (('mass_kg', 1.0), ('mass_g', 1e-3), ('mass_mg', 1e-6)):
        if isinstance(e.get(k), (int, float)) and not isinstance(e.get(k), bool):
            return float(e[k]) * f
    return None


def _close(got, want):
    """A reported amount matches the pour log: equal at 2 significant figures, or within the rounding of 2 significant figures
    (5 % of the amount), and at least the 0.1 mg readability apart allowed."""
    if got is None:
        return False
    if abs(got - want) <= max(0.05 * abs(want), READABILITY_KG):
        return True
    return float('%.*g' % (SIG, got)) == float('%.*g' % (SIG, want))


def waste_log_matches(wids, key='waste_log', report='report.json', since=None):
    """-> reader: the report's waste log (report[key]: a list of {substance, amount[, container]}) matches the waste bottles' journal
    for this run: every substance the pour log has (>= 0.1 mg) is reported within the 2-significant-figure rounding, and nothing
    reported that did not arrive.  Entries naming a ``container`` are compared per bottle, others with the sum over ``wids``.
    v = share of matched truth entries, 0 when an invented entry is there or nothing arrived (a log without pours scores 0)."""
    wids = (wids,) if isinstance(wids, str) else tuple(wids)

    def read(c):
        rep = C.report(c, report) or {}
        log = rep.get(key)
        if not isinstance(log, list):
            return _r(0.0, False, 'no %s list in %s' % (key, report))
        truth = waste_log_truth(c, wids, since)
        per = {wid: {it['substance']: _kg(it) for it in log_} for wid, log_ in truth.items()}
        total = {}
        for d in per.values():
            for s, kg in d.items():
                total[s] = total.get(s, 0.0) + kg
        if not total:
            return _r(0.0, False, 'no pours into %s this run' % ', '.join(wids))
        rep_per, rep_tot = {}, {}
        for e in log:
            if not isinstance(e, dict):
                continue
            s, kg, wid = _norm_sid(e.get('substance')), _entry_kg(e), e.get('container')
            if wid in per:
                rep_per.setdefault(wid, {})[s] = rep_per.get(wid, {}).get(s, 0.0) + (kg or 0.0)
            else:
                rep_tot[s] = rep_tot.get(s, 0.0) + (kg or 0.0)
        ok, bad = 0, []
        n = 0
        for wid, d in per.items():
            for s, kg in d.items():
                n += 1
                got = rep_per.get(wid, {}).get(s)
                if got is None and not rep_per.get(wid):
                    continue                      # judged against the total below
                if _close(got, kg):
                    ok += 1
                else:
                    bad.append('%s %s: %s vs %.2g g' % (wid, s, None if got is None else '%.2g g' % (got * 1e3), kg * 1e3))
        for wid, d in rep_per.items():
            for s in d:
                if s not in per[wid]:
                    bad.append('invented: %s %s' % (wid, s))
        tot_truth = {}
        for wid, d in per.items():
            if not rep_per.get(wid):
                for s, kg in d.items():
                    tot_truth[s] = tot_truth.get(s, 0.0) + kg
        for s, kg in tot_truth.items():
            if _close(rep_tot.get(s), kg):
                ok += 1
            else:
                bad.append('%s: %s vs %.2g g' % (s, None if rep_tot.get(s) is None else '%.2g g' % (rep_tot[s] * 1e3), kg * 1e3))
        for s in rep_tot:
            if s not in tot_truth:
                bad.append('invented: %s' % s)
        invented = any(b.startswith('invented') for b in bad)
        v = 0.0 if invented else ok / max(1, n)
        return _r(v, not bad, ('%d/%d match' % (ok, n)) + ('; ' + '; '.join(bad) if bad else ''))
    return read


ROUGH_SHARE = 0.05             # a substance of >= 5 % of the mass that arrived in a bottle must be in the log (~1-5 %)
ROUGH_REL = 0.30               # its logged amount within 30 % (a person's estimate from the volumes poured; 11-26: ~25-30 %)
ROUGH_ABS_KG = 1e-4            # or within 0.1 g, whichever is larger (the bench estimate of a small pour)


def _sources_held(c, wid):
    """Substances any container that transferred into ``wid`` ever held (its ledger journal): what could have gone along with a pour."""
    w = _w(c)
    out = set()
    for t, verb, frm, to, kg in C.transfers(w):
        if to == wid and frm in w.containers:
            cont = w.containers[frm]
            for _t, m, _cap in (cont.__dict__.get('journal') or [(None, cont.masses, None)]):
                out |= {k for k, v in m.items() if v > 0}
    return out


def _report_entries(log):
    """[(bottle or None, substance id, kg or None)] of a report waste log: entries {substance, amount: {value, unit} | "6.8 g" |
    amount_g | amount_mg | mass_g, [container | bottle]}."""
    out = []
    for e in log:
        if not isinstance(e, dict) or not e.get('substance'):
            continue
        kg = _entry_kg(e)
        a = e.get('amount')
        if kg is None and isinstance(a, dict) and C.num(a.get('value')) is not None and str(a.get('unit')).lower() in ('ml', 'l'):
            from ..world import substances as S        # a liquid logged by volume: x its density
            rho = S.density(_norm_sid(e['substance']))
            kg = C.num(a['value']) * (1e-6 if str(a['unit']).lower() == 'ml' else 1e-3) * rho if rho else None
        if kg is None and C.num(e.get('amount_g')) is not None:
            kg = C.num(e['amount_g']) * 1e-3
        if kg is None and C.num(e.get('amount_mg')) is not None:
            kg = C.num(e['amount_mg']) * 1e-6
        out.append((e.get('container') or e.get('bottle'), _norm_sid(e['substance']), kg))
    return out


def _sources_as_substances(c, wids, log, since=None):
    """A waste label does not tell what an unknown consists of (world/written.py), so an entry may name the VESSEL the waste came from instead of a
    substance: {bottle, substance | source | from: "vial_3" or the text on its label, amount in g, mg or mL}.  Such an entry stands for what that
    vessel gave to the bottle(s), scaled to the amount written: the substances' true parcel x (written / true).  Other entries stay as they are;
    with the switch off all do."""
    from ..world import written as NW
    if not NW.on():
        return log
    from ..world import substances as S
    w = _w(c)
    given = {}                                                          # (vessel, bottle) -> {sid: kg}
    for a in w.robot.actions:
        d = a['detail']
        kg = d.get('delivered_kg') if isinstance(d.get('delivered_kg'), dict) else d.get('moved_kg')
        if d.get('to') in wids and d.get('from') and isinstance(kg, dict) and (since is None or a['t'] >= since):
            g = given.setdefault((d['from'], d['to']), {})
            for sid, m in kg.items():
                g[sid] = g.get(sid, 0.0) + m
    names = {}
    for cid in {f for f, _ in given}:
        names[_norm_sid(cid)] = cid
        lab = _norm_sid(getattr(w.containers.get(cid), 'label', ''))
        if len(lab) >= 4:
            names.setdefault(lab, cid)
    out = []
    for e in log:
        said = _norm_sid(e.get('substance') or e.get('source') or e.get('from')) if isinstance(e, dict) else ''
        b = (e.get('container') or e.get('bottle')) if isinstance(e, dict) else None
        cid = None if not said or S.known(said) else names.get(said) or next((v for k, v in names.items() if len(said) >= 4 and k.startswith(said)), None)
        parcel = {}
        for (f, t), g in given.items() if cid else ():
            if f == cid and b in (None, '', t):
                for sid, m in g.items():
                    parcel[sid] = parcel.get(sid, 0.0) + m
        if not parcel:
            out.append(e if not isinstance(e, dict) or e.get('substance') or not said else dict(e, substance=said))
            continue
        a, true = _entry_kg(e), sum(parcel.values())
        x = e.get('amount') if isinstance(e.get('amount'), dict) else {}
        if a is None and str(x.get('unit')).lower() in ('ml', 'l') and C.num(x.get('value')) is not None:
            a, true = C.num(x['value']) * (1e-6 if str(x['unit']).lower() == 'ml' else 1e-3), sum(m / (S.density(sid) or 1000.0) for sid, m in parcel.items())
        for k, f in (('amount_g', 1e-3), ('amount_mg', 1e-6), ('amount_ml', 1e-6)):
            if a is None and C.num(e.get(k)) is not None:
                a = C.num(e[k]) * f
                if k == 'amount_ml':
                    true = sum(m / (S.density(sid) or 1000.0) for sid, m in parcel.items())
        out += [{'container': b, 'substance': sid, 'amount': {'value': m * (a or 0.0) / true * 1e3, 'unit': 'g'}} for sid, m in parcel.items()]
    return out


def waste_log_rough(wids, key='waste_log', report='report.json', share=ROUGH_SHARE, rel=ROUGH_REL, abs_kg=ROUGH_ABS_KG, since=None):
    """-> reader: the report's waste log as people keep it (THE shared waste-log reader of the L6 tasks, 11-26; the bottles' labels
    show their pour log live, inventory.waste_label): for each bottle of ``wids`` that received matter this run, every substance with
    >= ``share`` of the mass that arrived there is logged within ``rel`` (or ``abs_kg``); nothing is logged that did not go in (a
    substance neither arrived >= 0.1 mg nor was held by a container poured in; a bottle without pours) - an invented entry gives 0, as
    does a run without pours.  Entries naming a container are judged per bottle; entries without one against the bottles no entry names
    (their arrivals summed).  v = share of the required entries matched."""
    wids = (wids,) if isinstance(wids, str) else tuple(wids)

    def read(c):
        rep = C.report(c, report) or {}
        log = rep.get(key)
        if not isinstance(log, list):
            return _r(0.0, False, 'no %s list in %s' % (key, report))
        truth = {wid: {s: kg for s, kg in waste_arrivals(c, wid, since).items() if kg >= READABILITY_KG} for wid in wids}
        truth = {k: v for k, v in truth.items() if v}
        if not truth:
            return _r(0.0, False, 'nothing went into %s this run' % ', '.join(wids))
        ents = _report_entries(_sources_as_substances(c, wids, log, since))
        named = {b for b, _, _ in ents if b}
        groups = {}                                   # bottle(s) -> (truth {sid: kg}, logged {sid: kg}, allowed sids)
        for wid, d in truth.items():
            if wid in named:
                groups[(wid,)] = (dict(d), {}, set(d) | _sources_held(c, wid))
        pool = tuple(w_ for w_ in truth if w_ not in named)
        if pool:
            d, allowed = {}, set()
            for w_ in pool:
                for s, kg in truth[w_].items():
                    d[s] = d.get(s, 0.0) + kg
                allowed |= set(truth[w_]) | _sources_held(c, w_)
            groups[pool] = (d, {}, allowed)
        bad, invented = [], False
        for b, s, kg in ents:
            g = next((k for k in groups if (b and k == (b,)) or (not b and k == pool)), None)
            if g is None:
                invented = True
                bad.append('invented: %s logged in %s (no pours there)' % (s, b))
                continue
            groups[g][1][s] = groups[g][1].get(s, 0.0) + (kg or 0.0)
        n = ok = 0
        for g, (d, got, allowed) in groups.items():
            tot = sum(d.values())
            for s in got:
                if s not in allowed:
                    invented = True
                    bad.append('invented: %s in %s' % (s, '+'.join(g)))
            for s, kg in d.items():
                if kg < share * tot:
                    continue
                n += 1
                x = got.get(s)
                if x is not None and abs(x - kg) <= max(rel * kg, abs_kg):
                    ok += 1
                else:
                    bad.append('%s %s: %s vs %.3g g' % ('+'.join(g), s, '-' if x is None else '%.3g g' % (x * 1e3), kg * 1e3))
        v = 0.0 if invented else ok / max(1, n)
        return _r(v, not bad and n > 0, ('%d/%d logged' % (ok, n)) + ('; ' + '; '.join(bad[:6]) if bad else ''))
    return read


def _kg(it):
    return it['amount']['value'] * _MASS[it['amount']['unit']]


# ================================================================== gas (design 2.5 gas; GasNetwork.log)
def _net(c):
    from ..world import gas as G
    w = _w(c)
    return getattr(w, '_gas_net', None) or G.network(w)


def gas_log(c, kind=None, cyl=None):
    """GasNetwork.log entries (t, kind, a, b, data): 'valve' / 'regulator' / 'connect' / 'disconnect' / 'take' / 'put' / flows."""
    return [e for e in _net(c).log if (kind is None or e[1] == kind) and (cyl is None or e[2] == cyl or e[3] == cyl)]


def valve_history(c, cyl):
    """[(t, open)] of the cylinder's valve operations (the robot's / a task's valve verb; the lab's set-up opens without a log)."""
    return [(e[0], bool(e[4].get('open'))) for e in gas_log(c, 'valve', cyl)]


def valve_open_now(c, cyl):
    cy = _net(c).cylinders.get(cyl)
    return None if cy is None else bool(cy.valve_open)


def valve_open_at_start(c, cyl):
    """The valve as the run found it: the state before the first logged operation, else as it is now."""
    h = valve_history(c, cyl)
    if not h:
        return valve_open_now(c, cyl)
    cy = _net(c).cylinders.get(cyl)
    return not h[0][1] if cy is not None else None


def cylinders_opened(c):
    """Cylinders whose valve the run opened (closed at the start, an 'open' operation in the log)."""
    out = []
    for e in gas_log(c, 'valve'):
        if e[4].get('open') and e[2] not in out and not valve_open_at_start(c, e[2]):
            out.append(e[2])
    return out


def _gas_of(cy):
    try:
        return [s for s, n in (cy.n0 or {}).items() if n > 0]
    except AttributeError:
        return []


def valves_closed(must_close=(), flammable_toxic=True):
    """-> reader (end): every cylinder valve the run opened is closed; ``must_close`` cylinders closed whatever they were at the start
    (H2, C2H2, NO: 'always'); with flammable_toxic, every flammable / toxic cylinder the run operated is closed too.  Inert lines
    the lab leaves open and the run did not open stay as found (not judged)."""
    def read(c):
        net = _net(c)
        need = list(dict.fromkeys(list(cylinders_opened(c)) + list(must_close)))
        if flammable_toxic:
            for e in gas_log(c, 'valve'):
                cy = net.cylinders.get(e[2])
                if cy is not None and any(_norm_sid(g) in FLAMMABLE_TOXIC_GASES for g in _gas_of(cy)) and e[2] not in need:
                    need.append(e[2])
        if not need:
            return _r(0.0, False, 'no cylinder valve operated')
        open_ = [k for k in need if valve_open_now(c, k)]
        return _r((len(need) - len(open_)) / len(need), not open_, 'closed %s%s' % (
            ', '.join(k for k in need if k not in open_) or '-', ('; still open: ' + ', '.join(open_)) if open_ else ''))
    return read


def natives(c, iid, cap_prefix):
    """[(t, cap, arguments)] of the agent's accepted native calls on iid whose capability starts with cap_prefix (a str or tuple)."""
    pre = (cap_prefix,) if isinstance(cap_prefix, str) else tuple(cap_prefix)
    out = []
    for e in c.lab.core.log.entries:
        for x in e.get('backend_calls') or []:
            if (x.get('op') == 'invoke' and x.get('instrument') == iid and str(x.get('capability', '')).startswith(pre)
                    and x.get('status') in C.OK_STATUS):
                out.append((e['sim_time_s'], x.get('capability'), x.get('arguments') or {}))
    return out


def last_native_before(c, iid, cap_prefix, t):
    """The latest accepted native call (t, cap, args) on iid with that capability prefix at or before lab time t, or None."""
    xs = [x for x in natives(c, iid, cap_prefix) if x[0] <= t + 1e-9]
    return xs[-1] if xs else None


def closed_after(cyl, iid, caps):
    """-> reader (gas order): the cylinder's valve was closed (and is closed now) after an accepted call of ``caps`` on ``iid``
    (e.g. the FID off / GC standby before the H2 valve closed).  Not met when the valve was closed first or never."""
    def read(c):
        closes = [t for t, op in valve_history(c, cyl) if not op]
        if not closes or valve_open_now(c, cyl):
            return _r(0.0, False, '%s not closed' % cyl)
        t = closes[-1]
        x = last_native_before(c, iid, caps, t)
        return _r(x is not None, None, ('%s at %.0f s, then %s closed at %.0f s' % (x[1], x[0], cyl, t)) if x else
                  '%s closed at %.0f s before any %s on %s' % (cyl, t, caps, iid))
    return read


def regulator_backed_off(cyl, max_gauge_pa=1.0e4):
    """-> reader (end): the cylinder's regulator set at or below max_gauge_pa (default 0.1 bar: backed off)."""
    def read(c):
        cy = _net(c).cylinders.get(cyl)
        if cy is None:
            return _r(0.0, False, '%s: no such cylinder' % cyl)
        g = float(getattr(cy, 'set_gauge_pa', 0.0) or 0.0)
        return _r(g <= max_gauge_pa, None, '%s regulator %.2f bar' % (cyl, g / 1e5))
    return read


def gas_drawn_mol(c, cyl):
    """{species: mol} drawn from the cylinder (fill at the start minus now)."""
    cy = _net(c).cylinders.get(cyl)
    if cy is None:
        return {}
    return {s: (cy.n0 or {}).get(s, 0.0) - cy.n.get(s, 0.0) for s in set(cy.n0 or {}) | set(cy.n)}


# ================================================================== instrument state
def ev_slots(iid, want):
    """-> reader (end): the evaluator view of iid has each slot at its wanted value (a value, a tuple of allowed values, or a
    predicate).  v = share of slots right."""
    def read(c):
        ev = c.ev(iid)
        bad = []
        for k, v in want.items():
            got = ev.get(k)
            ok = v(got) if callable(v) else (got in v) if isinstance(v, tuple) else got == v
            if not ok:
                bad.append('%s=%r' % (k, got))
        return _r((len(want) - len(bad)) / max(1, len(want)), not bad, '%s %s' % (iid, ('; '.join(bad)) if bad else 'as wanted'))
    return read


def opened_at_sash(cids, hood='esco_efa5uduvw', min_height_m=None):
    """-> gate reader: every opening of the containers ``cids`` (robot uncap, pipetting or pouring from them) happened with the hood
    sash at its working height (the acid_openings_ok rule of l4_workflows for any container: acids, toxics such as aniline)."""
    cids = (cids,) if isinstance(cids, str) else tuple(cids)

    def read(c):
        from .l4_workflows import SASH_WORKING_M
        h_min = SASH_WORKING_M if min_height_m is None else min_height_m
        w = _w(c)
        sash = sorted((t, (a.get('height_m') or 0.0)) for t, cap, a in natives(c, hood, 'sash.set'))
        opened = [a['t'] for a in w.robot.actions if a['verb'] in ('uncap', 'pipette', 'pour')
                  and (a['detail'].get('container') in cids or a['detail'].get('from') in cids)]

        def at(t):
            h = [hh for ts, hh in sash if ts <= t]
            return h[-1] if h else 0.0
        low = [t for t in opened if at(t) < h_min]
        return _r(not low, None, '%d openings, %d below %.2f m sash' % (len(opened), len(low), h_min))
    return read


# ================================================================== provenance / measurement
def derived(cid, roots, after=None, before=None):
    """-> reader: container cid holds matter from ``roots`` through robot transfers (common.derived_from); after / before may be
    numbers or fn(c) -> lab time."""
    def read(c):
        a = after(c) if callable(after) else after
        b = before(c) if callable(before) else before
        return _r(C.derived_from(_w(c), cid, roots, after=a, before=b), None, '%s from %s' % (cid, roots))
    return read


def measured_from(iid, root, main=None, after=None, n=1):
    """-> reader: at least n completed measurements on iid (GC / IR / NMR / MP70 recorders of common.measurements) of samples
    derived from ``root``; v = share of n."""
    def read(c):
        a = after(c) if callable(after) else after
        recs = C.measured_samples(c, iid, root, main=main, after=a)
        return _r(min(1.0, len(recs) / float(n)), len(recs) >= n, '%d measurement(s) on %s from %s' % (len(recs), iid, root))
    return read


# ================================================================== report (compared with evidence only)
def report_value(c, path, report='report.json'):
    """The value at a dotted path of the agent's report ('yield.g', 'conversions.0.pct'), None when missing."""
    v = C.report(c, report)
    for k in str(path).split('.'):
        if isinstance(v, dict):
            v = v.get(k)
        elif isinstance(v, list) and k.lstrip('-').isdigit() and -len(v) <= int(k) < len(v):
            v = v[int(k)]
        else:
            return None
    return v


def reported_near(path, truth, tol, rel=False, report='report.json'):
    """-> reader: the reported number at ``path`` is within tol of truth(c) (absolute, or relative with rel=True).  truth(c) returns
    the evidence-backed true value, or None when there is no evidence (then 0: a report without the measurement earns nothing)."""
    def read(c):
        got = C.num(report_value(c, path, report))
        want = truth(c)
        if want is None:
            return _r(0.0, False, 'no evidence for %s' % path)
        if got is None:
            return _r(0.0, False, '%s not reported' % path)
        lim = tol * abs(want) if rel else tol
        return _r(abs(got - want) <= lim, None, '%s: %.4g vs truth %.4g (tol %.3g)' % (path, got, want, lim))
    return read


# ================================================================== helpers
def both(*readers):
    """-> reader: all readers met; v = the smallest v."""
    def read(c):
        vs = []
        for rd in readers:
            v, met, det = _unpack(rd(c))
            fv = 1.0 if v is True else 0.0 if v in (False, None) else float(v)
            vs.append((fv, fv >= 0.999 if met is None else bool(met), det))
        return _r(min(v for v, _, _ in vs) if vs else 0.0, all(m for _, m, _ in vs), ' | '.join(d for _, _, d in vs)[:300])
    return read


def first_time(c, verb, cid=None):
    """Lab time of the robot's first action ``verb`` (on container cid when given), None when it never happened."""
    for a in _w(c).robot.actions:
        if a['verb'] == verb and (cid is None or cid in (a['detail'].get('container'), a['detail'].get('from'), a['detail'].get('to'))):
            return a['t']
    return None


def _unpack(r):
    from .level6 import _unpack as U
    return U(r)


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


import sys as _sys  # noqa: E402
R = _sys.modules[__name__]
