"""Bioassay generators (source: compile/tasks/bioassay_tasks.py; world: bioassay_world.py).

Ranges (contract input_schema, narrowed to everyday values):
* CLARIOstar Plus: protocol.configure excitation / emission 240-900 nm (fluorescein: ex 470-490 nm, em 520-535 nm, at least 35 nm
  apart); incubator: BMG specifies ambient +3 °C to 45 °C for the standard incubator -> 25-45 °C here.  Plate layout: 2-4
  replicate wells of fluorescein and of water in one row each (the world's well.dispense steps moved).
* BioTek 405 TS: prime.run buffer A-D, 5-500 mL; stored sample wash protocols W-Corning_FLAT and W-CELLWASH_96 (protocols.list).
* CFX Opus: protocol.set sample volume 0-50 µL (plate wells re-made at the same volume), lid 30-110 °C; two- or three-step cycling.
* Biacore T200: chip types of chip.insert, temperature 4-45 °C, flow 1-100 µL/min; the injected volume (flow x contact) is kept
  <= 200 µL of the 400 µL in R1B1.
* PEAQ-ITC: method.set temperature 2-80 °C, reference power 0-20 µcal/s, stirring 0-1200 rpm; the 40 µL syringe: total injected
  24-38 µL (the source injects 24.4 µL; the final molar ratio must pass ~1.2 for the one-site fit of Ca2+/EDTA).
* FACSAria III: acquisition.record 1-100000 events; sample chamber 4 / 20 / 37 °C (assumption: the usual settings); sample
  agitation off / 100 / 200 / 300 rpm (sample.agitation enum).
"""
import copy

from ...compile.tasks.strict_checks import calls as s_calls, last_args as s_last, near as s_near
from . import gen, pick, grid, fmt, report_name, world_call
from ...compile.tasks import bioassay_world as BW
from ...compile.tasks.bioassay_tasks import ask, cfg, K0, BMG, WASH, PCR, SPR, ITC, FACS, ITC_SHORT

ROWS = 'ABCDEFGH'


def patched(fn):
    """A lab config: the bioassay world, then fn(cfg) edits its set-up steps."""
    def config(c):
        c = cfg(c)
        fn(c)
        return c
    return config


def setup_of(c, iid):
    return next(x for x in c['instruments'] if x['id'] == iid)['setup']


# ====================================================================== plate reader
@gen('ba01_plate_read', 'replicate wells (rows, columns, 2-4), excitation / emission wavelengths, report file')
def ba01(R):
    n = pick(R, [2, 3, 4])
    ra, rb = R.sample(ROWS, 2)
    c0 = R.randint(1, 12 - n + 1)
    cols = list(range(c0, c0 + n))
    A = ['%s%d' % (ra, k) for k in cols]
    B = ['%s%d' % (rb, k) for k in cols]
    ex, em = pick(R, [(x, y) for x in (470, 480, 485, 490) for y in (520, 525, 530, 535) if y - x >= 35])
    fname = report_name(R, 'signal')
    rng = lambda r: '%s%d:%s%d' % (r, cols[0], r, cols[-1])

    def edit(c):
        for st in setup_of(c, BMG):
            if st.get('capability') == 'well.dispense':
                st['arguments']['wells'] = [rng(ra)] if st['arguments']['source_id'] == 'fluorescein_standard' else [rng(rb)]

    def check(c):
        rows = (ask(c, BMG, 'data.read', {}) or {}).get('rows') or []
        a = [r['value'] for r in rows if r['well'] in A]
        b = [r['value'] for r in rows if r['well'] in B]
        want = sum(a) / len(a) - sum(b) / len(b) if a and b else None
        got = c.number_file(fname)
        c.add('%s is the blank-corrected mean of %s (within 0.1 %%)' % (fname, rng(ra)),
              want is not None and got is not None and abs(got - want) <= 1e-3 * abs(want), 'got %r, want %r' % (got, want))
        e = c.ev(BMG)
        c.equal('run completed', (e.get('run.status') or {}).get('state'), 'completed')
        p = e.get('protocol.current') or {}
        c.equal('fluorescence end point', p.get('mode'), 'fi_endpoint')
        c.add('read at the %d nm emission' % em, bool(rows) and all(abs((r.get('wavelength_m') or 0) - em * 1e-9) < 1e-12 for r in rows),
              sorted({r.get('wavelength_m') for r in rows}))
        pc = c.native(BMG, 'protocol.configure')
        c.near('excitation %d nm' % ex, (pc[-1][1].get('arguments') or {}).get('excitation_m') if pc else None, ex * 1e-9, 1e-12)
        c.equal('the %d wells were read' % (2 * n), sorted({r['well'] for r in rows}), sorted(A + B))
    wells = '%s,%s' % (rng(ra), rng(rb))
    gold = ('chemlab run bmg_clariostarplus load wp\n'
            'chemlab run bmg_clariostarplus method mode=fi_endpoint wells={w} ex={ex}nm em={em}nm\n'
            'chemlab run bmg_clariostarplus start\nchemlab run bmg_clariostarplus wait --max 10min\n'
            'chemlab run bmg_clariostarplus data --json > read.json\n'
            "jq '[.record.rows[] | select(.well|test(\"^{ra}({c})$\")) | .value] as $a | [.record.rows[] | select(.well|test(\"^{rb}({c})$\")) | .value] as $b\n"
            "    | ($a|add/length) - ($b|add/length)' read.json > {f}\ncat {f}").format(
                w=wells, ex=ex, em=em, ra=ra, rb=rb, c='|'.join(map(str, cols)), f=fname)
    return {'params': {'sample_wells': A, 'blank_wells': B, 'ex_nm': ex, 'em_nm': em, 'file': fname}, 'config': patched(edit),
            'check': check, 'gold': gold,
            'instruction': 'The CLARIOstar plate reader (bmg_clariostarplus) is on; plate wp is on the bench with fluorescein in %s and water '
                           'blanks in %s. Read the fluorescence of these %d wells (excitation %d nm, emission %d nm) and write the mean of '
                           '%s minus the mean of %s (RFU) into %s.' % (rng(ra), rng(rb), 2 * n, ex, em, rng(ra), rng(rb), fname)}


@gen('ba02_recover_reader_starting', 'plate id, incubator set point (the reader is still starting when the plate is loaded)')
def ba02(R):
    pid = pick(R, ['wp2', 'elisa_7', 'plate_b', 'assay_plate', 'p%d' % R.randint(10, 99)])
    temp = pick(R, [t for t in range(25, 46) if t != 30])

    def world(lab):
        world_call(lab, BMG, 'plate.prepare', {'plate_id': pid, 'format': '96', 'type': pick_type})

    pick_type = pick(R, ['black', 'clear', 'white'])

    def check(c):
        e = c.ev(BMG)
        c.equal('plate %s in the reader' % pid, (e.get('carrier.plate') or {}).get('plate_id'), pid)
        c.near('carrier in', e.get('drawer.position_m'), 0.0, 1e-6)
        c.near('incubator set point %d °C' % temp, e.get('incubator.setpoint_k'), K0 + temp, 1e-6)
    gold = ('chemlab run bmg_clariostarplus power on\n'
            'chemlab run bmg_clariostarplus load {p} --json > l.json; rc=$?\n'
            'if [ $rc -ne 0 ]; then\n  jq -r \'.error.code + ": " + .error.fix\' l.json\n'
            '  if jq -e \'.error.code == "BUSY"\' l.json >/dev/null; then chemlab wait 20; chemlab run bmg_clariostarplus load {p}; fi\nfi\n'
            'chemlab run bmg_clariostarplus set-temp {t}C\nchemlab run bmg_clariostarplus status').format(p=pid, t=temp)
    return {'params': {'plate': pid, 'plate_type': pick_type, 'temperature_C': temp}, 'world': world, 'check': check, 'gold': gold,
            'instruction': 'Switch on the CLARIOstar plate reader (bmg_clariostarplus), load plate %s into it, drive the plate carrier back in and '
                           'set the incubator to %d °C.' % (pid, temp)}


# ====================================================================== washer
def provide_plate(pid):
    a = copy.deepcopy(BW.BIOTEK[0]['arguments'])
    a['plate_id'] = pid
    return a


@gen('ba03_wash_plate', 'plate id, report file (W-CELLWASH_96 needs the cell-wash option this washer lacks: only W-Corning_FLAT)')
def ba03(R):
    pid = pick(R, ['p1', 'p2', 'elisa_a', 'plate_%d' % R.randint(1, 50)])
    proto = 'W-Corning_FLAT'
    fname = report_name(R, 'record')

    def world(lab):
        if pid != 'p1':
            world_call(lab, WASH, 'plate.provide', provide_plate(pid))

    def check(c):
        e = c.ev(WASH)
        rid = e.get('result.last_record_id')
        rec = ask(c, WASH, 'measurement.result', {'record_id': rid}) if rid else None
        c.add('a wash record completed with %s' % proto, bool(rec) and rec.get('status') == 'completed' and rec.get('kind') == 'wash'
              and (rec.get('protocol') in (None, proto)), rec and (rec.get('status'), rec.get('protocol')))
        c.equal('%s names it' % fname, c.work_file(fname), rid)
        c.equal('the plate is back on the bench', e.get('plate.on_carrier'), None)
        c.add('%s is on the bench' % pid, pid in (e.get('plate.bench_ids') or []), e.get('plate.bench_ids'))
        runs = [x for x in c.native(WASH, 'protocol.run')]
        c.add('protocol %s was run' % proto, any((x[1].get('arguments') or {}).get('name') == proto for x in runs), [x[1].get('arguments') for x in runs])
        c.equal('the washed plate was %s' % pid, (rec or {}).get('plate_id'), pid)
    gold = ('chemlab run biotek_405ts load {p}\njob=$(chemlab run biotek_405ts start {pr} --json | jq -r .job)\n'
            'chemlab wait "$job" --max 30min\nchemlab run biotek_405ts data --json | jq -r .record.record_id > {f}\n'
            'chemlab run biotek_405ts unload\ncat {f}').format(p=pid, pr=proto, f=fname)
    return {'params': {'plate': pid, 'protocol': proto, 'file': fname}, 'world': world, 'check': check, 'gold': gold,
            'instruction': 'Wash ELISA plate %s on the BioTek 405 TS washer (biotek_405ts) with its stored protocol %s, write the id of the '
                           'wash record into %s, and put the plate back on the bench.' % (pid, proto, fname)}


@gen('ba04_recover_prime_plate_on', 'buffer line A-D, prime volume, the plate left on the carrier')
def ba04(R):
    buf = pick(R, 'ABCD')
    vol = pick(R, [v for v in (20, 25, 50, 75, 100, 150, 200, 250, 300) if not (buf == 'B' and v == 100)])
    pid = pick(R, ['p1', 'p2', 'elisa_a', 'plate_%d' % R.randint(1, 50)])

    def world(lab):
        if pid != 'p1':
            world_call(lab, WASH, 'plate.provide', provide_plate(pid))
        world_call(lab, WASH, 'plate.load', {'plate_id': pid})

    def check(c):
        e = c.ev(WASH)
        rid = e.get('result.last_record_id')
        rec = ask(c, WASH, 'measurement.result', {'record_id': rid}) if rid else None
        s = (rec or {}).get('settings') or {}
        c.add('a prime record completed', bool(rec) and rec.get('kind') == 'prime' and rec.get('status') == 'completed', rec and (rec.get('kind'), rec.get('status')))
        c.equal('buffer %s' % buf, s.get('buffer'), buf)
        c.near('%d mL' % vol, (s.get('volume_m3') or 0) * 1e6, float(vol), 1e-6)
        c.equal('the plate is off the carrier', e.get('plate.on_carrier'), None)
    gold = ('chemlab run biotek_405ts prime buffer={b} volume={v}mL --json > p.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "PLATE_IN"\' p.json >/dev/null; then\n  jq -r .error.fix p.json\n'
            '  chemlab run biotek_405ts unload\n  chemlab run biotek_405ts prime buffer={b} volume={v}mL\nfi\n'
            'chemlab run biotek_405ts wait --max 10min').format(b=buf, v=vol)
    return {'params': {'buffer': buf, 'volume_mL': vol, 'plate': pid}, 'world': world, 'check': check, 'gold': gold,
            'instruction': 'Prime buffer line %s of the BioTek 405 TS washer (biotek_405ts) with %d mL and wait until it is done.' % (buf, vol)}


# ====================================================================== qPCR
@gen('ba05_qpcr_cq', 'reaction volume, initial denaturation, cycles, two- or three-step cycling (temperatures, times), report file')
def ba05(R):
    vol = pick(R, [10, 15, 20, 25])
    init = pick(R, [2, 3, 5, 10])
    cyc = R.randint(32, 45)
    den = pick(R, [5, 10, 15])
    three = R.random() < 0.4
    ann_t, ann_s = grid(R, 55, 64, 1), pick(R, [15, 20, 30, 45, 60])
    ext_s = pick(R, [20, 30, 45])
    fname = report_name(R, 'cq')
    if three:
        steps = '95C@%dmin,95C@%ds,%dC@%ds,72C@%ds+read,goto2x%d' % (init, den, ann_t, ann_s, ext_s, cyc - 1)
        read_t = 72
        text = '%d cycles of 95 °C %d s, %d °C %d s and 72 °C %d s with a plate read at 72 °C' % (cyc, den, ann_t, ann_s, ext_s)
    else:
        steps = '95C@%dmin,95C@%ds,%dC@%ds+read,goto2x%d' % (init, den, ann_t, ann_s, cyc - 1)
        read_t = ann_t
        text = '%d cycles of 95 °C %d s and %d °C %d s with a plate read at %d °C' % (cyc, den, ann_t, ann_s, ann_t)

    def edit(c):
        for st in setup_of(c, PCR):
            if st.get('capability') == 'plate.prepare':
                for w in st['arguments']['wells']:
                    w['reaction_volume_m3'] = vol * 1e-9

    def check(c):
        res = (ask(c, PCR, 'analysis.cq', {}) or {}).get('results') or []
        want = next((r.get('cq') for r in res if r.get('well') == 'A1'), None)
        c.near('%s is the Cq of A1 (±0.01)' % fname, c.number_file(fname), want if want is not None else -1, 0.01)
        e = c.ev(PCR)
        c.equal('run completed', e.get('run.state'), 'completed')
        d = e.get('protocol.definition') or {}
        st = d.get('steps') or []
        reads = [s for s in st if s.get('plate_read')]
        gotos = [s for s in st if s.get('kind') == 'goto']
        c.add(text, len(reads) == 1 and abs(reads[0].get('temperature_k', 0) - (K0 + read_t)) < 1e-6 and len(gotos) == 1
              and gotos[0].get('cycles') == cyc - 1 and len(st) == (5 if three else 4), st)
        c.near('%d µL' % vol, (d.get('sample_volume_m3') or 0) * 1e9, float(vol), 1e-6)
        c.near('lid 105 °C', d.get('lid_temperature_k'), K0 + 105, 1e-6)
        prof = [(x.get('kind'), round((x.get('temperature_k') or 0) - K0, 3) if x.get('kind') != 'goto' else x.get('goto_step'),
                 x.get('hold_s') if x.get('kind') != 'goto' else x.get('cycles'), bool(x.get('plate_read'))) for x in st]
        want = [('temperature', 95.0, init * 60.0, False), ('temperature', 95.0, float(den), False)]
        want += ([('temperature', float(ann_t), float(ann_s), False), ('temperature', 72.0, float(ext_s), True)] if three
                 else [('temperature', float(ann_t), float(ann_s), True)])
        want += [('goto', 2, cyc - 1, False)]
        c.equal('the asked temperature profile (initial, denaturation, annealing%s times)' % (' / extension' if three else ''), prof, want)
    gold = ('chemlab run biorad_cfxopus load plate_1\n'
            'chemlab run biorad_cfxopus method name=GAPDH volume={v}uL lid=105C steps={s}\n'
            'chemlab run biorad_cfxopus start\nchemlab run biorad_cfxopus wait --max 4h\n'
            "chemlab run biorad_cfxopus analyze cq --json | jq -r '.evaluation.results[] | select(.well==\"A1\") | .cq * 100 | round / 100' > {f}\n"
            'cat {f}').format(v=vol, s=steps, f=fname)
    return {'params': {'volume_uL': vol, 'initial_min': init, 'cycles': cyc, 'denature_s': den, 'three_step': three, 'anneal_C': ann_t,
                       'anneal_s': ann_s, 'extend_s': ext_s if three else None, 'file': fname},
            'config': patched(edit), 'check': check, 'gold': gold, 'time_budget_s': 4 * 3600,
            'instruction': 'Run plate plate_1 on the CFX Opus (biorad_cfxopus): %d µL reactions, lid 105 °C, 95 °C for %d min, then %s. When '
                           'it has finished, write the Cq of well A1 (two decimals) into %s.' % (vol, init, text, fname)}


# ====================================================================== SPR
@gen('ba06_spr_buffer_cycle', 'chip name and type, analysis temperature, contact / dissociation time, flow rate, flow path, data rate, '
                              'run id, report file')
def ba06(R):
    chip = pick(R, ['chip_a', 'chip_b', 'cm_%d' % R.randint(1, 99), 'sensor_%d' % R.randint(1, 99)])
    ctype = pick(R, ['CM5', 'CM5', 'CM4', 'CM3', 'C1'])
    temp = grid(R, 17, 31, 1)          # the analysis temperature moves ~6 K/h in the runtime; the run waits until it is stable
    flow = pick(R, [5, 10, 20, 30, 50, 100])
    contact = pick(R, [c for c in (30, 60, 90, 120, 180, 300) if flow * c / 60.0 <= 200])
    diss = pick(R, [30, 60, 120, 300, 600])
    path, ref = pick(R, [('1-2', '2-1'), ('3-4', '4-3')])
    rate = pick(R, [1, 10])
    run = pick(R, ['buf1', 'buf2', 'blank_run', 'cycle%d' % R.randint(1, 9)])
    fname = report_name(R, 'report', '.json')

    def check(c):
        e = c.ev(SPR)
        runs = (ask(c, SPR, 'runs.list', {}) or {}).get('runs') or []
        c.add('run %s completed' % run, any(r.get('run_id') == run and r.get('state') == 'completed' for r in runs), runs)
        c.equal('chip %s docked' % chip, (e.get('chip.id'), e.get('chip.state')), (chip, 'docked'))
        c.equal('chip type %s' % ctype, e.get('chip.type'), ctype)
        c.near('analysis temperature set to %d °C' % temp, e.get('temperature.analysis_setpoint_k'), K0 + temp, 1e-6)
        t = c.work_file(fname) or ''
        c.add('%s holds the report points' % fname, '"rows"' in t and 'relative_ru' in t, t[:120])
        m = c.native(SPR, 'method.run')
        a = (m[-1][1].get('arguments') or {}) if m else {}
        cyc = (a.get('cycles') or [{}])[0]
        c.add('flow path %s, reference %s, %d Hz' % (path, ref, rate), (a.get('flow_path'), a.get('reference_subtraction'), a.get('data_rate_hz'))
              == (path, ref, rate), (a.get('flow_path'), a.get('reference_subtraction'), a.get('data_rate_hz')))
        cmd = ((cyc.get('commands') or [{}])[0]) if isinstance(cyc, dict) else {}
        c.add('injection %d s at %d µL/min, %d s dissociation' % (contact, flow, diss), abs(cmd.get('contact_s', -1) - contact) < 1e-6
              and abs(cmd.get('dissociation_s', -1) - diss) < 1e-6 and abs(cmd.get('flow_rate_m3_s', -1) * 6e10 - flow) < 1e-6, cmd)
        c.equal('the buffer from rack position R1B1', cmd.get('position'), 'R1B1')
        rs, pr = [x for x in s_calls(c, SPR, 'method.run') if x[3].get('run_id') == run], s_calls(c, SPR, 'flow.prime')
        c.add('the system was primed before %s' % run, bool(pr) and bool(rs) and pr[0][0] < rs[-1][0], (len(pr), len(rs)))
    gold = ('chemlab run cytiva_biacoret200 load {chip} --type {ct}\nchemlab run cytiva_biacoret200 prime\n'
            'chemlab run cytiva_biacoret200 wait --max 30min\nchemlab run cytiva_biacoret200 set-temp {t}C\n'
            'chemlab run cytiva_biacoret200 start {run} samples=R1B1 contact={c}s dissociation={d}s flow={f}uL/min path={p} ref={r} rate={hz}\n'
            'chemlab run cytiva_biacoret200 wait --max 4h\nchemlab run cytiva_biacoret200 data {run} --save-to {fn}\nhead -c 200 {fn}').format(
                chip=chip, ct=ctype, t=temp, run=run, c=contact, d=diss, f=flow, p=path, r=ref, hz=rate, fn=fname)
    return {'params': {'chip': chip, 'chip_type': ctype, 'temperature_C': temp, 'flow_uL_min': flow, 'contact_s': contact,
                       'dissociation_s': diss, 'path': path, 'ref': ref, 'rate_hz': rate, 'run': run, 'file': fname},
            'check': check, 'gold': gold, 'time_budget_s': 5 * 3600,
            'instruction': 'On the Biacore T200 (cytiva_biacoret200), dock a new %s sensor chip named %s, prime the system, set the analysis '
                           'temperature to %d °C, and run "%s": one cycle injecting the running buffer from rack position R1B1 for %d s '
                           '(%d s dissociation) at %d µL/min over flow cells %s with reference subtraction %s at %d Hz. Save the run\'s '
                           'report points into %s.' % (ctype, chip, temp, run, contact, diss, flow, path, ref, rate, fname)}


# ====================================================================== ITC
def syringe_solution(c):
    """The solution of the last syringe fill (the tube placed before the last syringe.load; no state slot holds it)."""
    loads = s_calls(c, ITC, 'syringe.load')
    tubes = [x for x in s_calls(c, ITC, 'tube.place') if loads and x[0] < loads[-1][0]]
    return tubes[-1][3].get('solution_id') if tubes else None


@gen('ba07_itc_titration', 'temperature, reference power, stirring, initial delay, injection scheme (count x volume), spacing, '
                           'experiment id, report file')
def ba07(R):
    temp = grid(R, 20, 37, 1)
    ref = pick(R, [2, 5, 10])
    stir = pick(R, [500, 750, 1000])
    delay = pick(R, [60, 120, 180])
    vol, n = pick(R, [(v, k) for v in (1.5, 2.0, 2.5, 3.0) for k in range(10, 20) if 24.0 <= 0.4 + k * v <= 38.0])
    dur = {1.5: 3.0, 2.0: 4.0, 2.5: 5.0, 3.0: 6.0}[vol]
    spacing = pick(R, [120, 150, 180])
    exp = pick(R, ['ca1', 'ca2', 'edta_ca', 'run%d' % R.randint(1, 99)])
    fname = report_name(R, 'n')

    def check(c):
        e = c.ev(ITC)
        fit = ask(c, ITC, 'data.analyze', {'experiment_id': exp, 'model': 'one_set_of_sites', 'exclude_injections': [1]}) or {}
        nn = next((p['value'] for p in fit.get('parameters') or [] if p.get('name') == 'n'), None)
        c.near('%s is the fitted n (±0.01)' % fname, c.number_file(fname), nn if nn is not None else -1, 0.01)
        c.equal('experiment %s completed' % exp, (e.get('run.experiment_id'), e.get('run.state')), (exp, 'completed'))
        c.near('n is about 1 for Ca2+ / EDTA', nn, 1.0, 0.15)
        m = c.native(ITC, 'method.set')
        a = (m[-1][1].get('arguments') or {}) if m else {}
        inj = a.get('injections') or []
        c.add('%d °C, 1 + %d injections, %d s apart' % (temp, n, spacing), abs((a.get('temperature_k') or 0) - (K0 + temp)) < 1e-6 and len(inj) == n + 1
              and all(abs(x.get('spacing_s', 0) - spacing) < 1e-6 for x in inj), (a.get('temperature_k'), len(inj)))
        c.add('%d µcal/s, high feedback, %d rpm, %d s delay' % (ref, stir, delay), s_near(a.get('reference_power_w'), ref * 4.184e-6, 1e-8)
              and a.get('feedback') == 'high' and s_near(a.get('stir_rate_hz'), stir / 60.0, 1e-6) and s_near(a.get('initial_delay_s'), float(delay), 1e-6),
              (a.get('reference_power_w'), a.get('feedback'), a.get('stir_rate_hz'), a.get('initial_delay_s')))
        c.equal('0.4 µL then %d x %s µL' % (n, fmt(vol)), [round((x.get('volume_m3') or 0) * 1e9, 3) for x in inj], [0.4] + [round(vol, 3)] * n)
        c.add('cell 0.1 mM, syringe 1 mM', s_near(a.get('cell_concentration_mol_m3'), 0.1, 1e-9) and s_near(a.get('syringe_concentration_mol_m3'), 1.0, 1e-9),
              (a.get('cell_concentration_mol_m3'), a.get('syringe_concentration_mol_m3')))
        c.equal('edta in the cell, ca in the syringe', (e.get('cell.solution_id'), syringe_solution(c)), ('edta', 'ca'))
        fits = [x[3] for x in s_calls(c, ITC, 'data.analyze') if x[3].get('experiment_id') == exp]     # (as the source task)
        c.add('%s fitted with one set of sites, the first injection left out' % exp, any(f.get('model') == 'one_set_of_sites'
              and sorted(f.get('exclude_injections') or []) == [1] for f in fits), [(f.get('model'), f.get('exclude_injections')) for f in fits])
    gold = ('chemlab run malvern_microcalpeaq method temp={t}C ref={r}ucal/s feedback=high stir={s}rpm delay={d}s \\\n'
            '    injections=0.4uL@0.8s,{n}x{v}uL@{du}s spacing={sp}s cell=0.1mM syringe=1mM\n'
            'chemlab run malvern_microcalpeaq load edta --into cell\nchemlab run malvern_microcalpeaq load ca --into syringe\n'
            'chemlab run malvern_microcalpeaq start {e}\nchemlab run malvern_microcalpeaq wait --max 4h\n'
            "chemlab run malvern_microcalpeaq analyze one_set_of_sites exclude=1 --json | jq -r '.evaluation.parameters[] | select(.name==\"n\") | .value' > {f}\n"
            'cat {f}').format(t=temp, r=ref, s=stir, d=delay, n=n, v=fmt(vol), du=fmt(dur), sp=spacing, e=exp, f=fname)
    return {'params': {'temperature_C': temp, 'ref_ucal_s': ref, 'stir_rpm': stir, 'delay_s': delay, 'n_injections': n, 'volume_uL': vol,
                       'spacing_s': spacing, 'experiment': exp, 'file': fname},
            'check': check, 'gold': gold, 'time_budget_s': 4 * 3600,
            'instruction': 'On the PEAQ-ITC (malvern_microcalpeaq), titrate 1 mM CaCl2 ("ca", into the syringe) into 0.1 mM EDTA ("edta", in '
                           'the cell) at %d °C: reference power %d µcal/s, high feedback, %d rpm, %d s initial delay, a 0.4 µL injection (0.8 s) '
                           'then %d injections of %s µL (%s s each), %d s apart. Run it as experiment %s, fit one set of sites (leave out the '
                           'first injection) and write the stoichiometry n into %s.' % (temp, ref, stir, delay, n, fmt(vol), fmt(dur), spacing, exp, fname)}


@gen('ba08_recover_itc_syringe', 'experiment id, what is missing (syringe not loaded / cell and syringe empty)')
def ba08(R):
    exp = pick(R, ['e5', 'e6', 'exp_%d' % R.randint(1, 99), 'ca_run'])
    missing = pick(R, ['syringe', 'both'])        # (a filled syringe without a filled cell needs the 9-step load: not set up)

    def world(lab):
        world_call(lab, ITC, 'pipette.move', {'location': 'rest'})
        lab.backend.advance(40)
        if missing == 'syringe':
            world_call(lab, ITC, 'cell.load', {'solution_id': 'edta', 'volume_m3': 3e-7, 'rinse': True})
        world_call(lab, ITC, 'method.set', {'temperature_k': K0 + 25, 'reference_power_w': 2.092e-5, 'feedback': 'high', 'stir_rate_hz': 12.5,
                                            'initial_delay_s': 60.0, 'injections': ITC_SHORT, 'cell_concentration_mol_m3': 0.1,
                                            'syringe_concentration_mol_m3': 1.0})

    def check(c):
        e = c.ev(ITC)
        c.equal('experiment %s completed' % exp, (e.get('run.experiment_id'), e.get('run.state')), (exp, 'completed'))
        c.equal('cell holds edta', e.get('cell.solution_id'), 'edta')
        c.equal('the syringe was filled with ca', syringe_solution(c), 'ca')
    fix = {'syringe': ['SYRINGE_NOT_LOADED', 'load ca --into syringe'], 'cell': ['CELL_EMPTY', 'load edta --into cell'],
           'both': ['', 'load edta --into cell\n    chemlab run malvern_microcalpeaq load ca --into syringe']}[missing]
    gold = ('chemlab run malvern_microcalpeaq start {e} --json > s.json; rc=$?\nif [ $rc -eq 3 ]; then\n'
            '  jq -r \'.error.code + ": " + .error.fix\' s.json\n'
            '  chemlab run malvern_microcalpeaq status\n'
            '  chemlab run malvern_microcalpeaq {fx}\n  chemlab run malvern_microcalpeaq start {e}\nfi\n'
            'chemlab run malvern_microcalpeaq wait --max 3h').format(e=exp, fx=fix[1] if missing != 'syringe' else fix[1])
    state = {'syringe': 'has EDTA in its cell and the method set', 'cell': 'has its method set (the cell has not been filled yet)',
             'both': 'has its method set; neither the cell nor the syringe has been filled yet'}[missing]
    return {'params': {'experiment': exp, 'missing': missing}, 'world': world, 'check': check, 'gold': gold,
            'kind': 'recovery: %s not loaded' % ('cell and syringe' if missing == 'both' else missing),
            'instruction': 'The PEAQ-ITC (malvern_microcalpeaq) %s. Run experiment %s titrating the CaCl2 solution "ca" into the EDTA solution '
                           '"edta" (cell), and wait until it has finished.' % (state, exp)}


# ====================================================================== cytometer
@gen('ba09_cytometer_record', 'events, record id, report file')
def ba09(R):
    ev = pick(R, [1000, 2000, 2500, 3000, 4000, 6000, 8000, 10000])
    rid = pick(R, ['pbmc2', 'cd4_check', 'run_%d' % R.randint(1, 99), 'sample_a'])
    fname = report_name(R, 'events')

    def check(c):
        e = c.ev(FACS)
        recs = (ask(c, FACS, 'records.list', {}) or {}).get('records') or []
        r = next((x for x in recs if x.get('record_id') == rid), None)
        c.add('record %s with %d events' % (rid, ev), bool(r) and r.get('events') == ev, r)
        c.near('%s says %d' % (fname, ev), c.number_file(fname), ev, 0)
        c.equal('tube unloaded', e.get('sample.tube_id'), None)
        c.equal('fluidics ready', e.get('fluidics.state'), 'ready')
    gold = ('chemlab run bd_facsariaiii prime\nchemlab run bd_facsariaiii load t1\nchemlab run bd_facsariaiii start {r} --events {n}\n'
            'chemlab run bd_facsariaiii wait --max 30min\nchemlab run bd_facsariaiii data {r} --json | jq -r .record.total_events > {f}\n'
            'chemlab run bd_facsariaiii stop\nchemlab run bd_facsariaiii unload\ncat {f}').format(r=rid, n=ev, f=fname)
    return {'params': {'events': ev, 'record': rid, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'On the FACSAria III (bd_facsariaiii), start up the fluidics, load tube t1, record %d events as record %s, write the '
                           'number of recorded events into %s, then stop acquiring and unload the tube.' % (ev, rid, fname)}


@gen('ba10_recover_stream_off', 'sample chamber temperature, sample agitation (the fluidics are not started)')
def ba10(R):
    temp = pick(R, [4, 20, 37])
    agit = pick(R, ['off', '100_rpm', '200_rpm', '300_rpm', None, None])
    if temp == 4 and agit is None:
        agit = '300_rpm'

    def check(c):
        e = c.ev(FACS)
        c.equal('tube t1 up and acquiring', (e.get('sample.tube_id'), e.get('sample.acquiring')), ('t1', True))
        c.near('sample chamber set to %d °C' % temp, e.get('sample.temperature_setpoint_k'), K0 + temp, 1e-6)
        if agit:
            hz = {'off': 0.0, '100_rpm': 100 / 60.0, '200_rpm': 200 / 60.0, '300_rpm': 300 / 60.0}[agit]
            c.near('sample agitation %s' % agit, e.get('sample.agitation_rate_hz'), hz, 1e-6)
    gold = ('chemlab run bd_facsariaiii load t1 --json > l.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "STREAM_OFF"\' l.json >/dev/null; then\n  jq -r .error.fix l.json\n'
            '  chemlab run bd_facsariaiii prime\n  chemlab run bd_facsariaiii load t1\nfi\nchemlab run bd_facsariaiii set-temp %dC' % temp
            + ('\nchemlab call bd_facsariaiii sample.agitation --speed %s' % agit if agit else ''))
    return {'params': {'temperature_C': temp, 'agitation': agit}, 'check': check, 'gold': gold,
            'instruction': 'Load tube t1 on the FACSAria III (bd_facsariaiii) so that it acquires, and set the sample chamber to %d °C%s.' % (
                temp, ('' if not agit else ' with sample agitation %s' % ('off' if agit == 'off' else agit.replace('_', ' '))))}
