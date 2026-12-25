"""Imaging generators (source: compile/tasks/imaging_tasks.py; world: imaging_world.py).

Values (contract ranges, narrowed to everyday imaging settings; the runtimes refuse what they cannot do):
* JEOL JSM-IT200 SEM: 5-20 kV, 500-20000x, frames 640x480 / 1280x960, dwell 10-40 µs.
* JEOL JEM-1400Flash TEM: 10 000-200 000x, camera exposure 0.5-2 s.
* KEYENCE VK-X3000: measuring objectives 10x / 20x / 50x (the 2.5x viewing objective cannot measure).
* Evident BX53-P: objectives 4x / 10x / 40x / 100x of its turret, lamp 30-90 %, exposure 10-200 ms; slide id varied.
* Park NX10: scan 1-20 µm, 64-256 lines, 0.5-2 Hz.  NaioSTM: 5-50 nm, 32-128 points per line.
* Bruker X4 POSEIDON: geometric magnification 2-5x, 0.05-0.5 s, binning 2x2 / 4x4; the pellet height (4-10 mm, world sample
  geometry) decides where the chuck must stand for the beam 400 mm above the bench (z = 400 mm - h / 2).
* iBright FL1500: the agarose gel (world sample id varied) in nucleic-acid gel mode.
"""
import copy

from . import gen, pick, grid, fmt, report_name
from ...compile.tasks.strict_checks import calls as s_calls, last_args as s_last, near as s_near, job_status_checked
from ...compile.tasks.imaging_tasks import focused_before
from ...compile.tasks import imaging_world as IW
from ...compile.tasks.imaging_tasks import (with_steps, op, record_file, ev_record, job_states, SEM, TEM, VK, BX, NX, STM, CT, IB,
                                            SEM_PUMPED, TEM_BEAM_ON)


def patched(slug, fn):
    """The imaging world with fn(steps) editing one member's world steps."""
    def config(c):
        c = IW.config(c)
        for e in c['instruments']:
            if e['asset_type_id'].split('.', 1)[1] == slug:
                fn(e['setup'])
        return c
    return config


# ====================================================================== SEM / TEM
@gen('im01_sem_image', 'accelerating voltage, magnification, frame size, dwell time, report file')
def im01(R):
    kv = pick(R, [5, 8, 10, 12, 15, 20])
    mag = pick(R, [500, 1000, 2000, 3000, 5000, 10000, 20000])
    px = pick(R, ['640x480', '1280x960'])
    dwell = pick(R, [10, 20, 30, 40])
    if (kv, mag, px) == (10, 2000, '640x480'):
        mag = 3000
    elif (kv, mag, px, dwell) == (15, 500, '1280x960', 20):     # the source task's
        mag = 1000
    fname = report_name(R, 'sem', '.json')

    def check(c):
        e = c.ev(SEM)
        rec = record_file(c, fname) or {}
        rid = (rec.get('result') or {}).get('image_id')
        truth = ev_record(c, SEM, 'image.result', {'image_id': rid}) if rid else None
        c.add('%s holds an image record of the SEM' % fname, bool(truth) and truth.get('status') == 'completed', rid)
        c.equal('specimen fe_si_polished on the holder', e.get('specimen.loaded_id'), 'fe_si_polished')
        c.equal('chamber at high vacuum', e.get('vacuum.state'), 'hv_ready')
        c.near('the image was taken at %dx' % mag, (truth or {}).get('magnification'), float(mag), 1e-6)
        c.near('the image was taken at %d kV' % kv, (truth or {}).get('accelerating_voltage_v'), kv * 1000.0, 1.0)
        c.equal('the image is %s' % px, (truth or {}).get('pixels'), px)
        focused_before(c, SEM, 'optics.autofocus')
        acq = s_calls(c, SEM, 'image.acquire')
        c.near('%d µs dwell' % dwell, acq[-1][3].get('dwell_s') if acq else None, dwell * 1e-6, 1e-12)
    gold = ('chemlab run jeol_jsmit200 load fe_si_polished\nchemlab run jeol_jsmit200 vacuum pump --wait\n'
            'chemlab run jeol_jsmit200 source on --kv {kv}kV --wait\nchemlab run jeol_jsmit200 focus auto\nchemlab run jeol_jsmit200 zoom {m}x\n'
            'chemlab run jeol_jsmit200 acquire --pixels {px} --dwell {d}us --wait\nchemlab run jeol_jsmit200 result --save-to {f}').format(
                kv=kv, m=mag, px=px, d=dwell, f=fname)
    return {'params': {'kV': kv, 'magnification': mag, 'pixels': px, 'dwell_us': dwell, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'Image the polished Fe-Si specimen (fe_si_polished, on the bench) in the JEOL SEM (jeol_jsmit200) at %d kV and %dx: load '
                           'it, pump the chamber down, switch the beam on, autofocus, take a %s image with %d µs dwell and save its record as %s '
                           'in your work dir.' % (kv, mag, px, dwell, fname)}


@gen('im02_sem_recover_vacuum', 'how long the chamber has been pumped (the chamber is under vacuum when loading), whether the beam is '
                                'switched on afterwards (and at which voltage)')
def im02(R):
    pumped = pick(R, [240.0, 600.0])
    beam = pick(R, [None, None, 5, 10, 15])
    steps = [op('vacuum.evacuate', {}), {'advance_s': pumped}]

    def check(c):
        e = c.ev(SEM)
        c.equal('specimen fe_si_polished on the holder', e.get('specimen.loaded_id'), 'fe_si_polished')
        c.equal('chamber pumped down again', e.get('vacuum.state'), 'hv_ready')
        c.equal('drawer closed', e.get('chamber.door_state'), 'closed')
        if beam:
            c.near('beam on at %d kV' % beam, e.get('beam.accelerating_voltage_v'), beam * 1000.0, 1.0)
    gold = ('chemlab run jeol_jsmit200 load fe_si_polished --json > l.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.fix' l.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "NOT_VENTED"\' l.json >/dev/null; then\n  chemlab run jeol_jsmit200 vacuum vent --wait\n'
            '  chemlab run jeol_jsmit200 load fe_si_polished\nfi\nchemlab run jeol_jsmit200 vacuum pump --wait\n' +
            ('chemlab run jeol_jsmit200 source on --kv %dkV --wait\n' % beam if beam else '') + 'chemlab run jeol_jsmit200 status')
    return {'params': {'pumped_s': pumped, 'beam_kV': beam}, 'config': with_steps(SEM, steps), 'check': check, 'gold': gold,
            'instruction': 'Load the specimen fe_si_polished into the SEM (jeol_jsmit200) and leave the chamber pumped down again, ready for imaging%s.' % (
                (', with the beam on at %d kV' % beam) if beam else '')}


@gen('im03_tem_image', 'magnification, camera exposure, report file')
def im03(R):
    mag = pick(R, [10000, 20000, 30000, 80000, 100000, 150000, 200000])
    exp = pick(R, [0.5, 1, 1.5, 2])
    fname = report_name(R, 'tem')

    def check(c):
        e = c.ev(TEM)
        rid = c.work_file(fname)
        truth = ev_record(c, TEM, 'image.result', {'image_id': rid}) if rid else None
        c.add('%s names a completed TEM image' % fname, bool(truth) and truth.get('status') == 'completed', rid)
        c.equal('holder in the column', e.get('holder.position'), 'column')
        c.equal('grid au_np_on_carbon in the quick-change holder', (e.get('holder.grids') or {}).get('quick_change'), 'au_np_on_carbon')
        c.equal('filament saturated', e.get('filament.state'), 'saturated')
        c.near('magnification %dx' % mag, e.get('optics.magnification'), float(mag), 1e-6)
        c.near('that image was taken at %dx' % mag, (truth or {}).get('magnification'), float(mag), 1e-6)
        c.near('that image was a %s s exposure' % fmt(exp), (truth or {}).get('exposure_s'), float(exp), 1e-6)
        focused_before(c, TEM, 'optics.auto_focus')
    gold = ('chemlab run jeol_jem1400flash load au_np_on_carbon\nchemlab run jeol_jem1400flash source on --wait\nchemlab run jeol_jem1400flash zoom {m}x\n'
            'chemlab run jeol_jem1400flash focus auto\nchemlab run jeol_jem1400flash acquire --exposure {x}s --wait\n'
            'chemlab run jeol_jem1400flash result --json | jq -r .record_id > {f}; cat {f}').format(m=mag, x=fmt(exp), f=fname)
    return {'params': {'magnification': mag, 'exposure_s': exp, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'In the TEM (jeol_jem1400flash), load the grid au_np_on_carbon, switch the beam on (120 kV as set), set %dx, autofocus and '
                           'take a %s s camera image. Write the image record id into %s.' % (mag, fmt(exp), fname)}


@gen('im04_tem_recover_beam', 'the beam state when loading (high tension only / filament lit), whether the beam is lit again afterwards')
def im04(R):
    state = pick(R, ['ht_and_filament', 'ht_and_filament', 'ht_only'])
    relight = R.random() < 0.4
    steps = TEM_BEAM_ON if state == 'ht_and_filament' else [{'advance_s': 150.0}, op('ht.set_on', {'on': True}), {'advance_s': 140.0}]

    def check(c):
        e = c.ev(TEM)
        c.equal('holder in the column', e.get('holder.position'), 'column')
        c.equal('grid au_np_on_carbon in the quick-change holder', (e.get('holder.grids') or {}).get('quick_change'), 'au_np_on_carbon')
        if relight:
            c.equal('filament saturated again', e.get('filament.state'), 'saturated')
    gold = ('chemlab run jeol_jem1400flash load au_np_on_carbon --json > l.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.fix' l.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "BEAM_ON"\' l.json >/dev/null; then\n  chemlab run jeol_jem1400flash source off\n'
            '  chemlab run jeol_jem1400flash load au_np_on_carbon\nfi\n' + ('chemlab run jeol_jem1400flash source on --wait\n' if relight else '') +
            'chemlab run jeol_jem1400flash status')
    return {'params': {'beam_state': state, 'relight': relight}, 'config': with_steps(TEM, steps), 'check': check, 'gold': gold,
            'instruction': 'Load the grid au_np_on_carbon into the column of the TEM (jeol_jem1400flash) with the quick-change holder%s.' % (
                ', then switch the beam on again' if relight else '')}


# ====================================================================== optical
@gen('im05_vk_recover_objective', 'measuring objective (10x / 20x / 50x), report file (the 2.5x viewing objective is in)')
def im05(R):
    obj = pick(R, ['10x', '20x', '50x'])
    fname = report_name(R, 'vk', '.json')

    def check(c):
        e = c.ev(VK)
        rid = e.get('result.last_record_id')
        rec = record_file(c, fname) or {}
        c.add('a height map was measured', bool(rid), rid)
        c.equal('sample on the stage', (e.get('sample.on_stage') or {}).get('sample_id'), 'sio2_step_on_si')
        c.equal('the %s objective in use' % obj, e.get('head.objective'), obj)
        c.equal('%s holds that record' % fname, rec.get('record_id'), rid)
    gold = ('chemlab run keyence_vkx3000 load sio2_step_on_si\nchemlab run keyence_vkx3000 focus auto --wait --json > f.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "LENS_NOT_FOR_MEASURING"\' f.json >/dev/null; then\n  jq -r .error.fix f.json\n'
            '  chemlab run keyence_vkx3000 zoom --objective {o}\n  chemlab run keyence_vkx3000 focus auto --wait\nfi\n'
            'chemlab run keyence_vkx3000 acquire --wait --max 1h\nchemlab run keyence_vkx3000 result --save-to {f}').format(o=obj, f=fname)
    return {'params': {'objective': obj, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'Measure the 3D height map of the sample sio2_step_on_si on the KEYENCE VK-X (keyence_vkx3000) with the %s objective; the '
                           'head is already coarse-focused near the stage. Save the measurement record as %s.' % (obj, fname)}


@gen('im06_bx53_polarized', 'slide id, objective (4x-100x), lamp level, camera exposure')
def im06(R):
    sid = pick(R, ['quartz_section', 'granite_ts1', 'basalt_ts', 'section_%d' % R.randint(1, 30)])
    obj = pick(R, [4, 10, 40, 100])
    lamp = grid(R, 30, 90, 10)
    exp = pick(R, [10, 20, 50, 100, 200])
    if (obj, lamp, exp) == (40, 70, 50):
        exp = 100

    def edit(steps):
        for st in steps:
            if st.get('capability') == 'sample.provide':
                a = copy.deepcopy(IW.SLIDE)
                a['sample_id'] = sid
                st['arguments'] = a

    def check(c):
        e = c.ev(BX)
        c.add('an image was taken', bool(e.get('result.last_record_id')), e.get('result.last_record_id'))
        c.equal('slide %s on the stage' % sid, e.get('sample.on_stage'), sid)
        c.near('%dx objective' % obj, e.get('objective.magnification'), float(obj), 1e-9)
        c.near('lamp at %d %%' % lamp, e.get('illumination.level'), lamp / 100.0, 1e-9)
        c.near('camera exposure %d ms' % exp, e.get('camera.exposure_s'), exp / 1000.0, 1e-9)
    return {'params': {'slide': sid, 'objective': obj, 'lamp_pct': lamp, 'exposure_ms': exp}, 'config': patched('evident_bx53p', edit), 'check': check,
            'instruction': 'On the BX53-P polarizing microscope (evident_bx53p) put the thin section %s on the stage, use the %dx objective, set the '
                           'lamp to %d %% and take a camera image with %d ms exposure.' % (sid, obj, lamp, exp),
            'gold': 'chemlab run evident_bx53p load %s\nchemlab run evident_bx53p zoom --objective %dx\nchemlab run evident_bx53p source on --level %d%%\n'
                    'chemlab run evident_bx53p acquire --exposure %dms --wait' % (sid, obj, lamp, exp)}


# ====================================================================== scanning probes
@gen('im07_afm_scan_job', 'scan size, lines, line rate')
def im07(R):
    size = pick(R, [1, 2, 5, 10, 20])
    lines = pick(R, [64, 128, 256])
    rate = pick(R, [0.5, 1, 2])
    if (size, lines, rate) == (5, 128, 1):
        lines = 256

    def check(c):
        e = c.ev(NX)
        c.add('a scan record exists', bool(e.get('result.last_record_id')), e.get('result.last_record_id'))
        c.equal('tip retracted at the end', e.get('engage.state'), 'retracted')
        jobs = job_states(c, NX)
        c.add('the scan was followed as a job that completed', any('AFM scan' in d and s in ('completed', 'succeeded') for _, d, s in jobs), jobs)
        sc = s_calls(c, NX, 'scan.start')                     # (strict: the scan the instrument got, any route)
        a = sc[-1][3] if sc else {}
        c.add('%d µm, %d lines at %s Hz' % (size, lines, fmt(rate)), s_near(a.get('size_m'), size * 1e-6, 1e-12) and a.get('pixels_y') == lines
              and s_near(a.get('rate_hz'), float(rate), 1e-9), (a.get('size_m'), a.get('pixels_y'), a.get('rate_hz')))
        c.equal('the grating on the chuck', (e.get('sample.on_chuck') or {}).get('sample_id'), 'grating')
        job_status_checked(c, NX)
    gold = ('chemlab run park_nx10 load grating\nchemlab run park_nx10 source on\nchemlab run park_nx10 approach --wait --max 30min\n'
            'job=$(chemlab run park_nx10 acquire --size {s}um --pixels {l} --rate {r}Hz --json | jq -r .job)\necho "job: $job"\n'
            'chemlab status "$job"\nchemlab wait "$job" --max 3h\nchemlab run park_nx10 retract').format(s=size, l=lines, r=fmt(rate))
    return {'params': {'size_um': size, 'lines': lines, 'rate_hz': rate}, 'check': check, 'gold': gold, 'time_budget_s': 4 * 3600,
            'instruction': 'Image the calibration grating (grating) with the Park NX10 AFM: load it, switch the deflection laser on and approach, then '
                           'start a %d µm scan with %d lines at %s Hz as a job (do not block on it), check its status, wait for it, and finally '
                           'retract the tip.' % (size, lines, fmt(rate))}


@gen('im08_stm_report', 'image size, points per line, report file')
def im08(R):
    size = pick(R, [5, 10, 20, 50])
    pts = pick(R, [32, 64, 128])
    if (size, pts) == (10, 64):
        pts = 128
    fname = report_name(R, 'stm')

    def check(c):
        e = c.ev(STM)
        rid = e.get('result.last_record_id')
        c.equal('%s names the STM image' % fname, c.work_file(fname), rid if rid else '<none>')
        c.add('an STM image exists', bool(rid), rid)
        c.equal('sample hopg in the head', e.get('holder.sample_id'), 'hopg')
        sc = s_calls(c, STM, 'scan.start')                    # (strict: the scan the instrument got, any route)
        a = sc[-1][3] if sc else {}
        c.add('%d nm, %d points per line' % (size, pts), s_near(a.get('image_size_m'), size * 1e-9, 1e-14) and a.get('points') == pts,
              (a.get('image_size_m'), a.get('points')))
    gold = ('chemlab run nanosurf_naiostm load hopg\nchemlab run nanosurf_naiostm approach --wait --max 30min\n'
            'chemlab run nanosurf_naiostm acquire --size {s}nm --points {p} --wait --max 2h\n'
            'chemlab run nanosurf_naiostm result --json | jq -r .record_id > {f}; cat {f}').format(s=size, p=pts, f=fname)
    return {'params': {'size_nm': size, 'points': pts, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'Take a %d nm STM image (%d points per line) of the HOPG sample (hopg) with the NaioSTM (nanosurf_naiostm) and write the '
                           'record id into %s.' % (size, pts, fname)}


# ====================================================================== CT, gel imager
@gen('im09_ct_recover_field', 'pellet height (the chuck position for the beam), geometric magnification, exposure, binning '
                              '(the sample is not in the beam)')
def im09(R):
    h = pick(R, [4, 5, 6, 8, 10])
    mag = pick(R, [2, 2.5, 3, 4, 5])
    exp = pick(R, [0.05, 0.1, 0.2, 0.5])
    binning = pick(R, ['2x2', '4x4'])
    if (h, mag, exp, binning) == (6, 3, 0.1, '4x4'):
        exp = 0.2
    z = 400.0 - h / 2.0

    def edit(steps):
        for st in steps:
            if st.get('capability') == 'sample.provide':
                a = copy.deepcopy(IW.CT_SAMPLE)
                a['height_m'] = h * 1e-3
                a['layers'][0]['thickness_m'] = h * 1e-3
                a['cracks'][0]['center_m'][2] = h * 0.5e-3
                st['arguments'] = a

    def check(c):
        e = c.ev(CT)
        rid = e.get('result.last_record_id') or ''
        c.add('a projection scan was recorded', rid.startswith('PJ'), rid)
        c.near('geometric magnification %sx' % fmt(mag), e.get('geometry.magnification'), float(mag), 0.01)
        c.near('sample raised into the beam (chuck top near %s mm)' % fmt(z), e.get('stage.chuck_z_m'), z / 1000.0, 0.002)
        a = s_last(c, CT, 'scan.configure', before='scan.start') or {}
        c.add('%s s per projection, %s binning' % (fmt(exp), binning), s_near(a.get('exposure_s'), float(exp), 1e-9) and a.get('binning') == binning,
              (a.get('exposure_s'), a.get('binning')))
    gold = ('chemlab run bruker_x4poseidon load alumina_pellet\nchemlab run bruker_x4poseidon source on --wait\nchemlab run bruker_x4poseidon zoom {m}x\n'
            'chemlab run bruker_x4poseidon acquire --exposure {x}s --binning {b} --wait --max 3h --json > a.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "NOT_IN_FIELD"\' a.json >/dev/null; then\n  jq -r .error.fix a.json\n'
            '  chemlab run bruker_x4poseidon move --z {z}mm\n  chemlab run bruker_x4poseidon acquire --exposure {x}s --binning {b} --wait --max 3h\nfi\n'
            'chemlab run bruker_x4poseidon status').format(m=fmt(mag), x=fmt(exp), b=binning, z=fmt(z))
    return {'params': {'pellet_mm': h, 'magnification': mag, 'exposure_s': exp, 'binning': binning}, 'config': patched('bruker_x4poseidon', edit),
            'check': check, 'gold': gold, 'time_budget_s': 4 * 3600,
            'instruction': 'Take a micro-CT scan of alumina_pellet (a %d mm high pellet) on the Bruker X4 POSEIDON (bruker_x4poseidon) at %sx geometric '
                           'magnification, %s s per projection and %s binning. The X-ray beam runs 400 mm above the bench.' % (h, fmt(mag), fmt(exp), binning)}


@gen('im10_gel_recover_mode', 'gel id, report file (no imaging mode chosen)')
def im10(R):
    gid = pick(R, ['gel1', 'gel2', 'pcr_gel', 'agarose_%d' % R.randint(1, 20)])
    if gid == 'gel1':
        gid = 'gel_a'
    fname = report_name(R, 'gel', '.json')

    def edit(steps):
        for st in steps:
            if st.get('capability') == 'sample.provide':
                a = copy.deepcopy(IW.GEL)
                a['sample_id'] = gid
                st['arguments'] = a

    def check(c):
        e = c.ev(IB)
        rid = e.get('result.last_image_id')
        rec = record_file(c, fname) or {}
        c.add('an image was captured', bool(rid), rid)
        c.equal('nucleic-acid gel mode', e.get('mode'), 'nucleic_acid_gels')
        c.equal('%s holds it' % fname, rec.get('record_id'), rid)
        c.equal('the gel %s is in the imager' % gid, e.get('sample.on_stage'), gid)
    gold = ('chemlab run thermo_ibrightfl1500 load {g}\nchemlab run thermo_ibrightfl1500 acquire --wait --json > a.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "NO_MODE"\' a.json >/dev/null; then\n  jq -r .error.fix a.json\n'
            '  chemlab run thermo_ibrightfl1500 acquire --mode nucleic_acid_gels --wait\nfi\n'
            "chemlab run thermo_ibrightfl1500 result --json | jq '{{record_id: .record_id}}' > {f}; cat {f}").format(g=gid, f=fname)
    return {'params': {'gel': gid, 'file': fname}, 'config': patched('thermo_ibrightfl1500', edit), 'check': check, 'gold': gold,
            'instruction': 'Capture an image of the agarose gel %s in the iBright imager (thermo_ibrightfl1500) as a nucleic-acid gel and save its record '
                           'id as %s ({"record_id": ...}).' % (gid, fname)}
