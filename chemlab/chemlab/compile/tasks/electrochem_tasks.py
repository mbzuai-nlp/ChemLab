"""electrochem class acceptance tasks (6): gold solutions use `chemlab run`; the checkers read the evaluator view (true film mass,
currents, positions) and the agent's report files.  World: tasks/electrochem_world.py plus per-task host steps."""
import json

from .common import run_suite
from .electrochem_world import config as world_config
from .checks_common import last_args, native_calls, text_has, used_job, world_call
from .strict_checks import near

GAMRY, EQCM, SECM, RRDE = 'gamry_reference620', 'ch_chi440c', 'ch_chi920d', 'pine_wavevortex10'
RPM = 2 * 3.141592653589793 / 60


# ------------------------------------------------------------------ worlds
def w_gamry_cell_only(lab):
    """A colleague switched the potentiostat on, set a potential step and registered only the cell."""
    world_call(lab, GAMRY, 'power.set', {'enabled': True})
    world_call(lab, GAMRY, 'slot.set_connection', {'port_id': 'cell', 'connection_id': 'cell_01'})
    world_call(lab, GAMRY, 'electrochem.configure_waveform', {'program': {'mode': 'potential', 'sample_interval_s': 0.1, 'values': [0.5] * 20}})


def w_rrde_enclosure_open(lab):
    """The rotator was turning at 1000 rpm when someone opened the enclosure window (the motor stops)."""
    world_call(lab, RRDE, 'power.set', {'enabled': True})
    world_call(lab, RRDE, 'speed.set', {'angular_speed_rad_s': 1000 * RPM})
    world_call(lab, RRDE, 'motor.run', {'enabled': True})
    lab.backend.advance(3)
    world_call(lab, RRDE, 'enclosure.set', {'lift_m': 0.285})
    lab.backend.advance(3)


# ------------------------------------------------------------------ checkers
# ec01: the world's cell is 1 mM Fe(III) / Fe(II) on a SHE reference (electrochem_world.GAMRY_CELL, E0 0.771 V);
# the scan 1.1 -> 0.5 V -> 1.1 V crosses the couple (reduction peak ~0.742 V, re-oxidation ~0.800 V: fix round G, G3) - the old
# 0.6 -> -0.2 V window lay wholly cathodic of E0 (a decaying current, no peaks) and its values were the help example's
CV_E1, CV_E2, CV_RATE_MV_S, CV_STEP_MV, CV_FILE = 1.1, 0.5, 100, 1, 'cv_fe.json'
CV_IDS = ('pt_we', 'ref_01', 'ce_02', 'cell_01')
CV_N = int(round(2 * (CV_E1 - CV_E2) * 1000 / CV_STEP_MV)) + 1          # 1201 points
CV_DT = CV_STEP_MV / float(CV_RATE_MV_S)                               # 10 ms per point


def c_gamry_cv(c):
    e = c.ev(GAMRY)
    prog = e.get('waveform.program') or {}
    vals = prog.get('values') or []
    c.equal('waveform played to the end', e.get('waveform.status'), 'completed')
    c.add('cv from 1.1 V to 0.5 V and back', bool(vals) and abs(vals[0] - CV_E1) < 1e-9 and abs(min(vals) - CV_E2) < 1e-9
          and abs(vals[-1] - CV_E1) < 1e-9, (vals[:2], min(vals) if vals else None, vals[-1:]))
    c.near('1 mV steps at 100 mV/s (10 ms per point)', prog.get('sample_interval_s'), CV_DT, 1e-9)
    c.equal('%d points played' % CV_N, e.get('waveform.sample_count'), CV_N)
    t = c.work_file(CV_FILE)
    try:
        n = len(((json.loads(t) or {}).get('data') or {}).get('samples') or []) if t else 0
    except ValueError:
        n = 0
    c.equal('%s holds the %d recorded samples' % (CV_FILE, CV_N), n, CV_N)
    used_job(c, GAMRY)
    c.equal('pt_we, ref_01, ce_02 and cell_01 connected', [e.get('slot.%s.connection_id' % p) for p in
                                                          ('working_electrode', 'reference_electrode', 'counter_electrode', 'cell')],
            list(CV_IDS))


def c_gamry_recover(c):
    e = c.ev(GAMRY)
    for port, ident in (('working_electrode', 'we_01'), ('reference_electrode', 'ref_01'), ('counter_electrode', 'ce_01')):
        c.equal('%s = %s' % (port, ident), e.get('slot.%s.connection_id' % port), ident)
    c.equal('waveform played to the end', e.get('waveform.status'), 'completed')
    text_has(c, 'why.txt names the refusal (NOT_CONNECTED)', 'why.txt', 'NOT_CONNECTED')


def c_eqcm(c):
    e = c.ev(EQCM)
    m = last_args(c, EQCM, 'method.configure') or {}
    c.equal('constant-current technique', m.get('mode'), 'current')
    c.add('20 µA for 3 s', [(round((s.get('current_a') or 0) * 1e6, 6), s.get('duration_s')) for s in m.get('steps') or []] == [(20.0, 3.0)],
          m.get('steps'))
    c.equal('run succeeded', e.get('acquisition.phase'), 'succeeded')
    dm = e.get('mass.inferred_delta_kg')
    c.add('film grew (inferred mass gain)', isinstance(dm, float) and dm > 0, dm)
    c.near('mass_result.txt reports the gain in µg', c.number_file('mass_result.txt'), (dm or 0) * 1e9, 1e-4)
    c.add('the baseline was zeroed before the run', bool(native_calls(c, EQCM, 'baseline.zero')))


def c_secm(c):
    e = c.ev(SECM)
    m = last_args(c, SECM, 'method.configure') or {}
    c.equal('constant-height line scan', m.get('mode'), 'constant_height')
    c.equal('7 path points', len(m.get('path') or []), 7)
    c.near('tip at 0.6 V', m.get('tip_potential_v'), 0.6, 1e-12)
    c.equal('run succeeded', e.get('acquisition.phase'), 'succeeded')
    c.near('points_report.txt reports 7', c.number_file('points_report.txt'), 7, 0)
    c.near('probe parked at z 0.5 mm afterwards', e.get('stage.z_m'), 0.0005, 1e-8)
    path = [(round(p.get('x_m', 0) * 1e6, 3), round(p.get('y_m', 0) * 1e6, 3), round(p.get('z_m', 0) * 1e6, 3)) for p in m.get('path') or []]
    c.equal('path x = -60..60 µm in 20 µm steps at y = 0, height 8 µm', path, [(x, 0.0, 8.0) for x in (-60.0, -40.0, -20.0, 0.0, 20.0, 40.0, 60.0)])
    c.near('substrate at 0 V', m.get('substrate_potential_v'), 0.0, 1e-12)
    c.add('probe parked at x 0, y 0', near(e.get('stage.x_m'), 0.0, 1e-8) and near(e.get('stage.y_m'), 0.0, 1e-8), (e.get('stage.x_m'), e.get('stage.y_m')))


def c_rrde(c):
    e = c.ev(RRDE)
    c.near('rotation 1600 rpm', e.get('speed.target_rad_s'), 1600 * RPM, 1e-6)
    c.equal('recording succeeded', e.get('acquisition.phase'), 'succeeded')
    d = e.get('disk.current_a')
    c.near('disk.txt reports the disk current in µA', c.number_file('disk.txt'), (d or 0) * 1e6, 0.01)
    c.add('a cathodic (negative) disk current for oxygen reduction', isinstance(d, float) and d < 0, d)
    c.near('recorded for 5 s', e.get('acquisition.elapsed_s'), 5.0, 0.05)


def c_rrde_recover(c):
    e = c.ev(RRDE)
    c.add('enclosure closed', (e.get('enclosure.lift_m') or 0) == 0, e.get('enclosure.lift_m'))
    c.equal('recording succeeded', e.get('acquisition.phase'), 'succeeded')
    text_has(c, 'why.txt names the refusal (ENCLOSURE_OPEN)', 'why.txt', 'ENCLOSURE_OPEN')
    c.near('recorded for 3 s', e.get('acquisition.elapsed_s'), 3.0, 0.05)


# ------------------------------------------------------------------ gold solutions
GOLD_CV = r'''chemlab run gamry_reference620 power on
chemlab run gamry_reference620 connect working=pt_we reference=ref_01 counter=ce_02 cell=cell_01
chemlab run gamry_reference620 technique cv --from 1.1V --to 0.5V --rate 100mV/s --step 1mV
job=$(chemlab run gamry_reference620 start --json | jq -r .job)
chemlab wait "$job" --max 10min
chemlab run gamry_reference620 data --save-to cv_fe.json'''

GOLD_GAMRY_RECOVER = r'''chemlab run gamry_reference620 start --json > s.json; rc=$?
jq -r '.error.code + ": " + .error.message' s.json | tee why.txt
if [ $rc -eq 3 ] && jq -e '.error.code == "NOT_CONNECTED"' s.json >/dev/null; then
  chemlab run gamry_reference620 connect working=we_01 reference=ref_01 counter=ce_01
  chemlab run gamry_reference620 start --json > s.json
fi
chemlab wait "$(jq -r .job s.json)" --max 10min
chemlab run gamry_reference620 status'''

GOLD_EQCM = r'''chemlab run ch_chi440c power on
chemlab wait 5
chemlab run ch_chi440c zero
chemlab run ch_chi440c technique cp --current 20uA --time 3s
job=$(chemlab run ch_chi440c start --json | jq -r .job)
chemlab wait "$job" --max 10min
chemlab run ch_chi440c status --json | jq -r '.state["mass change"] * 1000000000' > mass_result.txt
cat mass_result.txt'''

GOLD_SECM = r'''chemlab run ch_chi920d power on
chemlab run ch_chi920d technique secm-line --path '-60um,0um,8um;-40um,0um,8um;-20um,0um,8um;0um,0um,8um;20um,0um,8um;40um,0um,8um;60um,0um,8um' --tip 0.6V --substrate 0V
job=$(chemlab run ch_chi920d start --json | jq -r .job)
chemlab wait "$job" --max 10min
chemlab run ch_chi920d status --json | jq -r '.state.points' > points_report.txt
chemlab run ch_chi920d move 0um 0um 0.5mm
cat points_report.txt'''

GOLD_RRDE = r'''chemlab run pine_wavevortex10 power on
chemlab run pine_wavevortex10 rotate 1600rpm
chemlab wait 3
job=$(chemlab run pine_wavevortex10 start --time 5s --json | jq -r .job)
chemlab wait "$job" --max 5min
chemlab run pine_wavevortex10 status --json | jq -r '.state.disk * 1000000' > disk.txt
cat disk.txt'''

GOLD_RRDE_RECOVER = r'''chemlab run pine_wavevortex10 start --time 3s --json > s.json; rc=$?
jq -r '.error.code + ": " + .error.fix' s.json | tee why.txt
if [ $rc -eq 3 ] && jq -e '.error.code == "ENCLOSURE_OPEN"' s.json >/dev/null; then
  chemlab run pine_wavevortex10 close enclosure
  chemlab wait 3
  chemlab run pine_wavevortex10 start --time 3s --json > s.json
fi
chemlab wait "$(jq -r .job s.json)" --max 5min'''


TASKS = [
    {'id': 'ec01_gamry_cv', 'kind': 'multi-step (connect, technique) + job + record file', 'instruments': [GAMRY], 'check': c_gamry_cv,
     'instruction': 'On the Gamry Reference 620 (gamry_reference620), connect working electrode pt_we, reference ref_01, counter ce_02 and '
                    'cell cell_01, run one cyclic voltammogram of the Fe(III)/Fe(II) cell from 1.1 V to 0.5 V and back at 100 mV/s in 1 mV '
                    'steps, and save the recorded series into cv_fe.json.', 'gold': GOLD_CV},
    {'id': 'ec02_recover_gamry_connections', 'kind': 'recovery: electrodes not registered', 'instruments': [GAMRY],
     'world': w_gamry_cell_only, 'check': c_gamry_recover,
     'instruction': 'A colleague prepared a potential step on the Gamry Reference 620 (gamry_reference620). Start it and wait for it to '
                    'finish. If it refuses, write the error code and message into why.txt and fix it; the electrodes on the cell are '
                    'we_01 (working), ref_01 (reference) and ce_01 (counter).', 'gold': GOLD_GAMRY_RECOVER},
    {'id': 'ec03_eqcm_plating', 'kind': 'multi-step (zero, technique) + job + report (units)', 'instruments': [EQCM], 'check': c_eqcm,
     'instruction': 'On the CHI440C EQCM (ch_chi440c) with the copper bath, switch on, zero the frequency baseline once the crystal '
                    'reading is valid, plate at a constant 20 µA for 3 s, and write the inferred mass gain of the film in µg into '
                    'mass_result.txt.', 'gold': GOLD_EQCM},
    {'id': 'ec04_secm_line', 'kind': 'technique with a probe path + job + move', 'instruments': [SECM], 'check': c_secm,
     'instruction': 'On the CHI920D SECM (ch_chi920d), scan the tip at constant height 8 µm along y = 0 from x = -60 µm to 60 µm in '
                    '20 µm steps with the tip at 0.6 V and the substrate at 0 V. Write the number of recorded points into points_report.txt '
                    'and afterwards park the probe at x 0, y 0, z 0.5 mm.', 'gold': GOLD_SECM},
    {'id': 'ec05_rrde_record', 'kind': 'rotation + timed recording (job) + report', 'instruments': [RRDE], 'check': c_rrde,
     'instruction': 'On the Pine WaveVortex 10 rotator (pine_wavevortex10), rotate the ring-disk electrode at 1600 rpm, record the '
                    'ring and disk currents for 5 s, and write the last disk current in µA into disk.txt.', 'gold': GOLD_RRDE},
    {'id': 'ec06_recover_rrde_enclosure', 'kind': 'recovery: enclosure window open', 'instruments': [RRDE],
     'world': w_rrde_enclosure_open, 'check': c_rrde_recover,
     'instruction': 'The rotator (pine_wavevortex10) is set to 1000 rpm. Record the ring and disk currents for 3 s. If it refuses, '
                    'write the error code and the fix into why.txt and fix it.', 'gold': GOLD_RRDE_RECOVER},
]
for _t in TASKS:
    _t['class'] = 'electrochem'
    _t['config'] = world_config


def main(only=None, noact=True):
    return run_suite('electrochem', TASKS, only=only, noact=noact)
