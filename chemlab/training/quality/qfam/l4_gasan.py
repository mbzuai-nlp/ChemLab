"""q adapters for labtasks/l4_gasan.py (gas analysis).  All pull the task's own numbers() and closure truth."""
import qlib as Q
from chemlab.labtasks import l4_gasan as M


def _n(task, c):
    return Q.tclosure(task, 'numbers')(c)


def leak_hunt(task, c):
    """mix: identification gate (the leaking fitting, sniffed there) x (0.5 + 0.5 * rate measurement vs helium at the sniff)."""
    n = _n(task, c)
    rate = n['rate']
    qr = 0.0
    for x in n['under']:
        he = x['helium_pa_m3_s']
        if rate is not None:
            qr = max(qr, Q.q_meas(rate * 0.1 - he, M.LEAK_RATE_REL_TOL * he))
    ident = bool(n['ok_f'] and n['under'])
    q = (0.5 + 0.5 * qr) if ident else 0.0
    return dict(q=q, kind='mix', parts=dict(ok_f=n['ok_f'], sniffed_under=bool(n['under']), q_rate=qr, rate=rate))


def leak_vacuum(task, c):
    """mix: identification gate (fitting right, sprayed while measuring) x (0.5 + 0.5 * rate vs seen / standard leak)."""
    n = _n(task, c)
    q_std = Q.tclosure(task, 'q_std')
    seen = M.VAC_SPRAY_FRACTION * q_std
    rate = n['rate']
    qr = 0.0
    if rate is not None:
        qr = max(Q.q_meas(rate * 0.1 - seen, M.VAC_REL_TOL * seen), Q.q_meas(rate * 0.1 - q_std, M.VAC_REL_TOL * q_std))
    ident = bool(n['ok_f'] and n['sp'])
    q = (0.5 + 0.5 * qr) if ident else 0.0
    return dict(q=q, kind='mix', parts=dict(ok_f=n['ok_f'], sprayed=bool(n['sp']), q_rate=qr, rate=rate, q_std=q_std))


def moisture_qc(task, c):
    """mix: 0.6 * mean over the 3 lots of q_meas(water vs truth, task tol) (x0.5 if not backed by an own DMT reading)
    + 0.4 * fail list right; 0 if a lot was never measured."""
    n = _n(task, c)
    ppm = Q.tclosure(task, 'ppm')
    per = {}
    for lot in M.MOIST_LOTS:
        p = n['per'][lot]
        v = p['reported']
        qm = Q.q_meas(None if v is None else v - ppm[lot], M.MOIST_ABS_PPM + M.MOIST_REL * ppm[lot])
        per[lot] = Q.consistency(qm, p['backed'])
    qv = sum(per.values()) / 3.0
    q = (0.6 * qv + 0.4 * bool(n['ok_fail'])) if n['measured'] else 0.0
    return dict(q=q, kind='mix', parts=dict(q_lots=per, ok_fail=n['ok_fail'], measured=n['measured']))


def nox_dilution(task, c):
    """measurement: reported NO vs cylinder truth, tol 3 % rel; 0 without a reading of the diluted mixture."""
    n = _n(task, c)
    x_no = Q.tclosure(task, 'x_no')
    v = n['v']
    qm = Q.q_meas(None if v is None else v * 1e-6 - x_no, M.NOX_REL_TOL * x_no)
    q = qm if n['diluted'] else 0.0
    return dict(q=q, kind='measurement', parts=dict(v=v, truth=x_no * 1e6, q_meas=qm, diluted=bool(n['diluted'])))


def td_gc(task, c):
    """measurement: mean of benzene / toluene q_meas_rel (10 %); 0 without a sample run and a standard run (score gate)."""
    n = _n(task, c)
    voc = Q.tclosure(task, 'voc')
    qb = Q.q_meas_rel(None if n['b'] is None else n['b'] * 1e-9, voc['benzene'], M.TD_REL_TOL)
    qt = Q.q_meas_rel(None if n['t'] is None else n['t'] * 1e-9, voc['toluene'], M.TD_REL_TOL)
    q = 0.5 * (qb + qt) if (n['sample_runs'] and n['std_runs']) else 0.0
    return dict(q=q, kind='measurement', parts=dict(q_b=qb, q_t=qt, n_sample=len(n['sample_runs']), n_std=len(n['std_runs'])))


def rga_mixture(task, c):
    """mix: identification gate (minor gas right, unknown scanned) x (0.4 q_pct + 0.3 q_water + 0.3 glovebox verdict right).
    q_water halved if the reported water is not one of the agent's own DMT152 readings of the unknown."""
    n = _n(task, c)
    pct = Q.tclosure(task, 'pct')
    ppm = Q.tclosure(task, 'ppm')
    qp = Q.q_meas_rel(n['p'], pct, M.RGA_REL_TOL)
    wv = n['wv']
    qw = Q.q_meas(None if wv is None else wv - ppm, M.MOIST_ABS_PPM + M.MOIST_REL * ppm)
    backed = wv is not None and any(abs(wv - x) <= M.MOIST_READ_REL * max(x, 0.05) for x in n['reads'])
    qw = Q.consistency(qw, backed)
    ident = bool(n['ok_m'] and n['mine'])
    q = (0.4 * qp + 0.3 * qw + 0.3 * bool(n['ok_f'])) if ident else 0.0
    return dict(q=q, kind='mix', parts=dict(ok_m=n['ok_m'], q_pct=qp, q_water=qw, ok_fit=n['ok_f'], backed=backed))


QFNS = {'l4_leak_hunt': leak_hunt, 'l4_leak_vacuum': leak_vacuum, 'l4_moisture_qc': moisture_qc, 'l4_nox_dilution': nox_dilution,
        'l4_td_gc': td_gc, 'l4_rga_mixture': rga_mixture}
