"""q adapters for labtasks/l4_spec.py (spectroscopy).  All pull the task's own numbers() and closure truth."""
import qlib as Q
from chemlab.labtasks import l4_spec as M


def _n(task, c):
    return Q.tclosure(task, 'numbers')(c)


def quinine_fluorescence(task, c):
    """measurement: sample mg/kg vs truth, tol 3 % rel; x0.5 unless the sample was measured diluted into the standards' range;
    0 without any sample measurement."""
    n = _n(task, c)
    mgkg = Q.tclosure(task, 'mgkg')
    val = Q.num(n['rep'].get('sample_mg_per_kg'))
    qm = Q.q_meas_rel(val, mgkg, M.Q_REL_TOL)
    q = Q.consistency(qm, n['ok_dil']) if n['n_unk'] else 0.0
    return dict(q=q, kind='measurement', parts=dict(val=val, truth=mgkg, q_meas=qm, ok_dil=n['ok_dil'], n_unk=n['n_unk']))


def cd_ee(task, c):
    """measurement: |ee| vs truth, tol 2 points abs, times major enantiomer right; x0.5 unless blank+reference+sample measured;
    0 without a sample measurement."""
    n = _n(task, c)
    truth = n['truth']
    e = Q.num(n['rep'].get('ee_percent'))
    maj_ok = n['rep'].get('major_enantiomer') == ('1S' if truth > 0 else '1R')
    qm = Q.q_meas(None if e is None else e - abs(truth), M.EE_ABS_TOL) * maj_ok
    meas = n['n_blank'] > 0 and n['n_ref'] > 0 and n['n_smp'] > 0
    q = Q.consistency(qm, meas) if n['n_smp'] else 0.0
    return dict(q=q, kind='measurement', parts=dict(ee=e, truth=truth, maj_ok=maj_ok, q_meas=qm, meas=meas))


def raman_identity(task, c):
    """mix: 0.5 * all three jars identified (0/1) + 0.5 * dispensing quality (want mass vs 100 mg, tol 10 mg, 0 at +-30 mg;
    0 if >0.5 mg of another solid; x0.5 if dispensed_mg not weighed/reported within 1 mg); 0 if fewer than 2 jars measured."""
    n = _n(task, c)
    ident = bool(n['ok_id'])
    pure = n['got'] - n['right'] <= 0.5
    qd = Q.q_meas(n['right'] - M.DISPENSE_MG, 0.1 * M.DISPENSE_MG) if (pure and n['right'] > 0) else 0.0
    qd = Q.consistency(qd, n['ok_rep'])
    q = (0.5 * ident + 0.5 * qd) if len(n['measured']) >= 2 else 0.0
    return dict(q=q, kind='mix', parts=dict(ok_id=ident, q_disp=qd, right_mg=n['right'], got_mg=n['got'], ok_rep=n['ok_rep'],
                                            measured=n['measured']))


def tempo_spin_count(task, c):
    """measurement: mmol/kg vs truth (what went into the tube), tol 3 % rel; x0.5 unless blank+standard+unknown measured."""
    n = _n(task, c)
    val = Q.num(n['rep'].get('sample_mmol_per_kg'))
    qm = Q.q_meas_rel(val, n['truth'], M.T_REL_TOL)
    meas = n['n_blank'] > 0 and n['n_std'] > 0 and n['n_unk'] > 0
    q = Q.consistency(qm, meas) if n['n_unk'] else 0.0
    return dict(q=q, kind='measurement', parts=dict(val=val, truth=n['truth'], q_meas=qm, meas=meas))


def scintillator_identity(task, c):
    """identification: identity right (0/1), counted only with the measurement it needs (emission; + decay for the 400 nm group)."""
    n = _n(task, c)
    g400 = Q.tclosure(task, 'group400')
    meas = n['n_fp'] > 0 and (not g400 or n['n_fl'] > 0)
    q = float(bool(n['ok_id']) and meas)
    # the 400 nm group must report the FLS1000 lifetime (15 %); null / wrong lifetime = reported value not backed -> q * 0.5
    q = Q.consistency(q, bool(n['ok_lt']))
    return dict(q=q, kind='identification', parts=dict(ok_id=n['ok_id'], meas=meas, group400=g400, ok_lt=n['ok_lt']))


def fat_water_t2(task, c):
    """measurement: oil mass fraction vs truth, tol 0.008 abs; x0.5 unless both standards measured; 0 without a sample CPMG."""
    n = _n(task, c)
    val = Q.num(n['rep'].get('oil_mass_fraction'))
    qm = Q.q_meas(None if val is None else val - n['truth'], M.FW_TOL)
    q = Q.consistency(qm, n['n_oil'] > 0 and n['n_wat'] > 0) if n['n_unk'] else 0.0
    return dict(q=q, kind='measurement', parts=dict(val=val, truth=n['truth'], q_meas=qm, ok_t2=n['ok_t2'], n_unk=n['n_unk']))


QFNS = {'l4_quinine_fluorescence': quinine_fluorescence, 'l4_cd_ee': cd_ee, 'l4_raman_identity': raman_identity,
        'l4_tempo_spin_count': tempo_spin_count, 'l4_scintillator_identity': scintillator_identity, 'l4_fat_water_t2': fat_water_t2}
