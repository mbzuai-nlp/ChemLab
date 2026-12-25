"""q adapters for labtasks/l4_echem.py (electrochemical measurements; plating = reach a set conversion + report it)."""
import qlib as Q


def cv_ferrocene(task, c):
    numbers = Q.tclosure(task, 'numbers')
    mmkg = Q.tclosure(task, 'mmkg')
    rtol = Q.tclosure(task, 'CV_REL_TOL')
    e0, etol = Q.tclosure(task, 'E_HALF_V'), Q.tclosure(task, 'E_HALF_TOL')
    n = numbers(c)
    rep = n['rep']
    su, eh = Q.num(rep.get('sample_mmol_per_kg')), Q.num(rep.get('e_half_v'))
    q_u = Q.q_meas_rel(su, mmkg, rtol) if n['unk_ok'] else 0.0
    q_e = Q.q_meas(None if eh is None else eh - e0, etol) if (n['std_ok'] or n['unk_ok']) else 0.0
    q = 0.75 * q_u + 0.25 * q_e
    q = Q.consistency(q, n['ok_std'])                                 # calibration standard reported as weighed (1 %, 3 readings)
    return dict(q=q, kind='measurement', parts=dict(truth=mmkg, reported=su, q_u=q_u, e_half=eh, q_e=q_e, ok_std=n['ok_std'],
                                                    unk_ok=n['unk_ok']))


def levich_copper(task, c):
    numbers = Q.tclosure(task, 'numbers')
    tol = Q.tclosure(task, 'LEV_REL_TOL')
    n = numbers(c)
    cr = Q.num(n['rep'].get('cu_mmol_per_l'))
    rates = min(1.0, n['n_rates'] / 3.0)                              # Levich slope from >= 3 rotation rates on the plateau
    q = rates * Q.q_meas_rel(cr, n['truth'], tol) if n['n_rates'] else 0.0
    q = Q.consistency(q, n['ok_dil'])                                 # dilution factor reported = the measured solution's
    return dict(q=q, kind='measurement', parts=dict(truth=n['truth'], reported=cr, n_rates=n['n_rates'], ok_dil=n['ok_dil']))


def plating_charge(task, c):
    numbers = Q.tclosure(task, 'numbers')
    conv = Q.tclosure(task, 'conv')
    n = numbers(c)
    rep = n['rep']
    if not rep or not n['ok_src']:
        return dict(q=0.0, kind='mix', parts=dict(ok_src=n['ok_src']))
    q_conv = Q.q_meas(n['conv_truth'] - conv, 0.03)                   # reach the asked conversion (3 points)
    # the deposit counts in full only when made under the prescribed condition (stirred during the run) - the same rule as
    # eqcm_plating's film (process condition not met -> the product term * 0.5)
    q_conv *= 1.0 if n['stirred'] else 0.5
    mg, cr = Q.num(rep.get('plated_mg')), Q.num(rep.get('conversion'))
    q_mg = Q.q_meas(None if mg is None else mg - n['plated_mg'], 0.3) * (1.0 if n['ok_w'] else 0.5)
    q_cr = Q.q_meas(None if cr is None else cr - n['conv_truth'], 0.02)
    q = 0.6 * q_conv + 0.25 * q_mg + 0.15 * q_cr
    return dict(q=q, kind='mix', parts=dict(conv_target=conv, conv_truth=n['conv_truth'], q_conv=q_conv, plated_mg=n['plated_mg'],
                                            rep_mg=mg, q_mg=q_mg, rep_conv=cr, q_cr=q_cr, ok_w=n['ok_w'], stirred=bool(n['stirred'])))


def eqcm_plating(task, c):
    numbers = Q.tclosure(task, 'numbers')
    ug = Q.tclosure(task, 'ug')
    tol = Q.tclosure(task, 'EQ_REL_TOL')
    n = numbers(c)
    rep = n['rep']
    if not rep or not (n['cur_ok'] or n['ok_bath_src']):
        return dict(q=0.0, kind='mix', parts=dict(cur_ok=n['cur_ok'], ok_bath_src=n['ok_bath_src']))
    film = n['film_ug']
    q_film = Q.q_meas_rel(film, ug, tol) * (1.0 if (n['ok_bath_src'] and n['cur_ok']) else 0.5)
    fu = Q.num(rep.get('film_ug'))
    q_fu = Q.q_meas(None if fu is None else fu - film, 0.03 * film + 0.01) if film > 0 else 0.0
    q_fu = Q.consistency(q_fu, n['ok_df'])                            # reported delta f = the EQCM's
    cb = Q.num(rep.get('bath_mmol_per_kg'))
    q_bath = Q.q_meas_rel(cb, n['bath_truth'], 0.01) if n['bath_truth'] else 0.0
    q = 0.5 * q_film + 0.3 * q_fu + 0.2 * q_bath
    return dict(q=q, kind='mix', parts=dict(target_ug=ug, film_ug=film, q_film=q_film, rep_film=fu, q_fu=q_fu, ok_df=n['ok_df'],
                                            bath_truth=n['bath_truth'], rep_bath=cb, q_bath=q_bath))


QFNS = {'l4_cv_ferrocene': cv_ferrocene, 'l4_levich_copper': levich_copper, 'l4_plating_charge': plating_charge,
        'l4_eqcm_plating': eqcm_plating}
