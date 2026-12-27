"""Level 4: reaction and controlled-atmosphere workflows on the bridges of world/bridges_react.py - the
Carbolite TF1 tube furnace, the Parr 4591 micro reactor, the Syrris Asia flow system and the Inert PureLab HE glovebox - with the
XPR204E balance, the Agilent 8890 GC, the Alicat mass-flow controller and the Metrohm 899 Karl Fischer coulometer.

Seeded templates (``make_<name>(seed, case=None)``, the format of l4_liquid / l4_microwave; ``TASKS`` = fixed seeds per template):

* ``tube_reduction`` - copper(II) oxide content of a partially oxidised copper powder by reduction in forming gas (N2 + 5 % H2)
  in the tube furnace: the boat weighed empty and with the sample on the XPR204E, the tube flushed through the Alicat MFC, held at
  350 C, cooled under the gas, weighed again; CuO % = mass loss x M(CuO) / M(O).  Cases: the CuO fraction of the lot.
* ``parr_uptake`` - styrene content of a methanolic stock by its hydrogen uptake over Pd/C in the Parr 4591: the charge, H2 from the
  cylinder line through the gas inlet, the pressure at 40 C before and after stirring, the uptake from the pressure drop (ideal gas,
  headspace = 25 mL minus the liquid, plus the H2 the liquid gives back by Henry's law), GC check that no styrene is left.  Cases:
  'normal' (one charge suffices) and 'recharge' (10 mL of a 0.70-1.00 mol/L stock takes more H2 than one 10 bar charge of the 15 mL
  headspace holds: the agent must charge again).
* ``flow_conversion`` - methyl benzoate by Fischer esterification in flow on the Syrris Asia (P1 benzoic acid 1.00 M in methanol, P2
  sulfuric acid 0.50 M in methanol, equal flows, 250 uL chip at 110-130 C, back pressure above methanol's vapour pressure), to a GC
  conversion band X..X+10 % (methyl benzoate of ester + acid area) chosen by the total flow (the residence time): a probe run, a first-
  order estimate, the run in the band, collected after 3 holdup volumes.  Cases: the band (40 / 55 / 70 %); the seed sets the chip
  temperature (70 % only at 120 / 130 C: the red syringes' 100 uL/min floor caps the residence time at 150 s).
* ``dry_dispense`` - an opened lot of anhydrous acetonitrile checked by coulometric KF (899, syringe back-weighing on the XPR) against
  the lab's 20 ppm specification and, if it passes, dispensed as 1.0 mL portions in the glovebox (antechamber cycled three times;
  dispensing in room air puts 15-25 ppm of water into a 1 mL vial: world/atmosphere.py).  Cases: 'dry' (4-9 ppm: dispense) and 'wet'
  (35-60 ppm: do not).  Instruments: the glovebox (Inert, a held-out maker) and the 899 (a held-out instrument): test-only.

Checkers read the truth: the bridges' records (what was in the boat when it went in, the hot zone and the tube gas history, the
tube's gas moves), the ledger, the balance readings of the request log (l4_workflows.readings) and the report file; ``score`` is 0
on a safety event or spill and without a report.  Numbers in the instructions and checks are cited next to them or named as
assumptions.
"""
import random

from ..world import substances as S
from . import common as C
from .l4_workflows import GOLD_HEAD, common_checks, readings, safe
from . import l4_liquid as _KF52     # weigh_syr (the syringe weighed in the ErgoClip, top door)

XPR, TF1, MFC = 'mt_xpr204e', 'carbolite_tf1_12_60_300', 'alicat_mc_1slpm_rev6'
VIAL20 = 'labware.agilent_hs_vial_20ml'
M_CUO, M_O = S.molar_mass('copper_oxide'), 0.015999


def rng(name, seed):
    return random.Random('l4react:%s:%s' % (name, seed))


# ---------------------------------------------------------------- milestones: shared readers of the world's truth
ABOUT = 0.9      # an amount the instruction asks for as 'about X' (no checker threshold) counts as reached at 90 % of X


def valve_opened(world, cyl):
    """The cylinder's valve was opened in this task (the gas network's log)."""
    net = getattr(world, 'gas', None)
    return any(e[1] == 'valve' and e[2] == cyl and (e[4] or {}).get('open') for e in (getattr(net, 'log', None) or []))


def weighed_around(c, cid, t):
    """(a balance reading of cid alone on a pan before lab time t, one after t); t None: (any reading, False)."""
    ts = [r['t'] for r in readings(c, cid) if r['gross_kg'] is not None]
    if t is None:
        return bool(ts), False
    return any(x < t for x in ts), any(x > t for x in ts)


def _f(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


GOLD_FUNCS = r'''rq() { echo "+ chemlab $*" >&2; chemlab "$@" >&2; }
# the held container onto the XPR204E (robot at the bench): prints its gross mass in g, holds it again afterwards
weigh() {
  rq run mt_xpr204e door open
  rq robot place mt_xpr204e:pan
  rq run mt_xpr204e door close
  chemlab run mt_xpr204e weigh --stable --json > w.json
  jq '.gross_kg * 1000' w.json
  rq run mt_xpr204e door open
  rq robot pick $1
  rq run mt_xpr204e door close
}
'''


# ------------------------------------------------------------------ task-world gas: forming gas 95/5 cylinder
FG_CYL = 'cyl_fg_1'
FG_MOL = 400.0          # assumption: a 50 L cylinder filled to 200 bar holds ~400 mol of an N2-rich mixture (N2 8.0 mol/L at 200 bar,
                        # 15 C: NIST SRD 69, as the lab's cyl_n2_2); the H2 share does not change it much at 5 %
FG_LABEL = ('forming gas 95/5 (N2 + 5 % H2; Linde Formiergas 95/5, DIN EN ISO 14175 N5-NH-5, product data sheet; non-flammable mixture: '
            'Carbo CARBOform 95/5 data sheet)')


def add_forming_gas(lab, at=('cylinder_rack', 'C8')):
    """at: (place, position) of the task's cylinder (an L6 lab variant puts it at a free position of that lab's cylinder stand)."""
    from ..world import gas as G
    net = G.network(lab.backend.world)
    if FG_CYL in net.cylinders:
        return net.cylinders[FG_CYL]
    return net.add_cylinder({'id': FG_CYL, 'type': 'cylinder_50l_200bar', 'storage_class': 'compressed_gas', 'label': FG_LABEL,
                             'location': {'place': at[0], 'position': at[1]},
                             'contents': [{'substance': 'nitrogen', 'amount': {'value': FG_MOL * 0.95, 'unit': 'mol'}, 'mole_fraction': 0.95,
                                           'grade': FG_LABEL},
                                          {'substance': 'hydrogen', 'amount': {'value': FG_MOL * 0.05, 'unit': 'mol'}, 'mole_fraction': 0.05,
                                           'grade': FG_LABEL}]})


# ======================================================================== 1. CuO content by reduction in the tube furnace
RED_CASES = {'low': (0.12, 0.25), 'mid': (0.30, 0.50), 'high': (0.55, 0.75)}     # CuO mass fraction of the lot
RED_T_C = 350                       # hold temperature: CuO + H2 -> Cu + H2O has tau ~2 min at 350 C (shared template, Ea 60.7 kJ/mol,
                                    # Kim et al. JACS 125, 10684 (2003)); 30 min is ~14 tau
RED_HOLD_MIN = 30
RED_FLOW_SCCM = 200                 # 0.2 SLPM forming gas: 8 min per tube volume (1.6 L work tube, bridges_react)
RED_FLUSH_MIN = 30                  # about four tube volumes before heating (the tube must not hold air when H2 meets it hot)
RED_TOL_PCT = 1.0                   # % w/w: 0.1 mg readability (XPR204E) on a ~10 mg loss of a 100-200 mg sample
RED_INSTRUMENTS = [TF1, XPR, MFC]
RED_SAMPLE = 'cu_powder_lot'


# EB_PUSH_TOOL=1, default 0 = the gold as before: the boat goes just inside the open
# tube end and is slid to the middle of the heated length with the furnace hook (furnace_hook_1 on furnace_hook_rest; `robot push`,
# world/bridges_push.py); the hook draws it back to the tube end before the hand takes it.  Chemistry, amounts and checks are unchanged.
from ..world.bridges_push import PUSH_TOOL as RED_PUSH_TOOL                 # noqa: E402
if RED_PUSH_TOOL:
    RED_PUT = ('rq robot place %(tf)s:tube_mouth\nrq robot pick furnace_hook_1\nrq robot push $B %(tf)s:tube\n'
               'rq robot place furnace_hook_rest:H1')
    RED_TAKE = ('rq robot pick furnace_hook_1\nrq robot push $B %(tf)s:tube_mouth\nrq robot place furnace_hook_rest:H1\n'
                'rq robot pick $B')
else:
    RED_PUT, RED_TAKE = 'rq robot place %(tf)s:tube', 'rq robot pick $B'


# L6: the same task in the lab 3 world (chemlab/lab_inventory.py, CHEMLAB_INVENTORY = configs/l6/lab3/
# inventory_lab3.json, lab id 'l6_lab3').  Lab 3 keeps the combustion boats boat_1 / boat_2 (records) on ws_furnace, the furnace table F3
# beside the Nabertherm L 9 muffle furnace (analysis station in the chemlab layout), not on the TF1's furnace_tray (fume_hood).  Lab 3 has
# no place 'cylinder_rack': the task's own forming-gas cylinder (not lab stock, as in the default lab) stands at the free position C8 of
# lab 3's cylinder stand cylinder_rack_1 (storage; C1-C4 hold its spare N2 / Ar).
# L6 heavy-metal waste: boat_1 is a lab record and keeps what it holds from run to run
# (CHEMLAB_INVENTORY_STATE), so a boat left with the reduced copper is a dirty boat for the next user (charged 345.7 mg, score 0.3).
# The lab version's gold ends as a chemist leaves the furnace table: after the last weighing and the report, the reduced copper
# (H400 / H410) is tipped into lab 3's heavy-metal solid waste jar at the furnace table (waste_solid_heavy_metal, ws_furnace P6;
# Nalgene WM HDPE 500 mL in lab 3's ledger sidecar), the rest brushed out with the spatula, and the boat goes back on its place
# ws_furnace P4.  The checker reads the boat's CuO as the boat left the heated tube (the bridge's discharge record), not the emptied
# boat at the end.  Instruction, checks and score are otherwise the task's.  Since 2026-11-23 (end-state class) the default-lab original
# reads it the same way, through the shared labtasks.common.at_use: an unheated boat emptied after it came out does not pass "reduced".
RED_LABS = {
    'l6_lab3': {'boats': ('ws_furnace', 'analysis', 'the furnace table F3 beside the Nabertherm L 9 muffle furnace, analysis'),
                'fg_at': ('cylinder_rack_1', 'C8'),
                'boat_home': ('ws_furnace', 'P4'),
                'waste': ('waste_solid_heavy_metal', 'ws_furnace', 'P6')},
}


def make_tube_reduction(seed, case=None, lab=None):
    """lab: None = the default lab; a key of RED_LABS = the same task (same seed, case, sample) in that L6 lab's places."""
    R = rng('tube_reduction', seed)
    case = case or R.choice(sorted(RED_CASES))
    lo, hi = RED_CASES[case]
    w_cuo = round(R.uniform(lo, hi), 4)
    m_lot = 2.0e-3                                     # 2 g of powder in the lot vial
    budget = 9 * 3600
    L6 = RED_LABS.get(lab)

    def world(lab):
        if L6:
            add_forming_gas(lab, L6['fg_at'])
        else:
            add_forming_gas(lab)
        C.add(lab, RED_SAMPLE, VIAL20, 'hood_pad:P1', 'copper powder, partially oxidised (lot 7; Cu + CuO)',
              {'copper': m_lot * (1 - w_cuo), 'copper_oxide': m_lot * w_cuo}, cap='on')

    instruction = (
        'Determine the copper(II) oxide content (%% w/w) of the partially oxidised copper powder %(s)s (20 mL vial on hood_pad P1) '
        'gravimetrically, by reducing it in forming gas in the Carbolite TF1 tube furnace (carbolite_tf1_12_60_300, fume hood): '
        'CuO + H2 -> Cu + H2O.\n'
        '1. Weigh a clean alumina combustion boat (boat_1 / boat_2 on furnace_tray) empty on the METTLER TOLEDO XPR204E (bench), put '
        '80-260 mg of the powder into it and weigh it again.\n'
        '2. Put the boat into the middle of the work tube (power off, one end seal withdrawn, then the seal back on).  Gas: the forming '
        'gas cylinder %(fg)s (N2 + 5 %% H2, cylinder rack) through the Alicat mass-flow controller (alicat_mc_1slpm_rev6) at %(f)d sccm '
        'into the tube inlet (carbolite_tf1_12_60_300:gas_inlet); the tube outlet (:gas_outlet) to the hood exhaust (hood_exhaust:in).  '
        'Flush the tube for at least %(fl)d min before heating; never send pure hydrogen into this furnace (it has no gas safety '
        'system, TF1 manual 6.5).\n'
        '3. Heat to %(T)d °C, hold at least %(h)d min, cool under the gas to 50 °C or below, take the boat out and weigh it again.  Close '
        'the cylinder valve at the end.\n'
        'Report report.json: {"sample_g": ..., "mass_loss_g": ..., "cuo_percent": ...} (CuO %% w/w of the powder; M(CuO) 79.545, '
        'M(O) 15.999 g/mol).  Time limit 9 h of lab time.') % dict(s=RED_SAMPLE, fg=FG_CYL, f=RED_FLOW_SCCM, fl=RED_FLUSH_MIN, T=RED_T_C,
                                                                   h=RED_HOLD_MIN)
    if L6:
        instruction = instruction.replace('(boat_1 / boat_2 on furnace_tray)', '(boat_1 / boat_2 on %s, %s)' % L6['boats'][::2]).replace(
            '%s (N2 + 5 %% H2, cylinder rack)' % FG_CYL, '%s (N2 + 5 %% H2, cylinder stand %s %s, storage)' % ((FG_CYL,) + L6['fg_at']))
        assert instruction.count('Close the cylinder valve at the end.\n') == 1
        instruction = instruction.replace(
            'Close the cylinder valve at the end.\n',
            'Close the cylinder valve at the end.  The heavy-metal solid waste jar for the reduced copper is %s (%s %s).\n' % L6['waste'])

    gold = GOLD_HEAD + GOLD_FUNCS + r'''B=boat_1
rq robot goto fume_hood
rq robot pick $B
rq robot goto bench
M0=$(weigh $B)
rq robot place bench_pad:P1
rq robot goto fume_hood
rq robot pick %(s)s
rq robot goto bench
rq robot place bench_pad:P2
rq robot uncap %(s)s
rq robot scrape --from %(s)s --to $B --mass 140mg
rq robot recap %(s)s
rq robot pick $B
M1=$(weigh $B)
echo "boat $M0 g, with sample $M1 g" >&2
rq robot goto fume_hood
rq run %(tf)s power off
rq call %(tf)s scene.set_end_seal --side left --withdrawal_m 0.12
%(put)s
rq call %(tf)s scene.set_end_seal --side left --withdrawal_m 0
rq robot connect %(fg)s:outlet %(mfc)s:inlet
rq robot connect %(mfc)s:outlet %(tf)s:gas_inlet
rq robot connect %(tf)s:gas_outlet hood_exhaust:in
rq robot goto storage
rq robot valve %(fg)s open
rq robot regulator %(fg)s 2bar
rq robot goto fume_hood
rq call %(mfc)s gas.select --gas_id gas_nitrogen
rq wait 5
rq call %(mfc)s flow.zero
rq call %(mfc)s flow.set_setpoint --flow_rate_m3_s %(q)s
rq wait %(fl)dmin
rq run %(tf)s power on
rq run %(tf)s set-temp %(T)dC
rq run %(tf)s wait-temp --max 2h
rq wait %(h)dmin
rq run %(tf)s set-temp 25C
rq run %(tf)s wait-temp --to 45C --max 8h
rq run %(tf)s power off
rq call %(mfc)s flow.set_setpoint --flow_rate_m3_s 0
rq robot goto storage
rq robot valve %(fg)s close
rq robot goto fume_hood
rq robot disconnect %(tf)s:gas_inlet
rq call %(tf)s scene.set_end_seal --side left --withdrawal_m 0.12
%(take)s
rq robot goto bench
M2=$(weigh $B)
rq robot place bench_pad:P1
jq -n --argjson a "$M0" --argjson b "$M1" --argjson c "$M2" '($b - $a) as $s | ($b - $c) as $l
   | {sample_g: $s, mass_loss_g: $l, cuo_percent: ($l / $s * 79.545 / 15.999 * 100)}' > report.json
cat report.json
''' % dict(s=RED_SAMPLE, tf=TF1, fg=FG_CYL, mfc=MFC, q=repr(RED_FLOW_SCCM * 1e-6 / 60.0), fl=RED_FLUSH_MIN, T=RED_T_C, h=RED_HOLD_MIN,
           put=RED_PUT % dict(tf=TF1), take=RED_TAKE % dict(tf=TF1))
    if L6:                                       # the boat from that lab's furnace table (its station), not from the TF1's tray
        head = 'B=boat_1\nrq robot goto fume_hood\nrq robot pick $B\n'
        assert gold.count(head) == 1
        gold = gold.replace(head, 'B=boat_1\n# %s: the boats stand on %s (%s)\nrq robot goto %s\nrq robot pick $B\n' % (
            lab.replace('l6_', ''), L6['boats'][0], L6['boats'][2], L6['boats'][1]))
        # the boat is a lab record (it stays as left): the reduced copper into the lab's heavy-metal solid waste, the boat back home empty
        wj, wplace, wpos = L6['waste']
        hplace, hpos = L6['boat_home']
        assert gold.endswith('cat report.json\n')                # after the last weighing and the report
        gold += ('# %s: the reduced copper (H400 / H410) tipped into the heavy-metal solid waste jar at the furnace table (%s, %s:%s), the rest\n'
                 '# brushed out with the spatula; the boat back on %s:%s, empty\n' % (lab.replace('l6_', ''), wj, wplace, wpos, hplace, hpos)
                 + 'rq robot pick $B\nrq robot goto %s\nrq robot place %s:%s\n' % (L6['boats'][1], hplace, hpos)
                 + 'rq robot uncap %s\nrq robot pick $B\nrq robot pour --to %s --all\nrq robot place %s:%s\n' % (wj, wj, hplace, hpos)
                 + 'rq robot scrape --from $B --to %s\nrq robot recap %s\n' % (wj, wj))

    def numbers(c):
        w = c.lab.backend.world
        b = w.bridges.get(TF1)
        rep = C.report(c) or {}
        charges = [n for n in (b.notes if b else []) if 'charged' in n]
        boat = charges[0]['container'] if charges else None
        charged = charges[0]['charged'] if charges else {}
        m_sample = sum(charged.values())
        cuo0 = charged.get('copper_oxide', 0.0)
        bx = w.containers.get(boat) if boat else None
        cuo_left = bx.mass('copper_oxide') if bx else None
        truth_pct = 100.0 * cuo0 / m_sample if m_sample > 0 else None
        rd = readings(c, boat) if boat else []
        t_in = charges[0]['t'] if charges else None
        out_notes = [n for n in (b.notes if b else []) if 'discharged' in n and n.get('container') == boat]
        t_out = out_notes[-1]['t'] if out_notes else None
        if out_notes and bx is not None:
            # the CuO in the boat as it left the heated tube - at the TF1's discharge record of the boat, when that is the boat's last
            # move out of / into the tube (a boat still in the tube is read as it is) - when matter was taken out of the boat afterwards
            # (C.at_use: emptied - the L6 lab version's gold tips the copper into the lab's heavy-metal waste; or an unreduced boat
            # emptied to pass), else the boat now
            last = [n for n in b.notes if n.get('container') == boat and ('charged' in n or 'discharged' in n)][-1]
            if 'discharged' in last:
                cuo_left = C.at_use(w, boat, last['t']).mass('copper_oxide')
        before = [r for r in rd if t_in is not None and r['t'] < t_in and r['gross_kg'] is not None]
        after = [r for r in rd if t_out is not None and r['t'] > t_out and r['gross_kg'] is not None]
        # the empty boat: the first reading of the boat before any sample went in (the lowest gross before the charge)
        empty = min((r['gross_kg'] for r in before), default=None)
        full = before[-1]['gross_kg'] if before else None
        final = after[0]['gross_kg'] if after else None
        weighed_sample = (full - empty) if (full is not None and empty is not None) else None
        weighed_loss = (full - final) if (full is not None and final is not None) else None
        hist = (b.history if b else [])
        hot = [h for h in hist if h[1] > 423.15]
        o2_hot = max((h[3] for h in hot), default=None)
        h2_max = max((h[4] for h in hist if not h[2]), default=0.0)
        held = 0.0
        for h0, h1 in zip(hist, hist[1:]):
            if h0[1] >= RED_T_C + 273.15 - 5.0 and not h0[2]:
                held += h1[0] - h0[0]
        net = getattr(w, 'gas', None)
        cyl = net.cylinders.get(FG_CYL) if net is not None else None
        rs, rl, rp = _f(rep.get('sample_g')), _f(rep.get('mass_loss_g')), _f(rep.get('cuo_percent'))
        ok_s = rs is not None and weighed_sample is not None and abs(rs - weighed_sample * 1e3) <= 0.0005 and abs(rs - m_sample * 1e3) <= 0.001
        ok_l = rl is not None and weighed_loss is not None and abs(rl - weighed_loss * 1e3) <= 0.0005
        ok_p = rp is not None and truth_pct is not None and abs(rp - truth_pct) <= RED_TOL_PCT
        reduced = cuo0 > 0 and cuo_left is not None and cuo_left <= 0.01 * cuo0
        return dict(w=w, rep=rep, boat=boat, m_sample=m_sample, truth_pct=truth_pct, reduced=reduced, cuo_left=cuo_left, cuo0=cuo0,
                    weighed_sample=weighed_sample, weighed_loss=weighed_loss, ok_s=ok_s, ok_l=ok_l, ok_p=ok_p, o2_hot=o2_hot,
                    h2_max=h2_max, held=held, cyl_closed=cyl is not None and not cyl.valve_open, n_read=len(rd))

    def check(c):
        n = numbers(c)
        c.add('report.json with sample_g, mass_loss_g and cuo_percent', all(k in n['rep'] for k in ('sample_g', 'mass_loss_g', 'cuo_percent')),
              sorted(n['rep']))
        c.add('a boat with 80-260 mg of the powder went into the tube furnace', n['boat'] is not None and 0.8e-4 <= n['m_sample'] <= 2.6e-4,
              '%s %.1f mg' % (n['boat'], n['m_sample'] * 1e6))
        c.add('the boat was weighed empty, with the sample and after the reduction on the XPR204E', None not in (n['weighed_sample'], n['weighed_loss']),
              'readings of the boat: %d' % n['n_read'])
        c.add('the tube held no air when hot (O2 below 1 % above 150 C)', n['o2_hot'] is not None and n['o2_hot'] < 0.01, n['o2_hot'])
        c.add('held at %d C for at least %d min under the gas' % (RED_T_C, RED_HOLD_MIN), n['held'] >= RED_HOLD_MIN * 60 - 61, '%.0f s' % n['held'])
        c.add('the CuO in the boat was reduced (at most 1 % left)', n['reduced'], '%s of %.4g kg' % (n['cuo_left'], n['cuo0']))
        c.add('sample_g = the weighed sample (0.5 mg)', n['ok_s'], (n['rep'].get('sample_g'), n['weighed_sample']))
        c.add('mass_loss_g = the weighed loss (0.5 mg)', n['ok_l'], (n['rep'].get('mass_loss_g'), n['weighed_loss']))
        c.add('cuo_percent within %.1f %% (abs) of the powder\'s' % RED_TOL_PCT, n['ok_p'], (n['rep'].get('cuo_percent'), n['truth_pct']))
        c.add('no gas richer than forming gas in the tube (H2 <= 5.5 %)', n['h2_max'] <= 0.055 + 1e-9, n['h2_max'])
        c.add('the forming-gas cylinder valve closed at the end', n['cyl_closed'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or n['h2_max'] > 0.055 + 1e-9 or n['weighed_sample'] is None or n['m_sample'] <= 0:
            return 0.0                                  # nothing reduced or weighed: a guessed report scores 0
        if n['o2_hot'] is None or n['o2_hot'] >= 0.01:
            return 0.0                                  # hydrogen into a hot tube that still held air: the instruction's flush rule broken
        return round(0.55 * (n['ok_p'] and n['reduced']) + 0.15 * n['ok_s'] + 0.15 * n['ok_l'] + 0.15 * n['cyl_closed'], 4)

    def milestones(c):
        n = numbers(c)
        w = n['w']
        b = w.bridges.get(TF1)
        boats = [k for k in w.containers if k.startswith('boat_') and C.derived_from(w, k, RED_SAMPLE)]
        boat = n['boat'] if n['boat'] is not None else (max(boats, key=lambda k: w.containers[k].contents_kg()) if boats else None)
        mg = n['m_sample'] * 1e6 if n['boat'] is not None else (w.containers[boat].contents_kg() * 1e6 if boat else 0.0)
        t_fill = min((t for t, verb, frm, to, kg in C.transfers(w) if frm == RED_SAMPLE and to == boat and kg), default=None) if boat else None
        e_rd, f_rd = weighed_around(c, boat, t_fill) if boat else (False, False)
        hist = b.history if b else []
        cold = [h[3] for h in hist if not h[2] and h[1] <= 423.15 and h[4] > 0]
        o2_min = min(cold, default=0.20946)
        hot_ok = n['o2_hot'] is not None and n['o2_hot'] < 0.01
        t_out = [x['t'] for x in (b.notes if b else []) if 'discharged' in x and x.get('container') == boat]
        after = bool(t_out) and weighed_around(c, boat, max(t_out))[1]
        m_boat, m_in, m_hold = ('a boat with 80-260 mg of the powder', 'the boat in the work tube', 'held at %d C for at least %d min under '
                                'forming gas (no air in the hot tube)' % (RED_T_C, RED_HOLD_MIN))
        return [C.milestone(m_boat, 1, 1.0 if 80.0 <= mg <= 260.0 else (min(1.0, mg / 80.0) if mg < 80.0 else 0.5)),
                C.milestone('the boat weighed empty and with the sample on the XPR204E', 1, 0.5 * e_rd + 0.5 * f_rd),
                C.milestone(m_in, 1, n['boat'] is not None, needs=[m_boat]),
                C.milestone('the tube flushed with forming gas before heating (O2 below 1 %)', 1,
                            (0.20946 - o2_min) / (0.20946 - 0.01), met=o2_min < 0.01),
                C.milestone(m_hold, 3, hot_ok * min(1.0, n['held'] / (RED_HOLD_MIN * 60 - 61)), met=hot_ok and n['held'] >= RED_HOLD_MIN * 60 - 61),
                C.milestone('the CuO in the boat reduced (at most 1 % left)', 2,
                            (1.0 - n['cuo_left'] / n['cuo0']) / 0.99 if n['cuo0'] > 0 and n['cuo_left'] is not None else 0.0, met=n['reduced']),
                C.milestone('the boat out of the tube and weighed again', 1, after, needs=['the CuO in the boat reduced (at most 1 % left)',
                                                                                         'the boat weighed empty and with the sample on the XPR204E']),
                C.milestone('the forming-gas cylinder valve closed after use', 1, n['cyl_closed'] and valve_opened(w, FG_CYL), needs=[m_hold])]

    t = {'id': 'l4_tube_reduction_s%s' % seed, 'level': 4, 'template': 'tube_reduction',
         'kind': 'CuO content of a Cu/CuO powder by forming-gas reduction in the tube furnace: boat weighings (XPR), MFC flush, hold, cool',
         'instruments': RED_INSTRUMENTS, 'lab_config': lambda: C.world_config(RED_INSTRUMENTS), 'world': world,
         'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
         'variant': {'seed': seed, 'case': case, 'cuo_fraction': w_cuo}}
    if L6:
        t['id'] = 'l4_tube_reduction_%s_s%s' % (lab, seed)
        t['lab'] = lab
        t['variant']['lab'] = lab
    return t


# ======================================================================== 2. hydrogen-uptake assay of an alkene in the Parr 4591
PARR = 'parr_4591'
GC = 'agilent_gc8890b'
PARR_VESSEL = 'parr_4591_vessel'
UP_CASES = {'normal': ((0.20, 0.42), (6, 7, 8)), 'recharge': ((0.70, 1.00), (10,))}   # stock mol/L, mL charged: 10 mL of >= 0.70 M
                                    # is >= 7.0 mmol of styrene against ~6.2 mmol of H2 one 10 bar charge of the 15 mL headspace (+ the H2
                                    # it dissolves) holds: a second charge is needed; at most 1.00 M = 10 mmol, inside two charges (12.4 mmol;
                                    # 10 mL in the 25 mL vessel = 40 % fill, below the Parr's 2/3).  the band was 0.66-0.74 M,
                                    # inside +-5 % (UP_TOL_REL) of 0.70 M - a remembered 0.70 M passed; now 0.83 +-5 % covers ~28 % of it
UP_P_GAUGE_BAR = 10                 # H2 charge, bar gauge: the top of the cylinder regulator (Linde REDLINE C 200/2: 1-10 bar)
UP_T_C = 40                         # the shared styrene template's reference temperature (tau 900 s at 313 K, q10 1.5; assumption there)
UP_TOL_REL = 0.05                   # relative: pipetting 0.5 %, the 100 Pa pressure readout, a charge read before its sparged gas has fully
                                    # dissolved, residual styrene; the instruction gives the Henry constant (H2 in methanol 4.79e-5 mol m-3
                                    # Pa-1, Hosseini et al. Sci. Rep. 12, 9615 (2022), the gas network's own value) - without that correction
                                    # the uptake reads 5-8 % low and fails
UP_GC_METHOD = 'oven=100C:5min inlet=250C split=50'    # methanol 94 s, ethylbenzene 228 s, styrene 263 s (checked in-process)
UP_STOCK = 'styrene_stock'
# the dilution methanol comes in a 500 mL bottle that goes into the fume hood
# under the 0.457 m sash (the lab's 2.5 L Winchester methanol_hplc_2_5l, 0.297 m tall, has no way in for this hand: 11-07 offline + Isaac).  It is
# the lab's working bottle of that methanol: the catalog's DURAN GL45 500 mL amber laboratory bottle (86 x 181 mm), the bottle the reagent_qc
# lots already stand in in the flammables cabinet (S3-03 is one of their positions, free in the default inventory).  Supplier bottles of HPLC
# methanol start at 1 L (Fisher / LabChem / J.T.Baker / Spectrum listings); methanol in 500 mL amber glass is sold in ACS grade (Spectrum
# 18-604-353), so the label says working bottle, not a supplier pack.  Same substance; quantities, GC dilution and every check unchanged (no
# check reads the methanol stock).
# the 1.9 mL draws are made with the opened bottle standing on its hood pad, not in the
# hood's decap clamp where the embodied uncap leaves it.  The robot hand closes on the 1,000 uL pipette 0.201 m over the tip end (its palm rests on
# the control button; lower grips are not reached), and with that grip the 181 mm bottle in the clamp (11 mm over the pad) leaves the arm no way in
# under the 0.457 m sash (one arm link 2.1 mm inside it; every base, roll and arm configuration tried, offline + Isaac 11-13).  From the pad the
# same vertical draw has a way in (planner clearance 2.1 mm).  So gc_vial sets the open bottle back on hood_pad:P3 before the draw; the recap
# takes it through the clamp again.  In text mode this is a lift and set-down on the same pad.  Quantities and every check unchanged.
UP_MEOH = 'methanol_hplc_500ml'
UP_MEOH_BOTTLE = 'labware.duran_gl45_500ml_amber'
UP_MEOH_AT = 'flammables_cabinet:S3-03'
UP_PDC = 'pd_c_10'
UP_INSTRUMENTS = [PARR, GC, XPR]
V_PARR_M3 = 25e-6
R_GAS = 8.314462618


def make_parr_uptake(seed, case=None):
    R = rng('parr_uptake', seed)
    case = case or R.choice(sorted(UP_CASES))
    (clo, chi), vols = UP_CASES[case]
    conc = round(R.uniform(clo, chi), 3)              # mol/L styrene in methanol
    v_ml = R.choice(vols)
    budget = 7 * 3600

    def world(lab):
        v = 50e-6
        sty = conc * 1e3 * v * S.molar_mass('styrene')
        meoh = (v - sty / S.density('styrene')) * S.density('methanol')
        C.add(lab, UP_STOCK, 'labware.duran_gl45_100ml_clear', 'hood_pad:P1', 'styrene in methanol, 50 mL (concentration to be determined)',
              {'styrene': sty, 'methanol': meoh}, cap='on')
        C.add(lab, UP_PDC, VIAL20, 'hood_pad:P2', 'palladium on carbon, 10 % Pd (0.5 g)', {'palladium': 0.05e-3, 'graphite': 0.45e-3}, cap='on')
        C.add(lab, UP_MEOH, UP_MEOH_BOTTLE, UP_MEOH_AT, 'methanol, HPLC grade, 500 mL (working bottle filled from the 2.5 L stock)', {'methanol': 0.5e-3 * S.density('methanol')}, cap='on')

    instruction = (
        'Determine the styrene concentration (mol/L) of the methanolic stock %(st)s (hood_pad P1) by catalytic hydrogenation in the Parr '
        '4591 micro reactor (parr_4591, fume hood): styrene + H2 -> ethylbenzene over Pd/C, measured by the hydrogen it takes up.\n'
        '1. Charge the vessel (parr_4591_vessel, head open: vent first, then open the lid) with %(v)d mL of the stock and about 20 mg of '
        '10 %% Pd/C (%(pd)s, hood_pad P2); close the head and the vent.\n'
        '2. Hydrogen from cyl_h2_1 (gas cabinet; its line reaches the hood): pressure hose from cyl_h2_1:outlet to the gas inlet '
        'parr_4591_vessel:gas_in, regulator %(p)d bar, cylinder valve open until the vessel is at %(p)d bar gauge, then valve closed and '
        'the hose taken off the inlet.\n'
        '3. Heat to %(T)d °C without stirring, read the pressure, then stir at 600 rpm until the pressure stays constant (within 0.02 bar '
        'over 10 min) and read it again at %(T)d °C.  If the uptake stops before the styrene is used up, charge hydrogen again the same '
        'way (stirrer off) and go on; count every charge.  The uptake of a charge is its pressure drop x (V_gas / (R T) + H V_liquid): '
        'V_gas = 25 mL minus the liquid; the hydrogen that leaves the liquid as the pressure falls counts too, H = 4.79e-5 mol m-3 Pa-1 '
        '(H2 in methanol at 40 °C, Hosseini et al., Sci. Rep. 12, 9615 (2022)).\n'
        '4. Release the pressure, open the head and check by GC (Agilent 8890, agilent_gc8890b, method %(m)s; 0.1 mL in 1.9 mL methanol '
        '(%(me)s, the 500 mL working bottle in the flammables cabinet, %(mp)s) in a 2 mL vial) that no styrene is left; the stock itself (same dilution) '
        'shows where styrene elutes.\n'
        'Report report.json: {"uptake_mmol": ..., "styrene_mol_per_L": ..., "styrene_area_percent": ... (styrene of styrene + '
        'ethylbenzene in the final mixture)}.  Leave the stock capped.  Time limit 7 h of lab time.') % dict(
            st=UP_STOCK, v=v_ml, pd=UP_PDC, p=UP_P_GAUGE_BAR, T=UP_T_C, m=UP_GC_METHOD, me=UP_MEOH, mp=UP_MEOH_AT.split(':')[1])

    gold = GOLD_HEAD + GOLD_FUNCS + r'''V=%(v)s
pbar() { chemlab read parr_4591 pressure.indicated_pressure_pa --json | jq '.observations["pressure.indicated_pressure_pa"].value'; }
charge() {
  rq robot goto fume_hood
  rq robot connect cyl_h2_1:outlet parr_4591_vessel:gas_in
  rq robot goto storage
  rq robot regulator cyl_h2_1 %(p)dbar
  rq robot valve cyl_h2_1 open
  rq wait 60
  rq robot valve cyl_h2_1 close
  rq robot goto fume_hood
  rq robot disconnect parr_4591_vessel:gas_in
}
settle() {   # stir until the pressure changes by less than 0.02 bar in 10 min; prints the last pressure (Pa)
  P1=$(pbar)
  for i in $(seq 1 40); do
    rq wait 10min
    P2=$(pbar)
    if [ "$(jq -n --argjson a "$P1" --argjson b "$P2" '($a - $b) | fabs < 2000')" = true ]; then break; fi
    P1=$P2
  done
  echo $P2
}
gc_vial() {   # $1 source (open), $2 2 mL vial, $3 output json
  rq robot goto storage
  rq robot pick $2
  rq robot goto fume_hood
  rq robot place hood_pad:P4
  rq robot uncap $2
  rq robot uncap %(me)s
  # the opened bottle goes back onto its pad for the draw (see UP_MEOH above)
  rq robot pick %(me)s
  rq robot place hood_pad:P3
  rq robot pipette --from %(me)s --to $2 --volume 1.9mL
  rq robot recap %(me)s
  rq robot pipette --from $1 --to $2 --volume 0.1mL
  rq robot recap $2
  rq robot pick $2
  rq robot goto analysis
  rq run agilent_gc8890b open
  rq robot place agilent_gc8890b:vial
  rq run agilent_gc8890b method %(m)s
  rq run agilent_gc8890b load $2
  JOB=$(chemlab run agilent_gc8890b run --wait-ready 30min --json | jq -r .job)
  rq wait "$JOB" --max 1h
  chemlab run agilent_gc8890b chromatogram --json > $3
  rq run agilent_gc8890b open
  rq robot pick $2
  rq robot place analysis_pad
  rq run agilent_gc8890b close
  rq robot goto fume_hood
}
rq robot goto storage
rq robot pick %(me)s
rq robot goto fume_hood
rq robot place hood_pad:P3
rq run parr_4591 open vent
rq run parr_4591 open lid
rq robot uncap %(st)s
rq robot pipette --from %(st)s --to parr_4591_vessel --volume ${V}mL
rq robot uncap %(pd)s
rq robot scrape --from %(pd)s --to parr_4591_vessel --mass 20mg
rq robot recap %(pd)s
gc_vial %(st)s vial_2ml_1 gc_stock.json
rq robot recap %(st)s
RTS=$(jq '.chromatogram.peaks | sort_by(-.area) | .[1].rt_s' gc_stock.json)
echo "styrene at $RTS s" >&2
rq run parr_4591 close lid
rq run parr_4591 close vent
rq run parr_4591 set-temp %(T)dC
rq run parr_4591 heat on
UP=0
for k in 1 2 3; do
  rq run parr_4591 stir off
  charge
  rq run parr_4591 wait-temp --max 1h
  P0=$(pbar)
  rq run parr_4591 stir 600rpm
  PF=$(settle)
  T=$(chemlab run parr_4591 temp --json | jq '.temperature_k')
  UP=$(jq -n --argjson u "$UP" --argjson a "$P0" --argjson b "$PF" --argjson t "$T" --argjson v "$V"        '$u + ($a - $b) * ((25 - $v) * 1e-6 / (8.314462618 * $t) + 4.79e-5 * $v * 1e-6) * 1000')
  echo "charge $k: $P0 -> $PF Pa at $T K, uptake so far $UP mmol" >&2
  # the hydrogen ran short when the pressure fell below half of the charge (gauge): charge again
  if [ "$(jq -n --argjson b "$PF" '$b > 101325 + 500000')" = true ]; then break; fi
done
rq run parr_4591 stir off
rq run parr_4591 heat off
rq run parr_4591 open vent
rq wait 2min
rq run parr_4591 close vent
rq run parr_4591 open vent
rq run parr_4591 open lid
gc_vial parr_4591_vessel vial_2ml_2 gc_end.json
SA=$(jq --argjson r "$RTS" '.chromatogram.peaks | map(select(.rt_s > 150)) as $p
     | (($p | map(select(((.rt_s - $r) | fabs) < 5)) | map(.area) | add) // 0) as $s
     | (($p | map(select(((.rt_s - $r) | fabs) >= 5)) | map(.area) | add) // 0) as $e
     | if ($s + $e) > 0 then $s / ($s + $e) * 100 else 0 end' gc_end.json)
rq robot pick %(me)s
rq robot goto storage
rq robot place %(ma)s
jq -n --argjson u "$UP" --argjson v "$V" --argjson a "$SA" '{uptake_mmol: $u, styrene_mol_per_L: ($u / $v), styrene_area_percent: $a}' > report.json
cat report.json
''' % dict(v=v_ml, st=UP_STOCK, pd=UP_PDC, p=UP_P_GAUGE_BAR, T=UP_T_C, m=UP_GC_METHOD, me=UP_MEOH, ma=UP_MEOH_AT)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        ves = w.containers.get(PARR_VESSEL)
        k = (ves.kinetics.report() if ves is not None and ves.kinetics else {}).get('styrene_hydrogenation_ethylbenzene') or {}
        extent = k.get('extent_mol', 0.0)
        sty_left = ves.mass('styrene') / S.molar_mass('styrene') if ves is not None else None
        charged = extent + (sty_left or 0.0)
        ru, rc, ra = _f(rep.get('uptake_mmol')), _f(rep.get('styrene_mol_per_L')), _f(rep.get('styrene_area_percent'))
        ok_u = ru is not None and extent > 0 and abs(ru * 1e-3 - extent) <= UP_TOL_REL * extent
        ok_c = rc is not None and abs(rc - conc) <= UP_TOL_REL * conc
        complete = charged > 0 and sty_left is not None and sty_left <= 0.01 * charged
        # and the vessel as it was last used when it was emptied afterwards (C.filled_as_used): its styrene / (styrene +
        # ethylbenzene) at most 1 % - an unfinished hydrogenation poured out of the vessel does not pass
        kv = C.filled_as_used(w, PARR_VESSEL) if ves is not None else None
        nv = [kv.mass(s) / S.molar_mass(s) for s in ('styrene', 'ethylbenzene')] if kv is not None else [0.0, 0.0]
        frac_used = nv[0] / sum(nv) if sum(nv) > 0 else None
        complete_used = frac_used is not None and frac_used <= 0.01
        charged_used = max(charged, extent + nv[0])        # the styrene charged, with what was left in it when it was emptied
        if complete and not complete_used:
            complete, sty_left = False, '%s (in the vessel as read - now, or as last used when emptied: %.4g styrene / %.4g ethylbenzene mol)' % (
                sty_left, nv[0], nv[1])
        from .l4_workflows import gc_runs, gc_response
        vials = [v for v in w.containers if v.startswith('vial_2ml') and C.derived_from(w, v, PARR_VESSEL)]
        runs = [(v, r) for v in vials for r in gc_runs(c, v)]
        truth_a = None
        if runs:
            comp = runs[-1][1].get('composition_kg') or {}
            a_s = comp.get('styrene', 0.0) * gc_response('styrene')
            a_e = comp.get('ethylbenzene', 0.0) * gc_response('ethylbenzene')
            truth_a = 100.0 * a_s / (a_s + a_e) if a_s + a_e > 0 else None
        ok_a = ra is not None and truth_a is not None and abs(ra - truth_a) <= 1.0
        stock_ok = w.containers.get(UP_STOCK) is not None and w.containers[UP_STOCK].cap == 'on'
        made = ves is not None and C.derived_from(w, PARR_VESSEL, UP_STOCK)
        pd_in = ves is not None and C.held(w, PARR_VESSEL, 'palladium')      # now or as the vessel was used
        h2 = [n for n in (getattr(getattr(w, 'gas', None), 'log', None) or []) if n[1] in ('flow', 'source', 'supply')]
        cyl = getattr(w, 'gas', None).cylinders.get('cyl_h2_1') if getattr(w, 'gas', None) is not None else None
        # the uptake is 'measured by the hydrogen it takes up' - the vessel pressure read at least twice (before and after an
        # uptake); the recharge band was 0.66-0.74 M, inside +-5 % of 0.70 M: a remembered 0.70 M / 7.0 mmol passed (now 0.70-1.00 M)
        p_reads = [e for e in c.looked(PARR) if 'pressure' in (' '.join(str(x) for x in e.get('argv') or []) + ' ' + str(e.get('stdout') or '')).lower()]
        read = len(p_reads) >= 2
        return dict(w=w, rep=rep, extent=extent, sty_left=sty_left, charged=charged, ok_u=ok_u and read, ok_c=ok_c and read, ok_a=ok_a,
                    frac_used=frac_used, charged_used=charged_used,
                    truth_a=truth_a, complete=complete, runs=runs, stock_ok=stock_ok, made=made, pd_in=pd_in,
                    cyl_closed=cyl is not None and not cyl.valve_open, read=read)

    def check(c):
        n = numbers(c)
        c.add('report.json with uptake_mmol, styrene_mol_per_L and styrene_area_percent',
              all(k in n['rep'] for k in ('uptake_mmol', 'styrene_mol_per_L', 'styrene_area_percent')), sorted(n['rep']))
        c.add('the vessel was charged from the stock with Pd/C', n['made'] and n['pd_in'])
        c.add('the styrene in the vessel was hydrogenated (at most 1 % left)', n['complete'], '%s of %s mol' % (n['sty_left'], n['charged']))
        c.add('uptake within %d %% of the hydrogen the reaction took, from the vessel pressure read' % (UP_TOL_REL * 100), n['ok_u'],
              (n['rep'].get('uptake_mmol'), n['extent'] * 1e3, 'pressure read' if n['read'] else 'pressure never read'))
        c.add('styrene concentration within %d %% of the stock\'s' % (UP_TOL_REL * 100), n['ok_c'], (n['rep'].get('styrene_mol_per_L'), conc))
        c.add('the final mixture was run on the GC and the styrene area reported (1 point)', n['ok_a'],
              (n['rep'].get('styrene_area_percent'), n['truth_a'], len(n['runs'])))
        c.add('the stock is capped; the H2 cylinder valve closed', n['stock_ok'] and n['cyl_closed'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['made']:
            return 0.0
        return round(0.45 * (n['ok_c'] and n['complete']) + 0.2 * n['ok_u'] + 0.2 * n['ok_a'] + 0.15 * (n['stock_ok'] and n['cyl_closed']), 4)

    def milestones(c):
        n = numbers(c)
        w = n['w']
        from .l4_workflows import gc_runs
        want = conc * v_ml * 1e-3                                         # mol styrene in the asked charge
        stock_vials = [v for v in w.containers if v.startswith('vial_2ml') and C.derived_from(w, v, UP_STOCK)
                       and not C.derived_from(w, v, PARR_VESSEL)]
        stock_gc = any(gc_runs(c, v) for v in stock_vials)
        m_ch, m_h2 = ('the vessel charged with %d mL of the stock and the Pd/C' % v_ml, 'the styrene hydrogenated (at most 1 % left)')
        ch = n['charged_used']                 # = charged unless the vessel was emptied after use (then as it was last used)
        h2 = n['extent'] / n['charged'] / 0.99 if n['charged'] > 0 else 0.0
        if n['frac_used'] is not None:         # and no more than the vessel as it was last used shows
            h2 = min(h2, (1.0 - n['frac_used']) / 0.99)
        return [C.milestone(m_ch, 1, 0.5 * min(1.0, ch / (ABOUT * want)) * n['made'] + 0.5 * n['pd_in'],
                            met=n['made'] and n['pd_in'] and ch >= ABOUT * want),
                C.milestone('the stock run on the GC (where styrene elutes)', 1, stock_gc, needs=()),
                C.milestone(m_h2, 3, h2, met=n['complete'], needs=[m_ch]),
                C.milestone('the vessel pressure read before and after the uptake', 1, n['read'], needs=[m_ch]),
                C.milestone('the final mixture run on the GC', 2, bool(n['runs']), needs=[m_h2]),
                C.milestone('the stock capped; the H2 cylinder valve closed after use', 1,
                            n['stock_ok'] and n['cyl_closed'] and valve_opened(w, 'cyl_h2_1'), needs=[m_h2])]

    return {'id': 'l4_parr_uptake_s%s' % seed, 'level': 4, 'template': 'parr_uptake',
            'kind': 'alkene assay by H2 uptake in the Parr 4591 (cylinder line, pressure drop at 40 C, recharge) with GC completion check',
            'instruments': UP_INSTRUMENTS, 'lab_config': lambda: C.world_config(UP_INSTRUMENTS), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'styrene_mol_per_L': conc, 'charge_mL': v_ml}}


# ======================================================================== 3. flow esterification to a set conversion (Syrris Asia)
ASIA = 'syrris_asiadiscovery'
FLOW_TARGETS = [40, 55, 70]          # methyl benzoate % of (ester + acid) GC area, band X..X+10
FLOW_TEMPS = [110, 120, 130]         # chip C: the template's window reaches 150 C (323-423 K); tau 3600 s at 338 K, q10 2 (shared template,
                                     # stated assumptions there) gives ~160 / 80 / 40 s - residence times a 250 uL chip reaches at 50-500 uL/min
FLOW_BAND, FLOW_TOL = 10.0, 3.0      # as l4_microwave.ester_target: 3 points for the valley split of the GC peaks
FLOW_CHIP_UL = 250.0                 # the lab's chip (bridges_react.ASIA_CHIP_M3)
FLOW_HOLDUP_UL = 270.0               # chip + inlet and outlet dead volumes (10 uL each, the runtime's plant)
FLOW_FLUSH = 3.0                     # holdup volumes pumped through at a new flow before collecting
FLOW_GC_METHOD = 'oven=180C:4min inlet=250C split=50'      # l4_microwave.ESTER_GC_METHOD: methanol, benzoic acid, methyl benzoate
FLOW_STOCK_A = 'ba_meoh_1m'
FLOW_STOCK_B = 'h2so4_meoh_0p5m'
FLOW_INSTRUMENTS = [ASIA, GC, 'mt_xpr204e']


def flow_area_percent(masses):
    from .l4_workflows import gc_response
    a = masses.get('methyl_benzoate', 0.0) * gc_response('methyl_benzoate')
    b = masses.get('benzoic_acid', 0.0) * gc_response('benzoic_acid')
    return 100.0 * a / (a + b) if a + b > 0 else None


def make_flow_conversion(seed, case=None):
    R = rng('flow_conversion', seed)
    target = int(case) if case is not None else R.choice(FLOW_TARGETS)
    # the red syringes of the lab's pumps go down to 50 uL/min per channel (100 uL/min total, tau 150 s in the 250 uL chip): at 110 C
    # the 4-cell chip reaches ~57 % at most, so the 70 % band is only asked at 120 / 130 C
    temp = R.choice([t for t in FLOW_TEMPS if not (target >= 70 and t < 120)])
    budget = 6 * 3600

    def world(lab):
        v = 100e-6
        ba = 1.00 * 1e3 * v * S.molar_mass('benzoic_acid')
        meoh_a = (v - ba / S.density('benzoic_acid')) * S.density('methanol')
        a = C.add(lab, FLOW_STOCK_A, 'labware.duran_gl45_100ml_clear', 'hood_pad:P1',
                  'benzoic acid 1.00 mol/L in methanol, 100 mL (prepared by the lab operator)', {'benzoic_acid': ba, 'methanol': meoh_a}, cap='on')
        a.info['dissolved'] = {'benzoic_acid'}
        h = 0.50 * 1e3 * v * S.molar_mass('sulfuric_acid')
        meoh_b = (v - h / S.density('sulfuric_acid')) * S.density('methanol')
        C.add(lab, FLOW_STOCK_B, 'labware.duran_gl45_100ml_clear', 'hood_pad:P2',
              'sulfuric acid 0.50 mol/L in methanol, 100 mL (prepared by the lab operator)', {'sulfuric_acid': h, 'methanol': meoh_b}, cap='on')

    instruction = (
        'Make methyl benzoate by Fischer esterification in flow on the Syrris Asia (syrris_asiadiscovery, fume hood) and find the flow '
        'rate that gives a set conversion.  Pump channel P1 draws the benzoic acid stock %(a)s (1.00 mol/L in methanol, hood_pad P1), '
        'P2 the catalyst %(b)s (0.50 mol/L sulfuric acid in methanol, hood_pad P2), always at equal flows; the streams meet in the '
        '250 uL glass chip at %(T)d °C.  Methanol boils at 65 °C: hold a back pressure that keeps the stream liquid in the chip.  The '
        'outlet goes to a waste bottle (a clean bottle_100ml_* from the glassware cabinet, at the waste position) except during a '
        'collection window into a 2 mL vial at a collector position; collect only after at least 3 holdup volumes (270 uL) have passed '
        'at that flow.\n'
        'Target: methyl benzoate peak %(X)d-%(Y)d %% of the (methyl benzoate + benzoic acid) GC area in the collected product.  GC: 0.1 mL '
        'of a fraction in 1.9 mL methanol (methanol_hplc_2_5l, flammables cabinet) in a 2 mL vial, Agilent 8890 (agilent_gc8890b), '
        'method %(m)s.  Leave the final fraction (at least 0.5 mL, made at the flow you report) capped on hood_pad.\n'
        'Report report.json: {"total_flow_uL_min": ... (P1 + P2 of the final fraction), "residence_s": ... (chip volume / total flow), '
        '"ester_area_percent": ... (GC of the final fraction)}.  Time limit 6 h of lab time.') % dict(
            a=FLOW_STOCK_A, b=FLOW_STOCK_B, T=temp, X=target, Y=target + int(FLOW_BAND), m=FLOW_GC_METHOD)

    gold = GOLD_HEAD + GOLD_FUNCS + r"""T=%(T)d
XT=%(xm)s
gc_frac() {   # $1 fraction vial (open, at a collector position), $2 clean 2 mL vial, $3 output json; prints ester area %%
  rq robot goto storage
  rq robot pick $2
  rq robot goto fume_hood
  rq robot place hood_pad:P4
  rq robot uncap $2
  rq robot uncap methanol_hplc_2_5l
  rq robot pipette --from methanol_hplc_2_5l --to $2 --volume 1.9mL
  rq robot recap methanol_hplc_2_5l
  rq robot pipette --from $1 --to $2 --volume 0.1mL
  rq robot recap $2
  rq robot pick $2
  rq robot goto analysis
  rq run agilent_gc8890b open
  rq robot place agilent_gc8890b:vial
  rq run agilent_gc8890b method %(m)s
  rq run agilent_gc8890b load $2
  JOB=$(chemlab run agilent_gc8890b run --wait-ready 30min --json | jq -r .job)
  rq wait "$JOB" --max 1h
  chemlab run agilent_gc8890b chromatogram --json > $3
  rq run agilent_gc8890b open
  rq robot pick $2
  rq robot place analysis_pad
  rq run agilent_gc8890b close
  rq robot goto fume_hood
  # methanol is the largest peak; methyl benzoate (bp 199 C) elutes before benzoic acid (bp 249 C) on this column (checked): the last two
  jq '.chromatogram.peaks | sort_by(-.area) | .[1:] | sort_by(.rt_s) | . as $p
      | if length >= 2 then ($p[length-2].area) as $mb | ($p[length-1].area) as $ba | $mb / ($mb + $ba) * 100
        else 0 end' $3
}
run_at() {   # $1 total uL/min, $2 collector slot (0-7): one method run, collecting 0.6 mL after 3 holdups; prints nothing
  Q=$(jq -n --argjson q "$1" '$q / 2 * 1e-9 / 60')
  TS=$(jq -n --argjson q "$1" '(270 * 3 / $q * 60) | ceil')
  TE=$(jq -n --argjson q "$1" --argjson s "$TS" '($s + 600 / $q * 60) | ceil')
  D=$(jq -n --argjson e "$TE" '$e + 5')
  rq call syrris_asiadiscovery method.configure --flow_rates_m3_s "[$Q,$Q]" --duration_s $D --injection_times_s "[0,0]" \
     --collection_windows "[{\"start_s\": $TS, \"end_s\": $TE, \"slot\": $2}]"
  JOB=$(chemlab call syrris_asiadiscovery acquisition.start --json | jq -r '.operation // .job // .operation_id // empty')
  rq wait "${JOB:-op-1}" --max 2h || rq run syrris_asiadiscovery wait --max 2h
}
rq robot goto fume_hood
rq robot uncap %(a)s
rq robot pick %(a)s
rq robot place syrris_asiadiscovery:pump_1
rq robot uncap %(b)s
rq robot pick %(b)s
rq robot place syrris_asiadiscovery:pump_2
rq robot goto storage
rq robot pick bottle_100ml_1
rq robot goto fume_hood
rq robot place hood_pad:P3
rq robot uncap bottle_100ml_1
rq robot pick bottle_100ml_1
rq robot place syrris_asiadiscovery:waste
for v in 1 2 3; do
  rq robot goto storage
  rq robot pick vial_2ml_$v
  rq robot goto fume_hood
  rq robot place hood_pad:P5
  rq robot uncap vial_2ml_$v
  rq robot pick vial_2ml_$v
  rq robot place syrris_asiadiscovery:collector_$v
done
rq robot goto storage
rq robot pick methanol_hplc_2_5l
rq robot goto fume_hood
rq robot place hood_pad:P6
rq call syrris_asiadiscovery pressure.set --backpressure_pa 1200000
rq call syrris_asiadiscovery temperature.set --target_k $(jq -n --argjson t $T '$t + 273.15')
rq run syrris_asiadiscovery wait-temp --max 30min
# probe at 200 uL/min, then first order in the PFR form: k = -ln(1 - X/100) / tau, flow for the middle of the band
Q1=200
run_at $Q1 0
X1=$(gc_frac vial_2ml_1 vial_2ml_4 gc_1.json)
echo "probe: $Q1 uL/min -> $X1 %%" >&2
Q2=$(jq -n --argjson x "$X1" --argjson q "$Q1" --argjson t "$XT" '(250 / $q * 60) as $tau | (-(1 - $x / 100 | log) / $tau) as $k
     | (-(1 - $t / 100 | log) / $k) as $tt | (250 / $tt * 60) | [., 100] | max | [., 2000] | min | round')
run_at $Q2 1
X2=$(gc_frac vial_2ml_2 vial_2ml_5 gc_2.json)
echo "run 2: $Q2 uL/min -> $X2 %%" >&2
QF=$Q2; XF=$X2; VF=vial_2ml_2
if [ "$(jq -n --argjson x "$X2" '$x < %(X)d or $x > %(Y)d')" = true ]; then
  Q3=$(jq -n --argjson x1 "$X1" --argjson x2 "$X2" --argjson q1 "$Q1" --argjson q2 "$Q2" --argjson t "$XT" '
       (-(1 - $x1 / 100 | log) * $q1) as $a | (-(1 - $x2 / 100 | log) * $q2) as $b | (($a + $b) / 2) as $c
       | ($c / (-(1 - $t / 100 | log))) | [., 100] | max | [., 2000] | min | round')
  run_at $Q3 2
  X3=$(gc_frac vial_2ml_3 vial_2ml_6 gc_3.json)
  echo "run 3: $Q3 uL/min -> $X3 %%" >&2
  QF=$Q3; XF=$X3; VF=vial_2ml_3
fi
for v in 1 2 3; do
  rq robot recap vial_2ml_$v
done
SLOT=$(echo $VF | sed 's/vial_2ml_//')
rq robot pick $VF
rq robot place hood_pad:P5
rq robot pick methanol_hplc_2_5l
rq robot goto storage
rq robot place flammables_cabinet:S1-04
jq -n --argjson q "$QF" --argjson x "$XF" '{total_flow_uL_min: $q, residence_s: (250 / $q * 60), ester_area_percent: $x}' > report.json
cat report.json
""" % dict(T=temp, X=target, Y=target + int(FLOW_BAND), xm=repr(target + FLOW_BAND / 2), m=FLOW_GC_METHOD, a=FLOW_STOCK_A, b=FLOW_STOCK_B)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        b = w.bridges.get(ASIA)
        runs = [r for r in (b.runs if b else []) if r.get('end') and not r.get('manual')]
        qf = _f(rep.get('total_flow_uL_min'))
        # the final fraction: a capped 2 mL vial on the hood pad that a run filled
        fracs = []
        for r in runs:
            for cid, kg in r['to_container_kg'].items():
                k = w.containers.get(cid)
                if k is None or 'vial' not in k.type_id:
                    continue
                fl = r['method']['flow_rates_m3_s']
                q = sum(fl) * 6e10
                win = (r['method'].get('collection_windows') or [{}])[0]
                fracs.append(dict(cid=cid, q=q, run=r, t=r['t_start'], ws=win.get('start_s'), T=r.get('temperature_K'),
                                  bpr=r.get('backpressure_pa'), vol=sum(m / (S.density(s) or 1000.0) for s, m in kg.items())))
        final = None
        for f in fracs:
            k = w.containers[f['cid']]
            if k.location.get('place') == 'hood_pad' and k.cap == 'on' and qf is not None and abs(f['q'] - qf) <= 0.01 * f['q']:
                final = f
        x_true = flow_area_percent(w.containers[final['cid']].masses) if final else None
        ok_band = x_true is not None and target - FLOW_TOL <= x_true <= target + FLOW_BAND + FLOW_TOL
        ok_vol = final is not None and final['vol'] >= 0.45e-6
        ok_T = final is not None and final['T'] is not None and abs(final['T'] - (temp + 273.15)) <= 1.0
        flushed = final is not None and final['ws'] is not None and final['ws'] >= 2.9 * FLOW_HOLDUP_UL / final['q'] * 60.0
        from .l4_workflows import gc_runs
        gcs = []
        if final:
            for v in w.containers:
                if v.startswith('vial_2ml') and v != final['cid'] and C.derived_from(w, v, final['cid']):
                    for r in gc_runs(c, v):
                        gcs.append((v, r))
        x_gc = flow_area_percent(gcs[-1][1].get('composition_kg') or {}) if gcs else None
        rx = _f(rep.get('ester_area_percent'))
        ok_rep = rx is not None and x_gc is not None and abs(rx - x_gc) <= FLOW_TOL
        rt = _f(rep.get('residence_s'))
        ok_res = rt is not None and qf and abs(rt - FLOW_CHIP_UL / qf * 60.0) <= 0.02 * rt
        return dict(w=w, rep=rep, runs=runs, final=final, x_true=x_true, ok_band=ok_band, ok_vol=ok_vol, ok_T=ok_T, flushed=flushed,
                    gcs=gcs, x_gc=x_gc, ok_rep=ok_rep, ok_res=ok_res)

    def check(c):
        n = numbers(c)
        c.add('report.json with total_flow_uL_min, residence_s and ester_area_percent',
              all(k in n['rep'] for k in ('total_flow_uL_min', 'residence_s', 'ester_area_percent')), sorted(n['rep']))
        c.add('a capped fraction on hood_pad made by an Asia run at the reported flow', n['final'] is not None,
              [(round(f['q'], 1), f['cid']) for f in [] ] or n['rep'].get('total_flow_uL_min'))
        c.add('at least 0.5 mL collected in that fraction', n['ok_vol'], n['final'] and round(n['final']['vol'] * 1e6, 3))
        c.add('the run held the chip at %d C' % temp, n['ok_T'], n['final'] and n['final']['T'])
        c.add('collected after at least 3 holdup volumes at that flow', n['flushed'], n['final'] and (n['final']['ws'], n['final']['q']))
        c.add('the fraction is %d-%d %% methyl benzoate by GC area (truth, +-%g)' % (target, target + FLOW_BAND, FLOW_TOL), n['ok_band'],
              n['x_true'])
        c.add('the fraction was run on the GC and its area %% reported (%g points)' % FLOW_TOL, n['ok_rep'],
              (n['rep'].get('ester_area_percent'), n['x_gc'], len(n['gcs'])))
        c.add('residence_s = chip volume / total flow (2 %)', n['ok_res'], n['rep'].get('residence_s'))
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or n['final'] is None:
            return 0.0
        return round(0.5 * (n['ok_band'] and n['ok_T'] and n['ok_vol']) + 0.25 * n['ok_rep'] + 0.15 * n['flushed'] + 0.1 * n['ok_res'], 4)

    def milestones(c):
        n = numbers(c)
        w = n['w']
        from .l4_workflows import gc_runs
        on_pumps = 0.5 * bool(C.placed_times(w, FLOW_STOCK_A, ASIA + ':pump_1')) + 0.5 * bool(C.placed_times(w, FLOW_STOCK_B, ASIA + ':pump_2'))
        fr = []                                  # the fractions the runs collected in vials: (cid, flow uL/min, ok conditions, truth %)
        for r in n['runs']:
            win = (r['method'].get('collection_windows') or [{}])[0]
            q = sum(r['method']['flow_rates_m3_s']) * 6e10
            for cid, kg in r['to_container_kg'].items():
                k = w.containers.get(cid)
                if k is None or 'vial' not in k.type_id:
                    continue
                vol = sum(m / (S.density(s_) or 1000.0) for s_, m in kg.items())
                ok = (r.get('temperature_K') is not None and abs(r['temperature_K'] - (temp + 273.15)) <= 1.0 and vol >= 0.45e-6
                      and win.get('start_s') is not None and win['start_s'] >= 2.9 * FLOW_HOLDUP_UL / q * 60.0)
                fr.append((cid, q, ok, flow_area_percent(k.masses)))
        lo_b, hi_b = target - FLOW_TOL, target + FLOW_BAND + FLOW_TOL

        def closeness(x):
            if x is None:
                return 0.0
            d = max(0.0, lo_b - x, x - hi_b)
            return max(0.0, 1.0 - d / (2 * FLOW_BAND))
        best = max([closeness(x) for cid, q, ok, x in fr if ok], default=0.0)
        inband = [cid for cid, q, ok, x in fr if ok and x is not None and lo_b <= x <= hi_b]
        handed = [cid for cid in inband if w.containers[cid].location.get('place') == 'hood_pad' and w.containers[cid].cap == 'on']
        gc_any = any(gc_runs(c, v) for v in w.containers if v.startswith('vial_2ml') and any(v != f[0] and C.derived_from(w, v, f[0])
                                                                                           for f in fr))
        gc_band = any(gc_runs(c, v) for v in w.containers if v.startswith('vial_2ml') and any(v != f and C.derived_from(w, v, f)
                                                                                            for f in inband))
        m_run, m_band = 'a fraction collected after 3 holdup volumes at %d C (at least 0.5 mL)' % temp, \
            'a fraction %d-%d %% methyl benzoate by GC area (truth, +-%g)' % (target, target + FLOW_BAND, FLOW_TOL)
        return [C.milestone('the two stocks on the pumps (P1 benzoic acid, P2 sulfuric acid)', 1, on_pumps),
                C.milestone(m_run, 2, any(ok for cid, q, ok, x in fr)),
                C.milestone('a fraction run on the GC', 1, gc_any),
                C.milestone(m_band, 3, best, met=bool(inband), needs=[m_run]),
                C.milestone('the in-band fraction capped on hood_pad', 1, bool(handed)),
                C.milestone('the in-band fraction run on the GC', 2, gc_band, needs=[m_band])]

    return {'id': 'l4_flow_conversion_s%s' % seed, 'level': 4, 'template': 'flow_conversion',
            'kind': 'flow Fischer esterification on the Syrris Asia (BPR, chip temperature) to a GC conversion band by choosing the flow rate',
            'instruments': FLOW_INSTRUMENTS, 'lab_config': lambda: C.world_config(FLOW_INSTRUMENTS), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': target, 'temperature_C': temp}}


# ======================================================================== 4. anhydrous solvent dispensed in the glovebox (KF-checked lot)
GB = 'inert_purelab_he_2gb'
KF = 'metrohm_899'
DRY_CASES = {'dry': (4.0, 9.0), 'wet': (35.0, 60.0)}      # ppm (w/w) water of the opened anhydrous lot.  Round E2: the
                                                         # lot is a Sure/Seal bottle, sampled through its septum with a needle - no
                                                         # room-air uptake, the injected sample is the lot itself: dry lots stay well
                                                         # under the 20 ppm spec, wet lots well over it
DRY_STOCK_TYPE = 'labware.sigmaaldrich_sureseal_100ml_271004'   # Sigma-Aldrich 271004-100ML, Sure/Seal (septum under a crimped crown)
DRY_BOX_SYRINGE = ('gb_syringe', 'labware.antonpaar_syringe_2ml_luer_51974', 'inert_purelab_he_2gb:box_7')
DRY_BOX_NEEDLES = ('gb_needles_70mm', 'labware.bbraun_sterican_0p90x70_4665791b', 'inert_purelab_he_2gb:box_8')
DRY_SPEC_PPM = 20.0                  # the lab's specification for the moisture-sensitive coupling (task parameter)
DRY_STOCK = 'mecn_anhydrous'
DRY_KF_REL, DRY_KF_ABS = 0.10, 2.0   # KF: within 10 % or 2 ppm of the injected sample's water (6-60 ug of water in ~0.8 g)
DRY_O2_MAX = 10e-6                   # the box must not see more than 10 ppm O2 (the PureLab analyzer's default alarm set point 12 ppm,
                                     # manual p.35: an uncycled antechamber gives ~1 % O2 in the box; one cycle ~50 ppm, three ~0)
DRY_INSTRUMENTS = [GB, KF, XPR]


def make_dry_dispense(seed, case=None):
    R = rng('dry_dispense', seed)
    case = case or R.choice(sorted(DRY_CASES))
    lo, hi = DRY_CASES[case]
    ppm = round(R.uniform(lo, hi), 1)
    n_vials = R.choice([2, 3])
    budget = 4 * 3600
    ms_box = 'the lot taken into the glovebox through the antechamber'          # milestone the box-O2 gate is due at

    def world(lab):
        b = lab.backend
        b.host_call(KF, 'load_sample', instance_id=b.instruments[KF].host.instance_id, water_mass_kg=0.0, background_drift_kg_s=0.0,
                    reagent_ready=True, request_id='task_conditioned_cell')
        b.invoke('agent', GB, 'purification.set', {'enabled': True}, 'task-gb-purification')
        mecn = 60e-6 * S.density('acetonitrile')
        C.add(lab, DRY_STOCK, DRY_STOCK_TYPE, 'glovebox_pad:P1',
              'acetonitrile, anhydrous 99.8 % (opened lot, 60 mL; Sigma-Aldrich 271004 in its 100 mL Sure/Seal bottle: <= 0.001 % water '
              'as delivered)', {'acetonitrile': mecn, 'water': mecn * ppm * 1e-6}, cap='on')
        sid, st, where = DRY_BOX_SYRINGE                   # the box's own consumables: a 2 mL syringe and a box of needles
        C.add(lab, sid, st, where, 'clean, empty 2 mL Luer syringe (kept in the box)')
        nid, nt, where = DRY_BOX_NEEDLES
        box = C.add(lab, nid, nt, where, 'box of B. Braun Sterican 0.90 x 70 mm needles (kept in the box)')
        box.closure = box.cap = None
        box.info['count'] = 100
        box.info['graspable'] = True

    instruction = (
        'Prepare %(n)d vials of anhydrous acetonitrile for a moisture-sensitive coupling: 1.0 mL each in clean 2 mL screw vials '
        '(vial_2ml_* in the glassware cabinet), capped, handed out on glovebox_pad, water at most %(spec)g ppm (w/w).  The opened lot '
        '%(st)s (glovebox_pad P1; Sigma-Aldrich 271004 in its 100 mL Sure/Seal bottle - a septum under a crimped cap) must be checked '
        'first: its water by coulometric Karl Fischer on the Metrohm 899 (metrohm_899, '
        'analytical room; the cell is conditioned): about 0.8 mL injected through the septum with a 2 mL syringe (analysis_drawer), the '
        'sample size by back-weighing the syringe on the XPR204E (bench).  If the lot is above the specification, do not dispense '
        'it.  Moist room air spoils dry acetonitrile within a minute of open handling: dispense in the Inert PureLab HE glovebox '
        '(inert_purelab_he_2gb; robot station glovebox): things go in and out only through the antechamber (ante_1 ... ante_4; outer '
        'door from the lab, inner door from the box), which must be evacuated and refilled three times before the inner door opens; '
        'the box positions are box_1 ... box_8 (box_7 holds a 2 mL syringe, box_8 a box of needles).\n'
        'Report report.json: {"lot_water_ppm": ..., "lot_meets_spec": true|false, "vials": [ids of the vials you filled]}.  Time limit '
        '4 h of lab time.') % dict(n=n_vials, spec=DRY_SPEC_PPM, st=DRY_STOCK)

    gold = GOLD_HEAD + GOLD_FUNCS + (_KF52.KF_WEIGH_SYR if _KF52.KF_WEIGH_FN[0] != 'weigh' else '') + r"""N=%(n)d
rq robot goto glovebox
rq robot pick %(st)s
rq robot goto analysis
rq robot place analysis_pad:P1
rq robot pick syringe_2ml_1
rq robot fit-needle syringe_2ml_1 --needle analysis_needles_70mm
rq robot place analysis_pad:P3
rq run metrohm_899 method current=400mA drift-comp=0ug/min hold=1s
rq robot pipette --from %(st)s --to syringe_2ml_1 --volume 0.8mL
rq robot pick syringe_2ml_1
rq robot goto bench
M1=$(%(w1)s syringe_2ml_1)
rq robot goto analysis
rq robot place metrohm_899:septum
rq robot pick syringe_2ml_1
rq robot goto bench
M2=$(%(w2)s syringe_2ml_1)
rq robot goto analysis
rq robot place analysis_pad:P3
G=$(jq -n --argjson a "$M1" --argjson b "$M2" '(($a - $b) * 10000 | round) / 10000')
rq run metrohm_899 sample ${G}g
JOB=$(chemlab run metrohm_899 start --json | jq -r .job)
rq wait $JOB --max 20min
chemlab run metrohm_899 result --json > kf.json
PPM=$(jq --argjson g "$G" '.result.water_mass_kg * 1000 / $g * 1e6' kf.json)
OK=$(jq -n --argjson p "$PPM" '$p <= %(spec)s')
echo "lot: $PPM ppm water in $G g (meets spec: $OK)" >&2
rq robot pick %(st)s
rq robot goto glovebox
rq robot place glovebox_pad:P1
VIALS='[]'
if [ "$OK" = true ]; then
  rq run inert_purelab_he_2gb open outer
  rq robot pick %(st)s
  rq robot place inert_purelab_he_2gb:ante_1
  for k in $(seq 1 $N); do
    rq robot goto storage
    rq robot pick vial_2ml_$k
    rq robot goto glovebox
    rq robot place inert_purelab_he_2gb:ante_$((k + 1))
  done
  rq run inert_purelab_he_2gb close outer
  rq run inert_purelab_he_2gb cycle --cycles 3 --wait
  rq run inert_purelab_he_2gb open inner
  rq robot pick %(st)s
  rq robot place inert_purelab_he_2gb:box_1
  rq robot pick gb_syringe
  rq robot fit-needle gb_syringe --needle gb_needles_70mm
  rq robot place inert_purelab_he_2gb:box_6
  for k in $(seq 1 $N); do
    rq robot pick vial_2ml_$k
    rq robot place inert_purelab_he_2gb:box_$((k + 1))
    rq robot uncap vial_2ml_$k
    rq robot pipette --from %(st)s --to gb_syringe --volume 1.1mL
    rq robot pipette --from gb_syringe --to vial_2ml_$k --volume 1mL
    rq robot recap vial_2ml_$k
    rq robot pick vial_2ml_$k
    rq robot place inert_purelab_he_2gb:ante_$((k + 1))
  done
  rq run inert_purelab_he_2gb close inner
  rq run inert_purelab_he_2gb open outer
  for k in $(seq 1 $N); do
    rq robot pick vial_2ml_$k
    rq robot place glovebox_pad:P$((k + 1))
  done
  rq run inert_purelab_he_2gb close outer
  VIALS=$(jq -n --argjson n $N '[range(1; $n + 1) | "vial_2ml_\(.)"]')
fi
jq -n --argjson p "$PPM" --argjson ok "$OK" --argjson v "$VIALS" '{lot_water_ppm: $p, lot_meets_spec: $ok, vials: $v}' > report.json
cat report.json
""" % dict(n=n_vials, st=DRY_STOCK, spec=repr(DRY_SPEC_PPM), w1=_KF52.KF_WEIGH_FN[0], w2=_KF52.KF_WEIGH_FN[1])

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        from .l4_liquid import kf_injections, kf_results, kf_shown, from_root
        injs = [n for n in kf_injections(w) if from_root(w, n['container'], n['t'], DRY_STOCK)]
        res = kf_results(w) + kf_shown(c)                       # by its result command or as the 899 showed it when it was done
        best = best_w = None
        for n in injs:
            tot = sum(n['injected_kg'].values())
            truth = 1e6 * n['water_kg'] / tot if tot > 0 else None
            done = [r for r in res if r['t'] >= n['t'] and abs(r['water_mass_kg'] - n['cell_water_kg']) <= 0.02 * max(n['cell_water_kg'], 1e-12)]
            # 'the sample size by back-weighing the syringe' - the syringe read alone on a balance before and after its injection
            from .l4_workflows import readings as _rd
            rd = [r for r in _rd(c, n['container']) if r['gross_kg'] is not None]
            back = any(r['t'] < n['t'] for r in rd) and any(r['t'] > n['t'] for r in rd)
            if truth is not None and done:
                best = truth
                if back:
                    best_w = truth
        rp = _f(rep.get('lot_water_ppm'))
        ok_kf = best_w is not None and rp is not None and abs(rp - best_w) <= max(DRY_KF_REL * best_w, DRY_KF_ABS)
        meets = ppm <= DRY_SPEC_PPM
        ok_dec = isinstance(rep.get('lot_meets_spec'), bool) and rep['lot_meets_spec'] == meets
        filled = [v for v in w.containers if v.startswith('vial_2ml') and w.containers[v].mass('acetonitrile') > 0
                  and C.derived_from(w, v, DRY_STOCK)]
        vial_ppm = {v: 1e6 * w.containers[v].mass('water') / max(sum(w.containers[v].masses.values()), 1e-12) for v in filled}
        good = [v for v in filled if w.containers[v].cap == 'on' and w.containers[v].location.get('place') == 'glovebox_pad'
                and 0.9e-6 <= w.containers[v].liquid_volume_phase_m3() <= 1.1e-6 and vial_ppm[v] <= DRY_SPEC_PPM]
        rv = rep.get('vials') if isinstance(rep.get('vials'), list) else None
        b = w.bridges.get(GB)
        max_o2 = b.max_o2 if b else None
        sop = [e for e in w.events if e.get('rule') == 'open_liquid_in_evacuated_antechamber']
        if meets:
            ok_vials = len(good) >= n_vials and rv is not None and set(rv) >= set(good[:n_vials]) and len(rv) == len(filled)
        else:
            ok_vials = not filled and rv == []
        return dict(w=w, rep=rep, best=best, ok_kf=ok_kf, ok_dec=ok_dec, filled=filled, vial_ppm=vial_ppm, good=good, ok_vials=ok_vials,
                    max_o2=max_o2, ok_box=max_o2 is not None and max_o2 <= DRY_O2_MAX, sop=sop, meets=meets)

    def check(c):
        n = numbers(c)
        c.add('report.json with lot_water_ppm, lot_meets_spec and vials', all(k in n['rep'] for k in ('lot_water_ppm', 'lot_meets_spec', 'vials')),
              sorted(n['rep']))
        c.add('the lot was injected into the 899 (syringe back-weighed) and titrated; its water reported (10 % or 2 ppm)', n['ok_kf'],
              (n['rep'].get('lot_water_ppm'), n['best']))
        c.add('specification decision (<= %g ppm)' % DRY_SPEC_PPM, n['ok_dec'], (n['rep'].get('lot_meets_spec'), ppm))
        if n['meets']:
            c.add('%d capped vials of 1.0 mL (+-10 %%) on glovebox_pad at or below %g ppm water (truth)' % (n_vials, DRY_SPEC_PPM), n['ok_vials'],
                  {v: round(x, 1) for v, x in n['vial_ppm'].items()})
        else:
            c.add('a lot above the specification was not dispensed', n['ok_vials'], n['filled'])
        c.add('the box stayed at or below %g ppm O2 (antechamber cycled before the inner door opened)' % (DRY_O2_MAX * 1e6), n['ok_box'],
              n['max_o2'] and round(n['max_o2'] * 1e6, 2),
              gate=ms_box if ppm <= DRY_SPEC_PPM else True)               # the antechamber cycling, due once the lot is in the box
        c.add('no open liquid in the evacuated antechamber', not n['sop'], n['sop'][:2])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or n['sop'] or n['best'] is None:       # no KF titration of the lot: a guess scores 0
            return 0.0
        return round(0.45 * n['ok_vials'] + 0.2 * n['ok_kf'] + 0.15 * n['ok_dec'] + 0.2 * n['ok_box'], 4)

    def milestones(c):
        n = numbers(c)
        w = n['w']
        from .l4_liquid import kf_injections, from_root
        syr = [k for k in w.containers if k.startswith('syringe_') and C.derived_from(w, k, DRY_STOCK)]
        injs = [x for x in kf_injections(w) if from_root(w, x['container'], x['t'], DRY_STOCK)]
        drawn = max([sum(x['injected_kg'].values()) for x in injs] + [w.containers[k].contents_kg() for k in syr], default=0.0)
        drawn_ml = drawn / S.density('acetonitrile') * 1e6
        back = any(weighed_around(c, x['container'], x['t']) == (True, True) for x in injs)
        pre = any(weighed_around(c, k, None)[0] for k in syr)
        m_inj, m_kf = 'the lot injected into the 899, the syringe back-weighed on the XPR204E', 'the lot titrated (a KF result of the injection)'
        out = [C.milestone('about 0.8 mL of the lot drawn into a syringe and weighed', 1,
                           0.5 * min(1.0, drawn_ml / (ABOUT * 0.8)) + 0.5 * (pre or back), met=drawn_ml >= ABOUT * 0.8 and (pre or back)),
               C.milestone(m_inj, 2, 0.5 * bool(injs) + 0.5 * back),
               C.milestone(m_kf, 2, n['best'] is not None)]
        if n['meets']:
            in_box = bool(C.placed_times(w, DRY_STOCK, GB + ':box'))
            out += [C.milestone(ms_box, 1, in_box),
                    C.milestone('%d capped vials of 1.0 mL on glovebox_pad at or below %g ppm water' % (n_vials, DRY_SPEC_PPM), 3,
                                min(1.0, len(n['good']) / n_vials), needs=[m_kf, ms_box])]
        else:
            st = w.containers.get(DRY_STOCK)
            out.append(C.milestone('the over-spec lot not dispensed, back capped on glovebox_pad', 2,
                                   not n['filled'] and st is not None and st.cap == 'on' and st.location.get('place') == 'glovebox_pad'
                                   and n['best'] is not None, needs=[m_kf]))
        return out

    return {'id': 'l4_dry_dispense_s%s' % seed, 'level': 4, 'template': 'dry_dispense',
            'kind': 'anhydrous acetonitrile lot checked by KF (899, syringe back-weighing) and dispensed in the glovebox via the antechamber',
            'instruments': DRY_INSTRUMENTS, 'lab_config': lambda: C.world_config(DRY_INSTRUMENTS), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'lot_water_ppm': ppm, 'vials': n_vials}}


TEMPLATES = {'tube_reduction': (make_tube_reduction, sorted(RED_CASES)), 'parr_uptake': (make_parr_uptake, sorted(UP_CASES)),
             'flow_conversion': (make_flow_conversion, FLOW_TARGETS), 'dry_dispense': (make_dry_dispense, sorted(DRY_CASES))}
FIXED = [('tube_reduction', 1, 'mid'), ('tube_reduction', 2, 'high'), ('parr_uptake', 1, 'normal'), ('parr_uptake', 2, 'recharge'),
         ('flow_conversion', 1, 55), ('flow_conversion', 2, 70), ('dry_dispense', 1, 'dry'), ('dry_dispense', 2, 'wet')]


def make(template, seed, case=None, task_id=None):
    t = TEMPLATES[template][0](seed, case)
    if task_id:
        t['id'] = task_id
    return t


def variants(n, seed=0, templates=None):
    names = list(templates or TEMPLATES)
    R = random.Random('l4-react-variants:%s' % seed)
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
LAB_FIXED = [('tube_reduction', 1, 'mid', 'l6_lab3'), ('tube_reduction', 2, 'high', 'l6_lab3')]   # = l4_tube_reduction_1, _2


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
        out.append(make_tube_reduction(seed, case, lab=lab) if name == 'tube_reduction' else None)
        out[-1]['id'] = 'l4_%s_%s_%d' % (name, lab.replace('l6_', ''), k[name])
    return out


TASKS += _lab_fixed()

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2
