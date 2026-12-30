"""Particle and fibre making in the material world: the instruments that turn a solution, a melt or a
powder into particles, beads, granules, extrudate or fibres.  A feed from the ledger goes in, the instrument's runtime runs the process on
it (its own clock, pumps, heaters and ledgers), and what comes out goes back into the ledger with a particle-size distribution in the
powder book (world/powder.py, agent powder's API).

Coupling rule for every instrument here (keeps the default lab and its L1-L3 tasks as they were): the default lab loads each runtime with
an example batch of a "previous user" (default_world 'standard' / 'consumable' steps; the runtime holds it, the ledger does not).  The
bridge leaves that virtual load alone until the robot puts a world container into the instrument; from then on the runtime follows the
world (the lab operator first takes the previous user's items out - noted for the evaluator) and every volume the runtime moves is
moved in the ledger as well.

* ``cytiva_nanoassemblrignite`` NanoAssemblr Ignite (IgniteBridge): microfluidic nanoprecipitation.  Slots (operating instructions
  NIN1134 AA, 'p.N'): ``cartridge`` - a single-use NxGen cartridge (NIN0061; p.90 loaded into the rotating block, label up; p.30-31 a
  used cartridge is unacceptable; p.104 disposed of after the run), ``syringe_C`` / ``syringe_R`` - the aqueous (C) and organic (R)
  syringes in the rotating block (p.94-96; BD Luer-Lok 3-30 mL, p.112; the C and R channels take syringes up to 10 mL, the runtime's
  Ignite syringe table p.38), ``sample_tube`` (right clip) and ``waste_tube`` (left clip) of the sample arm (p.96; 15 / 50 mL centrifuge
  tubes for the sample, 15 mL for the waste, p.113).  The lid must be open to load.  Loading order as the manual shows it:
  the cartridge goes in with the block in its default, rotated-down position (p.19; p.90 step 3 and
  its photos: slid in from the front), the block is then rotated up 'so that the underside of the cartridge is visible' (p.91 step 4,
  p.94 step 3) and the syringes go in with the block up (p.94-96); at the end the syringes come out with the block up and the
  cartridge after the block is back in the default position (p.104 steps 3-5).  The runtime
  pushes the syringes (its own pushers, total flow, flow-rate ratio C:R, start / end waste); the bridge moves the same volumes of the
  syringes' real liquids through the cartridge into the tubes.  Organic solvents of low polarity are refused (cartridge material COP,
  p.115: acetone, DMSO, DMF, ethanol, isopropanol, methanol are listed; "take caution with oils and solvents of low polarity").
  Particle size (the runtime has none: particle_size_mapping_available false): PLGA nanoparticles from the cited table NP_TABLE below.

Nanoparticle model (``plga_z_average``): z-average and PDI of empty PLGA nanoparticles made by nanoprecipitation of PLGA in acetonitrile
(10 mg/mL) into aqueous buffer on a NanoAssemblr (staggered-herringbone micromixer), for PLGA 50:50 / 75:25 / 85:15 at flow-rate ratios
(aqueous : organic) 1:1, 3:1, 5:1 and total flow rates 5, 10, 15 mL/min: Roces, Christensen, Perrie, "Translating the fabrication of
protein-loaded PLGA nanoparticles from bench to scale-independent production using microfluidics", Drug Deliv. Transl. Res. 10 (2020)
582-593, doi:10.1007/s13346-019-00699-y (CC BY), Fig. 1a-c (bars = z-average by DLS, Malvern Nano ZS; dots = PDI), digitised by us
(pixel heights against the axis ticks, +-3 nm; PDI +-0.02).  Section 2.3: 7.5 and 12.5 mg/mL "did not differ significantly" from 10 mg/mL.
Between the grid points: linear in ln(FRR) and in TFR; outside FRR 1-5 and TFR 5-15 mL/min (the Ignite allows FRR up to 10:1 and TFR up
to 20 mL/min, manual p.59-60) the nearest edge value is used and the evaluator note says "clamped" (no cited data beyond).  The NxGen
cartridge is taken to reproduce the Benchtop micromixer at the same TFR / FRR (assumption: Cytiva's scale-independent claim; the cited
study is on the Benchtop).  Polymer concentrations outside 7.5-12.5 mg/mL use the 10 mg/mL values (noted: no cited dependence).  The
aqueous phase of the study is 10 mM Tris pH 7.4; water stands in (stated: the buffer salt is not in the size model).
PSD: a log-normal mass distribution whose Rayleigh-Gans-Debye intensity-weighted harmonic mean at 173 deg, 633 nm in water (the Nano
ZS geometry of the study) equals the cited z-average, with ln(sigma_g)^2 = ln(1 + PDI) (cumulant PDI of a log-normal; Koppel 1972).
"""
import math
import os

from . import layout as L
from . import powder as W
from . import substances as S
from . import written as NW
from .bridges import BRIDGES, Bridge
from .ledger import Container
from .world import WorldError

FORM_DRAWER = 'form_drawer'
L.register_place(FORM_DRAWER, 'prep', ['X%d' % k for k in range(1, 17)],
                 'consumables drawer of the formulation bench: BD Luer-Lok syringes (3 / 10 mL), Cytiva NxGen cartridges (NIN0061)')

SYRINGE_3 = 'labware.bd_luer_lok_syringe_3ml_309657'
SYRINGE_10 = 'labware.bd_luer_lok_syringe_10ml_302995'
NXGEN = 'labware.cytiva_nxgen_cartridge_nin0061'
DRAWER_STOCK = {   # what the drawer holds at the start of the day, by kind (prefix, catalog type, positions)
    'syringe_3ml': ('syringe_3ml', SYRINGE_3, ['X1', 'X2', 'X3', 'X4']),
    'syringe_10ml': ('syringe_10ml', SYRINGE_10, ['X5', 'X6', 'X7', 'X8']),
    'nxgen': ('nxgen_cartridge', NXGEN, ['X9', 'X10', 'X11', 'X12']),
}


def stock_drawer(world, *what):
    """Put the drawer's clean, empty consumables of kinds ``what`` (DRAWER_STOCK) into the ledger (<prefix>_1 ...)."""
    if FORM_DRAWER not in world.places:
        return
    for kind in what:
        prefix, tid, positions = DRAWER_STOCK[kind]
        if tid not in world.catalog():
            continue
        for k, pos in enumerate(positions, 1):
            cid = '%s_%d' % (prefix, k)
            if cid in world.containers or world.occupant({'place': FORM_DRAWER, 'position': pos}) is not None:
                continue
            world.new_container(cid, tid, {'place': FORM_DRAWER, 'position': pos},
                                label='new, empty %s' % (world.catalog()[tid].get('name_en') or tid))


def part(world, cid, iid, slot, name, capacity_m3, label, graspable=False):
    """A part of an instrument as a ledger container (a cartridge flow path, a collection vessel, a process cup); not in the labware catalog.
    A fixed part cannot be picked up; ``graspable`` (asset-2 11-07): a part the operator takes off the instrument and puts back (the
    Mini-Glatt product container, the S-300 product collection vessel) - the bridge's check_remove / check_place say when."""
    c = world.containers.get(cid)
    if c is not None:
        return c
    c = Container(cid, 'instrument_part.%s' % cid, capacity_m3=capacity_m3, empty_mass_kg=0.0, closure=None,
                  location={'instrument': iid, 'slot': slot}, label=label, temperature_K=world.ambient_K, family='instrument_part',
                  info={'graspable': bool(graspable), 'name': name, 'brim_capacity_m3': capacity_m3, 'interior': {}, 'part_of': iid})
    c.clock = world.backend.now
    world.containers[cid] = c
    return c


def liquid_m3(parts):
    return sum(m / (S.density(sid) or 1000.0) for sid, m in parts.items())


def take_share(c, f):
    """Take the share f (0-1) of everything in c (liquid and solid alike: a well-mixed flowing stream); {sid: kg}.  Solids leave with
    their PSD through powder.take (book kept)."""
    f = min(1.0, max(0.0, f))
    if f <= 0 or not c.masses:
        return {}, {}
    _, solid, _ = c.phases()
    out, psds = {}, {}
    for sid, m in list(c.masses.items()):
        if sid in solid and solid[sid] > W.TINY_KG:
            kg, p = W.take(c, sid, solid[sid] * f)
            if kg > 0:
                out[sid] = out.get(sid, 0.0) + kg
                psds[sid] = p
            rest = (m - solid[sid]) * f            # its dissolved part, if any
        else:
            rest = m * f
        rest = min(rest, c.masses.get(sid, 0.0))
        if rest > 0:
            c.add(sid, -rest)
            out[sid] = out.get(sid, 0.0) + rest
    return out, psds


def put_with_psds(c, parcel, psds, override=None):
    """Put a parcel into c: solids with a PSD (psds or override {sid: psd}) through powder.add, the rest straight into the ledger."""
    override = override or {}
    for sid, kg in parcel.items():
        if kg <= 0:
            continue
        p = override.get(sid) or psds.get(sid)
        if p is not None:
            W.add(c, sid, kg, p)
        else:
            c.add(sid, kg)


# ======================================================================== PLGA nanoparticles (Roces et al. 2020, Fig. 1)
NP_SOURCE = ('Roces, Christensen, Perrie, Drug Deliv. Transl. Res. 10 (2020) 582-593, doi:10.1007/s13346-019-00699-y (CC BY), Fig. 1a-c: '
             'z-average (bars) and PDI (dots) of empty PLGA nanoparticles, NanoAssemblr Benchtop, PLGA 10 mg/mL in acetonitrile, Tris 10 mM pH 7.4; '
             'digitised (+-3 nm, PDI +-0.02)')
NP_FRR = (1.0, 3.0, 5.0)
NP_TFR = (5.0, 10.0, 15.0)                      # mL/min
NP_TABLE = {   # grade: {FRR: ([z nm at TFR 5, 10, 15], [PDI at TFR 5, 10, 15])}
    'plga_50_50': {1.0: ([151.0, 120.0, 125.4], [0.20, 0.12, 0.13]), 3.0: ([146.4, 116.2, 96.0], [0.18, 0.20, 0.20]),
                   5.0: ([136.9, 103.2, 95.0], [0.21, 0.20, 0.20])},
    'plga_75_25': {1.0: ([202.9, 205.0, 197.0], [0.21, 0.14, 0.15]), 3.0: ([155.0, 141.0, 131.3], [0.17, 0.10, 0.08]),
                   5.0: ([133.0, 124.4, 133.0], [0.15, 0.11, 0.12])},
    'plga_85_15': {1.0: ([315.3, 328.0, 344.3], [0.23, 0.12, 0.13]), 3.0: ([215.0, 214.0, 209.7], [0.14, 0.13, 0.09]),
                   5.0: ([192.6, 187.8, 197.4], [0.13, 0.14, 0.10])},
}
NP_CONC_RANGE = (7.5, 12.5)                     # mg/mL: no significant difference (section 2.3)
DLS_LAMBDA_M, DLS_ANGLE_DEG, N_WATER = 633e-9, 173.0, 1.33     # Malvern Zetasizer Nano ZS backscatter geometry (the study's instrument)


def _interp(xs, ys, x):
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for i in range(len(xs) - 1):
        if xs[i] <= x <= xs[i + 1]:
            t = (x - xs[i]) / (xs[i + 1] - xs[i])
            return ys[i] * (1 - t) + ys[i + 1] * t
    return ys[-1]


def plga_z_average(grade, frr, tfr_ml_min, conc_mg_ml=10.0):
    """(z-average m, PDI, notes) of PLGA nanoparticles of a grade at flow-rate ratio frr (aqueous:organic) and total flow tfr (mL/min)."""
    tab = NP_TABLE[grade]
    notes = []
    if not NP_FRR[0] <= frr <= NP_FRR[-1]:
        notes.append('FRR %.2f outside the cited 1-5: clamped' % frr)
    if not NP_TFR[0] <= tfr_ml_min <= NP_TFR[-1]:
        notes.append('TFR %.2f mL/min outside the cited 5-15: clamped' % tfr_ml_min)
    if not NP_CONC_RANGE[0] <= conc_mg_ml <= NP_CONC_RANGE[1]:
        notes.append('PLGA %.1f mg/mL outside the cited 7.5-12.5 mg/mL: the 10 mg/mL values (no cited dependence)' % conc_mg_ml)
    lx = [math.log(f) for f in NP_FRR]
    zf = [_interp(NP_TFR, tab[f][0], tfr_ml_min) for f in NP_FRR]
    pf = [_interp(NP_TFR, tab[f][1], tfr_ml_min) for f in NP_FRR]
    x = math.log(max(1e-6, frr))
    return _interp(lx, zf, x) * 1e-9, _interp(lx, pf, x), notes


def _rgd_z(p, q):
    """Intensity-weighted harmonic mean diameter (cumulant z-average) of PSD p: I ~ N d^6 P(q d / 2) (Rayleigh-Gans-Debye sphere)."""
    wn = W.weights(p, 'number')
    num = den = 0.0
    for w, d in zip(wn, W.MID_M):
        if w <= 0:
            continue
        x = q * d / 2.0
        P = (3.0 * (math.sin(x) - x * math.cos(x)) / x ** 3) ** 2 if x > 1e-4 else 1.0
        i = w * d ** 6 * P
        num += i
        den += i / d
    return num / den if den > 0 else 0.0


def nanoparticle_psd(z_m, pdi, origin=''):
    """Log-normal mass PSD whose RGD intensity-weighted z-average (173 deg, 633 nm, water) is z_m; ln(sigma_g)^2 = ln(1 + PDI)."""
    s = math.sqrt(math.log(1.0 + max(1e-4, pdi)))
    sg = math.exp(s)
    q = 4.0 * math.pi * N_WATER * math.sin(math.radians(DLS_ANGLE_DEG) / 2.0) / DLS_LAMBDA_M
    lo, hi = math.log(z_m * 0.2), math.log(z_m * 2.0)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if _rgd_z(W.lognormal(math.exp(mid), sg), q) < z_m:
            lo = mid
        else:
            hi = mid
    return W.lognormal(math.exp(0.5 * (lo + hi)), sg, psi=1.0, origin=origin or 'nanoprecipitated (NanoAssemblr)')


# ======================================================================== Cytiva NanoAssemblr Ignite
IGNITE = 'cytiva_nanoassemblrignite'
LOW_POLARITY_LOGP = 2.0      # stated: a liquid with log Kow >= 2 counts as 'low polarity' (toluene 2.7, hexane 3.9, cyclohexane 3.4 ...); the
                             # COP list of p.115 holds acetone, DMSO, DMF, ethanol, IPA, methanol (log Kow <= 0.05); THF (0.46) and ethyl
                             # acetate (0.73) are not listed and not refused (the manual leaves them to user validation)
# CHEMLAB_IGNITE_TUBES_PERSON=1, 0 = before: the sample and waste tubes are clipped into and taken
# out of the sample arm by a person (world/bridges_ignite_tubes.py: `chemlab robot person-tubes-out / person-tubes-in`).  While the tubes
# are out, the positions sample_tube / waste_tube are the hand-over places beside the instrument: the lid does not matter there, no run starts.
IGNITE_TUBES_PERSON = os.environ.get('CHEMLAB_IGNITE_TUBES_PERSON', '1') == '1'
IGNITE_TUBE_SLOTS = ('sample_tube', 'waste_tube')
IGNITE_TUBES_OUT_AT = 'at the hand-over places on the bench beside the instrument (outside it)'
CR_MAX_ML = 10.0             # C / R channels: syringes up to 10 mL (runtime Ignite syringe table, manual p.38)


class IgniteBridge(Bridge):
    CH = {'syringe_C': 1, 'syringe_R': 2}
    slots = {
        'cartridge': {'fits': ('microfluidic_cartridge',),
                      'about': 'rotating block, cartridge position: a new single-use NxGen cartridge, label up (manual p.90); it goes in '
                               'and comes out with the lid open (`lid.set`) and the block in its default, rotated-down position '
                               '(`block.set`; p.90, p.104); a used cartridge shows as unacceptable (p.30-31)'},
        'syringe_C': {'fits': ('ignite_channel',), 'port': 'luer',         # twisted onto the cartridge's Luer inlet
                      'about': 'rotating block, C channel: the aqueous-phase syringe (BD Luer-Lok 3-10 mL; p.94-96, p.112), twisted onto '
                               'the cartridge with the block rotated up (p.94); flow-rate ratio = C : R (p.59)'},
        'syringe_R': {'fits': ('ignite_channel',), 'port': 'luer',
                      'about': 'rotating block, R channel: the solvent-phase syringe (polypropylene, not polycarbonate, p.113); the '
                               'cartridge is COP: no oils or low-polarity solvents (p.115)'},
        'sample_tube': {'fits': ('tube',),
                        'about': 'sample arm, right clip: an open 15 or 50 mL centrifuge tube for the formulation (p.96, p.113)'},
        'waste_tube': {'fits': ('tube',),
                       'about': 'sample arm, left clip: an open 15 mL centrifuge tube for the start / end waste (p.96, p.113)'},
    }
    PASSIVE_SLOTS = tuple(slots) + ('flowpath', 'drip')

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.world_mode = False
        self._last = None
        self._cond = None           # last flow conditions: {'frr', 'tfr_ml_min'}
        self.runs = []              # evaluator record per acquisition.start
        self.tubes = 'in'           # the sample arm's tubes 'in' the clips / 'out' (taken out by a person)
        stock_drawer(world, 'syringe_3ml', 'syringe_10ml', 'nxgen')

    # ---------------------------------------------------------------- runtime
    @property
    def rt(self):
        return self.host

    def look_extra(self):
        """What the operator sees (no truth): lid / block, the cartridge's state, where the consumables are."""
        rt = self.rt
        out = ['lid %s, rotating block %s; NxGen cartridges and BD syringes: form_drawer (X1-X12); 15 / 50 mL centrifuge tubes: '
               'glassware cabinet (storage)' % ('open' if rt.lid else 'closed', 'up (syringe loading position)' if rt.block else 'down (default position: cartridge in / out, run)')]
        if any(c.info.get('used_in_run') for c in self.holding('cartridge')):
            out.append('the cartridge in the block has been used in a run (single use)')
        if IGNITE_TUBES_PERSON and self.tubes == 'out':
            out.append('sample arm: the tubes are out - the positions sample_tube / waste_tube are %s' % IGNITE_TUBES_OUT_AT)
        return out

    def _occ(self, slot):
        h = self.holding(slot)
        return h[0] if h else None

    def tubes_out(self, slot):
        """True for a tube position while a person has the tubes out of the sample arm."""
        return bool(IGNITE_TUBES_PERSON and slot in IGNITE_TUBE_SLOTS and self.tubes == 'out')

    def person_tubes(self, state):
        """A person's step (world/bridges_ignite_tubes.py): the tubes at the two positions leave / enter the clips."""
        rt = self.rt
        if state == 'out':
            if rt.tubes:
                self.ev_invoke('tubes.collect', {'recipient_id': 'person'})
            self.tubes = 'out'
            self._resync()
            return ''
        self.tubes = 'in'
        msg = self._sync_tubes() if (self._occ('sample_tube') or self._occ('waste_tube')) else ''
        self._resync()
        return msg

    def before_invoke(self, cap, args):
        if cap == 'acquisition.start' and IGNITE_TUBES_PERSON and self.tubes == 'out' and self.rt.phase != 'running':
            raise WorldError('TUBES_OUT', 'the tubes of %s are out of the sample arm (%s): no run starts.' % (self.iid, IGNITE_TUBES_OUT_AT),
                             'a person clips them in: `chemlab robot person-tubes-in %s:sample_arm`.' % self.iid)

    def _need_open(self, block=None):
        """block: 'up' (syringes in / out, manual p.94, p.104 steps 3-4), 'down' (cartridge in / out: p.90 step 3 with its photos,
        p.104 step 5; the block is rotated up only afterwards, p.91 step 4) or None (tubes: any position)."""
        rt = self.rt
        if rt.phase == 'running':
            raise WorldError('BUSY', '%s is running a procedure.' % self.iid, 'wait for it to end (`chemlab run %s wait`).' % self.iid)
        if not rt.lid:
            raise WorldError('LID_CLOSED', 'the lid of %s is closed.' % self.iid,
                             'open it first: `chemlab call %s lid.set --opened true` (manual p.90).' % self.iid)
        if block == 'up' and not rt.block:
            raise WorldError('BLOCK_DOWN', 'the rotating block of %s is down: the syringes go in and come out with the block rotated up '
                             '(manual p.94, p.104).' % self.iid, 'rotate it up: `chemlab call %s block.set --opened true`.' % self.iid)
        if block == 'down' and rt.block:
            raise WorldError('BLOCK_UP', 'the rotating block of %s is rotated up: the cartridge goes in and comes out with the block in '
                             'its default, rotated-down position (manual p.90, p.104).' % self.iid,
                             'rotate it down: `chemlab call %s block.set --opened false`.' % self.iid)

    def _snapshot(self):
        return {k: list(v) for k, v in self.rt.vols.items()}

    def _resync(self):
        self._last = self._snapshot()

    def _enter_world_mode(self, keep_slot):
        """The robot brings the first world container: the lab operator takes the previous user's (virtual) items out, the way the
        manual ends a run (p.104): syringes with the block up (the operator rotates it and puts it back where the robot left it),
        then the cartridge, and the tubes; all with the lid open (every place here needs the open lid)."""
        if self.world_mode:
            return []
        self.world_mode = True
        rt, done = self.rt, []
        if rt.lid:
            was_up = rt.block
            if any(s is not None for s in rt.syringes):
                if not rt.block:
                    self.ev_invoke('block.set', {'opened': True})
                for ch in (0, 1, 2):
                    if rt.syringes[ch] is not None:
                        r = self.ev_invoke('syringe.unload', {'channel': ch})
                        done.append(('syringe_%d' % ch, r.get('status')))
            if rt.cartridge is not None and keep_slot != 'cartridge':
                r = self.ev_invoke('cartridge.remove', {})
                done.append(('cartridge', r.get('status')))
            if rt.block != was_up:
                self.ev_invoke('block.set', {'opened': was_up})
        if rt.tubes and rt.lid:
            r = self.ev_invoke('tubes.collect', {'recipient_id': 'previous_user'})
            done.append(('tubes', r.get('status')))
        self.note(world_mode=True, operator_removed=done)
        self._resync()
        return done

    # ---------------------------------------------------------------- the questions
    def check_place(self, c, slot):
        super().check_place(c, slot)
        if not self.tubes_out(slot):
            self._need_open(block='down' if slot == 'cartridge' else 'up' if slot in self.CH else None)
        if slot == 'cartridge':
            if c.info.get('used_in_run'):
                raise WorldError('USED_CARTRIDGE', '%s has been used: NxGen cartridges are single use (manual p.30-31, p.104).' % c.id,
                                 'take a new cartridge from the %s.' % FORM_DRAWER)
        elif slot in self.CH:
            ml = (c.capacity_m3 or 0.0) * 1e6
            if ml > CR_MAX_ML + 1e-6:
                raise WorldError('SYRINGE_SIZE', 'the C and R channels of %s take syringes up to 10 mL (Ignite syringe table, manual p.38); '
                                 '%s holds %g mL.' % (self.iid, c.id, ml), 'use a 3, 5 or 10 mL BD Luer-Lok syringe.')
            liquid, solid, _ = c.phases()
            if solid:
                raise WorldError('UNDISSOLVED_SOLID', '%s holds undissolved solid: it would block the microfluidic channels.' % c.id,
                                 'fill the syringe with a clear solution.')
            main = max(liquid, key=lambda k: liquid[k] / (S.density(k) or 1000.0)) if liquid else None
            lp = S.logp(main) if main else None
            if lp is not None and lp >= LOW_POLARITY_LOGP:
                raise WorldError('INCOMPATIBLE_SOLVENT', 'the cartridges are cyclo olefin polymer: low-polarity solvents such as %s are not '
                                 'on the compatibility list (manual p.115: acetone, DMSO, DMF, ethanol, isopropanol, methanol ...).' % NW.said(main, 'this one'),
                                 'dissolve the solute in a listed solvent.')
        elif slot in ('sample_tube', 'waste_tube'):
            if c.closure and c.cap == 'on':
                raise WorldError('CAPPED', '%s is capped: the outlet drips into an open tube.' % c.id, '`chemlab robot uncap %s` first.' % c.id)
            ml = (c.capacity_m3 or 0.0) * 1e6
            ok = (14.0, 16.0) if slot == 'waste_tube' else (14.0, 51.0)
            if not ok[0] <= ml <= ok[1] or c.family != 'tube':
                raise WorldError('DOES_NOT_FIT', '%s takes %s centrifuge tubes (manual p.113); %s is %g mL.' % (
                    slot.replace('_', ' '), '15 mL' if slot == 'waste_tube' else '15 or 50 mL', c.id, ml),
                    'use a %s Falcon tube.' % ('15 mL' if slot == 'waste_tube' else '15 or 50 mL'))

    def check_remove(self, c, slot):
        if self.tubes_out(slot):
            return
        self._need_open(block='down' if slot == 'cartridge' else 'up' if slot in self.CH else None)

    def check_reach(self, c, slot, verb):
        if self.tubes_out(slot):
            return
        raise WorldError('NO_ACCESS', '%s is mounted in %s.' % (c.id, self.iid), 'take it out first (lid open; block up for the syringes, down for the cartridge).')

    def check_fill(self, c, slot):
        if self.tubes_out(slot):
            return
        raise WorldError('NO_ACCESS', '%s is mounted in %s.' % (c.id, self.iid), 'fill it before you mount it.')

    def on_place(self, c, slot):
        msgs = []
        done = self._enter_world_mode(slot)
        if done:
            msgs.append('the lab operator first took out the previous user\'s %s' % ', '.join(sorted({d[0].split('_')[0] for d in done})))
        rt = self.rt
        if slot == 'cartridge':
            if rt.cartridge is not None:
                self.ev_invoke('cartridge.remove', {})
            r = self.ev_invoke('cartridge.install', {'dilution': False, 'cartridge_id': c.id, 'accept_host_attachment': True})
            self.note(container=c.id, cartridge_installed=r.get('status'), error=(r.get('error') or {}).get('code'))
            msgs.append('cartridge %s in the rotating block' % c.id if r.get('status') == 'succeeded' else
                        'the instrument did not accept %s (%s)' % (c.id, (r.get('error') or {}).get('code')))
        elif slot in self.CH:
            msgs.append(self._load_syringe(c, self.CH[slot]))
        elif self.tubes_out(slot):
            msgs.append('%s stands at the hand-over place %s beside the instrument: a person clips it into the sample arm '
                        '(`chemlab robot person-tubes-in %s:sample_arm`)' % (c.id, slot, self.iid))
        else:
            msgs.append(self._sync_tubes())
        self._resync()
        return '; '.join(m for m in msgs if m)

    def on_remove(self, c, slot):
        rt = self.rt
        if slot == 'cartridge':
            if rt.used and rt.cartridge is not None and rt.cartridge.get('cartridge_id') == c.id:
                c.info['used_in_run'] = True
                if 'used' not in c.label:
                    c.label = (c.label + '; ' if c.label else '') + 'USED (single use)'
            if rt.cartridge is not None:
                self.ev_invoke('cartridge.remove', {})
        elif slot in self.CH:
            ch = self.CH[slot]
            if rt.syringes[ch] is not None:
                self.ev_invoke('syringe.unload', {'channel': ch})
        elif not self.tubes_out(slot):
            self._sync_tubes(removing=c)
        self._resync()
        return None

    def environment(self, c, slot):
        rt = self.rt
        if slot in self.CH and rt.heater_installed and rt.heating:
            return {'target_K': rt.temperature[0 if slot == 'syringe_C' else 1], 'tau_s': 60.0}
        return {'target_K': self.world.ambient_K}

    def active(self):
        return self.rt.phase == 'running'

    # ---------------------------------------------------------------- loading
    def _load_syringe(self, c, ch):
        import sys
        SYRINGE_ID_M = sys.modules[type(self.rt).__module__].SYRINGE_ID_M
        rt = self.rt
        if rt.syringes[ch] is not None:
            self.ev_invoke('syringe.unload', {'channel': ch})
        try:
            self.host_call('world_rebind_channel', channel=ch)
        except Exception as exc:                                            # noqa: BLE001
            self.note(container=c.id, rebind_refused=str(exc))
        liquid, _, _ = c.phases()
        vol = liquid_m3(liquid)
        if vol <= 1e-12:
            self.note(container=c.id, channel=ch, loaded=None, why='empty syringe')
            return 'syringe %s is empty' % c.id
        ml = int(round((c.capacity_m3 or 0.0) * 1e6))
        cap_m3 = ml * 1e-6
        # the instrument's own syringe table gives the pusher's bore for the size (runtime SYRINGE_ID_M); the BD bore differs by a few %
        # (NE-1000 table) - stated: the Ignite's brand table is taken to match the syringe, so the volume pushed is the volume set
        idm = SYRINGE_ID_M.get(ml) or 2.0 * math.sqrt(cap_m3 / math.pi / 0.06)
        mass = sum(liquid.values())
        solvents = {k: v for k, v in liquid.items() if (S.table().get(k) or {}).get('phase') == 'liquid'}
        solute = mass - sum(solvents.values())
        args = {'channel': ch, 'source_tag': '%s@%d' % (c.id, len(self.notes)), 'volume_m3': min(vol, cap_m3), 'capacity_m3': cap_m3,
                'inner_diameter_m': idm, 'density_kg_m3': min(3000.0, max(100.0, mass / vol)), 'solute_kg_m3': max(0.0, solute / vol),
                'accept_host_compatibility': True}
        r = self.ev_invoke('syringe.load', args)
        self.note(container=c.id, channel=ch, syringe_load=args, status=r.get('status'), error=(r.get('error') or {}).get('code'),
                  composition_kg=dict(liquid))
        if r.get('status') != 'succeeded':
            return 'the instrument did not take syringe %s (%s)' % (c.id, (r.get('error') or {}).get('code'))
        return 'syringe %s in the %s channel (%.2f mL)' % (c.id, 'C' if ch == 1 else 'R', vol * 1e6)

    def _sync_tubes(self, removing=None):
        rt = self.rt
        s, w = self._occ('sample_tube'), self._occ('waste_tube')
        if removing is not None:
            s = None if s is removing else s
            w = None if w is removing else w
        if rt.tubes and not (s and w):
            if rt.lid and rt.phase != 'running':
                self.ev_invoke('tubes.collect', {'recipient_id': removing.id if removing else 'tubes'})
            return ''
        if s and w and not rt.tubes:
            cap = 50e-6 if (s.capacity_m3 or 0.0) > 20e-6 else 15e-6
            r = self.ev_invoke('tubes.install', {'sample_capacity_m3': cap, 'accept_host_attachment': True})
            self.note(sample_tube=s.id, waste_tube=w.id, tubes_installed=r.get('status'))
            return 'sample tube %s and waste tube %s in the sample arm' % (s.id, w.id)
        return 'tube in the sample arm (the instrument needs both: sample right, waste left)'

    # ---------------------------------------------------------------- the run (volumes mirrored from the runtime)
    def after_invoke(self, cap, args, response):
        self._watch_runs()

    def _watch_runs(self):
        """A new formulation run (direct call, class verb or the touch screen's START): its record for the evaluator."""
        rt = self.rt
        if rt.phase == 'running' and rt.task == 'acquisition.start' and rt.operation_id and \
                not any(r['operation_id'] == rt.operation_id for r in self.runs):
            self.runs.append({'operation_id': rt.operation_id, 't': self.world.backend.now(), 'method': dict(rt.method or {}),
                              'scale': list(rt.scale), 'cartridge': (rt.cartridge or {}).get('cartridge_id'),
                              'syringes': {s: (self._occ(s).id if self._occ(s) else None) for s in self.CH},
                              'sample_tube': (self._occ('sample_tube').id if self._occ('sample_tube') else None),
                              'waste_tube': (self._occ('waste_tube').id if self._occ('waste_tube') else None), 'conditions': None})

    def _flowpath(self):
        cart = self._occ('cartridge')
        return cart if cart is not None else part(self.world, 'ignite_flowpath', self.iid, 'flowpath', 'flow path of the NanoAssemblr Ignite',
                                                  1e-6, 'liquid held in the instrument flow path')

    def post_step(self, dt):
        if not self.world_mode:
            return
        self._watch_runs()
        now = self._snapshot()
        last = self._last or now
        self._last = now
        fed = [max(0.0, last['syringe'][i] - now['syringe'][i]) for i in range(3)]
        d_s = sum(max(0.0, a - b) for a, b in zip(now['sample'], last['sample']))
        d_w = sum(max(0.0, a - b) for a, b in zip(now['waste'], last['waste']))
        if not any(fed) and d_s <= 0 and d_w <= 0:
            return
        path = self._flowpath()
        moved_in = 0.0
        for slot, ch in self.CH.items():
            syr = self._occ(slot)
            if syr is None or fed[ch] <= 0:
                continue
            parcel = syr.take_liquid(fed[ch])
            path.put(parcel)
            moved_in += fed[ch]
        if fed[1] > 0 and fed[2] > 0:
            self._cond = {'frr': fed[1] / fed[2], 'tfr_ml_min': (fed[1] + fed[2]) / dt * 6e7, 'conc_mg_ml': self._r_conc()}
            if self.runs and self.runs[-1].get('conditions') is None:
                self.runs[-1]['conditions'] = dict(self._cond)
        held = sum(last['mixer']) + sum(last['dilution']) + sum(fed)
        out = d_s + d_w
        if out <= 0 or held <= 0:
            return
        parcel, psds = take_share(path, out / held)
        sample, waste = self._occ('sample_tube'), self._occ('waste_tube')
        share_s = d_s / out
        over = self._np_psds(parcel)
        for tube, share in ((sample, share_s), (waste, 1.0 - share_s)):
            if share <= 0:
                continue
            part_ = {k: v * share for k, v in parcel.items()}
            dest = tube if tube is not None else part(self.world, 'ignite_drip', self.iid, 'drip', 'drip tray of the NanoAssemblr Ignite',
                                                      1e-4, 'liquid that ran out with no tube in the clip')
            put_with_psds(dest, part_, psds, over)

    def _r_conc(self):
        syr = self._occ('syringe_R')
        if syr is None:
            return None
        liquid, _, _ = syr.phases()
        v = liquid_m3({k: m for k, m in liquid.items() if (S.table().get(k) or {}).get('phase') == 'liquid'})
        plga = sum(m for k, m in liquid.items() if k in NP_TABLE)
        return plga / v if v > 0 else None                                  # kg/m3 = mg/mL

    def _np_psds(self, parcel):
        """{PLGA grade: PSD} for the PLGA in a parcel leaving the mixer under the current flow conditions."""
        out = {}
        if not self._cond:
            return out
        for sid in parcel:
            if sid in NP_TABLE:
                z, pdi, notes = plga_z_average(sid, self._cond['frr'], self._cond['tfr_ml_min'], self._cond.get('conc_mg_ml') or 10.0)
                key = (sid, round(z * 1e9, 1), round(pdi, 3))
                if getattr(self, '_np_last', None) != key:
                    self._np_last = key
                    self.note(nanoparticles=sid, z_average_m=z, pdi=pdi, conditions=dict(self._cond), notes=notes, source=NP_SOURCE)
                    if self.runs:
                        self.runs[-1].setdefault('nanoparticles', []).append({'sid': sid, 'z_average_m': z, 'pdi': pdi, 'notes': notes})
                out[sid] = nanoparticle_psd(z, pdi, origin='nanoprecipitated in %s: FRR %.2f, TFR %.1f mL/min' % (
                    self.iid, self._cond['frr'], self._cond['tfr_ml_min']))
        return out


# ======================================================================== BUCHI Mini Spray Dryer S-300
SPRAY = 'buchi_minispray'
SPRAY_ORGANIC_MAX = 0.20         # open mode: up to 20 % organic solvent (operation manual 11594255 p.13, spray drying modes)
STICKY_ABOVE_TG_K = 20.0         # sticky-point temperature of an amorphous powder about 20 K above its Tg (Bhandari, Datta, Howes, Drying Technol.
                                 # 15 (1997) 671; Roos & Karel, Food Technol. 45 (1991) 66) - used for the glass formers of the runtime library
COHORT_SIGMA_G = 1.20            # stated: each of the runtime's three droplet cohorts (0.65 / 1 / 1.6 x the mean) stands for a band of sizes; with
                                 # sigma_g 1.2 per cohort the product's geometric spread is about 1.5, the order of two-fluid-nozzle sprays
LIBRARY_ALIAS = {'mannitol': 'd_mannitol',          # world species -> drying-library record (Tg, Tm, glass former; doi:10.1016/j.ejps.2013.03.016 rows)
                 'lactose_monohydrate': 'd_lactose'}  # lactose dried from solution is amorphous (glass former, Tg 105 C in the record)


class MinisprayBridge(Bridge):
    """BUCHI Mini Spray Dryer S-300 (open mode).  ``feed``: the open vessel with the aqueous feed next to the instrument, the feed tube
    dipped in (manual p.55-57: immerse the tube, start the pump; p.69 'hose not dipped into sample vessel'); ``collection_vessel``: the glass
    product collection vessel under the cyclone (part of the glass assembly; manual p.57: wait until the glassware is at ambient temperature,
    stop the aspirator, remove the product).  The runtime dries its droplet cohorts (energy balance, d^2-law drying, wall deposits,
    cyclone grade efficiency, filter); the bridge gives it the feed's true solid content (host world_load_feed, 1.2.1) and moves what it
    books - feed pumped, water evaporated, product, wall deposits and wet drips, filter cake, exhaust - in the ledger.  The product's PSD
    comes from the runtime's cohorts at the cyclone (world_product_classes)."""
    slots = {
        'feed': {'fits': None, 'about': 'feed position: an open vessel with the aqueous feed solution, the feed tube dipped in (manual p.55-57); '
                                         'open mode takes up to 20 % organic solvent (p.13); the pump draws only liquid - a clear solution'},
        'collection_vessel': {'fits': ('instrument_part',), 'about': 'product collection vessel under the cyclone (part of the glass assembly): '
                                                                     'the powder is taken out once the glassware is cool, the aspirator '
                                                                     'stopped and the vessel lowered (manual p.57); the vessel itself comes off '
                                                                     'the cyclone then and goes back into this slot (manual p.40, 7.3)'},
    }
    PASSIVE_SLOTS = tuple(slots) + ('spray_cylinder', 'outlet_filter', 'in_flight')

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.world_mode = False
        self._last = None
        self._classes = {}
        self.feeds = []                 # evaluator record: what was loaded as feed
        self.vessel = part(world, 'minispray_collection_vessel', iid, 'collection_vessel', 'product collection vessel of the S-300',
                           0.5e-3, 'product collection vessel (glass) under the cyclone', graspable=True)
        self.cylinder = part(world, 'minispray_spray_cylinder', iid, 'spray_cylinder', 'spray cylinder of the S-300', 3e-3,
                             'spray cylinder wall (deposits, drips)')
        self.filter = part(world, 'minispray_outlet_filter', iid, 'outlet_filter', 'outlet filter of the S-300', 1e-4, 'outlet filter')
        self.chamber = part(world, 'minispray_in_flight', iid, 'in_flight', 'droplets in flight in the S-300', 1e-4, 'spray in flight')

    @property
    def rt(self):
        return self.host

    def look_extra(self):
        """What the operator sees (no truth): power, aspirator, heater, the two gas temperatures, the collection vessel."""
        rt = self.rt
        out = ['%s; aspirator %s, heater %s; inlet %s, outlet %s; collection vessel %s' % (
            'on' if rt.powered else 'off', 'running' if rt.airflow else 'off', 'on' if rt.heating else 'off',
            '%.0f C' % (rt.inlet - 273.15) if rt.powered else '-', '%.0f C' % (rt.outlet - 273.15) if rt.powered else '-',
            'lowered' if rt.lower >= 0.049 else 'in place under the cyclone')]
        if self.vessel.contents_kg() > 1e-7:
            out.append('there is powder in the collection vessel')
        return out

    def _occ(self, slot):
        h = [c for c in self.holding(slot) if not c.type_id.startswith('instrument_part.')]
        return h[0] if h else None

    # ---------------------------------------------------------------- the questions
    def check_place(self, c, slot):
        if c is self.vessel:                                                # asset-2: the vessel back under the cyclone (manual p.40, 7.3)
            if slot != 'collection_vessel':
                raise WorldError('NO_SLOT', '%s fits only under the cyclone of %s (collection_vessel).' % (c.id, self.iid))
            return self._vessel_ready('the collection vessel goes back under the cyclone')
        if slot != 'feed':
            raise WorldError('NO_SLOT', 'only %s goes under the cyclone of %s.' % (self.vessel.id, self.iid), 'put the feed at %s:feed.' % self.iid)
        if self.rt.phase == 'running':
            raise WorldError('BUSY', 'the pump of %s is running.' % self.iid, 'stop it first: `chemlab call %s acquisition.stop`.' % self.iid)
        if c.closure and c.cap == 'on':
            raise WorldError('CAPPED', '%s is capped: the feed tube dips into an open vessel.' % c.id, '`chemlab robot uncap %s` first.' % c.id)
        liquid, solid, _ = c.phases()
        if not liquid:
            raise WorldError('NO_LIQUID', '%s holds no liquid feed.' % c.id, 'dissolve the solid in water first.')
        organic = sum(m for k, m in liquid.items() if k != 'water' and (S.table().get(k) or {}).get('phase') == 'liquid')
        if organic > SPRAY_ORGANIC_MAX * sum(liquid.values()):
            raise WorldError('ORGANIC_SOLVENT', 'open mode takes feeds with up to 20 %% organic solvent (manual p.13); %s holds %s.' % (
                c.id, NW.said('%.0f %%' % (100.0 * organic / sum(liquid.values())), 'more')), 'organic feeds need the closed mode with the Inert Loop (not fitted).')
        if solid:
            raise WorldError('UNDISSOLVED_SOLID', '%s holds undissolved solid: it settles in the vessel and blocks the 0.7 mm nozzle '
                             '(manual p.69: nozzle blocked).' % c.id, 'filter the feed or dilute it until it is clear.')

    def check_remove(self, c, slot):
        if c is self.vessel:                                                # asset-2: the vessel off the cyclone (manual p.40: reverse of 7.3)
            return self._vessel_ready('the collection vessel comes off the cyclone')
        if self.rt.phase == 'running':
            raise WorldError('BUSY', 'the pump of %s is running.' % self.iid, 'stop it first: `chemlab call %s acquisition.stop`.' % self.iid)

    RUN_CAPS = ('drying.prepare', 'acquisition.start')

    def before_invoke(self, cap, args):
        """asset-2: the aspirator draws the drying gas through the cyclone into the collection vessel; with the vessel off the cyclone the
        cyclone's outlet is open (manual p.40, 7.3: the vessel is attached before a run)."""
        if cap not in self.RUN_CAPS or self.vessel.location.get('instrument') == self.iid:
            return
        raise WorldError('NO_COLLECTION_VESSEL', 'the product collection vessel is not under the cyclone of %s (it is %s): the cyclone outlet '
                         'is open.' % (self.iid, self.vessel.where()))

    def _vessel_ready(self, what='the product is taken out'):
        rt = self.rt
        ta = (rt.plant or {}).get('ambient_k', 298.15)
        if rt.airflow or rt.heating or rt.bins or rt.inlet > ta + 5 or rt.lower < 0.049:
            raise WorldError('NOT_READY', '%s only with the heater and aspirator off, the glassware cool and the '
                             'collection vessel lowered (manual p.57).' % what,
                             'drying.shutdown, wait until the inlet is near room temperature, airflow.stop, then '
                             '`chemlab call %s vessel.set_lower --lower_m 0.05`.' % self.iid)

    def check_reach(self, c, slot, verb):
        if slot == 'collection_vessel' and verb in ('scrape',):
            return self._vessel_ready()
        if slot == 'feed':
            if self.rt.phase == 'running':
                raise WorldError('BUSY', 'the pump of %s is running.' % self.iid, 'stop it first.')
            return None
        raise WorldError('NO_ACCESS', '%s: only the powder in the collection vessel can be taken out (with the spatula).' % self.iid)

    def check_fill(self, c, slot):
        if slot == 'feed' and self.rt.phase == 'running':
            raise WorldError('BUSY', 'the pump of %s is running.' % self.iid, 'stop it first.')
        if slot != 'feed':
            raise WorldError('NO_ACCESS', 'nothing is poured into the %s.' % slot.replace('_', ' '))

    def environment(self, c, slot):
        rt = self.rt
        if slot == 'collection_vessel' or c is self.chamber:
            return {'temperature_K': min(rt.outlet, 400.0) if rt.airflow else self.world.ambient_K, 'evaporation': 'bridge'}
        return {'target_K': self.world.ambient_K}

    def active(self):
        rt = self.rt
        return rt.phase == 'running' or bool(rt.bins)

    # ---------------------------------------------------------------- feed
    def _feed_args(self, c):
        liquid, _, _ = c.phases()
        rho_w = (self.rt.plant or {}).get('water_density_kg_m3', 997.0)
        solutes = {k: m for k, m in liquid.items() if (S.table().get(k) or {}).get('phase') != 'liquid'}
        tot = sum(liquid.values())
        solid_kg = sum(solutes.values())
        main = max(solutes, key=solutes.get) if solutes else None
        lib = self.rt.templates
        rid = LIBRARY_ALIAS.get(main, main) if main else None
        rec = (lib.get(rid) or {}).get('values') if rid else None
        if rec:
            sticky = rec['glass_transition_k'] + STICKY_ABOVE_TG_K if rec.get('glass_former') else rec['melting_k']
            why = 'library %s: %s' % (rid, 'Tg + 20 K (glass former)' if rec.get('glass_former') else 'melting point (crystallizes)')
        else:
            sticky = S.melting_point(main) if main and S.melting_point(main) else 450.0
            why = 'world melting point' if main and S.melting_point(main) else 'assumption 450 K (no thermal data)'
        rho_s = (S.density(main) if main else None) or 1500.0
        f = solid_kg / tot if tot > 0 else 0.0
        vol = tot / (1.0 / (f / rho_s + (1 - f) / rho_w)) if tot > 0 else 0.0
        return dict(sample_id='%s@%d' % (c.id, len(self.feeds) + 1), substance_id=rid or 'water', volume_m3=vol,
                    solid_mass_fraction=min(0.5, max(0.001, f)), solid_density_kg_m3=min(5000.0, max(200.0, rho_s)),
                    sticky_temperature_k=min(700.0, max(200.0, sticky)), note=why), solutes, f

    def _load_feed(self, c):
        args, solutes, f = self._feed_args(c)
        if not solutes or f < 0.001:
            args = dict(args, volume_m3=0, solid_mass_fraction=0.001)
        try:
            r = self.host_call('world_load_feed', **args)
        except Exception as exc:                                            # noqa: BLE001
            self.note(container=c.id, feed_refused=str(exc), args=args)
            return 'the instrument did not take the feed (%s)' % NW.why(exc)
        self.feeds.append({'t': self.world.backend.now(), 'container': c.id, 'args': args, 'solutes_kg': dict(solutes),
                           'liquid_kg': sum(c.phases()[0].values()), 'loaded': r})
        self.note(container=c.id, feed=args, solutes_kg=dict(solutes))
        if not solutes or f < 0.001:
            return 'feed tube in %s (no dissolved solid: nothing to dry)' % c.id
        return 'feed tube dipped into %s' % c.id

    def on_place(self, c, slot):
        if c is self.vessel:                    # asset-2: the vessel back under the cyclone (its contents stay booked in the ledger)
            return None
        msg = []
        if not self.world_mode:
            self.world_mode = True
            msg.append('the lab operator first took the previous user\'s feed away')
        msg.append(self._load_feed(c))
        self._resync()
        return '; '.join(msg)

    def on_fill(self, c, slot):
        if slot == 'feed' and self.world_mode:
            self._load_feed(c)
            self._resync()

    def on_remove(self, c, slot):
        if slot == 'feed' and self.world_mode:
            try:
                self.host_call('world_load_feed', sample_id='none@%d' % len(self.feeds), substance_id='water', volume_m3=0,
                               solid_mass_fraction=0.001, solid_density_kg_m3=1500.0, sticky_temperature_k=450.0, note='feed tube out')
            except Exception as exc:                                        # noqa: BLE001
                self.note(container=c.id, unload_refused=str(exc))
            self._resync()

    # ---------------------------------------------------------------- the run
    def _state(self):
        rt = self.rt
        return {'stock': dict(rt.stock), 'pools': {k: dict(v) for k, v in rt.pools.items()}, 'vapor': rt.vapor,
                'classes': {d: (s, w) for d, s, w in self.host.world_product_classes()}}

    def _resync(self):
        self._last = self._state()

    def post_step(self, dt):
        if not self.world_mode:
            return
        now = self._state()
        last = self._last or now
        self._last = now
        feed = self._occ('feed')
        m = lambda p: p['s'] + p['w']                                       # noqa: E731
        d_stock = m(last['stock']) - m(now['stock'])
        if d_stock > 0 and feed is not None:
            liquid, _, _ = feed.phases()
            tot = sum(liquid.values())
            if tot > 0:
                vol = sum(v / (S.density(k) or 1000.0) for k, v in liquid.items())
                self.chamber.put(feed.take_liquid(vol * min(1.0, d_stock / tot)))
        # what the runtime booked out of the spray: vapour, product, wall, drips, filter, exhaust
        d_vap = now['vapor'] - last['vapor']
        if d_vap > 0:
            self._vent_water(d_vap)
        for key, dest in (('product', self.vessel), ('wall', self.cylinder), ('wet_reject', self.cylinder), ('filter', self.filter),
                          ('exhaust', None)):
            ds = now['pools'][key]['s'] - last['pools'][key]['s']
            dw = now['pools'][key]['w'] - last['pools'][key]['w']
            if ds <= 0 and dw <= 0:
                continue
            parcel = self._take_solids(ds) if ds > 0 else {}
            if dw > 0:
                w_ = min(dw, self.chamber.mass('water'))
                if w_ > 0:
                    self.chamber.add('water', -w_)
                    parcel['water'] = parcel.get('water', 0.0) + w_
            if dest is None:                                                # fines through the filter: out with the exhaust air
                for sid, kg in parcel.items():
                    self.chamber.vented_kg[sid] = self.chamber.vented_kg.get(sid, 0.0) + kg
                continue
            if key == 'product':
                psd = self._product_psd(last['classes'], now['classes'])
                put_with_psds(dest, parcel, {}, {sid: psd for sid in parcel if sid != 'water' and psd is not None})
            else:
                dest.put(parcel)

    def _vent_water(self, kg):
        """Water evaporated in the drying gas (organic co-solvent, at most 20 %, leaves with it in proportion)."""
        liquid, _, _ = self.chamber.phases()
        vols = {k: v for k, v in liquid.items() if (S.table().get(k) or {}).get('phase') == 'liquid'}
        w = vols.get('water', 0.0)
        share = min(1.0, kg / w) if w > 0 else 1.0
        for sid, v in vols.items():
            x = min(v * share, self.chamber.mass(sid))
            if x > 0:
                self.chamber.add(sid, -x)
                self.chamber.vented_kg[sid] = self.chamber.vented_kg.get(sid, 0.0) + x

    def _take_solids(self, kg):
        """kg of the feed's non-volatile matter out of the spray, every solute in proportion (the runtime has one solid)."""
        sol = {k: v for k, v in self.chamber.masses.items() if (S.table().get(k) or {}).get('phase') != 'liquid'}
        tot = sum(sol.values())
        out = {}
        if tot <= 0:
            return out
        f = min(1.0, kg / tot)
        for sid, v in sol.items():
            x = min(v * f, self.chamber.mass(sid))
            if x > 0:
                self.chamber.add(sid, -x)
                out[sid] = x
        return out

    def _product_psd(self, before, after):
        parts = []
        for d, (s, _) in after.items():
            ds = s - (before.get(d) or (0.0, 0.0))[0]
            if ds > 0 and d > 0:
                parts.append((ds, W.lognormal(d, COHORT_SIGMA_G, psi=1.0, origin='spray-dried')))
        if not parts:
            return None
        p = W.mix(parts) if len(parts) > 1 else parts[0][1]
        p.pop('kg', None)
        p.pop('parts', None)
        p['psi'] = 1.0
        p['origin'] = 'spray-dried in %s' % self.iid
        return p


# ======================================================================== BUCHI Encapsulator B-390
ENCAP = 'buchi_encapsulatorb'
BOTTLE_M3 = 0.5e-3                # standard accessory pressure bottle 500 mL, 11058190 (operation manual version E Table 3-2 p.13; 5.7 p.25-26)
BATH_MIN_DEPTH_M = 0.02           # p.39 6.6.2: fill the beaker with 100 mM CaCl2 "so that at least 2 cm is filled"
BEAD_RSD = 0.05                   # p.16 4.1: "approximately 5 % relative standard deviation of bead size using pure alginate" (with the EDU)
ALG_ETA_1PCT = 0.008              # Pa s: low-viscosity sodium alginate, 1 % w/w in water at 25 C - Sigma-Aldrich A1112 'viscosity 4-12 cP (1 % in
                                  # H2O, 25 C)', midpoint (product specification; search-indexed 2026-10-28)
ALG_ETA_EXPONENT = 3.3            # eta_sp ~ c^3.3 above the coil-overlap concentration (Morris, Cutler, Ross-Murphy, Rees, Price, Carbohydr. Polym. 1
                                  # (1981) 5: random-coil polysaccharides); used to scale the 1 % value to the mixture's concentration
ALG_SIGMA_N_M = 0.072             # stated: surface tension of the dilute alginate solution taken as water's (72 mN/m at 25 C)
CA_PER_UNIT = 0.5                 # one Ca2+ per two uronate residues (egg-box gel); 0.5 / 0.19811 kg = 2.52 mol Ca per kg Na-alginate, the runtime's
                                  # plant ca_demand_mol_kg 2.5


def alginate_viscosity(c_mass_fraction, T_K=298.15):
    """Pa s of a low-viscosity sodium alginate solution of mass fraction c (module constants; water 0.89 mPa s at 25 C)."""
    eta_w = 0.00089
    if c_mass_fraction <= 0:
        return eta_w
    sp1 = ALG_ETA_1PCT / eta_w - 1.0
    return eta_w * (1.0 + sp1 * (c_mass_fraction / 0.01) ** ALG_ETA_EXPONENT)


class EncapsulatorBridge(Bridge):
    """BUCHI Encapsulator B-390 (vibrating single nozzle).  ``pressure_bottle``: the 500 mL pressure bottle of the instrument (part; the robot pours
    the polymer mixture into it with the pressure released and the pinch valve closed - manual 5.7.1 p.26, p.39 step 2); ``bath``: a beaker under
    the nozzle on the magnetic stirrer with the gelling solution, at least 2 cm deep (p.39 step 1).  The runtime drives the air pressure, the
    flow through the pinch valve and the nozzle, the bead chain (Rayleigh wavelength window, amplitude window), the electrostatic dispersion and
    the gelling (Ca uptake per bead packet); the bridge gives it the world's mixture and bath (host world_load_feed / world_set_bath, 1.1.4) and
    moves what it books: the liquid emitted from the bottle into the bath, the Ca bound by the beads as the exchange
    Na-alginate + 1/2 CaCl2 -> Ca-alginate + NaCl (JECFA structural units), and the bead size (the runtime's bead packets, 5 % RSD, manual p.16)."""
    slots = {
        'pressure_bottle': {'fits': ('instrument_part',),
                            'about': '500 mL pressure bottle (part of the instrument): pour the polymer mixture in with the air pressure '
                                     'released (air.set_pressure 0) and the pinch valve closed (manual 5.7.1 p.26, p.39); alginate % per '
                                     'nozzle: Table 6-2 p.38'},
        'bath': {'fits': None, 'about': 'beaker under the nozzle on the magnetic stirrer with the gelling solution (100 mM CaCl2), at least 2 cm '
                                        'deep, the grounding clip in the liquid (manual p.39)'},
    }
    PASSIVE_SLOTS = tuple(slots)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.world_mode = False
        self._last = None
        self.bottle = part(world, 'encapsulator_pressure_bottle', iid, 'pressure_bottle', 'pressure bottle 500 mL of the Encapsulator B-390',
                           BOTTLE_M3, 'pressure bottle of the encapsulator (BUCHI 500 mL)')
        self.bottle.info['pourable'] = True
        self.loads = []

    @property
    def rt(self):
        return self.host

    def look_extra(self):
        """What the operator sees (no truth): the bottle pressure, the valve, the bottle level, the bath."""
        rt = self.rt
        liquid, _, _ = self.bottle.phases()
        bath = self._bath()
        out = ['pressure bottle %.0f mbar, pinch valve %s; the bottle holds about %.0f mL; %s' % (
            rt.pressure / 100.0, 'open' if (rt.valve_angle > 1e-8 or rt.valve_target > 0) else 'closed', liquid_m3(liquid) * 1e6,
            ('bath beaker %s under the nozzle' % bath.id) if bath is not None else 'no bath beaker under the nozzle')]
        return out

    def _bath(self):
        h = self.holding('bath')
        return h[0] if h else None

    def _released(self, what):
        rt = self.rt
        if rt.flow > 1e-12 or rt.valve_angle > 1e-8 or rt.valve_target > 0:
            raise WorldError('VALVE_OPEN', 'the pinch valve of %s is open (liquid can flow).' % self.iid,
                             'close it: `chemlab call %s valve.set_opening --fraction 0`.' % self.iid)
        if what == 'bottle' and (rt.pressure > 1000.0 or rt.p_target > 0):
            raise WorldError('UNDER_PRESSURE', 'the pressure bottle of %s is under pressure (%.0f mbar).' % (self.iid, rt.pressure / 100.0),
                             'release it: `chemlab call %s air.set_pressure --gauge_pa 0` and wait a few seconds.' % self.iid)

    # ---------------------------------------------------------------- the questions
    def check_place(self, c, slot):
        if slot != 'bath':
            raise WorldError('NO_SLOT', 'the pressure bottle is part of %s: pour the mixture into %s.' % (self.iid, self.bottle.id))
        self._released('bath')
        if c.closure and c.cap == 'on':
            raise WorldError('CAPPED', '%s is capped.' % c.id, '`chemlab robot uncap %s` first.' % c.id)
        cap_m3 = c.capacity_m3 or 0.0
        if not 0.99e-4 <= cap_m3 <= 2e-3 or c.family not in ('open_vessel', 'beaker'):
            raise WorldError('DOES_NOT_FIT', 'the vessel under the nozzle is a beaker of 100 mL-2 L on the magnetic stirrer (the runtime\'s bath '
                             'capacity 0.1-2 L; manual p.39 "a large beaker"); %s is %s, %g mL.' % (c.id, c.info.get('name'), cap_m3 * 1e6),
                             'use a beaker of 100 mL or more.')
        self._depth_ok(c)

    def _depth_ok(self, c):
        liquid, _, _ = c.phases()
        v = liquid_m3(liquid)
        r = ((c.info.get('interior') or {}).get('radius_m')) or 0.035
        if v < math.pi * r * r * BATH_MIN_DEPTH_M:
            raise WorldError('BATH_TOO_SHALLOW', '%s holds %.0f mL: the gelling bath must be at least 2 cm deep (%.0f mL here; manual p.39).' % (
                c.id, v * 1e6, math.pi * r * r * BATH_MIN_DEPTH_M * 1e6), 'fill more gelling solution into the beaker first.')

    def check_remove(self, c, slot):
        self._released('bath')

    def check_fill(self, c, slot):
        if slot == 'pressure_bottle':
            self._released('bottle')
        elif slot == 'bath':
            self._released('bath')

    def check_reach(self, c, slot, verb):
        if slot == 'pressure_bottle':
            return self._released('bottle')
        return self._released('bath')

    def environment(self, c, slot):
        rt = self.rt
        if slot == 'bath':
            return {'target_K': self.world.ambient_K, 'stirred': True}         # the magnetic stirrer under the beaker (p.39 step 1)
        return {'target_K': self.world.ambient_K, 'evaporation': 'bridge'}    # the pressure bottle is closed by its cap assembly

    def active(self):
        rt = self.rt
        return rt.phase == 'running' or rt.flow > 1e-12 or rt.valve_angle > 1e-8 or rt.pressure > 100.0

    # ---------------------------------------------------------------- loading
    def _enter(self):
        if not self.world_mode:
            self.world_mode = True
            try:
                self.host_call('world_load_feed', volume_m3=0, polymer_kg_m3=15.0, density_kg_m3=1000.0, viscosity_pa_s=0.03,
                               surface_tension_n_m=0.07, note='previous user\'s mixture taken out')
                self.host_call('world_set_bath', volume_m3=None)
            except Exception as exc:                                        # noqa: BLE001
                self.note(world_mode_error=str(exc))
            self.note(world_mode=True)
            return 'the lab operator first emptied the previous user\'s bottle and bath'
        return ''

    def _load_bottle(self):
        c = self.bottle
        liquid, solid, _ = c.phases()
        vol = liquid_m3(liquid)
        if vol <= 1e-9:
            args = dict(volume_m3=0, polymer_kg_m3=15.0, density_kg_m3=1000.0, viscosity_pa_s=0.03, surface_tension_n_m=0.07)
        else:
            mass = sum(liquid.values())
            poly = liquid.get('sodium_alginate', 0.0)
            others = {k: m for k, m in liquid.items() if k not in ('water', 'sodium_alginate') and (S.table().get(k) or {}).get('phase') != 'liquid'}
            pay = max(others, key=others.get) if others else None
            T = c.temperature_K
            args = dict(volume_m3=min(4.5e-4, max(5e-6, vol)), polymer_kg_m3=min(40.0, max(1.0, poly / vol)), density_kg_m3=min(1300.0, max(800.0, mass / vol)),
                        viscosity_pa_s=min(0.4, max(0.0005, alginate_viscosity(poly / mass, T))), surface_tension_n_m=ALG_SIGMA_N_M,
                        payload_id=pay, payload_kg_m3=min(100.0, (others.get(pay, 0.0) / vol) if pay else 0.0),
                        payload_mw_kg_mol=S.molar_mass(pay) if pay else None, note='world mixture of %s' % c.id)
            if poly <= 0:
                args['polymer_kg_m3'] = 1.0             # no alginate: a liquid without polymer (the runtime's minimum; noted)
        try:
            r = self.host_call('world_load_feed', **args)
        except Exception as exc:                                            # noqa: BLE001
            self.note(bottle_refused=str(exc), args=args)
            return 'the instrument did not take the mixture (%s)' % NW.why(exc)
        self.loads.append({'t': self.world.backend.now(), 'args': args, 'composition_kg': dict(liquid), 'loaded': r})
        self.note(bottle_loaded=args, composition_kg=dict(liquid))
        return 'the pressure bottle holds %.0f mL' % (vol * 1e6)

    def _set_bath(self, c):
        if c is None:
            r = self.host_call('world_set_bath', volume_m3=None)
            self.note(bath=None)
            return ''
        liquid, _, _ = c.phases()
        v = liquid_m3(liquid)
        ca = liquid.get('calcium_chloride', 0.0) / S.molar_mass('calcium_chloride')
        cap = c.capacity_m3 or 6e-4
        args = dict(volume_m3=min(1e-3, max(5e-5, v)), capacity_m3=min(2e-3, max(1e-4, cap)), calcium_mol_m3=min(500.0, ca / v if v > 0 else 0.0),
                    grounded=True)
        if args['volume_m3'] >= args['capacity_m3']:
            args['volume_m3'] = args['capacity_m3'] * 0.99
        try:
            self.host_call('world_set_bath', **args)
        except Exception as exc:                                            # noqa: BLE001
            self.note(bath_refused=str(exc), args=args)
            return 'the instrument did not take the bath (%s)' % NW.why(exc)
        self.note(bath=c.id, bath_args=args)
        return 'bath %s under the nozzle (grounding clip in the liquid, stirrer on)' % c.id

    def on_place(self, c, slot):
        msg = [self._enter(), self._set_bath(c)]
        self._resync()
        return '; '.join(m for m in msg if m)

    def on_remove(self, c, slot):
        if self.world_mode:
            self._set_bath(None)
        self._resync()

    def on_fill(self, c, slot):
        msg = self._enter()
        if c is self.bottle:
            self._load_bottle()
        elif slot == 'bath':
            self._set_bath(c)
        self._resync()
        return msg

    # ---------------------------------------------------------------- beads
    def _state(self):
        rt = self.rt
        return {'feed': list(rt.feed), 'feed_volume': rt.feed_volume, 'bound_ca': sum(x['ca'] for x in rt.packets)}

    def _resync(self):
        self._last = self._state()

    def post_step(self, dt):
        if not self.world_mode:
            return
        rt = self.rt
        now = self._state()
        last = self._last or now
        self._last = now
        bath = self._bath()
        dv = last['feed_volume'] - now['feed_volume']
        if dv > 0:
            liquid, _, _ = self.bottle.phases()
            vol = liquid_m3(liquid)
            if vol > 0:
                parcel = self.bottle.take_liquid(min(vol, dv))
                dest = bath if bath is not None else part(self.world, 'encapsulator_drip', self.iid, 'drip', 'drip tray under the nozzle',
                                                          1e-3, 'liquid that ran out with no beaker under the nozzle')
                dest.put(parcel)
        dca = now['bound_ca'] - last['bound_ca']
        if dca > 0 and bath is not None:
            self._gel(bath, dca)

    def _gel(self, bath, dca_mol):
        """Na-alginate + 1/2 CaCl2 -> Ca-alginate + NaCl for the Ca the bead packets bound (mol), as far as the bath holds both."""
        n_units = dca_mol / CA_PER_UNIT
        n_units = min(n_units, bath.mass('sodium_alginate') / S.molar_mass('sodium_alginate'),
                      bath.mass('calcium_chloride') / S.molar_mass('calcium_chloride') / CA_PER_UNIT)
        if n_units <= 0:
            return
        bath.add('sodium_alginate', -n_units * S.molar_mass('sodium_alginate'))
        bath.add('calcium_chloride', -n_units * CA_PER_UNIT * S.molar_mass('calcium_chloride'))
        bath.add('sodium_chloride', n_units * S.molar_mass('sodium_chloride'))
        W.add(bath, 'calcium_alginate', n_units * S.molar_mass('calcium_alginate'), self._bead_psd())

    def _bead_psd(self):
        parts = [(sum(x['m'][:1]) * x['gel'], x['d']) for x in self.rt.packets if x['d'] > 0 and x['gel'] > 0]
        if not parts:
            return W.lognormal(1e-3, 1.05, psi=1.0, origin='alginate beads')
        tot = sum(w for w, _ in parts)
        by = {}
        for w, d in parts:                                                  # one band per distinct packet diameter (0.1 um)
            k = round(d, 7)
            by[k] = by.get(k, 0.0) + w
        sg = math.exp(BEAD_RSD)
        mixed = [(w / tot, W.lognormal(d, sg, psi=1.0)) for d, w in by.items()]
        p = W.mix(mixed) if len(mixed) > 1 else mixed[0][1]
        p.pop('kg', None)
        p.pop('parts', None)
        p['psi'] = 1.0
        p['origin'] = 'calcium-alginate beads from %s (bead = droplet, 5 %% RSD)' % self.iid
        return p


# ======================================================================== Glatt Mini-Glatt
GLATT = 'glatt_miniglatt'
GLATT_ENTRAINMENT_S_INV = 1e-5    # stated: net loss of a batch to the filter cartridges while their blow-back cleaning runs (brochure p.3 'filters have
                                  # a blow back cleaning system'; the runtime's plant value 2e-4 1/s with no in-process cleaning clogs the filter of a
                                  # 200 g batch in about 12 min); 1e-5 1/s leaves ~4 % of a batch on the filter after 70 min
GLATT_CALIB_SOURCE = ('Mini-Glatt top-spray granulation, Pharmaceutics 15 (2023) 884 (doi:10.3390/pharmaceutics15030884, CC BY): Table 1 section 2.2.2 '
                      '(200 g carrier, inlet 50 C, 1.76 mL/min of an aqueous suspension of 250 g/L solids, 60 min + 10 min drying), Table 2 (x50,3 '
                      'MCC 109 -> 284 um, LAC 250 -> 534 um), section 3.3 (outlet ~32 C after 5 min at 1.76 mL/min); Glatt library records '
                      'outcome_mg_yeast_mcc / outcome_mg_yeast_lac')
# the runtime's lumped aggregation constant (1/s) calibrated per carrier to those outcomes (the runtime itself, 1.2.1, default plant: process
# air 7.62 m3/h (normal) puts the bed at the cited 32 C after 5 min; then the constant by bisection so the d30 grows by the cited d50 ratio after
# 60 min spray + 10 min drying; breakage 0, entrainment GLATT_ENTRAINMENT_S_INV; spray liquid 22 % w/w solids, 1100 kg/m3; re-checked by
# tests_world/test_bridge_form.MiniGlattCalibration)
GLATT_CALIB_AIR_NORMAL_M3_S = 0.0021153693728976786
GLATT_AGG = {'microcrystalline_cellulose': 0.061040648602024385, 'lactose_monohydrate': 0.03175949677006868}
GLATT_GROWTH = {'microcrystalline_cellulose': 284.0 / 109.0, 'lactose_monohydrate': 534.0 / 250.0}
GLATT_AGG_DEFAULT = 'lactose_monohydrate'      # stated: a carrier without a cited outcome takes lactose's constant (a crystalline sugar carrier)
GLATT_PSI, GLATT_VOIDAGE = 0.8, 0.5            # stated host values (the runtime examples) where the carrier record has none


class MiniGlattBridge(Bridge):
    """Glatt Mini-Glatt (fluid-bed granulator / coater).  ``process_cup``: the product container of the tower (part; the robot fills it with powder
    by spatula and scoops the granules out with the tower open and the air off - the cup comes off the tower, brochure p.2-3; batch 25-375 g, p.5);
    ``liquid_bottle``: the open bottle the peristaltic pump draws the aqueous spray liquid from.  The runtime fluidizes (Ergun Umf), heats, sprays,
    dries and agglomerates (lumped particle count); the bridge gives it the cup's real contents (host world_set_bed, 1.2.1) and the spray liquid
    (world_load_liquid), and moves what it books - liquid sprayed, water evaporated, fines to the filter and back - in the ledger; the granule PSD is
    the carrier's PSD grown by the runtime's d30 ratio (self-preserving shape, stated)."""
    slots = {
        'process_cup': {'fits': ('instrument_part',), 'about': 'product container of the tower: fill the powder in and take the granules out with '
                                                               'the tower open and the air off (tower.set; brochure p.2-3), batch 25-375 g (p.5); '
                                                               'the container itself comes off the open tower and goes back into this slot '
                                                               '(brochure 2023 p.6: the tower is dismantled in a few steps)'},
        'liquid_bottle': {'fits': None, 'about': 'open bottle with the aqueous spray / binder liquid, the pump tube dipped in'},
    }
    PASSIVE_SLOTS = tuple(slots) + ('filter',)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.world_mode = False
        self._last = None
        self.cup = part(world, 'miniglatt_process_cup', iid, 'process_cup', 'product container of the Mini-Glatt', 1.5e-3,
                        'product container (process cup) of the Mini-Glatt', graspable=True)
        self._out_kg = None             # asset-2: the container's solid when it came off the tower
        self.filt = part(world, 'miniglatt_filter', iid, 'filter', 'filter cartridges of the Mini-Glatt', 1e-4, 'filter cartridges (fines)')
        self.carrier = set()            # the solids put into the cup as powder (the runtime's 'core')
        self.ref = None                 # (carrier PSDs at the start of the batch, runtime d30 then)
        self.batches = []
        self.collections = []        # evaluator record: granules scooped out (lab time, kg, d50 as made)

    @property
    def rt(self):
        return self.host

    def look_extra(self):
        """What the operator sees (no truth): tower, air, heater, run state, whether the product container holds powder."""
        rt = self.rt
        out = ['tower %s, process air %s, heater %s, %s; the product container (miniglatt_process_cup) %s' % (
            'open' if rt.opened else 'closed', 'on' if rt.air else 'off', 'on' if rt.heating else 'off', rt.phase,
            'holds powder' if self.cup.contents_kg() > 1e-6 else 'is empty')]
        return out

    def _liq(self):
        h = self.holding('liquid_bottle')
        return h[0] if h else None

    def _open(self, verb='load'):
        rt = self.rt
        if rt.phase == 'running' or rt.pulse > 0:
            raise WorldError('BUSY', '%s is running.' % self.iid, 'wait for the run to end or stop it (acquisition.stop).')
        if not rt.opened or rt.air:
            raise WorldError('TOWER_CLOSED', 'the tower of %s is closed or the air is on: the product container comes off only with the tower '
                             'open and the air off.' % self.iid, '`chemlab call %s air.set --enabled false`, then `chemlab call %s tower.set '
                             '--opened true`.' % (self.iid, self.iid))

    def check_place(self, c, slot):
        if c is self.cup:                                                   # asset-2: the product container back onto the open tower
            if slot != 'process_cup':
                raise WorldError('NO_SLOT', '%s fits only into the tower of %s (process_cup).' % (c.id, self.iid))
            return self._open('place')
        if slot != 'liquid_bottle':
            raise WorldError('NO_SLOT', 'only the product container %s goes into the tower of %s.' % (self.cup.id, self.iid))
        if self.rt.phase == 'running':
            raise WorldError('BUSY', '%s is spraying.' % self.iid, 'stop it first.')
        if c.closure and c.cap == 'on':
            raise WorldError('CAPPED', '%s is capped: the pump tube dips into an open bottle.' % c.id, '`chemlab robot uncap %s` first.' % c.id)
        liquid, solid, _ = c.phases()
        if solid:
            raise WorldError('UNDISSOLVED_SOLID', '%s holds undissolved solid: it blocks the spray nozzle.' % c.id, 'use a clear solution.')
        tot = sum(liquid.values())
        org = sum(m for k, m in liquid.items() if k != 'water' and (S.table().get(k) or {}).get('phase') == 'liquid')
        if tot > 0 and org > 0.05 * tot:
            raise WorldError('ORGANIC_SOLVENT', 'this Mini-Glatt sprays aqueous liquids only (not an inert-gas / explosion-protected unit; the '
                             'runtime\'s liquid model is aqueous): %s holds %s organic solvent.' % (
                                 c.id, NW.said('%.0f %%' % (100.0 * org / tot), 'too much')),
                             'use an aqueous binder solution.')

    def check_remove(self, c, slot):
        if c is self.cup:                                                   # asset-2: off the tower only with the tower open and the air off
            return self._open('remove')
        if self.rt.phase == 'running':
            raise WorldError('BUSY', '%s is spraying.' % self.iid, 'stop it first.')

    RUN_CAPS = ('tower.set', 'air.set', 'air.toggle', 'acquisition.start')

    def before_invoke(self, cap, args):
        """asset-2: the tower closes onto the product container and the process air goes up through its distributor plate; with the
        container off the tower neither works."""
        if cap not in self.RUN_CAPS or self.cup.location.get('instrument') == self.iid:
            return
        a = args or {}
        if cap == 'tower.set' and a.get('opened') not in (False, 'false', 0):
            return
        if cap == 'air.set' and a.get('enabled') in (False, 'false', 0):
            return
        if cap == 'air.toggle' and self.rt.air:
            return
        raise WorldError('NO_PRODUCT_CONTAINER', 'the product container is not in the tower of %s (it is %s): the tower closes onto it and the '
                         'process air goes up through its distributor plate.' % (self.iid, self.cup.where()))

    def check_reach(self, c, slot, verb):
        if c is self.cup:
            return self._open(verb)
        if slot == 'liquid_bottle':
            return None
        raise WorldError('NO_ACCESS', 'the filter cartridges are inside the tower.')

    def check_fill(self, c, slot):
        if c is self.cup:
            return self._open('fill')
        return None

    def environment(self, c, slot):
        rt = self.rt
        if c is self.cup:
            T = rt.read('evaluator').get('thermal.bed_k') if rt.plant else None
            return {'temperature_K': T or self.world.ambient_K, 'evaporation': 'bridge'}
        if c is self.filt:
            return {'target_K': self.world.ambient_K, 'evaporation': 'bridge'}
        return {'target_K': self.world.ambient_K}

    def active(self):
        rt = self.rt
        return rt.phase == 'running' or rt.pulse > 0 or rt.air

    # ---------------------------------------------------------------- loading
    def _carrier_props(self, sid):
        """(true density, voidage, sphericity, source) of a carrier: the world's density, the Glatt library record's voidage / sphericity if any."""
        rho = S.density(sid) or 1500.0
        return rho, GLATT_VOIDAGE, GLATT_PSI

    def _push_bed(self, same_batch=False):
        c = self.cup
        _, solid, _ = c.phases()
        core = {k: m for k, m in solid.items() if k in self.carrier}
        if not self.carrier and solid:                                       # the first powder in: its solids are the carrier
            self.carrier = set(solid)
            core = dict(solid)
        core_kg = sum(core.values())
        water = c.mass('water')
        binder = sum(m for k, m in c.masses.items() if k not in self.carrier and k != 'water')
        main = max(core, key=core.get) if core else None
        if not core_kg:
            try:
                self.host_call('world_set_bed', core_kg=0, binder_kg=0, water_kg=0, particle_density_kg_m3=1500.0, d30_m=1e-4, voidage=0.5,
                               sphericity=0.8, aggregation_s_inv=0.0, breakage_s_inv=0.0)
            except Exception as exc:                                        # noqa: BLE001
                self.note(bed_refused=str(exc))
            self.carrier, self.ref = set(), None
            return 'the product container is empty'
        rho, eps, psi = self._carrier_props(main)
        if same_batch and self.ref:
            d30 = self.rt._diameter() or self.ref[1]
        else:
            d30 = W.d50(W.get(c, main))
        agg_key = main if GLATT_AGG.get(main) is not None else GLATT_AGG_DEFAULT
        args = dict(core_kg=core_kg, binder_kg=binder, water_kg=water, particle_density_kg_m3=min(5000.0, max(200.0, rho)),
                    d30_m=min(3e-3, max(5e-6, d30)), voidage=eps, sphericity=psi, aggregation_s_inv=GLATT_AGG.get(agg_key) or 0.0,
                    breakage_s_inv=0.0, source_tag=main, same_batch=bool(same_batch and self.ref), entrainment_s_inv=GLATT_ENTRAINMENT_S_INV)
        try:
            self.host_call('world_set_bed', **args)
        except Exception as exc:                                            # noqa: BLE001
            self.note(bed_refused=str(exc), args=args)
            return 'the instrument did not take the powder (%s)' % {'BATCH_RANGE': 'batch outside 25-375 g (brochure p.5)'}.get(str(exc), NW.why(exc))
        if not (same_batch and self.ref):
            self.ref = ({k: W.get(c, k) for k in self.carrier if c.mass(k) > 0}, self.rt._diameter())
            self.batches.append({'t': self.world.backend.now(), 'carrier': dict(core), 'args': args, 'agg_from': agg_key})
        self.note(bed=args, same_batch=bool(same_batch))
        return 'the product container holds %.1f g of powder' % (core_kg * 1e3)

    def _push_liquid(self, c):
        if c is None:
            args = dict(volume_m3=0, density_kg_m3=1000.0, binder_mass_fraction=0.0)
        else:
            liquid, _, _ = c.phases()
            vol = liquid_m3(liquid)
            mass = sum(liquid.values())
            binder = sum(m for k, m in liquid.items() if k != 'water')
            args = dict(volume_m3=min(1e-3, max(1e-9, vol)), density_kg_m3=min(1500.0, max(800.0, mass / vol if vol else 1000.0)),
                        binder_mass_fraction=min(0.5, binder / mass if mass else 0.0))
        try:
            self.host_call('world_load_liquid', **args)
        except Exception as exc:                                            # noqa: BLE001
            self.note(liquid_refused=str(exc), args=args)
            return 'the pump did not take the liquid (%s)' % NW.why(exc)
        self.note(liquid=args, bottle=c.id if c else None)
        return ''

    def _enter(self):
        if self.world_mode:
            return ''
        self.world_mode = True
        try:
            if self.rt.opened and not self.rt.air:
                self.host_call('world_set_bed', core_kg=0, binder_kg=0, water_kg=0, particle_density_kg_m3=1500.0, d30_m=1e-4, voidage=0.5,
                               sphericity=0.8, aggregation_s_inv=0.0, breakage_s_inv=0.0)
            self.host_call('world_load_liquid', volume_m3=0, density_kg_m3=1000.0, binder_mass_fraction=0.0)
        except Exception as exc:                                            # noqa: BLE001
            self.note(world_mode_error=str(exc))
        self.note(world_mode=True)
        return 'the lab operator first emptied the previous user\'s product container and liquid'

    def on_place(self, c, slot):
        if c is self.cup:                       # asset-2: the container back in the tower; solid added while it was off -> a new bed
            core = sum(self.cup.phases()[1].values())
            out, self._out_kg = self._out_kg, None
            if out is not None and core > out * (1 + 1e-6) + 1e-9:
                msg = '; '.join(m for m in (self._enter(), self._push_bed(same_batch=False)) if m)
                self._resync()
                return msg or None
            return None
        msg = [self._enter(), self._push_liquid(c), 'pump tube dipped into %s' % c.id]
        self._resync()
        return '; '.join(m for m in msg if m)

    def on_remove(self, c, slot):
        if c is self.cup:                       # asset-2: the runtime keeps the bed; post_step follows what leaves the container
            self._out_kg = sum(self.cup.phases()[1].values())
            return
        if self.world_mode:
            self._push_liquid(None)
            self._resync()

    def on_fill(self, c, slot):
        msg = self._enter()
        if c is self.cup:
            msg = '; '.join(m for m in (msg, self._push_bed(same_batch=False)) if m)
        elif slot == 'liquid_bottle':
            self._push_liquid(c)
        self._resync()
        return msg or None

    # ---------------------------------------------------------------- the run
    def _state(self):
        rt = self.rt
        return {k: list(v) for k, v in rt.mass.items()}

    def _resync(self):
        self._last = self._state()

    def post_step(self, dt):
        if not self.world_mode:
            return
        rt = self.rt
        now = self._state()
        last = self._last or now
        self._last = now
        # scooped out by the robot (tower open, idle): the runtime follows the cup
        if rt.phase != 'running' and rt.opened and not rt.air and self.ref:
            core_w = sum(self.cup.mass(k) for k in self.carrier)
            if core_w < now['bed'][0] * (1 - 1e-6) - 1e-9:
                _, sol, _ = self.cup.phases()
                p = W.combined(self.cup, 'volume', sol) if sol else None
                # evaluator record: what was scooped out of the batch (the granules' size as made: their PSD at collection)
                self.collections.append({'t': self.world.backend.now(), 'taken_core_kg': now['bed'][0] - core_w,
                                         'd50_m': W.d50(p) if p else None, 'growth': (self.rt._diameter() / self.ref[1]) if self.ref[1] else None,
                                         'batch': len(self.batches)})
                self._push_bed(same_batch=True)
                self._resync()
                return
        d_tank = sum(last['tank']) - sum(now['tank'])
        bottle = self._liq()
        if d_tank > 0 and bottle is not None:
            liquid, _, _ = bottle.phases()
            tot = sum(liquid.values())
            if tot > 0:
                self.cup.put(bottle.take_liquid(liquid_m3(liquid) * min(1.0, d_tank / tot)))
        d_vap = now['vapor'][2] - last['vapor'][2]
        if d_vap > 0:
            w = min(d_vap, self.cup.mass('water'))
            if w > 0:
                self.cup.add('water', -w)
                self.cup.vented_kg['water'] = self.cup.vented_kg.get('water', 0.0) + w
        d_f = [now['filter'][i] - last['filter'][i] for i in range(3)]
        dry = d_f[0] + d_f[1]
        if dry > 0:
            self._move_solids(self.cup, self.filt, dry)
        elif dry < 0:
            self._move_solids(self.filt, self.cup, -dry)
        if self.ref and rt.phase == 'running':
            self._grow()

    def _move_solids(self, src, dst, kg):
        sol = {k: m for k, m in src.masses.items() if k != 'water' and (S.table().get(k) or {}).get('phase') != 'liquid'}
        tot = sum(sol.values())
        if tot <= 0:
            return
        f = min(1.0, kg / tot)
        parcel, psds = {}, {}
        for sid, m in sol.items():
            x = min(m * f, src.mass(sid))
            if x <= 0:
                continue
            if sid in src.phases()[1]:
                got, p = W.take(src, sid, x)
                parcel[sid], psds[sid] = got, p
            else:
                src.add(sid, -x)
                parcel[sid] = x
        put_with_psds(dst, parcel, psds)

    def _grow(self):
        ref_psds, d0 = self.ref
        d = self.rt._diameter()
        if not d0 or not d:
            return
        g = d / d0
        _, solid, _ = self.cup.phases()
        base = next(iter(ref_psds.values())) if ref_psds else None
        for sid in solid:
            p0 = ref_psds.get(sid) or base
            if p0 is None:
                continue
            p = W.scale(p0, g)
            p['origin'] = 'granulated in %s (x%.2f)' % (self.iid, g)
            p['psi'] = GLATT_PSI
            W.set_psd(self.cup, sid, p)


# ======================================================================== Thermo Fisher Process 11
EXTRUDER = 'thermo_process11'
# world feed -> extrusion library record (assets/reactions/thermo_process11_extrusion_library; viscosity laws, processing window, degradation onset):
#   neat copovidone: kollidon_va64 (Gupta et al. 2014 JEFC: extrudable 157-177 C, TGA degradation 270 C; density / cp Bochmann 2018);
#   copovidone + paracetamol (5-35 % drug): ace_plasdone_s630 (Pharmaceutics 16 (2024) 301 Table A3: Plasdone S-630 is copovidone; the runtime takes
#   the record's 20 % law - stated nearest composition; the 10 / 30 % laws are in the record's composition_variants)
EXTRUDE_RECORDS = (({'copovidone'}, (0.0, 0.0), 'kollidon_va64'),
                   ({'copovidone', 'paracetamol'}, (0.05, 0.35), 'ace_plasdone_s630'))
EXTRUDATE_SIGMA_G = 1.05        # stated: the strand diameter = the die diameter (die swell not modelled), a narrow band


class Process11Bridge(Bridge):
    """Thermo Fisher Process 11 twin-screw extruder.  ``hopper``: the feeder hopper (part; the robot fills it with the powder blend by spatula -
    refilling while it runs is normal, operating manual Feeder Overview PDF p.100-101); ``receiver``: an open vessel under the die that catches the
    strand.  The runtime runs its seven-zone barrel (heaters, screws, viscosity law of the material record, die pressure, torque, residence time,
    degradation onset trip); the bridge gives it the hopper's material (host world_load_material, 1.4.3) and moves what it books: powder fed into
    the barrel, extrudate out of the die, purged residue (material.clear) - in the ledger; the extrudate is a strand of the die diameter."""
    slots = {
        'hopper': {'fits': ('instrument_part',), 'about': 'feeder hopper (part of the instrument): fill the powder blend in with the spatula; '
                                                          'refill it while running as on the real feeder (manual PDF p.100-101); another '
                                                          'material only with the screws stopped and the barrel empty'},
        'receiver': {'fits': None, 'about': 'open vessel under the die that catches the extrudate strand (hot)'},
    }
    PASSIVE_SLOTS = tuple(slots) + ('barrel', 'die_tray', 'purge')

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.world_mode = False
        self._last = None
        self.hopper = part(world, 'process11_feed_hopper', iid, 'hopper', 'feeder hopper of the Process 11', 1e-3, 'feeder hopper of the extruder')
        self.barrel = part(world, 'process11_barrel', iid, 'barrel', 'barrel of the Process 11', 1e-4, 'material in the barrel')
        self.record_id = None
        self.runs = []
        self._flagged = set()

    @property
    def rt(self):
        return self.host

    def look_extra(self):
        """What the operator sees (no truth): power, heaters, screws, the zone temperatures on the panel, hopper and receiver."""
        rt = self.rt
        temps = ', '.join('%.0f' % (t - 273.15) for t in (rt.temps or []))
        out = ['%s; heaters %s, screws %s; zone temperatures (C): %s; feeder hopper %s; %s under the die' % (
            'on' if rt.powered else 'off', 'on' if getattr(rt, 'heating', False) else 'off', 'turning' if rt.drive else 'stopped', temps or '-',
            'holds powder' if self.hopper.contents_kg() > 1e-7 else 'empty', (self._recv().id if self._recv() else 'no vessel'))]
        return out

    def _recv(self):
        h = self.holding('receiver')
        return h[0] if h else None

    @staticmethod
    def record_for(masses):
        """(library record id, drug fraction, why) for a powder blend {sid: kg}, or (None, None, why)."""
        sol = {k: m for k, m in masses.items() if m > 0 and k != 'water'}
        tot = sum(sol.values())
        if tot <= 0:
            return None, None, 'empty'
        for sids, (lo, hi), rid in EXTRUDE_RECORDS:
            if set(sol) == sids:
                frac = sol.get('paracetamol', 0.0) / tot
                if lo - 1e-9 <= frac <= hi + 1e-9:
                    return rid, frac, 'record %s' % rid
        return None, None, 'no melt-viscosity record for %s' % ', '.join(sorted(sol))

    def _props(self, rid, masses):
        tot = sum(masses.values())
        vol = sum(m / (S.density(k) or 1200.0) for k, m in masses.items())
        rho = tot / vol if vol else None
        return dict(density_kg_m3=rho, heat_capacity_j_kg_k=1720.0)   # stated: the blend takes copovidone's cp (MDSC 150 C, Bochmann 2018)

    # ---------------------------------------------------------------- the questions
    def check_place(self, c, slot):
        if slot != 'receiver':
            raise WorldError('NO_SLOT', 'the feeder hopper is part of %s: scrape the powder into %s.' % (self.iid, self.hopper.id))
        if c.closure and c.cap == 'on':
            raise WorldError('CAPPED', '%s is capped.' % c.id, '`chemlab robot uncap %s` first.' % c.id)

    def check_fill_from(self, c, slot, src):
        if c is not self.hopper:
            return None
        rt = self.rt
        mix = dict(c.masses)
        for k, m in src.phases()[1].items():
            mix[k] = mix.get(k, 0.0) + m
        rid, frac, why = self.record_for(mix)
        if rid is None:
            raise WorldError('NO_MATERIAL_DATA', 'the extruder\'s material library has no melt data for this feed (%s); records: neat copovidone, '
                             'copovidone with 5-35 %% paracetamol.' % NW.said(why, 'none of its records'), 'feed one of those blends.')
        if rt.material is not None and rt.material.get('reference_id') != rid and self.world_mode:
            if rt.drive or rt.phase == 'running' or any(sum(z) > 1e-12 for z in rt.zones):
                raise WorldError('OTHER_MATERIAL', 'the barrel still runs %s: another material only with the screws stopped and the barrel '
                                 'empty.' % NW.said(rt.material.get('reference_id'), 'the blend of before'), 'run the barrel empty (feeder off, screws on) and stop the screws, '
                                 'or purge it.')
        return None

    def check_reach(self, c, slot, verb):
        if c is self.hopper or slot == 'receiver':
            return None
        raise WorldError('NO_ACCESS', 'the barrel of %s is closed.' % self.iid)

    def environment(self, c, slot):
        if c is self.barrel:
            rt = self.rt
            return {'temperature_K': max(rt.temps) if rt.temps else self.world.ambient_K, 'evaporation': 'bridge'}
        return {'target_K': self.world.ambient_K}

    def active(self):
        rt = self.rt
        return rt.phase == 'running' or rt.drive

    # ---------------------------------------------------------------- loading
    def _enter(self):
        if self.world_mode:
            return ''
        self.world_mode = True
        rt = self.rt
        try:
            if rt.material is not None and not rt.drive and rt.phase != 'running':
                self.ev_invoke('material.clear', {'accept_hot_residue': True})
        except Exception as exc:                                            # noqa: BLE001
            self.note(world_mode_error=str(exc))
        self.note(world_mode=True)
        self._resync()
        return 'the lab operator first emptied the previous user\'s hopper and barrel'

    def on_fill(self, c, slot):
        if c is not self.hopper:
            return None
        msg = self._enter()
        rt = self.rt
        _, solid, _ = c.phases()
        rid, frac, why = self.record_for(solid)
        if rid is None:                     # (robot.scrape does not ask check_fill_from: say it here; the feeder stays as it was)
            self.note(material_refused='NO_MATERIAL_DATA', why=why, composition_kg=dict(solid))
            return ('the feeder did not take it: the extruder\'s material library has no melt data for this feed (%s); records: neat '
                    'copovidone, copovidone with 5-35 %% paracetamol - scrape it back out of %s' % (NW.said(why, 'none of its records'), self.hopper.id))
        have = sum(rt.hopper)
        new_kg = max(0.0, sum(solid.values()) - have) if (rt.material or {}).get('reference_id') == rid else sum(solid.values())
        args = dict(reference_id=rid, mass_kg=min(0.05, new_kg))
        if rid != (rt.material or {}).get('reference_id'):
            args.update(self._props(rid, solid))
        try:
            r = self.host_call('world_load_material', **args)
        except Exception as exc:                                            # noqa: BLE001
            self.note(material_refused=str(exc), args=args)
            return 'the feeder did not take the powder (%s)' % NW.why(exc)
        self.record_id = rid
        self.note(material=args, drug_fraction=frac, composition_kg=dict(solid), loaded=r)
        self._resync()
        return '; '.join(m for m in (msg, 'the feeder hopper holds %.1f g' % (sum(self.rt.hopper) * 1e3)) if m)

    # ---------------------------------------------------------------- the run
    def _state(self):
        rt = self.rt
        return {'hopper': sum(rt.hopper), 'product': sum(rt.product) + sum(rt.collected), 'waste': sum(rt.waste)}

    def _resync(self):
        self._last = self._state()

    def after_invoke(self, cap, args, response):
        rt = self.rt
        if rt.phase == 'running' and rt.operation_id and not any(r['operation_id'] == rt.operation_id for r in self.runs):
            self.runs.append({'operation_id': rt.operation_id, 't': self.world.backend.now(), 'method': dict(rt.method or {}),
                              'targets_k': list(rt.targets), 'die_target_k': getattr(rt, 'die_target', None),
                              'material': (rt.material or {}).get('reference_id'), 'receiver': (self._recv().id if self._recv() else None)})

    def post_step(self, dt):
        if not self.world_mode:
            return
        rt = self.rt
        self.after_invoke(None, None, None)
        now = self._state()
        last = self._last or now
        self._last = now
        fed = last['hopper'] - now['hopper']
        if fed > 0:
            take_m = sum(self.hopper.masses.values())
            if take_m > 0:
                parcel, psds = take_share(self.hopper, fed / take_m)
                self.barrel.put(parcel)
        out = now['product'] - last['product']
        if out > 0:
            tot = sum(self.barrel.masses.values())
            if tot > 0:
                parcel, _ = take_share(self.barrel, out / tot)
                dest = self._recv() or part(self.world, 'process11_die_tray', self.iid, 'die_tray', 'tray under the die of the Process 11', 1e-3,
                                            'extrudate that fell with no vessel under the die')
                d = 2.0 * ((rt.method or {}).get('die_radius_m') or 0.001)
                strand = W.lognormal(d, EXTRUDATE_SIGMA_G, psi=1.0, form='fibre', origin='extruded strand (die %.1f mm) from %s' % (d * 1e3, self.iid))
                put_with_psds(dest, parcel, {}, {k: strand for k in parcel})
                if self.runs:
                    self.runs[-1]['extruded_kg'] = self.runs[-1].get('extruded_kg', 0.0) + out
                    self.runs[-1]['max_zone_k'] = max(self.runs[-1].get('max_zone_k', 0.0), max(rt.temps))
        purged = now['waste'] - last['waste']
        if purged > 0:
            dest = part(self.world, 'process11_purge', self.iid, 'purge', 'purge / residue of the Process 11', 1e-3, 'barrel residue and hopper rest')
            for src in (self.barrel, self.hopper):
                parcel, psds = take_share(src, 1.0)
                put_with_psds(dest, parcel, psds)
        if rt.fault and rt.fault not in self._flagged:
            self._flagged.add(rt.fault)
            self.world.event('quality', rule='extruder_fault', instrument=self.iid, fault=rt.fault, zone_temperatures_k=list(rt.temps),
                             degradation_onset_k=(rt.material or {}).get('degradation_onset_k'))


# ======================================================================== Linari RT Advanced
SPINNER = 'linari_rtadvanced'
# world polymer / solvent -> the fibre library's material system and solvent label (assets/reactions/linari_rtadvanced_fiber_library: Mahdian et al.
# 2025, doi 10.48726/vv924-p9b06, CC BY): the runtime scales an anchor's measured mean diameter by sqrt(Q / Q_ref) x (E_ref / E); the bridge picks the
# anchor of the same polymer and solvent with the nearest concentration (then the nearest flow, voltage, distance)
FIBER_SYSTEMS = {('povidone_k90', 'ethanol'): ('pvp', ('EtOH',))}
SURFACE_TENSION_N_M = {'ethanol': 0.0220, 'water': 0.0720}   # 25 C, CRC Handbook of Chemistry and Physics (surface tension of liquids);
                                                            # stated: a dilute polymer solution takes its solvent's value
FIBER_SIGMA_G_DEFAULT = 1.3                                 # stated where the anchor record has no standard deviation
ONSET_MARGIN = 1.1               # stated: an anchor's published voltage / distance is taken as 10 % above the jet onset field; the runtime's
                                 # field enhancement (host world_set_field_enhancement, 1.1.4) is set from it: beta = 1.1 sqrt(2 gamma / (eps0
                                 # r_needle)) / E_anchor, so a solution spins at about its literature field and drips well below it
EPS0 = 8.8541878128e-12


def fiber_anchor(world_poly, world_solv, wt_pct, flow_ml_h=None, kv=None, cm=None):
    """(record id, record) of the library anchor for a polymer solution, or (None, why)."""
    import json
    sysd = FIBER_SYSTEMS.get((world_poly, world_solv))
    if sysd is None:
        return None, 'no fibre data for %s in %s' % (world_poly, world_solv)
    label, solvents = sysd
    lib = _fiber_library()
    best = None
    for rid, r in lib.items():
        if not r.get('usable_as_runtime_anchor') or r.get('canonical_material_system') != label:
            continue
        raw = (r.get('conditions') or {}).get('raw') or {}
        if not any(str(raw.get('Solvent', '')).strip() == x for x in solvents):
            continue
        try:
            c = float(str(raw.get('Concentration [w/w%]')).strip().rstrip('%'))
        except ValueError:
            continue
        key = (abs(c - wt_pct), abs((raw.get('Flow rate [ml/h]') or 0) - (flow_ml_h or 0)) if isinstance(raw.get('Flow rate [ml/h]'), (int, float)) else 9,
               abs((raw.get('Voltage [kV]') or 0) - (kv or 0)) if isinstance(raw.get('Voltage [kV]'), (int, float)) else 9,
               abs((raw.get('Tip distance [cm]') or 0) - (cm or 0)) if isinstance(raw.get('Tip distance [cm]'), (int, float)) else 9, rid)
        if best is None or key < best[0]:
            best = (key, rid, r)
    if best is None:
        return None, 'no usable anchor for %s / %s' % sysd
    return best[1], best[2]


_FIBER_LIB = {}


def _fiber_library():
    if not _FIBER_LIB:
        import json
        d = json.loads((S.REACTIONS_DIR / 'linari_rtadvanced_fiber_library' / 'templates.json').read_text(encoding='utf-8'))
        _FIBER_LIB.update({r['substance_id']: r for r in d['templates']})
    return _FIBER_LIB


class RTAdvancedBridge(Bridge):
    """Linari RT Advanced electrospinning unit.  ``pump_0`` ... ``pump_7``: the syringe pumps of the two needle groups (pumps 0-3 group 1, 4-7 group
    2), each taking a BD Luer-Lok syringe with the spinning solution (the front door open, no high voltage: the chamber is blocked while high
    voltage is present, product page safety); the rotating drum collector is part of the instrument (``linari_collector_drum``: the fibre mat is
    peeled off by hand with the door open and the drum stopped).  The runtime spins (field stress criterion: deposit or drip, jet solvent
    evaporation, mat drying, the anchor-scaled fibre diameter); the bridge gives it the syringe's real solution (solution.load with the library
    anchor of the same polymer, solvent and nearest concentration) and moves what it books - solution pumped, deposited on the drum, dripped to
    waste, evaporated - in the ledger; the mat's polymer gets a fibre-diameter PSD."""
    slots = dict({'pump_%d' % i: {'fits': ('rt_advanced_pump',),
                                  'about': 'syringe pump %d (needle group %d): a BD Luer-Lok syringe with the spinning solution; load with the front '
                                           'door open and no high voltage' % (i, 1 + i // 4)} for i in range(8)},
                 drum={'fits': ('instrument_part',), 'about': 'rotating drum collector (part): peel the fibre mat off with the door open, the high '
                                                             'voltage off and the drum stopped'})
    PASSIVE_SLOTS = tuple(slots) + ('needles', 'waste')

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.world_mode = False
        self._last = None
        self.drum = part(world, 'linari_collector_drum', iid, 'drum', 'rotating drum collector of the RT Advanced', 1e-4, 'fibre mat on the drum')
        self.needles = part(world, 'linari_needles', iid, 'needles', 'needle tips (Taylor cones) of the RT Advanced', 1e-5, 'solution at the needles')
        self.loads = {}
        self._dia = {}
        stock_drawer(world, 'syringe_10ml')

    @property
    def rt(self):
        return self.host

    def look_extra(self):
        """What the operator sees (no truth): door, high voltage, drum, which pumps carry a syringe, whether the drum carries a mat."""
        rt = self.rt
        loaded = [i for i in range(8) if self._pump(i) is not None]
        out = ['front door %s, high voltage %s, drum %s; syringes on pumps: %s; the drum %s' % (
            'open' if rt.door else 'closed', 'on' if rt.hv else 'off', 'turning' if abs(getattr(rt, 'rpm', 0.0)) > 1e-3 else 'still',
            ', '.join('pump_%d' % i for i in loaded) or 'none', 'carries a fibre mat' if self.drum.contents_kg() > 1e-9 else 'is clean')]
        return out

    def _pump(self, i):
        h = self.holding('pump_%d' % i)
        return h[0] if h else None

    def _safe_open(self, what):
        rt = self.rt
        if not rt._safe():
            raise WorldError('RESIDUAL_ENERGY', 'the high voltage of %s is on, the drum turns or a job runs.' % self.iid,
                             '`chemlab call %s hv.set --enabled false`, wait until the voltage has decayed and the drum has stopped.' % self.iid)
        if not rt.door:
            raise WorldError('DOOR_CLOSED', 'the front door of %s is closed.' % self.iid, '`chemlab call %s door.set --opened true`.' % self.iid)

    def check_place(self, c, slot):
        if slot == 'drum':
            raise WorldError('NO_SLOT', 'the drum is part of %s.' % self.iid)
        super().check_place(c, slot)
        self._safe_open(slot)
        liquid, solid, _ = c.phases()
        if solid:
            raise WorldError('UNDISSOLVED_SOLID', '%s holds undissolved solid: it blocks the needle.' % c.id, 'fill a clear solution.')
        if liquid_m3(liquid) > 50e-6:
            raise WorldError('SYRINGE_CAPACITY', 'a pump takes at most 50 mL.', 'use less solution.')

    def check_remove(self, c, slot):
        self._safe_open(slot)

    def check_reach(self, c, slot, verb):
        if c is self.drum:
            return self._safe_open('drum')
        raise WorldError('NO_ACCESS', '%s is mounted in a pump of %s.' % (c.id, self.iid), 'take it out first.')

    def check_fill(self, c, slot):
        if c is self.drum:
            raise WorldError('NO_ACCESS', 'nothing is put on the drum by hand.')
        raise WorldError('NO_ACCESS', '%s is mounted in a pump.' % c.id, 'fill it before you mount it.')

    def environment(self, c, slot):
        rt = self.rt
        if c is self.drum or c is self.needles:
            return {'temperature_K': rt.temperature, 'evaporation': 'bridge'}
        return {'target_K': rt.temperature}

    def active(self):
        rt = self.rt
        return rt.phase == 'running' or not rt._safe()

    # ---------------------------------------------------------------- loading
    def _enter(self):
        if self.world_mode:
            return ''
        self.world_mode = True
        done = []
        for i in range(8):
            if self.rt.solutions[i] is not None:
                r = self.ev_invoke('solution.drain', {'pump': i})
                done.append((i, r.get('status')))
        self.note(world_mode=True, operator_drained=done)
        return 'the lab operator first emptied the previous user\'s syringes' if done else ''

    def on_place(self, c, slot):
        msg = [self._enter()]
        i = int(slot.split('_')[1])
        if self.rt.solutions[i] is not None:
            self.ev_invoke('solution.drain', {'pump': i})
        liquid, _, _ = c.phases()
        solv = {k: m for k, m in liquid.items() if (S.table().get(k) or {}).get('phase') == 'liquid'}
        poly = {k: m for k, m in liquid.items() if k not in solv}
        if not solv or not poly:
            self.note(container=c.id, pump=i, loaded=None, why='no polymer solution')
            msg.append('syringe %s in pump %d (no polymer solution: nothing to spin)' % (c.id, i))
            self._resync()
            return '; '.join(m for m in msg if m)
        ps = max(poly, key=poly.get)
        sv = max(solv, key=solv.get)
        wt = 100.0 * sum(poly.values()) / sum(liquid.values())
        rid, rec = fiber_anchor(ps, sv, wt)
        if rid is None:
            self.note(container=c.id, pump=i, loaded=None, why=rec)
            msg.append('the instrument has no spinning data for this solution (%s)' % NW.said(rec, 'no fibre record'))
            self._resync()
            return '; '.join(m for m in msg if m)
        args = dict(pump=i, reference_id=rid, solvent_kg=sum(solv.values()), polymer_kg=sum(poly.values()),
                    solvent_density_kg_m3=min(3000.0, max(100.0, sum(solv.values()) / liquid_m3(solv))),
                    polymer_density_kg_m3=min(10000.0, max(100.0, S.density(ps) or 1200.0)),
                    surface_tension_n_m=SURFACE_TENSION_N_M.get(sv, 0.03), accept_material_and_units_assumption=True)
        r = self.ev_invoke('solution.load', args)
        raw = (rec.get('conditions') or {}).get('raw') or {}
        self.loads[i] = {'container': c.id, 'args': args, 'anchor': rid, 'anchor_wt_pct': raw.get('Concentration [w/w%]'), 'wt_pct': wt,
                         'status': r.get('status'), 't': self.world.backend.now()}
        self.note(container=c.id, pump=i, solution=args, anchor=rid, wt_pct=wt, status=r.get('status'), error=(r.get('error') or {}).get('code'))
        self._set_beta()
        msg.append('syringe %s in pump %d' % (c.id, i) if r.get('status') == 'succeeded' else
                   'the pump did not take %s (%s)' % (c.id, (r.get('error') or {}).get('code')))
        self._resync()
        return '; '.join(m for m in msg if m)

    def _set_beta(self):
        """The jet criterion's field enhancement from the loaded solutions' anchors (ONSET_MARGIN; the largest one needed)."""
        rt = self.rt
        r_n = (rt.plant or {}).get('needle_radius_m') or 3e-4
        betas = []
        for ld in self.loads.values():
            raw = ((_fiber_library().get(ld['anchor']) or {}).get('conditions') or {}).get('raw') or {}
            kv, cm = raw.get('Voltage [kV]'), raw.get('Tip distance [cm]')
            if not isinstance(kv, (int, float)) or not isinstance(cm, (int, float)) or kv <= 0 or cm <= 0:
                continue
            gamma = ld['args']['surface_tension_n_m']
            betas.append(ONSET_MARGIN * math.sqrt(2.0 * gamma / (EPS0 * r_n)) / (kv * 1e3 / (cm * 1e-2)))
        if betas and rt._safe():
            b = min(1000.0, max(1.0, max(betas)))
            try:
                self.host_call('world_set_field_enhancement', field_enhancement=b, note='from the fibre anchors')
                self.note(field_enhancement=b)
            except Exception as exc:                                        # noqa: BLE001
                self.note(field_enhancement_refused=str(exc))

    def on_remove(self, c, slot):
        i = int(slot.split('_')[1])
        if self.rt.solutions[i] is not None and self.rt._safe() and self.rt.door:
            self.ev_invoke('solution.drain', {'pump': i})
        self.loads.pop(i, None)
        self._resync()

    # ---------------------------------------------------------------- the run
    def _state(self):
        rt = self.rt
        return {'syr': [list(x) for x in rt.syringes], 'mat': [sum(x[0] for x in rt.mat), sum(x[1] for x in rt.mat)],
                'waste': list(rt.waste), 'evap': list(rt.evaporated), 'collected': list(rt.collected), 'dm': rt.diameter_moment, 'fm': rt.fiber_mass}

    def _resync(self):
        self._last = self._state()

    def post_step(self, dt):
        if not self.world_mode:
            return
        rt = self.rt
        now = self._state()
        last = self._last or now
        self._last = now
        for i in range(8):
            d = sum(last['syr'][i]) - sum(now['syr'][i])
            syr = self._pump(i)
            if d > 0 and syr is not None:
                liquid, _, _ = syr.phases()
                tot = sum(liquid.values())
                if tot > 0:
                    self.needles.put(syr.take_liquid(liquid_m3(liquid) * min(1.0, d / tot)))
        # the drum's mat taken off by the robot: the runtime releases its drum product and gets the drum back
        if rt.collector_present and sum(now['mat']) > 0 and self.drum.contents_kg() < 0.2 * sum(now['mat']) and rt._safe() and rt.door:
            if True:
                r = self.ev_invoke('product.collect', {'recipient_id': 'mat_peeled'})
                if r.get('status') == 'succeeded':
                    cfg = rt.collector_cfg or {'diameter_m': 0.1, 'length_m': 0.5}
                    self.ev_invoke('collector.configure', {'diameter_m': cfg['diameter_m'], 'length_m': cfg['length_m'], 'accept_host_attachment': True})
                    self._resync()
                    return
        d_evap = now['evap'][0] - last['evap'][0]
        d_mat = [now['mat'][j] - last['mat'][j] for j in range(2)]
        d_waste = [now['waste'][j] - last['waste'][j] for j in range(2)]
        # solvent: evaporated (jet and mat) -> vented; polymer and solvent: deposited on the drum or dripped to the waste
        self._move_split(d_evap, d_mat, d_waste, now, last)

    def _move_split(self, d_evap, d_mat, d_waste, now, last):
        src = self.needles
        solv = {k: m for k, m in src.masses.items() if (S.table().get(k) or {}).get('phase') == 'liquid'}
        poly = {k: m for k, m in src.masses.items() if k not in solv}
        sv_tot, pl_tot = sum(solv.values()), sum(poly.values())

        def take(group, tot, kg):
            out = {}
            if tot <= 0 or kg <= 0:
                return out
            f = min(1.0, kg / tot)
            for sid, m in group.items():
                x = min(m * f, src.mass(sid))
                if x > 0:
                    src.add(sid, -x)
                    out[sid] = x
            return out
        # solvent leaving the needles this step: to the mat (incl. what evaporates in flight) and to the waste
        to_mat_s = max(0.0, d_mat[0]) + max(0.0, d_evap)
        mat_parcel = take(solv, sv_tot, to_mat_s)
        mat_parcel.update(take(poly, pl_tot, max(0.0, d_mat[1])))
        waste_parcel = take(solv, sum(solv.values()), max(0.0, d_waste[0]))
        waste_parcel.update(take(poly, sum(poly.values()), max(0.0, d_waste[1])))
        if mat_parcel:
            dia = None
            dfm = now['fm'] - last['fm']
            if dfm > 0:
                dia = (now['dm'] - last['dm']) / dfm
            psd = W.lognormal(dia, self._sigma(), psi=1.0, form='fibre', origin='electrospun in %s' % self.iid) if dia and dia > 0 else None
            put_with_psds(self.drum, {k: v for k, v in mat_parcel.items() if k not in solv},
                          {}, {k: psd for k in mat_parcel if k not in solv and psd is not None})
            for k, v in mat_parcel.items():
                if k in solv:
                    self.drum.add(k, v)
        if d_evap > 0:                                                      # in flight and from the mat: out with the chamber air
            for target in (self.drum,):
                sv = {k: m for k, m in target.masses.items() if (S.table().get(k) or {}).get('phase') == 'liquid'}
                tot = sum(sv.values())
                f = min(1.0, d_evap / tot) if tot > 0 else 0.0
                for sid, m in sv.items():
                    x = min(m * f, target.mass(sid))
                    if x > 0:
                        target.add(sid, -x)
                        target.vented_kg[sid] = target.vented_kg.get(sid, 0.0) + x
        if waste_parcel:
            part(self.world, 'linari_waste', self.iid, 'waste', 'drip tray of the RT Advanced', 1e-4, 'solution that dripped (no jet)').put(waste_parcel)

    def _sigma(self):
        for ld in self.loads.values():
            r = _fiber_library().get(ld['anchor']) or {}
            v = r.get('values') or {}
            if v.get('std_diameter_m') and v.get('mean_diameter_m'):
                cv = v['std_diameter_m'] / v['mean_diameter_m']
                return math.exp(math.sqrt(math.log(1.0 + cv * cv)))
        return FIBER_SIGMA_G_DEFAULT


# ======================================================================== registration (end of module)
BRIDGES.update({IGNITE: IgniteBridge, SPRAY: MinisprayBridge, ENCAP: EncapsulatorBridge, GLATT: MiniGlattBridge,
                EXTRUDER: Process11Bridge, SPINNER: RTAdvancedBridge})
