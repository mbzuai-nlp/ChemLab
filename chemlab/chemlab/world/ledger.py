"""One container and the ledger of what is in it.

The ledger is the truth: mass per substance id in kg (float64, like Matterix ``SpeciesLedger.masses_kg64``).  Everything else
is derived from it and from the container's temperature:

* phases: gas, liquid (liquid species plus what is dissolved in them) and undissolved solid.  Dissolution rules (assumptions,
  stated): a solid with a water-solubility table dissolves up to that solubility when water is the main liquid (more than half
  of the liquid mass), counting the water only; an organic solid (formula with C and H) dissolves in a liquid that is mainly
  organic up to its cited solubility in the liquid's solvents (supplement ``organic_solubility_kg_per_kg``, temperature
  dependent: substances.organic_solubility), else up to ORGANIC_SOLUBILITY_KG_PER_KG shared by the solids without data;
  any other solid stays solid.
* volume: liquid volume as Matterix computes it for the rate laws (sum of m/rho over non-gas species with a density).
* gross mass: what a balance weighs (container, cap if on, condensed contents).

A pour or pipetting takes liquid, all its species in proportion (the liquid is taken as well mixed); undissolved solid stays
behind (decanting).  Gas made in an open container leaves it at once (``vent``); a capped container keeps it.
"""
import math
import re

from . import substances as S

AMBIENT_K = 295.15
ORGANIC_SOLUBILITY_KG_PER_KG = 0.2   # an organic solid in a mainly organic liquid without data: up to 0.2 kg per kg of liquid (assumption)
CAKE_POROSITY = 0.4           # liquid a settled crystal cake keeps per unit of its own volume (packed-bed porosity ~0.4, assumption)


ALKALI_RE = re.compile(r'(Li|Na|K|Rb|Cs)(?![a-z])')   # an alkali-metal salt is ionic


def is_organic(sid):
    """Carbon and hydrogen atoms in the formula, and not a (bi)carbonate.  (A salt with C and H - sodium acetate, rose bengal - still
    counts here: it dissolves in a single organic liquid by the organic rules below; between two liquid phases see is_ionic.)"""
    f = (S.table().get(sid) or {}).get('formula') or ''
    return bool(re.search(r'C(?![a-z])', f)) and bool(re.search(r'H(?![a-z])', f)) and 'CO3' not in f


def is_ionic(sid):
    """An alkali-metal salt (Li, Na, K, Rb, Cs in the formula; stated rule).  Round 4 (twophase, T0a; the kinetics agent's request
    R4): between an organic and an aqueous phase it stays in the water (unitops.partition, world/lle.py) even when its formula has C
    and H (sodium acetate CH3COONa, sodium benzoate C7H5NaO2, potassium hydrogen phthalate C8H5KO4), as kinetics._miscible counts
    it; in one organic liquid it still dissolves by the organic rules (rose bengal in methanol)."""
    return bool(ALKALI_RE.search((S.table().get(sid) or {}).get('formula') or ''))


def organic_capacity(sid, solvents, T):
    """kg of organic solid ``sid`` the organic liquid [(solvent id, kg)] dissolves at T when a solubility is cited for at least
    one of its solvents (substances.organic_solubility; the other solvents count with ORGANIC_SOLUBILITY_KG_PER_KG); None when
    none is cited (the caller uses the shared assumed limit)."""
    if not solvents or not S.has_organic_solubility(sid):
        return None
    cap, cited = 0.0, False
    for solv, m in solvents:
        s = S.organic_solubility(sid, solv, T)
        if s is None:
            s = ORGANIC_SOLUBILITY_KG_PER_KG
        else:
            cited = True
        cap += m * s
    return cap if cited else None


def _lle():
    from . import lle
    return lle


class LedgerError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class Container:
    def __init__(self, cid, type_id, *, capacity_m3, empty_mass_kg, closure=None, cap=None, cap_mass_kg=0.0, location=None,
                 label=None, masses=None, temperature_K=AMBIENT_K, family=None, fits=(), info=None):
        self.id = cid
        self.type_id = type_id
        self.capacity_m3 = float(capacity_m3) if capacity_m3 else None
        self.empty_mass_kg = float(empty_mass_kg or 0.0)
        self.closure = closure                 # 'screw_cap' | 'crimp' | None (open vessel)
        self.cap = cap if closure else None    # 'on' | 'off' | None
        self.cap_mass_kg = float(cap_mass_kg or 0.0)
        self.location = dict(location or {})   # {'place', 'position'} | {'instrument', 'slot'} | {'robot': 'gripper'} | {'place': 'work_pad'}
        self.label = label or ''
        self.masses = {}
        for sid, kg in (masses or {}).items():
            self.add(sid, kg)
        self.temperature_K = float(temperature_K)
        self.family = family
        self.fits = tuple(fits or ())
        self.info = dict(info or {})
        self.stirred = False                   # set each step by the instrument it stands on
        self.drives = {}                       # photon_flux_einstein_s, wavelength_m, cell_current_A (levels 4 and 5)
        self.attachments = set()               # e.g. {'condenser'}
        self.agent_log = []                    # what the agent asked to put in (requested amounts), shown in its label
        self.vented_kg = {}
        self.kinetics = None                   # kinetics.VesselKinetics, made on first need
        self.two_phase = None                  # two liquid phases (world/lle.py); None = lle.TWO_PHASE
        self.clock = None                      # the lab clock (callable), set by the world

    # ---------------------------------------------------------------- amounts
    def add(self, sid, kg):
        if not S.known(sid):
            raise LedgerError('UNKNOWN_SUBSTANCE', 'substance %r is not in substances.json' % sid)
        kg = float(kg)
        if not math.isfinite(kg):
            raise LedgerError('BAD_AMOUNT', 'non-finite amount of %s' % sid)
        v = self.masses.get(sid, 0.0) + kg
        if v < -1e-15:
            raise LedgerError('OVERDRAW', '%s: would go below zero (%.3g kg)' % (sid, v))
        e = self._journal_open()
        if v <= 0.0:
            self.masses.pop(sid, None)
            if e is not None:
                e[1].pop(sid, None)
        else:
            self.masses[sid] = v
            if e is not None:
                e[1][sid] = v

    def mass(self, sid):
        return self.masses.get(sid, 0.0)

    # ---------------------------------------------------------------- the journal (end-state class)
    # What the container held and whether it was capped, at each lab time its ledger or its cap changed: ``journal`` =
    # [[t, {sid: kg}, cap], ...], oldest first, each entry the state after the changes at that lab time; the first entry (t = -inf)
    # is the state before the first change booked after the world gave the container its clock.  A record of what happened, read
    # by the checkers (labtasks.common.vessel_at: "what was in X when Y used it"); nothing in the world reads it.
    # 2026-11-24 (size): an entry is kept only when something happened at or after its lab time that a checker may read the vessel
    # at - the lab clock about to move on (a robot action, an instrument call, a wait: LabBackend.advance) or a bridge note
    # (Bridge.note); both set the backend's ``journal_mark_t``.  The changes in between (the fine clock steps of a reaction or an
    # evaporation) only update the latest entry.  Without the mark (another backend) every change is kept, as before.
    @property
    def cap(self):
        d = self.__dict__
        return d['_cap'] if '_cap' in d else d.get('cap')        # 'cap': a container copied or pickled before the journal

    @cap.setter
    def cap(self, value):
        e = self._journal_open()
        self.__dict__.pop('cap', None)
        self.__dict__['_cap'] = value
        if e is not None:
            e[2] = value

    def _journal_open(self):
        """The journal entry of the lab time now, opened with the state before the change about to be made (None without a clock)."""
        d = self.__dict__
        clk = d.get('clock')
        if clk is None:
            return None
        j = d.get('journal')
        if j is None:
            j = d['journal'] = []
        if not j:
            j.append([float('-inf'), dict(self.masses), self.cap])
        t = clk()
        last = j[-1]
        if last[0] != t:
            mark = getattr(getattr(clk, '__self__', None), 'journal_mark_t', None)
            if mark is not None and len(j) > 1 and mark < last[0]:
                last[0] = t                     # nothing a checker reads happened since that entry's time: it becomes the entry of now
            else:
                j.append([t, dict(self.masses), self.cap])
        return j[-1]

    def contents_kg(self, gas=False):
        return sum(m for sid, m in self.masses.items() if gas or S.ledger_phase(sid, self.temperature_K) != 'gas')

    def gross_kg(self):
        """What a balance reads with this container on its pan: container, cap when on, a needle on a syringe, condensed
        contents."""
        return self.empty_mass_kg + (self.cap_mass_kg if self.cap == 'on' else 0.0) + float((self.info.get('needle') or {}).get('mass_kg') or 0.0) \
            + self.contents_kg()

    def liquid_volume_m3(self):
        """Matterix's liquid volume for the rate laws: sum m/rho over non-gas species that have a density."""
        v = 0.0
        for sid, m in self.masses.items():
            rho = S.density(sid)
            if rho and S.table()[sid].get('phase') != 'gas':
                v += m / rho
        return v

    def phases(self):
        """(liquid {sid: kg}, solid {sid: kg}, gas {sid: kg}) at the container's temperature (dissolution rules: module doc)."""
        T = self.temperature_K
        liquid, solid, gas = {}, {}, {}
        for sid, m in self.masses.items():
            ph = S.ledger_phase(sid, T)
            (gas if ph == 'gas' else liquid if ph == 'liquid' else solid)[sid] = m
        for sid, f in (self.info.get('frozen') or {}).items():  # the frozen part of a liquid is solid (ice / crystals)
            f = min(f, liquid.get(sid, 0.0))
            if f > 0:
                liquid[sid] -= f
                if liquid[sid] <= 1e-15:
                    del liquid[sid]
                solid[sid] = solid.get(sid, 0.0) + f
        liq_total = sum(liquid.values())
        water = liquid.get('water', 0.0)
        watery = liq_total > 0 and water > 0.5 * liq_total
        room = ORGANIC_SOLUBILITY_KG_PER_KG * (liq_total - water)      # what the organic liquid can still take up (shared)
        solvents = [(sid, m) for sid, m in liquid.items() if sid != 'water'] if not watery else []
        for sid in list(solid):
            m = solid[sid]
            if liq_total <= 0 or sid in (self.info.get('frozen') or ()):     # (round 4 freeze: a frozen solvent does not redissolve)
                continue
            if sid in self.info.get('dissolved', ()):
                d = m                                   # made up as a solution (the inventory record's solute)
            elif watery:
                s = S.water_solubility(sid, T)
                if s is None:
                    continue
                d = min(m, s * water)
            elif is_organic(sid):
                cap = organic_capacity(sid, solvents, T)
                if cap is None:                         # no cited value for any solvent present: the shared assumed limit
                    d = min(m, max(0.0, room))
                    room -= d
                else:
                    d = min(m, cap)
            else:
                continue
            if d > 0:
                liquid[sid] = liquid.get(sid, 0.0) + d
                if m - d > 1e-15:
                    solid[sid] = m - d
                else:
                    del solid[sid]
        if solid and self.two_phase is not False and _lle().enabled(self):   # both phases, acids in base
            liquid, solid = _lle().extra_dissolution(self, liquid, solid, T)
        return liquid, solid, gas

    def liquid_volume_phase_m3(self):
        """Volume of the liquid phase (liquid species by their density; dissolved solids add their own volume)."""
        liquid, _, _ = self.phases()
        return sum(m / (S.density(sid) or 1000.0) for sid, m in liquid.items())

    def fill_m3(self):
        liquid, solid, _ = self.phases()
        return sum(m / (S.density(sid) or 1000.0) for sid, m in list(liquid.items()) + list(solid.items()))

    # ---------------------------------------------------------------- moving matter
    def take_liquid(self, volume_m3):
        """Remove up to ``volume_m3`` of the liquid phase, every species in proportion.  Liquid held in a settled solid stays
        (CAKE_POROSITY x the solid's volume: a decanted or poured-off solid is wet).  Returns {sid: kg} taken."""
        liquid, solid, _ = self.phases()
        vol = sum(m / (S.density(sid) or 1000.0) for sid, m in liquid.items())
        held = CAKE_POROSITY * sum(m / (S.density(sid) or 1000.0) for sid, m in solid.items())
        avail = max(0.0, vol - held)
        if vol <= 0 or volume_m3 <= 0 or avail <= 0:
            return {}
        f = min(volume_m3, avail) / vol
        out = {sid: m * f for sid, m in liquid.items()}
        for sid, kg in out.items():
            self.add(sid, -min(kg, self.masses.get(sid, 0.0)))
        return out

    def take_mass(self, sid, kg):
        kg = min(kg, self.masses.get(sid, 0.0))
        self.add(sid, -kg)
        return {sid: kg} if kg > 0 else {}

    def take_all(self, which='all'):
        """Everything ('all'), the liquid phase or the undissolved solid."""
        liquid, solid, gas = self.phases()
        part = {'all': dict(self.masses), 'liquid': liquid, 'solid': solid}[which]
        for sid, kg in part.items():
            self.add(sid, -min(kg, self.masses.get(sid, 0.0)))
        return part

    def put(self, parcel):
        for sid, kg in parcel.items():
            if kg > 0:
                self.add(sid, kg)

    def vent(self):
        """An open container loses its gas at once (recorded in vented_kg)."""
        if self.closure and self.cap == 'on':
            return {}
        _, _, gas = self.phases()
        for sid, kg in gas.items():
            self.add(sid, -kg)
            self.vented_kg[sid] = self.vented_kg.get(sid, 0.0) + kg
        return gas

    # ---------------------------------------------------------------- views
    def where(self):
        loc = self.location
        if loc.get('robot'):
            return 'in the robot gripper'
        if loc.get('on'):
            return '%s:%s' % (loc['on'], loc.get('position') or 'top')
        if loc.get('instrument'):
            return '%s:%s' % (loc['instrument'], loc.get('slot') or '')
        if loc.get('place'):
            return '%s%s' % (loc['place'], (':' + loc['position']) if loc.get('position') else '')
        return 'nowhere'

    def by_eye(self):
        """What a person sees through the glass: liquid and solid to the nearest 5 % of the nominal capacity (at least 1 mL)."""
        if self.info.get('count') is not None:
            return '%d left' % self.info['count']
        liquid, solid, _ = self.phases()
        lv = sum(m / (S.density(sid) or 1000.0) for sid, m in liquid.items())
        sv = sum(m / (S.density(sid) or 1000.0) for sid, m in solid.items())
        step = max(1e-6, 0.05 * (self.capacity_m3 or 1e-4))

        def rounded(v):
            return round(v / step) * step
        parts = []
        two = _lle().by_eye(self) if lv > 0 and self.two_phase is not False and _lle().enabled(self) else None
        if two:                                  # two layers, which is on top, volumes by eye
            parts.append(two)
        elif lv > 0:
            parts.append('liquid ~%g mL' % round(rounded(lv) * 1e6, 1) if rounded(lv) > 0 else 'a little liquid')
        if sv > 0:
            parts.append('solid ~%g mL' % round(rounded(sv) * 1e6, 1) if rounded(sv) > 0 else 'a little solid')
        if self.family == 'buchner_funnel':
            medium = ('filter paper and a membrane in' if self.info.get('membrane') else 'filter paper in') if self.info.get('paper') \
                else 'no filter paper'
            return '%s; %s' % (', '.join(parts) or 'empty', medium)
        if self.info.get('needle'):                  # a needle on a syringe's Luer tip
            return '%s; a %s needle on its Luer tip' % (', '.join(parts) or 'empty', self.info['needle'].get('size') or 'hypodermic')
        if self.family == 'sharps_container':
            n = int(self.info.get('needles') or 0)
            return '%d used needle%s in it' % (n, '' if n == 1 else 's') if n else 'empty'
        return ', '.join(parts) or 'empty'

    def agent_view(self):
        label = self.label
        if self.info.get('waste'):              # L6 (lab inventory on): a waste bottle's label is its pour log as people keep it
            from ..inventory import waste_label
            from . import written as NW
            label = NW.label(self) if NW.on() else waste_label(self.masses, (self.info['waste'] or {}).get('label_mark'))
        return {'id': self.id, 'type': self.type_id, 'label': label, 'where': self.where(),
                'cap': self.cap if self.closure else 'none (open vessel)', 'looks': self.by_eye(),
                'you_added': list(self.agent_log)}

    def evaluator_view(self):
        liquid, solid, gas = self.phases()
        return {'id': self.id, 'masses_kg': dict(self.masses), 'liquid_kg': liquid, 'solid_kg': solid, 'gas_kg': gas,
                'temperature_K': self.temperature_K, 'gross_kg': self.gross_kg(), 'cap': self.cap, 'where': self.where(),
                'vented_kg': dict(self.vented_kg)}
