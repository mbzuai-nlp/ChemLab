"""Solid-phase extraction (SPE) retention for the material world: what a reversed-phase sorbent bed keeps
and lets through when a sample, a wash and an elution solvent are pushed through it.

The model (each part named with its source, or stated as an assumption with the reason)
------------------------------------------------------------------------------------------
* **Bed** - the column's sorbent (``SORBENTS``: a real product, mass per column) holds a hold-up (void) volume
  ``V0 = V0_PER_KG x mass``; V0_PER_KG = 1.25e-3 m3/kg (125 uL per 100 mg) is an assumption read from Biotage TN101 p.3 ("A typical
  minimum elution volume is 250 uL/100 mg of sorbent", taken as two hold-up volumes).  The bed is ``PLATES`` = 10 well-mixed cells
  in series (assumption: a short SPE bed has of the order of ten theoretical plates; the plate / mixing-cell picture of Martin and
  Synge, Biochem. J. 35 (1941) 1358), each holding V0/10 of liquid; liquid moves through them as plug flow of small parcels.
* **Retention** - a solute is in linear, instantaneous equilibrium between the liquid and the sorbent of a cell: retention factor
  ``k = 10 ** (log k_w + delta - S * phi) * f_neutral`` (sorbed amount / dissolved amount in the cell):
    - ``log k_w = log P`` (octanol-water, the world's cited values, substances.logp): the reversed-phase retention of the neutral
      form in water taken equal to its octanol-water partition (assumption; it is the linear log k / log Kow relation OECD TG 117
      and ASTM E1147 use to estimate log Kow from C18 retention, with slope 1 and intercept 0 assumed);
    - ``delta`` per sorbent class: 0 for C18 silica; +1 for the polymeric sorbents Biotage calls "the most hydrophobic of all of the
      sorbents ... used primarily where the analytes are very water soluble" (TN119 p.1, TN101 p.1) - the factor 10 is an assumption;
    - ``S * phi``: the linear solvent-strength model (Snyder; log k = log k_w - S phi), phi = volume fraction of organic eluent
      (``EULENT_ORGANIC``) in the cell's liquid, ``S = 0.25 sqrt(M / (g/mol))`` (Snyder, Kirkland & Dolan, Introduction to
      Modern Liquid Chromatography, 3rd ed., Wiley 2010, the small-molecule estimate of S from the molar mass; one S for every
      organic eluent - methanol, acetonitrile, acetone ... - is an assumption);
    - ``f_neutral`` = the neutral fraction of an acid or base at the liquid's pH (Henderson-Hasselbalch with the world's cited pKa,
      substances.acid_base); the ionised form is not retained (assumption: no ion-pair or silanol cation exchange, which TN101 p.2
      names for basic analytes on non-endcapped C18).  This is what makes Biotage's "2 pH unit rule" (TN119 p.2: acids 2 pH units
      below the pKa, bases 2 above; TN101 p.2) matter.
  A species without a cited log P is not retained (k = 0): the sugars, salts and small polar molecules of the world (sucrose,
  glucose, glycine, urea, sodium chloride ...) all have log P below about -2 and pass a reversed-phase bed (assumption, stated).
  The eluent solvents themselves (``EULENT_*``) carry no retention.
* **pH** of a liquid: ideal charge balance (activity coefficients 1) over the strong acids / bases and the weak acid / base systems
  of the liquid, pKw 14.0 at 25 degC, the pKa values of the shared acid-base library the 914 meter uses (OMNIS library,
  scripts/basic40_templates/_acidbase.py) where it has the species, else the world's cited pKa (substances.acid_base).  A cell's
  pH follows the liquid flowing in (each parcel's own pH, mixed volume-weighted in pH units - an assumption for unbuffered mixing).
  Liquid with less than 50 % water has no pH here (organic eluent): acids and bases count as neutral in it (assumption).
* **Not modelled** (stated): sorbent capacity / overload, slow sorption kinetics and flow-rate dependence, drying of the bed, matrix
  effects, irreversible losses, immiscible eluents (ethyl acetate on a wet bed is treated as miscible).

Everything here is pure bookkeeping on {substance id: kg} dicts; the bridge (bridges_sep.ExtraheraBridge) moves the matter.
"""
import math
from functools import lru_cache

from . import substances as S
from .ledger import is_ionic

V0_PER_KG = 1.25e-3            # m3 of hold-up per kg of sorbent (125 uL / 100 mg; TN101 p.3 minimum elution volume / 2, assumption)
PLATES = 10                    # mixing cells per bed (assumption)
SUB_FRACTION = 0.5             # a parcel moves in steps of at most half a cell's liquid (numerical)
PKW = 14.0                     # water at 25 degC (ion product 1.0e-14; IUPAC)
POLYMER_DELTA = 1.0            # polymeric sorbents ten times more retentive than C18 (assumption, see module doc)

# Eluent solvents: water is the weak one; the others count into phi (volume fraction of organic eluent).
EULENT_WATER = 'water'
EULENT_ORGANIC = ('methanol', 'ethanol', 'acetonitrile', 'acetone', 'propan_2_ol', 'tetrahydrofuran', 'ethyl_acetate', 'butan_1_ol')
EULENTS = (EULENT_WATER,) + EULENT_ORGANIC

# Sorbents of the world's SPE columns (real products).  delta: retention offset of the sorbent class (module doc).
SORBENTS = {
    'isolute_c18': {
        'name': 'ISOLUTE C18 100 mg / 3 mL tabless column (Biotage 220-0010-BG)',
        'maker': 'Biotage', 'part': '220-0010-BG', 'mass_kg': 100e-6, 'column_volume_m3': 3e-6, 'class': 'c18_silica', 'delta': 0.0,
        'source': 'Biotage ISOLUTE C18 product listing (biotage.com/isolute-c18, accessed 2026-10-28): 220-0010-B ISOLUTE C18 100 mg/3 mL, '
                  'tabless 220-0010-BG, 50/pk; non-endcapped trifunctional C18 (Biotage TN101 p.1); the Extrahera takes 24-position racks '
                  'for 1, 3 and 6 mL tabless columns (Extrahera user manual 414158, PDF p.5)'},
}


@lru_cache(maxsize=None)
def _rec_ab(sid):
    """The shared acid-base library record of species sid (the 914 / OMNIS library), or None."""
    from ..hosts import import_runtime
    try:
        AB = import_runtime('scripts.basic40_templates._acidbase')
        r = AB.record(sid)
    except Exception:                                                       # noqa: BLE001 - library absent: world pKa only
        return None
    return r if r and r.get('record_type') == 'acid_base' else None


# strong electrolytes (fully dissociated; charge per formula unit) and salts of weak systems (system, protons as added, per unit)
STRONG_ACIDS = {'hydrochloric_acid': 1, 'nitric_acid': 1, 'hydriodic_acid': 1, 'sulfuric_acid': 2}
STRONG_BASES = {'sodium_hydroxide': 1, 'potassium_hydroxide': 1}
WEAK_SALTS = {'sodium_acetate': ('acetic_acid', 0), 'sodium_benzoate': ('benzoic_acid', 0), 'sodium_bicarbonate': ('carbon_dioxide', 1),
              'sodium_carbonate': ('carbon_dioxide', 0), 'potassium_carbonate': ('carbon_dioxide', 0),
              'potassium_bicarbonate': ('carbon_dioxide', 1), 'ammonium_chloride': ('ammonia', 1),
              'potassium_hydrogen_phthalate': ('phthalic_acid', 1), 'potassium_dihydrogen_phosphate': ('phosphoric_acid', 2),
              'disodium_hydrogen_phosphate': ('phosphoric_acid', 1), 'sodium_dihydrogen_phosphate': ('phosphoric_acid', 2)}


@lru_cache(maxsize=None)
def _system(sid):
    """(pKa list ascending, acidic protons n, protons in the named form) of a weak acid/base system, or None."""
    r = _rec_ab(sid)
    if r is not None and r.get('pka'):
        return sorted(float(x) for x in r['pka']), int(r['n_acidic_protons']), int(r['protons_in_named_form'])
    kind, pk = S.acid_base(sid)
    if kind == 'acid' and pk is not None:
        return [pk], 1, 1
    if kind == 'base' and pk is not None:
        return [pk], 1, 0                         # the conjugate acid BH+ (pKaH) is the acidic form
    return None


def _volume_m3(masses):
    return sum(m / (S.density(sid) or 1000.0) for sid, m in masses.items())


def liquid_ph(masses):
    """pH of a liquid {sid: kg} by ideal charge balance (module doc); None without water as the main liquid (>= 50 % by volume)."""
    vol = _volume_m3(masses)
    water = masses.get('water', 0.0) / 1000.0
    if vol <= 0 or water < 0.5 * vol:
        return None
    L = vol * 1000.0                                                        # litres
    strong = 0.0
    systems = []                                                            # (C mol/L, pKa list, n, z_full, protons as added)
    for sid, kg in masses.items():
        if sid in EULENTS or kg <= 0:
            continue
        c = kg / S.molar_mass(sid) / L
        if sid in STRONG_ACIDS:
            strong -= STRONG_ACIDS[sid] * c
            continue
        if sid in STRONG_BASES:
            strong += STRONG_BASES[sid] * c
            continue
        if sid in WEAK_SALTS:
            sys_id, added = WEAK_SALTS[sid]
            sysd = _system(sys_id)
        else:
            sys_id, sysd, added = sid, _system(sid), None
        if sysd is None:
            continue
        pkas, n, named = sysd
        added = named if added is None else added
        strong += c * (named - added)                                        # the counter-ion of a salt (Na+ of acetate, Cl- of NH4+)
        systems.append((c, pkas, n, n - named, added))

    def charge(h):
        q = h - 10 ** -PKW / h + strong
        for c, pkas, n, z_full, _ in systems:
            # fractions of H_n A ... A(n-): terms h^(n-j) prod_{i<j} Ka_i
            terms, prod = [], 1.0
            for j in range(n + 1):
                terms.append(h ** (n - j) * prod)
                if j < n:
                    prod *= 10 ** -pkas[j]
            tot = sum(terms)
            lost = sum(j * t for j, t in enumerate(terms)) / tot
            q += c * (z_full - lost)
        return q

    lo, hi = -1.0, 15.0                                                      # bisection in pH: charge falls as pH rises
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        if charge(10 ** -mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def neutral_fraction(sid, ph):
    """Fraction of species sid in its neutral form at pH (1 for non-ionisable species or without a pH)."""
    if ph is None:
        return 1.0
    sysd = _system(sid)
    if sysd is None:
        return 0.0 if is_ionic(sid) else 1.0
    pkas, n, named = sysd
    if named > 0:                                       # an acid (neutral = fully protonated named form): first pKa
        return 1.0 / (1.0 + 10 ** (ph - pkas[0]))
    return 1.0 / (1.0 + 10 ** (pkas[-1] - ph))          # a base: neutral above its pKaH


def lss_s(sid):
    """Snyder's solvent-strength parameter S = 0.25 sqrt(M) (M in g/mol)."""
    return 0.25 * math.sqrt(S.molar_mass(sid) * 1000.0)


def retention_factor(sid, phi, ph, sorbent):
    """k of species sid in a liquid of organic fraction phi and pH on the sorbent (module doc); 0 for eluents and species
    without a cited log P."""
    if sid in EULENTS:
        return 0.0
    lp = S.logp(sid)
    if lp is None or is_ionic(sid):
        return 0.0
    delta = SORBENTS[sorbent]['delta'] if sorbent in SORBENTS else 0.0
    return 10 ** (lp + delta - lss_s(sid) * phi) * neutral_fraction(sid, ph)


class SPEBed:
    """One SPE column's sorbent bed: PLATES mixing cells, each with V0/PLATES of liquid ({sid: kg}, its pH) and what is sorbed
    ({sid: kg}).  A new bed is dry: the first liquid fills the hold-up before anything leaves (the conditioning step)."""

    def __init__(self, sorbent, mass_kg=None):
        self.sorbent = sorbent
        self.mass_kg = float(mass_kg if mass_kg is not None else SORBENTS[sorbent]['mass_kg'])
        self.v0 = V0_PER_KG * self.mass_kg
        self.cell_v = self.v0 / PLATES
        self.liquid = [dict() for _ in range(PLATES)]
        self.sorbed = [dict() for _ in range(PLATES)]
        self.ph = [None] * PLATES
        self.filled = [0.0] * PLATES                                        # liquid volume in each cell (m3)
        self.passed_m3 = 0.0

    # ---------------------------------------------------------------- one cell
    def _phi(self, i):
        liq = self.liquid[i]
        vol = _volume_m3({s: m for s, m in liq.items() if s in EULENTS})
        if vol <= 0:
            return 0.0
        return _volume_m3({s: m for s, m in liq.items() if s in EULENT_ORGANIC}) / vol

    def _equilibrate(self, i):
        """Split every solute of cell i between its liquid and the sorbent with k at the cell's organic fraction and at the pH of
        the cell's own liquid (strong electrolytes, buffers and the dissolved part of the weak acids / bases themselves: a few
        fixed-point passes, since the dissolved amount sets the pH and the pH the dissolved amount)."""
        liq, sor = self.liquid[i], self.sorbed[i]
        sol = [sid for sid in set(liq) | set(sor) if sid not in EULENTS]
        if not sol:
            self.ph[i] = liquid_ph(liq) if liq else None
            return
        phi = self._phi(i)
        tot = {sid: liq.get(sid, 0.0) + sor.get(sid, 0.0) for sid in sol}
        ionisable = any(_system(sid) is not None for sid in sol if S.logp(sid) is not None)
        ph = liquid_ph(liq) if liq else None
        for _ in range(4 if ionisable else 1):
            for sid in sol:
                k = retention_factor(sid, phi, ph, self.sorbent)
                mob = tot[sid] / (1.0 + k)
                liq[sid], sor[sid] = mob, tot[sid] - mob
            if not ionisable:
                break
            new = liquid_ph(liq)
            if ph is not None and new is not None and abs(new - ph) < 1e-3:
                ph = new
                break
            ph = new
        for sid in sol:
            if liq.get(sid, 0.0) <= 0:
                liq.pop(sid, None)
            if sor.get(sid, 0.0) <= 0:
                sor.pop(sid, None)
        self.ph[i] = ph

    # ---------------------------------------------------------------- liquid through the bed
    def push(self, parcel):
        """Push a parcel of liquid {sid: kg} through the bed (plug flow over the cells in small steps, equilibrium in each cell);
        returns the effluent {sid: kg} that leaves the bottom.  A dry cell keeps what flows in until its hold-up is full (wetting /
        conditioning)."""
        parcel = {s: m for s, m in parcel.items() if m > 0}
        vol = _volume_m3(parcel)
        if vol <= 0:
            return {}
        n = max(1, int(math.ceil(vol / (SUB_FRACTION * self.cell_v))))
        out = {}
        for _ in range(n):
            moving, dv = {s: m / n for s, m in parcel.items()}, vol / n
            for i in range(PLATES):
                liq = self.liquid[i]
                for s, m in moving.items():
                    liq[s] = liq.get(s, 0.0) + m
                total = self.filled[i] + dv
                self.filled[i] = total
                self._equilibrate(i)
                if total <= self.cell_v * (1 + 1e-12):
                    moving, dv = {}, 0.0
                    break
                excess = total - self.cell_v
                f = excess / total
                moving = {s: m * f for s, m in liq.items()}
                for s, m in moving.items():
                    liq[s] -= m
                    if liq[s] <= 1e-30:
                        liq.pop(s)
                self.filled[i] = self.cell_v
                dv = excess
            for s, m in moving.items():
                out[s] = out.get(s, 0.0) + m
        self.passed_m3 += vol
        return out

    def blow_dry(self):
        """Gas pushed through the bed (plate dry / air push): the cells' free liquid leaves (returned), sorbed matter stays."""
        out = {}
        for i in range(PLATES):
            for s, m in self.liquid[i].items():
                out[s] = out.get(s, 0.0) + m
            self.liquid[i] = {}
            self.filled[i] = 0.0
        return out

    # ---------------------------------------------------------------- views
    def held(self):
        """{sid: kg} on the bed: sorbed plus dissolved in the hold-up."""
        out = {}
        for i in range(PLATES):
            for d in (self.liquid[i], self.sorbed[i]):
                for s, m in d.items():
                    out[s] = out.get(s, 0.0) + m
        return out

    def state(self):
        return {'sorbent': self.sorbent, 'mass_kg': self.mass_kg, 'v0_m3': self.v0, 'passed_m3': self.passed_m3, 'held_kg': self.held(),
                'ph': list(self.ph)}
