"""Powders: the particle-size distribution (PSD) of every undissolved solid in the world, what
follows from it (specific surface, packing, settling, sampling error) and the size-changing operations (milling, sieving, splitting).

Public interface: R5/api/powder.md (notes round5/api/powder.md).  Kept stable: additions only.

Grid.  One fixed logarithmic size grid for every PSD: EDGES_M = 1 um x 2^(k/4), k = -28 ... 60 (7.8 nm ... 32.8 mm, 88 bins,
ratio 2^(1/4) = 1.189 - the progression of the ISO 565 / ISO 3310-1 R40/3 supplementary sieve series, so a test sieve aperture lies
within 1 % of an edge; apertures between edges are cut inside the bin).  A PSD is a plain dict (JSON-able, deep-copy safe):
    {'f': [NB mass fractions, sum 1], 'psi': Wadell sphericity, 'form': 'particle' | 'fibre', 'origin': text}
Inside a bin the mass is spread evenly in ln d (so cumulative curves are straight in log d between edges; ISO 9276-1 histogram).
The basis is mass (= volume for one substance, q3 / Q3 of ISO 9276-1); number and surface distributions follow from the bin
averages of d^-3 and d^-1.

Book.  container.info['powder'] = {sid: {'kg': kg the entry describes, 'f', 'psi', 'form', 'origin', 'hist': [...]}}.  A species
without an entry has its default PSD (``default_psd``).  The book follows the ledger lazily (``sync``): undissolved mass that came
in by a path that does not carry a PSD (a dosing head, a reaction, crystallisation on cooling, a stock jar) gets the default,
mass that left by such a path or dissolved leaves the shape unchanged (stated simplification: dissolution takes every size in
proportion; really the fines go first).  Matter moved by the robot (pour of a slurry, spatula, decanting, a filter without paper)
carries its PSD through particles.sync / debit / credit (the '__powder__' entry of the classes dict; particles.py).  Filtration
classes (particles.py: which media hold which solid back) are NOT changed by this book: crystals still count as CRYSTAL_M there.

Defaults (``default_psd``):
* crystals from a crystallisation or precipitation, and reagent solids from a stock jar without a cited size: the mass
  distribution of a mixed-suspension mixed-product-removal (MSMPR) crystalliser, a gamma distribution of shape 4 in size (mass
  density ~ L^3 exp(-L / G tau); Randolph and Larson, Theory of Particulate Processes, 2nd ed., Academic Press 1988, ch. 3:
  dominant size 3 G tau, coefficient of variation 1/sqrt(4) = 50 %), with its mass median set to CRYSTAL_MMD_M = 50 um (stated:
  the same size workup.CAKE_PARTICLE_M and particles.CRYSTAL_M use for filtration - no size is measured per product).  The MSMPR
  form is the textbook product of a continuous well-mixed crystalliser; a batch cooling crystallisation in a flask is narrower or
  wider depending on seeding - stated.  Sphericity CRYSTAL_PSI = 0.81, the value for a cube (McCabe, Smith and Harriott, Unit
  Operations of Chemical Engineering, 7th ed., Table 7.1 'Sphericity of miscellaneous materials': cubes 0.81) - stated: a
  blocky crystal habit;
* species with a cited powder: SPECIES (e.g. palladium black - the same log-normal as particles.DISTRIBUTIONS, so both books
  agree).
Processed PSDs (milled, sieved fractions, spray-dried, ...) are set by the bridges with ``set_psd`` / ``add`` / ``transform``.

Specific surface (``specific_surface``): the external (envelope) surface of the particles, S_m = 6 / (psi rho_true) x the
mass-weighted mean of 1/d (Wadell sphericity psi = surface of the volume-equivalent sphere / actual surface; d the
volume-equivalent diameter); a fibre (form 'fibre', d = diameter) has S_m = 4 / (rho d) (lateral surface of a long cylinder;
ends ignored).  Internal (pore) surface of porous solids is cited per material in PORES (a BET instrument adds both).

Packing (``packing``): poured (bulk) and tapped porosity.  Cited per material in SPECIES where a datasheet gives bulk / tapped
density; else the stated rule COARSE_LOOSE_POROSITY / COARSE_TAPPED_POROSITY for free-flowing powders (random loose and random
close packing of spheres, 0.60 and 0.637 solid fraction: Scott and Kilgour, J. Phys. D 2 (1969) 863), rising for a fine
(cohesive) powder below FINE_ONSET_M = 100 um, where van der Waals forces open the packing (Yang, Zou and Yu, Phys. Rev. E 62
(2000) 3900: 'porosity increases with the decrease of particle size from about 100 to 1 um'); the values at 1 um
(FINE_LOOSE_POROSITY_1UM, FINE_TAPPED_POROSITY_1UM) are stated assumptions (no table of that paper was available), linear in
log d between 1 and 100 um, by the surface-volume mean size d32.  Hausner ratio = tapped / bulk density; Carr index =
100 (1 - bulk / tapped) (USP <1174> / Ph. Eur. 2.9.36 flow scale).

Settling (``suspended``): each bin of a free solid in a liquid settles at its Stokes velocity, share still suspended
max(0, 1 - v t / H) on the container's settling clock - particles.suspended_share, bin by bin - except colloids whose Brownian
sedimentation length kT / (drho g pi d^3 / 6) exceeds the liquid height H (Perrin's sedimentation equilibrium: they stay dispersed).
A container never stirred in this lab (no mixed_until / settle_from) counts as set out mixed at lab time 0 (a3size P2).
``carried`` / ``take_carried``: what a pipetting or a pour off a standing vessel takes with the liquid (a3size P1).

Sampling (``fundamental_error``): Gy's fundamental sampling error of a sample of mass M_s from a lot M_L,
sigma_rel^2 = (1/M_s - 1/M_L) f g c l d^3 (Gy, Sampling of Particulate Materials, Elsevier 1979/1982; as written in Petersen,
Minkkinen and Esbensen, Chemometr. Intell. Lab. Syst. 77 (2005) 261, eq. 1): d = d95 (cm), f = 0.5 (shape factor, Gy's default),
g = 0.25 (granulometric factor of an unsized material; 0.55 between two sieves), l = 1 (each species its own particles: fully
liberated), c = (1 - a) / a x ((1 - a) rho_a + a rho_m) (g/cm3) for a species of mass fraction a and density rho_a in a matrix of
density rho_m.  Grouping and segregation errors of a non-representative grab are the bridge's or the robot's business.

Breakage (``apply_breakage``): the linear batch-grinding population balance dw_i/dt = -S_i w_i + sum_{j>i} b_ij S_j w_j
(Austin, Klimpel and Luckie, Process Engineering of Size Reduction: Ball Milling, SME-AIME 1984), selection S(x) =
A (x / 1 mm)^alpha / (1 + (x / mu)^Lambda) and cumulative primary breakage B(x, y) = phi (x/y)^gamma + (1 - phi) (x/y)^beta;
the mill bridge chooses the parameters (bridges_powder.py: cited / stated there).  Mass is conserved; what breaks below the
smallest bin stays in it.
"""
import math

from . import substances as S

# ======================================================================== grid
K_LO, K_HI = -28, 60
EDGES_M = tuple(1e-6 * 2.0 ** (k / 4.0) for k in range(K_LO, K_HI + 1))
NB = len(EDGES_M) - 1
LN_R = math.log(2.0) / 4.0
MID_M = tuple(math.sqrt(a * b) for a, b in zip(EDGES_M, EDGES_M[1:]))
INV_D = tuple((1.0 / a - 1.0 / b) / LN_R for a, b in zip(EDGES_M, EDGES_M[1:]))             # <1/d> over a bin (mass log-uniform)
INV_D3 = tuple((a ** -3 - b ** -3) / (3.0 * LN_R) for a, b in zip(EDGES_M, EDGES_M[1:]))     # <1/d^3>
MEAN_D = tuple((b - a) / LN_R for a, b in zip(EDGES_M, EDGES_M[1:]))                         # <d>
MEAN_D2 = tuple((b * b - a * a) / (2.0 * LN_R) for a, b in zip(EDGES_M, EDGES_M[1:]))        # <d^2>

TINY_KG = 1e-15
KB = 1.380649e-23
G = 9.80665

# ======================================================================== stated / cited constants (module doc)
CRYSTAL_MMD_M = 50e-6            # = particles.CRYSTAL_M = workup.CAKE_PARTICLE_M (stated)
MSMPR_MEDIAN_Z = 3.672061        # median of the gamma(4) mass distribution in units of G tau (solves P(4, z) = 0.5)
CRYSTAL_PSI = 0.81               # McCabe-Smith-Harriott Table 7.1: cube 0.81 (stated: blocky habit)
MILLED_PSI = 0.65                # McCabe-Smith-Harriott Table 7.1: crushed glass 0.65 (stated: a milled brittle solid)
SPHERE_PSI = 1.0

COARSE_LOOSE_POROSITY = 0.40     # Scott and Kilgour 1969: loose random packing 0.60 solid
COARSE_TAPPED_POROSITY = 0.363   # Scott and Kilgour 1969: dense random packing 0.637 solid
FINE_ONSET_M = 100e-6            # Yang, Zou and Yu 2000: porosity rises below ~100 um
FINE_LOOSE_POROSITY_1UM = 0.80   # stated assumption (module doc)
FINE_TAPPED_POROSITY_1UM = 0.65  # stated assumption (module doc)

GY_SHAPE_F = 0.5                 # Gy's default particle shape factor
GY_G_UNSIZED = 0.25              # Gy granulometric factor, unsized material
GY_G_SIZED = 0.55                # between two sieves

# ======================================================================== cited materials
# 'psd': ('lognormal', mass-median m, sigma_g) | ('rrsb', x63 m, n) | ('msmpr', mass-median m); 'psi'; 'bulk_kg_m3' / 'tapped_kg_m3'
# (poured / tapped density of the commercial powder); 'source'.
SPECIES = {}
PORES = {}                       # sid: {'ssa_m2_kg': internal (BET) surface, 'pore_volume_m3_kg', 'pore_d_m', 'source'}


# Bond work index (kWh/t) of the materials a mill may meet: Bond's own
# column of the compiled table "Table of Bond Work Index by Minerals" (911 Metallurgist, https://www.911metallurgist.com/blog/
# table-of-bond-work-index-by-minerals, accessed 2026-10-28; sources: F.C. Bond's reported materials table, Outokumpu, SME Mineral
# Processing Handbook 1985 ...; values vary between sources - a guideline).  Species without an entry: WI_IONIC_DEFAULT for an
# ionic salt (stated: the table's potash ore 8.9 - halides such as KBr, NaCl and KCl are soft ionic crystals like sylvite) and
# WI_MOLECULAR_DEFAULT for a molecular (organic) crystal (stated: the softest table entry, gypsum rock 7.4 - molecular crystals are
# soft, Mohs 1-2); ductile metals do not break (WORK_INDEX None: a ball mill flattens them into flakes - stated).
WORK_INDEX = {
    'calcium_carbonate': (13.8, 'limestone'), 'silica': (15.5, 'silica sand'), 'aluminium_oxide': (17.9, 'alumina'),
    'iron_oxide_magnetite': (11.0, 'magnetite'), 'iron_oxide_hematite': (14.3, 'hematite'),
    'calcium_sulfate_dihydrate': (7.4, 'gypsum rock'), 'graphite': (48.0, 'graphite'), 'celite_545': (15.5, 'silica sand (diatomite: SiO2)'),
}
WI_IONIC_DEFAULT = 8.9
WI_MOLECULAR_DEFAULT = 7.4
DUCTILE = ('palladium', 'copper', 'silver', 'nickel', 'iron', 'zinc', 'indium', 'cadmium')


def work_index(sid):
    """(Bond work index kWh/t, basis text) of species sid, or (None, 'ductile metal') - see WORK_INDEX."""
    if sid in WORK_INDEX:
        wi, what = WORK_INDEX[sid]
        return wi, 'Bond table: %s' % what
    if sid in DUCTILE:
        return None, 'ductile metal (no breakage)'
    from .ledger import is_organic
    if is_organic(sid):
        return WI_MOLECULAR_DEFAULT, 'stated: molecular crystal'
    return WI_IONIC_DEFAULT, 'stated: ionic / inorganic crystal'


def _palladium():
    from . import particles as P
    ls = math.log(P.PD_SIGMA_G)
    return {'psd': ('lognormal', P.PD_BLACK_FSSS_M * math.exp(0.5 * ls * ls), P.PD_SIGMA_G), 'psi': SPHERE_PSI,
            'source': 'particles.py: Johnson Matthey palladium black 0.4-1.0 um FSSS (Sauter), sigma_g 2.0 stated; Hatch-Choate '
                      'mass median'}


def _species(sid):
    if sid in SPECIES:
        return SPECIES[sid]
    if sid == 'palladium':
        SPECIES[sid] = _palladium()
        return SPECIES[sid]
    return None


# ======================================================================== PSD constructors
def _phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _from_cdf(F, **meta):
    """PSD from a cumulative mass function F(d) (0 at 0, 1 at infinity): tails go into the end bins."""
    cdf = [0.0] + [min(1.0, max(0.0, F(e))) for e in EDGES_M[1:-1]] + [1.0]
    f = [max(0.0, b - a) for a, b in zip(cdf, cdf[1:])]
    return _psd(f, **meta)


def _psd(f, psi=None, form='particle', origin='', normalise=True):
    t = sum(f)
    if normalise and t > 0:
        f = [x / t for x in f]
    return {'f': list(f), 'psi': CRYSTAL_PSI if psi is None else float(psi), 'form': form, 'origin': origin}


def lognormal(mmd_m, sigma_g, **meta):
    """Log-normal mass distribution with mass-median diameter mmd_m and geometric standard deviation sigma_g (> 1)."""
    if sigma_g <= 1.0 + 1e-9:
        return monodisperse(mmd_m, **meta)
    ls = math.log(sigma_g)
    return _from_cdf(lambda d: _phi(math.log(d / mmd_m) / ls), **meta)


def rrsb(x63_m, n, **meta):
    """Rosin-Rammler-Sperling-Bennett: Q3(d) = 1 - exp(-(d / x63)^n) (ISO 9276-3 / DIN 66145)."""
    return _from_cdf(lambda d: 1.0 - math.exp(-(d / x63_m) ** n), **meta)


def msmpr(mmd_m, **meta):
    """Mass distribution of an MSMPR crystalliser (gamma, shape 4) with mass median mmd_m (module doc)."""
    gt = mmd_m / MSMPR_MEDIAN_Z

    def F(d):
        z = d / gt
        return 1.0 - math.exp(-z) * (1.0 + z + z * z / 2.0 + z ** 3 / 6.0)
    return _from_cdf(F, **meta)


def monodisperse(d_m, **meta):
    f = [0.0] * NB
    f[bin_of(d_m)] = 1.0
    return _psd(f, **meta)


def from_points(points, **meta):
    """PSD from cumulative points [(d m, Q3 0..1), ...] (ascending), straight in log d between points, 0 below the first and 1
    above the last."""
    pts = sorted((float(d), float(q)) for d, q in points)

    def F(d):
        if d <= pts[0][0]:
            return pts[0][1] if d == pts[0][0] else 0.0
        for (d0, q0), (d1, q1) in zip(pts, pts[1:]):
            if d <= d1:
                return q0 + (q1 - q0) * math.log(d / d0) / math.log(d1 / d0)
        return 1.0
    return _from_cdf(F, **meta)


def from_bins(f, **meta):
    if len(f) != NB:
        raise ValueError('a PSD has %d bins' % NB)
    return _psd([max(0.0, float(x)) for x in f], **meta)


def copy_psd(p):
    out = dict(p)
    out['f'] = list(p['f'])
    if 'hist' in p:
        out['hist'] = list(p['hist'])
    return out


def bin_of(d_m):
    k = int(math.floor(4.0 * math.log2(max(d_m, 1e-30) / 1e-6) + 1e-9)) - K_LO
    return min(NB - 1, max(0, k))


# ======================================================================== statistics
def cdf(p, x_m, basis='mass'):
    """Cumulative share below x_m (Q3 for basis 'mass'; 'number' Q0, 'surface' Q2)."""
    f = weights(p, basis)
    i = bin_of(x_m)
    if x_m <= EDGES_M[0]:
        return 0.0
    if x_m >= EDGES_M[-1]:
        return 1.0
    part = math.log(x_m / EDGES_M[i]) / LN_R
    return sum(f[:i]) + f[i] * min(1.0, max(0.0, part))


def weights(p, basis='mass'):
    f = p['f']
    if basis == 'mass' or basis == 'volume':
        return f
    m = INV_D3 if basis == 'number' else INV_D
    w = [a * b for a, b in zip(f, m)]
    t = sum(w)
    return [x / t for x in w] if t > 0 else w


def quantile(p, q, basis='mass'):
    """Diameter (m) below which a share q of the distribution lies (x_q,3 for mass)."""
    f = weights(p, basis)
    acc = 0.0
    q = min(1.0, max(0.0, q))
    for i, x in enumerate(f):
        if x > 0 and acc + x >= q - 1e-15:
            frac = (q - acc) / x
            return EDGES_M[i] * math.exp(LN_R * min(1.0, max(0.0, frac)))
        acc += x
    return EDGES_M[-1]


def d10(p):
    return quantile(p, 0.10)


def d50(p):
    return quantile(p, 0.50)


def d90(p):
    return quantile(p, 0.90)


def span(p):
    m = d50(p)
    return (d90(p) - d10(p)) / m if m > 0 else 0.0


def sauter(p):
    """d32 = surface-volume mean diameter (m)."""
    s = sum(a * b for a, b in zip(p['f'], INV_D))
    return 1.0 / s if s > 0 else 0.0


def de_brouckere(p):
    """d43 = volume-weighted mean diameter (m)."""
    return sum(a * b for a, b in zip(p['f'], MEAN_D))


def number_mean(p):
    """d10 (arithmetic number mean, m)."""
    n = sum(a * b for a, b in zip(p['f'], INV_D3))
    m = sum(a * b for a, b in zip(p['f'], [x * y for x, y in zip(INV_D3, MEAN_D)]))   # approximation inside a bin
    return m / n if n > 0 else 0.0


def mode(p):
    i = max(range(NB), key=lambda k: p['f'][k])
    return MID_M[i]


def fraction_between(p, lo_m, hi_m):
    return max(0.0, cdf(p, hi_m) - cdf(p, lo_m))


def stats(p):
    return {'d10_m': d10(p), 'd50_m': d50(p), 'd90_m': d90(p), 'span': span(p), 'd32_m': sauter(p), 'd43_m': de_brouckere(p),
            'mode_m': mode(p), 'psi': p.get('psi'), 'form': p.get('form', 'particle')}


# ======================================================================== surface, packing, pores
def specific_surface(p, rho_kg_m3):
    """External specific surface (m2/kg) from the PSD and the shape (module doc)."""
    if not rho_kg_m3:
        return None
    m1 = sum(a * b for a, b in zip(p['f'], INV_D))
    if p.get('form') == 'fibre':
        return 4.0 * m1 / rho_kg_m3
    return 6.0 * m1 / ((p.get('psi') or 1.0) * rho_kg_m3)


def pores(sid):
    """Cited internal pore data of a porous solid, or None (non-porous)."""
    return PORES.get(sid)


def bet_surface(p, sid):
    """External surface from the PSD + cited internal surface (m2/kg)."""
    ext = specific_surface(p, S.density(sid))
    po = pores(sid)
    return (ext or 0.0) + ((po or {}).get('ssa_m2_kg') or 0.0)


def _fine_rule(d32, coarse, at_1um):
    if d32 >= FINE_ONSET_M:
        return coarse
    x = math.log(max(d32, 1e-6) / FINE_ONSET_M) / math.log(1e-6 / FINE_ONSET_M)        # 0 at 100 um, 1 at 1 um (held below)
    return min(0.95, coarse + (at_1um - coarse) * min(1.0, x))


def packing(p, sid=None, rho_kg_m3=None):
    """{'bulk_porosity', 'tapped_porosity', 'bulk_density_kg_m3', 'tapped_density_kg_m3', 'hausner', 'carr_index', 'source'}."""
    rho = rho_kg_m3 or (S.density(sid) if sid else None) or 1500.0
    sp = _species(sid) if sid else None
    if sp and sp.get('bulk_kg_m3') and sp.get('tapped_kg_m3') and p.get('origin', '').startswith('default'):
        b, t = sp['bulk_kg_m3'], sp['tapped_kg_m3']
        eb, et, src = 1 - b / rho, 1 - t / rho, sp.get('source', '')
    else:
        d32 = sauter(p)
        eb = _fine_rule(d32, COARSE_LOOSE_POROSITY, FINE_LOOSE_POROSITY_1UM)
        et = _fine_rule(d32, COARSE_TAPPED_POROSITY, FINE_TAPPED_POROSITY_1UM)
        if p.get('form') == 'fibre':
            eb, et = max(eb, 0.9), max(et, 0.85)       # stated: a fibre mat is mostly void
        b, t, src = rho * (1 - eb), rho * (1 - et), 'stated rule (powder.py module doc)'
    return {'bulk_porosity': eb, 'tapped_porosity': et, 'bulk_density_kg_m3': b, 'tapped_density_kg_m3': t,
            'hausner': t / b if b > 0 else None, 'carr_index': 100.0 * (1 - b / t) if t > 0 else None, 'true_density_kg_m3': rho,
            'source': src}


# ======================================================================== mixing, transforms
def mix(parts):
    """Mass-weighted mixture of [(kg, psd), ...] -> psd (sphericity mass-weighted; form of the larger part)."""
    tot = sum(kg for kg, _ in parts if kg > 0)
    if tot <= 0:
        return copy_psd(parts[0][1]) if parts else default_psd(None)
    f = [0.0] * NB
    psi = 0.0
    big = max(parts, key=lambda kp: kp[0])[1]
    for kg, p in parts:
        if kg <= 0:
            continue
        w = kg / tot
        for i, x in enumerate(p['f']):
            if x:
                f[i] += w * x
        psi += w * (p.get('psi') or 1.0)
    out = _psd(f, psi=psi, form=big.get('form', 'particle'), origin=big.get('origin', ''))
    hist = []
    for _, p in parts:
        for h in p.get('hist', ()):
            if h not in hist:
                hist.append(h)
    if hist:
        out['hist'] = hist[-12:]
    return out


def scale(p, factor):
    """Every particle's size times factor (growth > 1, shrinkage < 1): the distribution shifts in log d."""
    shift = 4.0 * math.log2(factor)
    k = int(math.floor(shift))
    r = shift - k
    f = [0.0] * NB
    for i, x in enumerate(p['f']):
        if not x:
            continue
        for j, w in ((i + k, 1.0 - r), (i + k + 1, r)):
            if w > 0:
                f[min(NB - 1, max(0, j))] += x * w
    out = copy_psd(p)
    out['f'] = f
    return out


def cut(p, x_m):
    """Split a PSD at x_m: (mass share below, psd below, psd above) - an ideal classification (a sieve's own efficiency is the
    bridge's)."""
    below = [0.0] * NB
    above = list(p['f'])
    i = bin_of(x_m)
    for j in range(i):
        below[j], above[j] = above[j], 0.0
    if EDGES_M[0] < x_m < EDGES_M[-1]:
        part = min(1.0, max(0.0, math.log(x_m / EDGES_M[i]) / LN_R))
        below[i], above[i] = above[i] * part, above[i] * (1 - part)
    elif x_m >= EDGES_M[-1]:
        below, above = list(p['f']), [0.0] * NB
    share = sum(below)
    pb, pa = copy_psd(p), copy_psd(p)
    pb['f'] = [x / share for x in below] if share > 0 else below
    pa['f'] = [x / (1 - share) for x in above] if share < 1 else above
    return share, pb, pa


def classify(p, grade):
    """Size-selective split with a grade-efficiency curve grade(d) = share of size d that goes to the coarse side (evaluated at the
    bin's geometric mid).  Returns (coarse share, psd coarse, psd fine)."""
    co = [x * min(1.0, max(0.0, grade(MID_M[i]))) for i, x in enumerate(p['f'])]
    fi = [x - c for x, c in zip(p['f'], co)]
    s = sum(co)
    pc, pf = copy_psd(p), copy_psd(p)
    pc['f'] = [x / s for x in co] if s > 0 else co
    pf['f'] = [x / (1 - s) for x in fi] if s < 1 else fi
    return s, pc, pf


def breakage_matrix(phi, gamma, beta):
    """b[i][j]: share of what breaks out of bin j that lands in bin i < j.  Austin's normalised cumulative breakage
    B(x) = phi (x/y)^gamma + (1 - phi) (x/y)^beta with y the lower edge of bin j (Austin, Klimpel and Luckie 1984: B_ij is taken at
    the top of the next finer interval, so all broken matter leaves bin j); what falls below the grid stays in bin 0."""
    b = [[0.0] * NB for _ in range(NB)]
    for j in range(1, NB):
        y = EDGES_M[j]

        def B(x):
            r = x / y
            return phi * r ** gamma + (1.0 - phi) * r ** beta
        for i in range(j):
            b[i][j] = B(EDGES_M[i + 1]) - (B(EDGES_M[i]) if i > 0 else 0.0)
    return b


_BCACHE = {}


def _expm(M):
    """exp(M) by scaling and squaring with a Taylor series (numpy)."""
    import numpy as np
    nrm = float(np.abs(M).sum(axis=0).max()) if M.size else 0.0
    s = max(0, int(math.ceil(math.log2(nrm / 0.25))) if nrm > 0.25 else 0)
    A = M / (2.0 ** s)
    E = np.eye(M.shape[0])
    T = np.eye(M.shape[0])
    for k in range(1, 18):
        T = T @ A / k
        E = E + T
        if float(np.abs(T).max()) < 1e-18:
            break
    for _ in range(s):
        E = E @ E
    return E


def apply_breakage(p, selection, t_s, phi=0.6, gamma=1.0, beta=4.0):
    """Population balance of batch grinding for t_s (module doc): w(t) = exp(t (b - I) diag(S)) w(0), exact for constant S
    (Reid 1965 solution, computed as a matrix exponential).  selection(d) -> 1/s at the bin's geometric mid."""
    import numpy as np
    key = (round(phi, 6), round(gamma, 6), round(beta, 6))
    if key not in _BCACHE:
        if len(_BCACHE) > 8:
            _BCACHE.clear()
        _BCACHE[key] = np.array(breakage_matrix(phi, gamma, beta))
    b = _BCACHE[key]
    Sv = np.array([max(0.0, selection(MID_M[i])) for i in range(NB)])
    Sv[0] = 0.0
    if t_s <= 0 or float(Sv.max()) <= 0:
        return copy_psd(p)
    A = (b - np.eye(NB)) * Sv[None, :]
    w = _expm(A * t_s) @ np.array(p['f'], dtype=float)
    w = np.clip(w, 0.0, None)
    q = copy_psd(p)
    t = float(w.sum())
    q['f'] = [float(x) / t for x in w] if t > 0 else [float(x) for x in w]
    return q


def fundamental_error(sample_kg, lot_kg, a, rho_a, rho_m, d95_m, g=GY_G_UNSIZED, f=GY_SHAPE_F, l=1.0):
    """Gy's relative standard deviation of the content a (mass fraction) of a species in a sample (module doc)."""
    if a <= 0 or a >= 1 or sample_kg <= 0:
        return 0.0
    c = (1.0 - a) / a * ((1.0 - a) * rho_a / 1000.0 + a * rho_m / 1000.0)          # g/cm3
    d = d95_m * 100.0                                                              # cm
    ms, ml = sample_kg * 1000.0, (lot_kg or float('inf')) * 1000.0
    var = max(0.0, 1.0 / ms - 1.0 / ml) * f * g * c * l * d ** 3
    return math.sqrt(var)


# ======================================================================== defaults
_DEFAULTS = {}


def default_psd(sid):
    """The PSD a species has when nothing processed it (module doc)."""
    if sid in _DEFAULTS:
        return copy_psd(_DEFAULTS[sid])
    sp = _species(sid) if sid else None
    if sp and sp.get('psd'):
        kind = sp['psd'][0]
        meta = dict(psi=sp.get('psi', CRYSTAL_PSI), origin='default: ' + sp.get('source', 'cited'))
        if kind == 'lognormal':
            p = lognormal(sp['psd'][1], sp['psd'][2], **meta)
        elif kind == 'rrsb':
            p = rrsb(sp['psd'][1], sp['psd'][2], **meta)
        else:
            p = msmpr(sp['psd'][1], **meta)
        if sp.get('form'):
            p['form'] = sp['form']
    else:
        p = msmpr(CRYSTAL_MMD_M, psi=CRYSTAL_PSI, origin='default: crystals (MSMPR gamma-4, mass median 50 um, stated)')
    _DEFAULTS[sid] = p
    return copy_psd(p)


# ======================================================================== the book of a container
def _book(c):
    return c.info.setdefault('powder', {})


def _undissolved(c, solid=None):
    if solid is None:
        _, solid, _ = c.phases()
    return solid


def sync(c, solid=None):
    """Make the book agree with the ledger's undissolved mass (module doc).  Cheap when the container has no entries."""
    bk = c.info.get('powder')
    if not bk:
        return
    solid = _undissolved(c, solid)
    for sid in list(bk):
        e = bk[sid]
        m = solid.get(sid, 0.0)
        t = e.get('kg', 0.0)
        if m <= TINY_KG:
            del bk[sid]
            continue
        if m > t * (1 + 1e-9) + TINY_KG:
            p = mix([(t, e), (m - t, default_psd(sid))])
            e['f'], e['psi'] = p['f'], p['psi']
        e['kg'] = m


def _entry(c, sid, solid=None):
    """(kg undissolved, psd) after sync; the default when there is no entry."""
    solid = _undissolved(c, solid)
    m = solid.get(sid, 0.0)
    e = (c.info.get('powder') or {}).get(sid)
    if e is None:
        return m, default_psd(sid)
    sync(c, solid)
    e = (c.info.get('powder') or {}).get(sid)
    return (m, copy_psd(e)) if e else (m, default_psd(sid))


def _peek(c, sid):
    """The PSD shape of sid in c as the book holds it now (copy), the default without an entry - no sync, no change to the book."""
    e = (c.info.get('powder') or {}).get(sid)
    return copy_psd(e) if e else default_psd(sid)


def get(c, sid, solid=None):
    """PSD of the undissolved part of sid in container c, with 'kg' (copy; the default when nothing processed it)."""
    m, p = _entry(c, sid, solid)
    p.pop('kg', None)
    p['kg'] = m
    return p


def solids(c, solid=None):
    """{sid: psd with 'kg'} of every undissolved species of c."""
    solid = _undissolved(c, solid)
    return {sid: get(c, sid, solid) for sid, kg in solid.items() if kg > TINY_KG}


def combined(c, basis='volume', solid=None, sids=None):
    """One PSD of all undissolved solids of c (what a laser-diffraction or sieve analysis sees): basis 'volume' weights each
    species by its volume (m/rho), 'mass' by its mass.  'kg' = total mass, 'parts' = {sid: kg}."""
    sol = solids(c, solid)
    if sids is not None:
        sol = {k: v for k, v in sol.items() if k in sids}
    parts = []
    for sid, p in sol.items():
        w = p['kg'] / (S.density(sid) or 1500.0) if basis == 'volume' else p['kg']
        parts.append((w, p))
    out = mix(parts) if parts else default_psd(None)
    out['kg'] = sum(p['kg'] for p in sol.values())
    out['parts'] = {sid: p['kg'] for sid, p in sol.items()}
    return out


def summary(c, sid=None, solid=None):
    """Numbers an instrument bridge needs: kg, d10/d50/d90, span, d32, d43, mode, external specific surface (m2/kg), sphericity,
    form, origin, packing (bulk / tapped density, porosity, Hausner) - of species sid, or of all solids together (sid None)."""
    if sid is None:
        p = combined(c, 'volume', solid)
        sol = p['parts']
        tot = sum(sol.values())
        rho = (tot / sum(kg / (S.density(s) or 1500.0) for s, kg in sol.items())) if tot > 0 else None
    else:
        p = get(c, sid, solid)
        rho = S.density(sid)
    out = {'kg': p['kg'], 'origin': p.get('origin', '')}
    out.update(stats(p))
    out['ssa_m2_kg'] = specific_surface(p, rho) if rho else None
    out['packing'] = packing(p, sid, rho)
    out['hist'] = list(p.get('hist', ()))
    return out


def set_psd(c, sid, p, origin=None, note=None, solid=None):
    """Give the undissolved sid in c the PSD p (a process made it).  Returns the kg it applies to."""
    solid = _undissolved(c, solid)
    m = solid.get(sid, 0.0)
    if m <= TINY_KG:
        (c.info.get('powder') or {}).pop(sid, None)
        return 0.0
    old = (c.info.get('powder') or {}).get(sid) or {}
    e = copy_psd(p)
    e.pop('parts', None)
    e['kg'] = m
    if origin:
        e['origin'] = origin
    hist = list(old.get('hist', ())) + list(p.get('hist', ()))
    if note:
        hist.append(note)
    e['hist'] = hist[-12:]
    _book(c)[sid] = e
    return m


def transform(c, sid, fn, note=None, solid=None):
    """Apply fn(psd) -> psd to the undissolved sid of c (milling, granulation growth, ...).  Returns the new psd."""
    p = get(c, sid, solid)
    q = fn(p)
    set_psd(c, sid, q, origin=q.get('origin') or p.get('origin'), note=note, solid=solid)
    return q


def add(c, sid, kg, p, note=None, now=None):
    """Put kg of solid sid with PSD p into c (ledger and book).  now (lab time): the contents count as freshly mixed then (a
    dispersion made or stirred up by a process: its settling clock starts now)."""
    if now is not None:
        c.info['mixed_until'] = max(c.info.get('mixed_until', -1e18), now)
    sync(c)
    e = (c.info.get('powder') or {}).get(sid)
    if e is None:
        m0, _ = _entry(c, sid)
        e0 = default_psd(sid)
        e0['kg'] = m0
    else:
        e0 = e
    c.add(sid, kg)
    q = mix([(e0.get('kg', 0.0), e0), (kg, p)]) if e0.get('kg', 0.0) > TINY_KG else copy_psd(p)
    q.pop('parts', None)
    q['kg'] = e0.get('kg', 0.0) + kg
    if note:
        q['hist'] = (list(q.get('hist', ())) + [note])[-12:]
    _book(c)[sid] = q
    return q


def take(c, sid, kg=None, select=None):
    """Take undissolved sid out of c: kg (all when None) of it, every size in proportion - or, with select = [share per bin],
    that share of each bin (kg ignored).  Ledger and book.  Returns (kg taken, psd of what was taken)."""
    m, p = _entry(c, sid)
    if m <= TINY_KG:
        return 0.0, p
    if select is not None:
        w = [x * min(1.0, max(0.0, s)) for x, s in zip(p['f'], select)]
        share = sum(w)
        kt = m * share
        q, rest = copy_psd(p), copy_psd(p)
        q['f'] = [x / share for x in w] if share > 0 else w
        r = [x - y for x, y in zip(p['f'], w)]
        rest['f'] = [x / (1 - share) for x in r] if share < 1 else r
    else:
        kt = m if kg is None else min(kg, m)
        q, rest = copy_psd(p), p
    if kt <= TINY_KG:
        return 0.0, q
    c.add(sid, -min(kt, c.masses.get(sid, 0.0)))
    left = m - kt
    if left > TINY_KG:
        rest = copy_psd(rest)
        rest['kg'] = left
        _book(c)[sid] = rest
    else:
        (c.info.get('powder') or {}).pop(sid, None)
    q.pop('kg', None)
    return kt, q


def transfer(src, dst, sid, kg=None, select=None, note=None):
    """Move undissolved sid from src to dst with its PSD (see take / add).  Returns kg moved."""
    kt, q = take(src, sid, kg, select)
    if kt > 0:
        add(dst, sid, kt, q, note=note)
    return kt


def clear(c):
    c.info.pop('powder', None)


# ======================================================================== carried by particles.sync / debit / credit
SPECIMEN_KEY = '__specimen__'          # a pressed pellet / fused bead moving as one piece (debit / credit)
SPECIMEN_WHOLE = 0.9                    # share of a specimen's solid a transfer must take to move it as one piece (stated: a spatula
                                        # lifts a pellet or bead whole; crumbs left behind are no specimen)


def specimen(c):
    """The pressed pellet or fused bead in c (dict, see make_specimen), or None."""
    return c.info.get('specimen')


def make_specimen(c, kind, **info):
    """Mark the solid in c as one specimen: kind 'pellet' (pressed powder, e.g. KBr for IR, pressed powder for XRF) or 'bead'
    (fused glass bead for XRF).  info: diameter_m, thickness_m, relative_density, matrix (sid of KBr / flux), sample_kg {sid: kg},
    made_by (instrument id), made_at_s, ... (free keys; readers use .get)."""
    _, solid, _ = c.phases()
    d = dict(info)
    d['kind'] = kind
    d['solid_kg'] = sum(solid.values())
    c.info['specimen'] = d
    return d


def _debit_specimen(c, parcel, out):
    sp = c.info.get('specimen')
    if not sp:
        return
    tot = sp.get('solid_kg') or 0.0
    took = sum(kg for sid, kg in parcel.items() if kg > 0)
    if tot > 0 and took >= SPECIMEN_WHOLE * tot:
        out[SPECIMEN_KEY] = dict(sp)
    c.info.pop('specimen', None)            # what stays behind is crumbs (or nothing)


def debit(c, parcel):
    """For particles.debit: the PSD entries of the undissolved species of a parcel the ledger already gave up (c was synced
    before the take).  Returns {sid: psd with 'kg'} (empty for species without an entry: the receiver's lazy sync gives them the
    default), plus SPECIMEN_KEY when a pellet / bead moves whole."""
    out = {}
    _debit_specimen(c, parcel, out)
    bk = c.info.get('powder')
    if not bk:
        return out
    for sid, kg in parcel.items():
        e = bk.get(sid)
        if not e or kg <= 0:
            continue
        t = e.get('kg', 0.0)
        k = min(kg, t)
        if k <= TINY_KG:
            continue
        q = copy_psd(e)
        q['kg'] = k
        out[sid] = q
        e['kg'] = t - k
        if e['kg'] <= TINY_KG:
            del bk[sid]
    return out


def credit(c, entries):
    """For particles.credit: book {sid: psd with 'kg'} into c (after the ledger put)."""
    if not entries:
        return
    if SPECIMEN_KEY in entries:
        sp = dict(entries[SPECIMEN_KEY])
        _, solid, _ = c.phases()
        sp['solid_kg'] = sum(solid.values())
        c.info['specimen'] = sp
        entries = {k: v for k, v in entries.items() if k != SPECIMEN_KEY}
    bk = _book(c)
    for sid, q in entries.items():
        k = q.get('kg', 0.0)
        if k <= 0:
            continue
        e = bk.get(sid)
        if e is None:
            n = copy_psd(q)
            n['kg'] = k
            bk[sid] = n
        else:
            p = mix([(e.get('kg', 0.0), e), (k, q)])
            p.pop('parts', None)
            p['kg'] = e.get('kg', 0.0) + k
            bk[sid] = p


def merge_entries(a, b):
    out = {sid: (dict(q) if sid == SPECIMEN_KEY else copy_psd(q)) for sid, q in (a or {}).items()}
    for sid, q in (b or {}).items():
        if sid == SPECIMEN_KEY:
            out[sid] = dict(q)
        elif sid in out:
            p = mix([(out[sid].get('kg', 0.0), out[sid]), (q.get('kg', 0.0), q)])
            p['kg'] = out[sid].get('kg', 0.0) + q.get('kg', 0.0)
            out[sid] = p
        else:
            out[sid] = copy_psd(q)
    return out


# ======================================================================== pressed pellets (KBr discs for IR; pressed powder)
# Specac Advanced Solid Pack user manual 2i-01160 (local copy references/manuals/specac_atlasmanual, never published), p.38-41:
# 13 mm die, 2-4 mg sample in 175-225 mg KBr, 0.1-2 % sample "perfectly adequate"; typical load 7 t, maximum 10 t; hold 10-15 s;
# faults: "not clear - damp or insufficient pressure", "opaque spots - large particles which do not vitrify: sieve, re-grind",
# "cloudy - insufficient evacuation"; the holder GS03410 takes pellets up to 3 mm thick (p.44).
HALIDE_MATRIX = ('potassium_bromide', 'potassium_chloride', 'sodium_chloride')
P_Y_HALIDE_PA = 144e6            # Heckel mean yield pressure (stated: calibrated so that a tapped KBr powder (relative density 0.637,
                                 # Scott and Kilgour dense random packing) reaches 0.99 at the manual's typical 7 t on the 13 mm die,
                                 # 517 MPa: ln(1/0.01) = 517/P_y + ln(1/0.363)); Heckel, Trans. Metall. Soc. AIME 221 (1961) 671, 1001
P_Y_OTHER_PA = 300e6             # stated: a less plastic solid (pressed powder pellet without binder)
D_CLEAR = 0.99                   # stated: glassy (manual: 'the desired glassy quality') above it ...
D_OPAQUE = 0.90                  # ... opaque below it, linear in between (baseline transmittance)
NO_VACUUM_T = 0.6                # stated: pressed without evacuation the disc is cloudy (manual fault table) - transmittance factor
SAMPLE_SCATTER_M = 5e-6          # stated: sample particles above ~5 um (larger than the IR wavelengths 2.5-25 um / 2) scatter
                                 # (Christiansen effect): transmittance x exp(-(d90 - 5 um) / 10 um) above it
MATRIX_COARSE_M = 100e-6         # stated: KBr grains above ~100 um do not vitrify (manual: opaque spots) - x0.7
A_REF_KG_M2 = 3e-6 / (math.pi * 0.0065 ** 2)   # stated: 3 mg of sample in a 13 mm disc (the middle of 2-4 mg) gives the IR
                                               # template's default strongest band absorbance 1.0
T_USABLE = 0.3                   # stated: below this baseline transmittance no usable spectrum


def heckel_density(P_pa, D0, P_y):
    """Relative density of a compact at pressure P from the Heckel equation ln(1/(1 - D)) = P/P_y + ln(1/(1 - D0))."""
    if P_pa <= 0:
        return D0
    return 1.0 - (1.0 - D0) * math.exp(-P_pa / P_y)


def pellet_quality(c, max_force_N, diameter_m, evacuated, hold_s, matrix=None):
    """The disc the solid of c becomes when pressed at max_force_N in a die of diameter_m (module doc above): dict with
    relative_density, thickness_m, baseline_transmittance, sample_fraction, sample_kg, matrix, matrix_kg, faults (list)."""
    _, solid, _ = c.phases()
    tot = sum(solid.values())
    if tot <= 0:
        return None
    if matrix is None:
        main = max(solid, key=solid.get)
        matrix = main if main in HALIDE_MATRIX else None
    area = math.pi * diameter_m ** 2 / 4.0
    P = max_force_N / area
    comb = combined(c, 'volume', solid)
    D0 = 1.0 - packing(comb, matrix)['tapped_porosity']
    P_y = P_Y_HALIDE_PA if matrix in HALIDE_MATRIX else P_Y_OTHER_PA
    D = heckel_density(P, D0, P_y)
    if hold_s < 5.0:
        D = D0 + (D - D0) * (0.9 + 0.02 * hold_s)        # stated: a load held under 5 s does not settle fully (manual: 10-15 s)
    vol_solid = sum(kg / (S.density(sid) or 2000.0) for sid, kg in solid.items())
    thick = vol_solid / D / area
    faults = []
    T = min(1.0, max(0.0, (D - D_OPAQUE) / (D_CLEAR - D_OPAQUE)))
    if D < D_CLEAR - 1e-9:
        faults.append('not fully glassy (load too low)')
    if not evacuated:
        T *= NO_VACUUM_T
        faults.append('cloudy (pressed without evacuation)')
    sample = {sid: kg for sid, kg in solid.items() if sid != matrix}
    skg = sum(sample.values())
    if skg > 0:
        d90s = max(quantile(get(c, sid, solid), 0.9) for sid in sample)
        if d90s > SAMPLE_SCATTER_M:
            T *= math.exp(-(d90s - SAMPLE_SCATTER_M) / 10e-6)
            faults.append('sample particles too coarse (scattering): d90 %.0f um' % (d90s * 1e6))
    else:
        d90s = None
    if matrix:
        d90m = quantile(get(c, matrix, solid), 0.9)
        if d90m > MATRIX_COARSE_M:
            T *= 0.7
            faults.append('opaque spots (coarse %s grains)' % matrix)
    frac = skg / tot if tot > 0 else 0.0
    if matrix and frac > 0.02:
        faults.append('too much sample (> 2 %)')
    if matrix and 0 < frac < 0.001:
        faults.append('too little sample (< 0.1 %)')
    return {'relative_density': D, 'pressure_Pa': P, 'thickness_m': thick, 'baseline_transmittance': T, 'sample_fraction': frac,
            'sample_kg': sample, 'sample_d90_m': d90s, 'matrix': matrix, 'matrix_kg': solid.get(matrix, 0.0) if matrix else 0.0,
            'evacuated': bool(evacuated), 'hold_s': hold_s, 'max_force_N': max_force_N, 'faults': faults}


def pellet_ir(c):
    """What a transmission IR measurement of the KBr disc in c sees (for the FT-IR bridge): {'usable', 'substance_id' (main
    non-matrix species), 'peak_absorbance' (template scale: 1.0 = 3 mg in a 13 mm disc, max 3), 'baseline_transmittance', 'faults',
    'note'}; None when c holds no pressed disc."""
    sp = specimen(c)
    if not sp or sp.get('kind') != 'pellet':
        return None
    _, solid, _ = c.phases()
    matrix = sp.get('matrix')
    sample = {sid: kg for sid, kg in solid.items() if sid != matrix}
    T = float(sp.get('baseline_transmittance') or 0.0)
    out = {'baseline_transmittance': T, 'faults': list(sp.get('faults') or ()), 'substance_id': None, 'peak_absorbance': 0.0}
    if not sample:
        out.update(usable=False, note='a disc of pure %s: no sample bands' % matrix)
        return out
    main = max(sample, key=sample.get)
    area = math.pi * (sp.get('diameter_m') or 0.013) ** 2 / 4.0
    A = sample[main] / area / A_REF_KG_M2
    out.update(substance_id=main, peak_absorbance=min(3.0, A))
    if T < T_USABLE:
        out.update(usable=False, note='the disc transmits too little light for a spectrum (%s)' % '; '.join(out['faults']))
    elif A < 0.02:
        out.update(usable=False, note='too little sample in the disc: the bands are lost in the noise')
    else:
        out.update(usable=True, note='bands saturate (too much sample)' if A > 2.0 else '')
    return out


def move_specimen(src, dst):
    """Move a whole pellet / bead (every solid of src with its PSD, and the specimen record) into dst.  Returns kg moved."""
    sp = specimen(src)
    _, solid, _ = src.phases()
    moved = 0.0
    for sid in list(solid):
        moved += transfer(src, dst, sid)
    src.info.pop('specimen', None)
    if sp:
        d = dict(sp)
        d['solid_kg'] = moved
        dst.info['specimen'] = d
    return moved


# ======================================================================== a spatula portion of a powder mixture (Gy)
SEGREGATION_FACTOR = 1.0         # stated: a free-flowing lot of particles of different sizes adds a grouping-and-segregation error of
                                 # the same size as the fundamental error (Gy: GSE is of the order of FSE for a segregating lot; pouring
                                 # and shaking such a mixture segregate it by percolation - shaking does not mix it)
FREE_FLOWING_M = 100e-6          # stated: d50 above it (no cohesion)
SIZE_CONTRAST = 1.3              # stated: d50 ratio between the species above which percolation segregates them


def rng(world, tag, key=None):
    """A random stream of its own for the powder models (tag: 'portion', 'divider', ...; key: what is sampled, e.g. the source
    container and the lab time), seeded from the world's seed - the world's main stream (world.rng: pours, pipetting, spatula) is
    never drawn from here.  With a key every (tag, key) gets its own stream: tasks that share the world seed but sample other lots
    (other ids) or at other times draw differently."""
    import random
    streams = world.__dict__.setdefault('_powder_rngs', {})
    k = (tag, key)
    if k not in streams:
        seed = (getattr(world, 'spec', None) or {}).get('seed', 0)
        streams[k] = random.Random('%s:powder:%s:%s' % (seed, tag, key) if key is not None else '%s:powder:%s' % (seed, tag))
    return streams[k]


def portion_error(world, src, parcel):
    """A spatula portion of a powder mixture does not have the lot's composition: each undissolved species' share in the portion
    scatters with Gy's fundamental error (powder.fundamental_error, d95 of that species, its mass fraction a in the solid) - plus the
    grouping and segregation error of a free-flowing mixture of different sizes (SEGREGATION_FACTOR).  The difference moves between parcel and src (ledger), total portion mass kept.  Called on a scrape --mass
    portion (robot.scrape hook); returns {sid: kg moved into the parcel (negative: out)}."""
    if not parcel:
        return {}
    _, solid, _ = src.phases()
    sol_p = {sid: kg for sid, kg in parcel.items() if kg > 0 and (sid in solid or S.ledger_phase(sid, src.temperature_K) == 'solid')}
    if len(sol_p) < 2:
        return {}
    ms = sum(sol_p.values())
    lot = sum(solid.values()) + ms
    rho = {sid: S.density(sid) or 2000.0 for sid in sol_p}
    seg = 0.0
    # read the shapes WITHOUT syncing - the ledger take of this portion is already done and debit() books it out of
    # the (pre-take) book next; a sync here would book it out twice and refill the gap with the default PSD
    psds = {sid: _peek(src, sid) for sid in sol_p}
    sizes = [d50(p) for p in psds.values()]
    if min(sizes) >= FREE_FLOWING_M and max(sizes) / min(sizes) >= SIZE_CONTRAST:
        seg = SEGREGATION_FACTOR
    want = {}
    r = rng(world, 'portion', '%s@%.1f' % (src.id, world.backend.now()))
    for sid, kg in sol_p.items():
        a = kg / ms
        others = [o for o in sol_p if o != sid]
        rho_m = sum(rho[o] * sol_p[o] for o in others) / sum(sol_p[o] for o in others)
        sd = fundamental_error(ms, lot, a, rho[sid], rho_m, quantile(psds[sid], 0.95)) * math.sqrt(1.0 + seg)
        want[sid] = kg * max(0.0, 1.0 + r.gauss(0.0, sd))
    scale = ms / (sum(want.values()) or ms)
    moved = {}
    for sid, kg in sol_p.items():
        new = want[sid] * scale
        d = new - kg
        if d > 0:
            d = min(d, src.masses.get(sid, 0.0))
        if abs(d) <= 1e-18:
            continue
        src.add(sid, -d)
        parcel[sid] = kg + d
        moved[sid] = d
    return moved


# ======================================================================== dispersions
NEVER_MIXED = -1e17         # mixed_until / settle_from at or below this: the container was never stirred in this lab


def _settling(c, now, liquid):
    """(t_still s, rho_f, mu, H m) of c's liquid for the Stokes settling of its solids, or None without liquid."""
    from . import particles as P
    vl = sum(kg / (S.density(s_) or 1000.0) for s_, kg in liquid.items())
    if vl <= 0:
        return None
    last = max(c.info.get('mixed_until', -1e18), c.info.get('settle_from', -1e18))
    if last <= NEVER_MIXED:
        last = 0.0          # a3size P2: never stirred in this lab = set out mixed at the start of the lab clock (stated): its settling
                            # clock runs from lab time 0, not from minus infinity (a sol made up before the day is no clear water)
    t_still = now - last
    rho_f, mu = P.liquid_props(liquid, c.temperature_K)
    return t_still, rho_f, mu, P.liquid_height(c, vl)


def suspended_shares(c, sid, p, now, liquid=None, settle=None):
    """Per-bin share of solid sid (PSD p) still suspended in c's liquid: 1 while mixed, else max(0, 1 - v t / H) with the Stokes
    velocity of the bin (volume-equivalent diameter x sqrt(sphericity), stated drag correction) - particles.suspended_share bin by
    bin; [0...] without liquid."""
    from . import particles as P
    if settle is None:
        if liquid is None:
            liquid, _, _ = c.phases()
        settle = _settling(c, now, liquid)
    if settle is None:
        return [0.0] * NB
    t_still, rho_f, mu, H = settle
    if t_still <= 0:
        return [1.0] * NB
    rho_p = S.density(sid) or 2000.0
    k = (p.get('psi') or 1.0) ** 0.5
    out = []
    for i in range(NB):
        d = MID_M[i]
        # Brownian sedimentation equilibrium (Perrin): a particle whose sedimentation length kT / (drho g V) exceeds the liquid height
        # stays dispersed through it for good (colloids, nanoparticles); else it settles at its Stokes velocity
        drho = abs(rho_p - rho_f)
        if drho <= 0 or KB * c.temperature_K / (drho * G * math.pi / 6.0 * d ** 3) >= H:
            out.append(1.0)
            continue
        out.append(max(0.0, 1.0 - P.stokes_velocity(d * k, rho_p, rho_f, mu) * t_still / H))
    return out


def suspended(c, now, solid=None, liquid=None):
    """{sid: psd of the part still suspended in c's liquid, with 'kg'} (Stokes per bin on the settling clock; module doc).  Empty
    when c holds no liquid."""
    if liquid is None or solid is None:
        liquid, solid, _ = c.phases()
    settle = _settling(c, now, liquid)
    if settle is None:
        return {}
    out = {}
    for sid, kg in solid.items():
        if kg <= TINY_KG:
            continue
        p = get(c, sid, solid)
        share = suspended_shares(c, sid, p, now, settle=settle)
        w = [x * s_ for x, s_ in zip(p['f'], share)]
        tot = sum(w)
        if tot <= 0:
            continue
        q = copy_psd(p)
        q['f'] = [x / tot for x in w]
        q['kg'] = kg * tot
        out[sid] = q
    return out


def carried(c, liquid_share, now, solid=None, liquid=None):
    """{sid: [share per bin]} of the dispersed solids a liquid taken off c carries (a pipetting, a pour off a standing vessel):
    liquid_share (the share of the liquid taken) x the bin's suspended share (1 while mixed).  Only species with a PSD a process or a
    task gave them (an entry in the powder book, origin not 'default') and not particles.TRACKED (particles.py moves those): crystals
    with the default size keep the world's decanting rule (robot.DECANT_FINES_SHARE), so existing transfers do not change."""
    bk = c.info.get('powder')
    if not bk or liquid_share <= 0:
        return {}
    from . import particles as P
    if liquid is None or solid is None:
        liquid, solid, _ = c.phases()
    settle = _settling(c, now, liquid)
    if settle is None:
        return {}
    out = {}
    for sid, e in bk.items():
        if sid in P.TRACKED or solid.get(sid, 0.0) <= TINY_KG or str(e.get('origin', '')).startswith('default'):
            continue
        p = get(c, sid, solid)
        sh = suspended_shares(c, sid, p, now, settle=settle)
        sel = [min(1.0, liquid_share) * x for x in sh]
        if any(x > 0 for x in sel):
            out[sid] = sel
    return out


def take_carried(c, selects):
    """Take the parcels of carried() out of c (ledger and book).  Returns ({sid: kg}, {sid: psd with 'kg'}) - the second for
    particles.credit (POWDER_KEY) in the receiver."""
    kgs, psds = {}, {}
    for sid, sel in selects.items():
        kt, q = take(c, sid, select=sel)
        if kt > TINY_KG:
            q = copy_psd(q)
            q['kg'] = kt
            kgs[sid] = kt
            psds[sid] = q
    return kgs, psds


def number_per_bin(p, kg, rho_kg_m3):
    """Number of particles per bin of kg of a solid with PSD p (volume-equivalent spheres)."""
    return [kg * x * 6.0 * inv3 / (math.pi * rho_kg_m3) for x, inv3 in zip(p['f'], INV_D3)]


def report(c):
    """{sid: summary} for an evaluator / a test."""
    _, solid, _ = c.phases()
    return {sid: summary(c, sid, solid) for sid in solid}
