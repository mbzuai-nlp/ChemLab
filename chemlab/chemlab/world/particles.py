"""Particle sizes in filtration and decanting: which undissolved solid a filter holds
back, by particle size and filter medium, and which part of it a liquid poured off a settled solid carries.

Size classes.  Every undissolved species has a mass distribution over size classes:
* default - crystals from a crystallization or precipitation, salts, sand, silica gel: one class 'crystal' of CRYSTAL_M
  (assumption, the same value as workup.CAKE_PARTICLE_M: lab crystals are tens to hundreds of um; no size is measured per
  product).  Every filter medium of the world holds them back;
* palladium (palladium black): the classes of CLASS_EDGES_M (0.45 / 1 / 2.5 / 6 / 11 / 25 um, so that the ratings of the
  media in the catalog fall on class edges), with the mass shares of a log-normal distribution whose surface-volume (Sauter)
  mean is the Fisher sub-sieve size of a commercial palladium black - Johnson Matthey palladium black: "particle size
  0.4-1.0 um (FSSS)", specific surface area 1-5 m2/g, Pd >= 99.0 % (matthey.com, Precious metal chemicals > Palladium blacks,
  accessed 2026-10-27); the FSSS number is the surface-volume mean diameter of the powder (ASTM B330, air-permeability method:
  d = 6 / (rho S_v)).  The mass-median diameter follows from Hatch and Choate (J. Franklin Inst. 207 (1929) 369):
  MMD = d32 exp(0.5 ln^2 sigma_g).  The geometric standard deviation PD_SIGMA_G = 2.0 is an assumption (no measured size
  distribution of a palladium black was found; 1.5-2.5 is the usual spread of precipitated metal powders).  So a palladium
  black is mostly sub-micron to a few micron: it runs through a qualitative paper (11 um) almost entirely;
* Celite 545 (``celite_545``): one class 'filter_aid', held back by the paper (assumption: the few fines of the coarse grade -
  at most 30 % is retained on a 150 mesh screen, Thermo Scientific certificate of analysis, cat. 34967 - are held by the pad
  itself once it has formed; laying the pad and pulling the first liquid through is the usual practice).

Tracking.  Only species with more than one class are tracked (``TRACKED``): a container keeps the kg per class in
info['psd'] {sid: {class: kg}} (the book) and the part of it that lies deposited in a filter bed in info['psd_dep'].  The book
follows the ledger (``sync``): matter that came in by a path that does not carry classes (a dosing head, a reaction) gets the
species' own distribution, matter that left by such a path leaves every class in proportion.  The robot's pours, pipettings
and spatula transfers and the filtrate of a Büchner funnel carry their classes (``debit`` / ``take_classes`` / ``credit``), so
fines that ran through a paper once are still fines in the filtrate: a second pass through the same kind of paper holds
nothing more back (the retention is a property of the medium, not of how often the liquid is poured through it).

Media (``penetration``):
* filter paper and membrane (surface filters): a class passes when its representative diameter is below the medium's rating,
  else it is held back.  Whatman Grade 1: 11 um particle retention in liquid at 98 % efficiency (Cytiva data sheet; catalog
  labware.whatman_grade1_filter_55mm); Whatman NL 17 polyamide membrane: 0.45 um pore size (labware.whatman_nl17_membrane_50mm);
* a bed of solid on the paper - a Celite pad or a cake of crystals - is a depth filter: clean-bed filtration, Yao, Habibian
  and O'Melia, Environ. Sci. Technol. 5 (1971) 1105: the share of a class that passes a bed of depth L is exp(-lambda L),
  lambda = 1.5 (1 - eps) alpha eta / d_c, with the single-collector efficiency eta = 4.04 Pe^(-2/3) (diffusion) +
  1.5 (d_p/d_c)^2 (interception) + (rho_p - rho_f) g d_p^2 / (18 mu U) (sedimentation), Pe = U d_c / D, D = kT / (3 pi mu d_p),
  U the approach velocity of the filtrate.  alpha = ATTACHMENT_EFFICIENCY = 1 (assumption: favourable deposition, no energy
  barrier; no measured value for a metal black on diatomite).  The Celite collector diameter is the Kozeny-Carman diameter of
  the pad from its measured permeability and porosity (Thermo Scientific Celite 545, cat. 34967, certificate of analysis lot
  A0469075: permeability 4.1 Darcy, wet density 437 g/L; true density 2.36 g/cm3, Merck Celite 545 1.02693 catalogue page),
  d_KC = sqrt(180 k (1 - eps)^2 / eps^3) = 6.8 um with eps = 1 - 437/2360 = 0.815; a cake of crystals uses CRYSTAL_M and
  workup.CAKE_POROSITY.  A thicker pad and a slower filtrate hold back more; sub-micron palladium is the most penetrating size
  (diffusion and interception are both weak there).

Host rule (``held``; assumption, reason stated).  In a liquid that is mainly water, the free classes of a metal black
(HOST_SPECIES) are held in an undissolved organic solid present in at least HOST_MIN_RATIO times their mass: they filter and
pour as that solid does.  Reason: a palladium black stirred with an organic product in water ends up in the product - the
product is molten at the reaction temperature (biphenyl melts at 69 C) and particles that touch a melt droplet stay at its
surface (the trapping energy pi r^2 gamma (1 - |cos theta|)^2 is many kT for um particles, Binks, Curr. Opin. Colloid
Interface Sci. 7 (2002) 21), and in the salty aqueous mixture fine particles coagulate; a crude product of a Pd-catalysed
coupling in water is grey and is freed from the metal only after it is dissolved (then filtered through Celite).  No measured
share was found: the rule holds all of it.  In a mainly organic liquid, or once the organic solid has dissolved, the classes are
free and filter by their own size.

Settling (``suspended_share``): a free class in a liquid left standing settles at its Stokes velocity
v = (rho_p - rho_f) g d^2 / (18 mu); after a time t the share still in suspension is max(0, 1 - v t / H), H the liquid height
(dilute suspension, no hindered settling, Brownian motion ignored).  A pour off a settled container carries that share of each
free class in proportion to the liquid poured (the crystals keep the world's decanting rule: robot.DECANT_FINES_SHARE).
"""
import math

from . import substances as S

KB = 1.380649e-23
G = 9.80665
DARCY_M2 = 9.869233e-13

CRYSTAL_M = 50e-6                       # = workup.CAKE_PARTICLE_M (assumption, see module doc)
CRYSTAL_POROSITY = 0.4                  # = workup.CAKE_POROSITY (assumption)
CLASS_EDGES_M = (0.45e-6, 1.0e-6, 2.5e-6, 6.0e-6, 11e-6, 25e-6)
ATTACHMENT_EFFICIENCY = 1.0             # Yao alpha (assumption: favourable deposition)
ETA_MAX = 1.0

PD_BLACK_FSSS_M = 0.7e-6                # Johnson Matthey palladium black: 0.4-1.0 um (FSSS), the middle of the range
PD_SIGMA_G = 2.0                        # assumption (module doc)

HOST_SPECIES = ('palladium',)
HOST_MIN_RATIO = 10.0                   # assumption: an organic solid at least 10 x the mass of the fines holds them (5 mg Pd in
                                        # 0.75 g biphenyl is 140 x); below that there is too little of it to take them up

FILTER_AIDS = {
    'celite_545': {
        'product': 'Thermo Scientific Chemicals (Acros Organics) Celite 545, cat. 34967 (500 g: 349675000)',
        'permeability_m2': 4.1 * DARCY_M2,          # CoA lot A0469075 (spec 2.6-6.5 Darcy; lot A0410984: 4.08)
        'wet_density_kg_m3': 437.0,                 # CoA lot A0469075 (spec 255-478 g/L): dry filter aid per volume of wet cake
        'true_density_kg_m3': 2360.0,               # Merck Celite 545 (1.02693) catalogue: density 2.36 g/cm3 (20 C)
    },
}


def _phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _class_names():
    e = [x * 1e6 for x in CLASS_EDGES_M]
    names = ['<%gum' % e[0]] + ['%g-%gum' % (a, b) for a, b in zip(e, e[1:])] + ['>%gum' % e[-1]]
    reps = [CLASS_EDGES_M[0] / 1.5] + [math.sqrt(a * b) for a, b in zip(CLASS_EDGES_M, CLASS_EDGES_M[1:])] + [CLASS_EDGES_M[-1] * 1.5]
    return names, reps


CLASS_NAMES, CLASS_D_M = _class_names()


def lognormal_shares(d32_m, sigma_g):
    """Mass shares over the classes of CLASS_EDGES_M of a log-normal distribution with Sauter diameter d32 (Hatch-Choate)."""
    ls = math.log(sigma_g)
    mmd = d32_m * math.exp(0.5 * ls * ls)
    cdf = [0.0] + [_phi(math.log(e / mmd) / ls) for e in CLASS_EDGES_M] + [1.0]
    return [b - a for a, b in zip(cdf, cdf[1:])]


def _distributions():
    pd = lognormal_shares(PD_BLACK_FSSS_M, PD_SIGMA_G)
    return {'palladium': tuple((n, s, d) for n, s, d in zip(CLASS_NAMES, pd, CLASS_D_M) if s > 1e-12)}


DISTRIBUTIONS = _distributions()
TRACKED = tuple(DISTRIBUTIONS)


def classes_of(sid):
    """((class, mass share, representative diameter m), ...) of species sid."""
    if sid in DISTRIBUTIONS:
        return DISTRIBUTIONS[sid]
    if sid in FILTER_AIDS:
        return (('filter_aid', 1.0, CRYSTAL_M),)
    return (('crystal', 1.0, CRYSTAL_M),)


def class_diameter(sid, cls):
    for n, _, d in classes_of(sid):
        if n == cls:
            return d
    return CRYSTAL_M


def is_tracked(sid):
    return sid in DISTRIBUTIONS


# ======================================================================== the book of classes in a container
def _has_tracked(c):
    return bool(c.info.get('psd')) or any(s in c.masses for s in TRACKED)


def sync(c, solid=None):
    """Make c.info['psd'] agree with the ledger's undissolved mass of each tracked species (module doc); round 5 (powder): the
    container's powder book (world/powder.py) too."""
    if c.info.get('powder'):
        if solid is None:
            _, solid, _ = c.phases()
        _powder().sync(c, solid)
    if not _has_tracked(c):
        return
    if solid is None:
        _, solid, _ = c.phases()
    bk = c.info.setdefault('psd', {})
    dep = c.info.setdefault('psd_dep', {})
    for sid in set(bk) | {s for s in TRACKED if solid.get(s, 0.0) > 0}:
        m = solid.get(sid, 0.0)
        cl = bk.setdefault(sid, {})
        t = sum(cl.values())
        if m <= 1e-18:
            bk.pop(sid, None)
            dep.pop(sid, None)
            continue
        if m > t + 1e-15 + 1e-9 * t:
            for n, share, _ in classes_of(sid):
                cl[n] = cl.get(n, 0.0) + (m - t) * share
        elif m < t - 1e-15 - 1e-9 * t:
            r = m / t
            for n in cl:
                cl[n] *= r
            for n in (dep.get(sid) or {}):
                dep[sid][n] *= r
        for n in list((dep.get(sid) or {})):
            dep[sid][n] = min(dep[sid][n], cl.get(n, 0.0))


def clear(c):
    c.info.pop('psd', None)
    c.info.pop('psd_dep', None)
    c.info.pop('powder', None)          # the PSD book goes with the solid


POWDER_KEY = '__powder__'               # the PSD entries a parcel carries ride in the classes dict under this key


def _powder():
    from . import powder
    return powder


def book(c, sid):
    return dict((c.info.get('psd') or {}).get(sid) or {})


def deposited(c, sid):
    return dict((c.info.get('psd_dep') or {}).get(sid) or {})


def debit(c, parcel):
    """Book out of c the tracked species of a parcel the ledger already gave up, every class (and its deposited part) in
    proportion; c's book was synced before the ledger take.  Returns {sid: {class: kg}}; round 5 (powder): plus
    {POWDER_KEY: {sid: psd with 'kg'}} for species with a PSD entry (world/powder.py), booked into the receiver by credit."""
    out = {}
    pw = _powder().debit(c, parcel) if c.info.get('powder') else None
    if pw:
        out[POWDER_KEY] = pw
    bk = c.info.get('psd') or {}
    dep = c.info.get('psd_dep') or {}
    for sid, kg in parcel.items():
        if sid not in bk or kg <= 0:
            continue
        t = sum(bk[sid].values())
        if t <= 0:
            continue
        r = min(1.0, kg / t)
        out[sid] = {n: v * r for n, v in bk[sid].items()}
        for n in bk[sid]:
            bk[sid][n] *= (1.0 - r)
        for n in (dep.get(sid) or {}):
            dep[sid][n] *= (1.0 - r)
    return out


def take_classes(c, sid, want):
    """Take {class: kg} of tracked species sid out of c (ledger and book; suspended part only).  Returns what was taken."""
    bk = (c.info.get('psd') or {}).get(sid) or {}
    dep = (c.info.get('psd_dep') or {}).get(sid) or {}
    got = {}
    for n, kg in want.items():
        k = min(kg, bk.get(n, 0.0) - dep.get(n, 0.0), c.masses.get(sid, 0.0) - sum(got.values()))
        if k > 0:
            got[n] = k
            bk[n] -= k
    tot = sum(got.values())
    if tot > 0:
        c.add(sid, -tot)
    return got


def credit(c, classes):
    """Book classes {sid: {class: kg}} into c (call after c's book was synced and the ledger put was made)."""
    if not classes:
        return
    if POWDER_KEY in classes:
        _powder().credit(c, classes[POWDER_KEY])
        classes = {k: v for k, v in classes.items() if k != POWDER_KEY}
        if not classes:
            return
    bk = c.info.setdefault('psd', {})
    c.info.setdefault('psd_dep', {})
    for sid, cl in classes.items():
        d = bk.setdefault(sid, {})
        for n, kg in cl.items():
            d[n] = d.get(n, 0.0) + kg


def carry_dispersed(src, share, now):
    """the dispersed solids (a sol, a suspension of a milled powder, nanoparticles) a liquid taken off
    src carries: powder.carried + take_carried.  Returns (parcel {sid: kg} to add, classes {POWDER_KEY: {sid: psd}} to merge).
    Nothing for crystals of the default size (the world's decanting rule stays) or the tracked metal blacks (carried_by_liquid)."""
    try:
        pw = _powder()
        sel = pw.carried(src, share, now)
        if not sel:
            return {}, {}
        kgs, psds = pw.take_carried(src, sel)
        return kgs, ({POWDER_KEY: psds} if psds else {})
    except Exception:                       # noqa: BLE001 - never break a transfer over the dispersion model
        return {}, {}


def portion(world, src, parcel):
    """a spatula portion of a powder mixture scatters in composition (powder.portion_error: Gy's fundamental
    error + segregation of an unmixed lot).  Call after the ledger take of a scrape --mass portion, before debit."""
    try:
        return _powder().portion_error(world, src, parcel)
    except Exception:                       # noqa: BLE001 - never break a transfer over the sampling model
        return {}


def merge(a, b):
    out = {sid: dict(cl) for sid, cl in (a or {}).items() if sid != POWDER_KEY}
    if POWDER_KEY in (a or {}) or POWDER_KEY in (b or {}):
        out[POWDER_KEY] = _powder().merge_entries((a or {}).get(POWDER_KEY), (b or {}).get(POWDER_KEY))
    for sid, cl in (b or {}).items():
        if sid == POWDER_KEY:
            continue
        d = out.setdefault(sid, {})
        for n, kg in cl.items():
            d[n] = d.get(n, 0.0) + kg
    return out


# ======================================================================== host rule, settling
def held(liquid, solid):
    """Are the free classes of the metal blacks held in an undissolved organic solid (mainly-water liquid; module doc)?"""
    from .ledger import is_organic
    tot = sum(liquid.values())
    if tot <= 0 or liquid.get('water', 0.0) <= 0.5 * tot:
        return False
    fines = sum(solid.get(s, 0.0) for s in HOST_SPECIES)
    if fines <= 0:
        return False
    org = sum(m for s, m in solid.items() if s not in TRACKED and s not in FILTER_AIDS and is_organic(s))
    return org >= HOST_MIN_RATIO * fines


def liquid_props(liquid, T):
    """(density kg/m3, viscosity Pa s) of a liquid phase (workup's mass-weighted viscosity)."""
    from .workup import viscosity
    m = sum(liquid.values())
    v = sum(kg / (S.density(sid) or 1000.0) for sid, kg in liquid.items())
    return (m / v if v > 0 else 1000.0), viscosity(liquid)


def liquid_height(c, v_m3):
    """Height (m) of v_m3 of liquid in c: the catalog's volume table when there is one, else a cylinder of the interior radius
    (else half the outer diameter)."""
    inner = c.info.get('interior') or {}
    tab = inner.get('volume_table_m_ml')
    if tab:
        ml = v_m3 * 1e6
        for (h0, v0), (h1, v1) in zip(tab, tab[1:]):
            if ml <= v1:
                return max(1e-4, (h0 + (h1 - h0) * (ml - v0) / max(v1 - v0, 1e-12)) - tab[0][0])
        return tab[-1][0] - tab[0][0]
    r = inner.get('radius_m') or 0.5 * (c.info.get('od_m') or 0.06)
    return max(1e-4, v_m3 / (math.pi * r * r))


def stokes_velocity(d, rho_p, rho_f, mu):
    return max(0.0, rho_p - rho_f) * G * d * d / (18.0 * mu)


def suspended_share(c, sid, cls, now, liquid=None):
    """Share of class cls of free species sid still suspended in c's liquid (Stokes settling since c was last mixed)."""
    t_still = now - max(c.info.get('mixed_until', -1e18), c.info.get('settle_from', -1e18))
    if t_still <= 0:
        return 1.0
    if liquid is None:
        liquid, _, _ = c.phases()
    vl = sum(kg / (S.density(s) or 1000.0) for s, kg in liquid.items())
    if vl <= 0:
        return 0.0
    rho_f, mu = liquid_props(liquid, c.temperature_K)
    v = stokes_velocity(class_diameter(sid, cls), S.density(sid) or 2000.0, rho_f, mu)
    return max(0.0, 1.0 - v * t_still / liquid_height(c, vl))


def carried_by_liquid(c, share, now, all_off=False, decant_share=0.0):
    """{sid: {class: kg}} of the free tracked classes a liquid taken off a settled c carries: share (the liquid fraction taken)
    x the suspended part of each class, plus decant_share of the settled rest when all of it is poured off (all_off).  None when
    the classes are held in an organic solid (host rule): the caller moves them as it moves that solid."""
    if not _has_tracked(c):
        return {}
    liquid, solid, _ = c.phases()
    sync(c, solid)
    if held(liquid, solid):
        return None
    out = {}
    for sid, cl in (c.info.get('psd') or {}).items():
        dep = deposited(c, sid)
        want = {}
        for n, kg in cl.items():
            free = kg - dep.get(n, 0.0)
            if free <= 0:
                continue
            s = suspended_share(c, sid, n, now, liquid)
            w = free * (min(1.0, share) * s + (decant_share * (1.0 - s) if all_off else 0.0))
            if w > 0:
                want[n] = w
        if want:
            out[sid] = want
    return out


# ======================================================================== filtration media
def celite_bed(sid):
    """(collector diameter m, porosity, bed density kg/m3, permeability m2) of a filter-aid pad (module doc)."""
    fa = FILTER_AIDS[sid]
    eps = 1.0 - fa['wet_density_kg_m3'] / fa['true_density_kg_m3']
    k = fa['permeability_m2']
    d = math.sqrt(180.0 * k * (1 - eps) ** 2 / eps ** 3)
    return d, eps, fa['wet_density_kg_m3'], k


def bed_layers(solid, area_m2):
    """[(sid, collector diameter, porosity, depth m)] of the cake on a filter: every untracked undissolved species."""
    out = []
    for sid, kg in solid.items():
        if kg <= 0 or sid in TRACKED:
            continue
        if sid in FILTER_AIDS:
            d, eps, rho_bed, _ = celite_bed(sid)
        else:
            d, eps = CRYSTAL_M, CRYSTAL_POROSITY
            rho_bed = (S.density(sid) or 1300.0) * (1 - eps)
        out.append((sid, d, eps, kg / (rho_bed * area_m2)))
    return out


def yao_lambda(d_p, rho_p, d_c, eps, U, mu, rho_f, T):
    """Filter coefficient (1/m) of a clean bed (Yao et al. 1971; module doc)."""
    U = max(U, 1e-7)
    D = KB * T / (3.0 * math.pi * mu * d_p)
    pe = U * d_c / D
    eta = 4.04 * pe ** (-2.0 / 3.0) + 1.5 * (d_p / d_c) ** 2 + max(0.0, rho_p - rho_f) * G * d_p * d_p / (18.0 * mu * U)
    return 1.5 * (1.0 - eps) * ATTACHMENT_EFFICIENCY * min(ETA_MAX, eta) / d_c


def surface_retains(d_p, rating_m):
    return rating_m is not None and d_p >= rating_m


def penetration(sid, cls, media, layers, U, mu, rho_f, T):
    """Share of class cls of sid that passes the media (ratings of the surface filters, m) and the bed layers."""
    d = class_diameter(sid, cls)
    for r in media:
        if surface_retains(d, r):
            return 0.0
    rho_p = S.density(sid) or 2000.0
    x = sum(yao_lambda(d, rho_p, dc, eps, U, mu, rho_f, T) * L for _, dc, eps, L in layers)
    return math.exp(-x)


def media_ratings(funnel):
    """Ratings (m) of the surface filters in a funnel: the paper's particle retention, the membrane's pore size."""
    out = []
    p = funnel.info.get('paper')
    if p:
        out.append(p.get('retention_m') or 11e-6)
    m = funnel.info.get('membrane')
    if m:
        out.append(m.get('retention_m') or 0.45e-6)
    return out


def filtrate_classes(world, funnel, reach, U, liquid, solid):
    """Tracked classes that leave funnel with its filtrate this step: of each free class's suspended mass, the share ``reach``
    meets the medium; of that, the penetration passes (taken out of the funnel here), the rest deposits.  Returns
    {sid: {class: kg}} taken."""
    if not _has_tracked(funnel) or reach <= 0:
        return {}
    sync(funnel, solid)
    if held(liquid, solid):
        return {}
    from .workup import filter_area
    A = filter_area(funnel)
    rho_f, mu = liquid_props(liquid, funnel.temperature_K)
    media = media_ratings(funnel)
    layers = bed_layers(solid, A)
    out = {}
    dep_all = funnel.info.setdefault('psd_dep', {})
    for sid, cl in list((funnel.info.get('psd') or {}).items()):
        dep = dep_all.setdefault(sid, {})
        want = {}
        for n, kg in cl.items():
            free = kg - dep.get(n, 0.0)
            if free <= 1e-18:
                continue
            arrive = free * min(1.0, reach)
            p = penetration(sid, n, media, layers, U, mu, rho_f, funnel.temperature_K)
            if arrive * p > 0:
                want[n] = arrive * p
            dep[n] = dep.get(n, 0.0) + arrive * (1.0 - p)
        got = take_classes(funnel, sid, want) if want else {}
        if got:
            out[sid] = got
    return out


def report(c):
    """{sid: {class: (kg, deposited kg)}} for an evaluator / a test."""
    return {sid: {n: (kg, deposited(c, sid).get(n, 0.0)) for n, kg in cl.items()} for sid, cl in (c.info.get('psd') or {}).items()}
