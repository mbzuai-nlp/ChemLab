"""Vapour-liquid equilibrium of the material world, and the two distillation process models built on it:
a dynamic batch rectification column (PILODIST 104, world/bridges_distill.py) and a wiped-film short-path evaporator (UIC KDL 1).

Thermodynamics (modified Raoult's law, low pressure, ideal vapour): y_i P = x_i gamma_i p_i*(T).

* p_i*(T): substances.vapor_pressure - the world's own vapour pressures (NIST Antoine sets of material_properties.json inside their
  ranges, the edge-enthalpy Clausius-Clapeyron outside, the boiling-point Clausius-Clapeyron without Antoine data), so a mixture
  here and an evaporating flask in unitops use one vapour pressure.  It is tabulated once per substance on a 0.25 K grid of
  150-800 K and interpolated in ln p (``Psat``; agreement with substances.vapor_pressure better than 1e-4 relative).  As in
  unitops.bubble_point, a species is volatile when the world knows its normal boiling point; every other species (salts, sugars,
  a solid without a boiling point) stays in the liquid and only dilutes it.
* gamma_i (``Activity``), chosen per mixture of the volatile species present:
    1. NRTL with the cited binary parameters of every pair (assets/reactions/world_vle_parameters.json 'nrtl': the DECHEMA
       regressions at 1 atm of Gmehling & Onken, Vapor-Liquid Equilibrium Data Collection, DECHEMA Chemistry Data Series Vol. I,
       as tabulated in the ChemSep interaction-parameter file, page per pair);
    2. else original UNIFAC (Fredenslund, Jones, Prausnitz 1975; parameters of the published revisions 1-6 as listed by DDBST, the
       same file 'unifac') when every volatile species has a group decomposition (the file's 'groups') and every pair of main
       groups an interaction parameter;
    3. else ideal (gamma = 1), stated in the model's ``kind``.
  Non-volatile species and species the model does not cover keep gamma = 1 and are left out of the model's own composition
  (renormalized), e.g. a dissolved salt does not salt out the ethanol (stated).
* the cited azeotropes (the file's 'azeotropes': Lange's Handbook 10th ed. / CRC Handbook 44th ed., e.g. ethanol-water 78.1 C,
  95.5 wt% ethanol) are the check of the models (tests_world/test_bridge_distill.py), not an input.

Batch column (``BatchColumn``): N theoretical stages above the still pot with constant molar overflow, a total condenser with a
reflux divider, a liquid holdup per stage and in the condenser (the lab's calibration of the column, entered with the runtime's
column.configure), the vapour boil-up V from the pot's heat balance (the bridge), the reflux fraction L/V from the runtime's reflux
divider, the column pressure from the runtime's vacuum control (no pressure drop over the column, stated).  Each clock step the
stage compositions are advanced implicitly (backward Euler; K-values frozen at the step's start, one tridiagonal system per
species), so a 1 s step is stable for any holdup; the component flows into the pot and the receiver are booked so that every
species is conserved exactly.  Start-up from a dry column: the first vapour condenses on the lowest dry stage until its holdup is
full, then climbs (the vapour front); the condenser fills last, and only then does distillate reach the head (its thermometer reads
the vapour of the top stage from then on).  When the boil-up stops the holdup drains back to the pot (DRAIN_TAU_S).  A load above
the column's capacity floods it (FLOOD flag: the stages mix, the separation collapses).

Wiped-film short-path evaporator (``film_step``): the film on the heated wall in three cells in series (the bridge moves the film
down with its residence time).  Within a clock sub-step each cell
1. boils while it is above its bubble point at the still's pressure P: it evaporates at its bubble temperature T_b(x, P) (below the
   wall temperature) with the equilibrium vapour y = K x (the cited activity model), heat-limited: what the wall gives,
   U A (T_wall - T_b) (and, in the first cell, less the sensible heat of the inflow), taken in small steps along the falling liquid
   composition (a Rayleigh distillation), until its bubble point reaches the wall temperature or the sub-step's time is used;
2. then, below its bubble point, evaporates molecularly: Langmuir's maximum rate of a clean liquid surface (Hertz-Knudsen-Langmuir,
   evaporation coefficient 1), J_i = F A x_i gamma_i p_i*(T_f) / sqrt(2 pi M_i R T_f), times the share F = Kn / (1 + Kn) of the
   molecules that cross the gap L to the condenser without a collision sending them back (Kn = k T / (sqrt 2 pi d^2 P L), the
   Knudsen number the KDL runtime itself shows, with its plant's collision diameter d and gap L; an interpolation between the
   free-molecular limit F = 1 and the collision-dominated limit F = 0, in the spirit of the "anisotropy degree" of Kawala & Stephan,
   Chem. Eng. Technol. 12 (1989) 406 - stated simplification), each species depleting exponentially over the rest of the sub-step,
   at the film temperature T_f where the latent heat equals U A (T_wall - T_f) (heat-limited film; U from series resistances).
Vapour of species i condenses on the internal condenser in proportion 1 - p_i*(T_cond) / (y_i P) (its partial pressure in the still
against its vapour pressure at the coolant temperature: a vapour condenses only as far as it is supersaturated at the condenser), the
rest goes on to the cold trap.
"""
import json
import math
from functools import lru_cache

import numpy as np

from . import substances as S

PARAMS_PATH = S.REACTIONS_DIR / 'world_vle_parameters.json'
R = S.R_J_MOL_K
R_CAL = 1.98720425864083        # cal/(mol K): the ChemSep / DECHEMA NRTL parameters are in cal/mol
T_LO, T_HI, T_STEP = 150.0, 800.0, 0.25
T_GRID = np.arange(T_LO, T_HI + 1e-9, T_STEP)
UNIFAC_Z = 10.0                 # lattice coordination number of the UNIFAC combinatorial part (Fredenslund et al. 1975)


@lru_cache(maxsize=1)
def params():
    return json.loads(PARAMS_PATH.read_text(encoding='utf-8'))


# ======================================================================== pure-component vapour pressure
def volatile(sid):
    """As unitops.bubble_point: a species with a known normal boiling point takes part in the vapour."""
    return bool(S.boiling_point(sid))


@lru_cache(maxsize=None)
def _lnp_table(sid):
    """(ln p on T_GRID, d ln p / dT on T_GRID) of substances.vapor_pressure, or None (not volatile / unknown)."""
    if not volatile(sid):
        return None
    out = np.empty_like(T_GRID)
    for k, T in enumerate(T_GRID):
        try:
            p = S.vapor_pressure(sid, float(T))
        except (OverflowError, ValueError, ZeroDivisionError):
            p = None
        out[k] = math.log(p) if p and p > 0 and math.isfinite(p) else np.nan
    if np.isnan(out).all():
        return None
    ok = ~np.isnan(out)
    out[~ok] = np.interp(T_GRID[~ok], T_GRID[ok], out[ok])          # a gap at the grid's ends: the nearest known value
    out = np.minimum(out, 60.0)                                       # 1e26 Pa: far beyond anything that matters
    return out, np.gradient(out, T_STEP)


class Psat:
    """Vectorized vapour pressures of a fixed list of species: p(T) -> (S, nc) Pa (0 for non-volatile species)."""

    def __init__(self, sids):
        self.sids = list(sids)
        self.tables = [_lnp_table(s) for s in self.sids]
        self.vol = np.array([t is not None for t in self.tables])

    def lnp(self, T):
        T = np.clip(np.asarray(T, dtype=float), T_LO, T_HI)
        lp = np.full(T.shape + (len(self.sids),), -np.inf)
        dl = np.zeros(T.shape + (len(self.sids),))
        for i, t in enumerate(self.tables):
            if t is not None:
                lp[..., i] = np.interp(T, T_GRID, t[0])
                dl[..., i] = np.interp(T, T_GRID, t[1])
        return lp, dl

    def p(self, T):
        lp, _ = self.lnp(T)
        return np.exp(lp)

    def boiling_T(self, i, P):
        """Boiling temperature (K) of pure species i at pressure P (grid inversion), None if not volatile or out of the grid."""
        t = self.tables[i]
        if t is None:
            return None
        lp = math.log(P)
        if lp < t[0][0] or lp > t[0][-1]:
            return None
        return float(np.interp(lp, t[0], T_GRID))


# ======================================================================== activity coefficients
@lru_cache(maxsize=1)
def _nrtl_pairs():
    out = {}
    for e in params()['nrtl']['pairs']:
        key = (e['i'], e['j'])
        if key in out or (e['j'], e['i']) in out:
            continue                                                  # several DECHEMA regressions: the first listed (file note)
        out[key] = e
    return out


def nrtl_pair(a, b):
    """(A_ab, A_ba, alpha, entry) in cal/mol for the ordered pair (a, b), or None."""
    e = _nrtl_pairs().get((a, b))
    if e is not None:
        return e['A12_cal_mol'], e['A21_cal_mol'], e['alpha12'], e
    e = _nrtl_pairs().get((b, a))
    if e is not None:
        return e['A21_cal_mol'], e['A12_cal_mol'], e['alpha12'], e
    return None


class _NRTL:
    def __init__(self, sids):
        n = len(sids)
        self.A = np.zeros((n, n))
        self.alpha = np.zeros((n, n))
        self.refs = []
        for i in range(n):
            for j in range(i + 1, n):
                aij, aji, al, e = nrtl_pair(sids[i], sids[j])
                self.A[i, j], self.A[j, i] = aij, aji
                self.alpha[i, j] = self.alpha[j, i] = al
                self.refs.append('%s/%s: DECHEMA %s' % (sids[i], sids[j], e.get('dechema_ref') or '(page not given in the ChemSep file)'))

    def lngamma(self, x, T):
        tau = self.A[None] / (R_CAL * T[:, None, None])
        G = np.exp(-self.alpha[None] * tau)
        xG = np.einsum('sk,ski->si', x, G)                            # sum_k x_k G_ki
        xtG = np.einsum('sj,sji->si', x, tau * G)                     # sum_j x_j tau_ji G_ji
        r = xtG / xG
        return r + np.einsum('sj,sij->si', x / xG, G * (tau - r[:, None, :]))


@lru_cache(maxsize=1)
def _unifac_tables():
    u = params()['unifac']
    sub = {int(k): v for k, v in u['subgroups'].items()}
    a = {}
    for k, (amn, anm) in u['interactions_K'].items():
        m, n = (int(x) for x in k.split(','))
        a[(m, n)], a[(n, m)] = amn, anm
    groups = {sid: {int(k): n for k, n in g.items()} for sid, g in u['groups'].items()}
    return sub, a, groups


def unifac_groups(sid):
    return _unifac_tables()[2].get(sid)


class _UNIFAC:
    def __init__(self, sids):
        sub, a, groups = _unifac_tables()
        ks = sorted({k for s in sids for k in groups[s]})
        self.nu = np.array([[groups[s].get(k, 0) for k in ks] for s in sids], dtype=float)       # (nc, ng)
        self.R = np.array([sub[k]['R'] for k in ks])
        self.Q = np.array([sub[k]['Q'] for k in ks])
        main = [sub[k]['main'] for k in ks]
        self.amat = np.zeros((len(ks), len(ks)))
        for p, m in enumerate(main):
            for q, n in enumerate(main):
                if m != n:
                    self.amat[p, q] = a[(m, n)]
        self.r = self.nu @ self.R
        self.q = self.nu @ self.Q
        self.l = UNIFAC_Z / 2 * (self.r - self.q) - (self.r - 1)
        self.Xpure = self.nu / self.nu.sum(axis=1, keepdims=True)

    @staticmethod
    def complete(sids):
        sub, a, groups = _unifac_tables()
        if any(s not in groups for s in sids):
            return False
        mains = {sub[k]['main'] for s in sids for k in groups[s]}
        return all((m, n) in a for m in mains for n in mains if m != n)

    def _lnGamma(self, X, Psi):
        th = X * self.Q
        th = th / th.sum(axis=-1, keepdims=True)
        s = np.einsum('sm,smk->sk', th, Psi)                          # sum_m Theta_m Psi_mk
        return self.Q * (1.0 - np.log(s) - np.einsum('sm,skm->sk', th / s, Psi))

    def lngamma(self, x, T):
        rx, qx = x @ self.r, x @ self.q
        phi_x = self.r[None] / rx[:, None]                            # phi_i / x_i
        th_phi = (self.q[None] / qx[:, None]) / phi_x                  # theta_i / phi_i
        comb = np.log(phi_x) + UNIFAC_Z / 2 * self.q[None] * np.log(th_phi) + self.l[None] - phi_x * (x @ self.l)[:, None]
        Psi = np.exp(-self.amat[None] / T[:, None, None])
        X = x @ self.nu
        X = X / X.sum(axis=-1, keepdims=True)
        lnG = self._lnGamma(X, Psi)
        res = np.zeros_like(x)
        for i in range(self.nu.shape[0]):
            lnGi = self._lnGamma(np.broadcast_to(self.Xpure[i], X.shape), Psi)
            res[:, i] = ((lnG - lnGi) * self.nu[i][None]).sum(axis=-1)
        return comb + res


class Activity:
    """Activity coefficients of the liquid of a fixed list of species (module doc): ``kind`` is 'nrtl', 'unifac' or 'ideal';
    ``covered`` the species the model computes; ``refs`` what it rests on."""

    def __init__(self, sids):
        self.sids = list(sids)
        vol = [s for s in self.sids if volatile(s)]
        self.kind, self.model, self.covered, self.refs = 'ideal', None, [], []
        if len(vol) >= 2 and all(nrtl_pair(a, b) for k, a in enumerate(vol) for b in vol[k + 1:]):
            self.kind, self.covered = 'nrtl', vol
            self.model = _NRTL(vol)
            self.refs = list(self.model.refs)
        elif len(vol) >= 2 and _UNIFAC.complete(vol):
            cov = [s for s in self.sids if unifac_groups(s) and _UNIFAC.complete(vol + [s])]
            self.kind, self.covered = 'unifac', cov
            self.model = _UNIFAC(cov)
            self.refs = ['original UNIFAC groups of %s' % ', '.join(cov)]
        self.idx = np.array([self.sids.index(s) for s in self.covered], dtype=int)

    def lngamma(self, x, T):
        """x (S, nc) mole fractions over all species (rows sum to 1), T (S,) -> ln gamma (S, nc)."""
        out = np.zeros_like(x)
        if self.model is None or len(self.idx) == 0:
            return out
        xs = x[:, self.idx]
        tot = xs.sum(axis=1, keepdims=True)
        ok = tot[:, 0] > 1e-12
        if not ok.any():
            return out
        xm = np.where(tot > 1e-12, xs / np.maximum(tot, 1e-300), 1.0 / len(self.idx))
        xm = np.maximum(xm, 1e-12)
        xm = xm / xm.sum(axis=1, keepdims=True)
        lg = self.model.lngamma(xm, T)
        out[:, self.idx] = np.where(ok[:, None], lg, 0.0)
        return out

    def gamma(self, x, T):
        return np.exp(self.lngamma(np.atleast_2d(x), np.atleast_1d(T)))


@lru_cache(maxsize=256)
def _thermo(sids):
    return Activity(list(sids)), Psat(list(sids))


def thermo(sids):
    """(Activity, Psat) for a tuple of species ids (cached)."""
    return _thermo(tuple(sids))


# ======================================================================== bubble point
def bubble(sids, x, P, T0=None, tol=1e-9, it=60):
    """Bubble point of liquids x (S, nc) at pressure P (Pa, scalar or (S,)): (T (S,), K (S, nc), lngamma (S, nc)).  Rows
    without a volatile species give T = nan and K = 0.  Newton on ln sum x gamma p* (the derivative without d gamma/dT), steps
    clamped to 25 K, bisection-safe in 150-800 K."""
    act, ps = thermo(sids)
    x = np.atleast_2d(np.asarray(x, dtype=float))
    n = x.shape[0]
    P = np.broadcast_to(np.asarray(P, dtype=float), (n,)).astype(float)
    xv = x * ps.vol[None]
    has = xv.sum(axis=1) > 1e-14
    if T0 is None:
        T = np.full(n, 350.0)
        for r in range(n):
            if has[r]:
                tb = [ps.boiling_T(i, P[r]) for i in range(len(sids)) if xv[r, i] > 0]
                tb = [t for t in tb if t]
                T[r] = sum(tb) / len(tb) if tb else 400.0
    else:
        T = np.broadcast_to(np.asarray(T0, dtype=float), (n,)).astype(float).copy()
        T = np.where(np.isfinite(T), T, 350.0)
    lo, hi = np.full(n, T_LO), np.full(n, T_HI)
    lg = np.zeros_like(x)
    lnP = np.log(P)
    for _ in range(it):
        lg = act.lngamma(x, T)
        lp, dl = ps.lnp(T)
        terms = xv * np.exp(lg + np.where(np.isfinite(lp), lp, -700.0))
        s = terms.sum(axis=1)
        f = np.log(np.maximum(s, 1e-300)) - lnP
        lo = np.where(f < 0, np.maximum(lo, T), lo)
        hi = np.where(f > 0, np.minimum(hi, T), hi)
        d = (terms * dl).sum(axis=1) / np.maximum(s, 1e-300)
        step = np.clip(-f / np.maximum(d, 1e-6), -25.0, 25.0)
        Tn = T + step
        out = (Tn <= lo) | (Tn >= hi)
        Tn = np.where(out, 0.5 * (lo + hi), Tn)
        done = np.abs(f) < tol
        T = np.where(done | ~has, T, Tn)
        if np.all(done | ~has):
            break
    lp, _ = ps.lnp(T)
    K = np.where(ps.vol[None], np.exp(lg + np.where(np.isfinite(lp), lp, -700.0)) / P[:, None], 0.0)
    T = np.where(has, T, np.nan)
    K = np.where(has[:, None], K, 0.0)
    return T, K, lg


def bubble_point(sids, x, P):
    """Scalar convenience: (T K or None, y {sid: mole fraction}) of one liquid composition x (sequence over sids)."""
    x = np.asarray(x, dtype=float)
    tot = x.sum()
    if tot <= 0:
        return None, {}
    T, K, _ = bubble(sids, (x / tot)[None], P)
    if not np.isfinite(T[0]):
        return None, {}
    y = K[0] * x / tot
    y = y / y.sum()
    return float(T[0]), {s: float(v) for s, v in zip(sids, y) if v > 0}


def moles_of(masses):
    """{sid: kg} -> (sids, mol array) for the liquid species with a molar mass."""
    sids = sorted(masses)
    return sids, np.array([masses[s] / S.molar_mass(s) for s in sids])


def azeotrope(a, b, P=S.P_ATM_PA, n=400):
    """(x_a, T K) of a binary azeotrope a-b at P (the composition where y_a = x_a, scanned on n points then bisected), or None."""
    sids = [a, b]
    xs = np.linspace(1e-4, 1 - 1e-4, n)
    x = np.stack([xs, 1 - xs], axis=1)
    T, K, _ = bubble(sids, x, P)
    d = K[:, 0] * xs - xs
    k = np.where(np.sign(d[:-1]) != np.sign(d[1:]))[0]
    if len(k) == 0:
        return None
    lo, hi = xs[k[0]], xs[k[0] + 1]
    for _ in range(50):
        m = 0.5 * (lo + hi)
        Tm, Km, _ = bubble(sids, np.array([[m, 1 - m]]), P)
        dm = Km[0, 0] * m - m
        if np.sign(dm) == np.sign(d[k[0]]):
            lo = m
        else:
            hi = m
    m = 0.5 * (lo + hi)
    Tm, _, _ = bubble(sids, np.array([[m, 1 - m]]), P)
    return float(m), float(Tm[0])


def mass_fraction(sids, x, sid):
    """Mass fraction of sid in a liquid of mole fractions x over sids."""
    m = np.asarray(x, dtype=float) * np.array([S.molar_mass(s) for s in sids])
    return float(m[sids.index(sid)] / m.sum())


def cited_azeotropes():
    return params()['azeotropes']['records']


# ======================================================================== dynamic batch rectification column
DRAIN_TAU_S = 60.0               # assumption: the liquid held up on a packed laboratory column drains back into the pot within about a
                                 # minute after the vapour flow stops (a film draining down a wetted packing; no figure is published for
                                 # the PILODIST columns)
HEAD_COOL_TAU_S = 120.0          # assumption: the head thermometer, no longer in vapour, relaxes to the room in ~2 min (glass and a
                                 # Pt100 sheath in still air)
SPECIES_FLOOR_MOL = 1e-15


class BatchColumn:
    """N theoretical stages + a total condenser with holdups (mol); species list grows when the pot gains a new species."""

    def __init__(self, n_stages, stage_holdup_mol, condenser_holdup_mol, ambient_K):
        self.N = int(n_stages)
        self.H = float(stage_holdup_mol)
        self.HC = float(condenser_holdup_mol)
        self.sids = []
        self.m = np.zeros((self.N, 0))                 # stage holdups (mol per species)
        self.mc = np.zeros(0)                          # condenser holdup
        self.T = np.full(self.N, float(ambient_K))     # stage temperatures
        self.T_head = float(ambient_K)
        self.ambient_K = float(ambient_K)
        self.flooded = False
        self.head_wet = False

    # ---------------------------------------------------------------- bookkeeping
    def ensure(self, sids):
        new = [s for s in sids if s not in self.sids]
        if new:
            self.sids += new
            self.m = np.hstack([self.m, np.zeros((self.N, len(new)))])
            self.mc = np.concatenate([self.mc, np.zeros(len(new))])

    def holdup_mol(self):
        return {s: float(self.m[:, i].sum() + self.mc[i]) for i, s in enumerate(self.sids) if self.m[:, i].sum() + self.mc[i] > 0}

    def front(self):
        """Number of full (wetted) stages from the bottom."""
        tot = self.m.sum(axis=1)
        k = 0
        while k < self.N and tot[k] >= self.H * (1 - 1e-9):
            k += 1
        return k

    # ---------------------------------------------------------------- one clock step
    def step(self, dt, x_pot, y_pot, V, r, takeoff, P):
        """Advance dt with boil-up V (mol/s) of composition y_pot (vapour in equilibrium with the pot liquid x_pot), reflux fraction
        r = L/V of the divider, take-off open or not (closed: total reflux), column pressure P.  Returns (to_pot, to_receiver,
        from_pot) as mol arrays over self.sids: the vapour drawn from the pot, the liquid returned to it, the distillate."""
        nc = len(self.sids)
        from_pot = np.zeros(nc)
        to_pot = np.zeros(nc)
        to_rec = np.zeros(nc)
        if V <= 0 or y_pot is None:
            self._drain(dt, to_pot)
            self.head_wet = self.head_wet and self.mc.sum() > 0.5 * self.HC
            if not self.head_wet:
                self.T_head = self.ambient_K + (self.T_head - self.ambient_K) * math.exp(-dt / HEAD_COOL_TAU_S)
            self.flooded = False
            return to_pot, to_rec, from_pot
        vap = V * dt * y_pot                           # mol of vapour leaving the pot this step
        from_pot += vap
        f = self.front()
        if f < self.N or self.mc.sum() < self.HC * (1 - 1e-9):
            self._startup(dt, vap, f, P)
            return to_pot, to_rec, from_pot
        L = min(max(r, 0.0), 1.0) * V if takeoff else V
        D = V - L
        if self.flooded:
            mean = self.m.sum(axis=0) / self.N
            self.m[:] = mean
        x_old = self.m / np.maximum(self.m.sum(axis=1, keepdims=True), 1e-300)
        Ks = self._K(x_old, P)
        Ks = Ks / np.maximum((Ks * x_old).sum(axis=1, keepdims=True), 1e-300)          # sum K x = 1 at the step's start
        xc_old = self.mc / max(self.mc.sum(), 1e-300)
        N, H, HC = self.N, self.H, self.HC
        # unknowns per species: x_1..x_N (stages), x_C (condenser); rows as in the module doc
        a = H / dt
        newx = np.zeros((N, nc))
        newxc = np.zeros(nc)
        for i in range(nc):
            lower = np.zeros(N + 1)                    # coefficient of the unknown below (x_{n-1}) in row n
            diag = np.zeros(N + 1)
            upper = np.zeros(N + 1)                    # coefficient of the unknown above (x_{n+1})
            rhs = np.zeros(N + 1)
            diag[:N] = a + V * Ks[:, i] + L
            upper[:N] = -L
            lower[1:N] = -V * Ks[:N - 1, i]
            rhs[:N] = a * x_old[:, i]
            rhs[0] += vap[i] / dt
            lower[N] = -V * Ks[N - 1, i]
            diag[N] = HC / dt + V
            rhs[N] = HC / dt * xc_old[i]
            sol = _thomas(lower, diag, upper, rhs)
            newx[:, i] = np.maximum(sol[:N], 0.0)
            newxc[i] = max(sol[N], 0.0)
        # normalise each holdup to its size; what the normalisation moves is booked against the pot so that every species is conserved
        newx = newx / np.maximum(newx.sum(axis=1, keepdims=True), 1e-300)
        newxc = newxc / max(newxc.sum(), 1e-300)
        m_new = newx * H
        mc_new = newxc * HC
        to_rec = D * dt * newxc
        to_pot = vap - to_rec - (m_new.sum(axis=0) - self.m.sum(axis=0)) - (mc_new - self.mc)
        neg = to_pot < 0
        if neg.any():                                  # a species the column cannot hand back: take it from the holdups instead
            short = -to_pot[neg]
            to_pot[neg] = 0.0
            have = m_new[:, neg].sum(axis=0) + mc_new[neg]
            f_keep = np.where(have > 0, np.maximum(0.0, 1.0 - short / np.maximum(have, 1e-300)), 1.0)
            m_new[:, neg] *= f_keep
            mc_new[neg] *= f_keep
        self.m, self.mc = m_new, mc_new
        self.T = self._bubble_T(newx, P)
        self.head_wet = True
        self.T_head = float(self.T[-1]) if np.isfinite(self.T[-1]) else self.T_head
        return to_pot, to_rec, from_pot

    def _startup(self, dt, vap, f, P):
        """The vapour of this step condenses on the first dry stage (then the next ... then the condenser), after passing the
        wetted ones (no reflux yet: they exchange with the vapour only)."""
        nc = len(self.sids)
        y = vap.copy()
        if f > 0:                                      # wetted stages equilibrate with the passing vapour (implicit, L = 0)
            x_old = self.m[:f] / np.maximum(self.m[:f].sum(axis=1, keepdims=True), 1e-300)
            Ks = self._K(x_old, P)
            Ks = Ks / np.maximum((Ks * x_old).sum(axis=1, keepdims=True), 1e-300)
            V = vap.sum() / dt
            for n in range(f):
                xn = (self.H * x_old[n] / dt + y / dt) / (self.H / dt + V * Ks[n])
                xn = np.maximum(xn, 0.0)
                xn = xn / max(xn.sum(), 1e-300)
                out = V * dt * Ks[n] * xn
                out = out * (vap.sum() / max(out.sum(), 1e-300))             # the same moles leave as came in (holdup full)
                self.m[n] = self.m[n] + y - out
                self.m[n] = np.maximum(self.m[n], 0.0)
                y = out
            self.T[:f] = self._bubble_T(self.m[:f] / np.maximum(self.m[:f].sum(axis=1, keepdims=True), 1e-300), P)
        rest = y
        for n in range(f, self.N):
            room = self.H - self.m[n].sum()
            if room <= 0:
                continue
            take = rest * min(1.0, room / max(rest.sum(), 1e-300))
            self.m[n] += take
            rest = rest - take
            if self.m[n].sum() > 0:
                self.T[n] = self._bubble_T((self.m[n] / self.m[n].sum())[None], P)[0]
            if rest.sum() <= 1e-18:
                break
        if rest.sum() > 1e-18:
            room = self.HC - self.mc.sum()
            take = rest * min(1.0, room / max(rest.sum(), 1e-300))
            self.mc += take
            rest = rest - take
            if self.mc.sum() >= 0.5 * self.HC:
                self.head_wet = True
        if rest.sum() > 1e-18:                          # all full within this step: the rest stays in the condenser holdup
            self.mc += rest
        if self.head_wet and np.isfinite(self.T[-1]):
            self.T_head = float(self.T[-1])
        else:
            self.T_head = self.ambient_K + (self.T_head - self.ambient_K) * math.exp(-dt / HEAD_COOL_TAU_S)
        return nc

    def _drain(self, dt, to_pot):
        f = 1.0 - math.exp(-dt / DRAIN_TAU_S)
        back = self.m.sum(axis=0) * f + self.mc * f
        self.m *= (1.0 - f)
        self.mc *= (1.0 - f)
        tiny = self.m.sum() + self.mc.sum() < 1e-9
        if tiny:
            back += self.m.sum(axis=0) + self.mc
            self.m[:] = 0.0
            self.mc[:] = 0.0
        to_pot += back

    def _K(self, x, P):
        _, K, _ = bubble(self.sids, x, P, T0=self.T[:x.shape[0]] if x.shape[0] == self.N else None)
        return K

    def _bubble_T(self, x, P):
        T, _, _ = bubble(self.sids, x, P, T0=self.T[:x.shape[0]] if x.shape[0] <= self.N else None)
        return T

    def stage_profile(self):
        tot = self.m.sum(axis=1)
        x = self.m / np.maximum(tot[:, None], 1e-300)
        return {'T_K': [float(t) for t in self.T], 'holdup_mol': [float(t) for t in tot],
                'x': [{s: float(v) for s, v in zip(self.sids, row) if v > 1e-12} for row in x]}


def _thomas(a, b, c, d):
    """Tridiagonal solve: a = sub-diagonal (a[0] unused), b = diagonal, c = super-diagonal (c[-1] unused)."""
    n = len(d)
    cp = np.zeros(n)
    dp = np.zeros(n)
    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]
    for k in range(1, n):
        m = b[k] - a[k] * cp[k - 1]
        cp[k] = c[k] / m if k < n - 1 else 0.0
        dp[k] = (d[k] - a[k] * dp[k - 1]) / m
    x = np.zeros(n)
    x[-1] = dp[-1]
    for k in range(n - 2, -1, -1):
        x[k] = dp[k] - cp[k] * x[k + 1]
    return x


# ======================================================================== wiped-film short-path evaporator
EVAPORATION_COEFFICIENT = 1.0    # Langmuir's maximum evaporation rate of a clean liquid surface (alpha = 1); the KDL runtime's own
                                 # equation has the same form with a host coefficient
H_JACKET_W_M2K = 1000.0          # assumption: circulating thermostat oil in the evaporator jacket, forced convection (liquids 100-20 000
                                 # W/(m2 K), Incropera & DeWitt, Fundamentals of Heat and Mass Transfer, Table 1.1)
GLASS_WALL_M = 0.003             # assumption: borosilicate evaporator wall 3 mm (not published for the KDL 1)
K_GLASS_W_MK = 1.2               # borosilicate glass 3.3, 1.2 W/(m K) at 90 C (SCHOTT DURAN technical data, as world/bridges_rv10.py)
H_FILM_W_M2K = 2000.0            # assumption: a wiped (renewed) thin liquid film on the inside, boiling/evaporating (2 500-100 000 for
                                 # boiling in Incropera Table 1.1; taken lower for a viscous film at high vacuum)
U_WALL_W_M2K = 1.0 / (1.0 / H_JACKET_W_M2K + GLASS_WALL_M / K_GLASS_W_MK + 1.0 / H_FILM_W_M2K)     # 250 W/(m2 K)


def knudsen(T, P, d, gap):
    """Knudsen number of the vapour gap: mean free path k T / (sqrt 2 pi d^2 P) over the gap L (kinetic theory)."""
    return 1.380649e-23 * T / (math.sqrt(2.0) * math.pi * d * d * max(P, 1e-9) * gap)


BOIL_INCREMENT_SHARE = 0.15      # numerical: share of a cell's volatile moles boiled off per Rayleigh step
SENSIBLE_CP_J_MOL_K = 250.0      # assumption: molar heat capacity of an organic feed (~1.8 J/(g K) at 140 g/mol) heated in the first cell


def film_step(sids, cells, h, T_wall, P, area_cell, d=5e-10, gap=0.013, T_in=None, F_in=0.0):
    """Evaporation of the film cells over a sub-step h (module doc): cells (n_cells, nc) mol held.  Returns (ev (n_cells, nc) mol
    evaporated, T_film (n_cells,) K) - nothing is taken out here."""
    act, ps = thermo(sids)
    cells = np.atleast_2d(np.asarray(cells, dtype=float))
    nC, nc = cells.shape
    M = np.array([S.molar_mass(s) for s in sids])
    dh = np.array([S.dhvap(s) or 40000.0 for s in sids])
    UA = U_WALL_W_M2K * float(area_cell)
    T_wall = float(T_wall)
    n = cells.copy()
    ev = np.zeros_like(cells)
    Tf = np.full(nC, T_wall)
    t_left = np.full(nC, float(h))
    q_sens = np.zeros(nC)
    q_sens[0] = SENSIBLE_CP_J_MOL_K * float(F_in or 0.0) * max(T_wall - (T_in if T_in is not None else T_wall), 0.0)
    # 1. boiling at the bubble point (Rayleigh steps, all cells at once), heat-limited
    boiling = np.ones(nC, dtype=bool)
    Tb = None
    for _ in range(40):
        vol = (n * ps.vol[None]).sum(axis=1)
        boiling &= (vol > 1e-15) & (t_left > 1e-9)
        if not boiling.any():
            break
        x = n / np.maximum(n.sum(axis=1, keepdims=True), 1e-300)
        Tb, K, _ = bubble(sids, x, P, T0=Tb, tol=1e-7, it=30)
        ok = np.isfinite(Tb) & (Tb < T_wall - 0.5)
        q = UA * (T_wall - np.where(ok, Tb, T_wall)) - q_sens
        boiling &= ok & (q > 0)
        if not boiling.any():
            break
        y = K * x
        y = y / np.maximum(y.sum(axis=1, keepdims=True), 1e-300)
        dHv = np.maximum((y * dh[None]).sum(axis=1), 1.0)
        dn = np.minimum(BOIL_INCREMENT_SHARE * vol, np.maximum(q, 1e-30) * t_left / dHv)
        take = np.where(boiling[:, None], np.minimum(dn[:, None] * y, n), 0.0)
        n -= take
        ev += take
        t_left -= np.where(boiling, (take * dh[None]).sum(axis=1) / np.maximum(q, 1e-30), 0.0)
        Tf = np.where(boiling, Tb, Tf)
    # 2. molecular evaporation below the bubble point: exponential depletion, heat-limited film temperature (bisection, all cells)
    live = (t_left > 1e-9) & ((n * ps.vol[None]).sum(axis=1) > 1e-15)
    if live.any():
        ntot = np.maximum(n.sum(axis=1), 1e-300)
        x = n / ntot[:, None]
        lg = act.lngamma(x, np.full(nC, T_wall))

        def take_at(T):
            lp, _ = ps.lnp(T)
            kn = knudsen(T, P, d, gap)
            Fk = kn / (1.0 + kn)
            rate = (Fk * float(area_cell))[:, None] * np.exp(lg + np.where(np.isfinite(lp), lp, -700.0)) * ps.vol[None] \
                / np.sqrt(2 * math.pi * M[None] * R * T[:, None])
            kk = rate / ntot[:, None]                               # 1/s per species (J_i = k_i n_i)
            return n * (1.0 - np.exp(-kk * t_left[:, None]))

        def g(T):
            return UA * (T_wall - T) * t_left - (take_at(T) * dh[None]).sum(axis=1)
        hi = np.full(nC, T_wall)
        lo = np.full(nC, max(200.0, T_wall - 150.0))
        ghi = g(hi)
        if (ghi < 0).any():
            for _ in range(28):
                mid = 0.5 * (lo + hi)
                gm = g(mid)
                lo = np.where(gm > 0, mid, lo)
                hi = np.where(gm > 0, hi, mid)
        T = np.where(ghi >= 0, T_wall, 0.5 * (lo + hi))
        take = np.where(live[:, None], np.minimum(take_at(T), n), 0.0)
        n -= take
        ev += take
        Tf = np.where(live & (take.sum(axis=1) > 0), np.minimum(Tf, T), Tf)
    return ev, Tf


def condensed_share(sids, y, P, T_cond):
    """Share of the vapour of each species that condenses on the internal condenser (module doc): 1 - p*(T_cond) / (y_i P), clipped
    to 0-1; y the vapour's mole fractions, P the still's pressure."""
    _, ps = thermo(sids)
    lp_c, _ = ps.lnp(np.atleast_1d(float(T_cond)))
    part = np.asarray(y, dtype=float) * float(P)
    with np.errstate(divide='ignore', invalid='ignore'):
        share = 1.0 - np.exp(lp_c[0]) / np.maximum(part, 1e-300)
    return np.where(ps.vol, np.clip(share, 0.0, 1.0), 0.0)
