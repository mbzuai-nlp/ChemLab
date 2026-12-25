"""Reaction kinetics of one container: a scalar port of Matterix ``ReactionKinetics``
(Matterix/source/matterix/matterix/managers/semantics/primitive_semantics/chemsim/reaction_kinetics.py).

Same templates (assets/reactions/reaction_templates.json), same five rate levels, same conditions and the same bookkeeping, so a
container reacts the same way in the fast lab and in Isaac:

* level 1 linear over ``duration_s``; level 2 first order in the limiting reactant, e-folding ``time_constant_s`` at
  ``reference_temperature_K``, scaled by ``q10 ** ((T - T_ref) / 10)``; level 3 Arrhenius (order 1 exact exponential, order 2
  explicit with concentrations over the ledger's liquid volume); level 4 photochemical (Beer-Lambert share of the container's
  photon flux, quantum yield); level 5 Faraday (cell current, efficiency, charge shared when the efficiencies add above 1).
* conditions: temperature window, catalyst and supporting electrolyte present in the ledger, stirring when the template asks
  for it (the container's ``stirred`` flag, set by the stirrer it stands on).
* ``max_conversion`` caps the limiting reactant's conversion against the largest amount of it ever seen (reagents may arrive
  after the start), as in Matterix.
* ``equilibrium_constant`` (world-side physics; set by the patch layer assets/reactions/world_template_patches.json that
  substances.templates() applies over the shared file): a reversible level-2 reaction runs the template's first-order step
  in its limiting reactant (as without K) but stops at the equilibrium extent of its current composition (K on mole fractions,
  van 't Hoff with ``equilibrium_dH_J_mol`` from ``equilibrium_T_ref_K``), so the conversion follows the charge (excess
  alcohol, water present); a mixture beyond K runs back (hydrolysis: the same first-order step in the limiting product,
  assumption) while the catalyst and the temperature window allow.  It replaces max_conversion.
* ``law: alkaline_hydrolysis`` (world-side kinetics; saponification of esters by a basic wash): second order in OH- and
  the ester's aqueous concentration, in the aqueous phase only, OH- from the charge balance (NaOH, carbonate, bicarbonate act
  through their pH), the ester's aqueous concentration from its solubility and its mole fraction in the organic phase; see the
  section 'alkaline ester hydrolysis' below.  ``hydrolyse_pools`` is the same law for a two-pool contactor (FLLEX holdup).

Differences (on purpose): one container, plain floats (float64); the heat of reaction is recorded (``heat_J``) but not fed back
into the temperature - here the instrument under the vessel owns the temperature; a reactant that is solid at the container's
temperature takes part with its dissolved amount only (ledger.Container.phases), so an undissolved solid or a damp crystal cake
does not react at the solution rate (``dissolved_only=False`` gives Matterix's whole-ledger behaviour).  Which templates run in a container is the
world's choice (``scope``): by default the solution-phase ones (conditions.phase liquid or aqueous) whose reactants are all
present; furnace, bomb and CVD chemistry stays with the instruments that model it.
"""
import math
import re

from . import substances as S

R_J_MOL_K = 8.314462618
F_C_MOL = 96485.33212
LN10 = math.log(10.0)
DRIVEN_LEVELS = (4, 5)
SOLUTION_PHASES = ('liquid', 'aqueous')


def template_species_ids(t):
    c, r = t['conditions'], t['rate']
    ids = list(t['reactants']) + list(t['products'])
    for extra in (c.get('catalyst'), c.get('electrolyte'), r.get('absorber')):
        if extra and extra not in ids:
            ids.append(extra)
    return ids


def is_evaporation(t):
    """The drying-oven templates write evaporation as a reaction (liquid -> its vapour); in a container evaporation is a unit
    operation with a rate from the vapour pressure (world.unitops), so these stay with the drying instruments."""
    return all(sid.endswith('_vapor') for sid in t['products'])


def solution_templates():
    return [t for t in S.templates().values() if t['conditions'].get('phase') in SOLUTION_PHASES and not is_evaporation(t)]


# ==================================================================== alkaline ester hydrolysis (round 4 kinetics, world-side)
# Templates with rate.law 'alkaline_hydrolysis' (world_template_patches.json: the patched saponification_ethyl_acetate_naoh and
# the added ester x base templates, every number cited there) run here instead of the generic level-3 law:
#   rate = k(T) [OH-] C_E,aq V_aq      (second order, in the aqueous phase; Mabey & Mill, J. Phys. Chem. Ref. Data 7, 383 (1978)
#                                       sec. 4.3: k_B[OH-] is the base-promoted term of ester hydrolysis)
# * k(T) = k_ref exp(-Ea/R (1/T - 1/T_ref)) (the template's A and Ea_J_mol, level-3 form);
# * [OH-] = 10^(pH - 14) mol/L from the charge balance of the liquid (the FLLEX module's aqueous_pH: Na+/K+ against OH-, the
#   carbonate system, sulfate, carboxylates; Kw of 25 degC, so a hot wash is not corrected - stated), so NaOH, a carbonate or a
#   bicarbonate wash act through their own pH and acids carried over (acetic, sulfuric) take their share first;
# * the aqueous phase = water + inorganic species + water-miscible organics (octanol-water logP <= 0: methanol, ethanol, acetic
#   acid, acetone; assumption: the miscible ones go with the water), the organic phase = the other organic species;
# * C_E,aq: the whole ester when it all dissolves (no separate organic phase: the organic-phase species are within their water
#   solubilities); else the Raoult analogue for the solubility of a component of an organic mixture, C_E,aq = x_E C_E,sat
#   (x_E = mole fraction of the ester in the organic phase, C_E,sat = its water solubility, substances.water_solubility; MIT OCW
#   1.34 Waste Containment and Remediation Technology, Spring 2004, lecture 5 'Solubility of mixtures': "For compound mixtures,
#   analog of Raoult's Law applies: CW = Xt CDW"; Cline, Delfino and Rao, Environ. Sci. Technol. 25, 914 (1991) as its example
#   source); activity coefficients not modelled;
# * mixing: a stirred liquid (the container's stirred flag, which includes a swirl's mixed_until, or the FLLEX contactor's
#   well-mixed holdup) keeps the aqueous phase at that concentration (bulk reaction, the slow-reaction regime: Hatta number
#   sqrt(k1 D)/k_L ~ 0.1 for k1 = k[OH-] <= 0.1 1/s, D 1e-9 m2/s, k_L ~ 1e-4 m/s - assumption on k_L); an unstirred two-phase
#   liquid reacts no faster than the ester crosses the flat interface and reacts in the diffusion layer below it, flux
#   C_E,aq sqrt(D k1) per m2 (first-order reaction with diffusion into a stagnant liquid, Danckwerts, Gas-Liquid Reactions,
#   McGraw-Hill 1970, ch. 3: absorption with a first-order reaction, rate per area = C* sqrt(D k1)); D of the template
#   (rate.d_aq_m2_s), interface = the vessel's body cross-section (interior radius, else the low-form beaker rule of
#   unitops.surface_area_m2);
# * which base is consumed: the strongest one present in solution (NaOH > Na2CO3 > NaHCO3, BASE_RANK) - the OH- a reaction takes
#   is given back by the strongest base left (proton balance), so its template carries the stoichiometry:
#   ester + NaOH -> carboxylate + alcohol; ester + Na2CO3 + H2O -> carboxylate + alcohol + NaHCO3; ester + NaHCO3 ->
#   carboxylate + alcohol + CO2;
# * integration: the extent over a sub-step is n_lim (1 - exp(-r h / n_lim)) (n_lim = the ester or the base, whichever runs out
#   first), so a fast NaOH + ethyl acetate pair cannot overshoot; sub-steps of at most HYD_SUBSTEP_Z e-folds (numerical).
HYDROLYSIS_LAW = 'alkaline_hydrolysis'
BASE_RANK = ('sodium_hydroxide', 'potassium_hydroxide', 'sodium_carbonate', 'potassium_carbonate', 'sodium_bicarbonate',
             'potassium_bicarbonate')
HYD_SUBSTEP_Z = 0.25          # numerical: largest exponent r h / n_lim of one sub-step
HYD_MAX_SUBSTEPS = 40         # numerical: sub-steps per call at most (the exponential form keeps the last one bounded)


def is_hydrolysis(t):
    return (t.get('rate') or {}).get('law') == HYDROLYSIS_LAW


def hydrolysis_templates():
    return [t for t in S.templates().values() if is_hydrolysis(t)]


IONIC_RE = re.compile(r'(Na|K|Li)(?![a-z])')


def _miscible(sid):
    """Goes with the aqueous phase: water, inorganic species, salts of the alkali metals (a sodium carboxylate is ionic although
    its formula has C and H), organics with octanol-water logP <= 0 (assumption, module note)."""
    from .ledger import is_organic
    if sid == 'water' or not is_organic(sid) or IONIC_RE.search(S.table()[sid].get('formula') or ''):
        return True
    lp = S.logp(sid)
    return lp is not None and lp <= 0.0


def aqueous_state(liquid, T_K):
    """{'V_aq' m3, 'water' kg, 'org' {sid: mol of the organic-phase species}, 'two_phase' bool, 'oh' mol/m3} of a liquid
    {sid: kg} (the dissolved part included); None when it holds no water."""
    water = liquid.get('water', 0.0)
    if water <= 0:
        return None
    v_aq, org = 0.0, {}
    for sid, kg in liquid.items():
        if kg <= 0:
            continue
        if _miscible(sid):
            v_aq += kg / (S.density(sid) or 1000.0)
        else:
            org[sid] = kg / S.molar_mass(sid)
    load = 0.0                    # sum over the organic-phase species of amount / what the water alone would dissolve
    for sid, n in org.items():
        s = S.water_solubility(sid, T_K)
        load += float('inf') if not s else n * S.molar_mass(sid) / (s * water)
    from .bridges_fllex import aqueous_pH              # one charge balance for the whole world (late import: no cycle)
    pH = aqueous_pH((liquid,), max(v_aq, 1e-12))
    return {'V_aq': max(v_aq, 1e-12), 'water': water, 'org': org, 'two_phase': load > 1.0, 'pH': pH,
            'oh': 1000.0 * 10 ** (pH - 14.0)}


def ester_aqueous_conc(st, ester, T_K):
    """mol/m3 of the ester in the aqueous phase of state st (aqueous_state)."""
    if st.get('aq_kg') is not None:                     # the container's own two-phase split (world/lle.py)
        return st['aq_kg'].get(ester, 0.0) / S.molar_mass(ester) / st['V_aq']
    n = st['org'].get(ester, 0.0)
    if n <= 0:
        return 0.0
    whole = n / st['V_aq']
    if not st['two_phase']:
        return whole
    s = S.water_solubility(ester, T_K)
    if not s:
        return 0.0
    x = n / sum(st['org'].values())
    return min(whole, x * s * st['water'] / S.molar_mass(ester) / st['V_aq'])


def hydrolysis_k(t, T_K):
    r = t['rate']
    return float(r['A']) * math.exp(-float(r['Ea_J_mol']) / (R_J_MOL_K * T_K))


def interface_area_m2(c):
    inner = c.info.get('interior') or {}
    r = inner.get('radius_m')
    if not r:
        cap = c.capacity_m3 or 1e-4
        r = (cap / (math.pi / 4 * 1.4)) ** (1.0 / 3.0) / 2
    return math.pi * r * r


def hydrolysis_run(liquid, T_K, dt, templates, *, stirred=True, area_m2=None, ok=None, splitter=None):
    """Alkaline hydrolysis over dt on the liquid {sid: kg} (changed in place: reactants out, products in).  templates: the
    joined alkaline-hydrolysis templates; ok(t) -> bool gates a template (temperature window); stirred False with area_m2
    limits a two-phase liquid by its interface.  Returns {reaction_id: extent mol}."""
    by_ester = {}
    for t in templates:
        if ok is None or ok(t):
            by_ester.setdefault(t['rate']['ester'], []).append(t)
    out = {}
    if not by_ester:
        return out
    left, n_sub = float(dt), 0
    while left > 1e-12 and n_sub < HYD_MAX_SUBSTEPS:
        n_sub += 1
        st = aqueous_state(liquid, T_K)
        if st is not None and splitter is not None:     # read the container's two phases when the switch is on
            sp = splitter(liquid)
            st['two_phase'] = sp is not None
            if sp is not None:
                st.update(V_aq=max(sp['V_aq'], 1e-12), aq_kg=sp['aq'], pH=sp['pH'], oh=1000.0 * 10 ** (sp['pH'] - 14.0))
        if st is None or st['oh'] <= 0:
            break
        plan = []
        for ester, ts in by_ester.items():
            bases = [t for t in ts if liquid.get(t['rate']['base'], 0.0) > 0 and all(liquid.get(s, 0.0) > 0 for s in t['reactants'])]
            if not bases:
                continue
            t = min(bases, key=lambda x: BASE_RANK.index(x['rate']['base']) if x['rate']['base'] in BASE_RANK else len(BASE_RANK))
            k1 = hydrolysis_k(t, T_K) * st['oh']                                   # 1/s, pseudo-first order in the dissolved ester
            ce = ester_aqueous_conc(st, ester, T_K)
            r = k1 * ce * st['V_aq']                                              # mol/s
            if st['two_phase'] and not stirred and area_m2:
                r = min(r, ce * math.sqrt(float(t['rate']['d_aq_m2_s']) * k1) * area_m2)
            n_lim = min(liquid[s] / S.molar_mass(s) / float(nu) for s, nu in t['reactants'].items())
            if r > 0 and n_lim > 0:
                plan.append((t, r, n_lim))
        if not plan:
            break
        z = max(r * left / n_lim for _, r, n_lim in plan)
        h = left if z <= HYD_SUBSTEP_Z or n_sub == HYD_MAX_SUBSTEPS else left * HYD_SUBSTEP_Z / z
        for t, r, n_lim in plan:
            xi = n_lim * -math.expm1(-r * h / n_lim)
            if xi <= 0:
                continue
            for s, nu in t['reactants'].items():
                liquid[s] = max(0.0, liquid.get(s, 0.0) - float(nu) * S.molar_mass(s) * xi)
            for s, nu in t['products'].items():
                liquid[s] = liquid.get(s, 0.0) + float(nu) * S.molar_mass(s) * xi
            out[t['reaction_id']] = out.get(t['reaction_id'], 0.0) + xi
        left -= h
    return out


def hydrolyse_pools(org, aq, T_K, dt, templates=None):
    """Hook for a two-pool contactor (the FLLEX holdup: org and aq {sid: kg}, well mixed, the module's own model): alkaline
    hydrolysis over dt on the two pools taken together; the reactants leave each pool in proportion to its share, the products
    (carboxylate, alcohol, NaHCO3 / CO2) go to the aqueous pool (the next partition moves them).  Returns (org, aq, extents)."""
    tpl = templates if templates is not None else hydrolysis_templates()
    merged = dict(org)
    for s, kg in aq.items():
        merged[s] = merged.get(s, 0.0) + kg
    joined = [t for t in tpl if all(merged.get(s, 0.0) > 0 for s in t['reactants'])]
    if not joined:
        return org, aq, {}
    before = dict(merged)

    def window(t):
        lo, hi = t['conditions'].get('temperature_K', [0.0, float('inf')])
        return float(lo) <= T_K <= float(hi)
    ext = hydrolysis_run(merged, T_K, dt, joined, stirred=True, ok=window)
    if not ext:
        return org, aq, {}
    new_org, new_aq = dict(org), dict(aq)
    for s in set(before) | set(merged):
        d = merged.get(s, 0.0) - before.get(s, 0.0)
        if d < 0:
            tot = before[s]
            for pool in (new_org, new_aq):
                if pool.get(s, 0.0) > 0:
                    pool[s] = max(0.0, pool[s] + d * pool[s] / tot)
        elif d > 0:
            new_aq[s] = new_aq.get(s, 0.0) + d
    return new_org, new_aq, ext


class VesselKinetics:
    """Kinetics state of one container.  Templates join when all their reactants are first present together and stay."""

    def __init__(self, scope=None):
        self.scope = list(scope) if scope is not None else solution_templates()
        self.templates = []                       # joined templates, in library order
        self.extent_mol, self.limiting_start_mol, self.active = {}, {}, {}
        self.absorbed_einstein = {}
        self.heat_J = 0.0
        self.incident_einstein = 0.0
        self.charge_C = 0.0

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def moles(sid, masses):
        return masses.get(sid, 0.0) / S.molar_mass(sid)

    def limiting_extent(self, t, masses):
        avail = None
        for sid, nu in t['reactants'].items():
            cand = self.moles(sid, masses) / float(nu)
            avail = cand if avail is None else min(avail, cand)
        return max(0.0, avail or 0.0)

    @staticmethod
    def liquid_volume(masses):
        v = 0.0
        for sid, m in masses.items():
            rho = S.density(sid)
            if rho and S.table()[sid].get('phase') != 'gas':
                v += m / rho
        return v

    def join(self, masses):
        """Templates of the scope whose reactants are all present now join (and stay)."""
        have = {t['reaction_id'] for t in self.templates}
        for t in self.scope:
            if t['reaction_id'] in have:
                continue
            if all(masses.get(sid, 0.0) > 0 for sid in t['reactants']):
                rid = t['reaction_id']
                self.templates.append(t)
                self.extent_mol[rid] = 0.0
                self.limiting_start_mol[rid] = self.limiting_extent(t, masses)
                self.active[rid] = False
                if int(t['rate']['level']) == 4:
                    self.absorbed_einstein[rid] = 0.0

    def conditions(self, t, T, masses, stirred):
        c = t['conditions']
        lo, hi = c.get('temperature_K', [0.0, float('inf')])
        if not (float(lo) <= T <= float(hi)):
            return False
        for gate in (c.get('catalyst'), c.get('electrolyte')):
            if gate and masses.get(gate, 0.0) <= 0:
                return False
        if c.get('requires_stirring') and not stirred:
            return False
        return True

    @staticmethod
    def in_band(t, lam):
        lo, hi = t['rate']['wavelength_band_m']
        return lam > 0 and float(lo) <= lam <= float(hi)

    # ---------------------------------------------------------------- drives
    def _absorbances(self, masses, lam, path_m, background):
        vol = max(self.liquid_volume(masses), 1e-12)
        a_tot = float(background)
        seen = set()
        for t in self.templates:
            if int(t['rate']['level']) != 4 or not self.in_band(t, lam):
                continue
            ab = t['rate']['absorber']
            if ab in seen:
                continue
            seen.add(ab)
            a_tot += float(t['rate']['molar_absorptivity_m2_mol']) * self.moles(ab, masses) / vol * path_m
        return a_tot, vol

    def _shares(self, T, masses, stirred, lam):
        shares = {}
        live = {t['reaction_id']: self.conditions(t, T, masses, stirred) and self.limiting_extent(t, masses) > 0
                for t in self.templates if int(t['rate']['level']) in DRIVEN_LEVELS}
        count = {}
        for t in self.templates:
            if int(t['rate']['level']) == 4 and live[t['reaction_id']] and self.in_band(t, lam):
                count[t['rate']['absorber']] = count.get(t['rate']['absorber'], 0) + 1
        for t in self.templates:
            if int(t['rate']['level']) == 4:
                shares[t['reaction_id']] = 1.0 / max(1, count.get(t['rate']['absorber'], 0))
        eta = sum(float(t['rate']['faradaic_efficiency']) for t in self.templates
                  if int(t['rate']['level']) == 5 and live[t['reaction_id']])
        for t in self.templates:
            if int(t['rate']['level']) == 5:
                shares[t['reaction_id']] = 1.0 / eta if eta > 1.0 else 1.0
        return shares

    # ---------------------------------------------------------------- one step
    def _rate_extent(self, t, T, masses, dt, shares, current):
        rate = t['rate']
        level = int(rate['level'])
        rid = t['reaction_id']
        if level == 1:
            if self.limiting_start_mol[rid] <= 0:
                self.limiting_start_mol[rid] = self.limiting_extent(t, masses)
            return self.limiting_start_mol[rid] / float(rate['duration_s']) * dt
        if level == 2:
            k = (1.0 / float(rate['time_constant_s'])) * float(rate.get('q10', 1.0)) ** ((T - float(rate['reference_temperature_K'])) / 10.0)
            return self.limiting_extent(t, masses) * -math.expm1(-k * dt)
        if level == 3:
            k = float(rate['A']) * math.exp(-float(rate['Ea_J_mol']) / (R_J_MOL_K * T))
            if int(rate.get('order', 1)) == 1:
                return self.limiting_extent(t, masses) * -math.expm1(-k * dt)
            vol = max(self.liquid_volume(masses), 1e-12)
            sids = list(t['reactants'])
            conc = [self.moles(s, masses) / vol for s in sids]
            return k * conc[0] * (conc[1] if len(conc) > 1 else conc[0]) * vol * dt
        if level == 5:
            eta = float(rate['faradaic_efficiency']) * shares.get(rid, 1.0)
            return eta * abs(current) * dt / (float(rate['n_electrons']) * F_C_MOL)
        raise ValueError('unknown rate level %r in %s' % (level, rid))

    @staticmethod
    def available(c, t, dissolved_only):
        """The masses a template sees: the whole ledger (Matterix), or with dissolved_only the dissolved part of every reactant
        that is solid at the container's temperature (an undissolved solid does not react at the solution rate)."""
        if not dissolved_only:
            return c.masses
        solids = [sid for sid in t['reactants'] if S.ledger_phase(sid, c.temperature_K) == 'solid']
        if not solids:
            return c.masses
        liquid, _, _ = c.phases()
        eff = dict(c.masses)
        for sid in solids:
            eff[sid] = liquid.get(sid, 0.0)
        return eff

    def step(self, c, dt, dissolved_only=True):
        """Advance container ``c`` by dt seconds (its temperature, stirring and drives as they are now)."""
        masses = c.masses
        self.join(masses)
        if not self.templates:
            return
        T = c.temperature_K
        q_inc = float(c.drives.get('photon_flux_einstein_s') or 0.0)
        lam = float(c.drives.get('wavelength_m') or 0.0)
        current = float(c.drives.get('cell_current_A') or 0.0)
        has_light = any(int(t['rate']['level']) == 4 for t in self.templates)
        has_current = any(int(t['rate']['level']) == 5 for t in self.templates)
        if has_light:
            self.incident_einstein += q_inc * dt
        if has_current:
            self.charge_C += current * dt
        shares = self._shares(T, masses, c.stirred, lam) if (has_light or has_current) else {}
        start = dict(masses) if has_light else None
        if has_light:
            path = float(c.info.get('optical_path_length_m') or 0.0)
            a_tot, vol = self._absorbances(start, lam, path, c.info.get('background_absorbance') or 0.0)
        heat = 0.0
        for t in self.templates:
            rid = t['reaction_id']
            if is_hydrolysis(t):                # alkaline ester hydrolysis: its own aqueous-phase law, after this loop
                continue
            level = int(t['rate']['level'])
            active = self.conditions(t, T, masses, c.stirred)
            self.active[rid] = active
            seen = self.available(c, t, dissolved_only)
            avail = self.limiting_extent(t, seen)
            self.limiting_start_mol[rid] = max(self.limiting_start_mol[rid], avail + self.extent_mol[rid])
            mc = t['rate'].get('max_conversion')
            if mc is not None:
                avail = min(avail, max(0.0, float(mc) * self.limiting_start_mol[rid] - self.extent_mol[rid]))
            if not active:
                continue
            lo = 0.0
            if level == 4:
                r = t['rate']
                if path <= 0 or not self.in_band(t, lam) or a_tot <= 0:
                    continue
                a = float(r['molar_absorptivity_m2_mol']) * self.moles(r['absorber'], start) / vol * path
                q_abs = q_inc * a / a_tot * -math.expm1(-LN10 * a_tot) * shares.get(rid, 1.0)
                sp = r.get('quantum_yield_species')
                nu = float(t['products'].get(sp, t['reactants'].get(sp, 1.0))) if sp else 1.0
                xi = float(r['quantum_yield']) * q_abs * dt / nu
                self.absorbed_einstein[rid] += q_abs * dt
            elif level == 2 and t['rate'].get('equilibrium_constant'):
                xi_eq, lo = self.equilibrium_extent(t, T, seen, masses)
                k = (1.0 / float(t['rate']['time_constant_s'])) * float(t['rate'].get('q10', 1.0)) ** ((T - float(t['rate']['reference_temperature_K'])) / 10.0)
                if xi_eq >= 0:              # forward: the template's first-order step in the limiting reactant, up to equilibrium
                    xi = min(xi_eq, avail * -math.expm1(-k * dt))
                else:                       # back (hydrolysis): the same first-order step in the limiting product (assumption)
                    xi = max(xi_eq, lo * -math.expm1(-k * dt))
            else:
                xi = self._rate_extent(t, T, seen, dt, shares, current)
            xi = min(max(lo, xi), avail)
            if xi == 0:
                continue
            for sid, nu in t['reactants'].items():
                c.add(sid, -min(float(nu) * S.molar_mass(sid) * xi, masses.get(sid, 0.0)))
            for sid, nu in t['products'].items():
                c.add(sid, float(nu) * S.molar_mass(sid) * xi)
            self.extent_mol[rid] += xi
            dH = t.get('enthalpy_J_per_mol')
            if dH is not None and level not in DRIVEN_LEVELS:
                heat -= float(dH) * xi
        heat += self._hydrolysis(c, dt, T)
        self.heat_J += heat

    def _hydrolysis(self, c, dt, T):
        """The joined alkaline-hydrolysis templates on container c over dt (module note above); returns the heat released."""
        hyd = [t for t in self.templates if is_hydrolysis(t)]
        if not hyd:
            return 0.0
        for t in hyd:
            self.active[t['reaction_id']] = False
        liquid, _, _ = c.phases()
        if liquid.get('water', 0.0) <= 0:
            return 0.0
        work = dict(liquid)
        from . import lle as LLE
        ext = hydrolysis_run(work, T, dt, hyd, stirred=c.stirred, area_m2=interface_area_m2(c),
                             ok=lambda t: self.conditions(t, T, c.masses, c.stirred),
                             splitter=(lambda liq: LLE.split(liq, T)) if LLE.enabled(c) else None)
        if not ext:
            return 0.0
        for sid in set(work) | set(liquid):
            d = work.get(sid, 0.0) - liquid.get(sid, 0.0)
            if d < 0:
                c.add(sid, -min(-d, c.masses.get(sid, 0.0)))
            elif d > 0:
                c.add(sid, d)
        heat = 0.0
        diss = None
        for t in hyd:
            rid = t['reaction_id']
            xi = ext.get(rid, 0.0)
            if xi <= 0:
                continue
            self.active[rid] = True
            self.extent_mol[rid] += xi
            salt = t['rate'].get('salt')            # the carboxylate is made in the water: it is in solution (as FLLEX deliveries)
            if salt and S.ledger_phase(salt, T) == 'solid':
                diss = c.info.setdefault('dissolved', set()) if diss is None else diss
                diss.add(salt)
            dH = t.get('enthalpy_J_per_mol')
            if dH is not None:
                heat -= float(dH) * xi
        return heat

    @staticmethod
    def equilibrium_K(t, T):
        """K of a reversible template at T: rate.equilibrium_constant, with van 't Hoff from equilibrium_T_ref_K when the
        template gives equilibrium_dH_J_mol."""
        r = t['rate']
        K = float(r['equilibrium_constant'])
        dH, tref = r.get('equilibrium_dH_J_mol'), r.get('equilibrium_T_ref_K')
        if dH is not None and tref:
            K *= math.exp(-float(dH) / R_J_MOL_K * (1.0 / T - 1.0 / float(tref)))
        return K

    def equilibrium_extent(self, t, T, seen, masses):
        """(extent still to go to equilibrium from the current composition, signed - negative runs back; the most negative
        extent the products allow).  K on mole fractions, x_i = n_i / n over the reactants' and products' moles plus the rest
        of the liquid (n_rest fixed): prod (n_p + nu xi)^nu / prod (n_r - nu xi)^nu x n^(-dnu) = K, solved by bisection."""
        K = self.equilibrium_K(t, T)
        n_r = {sid: self.moles(sid, seen) for sid in t['reactants']}
        n_p = {sid: self.moles(sid, masses) for sid in t['products']}
        hi = min(n / float(nu) for sid, nu in t['reactants'].items() for n in (n_r[sid],))
        lo = -min(n / float(nu) for sid, nu in t['products'].items() for n in (n_p[sid],))
        if hi - lo <= 0:
            return 0.0, lo
        dnu = sum(float(v) for v in t['products'].values()) - sum(float(v) for v in t['reactants'].values())
        n_rest = sum(m / S.molar_mass(sid) for sid, m in masses.items()
                     if sid not in n_r and sid not in n_p and S.ledger_phase(sid, T) == 'liquid')
        lnK = math.log(K)

        def f(xi):
            v = -lnK
            n_tot = n_rest + sum(n_r.values()) + sum(n_p.values()) + dnu * xi
            for sid, nu in t['products'].items():
                v += float(nu) * math.log(max(n_p[sid] + float(nu) * xi, 1e-300))
            for sid, nu in t['reactants'].items():
                v -= float(nu) * math.log(max(n_r[sid] - float(nu) * xi, 1e-300))
            return v - dnu * math.log(max(n_tot, 1e-300))
        a, b = lo, hi
        for _ in range(80):
            mid = 0.5 * (a + b)
            if f(mid) < 0:
                a = mid
            else:
                b = mid
        return 0.5 * (a + b), lo

    def progress(self, rid):
        start = self.limiting_start_mol.get(rid, 0.0)
        return min(1.0, max(0.0, self.extent_mol.get(rid, 0.0) / start)) if start > 0 else 0.0

    def report(self):
        return {t['reaction_id']: {'extent_mol': self.extent_mol[t['reaction_id']], 'progress': self.progress(t['reaction_id']),
                                   'active': self.active[t['reaction_id']]} for t in self.templates}
