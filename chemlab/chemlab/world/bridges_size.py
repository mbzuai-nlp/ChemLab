"""Particle, pore and surface characterisation in the material world.

The instruments of the characterisation room (layout station ``characterization``) measure what really is in the sample the robot
gives them: the particle-size distribution (PSD) of every undissolved solid is the world's (world/powder.py), the
optical, pore and sorption properties of the materials are cited below, and each runtime receives the sample through a trusted-host
entry added for this round (``load_world_sample`` and kin; the runtimes' own sample.load capabilities take library reference
samples only).  What an operator enters (refractive index, viscosity, sample mass) stays the agent's: a wrong entry gives a wrong
result, as on the real instrument.

Bridges (instrument -> what goes in, what the world decides; host entry = the runtime's round-5 trusted-host method):
* ``antonpaar_psa1190`` laser diffraction: the wet dispersion unit (instrument part ``psa_tank``, water only) and the dry-feed
  hopper (``psa_hopper``).  A spatula portion is scraped in; the ledger decides what dissolves in the tank water; the undissolved
  solid goes to the runtime with its PSD (powder.combined, volume basis) and its TRUE complex refractive index (OPTICS); the agent's
  method.configure n/k drive the inversion (host load_world_sample).
* ``antonpaar_litesizerdls`` DLS: a 10 mm cuvette (drawer: PS disposable / quartz) with the dilute dispersion; the number PSD of the
  dispersed particles (powder book; COLLOIDS for the lab's latex standard) and the dispersant's TRUE viscosity / RI (DISPERSANTS,
  NIST SRD 69) - the entered values drive the analysis (host load_world_sample).
* ``antonpaar_saxspace`` SAXS: a small vial on the sample bench becomes a bench sample of polydisperse spheres (evaluator
  sample.provide, model_spheres; no runtime change).
* ``antonpaar_autosorb6100`` N2 physisorption: the tube of an analysis station (parts ``autosorb_tube_1..3``); the TRUE N2 77 K
  isotherm from the world's BET surface and cited pores (n2_isotherm; host load_world_sample); the entered mass is the agent's.
* ``antonpaar_poremaster60`` mercury intrusion: the penetrometer (part); the TRUE intrusion curve from the bed packing and cited
  pores (hg_intrusion; host load_world_sample).
* ``micromeritics_autochemiii`` chemisorption: the U-tube (part); pulse-CO capacity of Pd / Pt from the metal dispersion of the
  world PSD (metal_dispersion; evaluator sample.load, no runtime change).
* ``surface_dvsresolution`` vapour sorption: the sample pan and the humidifier bottle (parts); the TRUE water-sorption curve at
  25 C (water_isotherm: deliquescence, solution water activity, surface film; host load_world_sample).
* ``microtrac_turbiscanlab`` dispersion stability: a 20 mL TURBISCAN vial (drawer); the TRUE Stokes inputs (volume-median size,
  volume fraction, densities, viscosity) and the Mie scattering coefficient at 880 nm (host load_world_sample).
* ``freeman_ft4powder`` powder rheometer (held-out class mechanical): the test vessel (part); the CITED library record of the
  material (FT4_MATERIAL), world bulk density and Kozeny-Carman permeability (evaluator sample.load, no runtime change).
* ``antonpaar_litesizerdia`` dynamic image analysis: the liquid-module tank (part); number size quantiles of the world PSD and a
  stated shape from its sphericity (shape_quantiles; host load_world_sample).
Templates: labtasks/l4_size.py.  Tests: tests_world/test_bridge_size.py.

Optical constants (OPTICS): the real refractive index n(lambda) at the runtime's two laser lines (635 and 830 nm) from cited
dispersion formulas (Sellmeier fits as tabulated by refractiveindex.info for the cited papers); birefringent crystals use the
orientation average (2 n_o + n_e) / 3 (stated: a powder presents every orientation).  Imaginary part: these crystals are
transparent at 635-830 nm (absorption index below 1e-5 in the cited fits' range), but an irregular, rough, slightly impure grain
scatters like a sphere with some absorption: the world gives them an effective K_POWDER = 0.01 (stated assumption: the imaginary part
laser-diffraction practice uses for irregular 'transparent' powders; a smaller value makes the Mie ripples of perfect spheres
dominate the forward model, which real powders do not show).  A solid without a cited entry gets DEFAULT_OPTICS (stated assumption: an organic molecular crystal, n 1.55)
and the bridge records that the truth is assumed.
"""
import math

from . import powder as W
from . import substances as S
from . import written as NW
from .bridges import BRIDGES, Bridge
from .ledger import Container
from .world import WorldError

# ======================================================================== optical constants of solids (module doc)
K_POWDER = 0.01                     # stated assumption (module doc)
_GHOSH = 'G. Ghosh, Opt. Commun. 163, 95-102 (1999), doi:10.1016/S0030-4018(99)00091-7 (Sellmeier, room temperature)'
_LI = 'H. H. Li, J. Phys. Chem. Ref. Data 5, 329-528 (1976), doi:10.1063/1.555536 (297 K)'
SELLMEIER = {
    # name: (A, [(B, C), ...]) with n^2 - 1 = A + sum B l^2 / (l^2 - C), l in um, C in um^2
    'calcite_o': (0.73358749, [(0.96464345, 1.94325203e-2), (1.82831454, 120.0)]),
    'calcite_e': (0.35859695, [(0.82427830, 1.06689543e-2), (0.14429128, 120.0)]),
    'quartz_o': (0.28604141, [(1.07044083, 1.00585997e-2), (1.10202242, 100.0)]),
    'sapphire_o': (0.0, [(1.4313493, 0.0726631 ** 2), (0.65054713, 0.1193242 ** 2), (5.3414021, 18.028251 ** 2)]),
    'fused_silica': (0.0, [(0.6961663, 0.0684043 ** 2), (0.4079426, 0.1162414 ** 2), (0.8974794, 9.896161 ** 2)]),
    'nacl': (0.00055, [(0.19800, 0.050 ** 2), (0.48398, 0.100 ** 2), (0.38696, 0.128 ** 2), (0.25998, 0.158 ** 2),
                       (0.08796, 40.50 ** 2), (3.17064, 60.98 ** 2), (0.30038, 120.34 ** 2)]),
    'kbr': (0.39408, [(0.79221, 0.146 ** 2), (0.01981, 0.173 ** 2), (0.15587, 0.187 ** 2), (0.17673, 60.61 ** 2),
                      (2.06217, 87.72 ** 2)]),
    'polystyrene': (0.0, [(1.4435, 0.020216)]),
}


def sellmeier_n(name, lam_m):
    a, terms = SELLMEIER[name]
    l2 = (lam_m * 1e6) ** 2
    return math.sqrt(1.0 + a + sum(b * l2 / (l2 - c) for b, c in terms))


def _zno_o(lam_m):
    """ZnO ordinary ray: n^2 = 2.81418 + 0.87968 l^2 / (l^2 - 0.3042^2) - 0.00711 l^2 (W. L. Bond, J. Appl. Phys. 36, 1674 (1965);
    form of the Handbook of Optics 3rd ed. vol. 4, as tabulated by refractiveindex.info)."""
    l2 = (lam_m * 1e6) ** 2
    return math.sqrt(2.81418 + 0.87968 * l2 / (l2 - 0.3042 ** 2) - 0.00711 * l2)


OPTICS = {   # sid -> (n(lambda_m) function, source)
    'calcium_carbonate': (lambda l: (2 * sellmeier_n('calcite_o', l) + sellmeier_n('calcite_e', l)) / 3.0,
                          'calcite, orientation average (2 n_o + n_e)/3 of ' + _GHOSH),
    'aluminium_oxide': (lambda l: sellmeier_n('sapphire_o', l),
                        'corundum (sapphire) ordinary ray: I. H. Malitson and M. J. Dodge, J. Opt. Soc. Am. 62, 1405 (1972) '
                        '(n_e is 0.008 lower: neglected)'),
    'silica': (lambda l: sellmeier_n('fused_silica', l),
               'amorphous silica (fused silica): I. H. Malitson, J. Opt. Soc. Am. 55, 1205-1208 (1965) - the lab\'s silica powders '
               '(flash silica gel, precipitated silica) are amorphous; crystalline quartz would read about 0.09 higher (' + _GHOSH + ')'),
    'celite_545': (lambda l: sellmeier_n('fused_silica', l),
                   'diatomaceous earth (amorphous silica) taken as fused silica: Malitson 1965 (stated: flux-calcined grades hold '
                   'some cristobalite, n 1.48)'),
    'sodium_chloride': (lambda l: sellmeier_n('nacl', l), 'NaCl: ' + _LI),
    'potassium_bromide': (lambda l: sellmeier_n('kbr', l), 'KBr: ' + _LI),
    'zinc_oxide': (_zno_o, 'ZnO ordinary ray: W. L. Bond, J. Appl. Phys. 36, 1674-1677 (1965)'),
    'polystyrene': (lambda l: sellmeier_n('polystyrene', l),
                    'polystyrene: N. Sultanova, S. Kasarova, I. Nikolov, Acta Phys. Pol. A 116, 585-587 (2009)'),
    'polystyrene_latex': (lambda l: sellmeier_n('polystyrene', l),
                          'polystyrene: N. Sultanova, S. Kasarova, I. Nikolov, Acta Phys. Pol. A 116, 585-587 (2009)'),
}
DEFAULT_N = 1.55                    # stated assumption: an organic molecular crystal without a cited index (module doc)
LASER_M = (635e-9, 830e-9)          # the PSA runtime's laser lines


def optics(sid):
    """{'n635', 'k635', 'n830', 'k830', 'source', 'assumed'} - the TRUE complex refractive index of solid sid (module doc)."""
    e = OPTICS.get(sid)
    if e is None:
        return {'n635': DEFAULT_N, 'k635': K_POWDER, 'n830': DEFAULT_N, 'k830': K_POWDER, 'assumed': True,
                'source': 'no cited refractive index for %s: stated assumption n %.2f (organic molecular crystal)' % (sid, DEFAULT_N)}
    fn, src = e
    return {'n635': round(fn(LASER_M[0]), 5), 'k635': K_POWDER, 'n830': round(fn(LASER_M[1]), 5), 'k830': K_POWDER,
            'assumed': False, 'source': src}


# ======================================================================== shared helpers
def _part(world, cid, iid, slot, name, capacity_m3, label, graspable=False, empty_mass_kg=0.0):
    """A fixed sample space of an instrument (a dispersion tank, a hopper) as a ledger container the robot fills but cannot pick up;
    not in the labware catalog (it is part of the instrument) - the pattern of bridges_liquid._internal.  ``graspable`` (bet-1 11-07): a
    part the operator takes off the instrument and puts back (the Autosorb sample cell) - the bridge's check_remove / check_place say when."""
    c = world.containers.get(cid)
    if c is not None:
        return c
    c = Container(cid, 'instrument_part.%s' % cid, capacity_m3=capacity_m3, empty_mass_kg=empty_mass_kg, closure=None,
                  location={'instrument': iid, 'slot': slot}, label=label, temperature_K=world.ambient_K, family='instrument_sample_space',
                  info={'graspable': bool(graspable), 'name': name, 'brim_capacity_m3': capacity_m3, 'interior': {}, 'part_of': iid})
    world.containers[cid] = c
    return c


def _empty(c):
    """Take everything out of container c (to the instrument's waste); returns {sid: kg}."""
    out = dict(c.masses)
    for sid in list(c.masses):
        c.add(sid, -c.masses[sid])
    W.clear(c)
    return out


def _scale(c, f):
    """Keep the share f of everything in c (an instrument drained part of it)."""
    for sid in list(c.masses):
        c.add(sid, -c.masses[sid] * (1.0 - f))


PS_CUVETTE_TYPE = 'labware.brand_ps_macro_cuvette_759005'
QS_CUVETTE_TYPE = 'labware.hellma_100_10_40_quartz_cuvette'


def _liquid_m3(liquid):
    return sum(kg / (S.density(sid) or 1000.0) for sid, kg in liquid.items())


def psd_summary(p):
    """A short truth summary of a PSD for the evaluator's notes."""
    if not p:
        return None
    return {k: (round(v, 12) if isinstance(v, float) else v) for k, v in W.stats(p).items()}


def solid_view(c):
    """(undissolved {sid: kg}, combined volume-basis PSD or None, main species, volume-mean true density) of container c."""
    _, solid, _ = c.phases()
    solid = {k: v for k, v in solid.items() if v > W.TINY_KG}
    if not solid:
        return {}, None, None, None
    p = W.combined(c, 'volume', solid)
    main = max(solid, key=solid.get)
    tot = sum(solid.values())
    vol = sum(kg / (S.density(sid) or 1500.0) for sid, kg in solid.items())
    return solid, p, main, tot / vol


DRAWER = 'characterization_drawer'          # layout.EXTRA_PLACES: C1-C20
DRAWER_STOCK = {   # what the drawer holds at the start of the day, by the instrument that needs it: (id prefix, catalog type, positions)
    # Litesizer starter kit (manual D51IB001EN-C Table 4-2 p.16-17): disposable PS cuvettes 10 x 10 x 45 mm (mat. no. 164435) - the
    # catalog's BRAND 759005 PS macro cuvette (10 mm, 2.5-4.5 mL) stands in for them; quartz cuvettes for organic dispersants
    # (manual Table 7-2 p.27): two Hellma 100-QS the room keeps for the Litesizer (stated)
    'cuvette_dls': ('cuvette_dls', PS_CUVETTE_TYPE, ['C1', 'C2', 'C3', 'C4']),
    'cuvette_dlsq': ('cuvette_dlsq', QS_CUVETTE_TYPE, ['C5', 'C6']),
    # TURBISCAN standard 20 mL glass vials, disposable (scripts/labware/size_ware.py; TURBISCAN brochure 'STANDARD VIALS (20 ML)')
    'turbiscan_vial': ('ts_vial', 'labware.microtrac_turbiscan_vial_20ml', ['C7', 'C8', 'C9', 'C10', 'C11', 'C12']),
}


def stock_drawer(world, *what):
    """Put the drawer's clean, empty consumables of kinds ``what`` into the ledger (<prefix>_1 ... one per position), unless taken."""
    if DRAWER not in world.places:
        return
    for kind in what:
        prefix, tid, positions = DRAWER_STOCK[kind]
        if tid not in world.catalog():
            continue
        for k, pos in enumerate(positions, 1):
            cid = '%s_%d' % (prefix, k)
            if cid in world.containers or pos not in world.places[DRAWER]['positions'] or \
                    world.occupant({'place': DRAWER, 'position': pos}) is not None:
                continue
            world.new_container(cid, tid, {'place': DRAWER, 'position': pos},
                                label='clean, empty %s' % (world.catalog()[tid].get('name_en') or tid))


# ======================================================================== Anton Paar PSA 1190 (laser diffraction)
PSA = 'antonpaar_psa1190'
PSA_TANK, PSA_HOPPER = 'psa_tank', 'psa_hopper'
PSA_TANK_FULL_M3 = 0.00045          # the runtime's tank capacity (liquid.fill TANK_CAPACITY) and its 440 mL level switch
PSA_TANK_MIN_M3 = 0.00044
PSA_TANK_BRIM_M3 = 0.00050          # assumption: the wet unit's tank holds about 50 mL above its fill level before it overflows
PSA_HOPPER_M3 = 1.0e-4              # assumption: a 100 mL dry-feed hopper (no volume in the brochure)
PSA_LID_OPEN_M = 0.12               # the runtime's sample access: tank lid slide >= 0.12 m, dry hood lift >= 0.15 m
PSA_HOOD_OPEN_M = 0.15
WATER_ONLY = 0.99                   # the standard wet unit runs on water: liquid poured in must be at least 99 % water (mass)
PSA_AIR_MIN_MOL, PSA_AIR_TOPUP_MOL = 5.0, 50.0   # assumption: the dry jet disperser is fed from the lab's compressed-air line (the
                                                 # runtime books it as a finite inventory: the bridge keeps it topped up, noted)



# a3form R4): dry-feed rules refuse a wet source, not a dried powder with its normal residual moisture (a dried bed
# never reaches exactly 0 kg of liquid).  Tolerance: liquid up to 1 % of the solid's mass (stated assumption: free-flowing powders
# as fed to dry laser diffraction / gas sorption hold up to about this much water).
DRY_TOLERANCE = 0.01


def _wet(src):
    liquid, solid, _ = src.phases()
    lq, sd = sum(liquid.values()), sum(solid.values())
    return lq > 0 and lq > DRY_TOLERANCE * sd

class PSA1190Bridge(Bridge):
    """Anton Paar PSA 1190: a spatula portion of powder into the wet unit's tank (or the dry hopper) becomes the runtime's sample
    (host load_world_sample: the world PSD of the undissolved solid + its true refractive index).  The tank is filled with water by
    pouring (the standard liquid unit; organic dispersants need the Small Volume Unit - brochure E27IP001EN-E 'Small Volume Unit ...
    suitable for aggressive solvents', not installed); the runtime's drain empties it.  Evaluator notes: registrations (truth PSD,
    optics, what dissolved) and runs (the method entered at start, the frozen result)."""
    slots = {'tank': {'fits': ('instrument_sample_space',),
                      'about': 'wet dispersion unit: tank with stirrer, pumps and ultrasound, 450 mL of water when full (filled by '
                               'pouring water in with the lid open; emptied by the drain).  The sample goes in with a spatula '
                               '(`chemlab robot scrape --from JAR --to psa_tank --mass ...`) after the background of the clean '
                               'water was measured; the amount sets the obscuration'},
             'hopper': {'fits': ('instrument_sample_space',),
                        'about': 'dry-feed hopper (dry mode, hood lifted): at least 1 g of powder by spatula; the measurement '
                                 'feeds it through the Venturi disperser and uses it up'}}
    PASSIVE_SLOTS = ('tank', 'hopper')

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.tank = _part(world, PSA_TANK, iid, 'tank', 'wet dispersion unit of the PSA 1190', PSA_TANK_BRIM_M3,
                          'wet dispersion unit (tank) of the PSA 1190')
        self.hopper = _part(world, PSA_HOPPER, iid, 'hopper', 'dry-feed hopper of the PSA 1190', PSA_HOPPER_M3,
                            'dry-feed hopper of the PSA 1190')
        rt = self.host
        rho_l = (rt.plant or {}).get('liquid_density_kg_m3', 998.2)
        if rt.liquid > 1e-12 and not self.tank.masses:          # the default lab: the tank was filled with water by the set-up
            self.tank.add('water', rt.liquid * rho_l)
        self._liq = rt.liquid                                   # runtime liquid (m3) the tank's water mirrors
        self._reg = None                                        # what the runtime holds of world solid (dict) or None
        self.runs = []
        self._label()

    def _label(self, extra=None):
        """What the operator sees in the tank / hopper (`chemlab robot look psa_tank`): fill level and whose sample is in it."""
        rt = self._rt()
        held = float(rt.wet.sum() + rt.settled.sum())
        lvl = '%.0f mL of liquid%s' % (rt.liquid * 1e6, ' (below the 440 mL level switch)' if 0 < rt.liquid < PSA_TANK_MIN_M3 else '')
        if rt.liquid <= 1e-12:
            lvl = 'empty'
        if held > 1e-12 and not (self._reg and self._reg.get('slot') == 'tank'):
            who = 'holds the previous user\'s sample (drain the tank before a new sample)'
        elif held > 1e-12:
            who = 'holds your sample'
        else:
            who = 'no sample in it' + (' (background measured)' if rt.bg_ready and rt.method.get('mode') == 'wet' else '')
        self.tank.label = 'wet dispersion unit of the PSA 1190: %s, %s%s' % (lvl, who, ('; ' + extra) if extra else '')
        hp = float(rt.hopper.sum())
        self.hopper.label = 'dry-feed hopper of the PSA 1190: %s' % ('holds powder' if hp > 1e-12 else 'empty')

    # ---------------------------------------------------------------- access
    def _rt(self):
        return self.host

    def prepare_clean(self):
        """Task-world helper (the lab operator at the start of the day): drain the wet unit, refill it with 450 mL of water from the
        lab's water system and measure the background of the clean water (wet mode, lid closed at the end).  Advances the lab clock
        by about 90 s (the caller resets the task clock)."""
        b = self.world.backend
        rt = self._rt()
        if rt.liquid > 0:
            self.ev_invoke('liquid.drain', {})
            b.advance(30.0)
        self.ev_invoke('tank_lid.set', {'slide_m': 0.17})
        rho = (rt.plant or {}).get('liquid_density_kg_m3', 998.2)
        r = self.ev_invoke('liquid.fill', {'volume_m3': PSA_TANK_FULL_M3})
        if r.get('status') == 'succeeded':
            self.tank.add('water', PSA_TANK_FULL_M3 * rho)
            self._liq = self._rt().liquid
        self.ev_invoke('tank_lid.set', {'slide_m': 0.0})
        self.ev_invoke('background.start', {})
        b.advance(61.0)
        self.note(operator='drained, refilled with water, background measured', ready=self._rt().bg_ready)
        self._label()
        return self._rt().bg_ready

    def check_place(self, c, slot):
        raise WorldError('DOES_NOT_FIT', 'the %s of %s is part of the instrument: nothing is set into it.' % (slot, self.iid),
                         'scrape a spatula portion of the powder into %s (wet) or %s (dry); pour water into %s.' % (
                             PSA_TANK, PSA_HOPPER, PSA_TANK))

    def _access(self, slot):
        rt = self._rt()
        if rt.phase == 'running':
            raise WorldError('BUSY', '%s is running (%s).' % (self.iid, rt.stage), 'wait for it to finish (`chemlab wait JOB`).')
        mode = rt.method.get('mode')
        if slot == 'tank':
            if mode != 'wet':
                raise WorldError('WRONG_MODE', 'the dispersion mode of %s is dry: the liquid unit is not in use.' % self.iid,
                                 'select wet mode first (`chemlab run %s method mode=wet`), or use the hopper.' % self.iid)
            if rt.tanklid < PSA_LID_OPEN_M:
                raise WorldError('LID_CLOSED', 'the tank lid of %s is closed.' % self.iid,
                                 'open it: `chemlab run %s unload` (opens the tank lid in wet mode).' % self.iid)
        else:
            if mode != 'dry':
                raise WorldError('WRONG_MODE', 'the dispersion mode of %s is wet: the dry feed is not in use.' % self.iid,
                                 'select dry mode first (`chemlab run %s method mode=dry`, tank drained).' % self.iid)
            if rt.dryhood < PSA_HOOD_OPEN_M:
                raise WorldError('LID_CLOSED', 'the dry-feed hood of %s is down.' % self.iid,
                                 'lift it: `chemlab run %s unload` (lifts the dry hood in dry mode).' % self.iid)

    def check_reach(self, c, slot, verb):
        self._access(slot)

    def check_fill(self, c, slot):
        self._access(slot)

    def check_fill_from(self, c, slot, src):
        liquid, _, _ = src.phases()
        tot = sum(liquid.values())
        if slot == 'hopper' and _wet(src):
            raise WorldError('DRY_ONLY', 'the dry-feed hopper of %s takes dry powder only.' % self.iid,
                             'use the wet unit (psa_tank) for a suspension.')
        if slot == 'tank' and tot > 0 and liquid.get('water', 0.0) < WATER_ONLY * tot:
            raise WorldError('WATER_ONLY', 'the liquid unit of %s runs on water; %s holds another liquid.' % (self.iid, src.id),
                             'organic dispersants need the Small Volume Unit (PSA brochure), which this instrument does not have: '
                             'disperse in water, or measure the powder dry.')

    def environment(self, c, slot):
        return {'target_K': self.world.ambient_K, 'evaporation': 'bridge'}      # a covered tank / a closed hopper

    # ---------------------------------------------------------------- filling
    def on_fill(self, c, slot):
        rt = self._rt()
        msgs = []
        if slot == 'tank':
            liquid, _, _ = c.phases()
            v = _liquid_m3(liquid)
            add = min(PSA_TANK_FULL_M3, v) - rt.liquid
            if add > 1e-9:
                r = self.ev_invoke('liquid.fill', {'volume_m3': round(add, 12)})
                ok = r.get('status') == 'succeeded'
                self.note(container=c.id, filled_m3=add, ok=ok, error=(r.get('error') or {}).get('code'))
                if ok:
                    self._liq = self._rt().liquid
                    msgs.append('the tank now holds %.0f mL of liquid%s' % (self._liq * 1e6, (
                        ' (the level switch wants 440 mL)' if self._liq < PSA_TANK_MIN_M3 else '')))
        msgs.append(self._register(c, slot))
        text = '; '.join(m for m in msgs if m)
        self._label(text if 'did not take' in text or 'dissolved' in text else None)
        return text

    def _register(self, c, slot):
        rt = self._rt()
        solid, p, main, rho = solid_view(c)
        if not solid:
            liquid, _, _ = c.phases()
            gone = sorted(sid for sid in liquid if (S.table().get(sid) or {}).get('phase') == 'solid')
            if gone:
                self.note(container=c.id, slot=slot, registered=None, dissolved=gone)
                return 'the powder dissolved in the tank water (%s): there are no particles left to measure' % ', '.join(NW.said(gone, 'all of it'))
            return ''
        kg = sum(solid.values())
        prev = self._reg if (self._reg and self._reg.get('slot') == slot) else None
        o = optics(main)
        opt = {k: o[k] for k in ('n635', 'k635', 'n830', 'k830')}
        add_kg = kg - (prev['kg'] if prev else 0.0)
        if add_kg <= 1e-12:
            return ''
        f_new = list(p['f'])
        if prev:                                    # the newly added part's PSD: the total minus what was registered before
            f_add = [max(0.0, kg * a - prev['kg'] * b) for a, b in zip(f_new, prev['f'])]
        else:
            f_add = f_new
        if sum(f_add) <= 0:
            f_add = f_new
        if slot == 'hopper' and rt.air < PSA_AIR_MIN_MOL:          # the dry jet disperser runs on the house compressed-air line
            r = self.ev_invoke('air.add', {'amount_mol': PSA_AIR_TOPUP_MOL})
            self.note(compressed_air_line_mol=PSA_AIR_TOPUP_MOL, status=r.get('status'))
        args = dict(diameter_edges_m=list(W.EDGES_M), mass_fractions=f_add, mass_kg=add_kg, true_density_kg_m3=float(rho),
                    optics=opt, label=c.id, source='material world sample', add=bool(prev))
        try:
            out = self.host_call('load_world_sample', **args)
        except Exception as exc:                    # the runtime's refusal (ActionRejected)
            code = str(exc)
            self.note(container=c.id, slot=slot, registered=None, refused=code, solid_kg=solid, main=main)
            why = {'SAMPLE_PRESENT': 'the %s still holds the previous sample (the lab\'s check powder or another material): it '
                                     'was not measured - drain the tank (`chemlab call %s liquid.drain`), refill it with water and '
                                     'measure the background first' % ('tank' if slot == 'tank' else 'hopper', self.iid),
                   'DRY_SAMPLE_QUANTITY': 'the dry feed needs at least 1 g of powder in the hopper',
                   'SAMPLE_ACCESS': 'the tank is not filled to its level switch (440 mL) or the lid is closed'}.get(code, code)
            return 'the powder went into the %s but %s did not take it: %s' % (slot, self.iid, why)
        self._reg = {'slot': slot, 'kg': kg, 'f': f_new, 'main': main, 'rho': rho, 'optics': opt, 'mode': out.get('mode'),
                     'container_from': c.id}
        self.registered(c, 'world-%s' % c.id)
        self.note(container=c.id, slot=slot, registered=True, solid_kg=solid, kg=kg, added_kg=add_kg, main=main, rho_kg_m3=rho,
                  optics=o, psd=psd_summary(p), outside_range=out.get('outside_range_fraction'))
        return 'the %s holds the powder (%s)' % ('tank' if slot == 'tank' else 'hopper', 'the stirrer keeps it dispersed'
                                                if slot == 'tank' else 'fed during the measurement')

    def on_remove(self, c, slot):
        return None

    # ---------------------------------------------------------------- runs (evaluator)
    def after_invoke(self, cap, args, response):
        if cap == 'acquisition.start' and response.get('status') in ('accepted', 'succeeded'):
            rt = self._rt()
            m = dict(rt.method)
            self.runs.append({'operation_id': rt.operation_id, 't': self.world.backend.now(), 'method': m,
                              'sample': dict(self._reg) if self._reg else None, 'world_sample': bool(rt.optics),
                              'calibration_factor': rt.factor, 'result': None, 'phase': 'running'})
            self.note(run_started=rt.operation_id, method={k: m.get(k) for k in ('mode', 'model', 'n635', 'k635', 'n830', 'k830',
                                                                                    'medium_n')})

    def post_step(self, dt):
        rt = self._rt()
        # the runtime drained (part of) the tank: the world's tank follows
        if rt.liquid < self._liq - 1e-12:
            if rt.liquid <= 1e-12:
                gone = _empty(self.tank)
                self.note(drained=True, to_waste_kg=gone)
                self._reg = None if (self._reg or {}).get('slot') == 'tank' else self._reg
            elif self._liq > 0:
                _scale(self.tank, rt.liquid / self._liq)
            self._liq = rt.liquid
            self._label()
        # the dry feed used up hopper powder
        if self._reg and self._reg.get('slot') == 'hopper':
            have = float(rt.hopper.sum())
            if have < self._reg['kg'] - 1e-12:
                _, sol, _ = self.hopper.phases()
                tot = sum(sol.values())
                if tot > 0:
                    _scale(self.hopper, max(0.0, have / tot))
                self._reg['kg'] = have
                if have <= 1e-12:
                    self._reg = None
        # a run ended: freeze its result for the evaluator
        for run in self.runs:
            if run['phase'] == 'running' and run['operation_id'] in rt.records:
                rec = rt.records[run['operation_id']]
                run['phase'] = rec.get('phase')
                psd = rec.get('psd') or {}
                run['result'] = {k: psd.get(k) for k in ('d10_m', 'd50_m', 'd90_m', 'span', 'relative_fit_residual')} if psd else None
                run['obscuration'] = rec.get('obscuration')
                run['error'] = rt.error
                run['t_end'] = self.world.backend.now()
        self._label()

    def active(self):
        return self._rt().phase == 'running'


# ======================================================================== dispersants and colloids (light scattering)
_NIST_WATER = ('NIST Chemistry WebBook SRD 69, water isobar 0.101325 MPa (IAPWS-95 / IAPWS 2008 viscosity), cached in '
               'outputs/expansion_batch03/t1_thermal/nist_fluid_water/*.tsv and references/basic40_templates/ika_rv10/nist_fluid/water_isobar.tsv')
_NIST_RV10 = 'NIST Chemistry WebBook SRD 69 isobar 0.101325 MPa, cached in references/basic40_templates/ika_rv10/nist_fluid/%s_isobar.tsv'
DISPERSANTS = {   # sid: {'visc': [(T K, Pa s), ...], 'n': nD at 20 C, 589 nm, 'source': ...}
    'water': {'visc': [(286.0, 1.2054e-3), (290.0, 1.0840e-3), (293.15, 1.00160e-3), (294.0, 0.98109e-3), (298.0, 0.89307e-3),
                       (298.15, 0.890022e-3), (306.0, 0.75112e-3), (314.0, 0.64243e-3)],
              'n': 1.33299, 'source': _NIST_WATER + '; n_D(20 C) 1.33299: IAPWS release on the refractive index of ordinary water '
                                    'substance (1997), A. H. Harvey et al., J. Phys. Chem. Ref. Data 27, 761 (1998)'},
    'methanol': {'visc': [(293.15, 0.585303e-3), (298.15, 0.543712e-3)], 'n': 1.3292,
                 'source': _NIST_RV10 % 'methanol' + '; n_D(20 C): Abbemat library (PubChem CID 887)'},
    'toluene': {'visc': [(293.15, 0.587142e-3), (298.15, 0.552198e-3)], 'n': 1.4967,
                'source': _NIST_RV10 % 'toluene' + '; n_D(20 C): Abbemat library (PubChem CID 1140)'},
}
R_GAS = 8.314462618


def viscosity_model(sid):
    """(eta_ref Pa s, T_ref K, E J/mol): an Arrhenius fit ln eta = a + E / (R T) through the cited points of a dispersant (least
    squares in 1/T; water 286-314 K: within 1.2 % of the NIST values), the form the DLS runtime's plant model uses."""
    d = DISPERSANTS[sid]
    pts = d['visc']
    xs = [1.0 / T for T, _ in pts]
    ys = [math.log(v) for _, v in pts]
    n = len(pts)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    T_ref = 298.15
    eta_ref = math.exp(my + slope * (1.0 / T_ref - mx))
    return eta_ref, T_ref, slope * R_GAS


def dispersant_viscosity(sid, T):
    eta, T0, E = viscosity_model(sid)
    return eta * math.exp(E / R_GAS * (1.0 / T - 1.0 / T0))


COLLOIDS = {   # a ledger species that is really a whole dispersion (particles in water): its cited PSD (number-basis log-normal) and
               # its solids mass fraction; the rest of its mass is the water it is dispersed in
    'polystyrene_latex': {'d_m': 100e-9, 'cv': 0.07, 'solid': 'polystyrene', 'solids': 0.01, 'rho': 1050.0,
                          'source': 'Thermo Scientific 3000 Series Nanosphere size standard 3100A (thermofisher.com catalog 3100A): 100 nm, '
                                    'polystyrene 1.05 g/cm3, n 1.59 (589 nm), size distribution (CV) <= 10 % - the CV of 7 % is a stated '
                                    'value inside that specification; 1 % solids: the default lab\'s record dls_latex_100nm'},
}


def colloid_population(c):
    """The particles dispersed in container c's liquid: ({sid: (number-basis fractions on W.MID_M, kg, density)}, total kg).
    Undissolved solids with a powder book (world/powder.py) and the cited COLLOIDS that the ledger files as dissolved."""
    liquid, solid, _ = c.phases()
    out = {}
    for sid, kg in solid.items():
        if kg <= W.TINY_KG:
            continue
        p = W.get(c, sid, solid)
        rho = S.density(sid) or 2000.0
        out[sid] = (W.number_per_bin(p, kg, rho), kg, rho)
    for sid, e in COLLOIDS.items():
        kg = liquid.get(sid, 0.0) * e['solids']
        if kg > W.TINY_KG:
            sg = math.exp(math.sqrt(math.log(1.0 + e['cv'] ** 2)))
            # number-basis log-normal with mean d: count median d / sqrt(1 + cv^2); its mass median (Hatch-Choate) exp(3 ln^2 sg) higher
            p = W.lognormal(e['d_m'] / math.sqrt(1.0 + e['cv'] ** 2) * math.exp(3.0 * math.log(sg) ** 2), sg)
            out[sid] = (W.number_per_bin(p, kg, e['rho']), kg, e['rho'])
    return out, sum(v[1] for v in out.values())


def solvent_of(liquid):
    """(main liquid sid, its mass share, the liquid without the particles; a COLLOIDS species counts as its water)."""
    liq = {k: v for k, v in liquid.items() if k not in COLLOIDS and (S.table().get(k) or {}).get('phase') != 'solid'}
    for sid, e in COLLOIDS.items():
        if liquid.get(sid, 0.0) > 0:
            liq['water'] = liq.get('water', 0.0) + liquid[sid] * (1.0 - e['solids'])
    tot = sum(liq.values())
    if tot <= 0:
        return None, 0.0, liq
    main = max(liq, key=liq.get)
    return main, liq[main] / tot, liq


# ======================================================================== Anton Paar Litesizer DLS 701 (dynamic light scattering)
DLS = 'antonpaar_litesizerdls'
DLS_MIN_M3, DLS_MAX_M3 = 0.85e-6, 3.0e-6     # manual D51IB001EN-C p.25: 0.85-3 mL in a standard 10 mm cuvette
PS_CUVETTE = PS_CUVETTE_TYPE
QS_CUVETTE = QS_CUVETTE_TYPE


class LitesizerDLSBridge(Bridge):
    """Anton Paar Litesizer DLS 701 (class particle_surface): a 10 mm cuvette with the dilute colloid goes into the opened cell holder;
    the runtime gets the world's particles (number distribution of every dispersed species), the dispersant's true viscosity and
    refractive index (DISPERSANTS, cited) through the host load_world_sample; the agent's entered viscosity / RI drive the analysis.
    Rules from the manual: 0.85-3 mL (p.25), disposable PS cuvettes for water-based samples only, quartz for organic dispersants
    (Table 7-2, p.27), the measurement temperature must match the solvent data entered (p.28; the agent's entry)."""
    slots = {'cell': {'fits': ('cuvette_12p5',),
                      'about': 'cell holder for a standard 10 mm cuvette with 0.85-3 mL of the dilute dispersion (about 1 mL ideal; '
                               'manual p.25): disposable polystyrene cuvettes for water-based samples, a quartz cuvette for organic '
                               'dispersants (manual p.27).  Open the instrument first (`chemlab run antonpaar_litesizerdls unload`), '
                               'close it after (`load`).  The solvent viscosity and refractive index you enter must be those at the '
                               'measuring temperature (manual p.28)'}}

    def _rt(self):
        return self.host

    def _open(self):
        rt = self._rt()
        if rt.phase == 'running':
            raise WorldError('BUSY', '%s is measuring.' % self.iid, 'wait for the job to end.')
        if rt.lift < 0.10 or rt.caplift < 0.02:
            raise WorldError('LID_CLOSED', 'the sample chamber of %s is closed (lid down, holder not lifted).' % self.iid,
                             'open it: `chemlab run %s unload` (OPEN button, lid up, cell holder lifted).' % self.iid)

    def check_place(self, c, slot):
        super().check_place(c, slot)
        self._open()
        liquid, _, _ = c.phases()
        v = _liquid_m3(liquid)
        if v < DLS_MIN_M3 - 1e-12 or v > DLS_MAX_M3 + 1e-12:
            raise WorldError('FILL_VOLUME', '%s holds %.2f mL; a cuvette for %s needs 0.85-3 mL (about 1 mL; manual p.25).' % (
                c.id, v * 1e6, self.iid), 'pipette about 1 mL of the dispersion into a clean cuvette.')
        main, share, _ = solvent_of(liquid)
        if c.type_id == PS_CUVETTE and (main != 'water' or share < 0.5):
            raise WorldError('CUVETTE_MATERIAL', 'disposable polystyrene cuvettes are for water-based samples only; %s holds %s '
                             '(manual Table 7-2 p.27).' % (c.id, NW.said(main, 'another liquid')), 'use a quartz cuvette for an organic dispersant.')

    def check_remove(self, c, slot):
        self._open()

    def check_reach(self, c, slot, verb):
        raise WorldError('NO_ACCESS', '%s stands in the cell holder of %s.' % (c.id, self.iid), 'take it out first (open the chamber).')

    def on_place(self, c, slot):
        rt = self._rt()
        msgs = []
        if rt.sample is not None and not rt.sample.get('world'):
            r = self.ev_invoke('sample.unload', {})
            self.note(operator_removed=rt.sample.get('sample_id') if rt.sample else None, status=r.get('status'))
            msgs.append('the lab operator first took out the previous user\'s cuvette')
        if self._rt().cell != 'quartz':
            r = self.ev_invoke('cell.configure', {'kind': 'quartz'})
            self.note(cell_holder='standard cuvette holder', status=r.get('status'))
        return '; '.join(msgs + [self.register(c)])

    def register(self, c):
        liquid, _, _ = c.phases()
        pop, kg = colloid_population(c)
        main, share, liq = solvent_of(liquid)
        v = _liquid_m3(liquid)
        if not pop or kg <= 0:
            self.note(container=c.id, registered=None, why='no particles')
            self.registered(c, None)
            return 'nothing dispersed in %s: the instrument sees a clear liquid' % c.id
        if main not in DISPERSANTS:
            from .workup import viscosity
            eta, T0, E = viscosity(liq), 293.15, 15500.0
            n_liq = 1.333
            how = 'assumed (no cited viscosity for %s; mass-weighted table value at 20 C, activation 15.5 kJ/mol)' % main
        else:
            eta, T0, E = viscosity_model(main)
            n_liq = DISPERSANTS[main]['n']
            how = DISPERSANTS[main]['source']
        nums = [0.0] * W.NB
        for sid, (cnt, _, _) in pop.items():
            nums = [a + b for a, b in zip(nums, cnt)]
        keep = [i for i, x in enumerate(nums) if x > 0 and W.MID_M[i] <= 15e-6]
        if not keep:
            self.note(container=c.id, registered=None, why='particles beyond the DLS range')
            return 'the particles in %s are too large for light scattering' % c.id
        sid_tag = self.sample_id(c)
        args = dict(sample_id=sid_tag, volume_m3=float(min(max(v, DLS_MIN_M3), DLS_MAX_M3)), particle_mass_kg=float(kg),
                    initial_temperature_k=float(c.temperature_K), aqueous=bool(main == 'water' and share >= 0.5),
                    diameters_m=[W.MID_M[i] for i in keep], number_fractions=[nums[i] for i in keep],
                    true_viscosity_pa_s=float(eta), viscosity_reference_k=float(T0), viscosity_activation_j_mol=float(E),
                    true_refractive_index=float(n_liq), label=c.id, source='material world sample %s' % c.id)
        try:
            self.host_call('load_world_sample', **args)
        except Exception as exc:                                            # noqa: BLE001 - the runtime's refusal
            self.note(container=c.id, registered=None, refused=str(exc))
            self.registered(c, None)
            return '%s did not take the cuvette: %s' % (self.iid, {'DILUTE_MODEL_LIMIT': 'far too concentrated (dilute it)',
                                                                  'CELL_VOLUME': 'fill volume out of range'}.get(str(exc), str(exc)))
        self.note(container=c.id, registered=sid_tag, particle_kg=kg, species={k: v[1] for k, v in pop.items()}, dispersant=main,
                  dispersant_share=share, viscosity=(eta, T0, E), viscosity_source=how, n_liquid=n_liq, volume_m3=v)
        self.registered(c, sid_tag)
        return 'the cuvette %s sits in the cell holder (close the chamber: `chemlab run %s load`)' % (c.id, self.iid)

    def on_remove(self, c, slot):
        rt = self._rt()
        if rt.sample is not None:
            r = self.ev_invoke('sample.unload', {})
            self.note(container=c.id, unloaded=r.get('status'), error=(r.get('error') or {}).get('code'))

    def environment(self, c, slot):
        rt = self._rt()
        return {'temperature_K': rt.temperature, 'evaporation': 'bridge'}      # the cuvette in the thermostatted holder (lidded)

    def after_invoke(self, cap, args, response):
        if cap == 'acquisition.start' and response.get('status') in ('accepted', 'succeeded'):
            rt = self._rt()
            self.runs.append({'operation_id': rt.operation_id, 't': self.world.backend.now(), 'method': dict(rt.method or {}),
                              'sample': rt.sample.get('sample_id') if rt.sample else None,
                              'container': next((k.id for k in self.holding('cell')), None), 'world': bool((rt.sample or {}).get('world')),
                              'true_viscosity_pa_s_at_target': rt.eta() if rt.sample else None, 'result': None, 'phase': 'running'})

    def post_step(self, dt):
        rt = self._rt()
        for run in self.runs:
            if run['phase'] == 'running' and run['operation_id'] in rt.records:
                rec = rt.records[run['operation_id']]
                run['phase'] = rec.get('phase')
                d = rec.get('dls') or {}
                run['result'] = {k: d.get(k) for k in ('z_average_m', 'pdi')} if d else None
                run['failure'] = rt.failure
                run['temperature_k'] = rt.temperature
                run['t_end'] = self.world.backend.now()

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.runs = []
        stock_drawer(world, 'cuvette_dls', 'cuvette_dlsq')
        self._clear_fixture()

    def _fixture(self):
        """True when the runtime holds a sample no world cuvette stands for: the default lab's set-up sample (default_world 'standard':
        the library's check dispersion loaded with sample.load); a world cuvette's sample carries 'world' (the runtime's
        load_world_sample)."""
        s = self._rt().sample
        return s is not None and not s.get('world')

    def _clear_fixture(self):
        """envfix 12-03c: with a material world the cell holder starts as the world shows it - empty.  The default
        lab's set-up sample ('cad9_aqueous') had no cuvette in the world: `chemlab robot look` showed the holder free while `status`
        said 'sample: in place', and start / result measured it and returned a Z-average with no cuvette ever put in.  The set-up's
        own steps are used: chamber open (lid released and up, holder lifted, cell cap up), sample out, chamber as it was."""
        rt = self._rt()
        if not self._fixture() or self.holding('cell') or rt.phase == 'running':
            return
        was, lid, lift, cap = rt.sample.get('sample_id'), rt.lid, rt.lift, rt.caplift
        steps = []
        if lift < 0.10 or cap < 0.02:
            steps = [('lid.release', {}), ('lid.set', {'angle_rad': max(lid, 1.7)}), ('cuvette.set', {'lift_m': max(lift, 0.12)}),
                     ('cell_cap.set', {'lift_m': max(cap, 0.022)})]
        back = [('cell_cap.set', {'lift_m': cap}), ('cuvette.set', {'lift_m': lift}), ('lid.set', {'angle_rad': lid})] if steps else []
        err = None
        for cap_id, a in steps + [('sample.unload', {})] + back:
            r = self.ev_invoke(cap_id, a)
            if r.get('status') != 'succeeded':
                err = err or '%s: %s' % (cap_id, (r.get('error') or {}).get('code'))
        # (no journal mark: nothing a checker reads a vessel at)
        self.notes.append({'fixture_removed': was if self._rt().sample is None else None, 'error': err, 't': self.world.backend.now()})
        if self._rt().sample is None:
            self.fixtures_out = {was}                                       # not listed as in the instrument (generic.inventory_items)

    def _no_sample(self):
        """(message, fix) while the runtime has no world sample to measure, from what stands in the cell holder; None: it has one."""
        look = 'see `chemlab robot look %s`.' % self.iid
        held = self.holding('cell')
        if not held:
            return 'the cell holder of %s is empty: no cuvette is in it.' % self.iid, look
        if self._rt().sample is not None:
            return None
        c = held[0]
        last = next((n for n in reversed(self.notes) if n.get('container') == c.id and 'registered' in n), None) or {}
        why = {'no particles': 'nothing is dispersed in its liquid (a clear liquid scatters no light to size)',
               'particles beyond the DLS range': 'its particles are too large for light scattering'}.get(
                   last.get('why'), 'the instrument did not take it (%s)' % last['refused'] if last.get('refused') else None)
        return ('%s is in the cell holder of %s, but %s has no sample to measure in it (sample.loaded is false)%s.' % (
            c.id, self.iid, self.iid, ': ' + why if why else ''), look)

    def requirement_detail(self, slot):
        """envfix 12-03c: `start` with sample.loaded false - what the world lacks ((message, fix); None: the mapping's own text)."""
        return self._no_sample() if slot == 'sample.loaded' else None

    def before_invoke(self, cap, args):
        """envfix 12-03c: a measurement reads the cuvette in the cell holder.  With no world cuvette in it nothing is measured: not a
        set-up sample still in the runtime (the removal above refused, or a state saved before it), and the instrument's own call
        says what is missing."""
        if cap == 'acquisition.start':
            said = self._no_sample()
            if said:
                raise WorldError('NO_SAMPLE', said[0], said[1])

    def active(self):
        return self._rt().phase == 'running'


# ======================================================================== Anton Paar SAXSpace (small-angle X-ray scattering)
SAXS = 'antonpaar_saxspace'
SAXS_MATERIAL = {   # world species -> the runtime's material table (xraydb densities / SLD): the sphere material
    'polystyrene_latex': 'polystyrene', 'polystyrene': 'polystyrene', 'silica': 'silica', 'celite_545': 'silica', 'gold': 'gold',
    'silver': None, 'aluminium_oxide': 'sapphire', 'silicon': 'silicon', 'titanium_dioxide': 'rutile', 'iron_oxide': 'magnetite',
}
SAXS_R_MIN_M, SAXS_R_MAX_M = 0.5e-9, 100e-9           # the runtime's model_spheres radius range


def sphere_model(cnt):
    """(number-mean radius m, relative sigma) of a number distribution on W.MID_M."""
    tot = sum(cnt)
    if tot <= 0:
        return None, None
    m = sum(n * d for n, d in zip(cnt, W.MID_M)) / tot
    var = sum(n * (d - m) ** 2 for n, d in zip(cnt, W.MID_M)) / tot
    return m / 2.0, math.sqrt(var) / m if m > 0 else None


class SAXSpaceBridge(Bridge):
    """Anton Paar SAXSpace: a small vial of a water dispersion set on the sample bench beside the instrument becomes a bench sample
    (evaluator sample.provide: polydisperse spheres of the world particles - number-mean radius, relative sigma of the number
    distribution, volume fraction, the material's X-ray contrast from the runtime's table); the agent loads it into a capillary
    (`chemlab call antonpaar_saxspace sample.load --sample_id ID --holder capillary_1mm`), which takes 60 uL out of the vial.  The
    runtime models water dispersions only (sample.provide: solvent water); particles beyond 100 nm radius are outside its sphere
    model and are left out (noted)."""
    slots = {'bench': {'fits': None,
                       'about': 'sample bench beside the vacuum chamber: a capped or open vial (at most 20 mL) of an aqueous dispersion '
                                'or solution; the capillary is filled from it (60 uL, or 10 uL for the u-Cell) when you load the sample'}}
    PASSIVE_SLOTS = ('bench',)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.by_sample = {}                 # runtime sample id -> container id
        self.runs = []

    def _rt(self):
        return self.host

    def check_place(self, c, slot):
        cap = c.capacity_m3 or (c.info.get('brim_capacity_m3') or 0)
        if cap and cap > 20.5e-6:
            raise WorldError('DOES_NOT_FIT', 'the sample bench of %s takes small vials (at most 20 mL); %s holds %.0f mL.' % (
                self.iid, c.id, cap * 1e6), 'pipette some of the dispersion into a small vial.')

    def on_place(self, c, slot):
        return self.register(c)

    def on_fill(self, c, slot):
        self.register(c)

    def register(self, c):
        liquid, _, _ = c.phases()
        main, share, _ = solvent_of(liquid)
        v = _liquid_m3(liquid)
        if v <= 0:
            self.note(container=c.id, registered=None, why='no liquid')
            return '%s holds no liquid sample' % c.id
        if main != 'water' or share < 0.9:
            self.note(container=c.id, registered=None, why='solvent', solvent=main)
            return '%s cannot take %s: the instrument here is set up for aqueous samples only (its water background and absolute ' \
                   'calibration)' % (self.iid, NW.said(main, 'this sample'))
        pop, kg = colloid_population(c)
        comps, left = [], []
        for sid, (cnt, k, rho) in sorted(pop.items(), key=lambda kv: -kv[1][1]):
            mat = SAXS_MATERIAL.get(sid)
            r, cv = sphere_model(cnt)
            phi = (k / rho) / v
            if mat is None or r is None or not SAXS_R_MIN_M <= r <= SAXS_R_MAX_M or phi < 1e-6 or len(comps) >= 4:
                left.append(sid)
                continue
            comps.append({'template_id': 'model_spheres', 'concentration_kg_m3': None,
                          'model_parameters': {'radius_m': r, 'rel_sigma': min(0.5, max(0.02, cv)), 'volume_fraction': min(0.45, phi),
                                               'material': mat, 'matrix': 'water'}})
        sid_tag = self.sample_id(c)
        args = {'sample_id': sid_tag, 'form': 'dispersion' if comps else 'solution', 'solvent': 'water',
                'volume_m3': min(2e-6, v), 'thickness_m': None, 'components': comps}
        r = self.ev_invoke('sample.provide', args)
        ok = r.get('status') == 'succeeded'
        self.note(container=c.id, registered=sid_tag if ok else None, args=args, left_out=left, error=(r.get('error') or {}).get('code'))
        if not ok:
            return '%s did not take the sample: %s' % (self.iid, (r.get('error') or {}).get('code'))
        self.by_sample[sid_tag] = c.id
        return 'the vial is on the sample bench as sample %s (load it: `chemlab call %s sample.load --sample_id %s --holder ' \
               'capillary_1mm`)' % (sid_tag, self.iid, sid_tag)

    def after_invoke(self, cap, args, response):
        if response.get('status') not in ('succeeded', 'accepted'):
            return
        if cap == 'sample.load':
            sid = (args or {}).get('sample_id')
            cid = self.by_sample.get(sid)
            c = self.world.containers.get(cid) if cid else None
            need = {'capillary_1mm': 60e-9, 'mu_cell': 10e-9}.get((args or {}).get('holder'))
            if c is not None and need:
                c.take_liquid(need)
                self.note(container=cid, to_capillary_m3=need, sample=sid)
        if cap in ('acquisition.start', 'acquisition.swaxs_scan'):
            rt = self._rt()
            self.runs.append({'t': self.world.backend.now(), 'cap': cap, 'args': dict(args or {}),
                              'sample': (rt.content or {}).get('label') if getattr(rt, 'content', None) else None,
                              'operation_id': (response.get('result') or {}).get('operation_id')})


# ======================================================================== N2 at 77 K on a world solid (gas physisorption)
NA = 6.02214076e23
N2_SIGMA_M2 = 0.162e-18             # N2 cross-section in a close-packed monolayer: IUPAC (M. Thommes et al., Pure Appl. Chem. 87,
                                    # 1051 (2015), section 6.2) - the value the Autosorb runtime's BET evaluation uses too
N2_LIQ_KG_M3 = 807.69365            # N2 at 77 K (NIST SRD 69 saturated liquid; the Autosorb runtime's library 'nitrogen_77k')
N2_GAMMA_N_M = 0.0089601081         # surface tension of liquid N2 at 77 K (same source)
N2_M = 0.0280134
BET_C = 100.0                       # stated assumption: a type II isotherm with a well-defined knee (IUPAC 2015: C of about 80-150
                                    # for N2 on non-porous oxides is common; no material-specific value is cited in the world)
HALSEY_T0_M = 0.354e-9              # Halsey t-curve t = 0.354 nm (5 / ln(1/x))^(1/3) (G. Halsey, J. Chem. Phys. 16, 931 (1948);
                                    # the runtime's BJH uses the same curve)
PORE_SIGMA_G = 1.15                 # stated assumption: log-normal spread of the pore diameters around the cited mean pore size


def _halsey_t(x):
    return HALSEY_T0_M * (5.0 / math.log(1.0 / x)) ** (1.0 / 3.0)


def n2_isotherm(area_m2_kg, pores=None, T=77.0):
    """TRUE N2 adsorption at 77 K on a solid: [(p/p0, loading mol/kg), ...].  The film on the whole surface (external + pore walls)
    follows the BET equation with C = BET_C up to p/p0 = 0.5 and the Halsey t-curve above it (joined continuously; the two give
    1.98 and 1.93 statistical layers at 0.5); mesopores (cited mean diameter and volume, powder.pores) fill by capillary condensation
    where the Kelvin radius plus the film reaches the pore radius (the BJH relation r_p = t + 2 gamma V_L / (R T ln(p0/p))), with a
    log-normal spread of pore sizes (PORE_SIGMA_G).  The BET evaluation of this curve returns the world's surface area."""
    nm = area_m2_kg / (NA * N2_SIGMA_M2)                     # monolayer capacity, mol/kg
    vl = N2_M / N2_LIQ_KG_M3
    xs = [1e-6 * 10 ** (k / 8.0) for k in range(0, 40)] + [0.01 * k for k in range(1, 100)] + [0.992, 0.995, 0.997]
    xs = sorted(set(round(x, 9) for x in xs if x < 0.9975))
    C = BET_C
    bet = lambda x: C * x / ((1 - x) * (1 - x + C * x))     # noqa: E731
    join = bet(0.5) / (_halsey_t(0.5) / HALSEY_T0_M)
    vp = (pores or {}).get('pore_volume_m3_kg') or 0.0
    dp = (pores or {}).get('pore_d_m') or 0.0
    s_int = (pores or {}).get('ssa_m2_kg') or 0.0
    out = []
    for x in xs:
        layers = bet(x) if x <= 0.5 else join * _halsey_t(x) / HALSEY_T0_M
        film = nm * layers
        if vp > 0 and dp > 0:
            rk = 2.0 * N2_GAMMA_N_M * vl / (R_GAS * T * math.log(1.0 / x))
            rp_x = rk + _halsey_t(x)                          # pores up to this radius are full at x
            z = math.log(2.0 * rp_x / dp) / math.log(PORE_SIGMA_G)
            F = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))   # filled share of the pore volume
            wall = s_int / area_m2_kg if area_m2_kg > 0 else 0.0
            n = film * (1.0 - wall * F) + F * vp / vl
        else:
            n = film
        out.append((x, n))
    for i in range(1, len(out)):                             # monotone (the condensation never undoes the film)
        if out[i][1] < out[i - 1][1]:
            out[i] = (out[i][0], out[i - 1][1])
    return out


# ======================================================================== Anton Paar Autosorb 6100 (gas physisorption)
ASORB = 'antonpaar_autosorb6100'
ASORB_TUBE = 'autosorb_tube_%d'      # the sample tube of analysis station k (1-3), an instrument part
ASORB_TUBE_M3 = 2.0e-6               # assumption: 2 cm3 bulb (a large-bulb 9 mm cell, for low-area powders); the SOP fills at most 2/3 of it (p.2 3.2.1.4)
ASORB_DROP_OPEN_M = 0.17             # the runtime's access rule: tube holder lowered >= 0.17 m off its port
ASORB_TUBE_KG = 0.028                # bet-1 assumption: the empty cell, borosilicate (2.23 g/cm3) walls of the asset's cell (stem 12 mm OD x
                                     # 240 mm, bulb 20 mm OD x 62 mm, 1 mm wall assumed) - about 12.7 cm3 of glass
ASORB_P_ATM_TOL_PA = 30.0            # the runtime's access interlock: a port opens only within 30 Pa of 101325 Pa
ASORB_DRY_LIQUID = 0.005             # a sample with more than 0.5 % liquid by mass is not degassed / dry (stated)


class Autosorb6100Bridge(Bridge):
    """Anton Paar Autosorb 6100: a weighed portion of dry powder in the sample tube of an analysis station becomes that station's
    sample (host load_world_sample: the world's TRUE N2 77 K isotherm from its BET surface - powder.bet_surface: external surface of
    the PSD + cited internal surface - and its cited mesopores, n2_isotherm).  The SOP (quick guide, DKU Autosorb 6100 SOP p.2-6):
    weigh the sample, fill at most 2/3 of the bulb, degas, enter the dry mass (m3 - m1) in the analysis file; here the agent weighs
    by difference on the balance and enters entered_mass_kg in the method.  Degassing: the world sample must be dry (dry it in the
    vacuum oven first); a wet sample is refused.  Evaluator notes: registrations (truth area, pores, mass) and runs (method, result).
    bet-1: the cell is taken off its port, filled on the bench and set back, as in the SOP (3.2.1 weigh and fill the
    tube standing upright, 3.3.1 mount it on the analysis station; 2.6 hand-tight nut): autosorb_tube_k is graspable once its station has
    lowered it (unload --cell k: guard open, dewar down, port at atmosphere) and no run uses the station; it goes back only onto its own
    port; a station whose cell is off does not start (the port is open: SOP 2.7, an empty port takes the metal plug)."""
    slots = {'tube_%d' % k: {'fits': ('instrument_sample_space',),
                             'about': 'sample cell of analysis station %d (large-bulb 9 mm cell, autosorb_tube_%d): the station lowers it off '
                                      'its port (`chemlab run antonpaar_autosorb6100 unload --cell %d`); the cell then comes off (`chemlab robot '
                                      'pick autosorb_tube_%d`), is filled standing upright on the bench - a weighed portion of DRY powder, at '
                                      'most 2/3 of the bulb, about 2 m2 of total surface for a BET measurement - and goes back onto this port '
                                      '(`chemlab robot place antonpaar_autosorb6100:tube_%d`) before `load` (SOP p.2-3, 3.2.1 / 3.3.1)'
                                      % (k, k, k, k, k)}
             for k in (1, 2, 3)}
    PASSIVE_SLOTS = tuple(slots)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.tubes = {k: _part(world, ASORB_TUBE % k, iid, 'tube_%d' % k, 'sample tube of Autosorb station %d' % k, ASORB_TUBE_M3,
                               'sample tube of analysis station %d' % k, graspable=True, empty_mass_kg=ASORB_TUBE_KG) for k in (1, 2, 3)}
        self.reg = {}                   # station index -> registration dict
        self.runs = []
        self._clear_fixture()

    def _rt(self):
        return self.host

    def _fixture(self, i):
        """True when station i of the runtime holds a sample no world powder stands for: the default lab's set-up sample
        (default_world 'standard': a library record loaded with sample.load); a world powder's sample is 'world:<n>' (the runtime's
        load_world_sample)."""
        s = self._rt().stations[i].get('sample')
        return s is not None and not str(s.get('reference_id') or '').startswith('world:')

    def _clear_fixture(self):
        """envfix 12-03c: with a material world every analysis station starts as the world shows it - its sample
        cell empty.  The default lab's set-up sample on station 1 ('sample_0', a library record) had no powder in the world:
        `chemlab robot look` showed autosorb_tube_1 empty while `status` said 'in place (station0.loaded)', and `start --cell 1`
        measured it and returned a BET surface with nothing ever filled in.  The runtime's own step is used (sample.unload: the
        holder lowered and the port at atmosphere, as the set-up leaves it)."""
        for i in range(len(self._rt().stations)):
            tube = self.tubes.get(i + 1)
            if not self._fixture(i) or tube is None or any(v > W.TINY_KG for v in tube.phases()[1].values()):
                continue
            was = self._rt().stations[i]['sample'].get('sample_id')
            r = self.ev_invoke('sample.unload', {'station': i})
            # (no journal mark: nothing a checker reads a vessel at)
            self.notes.append({'fixture_removed': was if r.get('status') == 'succeeded' else None, 'station': i,
                               'error': (r.get('error') or {}).get('code'), 't': self.world.backend.now()})
            if r.get('status') == 'succeeded':                              # not listed as in the instrument (generic.inventory_items)
                self.fixtures_out = set(getattr(self, 'fixtures_out', None) or ()) | {was}

    def _no_sample(self, i):
        """(message, fix) while station i has no world powder to measure, from where its sample cell is and what is in it; None: it
        has one."""
        rt, tube = self._rt(), self.tubes.get(i + 1)
        if tube is None or (rt.stations[i].get('sample') is not None and not self._fixture(i)):
            return None
        look = 'see `chemlab robot look %s`.' % self.iid
        if tube.location.get('instrument') != self.iid:
            return 'station %d of %s has no sample cell on its port (%s is %s): the port is open.' % (i + 1, self.iid, tube.id, tube.where()), look
        if not any(v > W.TINY_KG for v in tube.phases()[1].values()):
            return 'the sample cell of station %d of %s (%s) is empty: there is no powder in it.' % (i + 1, self.iid, tube.id), look
        last = next((n for n in reversed(self.notes) if n.get('container') == tube.id and 'registered' in n), None) or {}
        why = {'wet': 'the powder is not dry', 'overfilled': 'the powder bed is above 2/3 of the bulb'}.get(
            last.get('why'), 'the instrument did not take it (%s)' % last['refused'] if last.get('refused') else None)
        return ('station %d of %s has no sample to measure (station%d.loaded is false): the powder in %s is not taken as its sample%s.' % (
            i + 1, self.iid, i, tube.id, ': ' + why if why else ''), look)

    def requirement_detail(self, slot):
        """envfix 12-03c: `start` with stationN.loaded false - what the world lacks ((message, fix); None: the mapping's own text)."""
        for i in range(len(self.tubes)):
            if slot == 'station%d.loaded' % i:
                return self._no_sample(i)
        return None

    @staticmethod
    def _station(slot):
        return int(slot.split('_')[1]) - 1

    def check_place(self, c, slot):
        k = self._station(slot) + 1
        if c is not self.tubes.get(k):
            mine = next((j for j, t in self.tubes.items() if t is c), None)
            if mine is not None:                                            # bet-1: each cell back onto its own port
                raise WorldError('NO_SLOT', '%s is the cell of station %d of %s (that station\'s free space was calibrated with it): it '
                                 'goes back onto port %d (%s:tube_%d).' % (c.id, mine, self.iid, mine, self.iid, mine))
            raise WorldError('DOES_NOT_FIT', 'port %d of %s takes only its sample cell %s (a 9 mm cell held by the port nut).' % (
                k, self.iid, ASORB_TUBE % k))
        self._open(slot, 'place')

    def _open(self, slot, verb='fill'):
        rt = self._rt()
        i = self._station(slot)
        if rt.phase == 'running' and i in rt.active:
            raise WorldError('BUSY', 'station %d of %s is measuring (its cell is evacuated and dosed in the liquid nitrogen).' % (
                i + 1, self.iid), 'wait for the run to end.')
        if rt.motion['sample%d' % i] < ASORB_DROP_OPEN_M:
            try:
                p = float(rt.pressure(i))
            except Exception:                                               # noqa: BLE001 - plant not configured
                p = None
            vac = (' and under vacuum (%.0f Pa)' % p) if p is not None and abs(p - 101325.0) > ASORB_P_ATM_TOL_PA else ''
            if verb == 'place':                                             # bet-1: the holder is up against the port
                raise WorldError('PORT_CLOSED', 'the cell holder of station %d of %s is up against its port%s: there is no room for '
                                 'the cell.' % (i + 1, self.iid, vac), 'lower it first: `chemlab run %s unload --cell %d`.' % (self.iid, i + 1))
            raise WorldError('TUBE_ON_PORT', 'the sample tube of station %d of %s is mounted on its port%s.' % (i + 1, self.iid, vac),
                             'take it off first: `chemlab run %s unload --cell %d`.' % (self.iid, i + 1))

    def check_remove(self, c, slot):
        """bet-1: the cell comes off only from a lowered holder (port at atmosphere: the runtime lowers it only then) with no run on
        the station."""
        if c is self.tubes.get(self._station(slot) + 1):
            self._open(slot, 'remove')

    def on_remove(self, c, slot):
        """bet-1: the cell is off the station: the station holds no sample any more (the runtime's sample.unload)."""
        i = self._station(slot)
        if c is not self.tubes.get(i + 1):
            return None
        st = self._rt().stations[i]
        if st['sample'] is not None:
            r = self.ev_invoke('sample.unload', {'station': i})
            self.note(station=i, unloaded=st['sample'].get('sample_id') if st['sample'] else None, status=r.get('status'),
                      error=(r.get('error') or {}).get('code'), why='cell taken off')
        self.reg.pop(i, None)
        self.note(station=i, cell_off=c.id)
        return None

    def on_place(self, c, slot):
        """bet-1: the cell back on its lowered holder: a powder in it becomes the station's sample (register)."""
        i = self._station(slot)
        if c is not self.tubes.get(i + 1):
            return ''
        self.note(station=i, cell_on=c.id)
        msg = self.register(c, slot)
        return msg or 'the empty cell %s is back on the holder of station %d (mount it: `chemlab run %s load`)' % (c.id, i + 1, self.iid)

    def before_invoke(self, cap, args):
        """bet-1: a run needs the cell on the station's port (an empty port is open to the lab: SOP 2.7 closes it with the metal plug)."""
        if cap != 'acquisition.start':
            return
        for i in (args or {}).get('stations') or []:
            t = self.tubes.get(int(i) + 1) if isinstance(i, int) else None
            if t is not None and t.location.get('instrument') != self.iid:
                raise WorldError('NO_SAMPLE_CELL', 'station %d of %s has no sample cell on its port (%s is %s): the port is open.' % (
                    i + 1, self.iid, t.id, t.where()))
        for i in (args or {}).get('stations') or []:
            # envfix 12-03c: a run measures the powder in the station's cell.  With no world powder behind the station nothing is
            # measured: not a set-up sample still in the runtime (the removal at the start refused, or a state saved before it), and
            # the instrument's own call says what is missing
            said = self._no_sample(i) if isinstance(i, int) and 0 <= i < len(self.tubes) else None
            if said:
                raise WorldError('NO_SAMPLE', said[0], said[1])

    def check_reach(self, c, slot, verb):
        self._open(slot)

    def check_fill(self, c, slot):
        self._open(slot)

    def check_fill_from(self, c, slot, src):
        if _wet(src):
            raise WorldError('DRY_ONLY', 'the sample tube takes dry powder (a spatula portion), not liquid.', 'scrape a dry powder in.')

    def environment(self, c, slot):
        return {'target_K': self.world.ambient_K, 'evaporation': 'bridge'}

    def on_fill(self, c, slot):
        return self.register(c, slot)

    def register(self, c, slot):
        rt = self._rt()
        i = self._station(slot)
        liquid, solid, _ = c.phases()
        solid = {k: v for k, v in solid.items() if v > W.TINY_KG}
        if not solid:
            return None
        tot = sum(solid.values())
        if sum(liquid.values()) > ASORB_DRY_LIQUID * (tot + sum(liquid.values())):
            self.note(container=c.id, station=i, registered=None, why='wet', liquid_kg=dict(liquid))
            return 'the powder in %s is not dry: degassing at the analysis port cannot remove that much liquid - dry it first ' \
                   '(vacuum oven) and use a fresh tube' % c.id
        vol = sum(kg / (S.density(sid) or 1500.0) for sid, kg in solid.items())
        pk = W.packing(W.combined(c, 'volume', solid))
        bed = vol / (1.0 - pk['bulk_porosity'])
        if bed > (2.0 / 3.0) * ASORB_TUBE_M3:
            self.note(container=c.id, station=i, registered=None, why='overfilled', bed_m3=bed)
            return 'the powder bed in %s is above 2/3 of the bulb (SOP p.2): take some out' % c.id
        area = sum(W.bet_surface(W.get(c, sid, solid), sid) * kg for sid, kg in solid.items()) / tot
        pores = [W.pores(sid) for sid in solid]
        vp = sum(((W.pores(sid) or {}).get('pore_volume_m3_kg') or 0.0) * kg for sid, kg in solid.items()) / tot
        sint = sum(((W.pores(sid) or {}).get('ssa_m2_kg') or 0.0) * kg for sid, kg in solid.items()) / tot
        dps = [(((W.pores(sid) or {}).get('pore_d_m') or 0.0), kg) for sid, kg in solid.items() if (W.pores(sid) or {}).get('pore_d_m')]
        dp = (sum(d * k for d, k in dps) / sum(k for _, k in dps)) if dps else 0.0
        iso = n2_isotherm(area, {'pore_volume_m3_kg': vp, 'pore_d_m': dp, 'ssa_m2_kg': sint} if vp > 0 else None)
        from ..hosts import import_runtime
        p0 = import_runtime('asset_runtime.antonpaar_autosorb6100').P0
        msgs = []
        st = rt.stations[i]
        if st['sample'] is not None:
            r = self.ev_invoke('sample.unload', {'station': i})
            self.note(station=i, unloaded=st['sample'].get('sample_id'), status=r.get('status'), error=(r.get('error') or {}).get('code'))
            if r.get('status') != 'succeeded':
                return 'station %d still holds a tube the instrument does not release (%s)' % (i + 1, (r.get('error') or {}).get('code'))
            if not str((st.get('sample') or {}).get('reference_id') or '').startswith('world:') and i not in self.reg:
                msgs.append('the lab operator first took out the previous user\'s tube and fitted a clean one')
        sid_tag = self.sample_id(c)
        try:
            self.host_call('load_world_sample', station=i, sample_id=sid_tag, true_dry_mass_kg=float(tot),
                           pressure_pa=[0.0] + [x * p0 for x, _ in iso], loading_mol_kg=[0.0] + [n for _, n in iso],
                           label=c.id, source='material world sample %s' % c.id)
        except Exception as exc:                                            # noqa: BLE001
            self.note(container=c.id, station=i, registered=None, refused=str(exc))
            return '%s did not take the tube: %s' % (self.iid, NW.why(exc))
        self.reg[i] = {'container': c.id, 'sample_id': sid_tag, 'kg': tot, 'solid': dict(solid), 'bet_m2_kg': area,
                       'pore_volume_m3_kg': vp, 'pore_d_m': dp, 'internal_m2_kg': sint}
        self.registered(c, sid_tag)
        self.note(container=c.id, station=i, registered=sid_tag, kg=tot, solid=dict(solid), bet_truth_m2_kg=area, pores=pores,
                  bed_m3=bed)
        msgs.append('station %d holds %s (mount it: `chemlab run %s load`)' % (i + 1, c.id, self.iid))
        return '; '.join(msgs)

    def after_invoke(self, cap, args, response):
        if cap == 'acquisition.start' and response.get('status') in ('accepted', 'succeeded'):
            rt = self._rt()
            for i in (args or {}).get('stations') or []:
                st = rt.stations[i]
                self.runs.append({'operation_id': rt.operation_id, 't': self.world.backend.now(), 'station': i,
                                  'method': dict(st.get('method') or {}), 'sample': dict(self.reg.get(i) or {}),
                                  'world': str((st.get('sample') or {}).get('reference_id') or '').startswith('world:'),
                                  'phase': 'running', 'result': None})

    def post_step(self, dt):
        rt = self._rt()
        for k, tube in self.tubes.items():               # powder taken out of / added to an open tube by other means: register again
            i = k - 1
            if tube.location.get('instrument') != self.iid:  # bet-1: the cell is off the station (on the bench / in the gripper)
                continue
            _, sol, _ = tube.phases()
            kg = sum(v for v in sol.values() if v > W.TINY_KG)
            have = (self.reg.get(i) or {}).get('kg', 0.0)
            if abs(kg - have) > 1e-9 and rt.motion['sample%d' % i] >= ASORB_DROP_OPEN_M and not (rt.phase == 'running' and i in rt.active):
                if kg <= 0 and i in self.reg:
                    if rt.stations[i]['sample'] is not None:
                        self.ev_invoke('sample.unload', {'station': i})
                    self.reg.pop(i, None)
                    self.note(station=i, emptied=tube.id)
                elif kg > 0 and (i in self.reg or self.notes and any(n.get('container') == tube.id for n in self.notes)):
                    self.register(tube, 'tube_%d' % k)
        for run in self.runs:
            if run['phase'] == 'running':
                st = rt.stations[run['station']]
                if st['phase'] in ('succeeded', 'failed', 'cancelled') and rt.operation_id == run['operation_id'] or \
                        run['operation_id'] in rt.records:
                    run['phase'] = st['phase']
                    run['result'] = {'bet_m2_kg': (st.get('bet') or {}).get('area_m2_kg'), 'C': (st.get('bet') or {}).get('C'),
                                     'points': len(st.get('points') or [])}
                    run['t_end'] = self.world.backend.now()

    def active(self):
        return self._rt().phase == 'running'


# ======================================================================== Microtrac TURBISCAN LAB (static multiple light scattering)
TSCAN = 'microtrac_turbiscanlab'
TS_VIAL_FAMILY = 'turbiscan_vial'
TS_MIN_M3, TS_MAX_M3 = 2e-6, 20e-6           # TURBISCAN LAB data sheet: sample volume 2-20 mL
TS_WAVELENGTH_M = 880e-9                     # the reading head's NIR source (data sheet: 880 nm)
TS_MAX_PACKING = 0.637                       # random close packing of spheres (Scott and Kilgour 1969; powder.COARSE_TAPPED_POROSITY)
KM_FROM_TRANSPORT = 0.75                     # stated: two-flux (Kubelka-Munk) scattering coefficient S = 3/4 x the transport
                                             # (reduced) scattering coefficient 3 phi Q_s (1 - g) / (2 d) - the photon-diffusion
                                             # quantity the TURBISCAN brochure's BS formula uses (BS ~ sqrt(3 phi (1 - g) Q / (2 d)))


def _mie_qs_g(d_m, n_p, n_m, lam=TS_WAVELENGTH_M):
    """(scattering efficiency Q_s, asymmetry parameter g) of a sphere (Lorenz-Mie, the PSA runtime's Riccati-Bessel routine)."""
    import numpy as np
    from ..hosts import import_runtime
    mie = import_runtime('asset_runtime.antonpaar_psa1190').mie_scattering
    x = math.pi * d_m * n_m / lam
    m = complex(n_p / n_m, 0.0)
    if x > 400:                                 # geometric limit: Q_s -> 2, g of a large transparent sphere ~ 0.9 (stated)
        return 2.0, 0.9
    th = np.linspace(1e-4, math.pi, 1800)
    inten, qe, qs = mie(x, m, th)
    w = inten * np.sin(th)
    g = float(np.trapezoid(w * np.cos(th), th) / np.trapezoid(w, th)) if hasattr(np, 'trapezoid') else float(np.trapz(w * np.cos(th), th) / np.trapz(w, th))
    return float(qs), g


class TurbiscanLabBridge(Bridge):
    """Microtrac TURBISCAN LAB: a 20 mL TURBISCAN vial (2-20 mL of a suspension or emulsion) goes into the measuring chamber; the
    runtime gets the world dispersion's TRUE transport inputs (host load_world_sample): representative diameter = volume median of
    the dispersed solid (the runtime is a one-size Stokes / Richardson-Zaki model - stated), volume fraction, particle and liquid
    densities, the liquid's viscosity (cited dispersants, else the world's liquid table), and the optical scattering coefficient
    from Lorenz-Mie theory at 880 nm (KM_FROM_TRANSPORT).  The sample is taken as homogeneous when the vial goes in (the operator
    turns it over before inserting it, as the TURBISCAN practice is)."""
    slots = {'cell': {'fits': (TS_VIAL_FAMILY,),
                      'about': 'measuring chamber: one 20 mL TURBISCAN glass vial with 2-20 mL of the dispersion (data sheet: 2-20 mL), '
                               'inserted with the sample position lifted and the lid open (`chemlab run microtrac_turbiscanlab unload`), '
                               'then closed (`load`).  Fresh vials are in characterization_drawer'}}

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.runs = []
        stock_drawer(world, 'turbiscan_vial')
        self._clear_fixture()

    def _rt(self):
        return self.host

    def _fixture(self):
        """True when the runtime holds a sample no world vial stands for: the default lab's set-up sample (default_world 'standard':
        a library emulsion loaded with sample.load); a world vial's sample is 'world:<n>' (the runtime's load_world_sample)."""
        s = self._rt().sample
        return s is not None and not str(s.get('reference_id') or '').startswith('world:')

    def _clear_fixture(self):
        """With a material world the measuring chamber starts as the world shows it - empty.  The
        default lab's set-up sample had no vial in the world: `chemlab robot look` showed the chamber free while `status` said
        'sample: in place', and load / start / result scanned it and returned a migration velocity with no vial ever put in."""
        if not self._fixture() or self.holding('cell'):
            return
        was = self._rt().sample.get('reference_id')
        r = self.ev_invoke('sample.remove', {})
        # (no journal mark: nothing a checker reads a vessel at)
        self.notes.append({'fixture_removed': r.get('status') == 'succeeded', 'error': (r.get('error') or {}).get('code'),
                           't': self.world.backend.now()})
        if r.get('status') == 'succeeded' and was:
            self.fixtures_out = {was}       # envfix 12-03f: not listed as in the instrument by `describe` (generic.inventory_items)

    def before_invoke(self, cap, args):
        """A scan reads the vial standing in the chamber.  A set-up sample still in the runtime with no world vial
        behind it (the removal above refused, or a state saved before it) is not scanned: the chamber holds no vial."""
        if cap == 'acquisition.start' and self._fixture() and not self.holding('cell'):
            raise WorldError('NO_SAMPLE', 'the measuring chamber of %s is empty: no sample vial is in it.' % self.iid,
                             'see `chemlab robot look %s`.' % self.iid)

    def _access(self):
        rt = self._rt()
        if rt.phase == 'running':
            raise WorldError('BUSY', '%s is scanning.' % self.iid, 'wait for the job to end.')
        if rt.sample_lift < 0.10 - 1e-9 or not rt.lid_open:
            raise WorldError('LID_CLOSED', 'the measuring chamber of %s is closed (sample position down or lid shut).' % self.iid,
                             'open it: `chemlab run %s unload`.' % self.iid)
        if rt.plant and rt.temperature > rt.plant['safe_access_temperature_k']:
            raise WorldError('HOT', 'the chamber of %s is still above its safe access temperature.' % self.iid, 'let it cool first.')

    def check_place(self, c, slot):
        super().check_place(c, slot)
        self._access()
        liquid, solid, _ = c.phases()
        v = _liquid_m3(liquid) + sum(kg / (S.density(sid) or 2000.0) for sid, kg in solid.items())
        if not TS_MIN_M3 - 1e-12 <= v <= TS_MAX_M3 + 1e-9:
            raise WorldError('FILL_VOLUME', '%s holds %.1f mL; the TURBISCAN measures 2-20 mL in its vial (data sheet).' % (c.id, v * 1e6),
                             'fill the vial with 2-20 mL of the dispersion.')

    def check_remove(self, c, slot):
        self._access()

    def check_reach(self, c, slot, verb):
        raise WorldError('NO_ACCESS', '%s stands in the measuring chamber of %s.' % (c.id, self.iid), 'take it out first.')

    def environment(self, c, slot):
        return {'temperature_K': self._rt().temperature, 'evaporation': 'bridge'}      # capped vial in the thermostatted chamber

    def on_place(self, c, slot):
        rt = self._rt()
        msgs = []
        if rt.sample is not None:
            r = self.ev_invoke('sample.remove', {})
            self.note(operator_removed=True, status=r.get('status'), error=(r.get('error') or {}).get('code'))
            msgs.append('the lab operator first took out the previous user\'s vial')
        msgs.append(self.register(c))
        return '; '.join(m for m in msgs if m)

    def register(self, c):
        liquid, solid, _ = c.phases()
        pop, kg = colloid_population(c)
        main, share, liq = solvent_of(liquid)
        vl = _liquid_m3(liq)
        if not pop or kg <= 0 or vl <= 0:
            self.note(container=c.id, registered=None, why='no dispersed particles' if vl > 0 else 'no liquid')
            self.registered(c, None)
            return 'nothing dispersed in %s: the scans will show a clear liquid only if the instrument had it - it takes dispersions' % c.id
        # the dispersed phase: volume-weighted over the species
        vols = {sid: k / rho for sid, (cnt, k, rho) in pop.items()}
        vp = sum(vols.values())
        rho_p = kg / vp
        parts = []
        for sid, (cnt, k, rho) in pop.items():
            vf = [n * (W.MID_M[i] ** 3) for i, n in enumerate(cnt)]
            parts.append((vols[sid], W.from_bins(vf) if sum(vf) > 0 else W.monodisperse(1e-6)))
        d50 = W.d50(W.mix(parts))
        V = vl + vp
        phi = vp / V
        rho_l = sum(liq.values()) / vl
        if main in DISPERSANTS:
            mu = dispersant_viscosity(main, self._rt().temperature)
            n_m = DISPERSANTS[main]['n']
        else:
            from .workup import viscosity
            mu, n_m = viscosity(liq), 1.333
        big = max(pop, key=lambda s: pop[s][1])
        o = optics(COLLOIDS[big]['solid'] if big in COLLOIDS else big)
        qs, g = _mie_qs_g(d50, o['n830'], n_m)
        S_km = KM_FROM_TRANSPORT * 3.0 * phi * qs * (1.0 - g) / (2.0 * d50)
        args = dict(volume_m3=float(min(TS_MAX_M3, V)), particle_diameter_m=float(d50), volume_fraction=float(min(0.95, phi)),
                    particle_density_kg_m3=float(min(20000.0, max(100.0, rho_p))), liquid_density_kg_m3=float(rho_l),
                    dynamic_viscosity_pa_s=float(max(1e-4, mu)), scattering_m_inv=float(min(1e6, S_km)), particle_absorption_m_inv=0.0,
                    carrier_absorption_m_inv=0.0, maximum_packing_fraction=TS_MAX_PACKING, label=c.id,
                    source='material world sample %s' % c.id)
        try:
            out = self.host_call('load_world_sample', **args)
        except Exception as exc:                                            # noqa: BLE001
            code = str(exc)
            self.note(container=c.id, registered=None, refused=code, args=args)
            self.registered(c, None)
            why = {'STOKES_REGIME': 'the particles are too large: they settle in seconds (particle Reynolds number above 0.1, outside '
                                    'the instrument\'s Stokes model)', 'PACKING_RANGE': 'the dispersion is more concentrated than a '
                                    'packed bed'}.get(code, code)
            return '%s did not take the vial: %s' % (self.iid, why)
        sid_tag = self.sample_id(c)
        self.registered(c, sid_tag)
        self.note(container=c.id, registered=sid_tag, reference_id=out.get('reference_id'), args=args, species={k: v[1] for k, v in pop.items()},
                  dispersant=main, qs=qs, g=g, stokes_velocity_m_s=(rho_l - rho_p) * 9.80665 * d50 ** 2 / (18 * mu))
        return 'the vial %s is in the measuring chamber (close it: `chemlab run %s load`)' % (c.id, self.iid)

    def on_remove(self, c, slot):
        rt = self._rt()
        if rt.sample is not None:
            r = self.ev_invoke('sample.remove', {})
            self.note(container=c.id, removed=r.get('status'), error=(r.get('error') or {}).get('code'))

    def after_invoke(self, cap, args, response):
        if cap == 'acquisition.start' and response.get('status') in ('accepted', 'succeeded'):
            rt = self._rt()
            self.runs.append({'operation_id': rt.operation_id, 't': self.world.backend.now(), 'method': dict(rt.method or {}),
                              'container': next((k.id for k in self.holding('cell')), None),
                              'reference_id': (rt.sample or {}).get('reference_id'), 'phase': 'running', 'result': None})

    def post_step(self, dt):
        rt = self._rt()
        for run in self.runs:
            if run['phase'] == 'running' and run['operation_id'] in rt.records:
                rec = rt.records[run['operation_id']]
                run['phase'] = rec.get('phase')
                run['result'] = {'tsi': rec.get('tsi'), 'migration_velocity_m_s': rec.get('migration_velocity_m_s'),
                                 'scans': len(rec.get('profiles') or [])}
                run['t_end'] = self.world.backend.now()

    def active(self):
        return self._rt().phase == 'running'


# ======================================================================== water vapour sorption of a world solid (DVS)
_GREENSPAN = 'L. Greenspan, J. Res. Natl. Bur. Stand. 81A, 89-96 (1977), Table 2 (saturated salt solutions, 25 C)'
DELIQUESCENCE = {   # sid: (deliquescence RH at 25 C = RH over the saturated solution, ions per formula unit, source)
    'sodium_chloride': (0.7529, 2, _GREENSPAN), 'potassium_chloride': (0.8434, 2, _GREENSPAN),
    'potassium_bromide': (0.8089, 2, _GREENSPAN), 'lithium_chloride': (0.1130, 2, _GREENSPAN),
    'potassium_carbonate': (0.4316, 3, _GREENSPAN), 'potassium_iodide': (0.6886, 2, _GREENSPAN),
}
# NaCl(aq) at 25 C: osmotic coefficients (R. A. Robinson and R. H. Stokes, Electrolyte Solutions, 2nd ed., Butterworths 1959,
# Appendix 8.10): water activity a_w = exp(-2 m M_w phi)
NACL_PHI = [(0.1, 0.932), (0.5, 0.921), (1.0, 0.936), (2.0, 0.983), (3.0, 1.045), (4.0, 1.116), (5.0, 1.191), (6.0, 1.271)]
M_WATER = 0.018015
WATER_SIGMA_M2 = 0.105e-18          # cross-section of an adsorbed water molecule (the value BET evaluations of water use; stated)
WATER_FILM_C = 10.0                 # stated: BET constant of a water film on a non-porous hydrophilic surface (a weak type II / III)
DVS_T_K = 298.15                    # the cited data are at 25 C: the world gives isotherms at 25 C only


def _salt_aw(sid, m):
    """Water activity of the salt's aqueous solution at molality m (mol/kg)."""
    drh, nu, _ = DELIQUESCENCE[sid]
    if sid == 'sodium_chloride':
        pts = NACL_PHI
        if m <= pts[0][0]:
            phi = pts[0][1]
        elif m >= pts[-1][0]:
            phi = pts[-1][1] + (pts[-1][1] - pts[-2][1]) * (m - pts[-1][0])
        else:
            phi = next(p0 + (p1 - p0) * (m - m0) / (m1 - m0) for (m0, p0), (m1, p1) in zip(pts, pts[1:]) if m0 <= m <= m1)
        return math.exp(-nu * m * M_WATER * phi)
    # other salts (stated): one osmotic coefficient anchored on the saturated solution (a_w = DRH at the world's solubility)
    msat = (S.water_solubility(sid, DVS_T_K) or 0.3) / S.molar_mass(sid)
    phi = -math.log(drh) / (nu * msat * M_WATER)
    return math.exp(-nu * m * M_WATER * phi)


def water_isotherm(sid, ssa_m2_kg):
    """(RH list, kg water / kg dry solid) at 25 C of solid sid: a BET water film on the external surface (WATER_FILM_C, monolayer
    from WATER_SIGMA_M2) below the deliquescence humidity; above it the salt is a solution whose water activity equals the humidity
    (molality from the cited water activities; the saturated solution's water at the DRH from the world's solubility).  None for a
    solid the world has no sorption data for (an organic crystal, a porous solid without a cited water isotherm)."""
    nm = ssa_m2_kg / (NA * WATER_SIGMA_M2) * M_WATER          # kg water per kg in a monolayer
    C = WATER_FILM_C
    film = lambda x: nm * C * x / ((1 - x) * (1 - x + C * x)) if x < 0.999 else nm * 1e3   # noqa: E731
    xs = [0.0] + [0.02 * k for k in range(1, 50)] + [0.99]
    if sid in DELIQUESCENCE:
        drh = DELIQUESCENCE[sid][0]
        msat = (S.water_solubility(sid, DVS_T_K) or 0.36) / S.molar_mass(sid)
        rh, up = [], []
        for x in xs:
            if x < drh - 1e-4:
                rh.append(x)
                up.append(film(x))
        rh += [drh - 1e-4, drh]
        up += [film(drh - 1e-4), 1.0 / (msat * S.molar_mass(sid))]
        for x in xs:
            if x > drh + 1e-4:
                lo, hi = 1e-4, msat            # molality at which a_w = x (a_w falls with m)
                for _ in range(80):
                    mid = 0.5 * (lo + hi)
                    if _salt_aw(sid, mid) > x:
                        lo = mid
                    else:
                        hi = mid
                rh.append(x)
                up.append(max(up[-1], 1.0 / (0.5 * (lo + hi) * S.molar_mass(sid))))
        return rh, up
    if W.pores(sid) or (S.table().get(sid) or {}).get('phase') != 'solid' or _is_organic(sid):
        return None
    return xs, [film(x) for x in xs]


def _is_organic(sid):
    from .ledger import is_organic
    return is_organic(sid)


# ======================================================================== Surface Measurement Systems DVS Resolution
DVS = 'surface_dvsresolution'
DVS_PAN = 'dvs_pan'
DVS_RESERVOIR = 'dvs_reservoir'
DVS_PAN_M3 = 1.0e-6                  # assumption: the sample pan holds up to about 1 cm3 (the balance takes at most 1 g in all)
DVS_RESERVOIR_M3 = 2.5e-4            # assumption: a 250 mL humidifier water bottle
DVS_N2_TOPUP_MOL = 50.0              # the house nitrogen line (assumption: the lab's N2 supply keeps the gas inventory, logged)


class DVSResolutionBridge(Bridge):
    """Surface Measurement Systems DVS Resolution: a few mg of powder on the sample pan (instrument part dvs_pan, reached with the door
    open and the sample chamber lowered) become the runtime's sample with the world's TRUE water-sorption curve at 25 C
    (water_isotherm: cited deliquescence humidities and solution water activities, a surface water film); the humidifier bottle
    (dvs_reservoir, cap off) is refilled with water by pouring.  The water the sample takes up or gives off follows into the world's
    pan.  A solid without cited sorption data is not taken (the world cannot say how it takes up water)."""
    slots = {'pan': {'fits': ('instrument_sample_space',),
                     'about': 'sample pan on the microbalance: open the door and lower the sample chamber (`chemlab run surface_dvsresolution '
                              'unload`), then a few mg of powder by spatula (`chemlab robot scrape --from JAR --to dvs_pan --mass 5mg`); the '
                              'balance takes at most 1 g in all and +-150 mg of change'},
             'reservoir': {'fits': ('instrument_sample_space',),
                           'about': 'water bottle of the humidifier: unscrew its cap (`chemlab call surface_dvsresolution reservoir.open '
                                    '--distance_m 0.045`) and pour purified water in; only water'}}
    PASSIVE_SLOTS = ('pan', 'reservoir')

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.pan = _part(world, DVS_PAN, iid, 'pan', 'sample pan of the DVS Resolution', DVS_PAN_M3, 'sample pan of the DVS Resolution')
        self.res = _part(world, DVS_RESERVOIR, iid, 'reservoir', 'humidifier water bottle of the DVS Resolution', DVS_RESERVOIR_M3,
                         'humidifier water bottle of the DVS Resolution')
        rt = self.host
        if rt.liquid_stock > 1e-12 and not self.res.masses:
            self.res.add('water', rt.liquid_stock)
        self.reg = None
        self.runs = []

    def _rt(self):
        return self.host

    def check_place(self, c, slot):
        raise WorldError('DOES_NOT_FIT', 'the %s is part of %s.' % (slot, self.iid), 'scrape powder onto dvs_pan; pour water into dvs_reservoir.')

    def _access(self, slot):
        rt = self._rt()
        if slot == 'pan':
            if rt.phase == 'running':
                raise WorldError('BUSY', '%s is running.' % self.iid, 'wait for the job to end.')
            if not rt.door or rt.chamber < 0.12 or rt.gas_enabled or rt.temperature > 313.15:
                raise WorldError('CHAMBER_CLOSED', 'the sample chamber of %s is closed (door shut, chamber up or gas flowing).' % self.iid,
                                 'open it: `chemlab run %s unload` (gas off, door open, chamber lowered).' % self.iid)
        else:
            if rt.cap < 0.03 or rt.gas_enabled:
                raise WorldError('CAPPED', 'the humidifier bottle of %s is closed (or the gas is flowing).' % self.iid,
                                 '`chemlab call %s reservoir.open --distance_m 0.045` with the gas off.' % self.iid)

    def check_reach(self, c, slot, verb):
        self._access(slot)

    def check_fill(self, c, slot):
        self._access(slot)

    def check_fill_from(self, c, slot, src):
        liquid, _, _ = src.phases()
        tot = sum(liquid.values())
        if slot == 'reservoir' and (tot <= 0 or liquid.get('water', 0.0) < 0.99 * tot):
            raise WorldError('WATER_ONLY', 'the humidifier runs on purified water only (organic solvents are not configured here).',
                             'pour purified water.')
        if slot == 'pan' and _wet(src):
            raise WorldError('DRY_ONLY', 'the sample pan takes a solid (a few mg by spatula).', 'scrape a powder onto it.')

    def environment(self, c, slot):
        return {'temperature_K': self._rt().temperature if slot == 'pan' else self.world.ambient_K, 'evaporation': 'bridge'}

    def on_fill(self, c, slot):
        rt = self._rt()
        if slot == 'reservoir':
            liquid, _, _ = c.phases()
            w = liquid.get('water', 0.0)
            r1 = self.ev_invoke('stock.unload', {}) if rt.liquid_stock > 0 else {'status': 'succeeded'}
            r2 = self.ev_invoke('stock.load', {'solvent': 'water', 'mass_kg': max(1e-15, min(1.0, w))})
            self.note(reservoir_kg=w, status=(r1.get('status'), r2.get('status')))
            return 'the humidifier bottle holds %.0f mL of water' % (w * 1e3)
        return self.register(c)

    def register(self, c):
        rt = self._rt()
        liquid, solid, _ = c.phases()
        solid = {k: v for k, v in solid.items() if v > W.TINY_KG}
        if not solid:
            return None
        main = max(solid, key=solid.get)
        dry = sum(solid.values())
        p = W.get(c, main, solid)
        iso = water_isotherm(main, W.specific_surface(p, S.density(main) or 2000.0) or 0.0)
        msgs = []
        if rt.sample is not None:
            r = self.ev_invoke('sample.remove', {})
            if self.reg is None:
                msgs.append('the lab operator first took the previous user\'s sample off the pan')
            self.note(removed=True, status=r.get('status'))
            self.reg = None
        if iso is None:
            self.note(container=c.id, registered=None, why='no cited water-sorption data', main=main)
            return 'the pan holds the powder, but this lab has no water-sorption data for %s: the instrument here cannot simulate it' % NW.said(main, 'it')
        if rt.dry_stock < 1.0:                                   # the house nitrogen line (DVS_N2_TOPUP_MOL)
            if rt.dry_stock > 0:
                self.ev_invoke('gas.unload', {})
            r = self.ev_invoke('gas.load', {'amount_mol': DVS_N2_TOPUP_MOL})
            self.note(nitrogen_line_mol=DVS_N2_TOPUP_MOL, status=r.get('status'))
        water = liquid.get('water', 0.0)
        rh, up = iso
        try:
            self.host_call('load_world_sample', dry_mass_kg=float(dry), initial_water_kg=float(water), relative_humidity=rh, uptake_kg_kg=up,
                           temperature_k=DVS_T_K, sorption_tau_s=60.0, desorption_tau_s=60.0, sorption_heat_j_kg=2.44e6,
                           label=c.id, source='material world sample %s (%s)' % (c.id, DELIQUESCENCE.get(main, (None, None, 'surface water film'))[2]))
        except Exception as exc:                                            # noqa: BLE001
            self.note(container=c.id, registered=None, refused=str(exc))
            return '%s did not take the sample: %s' % (self.iid, {'BALANCE_CAPACITY': 'more than the balance takes (1 g in all)'}.get(str(exc), NW.why(exc)))
        self.reg = {'container': c.id, 'main': main, 'dry_kg': dry, 'drh': (DELIQUESCENCE.get(main) or (None,))[0]}
        self.registered(c, 'world-%s' % c.id)
        self.note(container=c.id, registered=True, dry_kg=dry, main=main, water_kg=water, drh=self.reg['drh'],
                  uptake_at_80=float(next(u for x, u in zip(rh, up) if x >= 0.8)))
        msgs.append('the sample is on the pan (close the chamber: `chemlab run %s load`)' % self.iid)
        return '; '.join(msgs)

    def after_invoke(self, cap, args, response):
        if cap == 'acquisition.start' and response.get('status') in ('accepted', 'succeeded'):
            rt = self._rt()
            self.runs.append({'operation_id': rt.operation_id, 't': self.world.backend.now(), 'method': dict(rt.method or {}),
                              'sample': dict(self.reg or {}), 'phase': 'running', 'result': None})

    def post_step(self, dt):
        rt = self._rt()
        if self.reg is not None and rt.sample is not None:          # the water the sample took up / gave off is in the world's pan
            have = self.pan.masses.get('water', 0.0)
            if abs(rt.water - have) > 1e-12:
                self.pan.add('water', rt.water - have)
        if rt.liquid_stock < self.res.masses.get('water', 0.0) - 1e-12:
            self.res.add('water', rt.liquid_stock - self.res.masses.get('water', 0.0))
        for run in self.runs:
            if run['phase'] == 'running' and run['operation_id'] in rt.records:
                rec = rt.records[run['operation_id']]
                run['phase'] = rec.get('phase')
                run['result'] = {'points': [{k: pt.get(k) for k in ('target_relative_humidity', 'mass_kg', 'equilibrated')} for pt in rec.get('points') or []]}
                run['water_kg_end'] = rt.water
                run['t_end'] = self.world.backend.now()

    def active(self):
        return self._rt().phase == 'running'


# ======================================================================== mercury intrusion of a world solid (PoreMaster 60)
HG_GAMMA_N_M = 0.485                 # surface tension of mercury, 25 C (stated: ISO 15901-1:2016 recommends 0.48 N/m and 140 deg when
HG_THETA_DEG = 140.0                 # the sample's own values are unknown; the world uses 0.485 N/m - the operator's entries stay theirs)
PSI_PA = 6894.757293168


def hg_intrusion(p_psd, sid, rho, eps):
    """TRUE cumulative mercury intrusion (pressure Pa, m3 per kg of solid) of a powder bed of bulk porosity eps: the interparticle
    voids (eps / (1 - eps) / rho per kg) open through throats of the Kozeny-Carman hydraulic diameter D_h = (2/3) eps / (1 - eps) d
    (P. C. Carman, Trans. Inst. Chem. Eng. 15, 150 (1937)) - the PSD scaled by that factor gives the throat-size distribution - and
    cited internal pores (powder.pores) fill at their mean diameter (log-normal spread PORE_SIGMA_G); Washburn D = -4 gamma cos(theta)
    / P with the world's mercury values."""
    k = (2.0 / 3.0) * eps / (1.0 - eps)
    v_ip = eps / (1.0 - eps) / rho
    po = W.pores(sid) or {}
    xs = [0.2 * PSI_PA * (60000.0 / 0.2) ** (i / 239.0) for i in range(240)]
    out = []
    for P in xs:
        D = -4.0 * HG_GAMMA_N_M * math.cos(math.radians(HG_THETA_DEG)) / P
        filled_ip = 1.0 - W.cdf(p_psd, D / k)              # throats larger than D: their share of the particle sizes above D / k
        v = v_ip * filled_ip
        if po.get('pore_volume_m3_kg') and po.get('pore_d_m'):
            z = math.log(po['pore_d_m'] / D) / math.log(PORE_SIGMA_G)
            v += po['pore_volume_m3_kg'] * 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
        out.append((P, v))
    for i in range(1, len(out)):
        if out[i][1] < out[i - 1][1]:
            out[i] = (out[i][0], out[i - 1][1])
    return out


PMAST = 'antonpaar_poremaster60'
PM_PART = 'poremaster_penetrometer'


class PoreMaster60Bridge(Bridge):
    """Anton Paar PoreMaster 60: a dry powder spooned into the penetrometer bulb at the open low-pressure port becomes the runtime's
    sample (host load_world_sample: the world's TRUE intrusion curve, hg_intrusion; bulk volume from the world's poured packing).
    The low-pressure fill and scan, the transfer to the high-pressure station and the Washburn evaluation with the agent's entered
    surface tension and contact angle are the runtime's."""
    slots = {'penetrometer': {'fits': ('instrument_sample_space',),
                              'about': 'penetrometer bulb (3.2 cm3) at low-pressure port 1, open (guard up) and empty of mercury: a dry '
                                       'powder by spatula (`chemlab robot scrape --from JAR --to poremaster_penetrometer --mass ...`); '
                                       'the intruded volume must stay within the 0.5 cm3 stem'}}
    PASSIVE_SLOTS = ('penetrometer',)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.part = _part(world, PM_PART, iid, 'penetrometer', 'penetrometer of the PoreMaster 60', 3.2e-6, 'penetrometer bulb (3.2 cm3)')
        self.reg = None
        self.runs = []

    def _rt(self):
        return self.host

    def check_place(self, c, slot):
        raise WorldError('DOES_NOT_FIT', 'the penetrometer is part of %s here.' % self.iid, 'scrape the powder into %s.' % PM_PART)

    def _access(self):
        rt = self._rt()
        if rt.phase == 'running' or rt.position == 'high' or rt.guard[int(rt.position[-1])] < 1.2 or abs(rt.p - 101325.0) > 30 or rt.hg_cell:
            raise WorldError('NO_ACCESS', 'the penetrometer of %s is not open at a low-pressure port (guard down, under pressure, '
                             'filled with mercury or in the high-pressure station).' % self.iid,
                             'bring it to a low-pressure port at ambient pressure and lift its guard (`chemlab run %s unload`).' % self.iid)

    def check_reach(self, c, slot, verb):
        self._access()

    def check_fill(self, c, slot):
        self._access()

    def check_fill_from(self, c, slot, src):
        if _wet(src):
            raise WorldError('DRY_ONLY', 'the penetrometer takes a dry solid.', 'scrape a dry powder in.')

    def environment(self, c, slot):
        return {'target_K': self.world.ambient_K, 'evaporation': 'bridge'}

    def on_fill(self, c, slot):
        rt = self._rt()
        liquid, solid, _ = c.phases()
        solid = {k: v for k, v in solid.items() if v > W.TINY_KG}
        if not solid:
            return None
        if sum(liquid.values()) > 0.005 * sum(solid.values()):
            return 'the powder in the penetrometer is wet: mercury porosimetry needs a dry sample (dry it first)'
        main = max(solid, key=solid.get)
        m = sum(solid.values())
        p = W.combined(c, 'volume', solid)
        rho = sum(solid.values()) / sum(kg / (S.density(s) or 1500.0) for s, kg in solid.items())
        pk = W.packing(p, main, rho)
        eps = pk['bulk_porosity']
        bulk = m / pk['bulk_density_kg_m3']
        curve = hg_intrusion(p, main, rho, eps)
        msgs = []
        if rt.sample is not None:
            r = self.ev_invoke('sample.unload', {})
            if self.reg is None:
                msgs.append('the lab operator first took the previous user\'s sample out of the penetrometer')
            self.note(operator_unloaded=True, status=r.get('status'), error=(r.get('error') or {}).get('code'))
        sid_tag = self.sample_id(c)
        try:
            self.host_call('load_world_sample', sample_id=sid_tag, true_dry_mass_kg=float(m), true_bulk_volume_m3=float(bulk),
                           pressure_pa=[x for x, _ in curve], volume_m3_kg=[v for _, v in curve], label=c.id,
                           source='material world sample %s' % c.id)
        except Exception as exc:                                            # noqa: BLE001
            self.note(container=c.id, registered=None, refused=str(exc))
            why = {'CAPACITY': 'too much powder: its bed or the mercury it takes exceeds the bulb (3.2 cm3) or the stem (0.5 cm3)'}.get(str(exc), NW.why(str(exc)))
            return '; '.join(msgs + ['%s did not take the sample: %s' % (self.iid, why)])
        self.reg = {'container': c.id, 'kg': m, 'bulk_m3': bulk, 'eps': eps, 'main': main, 'total_m3_kg': curve[-1][1]}
        self.registered(c, sid_tag)
        self.note(container=c.id, registered=sid_tag, kg=m, bulk_m3=bulk, bulk_porosity=eps, total_intrusion_m3_kg=curve[-1][1],
                  pores=W.pores(main))
        return '; '.join(msgs + ['the penetrometer holds the sample (close the port: `chemlab run %s load`)' % self.iid])

    def after_invoke(self, cap, args, response):
        if cap == 'acquisition.start' and response.get('status') in ('accepted', 'succeeded'):
            rt = self._rt()
            self.runs.append({'operation_id': rt.operation_id, 't': self.world.backend.now(), 'method': dict(rt.method or {}),
                              'sample': dict(self.reg or {}), 'phase': 'running'})

    def post_step(self, dt):
        rt = self._rt()
        for run in self.runs:
            if run['phase'] == 'running' and run['operation_id'] in rt.records:
                rec = rt.records[run['operation_id']]
                run['phase'] = rec.get('phase')
                run['max_pore_volume_m3_kg'] = rec.get('max_pore_volume_m3_kg')
                run['t_end'] = self.world.backend.now()

    def active(self):
        return self._rt().phase == 'running'


# ======================================================================== Anton Paar Litesizer DIA 700 (dynamic image analysis)
DIA = 'antonpaar_litesizerdia'
DIA_TANK = 'dia_tank'
DIA_TANK_M3 = 0.0006                 # the runtime's liquid module capacity (liquid.fill TANK_CAPACITY 0.6 L)
DIA_PARTICLES = 2000                 # the runtime's largest particle population: the imaged representative sample of the portion


def shape_quantiles(psi):
    """(aspect-ratio quantiles, circularity quantiles) of a powder of Wadell sphericity psi - a STATED mapping (no cited relation
    between the 3D sphericity and the projected-outline descriptors): median aspect ratio = psi, median circularity = sqrt(psi),
    spreads +-0.1 / +-0.05 (a sphere 1 / 1, a cube-like crystal 0.81 / 0.90, a crushed grain 0.65 / 0.81)."""
    a = min(0.98, max(0.1, psi))
    c = min(0.99, max(0.3, math.sqrt(psi)))
    return [max(0.05, a - 0.1), a, min(0.99, a + 0.08)], [max(0.05, c - 0.05), c, min(0.995, c + 0.03)]


class LitesizerDIABridge(Bridge):
    """Anton Paar Litesizer DIA 700 (liquid module): a spatula portion dispersed in the module's tank (water, poured in with the lid
    open) becomes the imaged particle population (host load_world_sample: the world PSD's number quantiles and the shape from its
    sphericity, shape_quantiles - stated); a water-soluble solid dissolves (the ledger decides)."""
    slots = {'tank': {'fits': ('instrument_sample_space',),
                      'about': 'liquid-module tank (up to 0.6 L of water, poured in with the lid open; at least 150 mL to measure): a '
                               'spatula portion of the powder after the background image; emptied by the drain'}}
    PASSIVE_SLOTS = ('tank',)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.tank = _part(world, DIA_TANK, iid, 'tank', 'liquid-module tank of the Litesizer DIA', DIA_TANK_M3 * 1.1,
                          'liquid-module tank of the Litesizer DIA')
        rt = self.host
        if rt.liquid > 1e-12 and not self.tank.masses:
            self.tank.add('water', rt.liquid * (rt.plant or {}).get('liquid_density_kg_m3', 998.2))
        self._liq = rt.liquid
        self.reg = None
        self.runs = []

    def _rt(self):
        return self.host

    def check_place(self, c, slot):
        raise WorldError('DOES_NOT_FIT', 'the tank is part of %s.' % self.iid, 'scrape the powder into %s; pour water into it.' % DIA_TANK)

    def _access(self):
        rt = self._rt()
        if rt.phase == 'running':
            raise WorldError('BUSY', '%s is running.' % self.iid, 'wait for the job to end.')
        if rt.mode != 'liquid' or rt.lid < 1.0:
            raise WorldError('LID_CLOSED', 'the liquid-module lid of %s is closed (or another module is in).' % self.iid,
                             'open it: `chemlab run %s unload`.' % self.iid)

    def check_reach(self, c, slot, verb):
        self._access()

    def check_fill(self, c, slot):
        self._access()

    def check_fill_from(self, c, slot, src):
        liquid, _, _ = src.phases()
        tot = sum(liquid.values())
        if tot > 0 and liquid.get('water', 0.0) < WATER_ONLY * tot:
            raise WorldError('WATER_ONLY', 'the liquid module here runs on water.', 'disperse the powder in water.')

    def environment(self, c, slot):
        return {'target_K': self.world.ambient_K, 'evaporation': 'bridge'}

    def on_fill(self, c, slot):
        rt = self._rt()
        liquid, solid, _ = c.phases()
        v = _liquid_m3(liquid)
        add = min(DIA_TANK_M3, v) - rt.liquid
        if add > 1e-9:
            r = self.ev_invoke('liquid.fill', {'volume_m3': round(add, 12)})
            if r.get('status') == 'succeeded':
                self._liq = self._rt().liquid
        solid = {k: x for k, x in solid.items() if x > W.TINY_KG}
        if not solid:
            gone = sorted(sid for sid in liquid if (S.table().get(sid) or {}).get('phase') == 'solid')
            return 'the powder dissolved in the tank water (%s)' % ', '.join(NW.said(gone, 'all of it')) if gone else None
        if rt.population:
            if self.reg is None:
                return 'the tank still holds the previous user\'s particles: drain it (`chemlab call %s liquid.drain`) and refill it ' \
                       'with water first' % self.iid
            return None
        main = max(solid, key=solid.get)
        p = W.combined(c, 'volume', solid)
        dq = [W.quantile(p, q, 'number') for q in (0.1, 0.5, 0.9)]
        ar, ci = shape_quantiles(p.get('psi') or 0.81)
        rho = sum(solid.values()) / sum(kg / (S.density(s) or 1500.0) for s, kg in solid.items())
        try:
            out = self.host_call('load_world_sample', particle_count=DIA_PARTICLES, density_kg_m3=float(rho), diameter_quantiles_m=dq,
                                 aspect_ratio_quantiles=ar, sphericity_quantiles=ci, label=c.id, source='material world sample %s' % c.id)
        except Exception as exc:                                            # noqa: BLE001
            self.note(container=c.id, registered=None, refused=str(exc))
            return '%s did not take the particles: %s' % (self.iid, {'SIZE_RANGE': 'outside its 0.5 um - 2.5 mm range (liquid module)',
                                                                      'LIQUID_LEVEL': 'the tank needs at least 150 mL of water'}.get(str(exc), NW.why(exc)))
        self.reg = {'container': c.id, 'main': main, 'number_quantiles_m': dq, 'aspect': ar, 'circularity': ci, 'reference_id': out.get('reference_id')}
        self.registered(c, out.get('reference_id'))
        self.note(container=c.id, registered=out.get('reference_id'), **{k: v for k, v in self.reg.items() if k != 'container'})
        return 'the particles are dispersed in the tank (close the lid: `chemlab run %s load`)' % self.iid

    def after_invoke(self, cap, args, response):
        if cap == 'acquisition.start' and response.get('status') in ('accepted', 'succeeded'):
            rt = self._rt()
            self.runs.append({'operation_id': rt.operation_id, 't': self.world.backend.now(), 'method': dict(rt.method or {}),
                              'sample': dict(self.reg or {}), 'phase': 'running'})

    def post_step(self, dt):
        rt = self._rt()
        if rt.liquid < self._liq - 1e-12:
            if rt.liquid <= 1e-12:
                gone = _empty(self.tank)
                self.note(drained=True, to_waste_kg=gone)
                self.reg = None
            elif self._liq > 0:
                _scale(self.tank, rt.liquid / self._liq)
            self._liq = rt.liquid
        for run in self.runs:
            if run['phase'] == 'running' and run['operation_id'] in rt.records:
                rec = rt.records[run['operation_id']]
                run['phase'] = rec.get('phase')
                run['summary'] = rec.get('summary')
                run['t_end'] = self.world.backend.now()

    def active(self):
        return self._rt().phase == 'running'


# ======================================================================== Micromeritics AutoChem III (chemisorption)
ACHEM = 'micromeritics_autochemiii'
ACHEM_TUBE = 'autochem_tube'
METAL_SITES = {   # metal: (atomic volume v_m A^3, surface area per atom a_m A^2) - G. Bergeret and P. Gallezot, 'Particle size and
                  # dispersion measurements', Handbook of Heterogeneous Catalysis, 2nd ed., Wiley-VCH 2008, ch. 3.1.2, Table 1
    'palladium': (14.70, 7.87), 'platinum': (15.10, 8.07),
}
CO_PER_SURFACE_ATOM = 1.0            # stated: linear CO on Pd / Pt surface atoms (the stoichiometry the runtime's dispersion analysis takes)


def metal_dispersion(sid, d32_m):
    """Fraction of surface atoms of metal particles of volume-area mean size d32: D = 6 (v_m / a_m) / d (Bergeret and Gallezot 2008)."""
    v, a = METAL_SITES[sid]
    return min(1.0, 6.0 * (v / a) * 1e-10 / d32_m)


class AutoChemIIIBridge(Bridge):
    """Micromeritics AutoChem III: a weighed portion of a supported or unsupported metal (palladium, platinum) in the quartz U-tube
    (instrument part autochem_tube, furnace open and cold, gas off) becomes the runtime's pulse-chemisorption sample through its own
    evaluator sample.load (explicit parameters; no runtime change): CO capacity = surface metal atoms (metal_dispersion of the
    world PSD's d32) x CO_PER_SURFACE_ATOM.  The carrier and loop gases are the instrument's own manifold (not world containers)."""
    slots = {'tube': {'fits': ('instrument_sample_space',),
                      'about': 'quartz U-tube reactor (furnace open and below 50 C, gas off): a weighed spatula portion of the catalyst'}}
    PASSIVE_SLOTS = ('tube',)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.tube = _part(world, ACHEM_TUBE, iid, 'tube', 'quartz U-tube of the AutoChem III', 2e-6, 'quartz U-tube reactor')
        self.reg = None

    def _rt(self):
        return self.host

    def check_place(self, c, slot):
        raise WorldError('DOES_NOT_FIT', 'the U-tube is part of %s here.' % self.iid, 'scrape the catalyst into %s.' % ACHEM_TUBE)

    def _access(self):
        rt = self._rt()
        if not rt.opened or rt.temperature > 323.15 or rt.gas_enabled or rt.phase == 'running':
            raise WorldError('NO_ACCESS', 'the furnace of %s is closed, hot or the gas is flowing.' % self.iid,
                             'stop the gas, let it cool below 50 C and open the furnace (`chemlab run %s unload`).' % self.iid)

    def check_reach(self, c, slot, verb):
        self._access()

    def check_fill(self, c, slot):
        self._access()

    def environment(self, c, slot):
        return {'temperature_K': self._rt().temperature, 'evaporation': 'bridge'}

    def on_fill(self, c, slot):
        rt = self._rt()
        _, solid, _ = c.phases()
        solid = {k: v for k, v in solid.items() if v > W.TINY_KG}
        if not solid:
            return None
        metals = {k: v for k, v in solid.items() if k in METAL_SITES}
        if rt.sample is not None:
            self.ev_invoke('sample.remove', {})
        tot = sum(solid.values())
        if not metals:
            self.note(container=c.id, registered=None, why='no chemisorbing metal with cited site data', solid=solid)
            return 'the tube holds the sample, but it has no metal this lab models chemisorption for (Pd, Pt)'
        cap = 0.0
        for sid, kg in metals.items():
            d32 = W.sauter(W.get(c, sid, solid))
            cap += metal_dispersion(sid, d32) * kg / S.molar_mass(sid) * CO_PER_SURFACE_ATOM
        d_part = W.d50(W.combined(c, 'volume', solid))
        args = dict(label='material world sample %s' % c.id, reference_id=None, accept_unknown_conditions=True, accept_engineering_kinetics=True,
                    mode='pulse', inert_mass_kg=float(tot), particle_diameter_m=float(min(0.009, d_part)), capacity_mol=float(max(1e-12, cap)),
                    initial_bound_mol=0.0, adsorbate='co', preexponential_s=1000.0, activation_j_mol=0.0, reaction_enthalpy_j_mol=0.0)
        r = self.ev_invoke('sample.load', args)
        ok = r.get('status') == 'succeeded'
        self.note(container=c.id, registered=ok, args=args, metals=metals, error=(r.get('error') or {}).get('code'))
        if not ok:
            return '%s did not take the sample: %s' % (self.iid, (r.get('error') or {}).get('code'))
        self.reg = {'container': c.id, 'capacity_mol': cap, 'metals': metals}
        self.registered(c, 'world-%s' % c.id)
        return 'the catalyst is in the U-tube (close the furnace: `chemlab run %s load`)' % self.iid


# ======================================================================== Freeman FT4 powder rheometer (held-out class mechanical)
FT4 = 'freeman_ft4powder'
FT4_VESSEL = 'ft4_vessel'
FT4_VESSEL_M3 = 85e-6                # the runtime's vessel (plant: 50 mm, 85 mL)
FT4_MATERIAL = {   # world species -> the FT4 runtime's cited library record of that material (shear-cell flow function etc.)
    'acetylsalicylic_acid': 'strathclyde_row_007', 'benzoic_acid': 'strathclyde_row_012', 'caffeine': 'strathclyde_row_015',
    'calcium_carbonate': 'strathclyde_row_016', 'magnesium_stearate': 'strathclyde_row_058',
}
KC_CONSTANT = 180.0                  # Kozeny-Carman: k = eps^3 (psi d32)^2 / (180 (1 - eps)^2) (Carman 1937)


class FT4PowderBridge(Bridge):
    """Freeman FT4: powder spooned into the 50 mm / 85 mL test vessel (instrument part ft4_vessel; blade up, vessel unclamped, door
    open) becomes the runtime's sample through its own evaluator sample.load with the CITED library record of that material
    (FT4_MATERIAL: the Strathclyde FT4 dataset's measured flow function etc.; the world's PSD does not change those cited anchors -
    stated), the world's poured bulk density and solid density, and the bed permeability from Kozeny-Carman.  A material without a
    cited record is not taken (the world cannot say how it flows)."""
    slots = {'vessel': {'fits': ('instrument_sample_space',),
                        'about': 'borosilicate test vessel 50 mm x 85 mL (blade at the top, clamp open, door open): powder by spatula'}}
    PASSIVE_SLOTS = ('vessel',)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.vessel = _part(world, FT4_VESSEL, iid, 'vessel', 'test vessel of the FT4', FT4_VESSEL_M3, 'FT4 test vessel 50 mm x 85 mL')
        self.reg = None

    def _rt(self):
        return self.host

    def check_place(self, c, slot):
        raise WorldError('DOES_NOT_FIT', 'the test vessel is part of %s here.' % self.iid, 'scrape the powder into %s.' % FT4_VESSEL)

    def _access(self):
        rt = self._rt()
        if rt.position > 1e-9 or abs(rt.omega) > 1e-9 or rt.gas_enabled or rt.clamp or not rt.door or rt.phase == 'running':
            raise WorldError('NO_ACCESS', 'the vessel of %s is not accessible (blade down or turning, clamped, door shut).' % self.iid,
                             'raise the blade, stop it, release the vessel clamp (`chemlab call %s clamp.set --locked false`) and open '
                             'the door (`chemlab call %s door.set --opened true`).' % (self.iid, self.iid))

    def check_reach(self, c, slot, verb):
        self._access()

    def check_fill(self, c, slot):
        self._access()

    def environment(self, c, slot):
        return {'target_K': self.world.ambient_K, 'evaporation': 'bridge'}

    def on_fill(self, c, slot):
        rt = self._rt()
        _, solid, _ = c.phases()
        solid = {k: v for k, v in solid.items() if v > W.TINY_KG}
        if not solid:
            return None
        main = max(solid, key=solid.get)
        ref = FT4_MATERIAL.get(main)
        if rt.sample is not None:
            self.ev_invoke('sample.remove', {})
        if ref is None:
            self.note(container=c.id, registered=None, why='no cited flow record', main=main)
            return 'the vessel holds the powder, but this lab has no flow data for %s: the instrument here cannot simulate it' % NW.said(main, 'it')
        from ..hosts import import_runtime
        ex = dict(import_runtime('asset_runtime.freeman_ft4powder').SAMPLE_EXAMPLE)
        m = sum(solid.values())
        p = W.combined(c, 'volume', solid)
        rho_s = m / sum(kg / (S.density(s) or 1500.0) for s, kg in solid.items())
        pk = W.packing(p, main, rho_s)
        eps = pk['bulk_porosity']
        d = (p.get('psi') or 0.81) * W.sauter(p)
        k = eps ** 3 * d * d / (KC_CONSTANT * (1 - eps) ** 2)
        ex.update(reference_id=ref, mass_kg=float(m), conditioned_bulk_density_kg_m3=float(pk['bulk_density_kg_m3']),
                  solid_density_kg_m3=float(rho_s), permeability_m2=float(max(1e-18, k)))
        r = self.ev_invoke('sample.load', ex)
        ok = r.get('status') == 'succeeded'
        self.note(container=c.id, registered=ok, reference_id=ref, args=ex, error=(r.get('error') or {}).get('code'))
        if not ok:
            return '%s did not take the powder: %s' % (self.iid, {'VESSEL_CAPACITY': 'more than the 85 mL vessel holds'}.get(
                (r.get('error') or {}).get('code'), (r.get('error') or {}).get('code')))
        self.reg = {'container': c.id, 'reference_id': ref, 'kg': m}
        self.registered(c, 'world-%s' % c.id)
        return 'the vessel holds the powder (clamp it and close the door: `chemlab run %s load`)' % self.iid


# ======================================================================== registration (end of module)
BRIDGES.update({PSA: PSA1190Bridge, DLS: LitesizerDLSBridge, SAXS: SAXSpaceBridge, ASORB: Autosorb6100Bridge, TSCAN: TurbiscanLabBridge, DVS: DVSResolutionBridge,
                PMAST: PoreMaster60Bridge, DIA: LitesizerDIABridge, ACHEM: AutoChemIIIBridge, FT4: FT4PowderBridge})
