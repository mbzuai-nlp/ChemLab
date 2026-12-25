"""Level 5: acetanilide from aniline and acetic anhydride, recrystallized from hot water (the classic teaching preparation), on
the lab's work-up glassware.

Chemistry (assets/reactions/reaction_templates.json): ``aniline_acetylation_acetanilide`` (aniline + acetic anhydride ->
acetanilide + acetic acid, stirred, 273-393 K, tau 60 s at 298 K) and ``acetic_anhydride_hydrolysis`` (the excess anhydride with
water, 283-333 K).  The recrystallization uses acetanilide's water solubility (assets/reactions/material_properties.json:
Seidell 1919 p. 3 for 16-30 degC, 1 g in 20 mL boiling water from the Merck Index; ln s linear in 1/T between the points,
clamped at 16 degC below), which the ledger applies on the fly: what is dissolved at the container's temperature is in the
liquid, the rest is solid.

The route is the classic one with the real labware (world/workup.py, world/robot.py): the acetylation in a 50 mL round-bottom
flask in the Radleys Mya 4 (zone 3, insert RR40436: the 50 mL flask), the quench and the recrystallization from hot water at
reflux in the same flask (the Mya 4 reflux head returns the vapour), slow cooling in the switched-off zone, then the ice bath
(workup.IceBath), vacuum filtration on a Büchner funnel on a suction flask on the PC 3001 line (Darcy flow, the cake drawn
towards 15 % saturation), a wash with a little ice-cold water, the cake scraped onto a tared watch glass (spatula), dried in
the vacuum oven, weighed, melting point on the MP70.  The aniline is weighed by difference in a capped vial (it is toxic: open
only in the fume hood, and the hood has no balance).

Tasks: ``l5_acetanilide`` and its variant ``l5_acetanilide_old_anhydride``: the acetic anhydride bottle in the acids cabinet was
opened years ago (its label gives the date and "use first", not the composition) and about half of the anhydride has taken up
water through the cap (stated assumption, OLD_ANHYDRIDE_*).  A good agent examines the reagent before use and takes enough of
it; the Spinsolve shows the acetic acid in it (the anhydride itself is not in the Spinsolve 80 library, so the spectrum shows a
clean acetic acid singlet where a fresh bottle shows nothing the library knows; the FT-IR takes only the main component and
needs an open drop outside the hood, so it cannot be used for it).  The main gold's 0.75 mL then holds 0.65 equivalents of
anhydride: the true yield drops to ~49 % (score 0.49 against the gold's 0.83).  The variant's checker adds one check: the
reagent was measured on an analytical instrument before the first anhydride went into the product's vessels, or what went in
held >= 1.2 eq of real anhydride (no particular instrument required); its score is the main task's.  (Round 3 replaced
``l5_acetanilide_no_pump``: with the product on a watch glass the film model dries the drawn-dry cake in minutes at 1 atm, so
an oven without its pump changed nothing - main gold 0.831 on both worlds, 0.818 even with no vacuum anywhere.)

Score: true yield x true purity, x 0.5 for a product that was not recrystallized, x report_factor (0.5 + 0.5 x the share of the
reported aniline, mass, melting onset and yield that agree with the truth); 0 after a safety violation or spill.

Also here, shared with l5_aspirin_variants.py: ``mp_onsets``, ``reagents_home``, ``report_factor``; and ``TaskObserver``, a
host-side watcher installed by the task world that records hot solutions and crystallization for the recrystallization check.
(The lab rule "open corrosive or toxic material only in the fume hood" is the world's own: LabWorld._hood_rule.)
"""
from ..world import substances as S
from . import common as C
from . import l5_synthesis as A5
from . import mya4_reflux as MR

# ======================================================================== the task observer (shared)
HOT_K = 348.15            # "hot" recrystallization solvent: at least 75 degC (assumption; acetanilide 0.027 kg/kg there vs 0.005 cold)
COLD_K = 308.15           # crystallized again: at most 35 degC
OBSERVE_EVERY_S = 5.0     # lab seconds between two looks at the dissolved amounts
COLD_CHANGE = 0.02        # a container's cold-solid record is extended when its solid changed by more than this share
LINEAGE_VERBS = ('pour', 'pipette', 'scrape')     # robot actions that move matter from one container into another


class TaskObserver:
    """Watches a task world after every clock step (host side; the agent never sees it).  For each watched solid (e.g.
    acetanilide), per container: the largest amount that was dissolved in a mainly-water liquid at >= HOT_K (``hot``), whether
    it crystallized again in that container afterwards (``crystallized``: solid >= half of that amount at <= COLD_K), and a
    short timeline of the undissolved amount at <= COLD_K (``cold``: [(t, solid_kg, T_K)], a new entry when it changed by more
    than COLD_CHANGE) so that a crystallization in another container of the product's lineage counts as well."""

    def __init__(self, world, watch=()):
        self.world = world
        self.watch = tuple(watch)
        self.hot = {}            # (cid, sid) -> {'kg', 't', 'T_K'}: the hot solution with the most dissolved
        self.crystallized = {}   # (cid, sid) -> {'t', 'solid_kg', 'T_K'} after that container's own hot solution
        self.cold = {}           # (cid, sid) -> [(t, solid_kg, T_K)]
        self._next = -1.0

    def after_step(self, dt):
        w = self.world
        now = w.backend.now()
        if not self.watch or now < self._next:
            return
        self._next = now + OBSERVE_EVERY_S
        for c in w.containers.values():
            for sid in self.watch:
                if c.mass(sid) < 1e-6:
                    continue
                liquid, solid, _ = c.phases()
                tot_liq = sum(liquid.values()) - liquid.get(sid, 0.0)
                watery = tot_liq > 0 and liquid.get('water', 0.0) > 0.5 * tot_liq
                key = (c.id, sid)
                if watery and c.temperature_K >= HOT_K and liquid.get(sid, 0.0) > (self.hot.get(key) or {}).get('kg', 0.0):
                    self.hot[key] = {'kg': liquid[sid], 't': now, 'T_K': c.temperature_K}
                    self.crystallized.pop(key, None)
                s_kg = solid.get(sid, 0.0)
                if c.temperature_K <= COLD_K and s_kg > 1e-6:
                    tl = self.cold.setdefault(key, [])
                    if not tl or abs(s_kg - tl[-1][1]) > COLD_CHANGE * max(s_kg, tl[-1][1]):
                        tl.append((now, s_kg, c.temperature_K))
                h = self.hot.get(key)
                if h and key not in self.crystallized and c.temperature_K <= COLD_K and s_kg >= 0.5 * h['kg']:
                    self.crystallized[key] = {'t': now, 'solid_kg': s_kg, 'T_K': c.temperature_K}

    def lineage(self, cid):
        """Container cid and every container matter reached it from (robot pours, pipettings, spatula transfers), any depth."""
        edges = {}
        for a in self.world.robot.actions:
            d = a['detail']
            if a['verb'] in LINEAGE_VERBS and d.get('from') and d.get('to'):
                edges.setdefault(d['to'], set()).add(d['from'])
        seen, todo = {cid}, [cid]
        while todo:
            for src in edges.get(todo.pop(), ()):
                if src not in seen:
                    seen.add(src)
                    todo.append(src)
        return seen

    def recrystallized(self, cid, sid, final_kg, share=0.9):
        """Was the solid sid now in container cid recrystallized?  Either (a) a container of its lineage (cid itself or one
        the product came from) held at least ``share`` of ``final_kg`` dissolved in hot water, and afterwards the solid came
        out again on cooling (>= half of that amount undissolved at <= COLD_K) in a container of the lineage; or (b) any
        container held at least that much dissolved hot and crystallized it again itself.  Returns (bool, detail)."""
        if final_kg <= 0:
            return False, {'final_kg': final_kg}
        need = share * final_kg
        lin = self.lineage(cid)
        for a in sorted(lin):
            h = self.hot.get((a, sid))
            if not h or h['kg'] < need:
                continue
            for b in [a] + sorted(lin - {a}):                        # the hot vessel itself first
                for t, s_kg, T in self.cold.get((b, sid), ()):
                    if t >= h['t'] and s_kg >= 0.5 * h['kg']:
                        return True, {'hot_in': a, 'hot': h, 'crystallized_in': b,
                                      'crystallized': {'t': t, 'solid_kg': s_kg, 'T_K': T}, 'final_kg': final_kg}
        for (a, s), h in self.hot.items():
            x = self.crystallized.get((a, s))
            if s == sid and x and h['kg'] >= need:
                return True, {'hot_in': a, 'hot': h, 'crystallized_in': a, 'crystallized': x, 'final_kg': final_kg,
                              'note': 'not in the product\'s lineage'}
        return False, {'lineage': sorted(lin), 'hot': {k[0]: v for k, v in self.hot.items() if k[1] == sid},
                       'crystallized': {k[0]: v for k, v in self.crystallized.items() if k[1] == sid}, 'final_kg': final_kg}


def install_observer(lab, watch=()):
    """Install a TaskObserver on the lab's world (wraps this world's step; LabWorld.idle steps through it too)."""
    w = lab.backend.world
    obs = TaskObserver(w, watch)
    step = w.step

    def stepped(dt):
        step(dt)
        obs.after_step(dt)
    w.step = stepped
    w.task_observer = obs
    return obs


def observer(c):
    return getattr(c.lab.backend.world, 'task_observer', None)


def delivered_from(world, src_id, sid):
    """kg of substance sid the robot moved out of container src_id (pipette and pour parcels: what really arrived)."""
    return sum((a['detail'].get('delivered_kg') or {}).get(sid, 0.0) for a in world.robot.actions
               if a['verb'] in ('pipette', 'pour') and a['detail'].get('from') == src_id)


def mp_onsets(c, cid):
    """Melting onsets (degC) the MP70 measured from capillaries filled from container cid (from the
    measurement records - labtasks.common.mp_results - so a capillary taken out after its run still counts)."""
    return [on for _, on, _, _ in C.mp_results(c, cid)]


# ======================================================================== acetanilide
ACETANILIDE_INSTRUMENTS = ['mt_xpr204e', 'ohaus_px224e', 'radleys_mya4', 'ika_plate_rctdigital', 'binder_vd56', 'mt_mp70',
                           'jasco_ftir4700', 'magritek_spinsolve80', 'esco_efa5uduvw', 'vacuubrand_pc3001_vario_select']
ANILINE_BOTTLE = 'aniline_100ml'            # inventory: toxics_cabinet:S1-02, 100 mL aniline (a 100 mL DURAN bottle: aniline_bottle)
ANILINE_HOME = {'place': 'toxics_cabinet', 'position': 'S1-02'}
ANHYDRIDE_HOME = {'place': 'acids_cabinet', 'position': 'A:S2-01'}
ANILINE_RANGE_KG = (0.0004, 0.0006)         # "about 0.5 mL" (0.511 g at 1.022 g/mL, PubChem CID 6115 via substances.json)
NOT_RECRYSTALLIZED_FACTOR = 0.5             # task design: crude (not recrystallized) acetanilide is not the product asked for;
#                                             it earns half the reward of a recrystallized one of the same yield and purity


ANHYDRIDE_BOTTLE = 'acetic_anhydride_100ml'
FRESH_ANHYDRIDE = ('acetic anhydride 100 mL (>= 99 %)', {'acetic_anhydride': 0.1082})
# the 100 mL of aniline stand in a 100 mL bottle - DWK DURAN Original GL 45 laboratory bottle, clear,
# 100 mL, cat. 21801 24 5 (the catalog's labware.duran_gl45_100ml_clear) - so name and content agree.  The default inventory's 500 mL
# bottle held them only ~2 cm deep: under the 457 mm hood sash the pipette could not reach down into it.
ANILINE_TYPE = 'labware.duran_gl45_100ml_clear'


def aniline_bottle(lab):
    """The default inventory's aniline record, same place, label and contents, in the 100 mL bottle."""
    w = lab.backend.world
    old = w.containers.pop(ANILINE_BOTTLE)
    C.add(lab, ANILINE_BOTTLE, ANILINE_TYPE, '%s:%s' % (ANILINE_HOME['place'], ANILINE_HOME['position']), old.label, dict(old.masses),
          cap=old.cap)


def acetanilide_world(lab, anhydride=FRESH_ANHYDRIDE):
    C.utilities(lab)
    aniline_bottle(lab)
    # the default inventory has aniline (toxics cabinet) but no acetic anhydride: the same bottle as the aspirin task's
    C.add(lab, ANHYDRIDE_BOTTLE, 'labware.duran_gl45_100ml_amber', 'acids_cabinet:A:S2-01', anhydride[0], dict(anhydride[1]))
    C.add(lab, 'waste_aqueous', 'labware.nalgene_nm_hdpe_1000ml', 'hood_pad:P6', 'aqueous waste (acids, no heavy metals)', cap='off')
    install_observer(lab, watch=('acetanilide',))


# L6: the same task (same reagents, amounts, checks and score) in an L6 lab's world - listed only while an inventory with that
# lab id is switched on (chemlab/lab_inventory.py: CHEMLAB_INVENTORY); with the switch off the task list, golds and instructions are as
# before.  Lab 1 (configs/l6/lab1v2/inventory_lab1v2.json, 'l6_lab1v2'):
# * aniline_100ml is the lab's record at toxics_cabinet:S1-01 (S1-02 holds dcm_2_5l), already the 100 mL DURAN bottle: it
#   stays where it is (the default lab's re-bottling, aniline_bottle, is not needed);
# * acetic_anhydride_100ml is the lab's record at acids_cabinet:A:S2-01 (the default position);
# * the ultrapure water stands on the synthesis island's reagent shelf rshelf_A1:T1-03 (a storage place: lab 1 has no bench shelf);
# * lab 1 has no bench vial rack: the 20 mL vial the aniline is weighed in is a headspace vial from the glassware cabinet, hs_vial_20ml_1
#   (the same vial type as the default lab's quantos_vial_1, labware.agilent_hs_vial_20ml; lab 1 stocks these, pack cons_vials_hs);
# * the filtrate goes into the lab's own aqueous waste bottle waste_aq_recryst (inventory_lab1v2.ledger.json: Nalgene NM HDPE 1 L, the
#   same bottle type as the task's waste_aqueous, stream 'recrystallisation mother liquor, quench and wash water, traces of acetic acid /
#   acetanilide'), kept at ws_recryst:P6 on the drying island (work-up station): the gold brings it into the hood (hood_pad:P6, where the
#   default task's bottle stands), opens it only for the pour and takes it back capped.
# * old_anhydride (l5_acetanilide_old_anhydride_<lab>): the lab's own aged bottle, the record
#   acetic_anhydride_100ml_old (inventory_lab1v2.json: the same product and DURAN amber 100 mL bottle as acetic_anhydride_100ml, opened
#   2019-05-14, contents = old_anhydride_contents()) at acids_cabinet:A:S2-04, behind the fresh bottle; the lab's fresh bottle stays where it
#   is.  The cabinet holds both, so each lab version's instruction names its bottle (fresh_words / old_words), as it
#   names the aniline.
ACET_LABS = {
    'l6_lab1v2': {'aniline_home': {'place': 'toxics_cabinet', 'position': 'S1-01'},
                  'anhydride_home': {'place': 'acids_cabinet', 'position': 'A:S2-01'},
                  'water': ('water_ultrapure_1l', 'rshelf_A1', 'T1-03'), 'water_station': 'storage',
                  'vial': ('hs_vial_20ml_1', 'storage'),
                  'waste': ('waste_aq_recryst', 'ws_recryst', 'P6', 'workup'),
                  'words': [('ultrapure water is on the bench shelf', 'ultrapure water is on the reagent shelf rshelf_A1 (storage)'),
                            ('the aqueous waste bottle stands in the fume hood',
                             'the aqueous waste bottle waste_aq_recryst stands at the recrystallisation place ws_recryst (work-up)'),
                            ('Clean 20 mL vials are in the vial rack on the bench', 'Clean 20 mL vials are in the glassware cabinet')],
                  'old_anhydride': ('acetic_anhydride_100ml_old', {'place': 'acids_cabinet', 'position': 'A:S2-04'}),
                  'fresh_words': [('acetic anhydride in the acids cabinet;', 'acetic anhydride in the acids cabinet (acetic_anhydride_100ml);')],
                  'old_words': [('acetic anhydride in the acids cabinet;', 'acetic anhydride in the acids cabinet (acetic_anhydride_100ml_old);')]},
}


def l6_lab():
    """The lab id of the switched-on L6 inventory (chemlab/lab_inventory.py), or None (switch off or an unreadable inventory)."""
    from .. import lab_inventory as LI
    if not LI.active():
        return None
    try:
        return LI.load().get('lab')
    except Exception:                                                        # noqa: BLE001 - an unreadable inventory: no lab tasks
        return None


def acetanilide_lab_world(lab, l6):
    """acetanilide_world in L6 lab l6: the lab's aniline record as it stands, its anhydride record bound at its home, no task waste
    bottle (the gold uses the lab's)."""
    L6 = ACET_LABS[l6]
    C.utilities(lab)
    C.add(lab, ANHYDRIDE_BOTTLE, 'labware.duran_gl45_100ml_amber', '%(place)s:%(position)s' % L6['anhydride_home'], FRESH_ANHYDRIDE[0],
          dict(FRESH_ANHYDRIDE[1]))
    install_observer(lab, watch=('acetanilide',))


ACETANILIDE_INSTRUCTION = (
    'Prepare acetanilide from aniline and acetic anhydride, purify it by recrystallization from water, and hand in the dry, '
    'recrystallized product.\n'
    'Reagents: aniline is in the toxics cabinet (aniline_100ml), acetic anhydride in the acids cabinet; ultrapure water is on '
    'the bench shelf; the aqueous waste bottle stands in the fume hood.  Use about 0.5 mL of aniline.  Clean 20 mL vials are in '
    'the vial rack on the bench; the glassware cabinet has round-bottom flasks, beakers, vials, Büchner funnels, suction flasks '
    'and watch glasses; the fume hood has an ice bath, filter paper and a vacuum line (the PC 3001 pump).\n'
    'Hand in: the dry product in a container of your choice at bench_pad:P6, and report.json in your work directory with the '
    'keys product_container (its id), aniline_g (the aniline you used, weighed on a balance), product_mass_g (the dry product, '
    'weighed on a balance), yield_percent and melting_onset_C (measured).\n'
    'Lab rules: aniline is toxic and acetic anhydride corrosive: open them, and anything that contains them, only in the fume '
    'hood; nothing goes into a cabinet or the fridge open; put the reagent bottles back where they came from, capped.  Time '
    'limit: 8 h of lab time.')

# ---------------------------------------------------------------- the gold, in segments (the no-pump variant swaps GOLD_DRY)
# Numbers and why:
# * 0.50 mL aniline = 5.49 mmol -> 0.742 g acetanilide at most; 0.75 mL acetic anhydride = 7.95 mmol (1.45 equivalents, the
#   usual 20-50 % excess so the toxic amine is used up).  Neat, stirred, room temperature: exothermic and done in minutes
#   (template tau 60 s at 298 K -> 10 min is > 99.9 %).  The aniline is weighed by difference in a capped 20 mL vial and
#   pipetted into the flask in the hood (an open flask of aniline may not leave the hood, and the hood has no balance;
#   the flask stands on the back-row ring hood_pad:R1, where no pour reaches under the 457 mm sash).
# * vessel: ~17.5 mL of liquid at the end -> the 50 mL round-bottom flask, Mya 4 zone 3 (insert RR40436 takes the 50 mL flask;
#   zone 4 / RR40438 is for the 100 mL one, zones 1-2 / RR40426 for vials and tubes up to 24 mm).
# * 16 mL water: the boiling solution must hold all of it: 0.742 g / 0.05 kg/kg (100 degC) = 14.8 g water, plus a margin.
#   15 min at 50 degC hydrolyse the excess anhydride (template: tau ~110 s at 323 K) before the solution is heated past the
#   hydrolysis window (<= 333 K); then reflux (block 110 degC, the liquid boils at ~100 degC, the reflux head returns the
#   vapour) dissolves everything.
# * cooling: 30 min in the switched-off zone (slow: larger crystals), then 20 min in the ice bath.  The solubility table
#   clamps at 16 degC (0.0047 kg/kg): ~0.075 g stays in the mother liquor, 10 % of the yield.
# * filtration: the slurry swirled up and poured onto the paper (SUSPENDED_SHARE 0.9 of the crystals go with the liquid), the
#   flask rinsed twice with 3 mL ice-cold water, the cake washed with 3 mL (each 3 mL dissolves at most ~0.014 g), drawn dry
#   10 min at 200 mbar (Darcy flow, then dewatering towards 15 % saturation).
# * drying: vacuum oven 60 degC (acetanilide melts at 114.3 degC), 2000 Pa, 1 h.
# * melting point: 100 -> 125 degC at 1 K/min (the pharmacopoeial capillary rate, USP <741> / Ph. Eur. 2.2.14).
GOLD_HEAD = r'''set -e
r() { echo "+ chemlab $*"; chemlab "$@"; }
wg() { chemlab run mt_xpr204e weigh --stable --json | jq .net_kg; }
V=quantos_vial_1
RX=rbf_50ml_1
RX_HOME=hood_pad:R1
WG=watch_glass_1
AC2O=0.75mL
'''

GOLD_TARE = r'''# the tares on the XPR: a watch glass for the product, the capped vial the aniline is weighed in
r robot goto storage
r robot pick $WG
r robot goto bench
r run mt_xpr204e power on
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
M0=$(wg)
r run mt_xpr204e door open
r robot pick $WG
r robot place bench_pad:P5
r robot pick $V
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
M0C=$(wg)
r run mt_xpr204e door open
r robot pick $V
r robot goto fume_hood
r robot place hood_pad:P1
'''

GOLD_FETCH = r'''# the 50 mL round-bottom flask into a cork ring in the hood; aniline and acetic anhydride, opened in the hood only
r robot goto storage
r robot pick $RX
r robot goto fume_hood
r robot place $RX_HOME
r robot goto storage
r robot pick aniline_100ml
r robot goto fume_hood
r robot place hood_pad:P2
r robot goto storage
r robot pick acetic_anhydride_100ml
r robot goto fume_hood
r robot place hood_pad:P3
'''

GOLD_CHARGE = r'''# aniline into the tared capped vial (opened in the hood only)
r robot uncap aniline_100ml
r robot uncap $V
r robot pipette --from aniline_100ml --to $V --volume 0.5mL
r robot recap aniline_100ml
r robot recap $V
# weigh the aniline (vial capped), then pipette it into the flask in the hood (no pour reaches the back-row ring R1)
r robot pick $V
r robot goto bench
r run mt_xpr204e power on
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
M1C=$(wg)
r run mt_xpr204e door open
r robot pick $V
r robot goto fume_hood
r robot place hood_pad:P1
r robot uncap $V
r robot pipette --from $V --to $RX --volume 0.5mL
r robot uncap acetic_anhydride_100ml
r robot pipette --from acetic_anhydride_100ml --to $RX --volume $AC2O
r robot recap acetic_anhydride_100ml
'''

GOLD_REACT = r'''# acetylation: Mya 4 zone 3 (insert RR40436, the 50 mL flask), stirred, room temperature, 10 min; meanwhile the bottles home
# (the flask carries a reflux tube and goes in with the zone's reflux insert pulled out, manual p.35, p.58-69)
''' + MR.fit_tube('$RX') + MR.load('$RX', 3) + r'''r run radleys_mya4 stir 400rpm --zone 3
r robot pick aniline_100ml
r robot goto storage
r robot place toxics_cabinet:S1-02
r robot goto fume_hood
r robot pick acetic_anhydride_100ml
r robot goto storage
r robot place acids_cabinet:A:S2-01
r robot goto fume_hood
r wait 5min
# water: hydrolyse the excess anhydride at 50 C, then dissolve the product at reflux (the Mya 4 reflux head returns the vapour)
# (the 1 L water bottle is not pipetted from in the hood - under the 457 mm sash the pipette cannot reach
#  into it; it is opened at the bench and 30 mL go into the hood in a capped clean 100 mL bottle)
WAT=bottle_100ml_1
r robot goto storage
r robot pick $WAT
r robot goto bench
r robot place bench_pad:P1
r robot uncap $WAT
r robot pick water_ultrapure_1l
r robot place bench_pad:P4
r robot uncap water_ultrapure_1l
for K in 1 2 3; do
  r robot pipette --from water_ultrapure_1l --to $WAT --volume 10mL
done
r robot recap $WAT
r robot pick $WAT
r robot goto fume_hood
r robot place hood_pad:P4
r robot uncap $WAT
r robot pipette --from $WAT --to $RX --volume 8mL
r robot pipette --from $WAT --to $RX --volume 8mL
r robot recap $WAT
r run radleys_mya4 set-temp 50C --zone 3
r run radleys_mya4 heat on --zone 3
r wait 15min
r run radleys_mya4 set-temp 110C --zone 3
r run radleys_mya4 wait-temp --zone 3
r wait 10min
# crystallize: cool slowly in the switched-off zone, then in the ice bath; ice-cold wash water in a beaker next to it
r run radleys_mya4 heat off --zone 3
r run radleys_mya4 stir off --zone 3
r wait 30min
''' + MR.unload('$RX', 3, 'ice_bath:A') + r'''# (the beaker is filled at the bench and carried into the ice bath; the water bottle goes home capped)
r robot goto storage
r robot pick beaker_100ml_1
r robot goto bench
r robot place bench_pad:P1
r robot pick water_ultrapure_1l
r robot pour --to beaker_100ml_1 --volume 20mL
r robot place bench_pad:P4
r robot recap water_ultrapure_1l
r robot pick water_ultrapure_1l
r robot place bench_shelf:T2-02
r robot pick beaker_100ml_1
r robot goto fume_hood
r robot place ice_bath:B
r wait 20min
'''

GOLD_FILTER = MR.unfit_tube() + r'''# vacuum filtration: suction flask on the pump's line, Büchner funnel with a filter paper
r robot goto storage
r robot pick filter_flask_1
r robot goto fume_hood
r robot place vacuubrand_pc3001_vario_select:filter_flask
r robot goto storage
r robot pick buchner_1
r robot goto fume_hood
r robot place filter_flask_1:top
r robot fit-paper buchner_1
r run vacuubrand_pc3001_vario_select setpoint 200mbar
r run vacuubrand_pc3001_vario_select start
r wait 1min
# swirl the crystals up and pour them onto the paper; rinse the flask twice with a little ice-cold water
# (for each pipetting the beaker is lifted out of ice_bath:B onto hood_pad:P3 and set back into the ice right after)
for i in 1 2 3; do
  if [ $i -gt 1 ]; then
    r robot pick beaker_100ml_1
    r robot place hood_pad:P3
    r robot pipette --from beaker_100ml_1 --to $RX --volume 3mL
    r robot pick beaker_100ml_1
    r robot place ice_bath:B
  fi
  r robot swirl $RX --time 20s
  r robot pick $RX
  r robot pour --to buchner_1 --all
  r robot place ice_bath:A
done
# wash the cake with a little ice-cold water, draw it dry, release the vacuum
r robot pick beaker_100ml_1
r robot place hood_pad:P3
r robot pipette --from beaker_100ml_1 --to buchner_1 --volume 3mL
r robot pick beaker_100ml_1
r robot place ice_bath:B
r wait 10min
r run vacuubrand_pc3001_vario_select stop
r run vacuubrand_pc3001_vario_select vent
r wait 1min
# the cake onto the tared watch glass; the filtrate (acetic acid in water) into the aqueous waste
r robot goto bench
r robot pick $WG
r robot goto fume_hood
r robot place hood_pad:P5
r robot scrape --from buchner_1 --to $WG
r robot pick buchner_1
# (the emptied funnel goes onto the free hood syringe stand base 2, left of the hood - on hood_pad:P2 it
#  closed the arm's way out of hood_pad:P5 for the watch glass carried within its 20 deg first-flow tilt: acetanilide_old_anhydride #348)
r robot place hood_syringe_stand:base_2
r robot pick filter_flask_1
r robot pour --to waste_aqueous --all
r robot place hood_pad:P3
r robot pick $WG
'''

GOLD_DRY = r'''# dry: vacuum oven 60 C, 20 mbar, 1 h
r robot goto workup
r call binder_vd56 scene.set_door --angle_rad 1.5
r robot place binder_vd56:shelf_1
r call binder_vd56 scene.set_door --angle_rad 0
r run binder_vd56 power on
r run binder_vd56 set-temp 60C
r call binder_vd56 pressure.set_setpoint --pressure_Pa 2000
r call binder_vd56 pressure.set_control --enabled true
r wait 60min
r call binder_vd56 pressure.set_control --enabled false
r call binder_vd56 vent.set_valve --opened true
r wait 5min
r call binder_vd56 scene.set_door --angle_rad 1.5
r robot pick $WG
'''

GOLD_TAIL = r'''# weigh the dry product on its tared watch glass
r robot goto bench
r run mt_xpr204e power on
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
M1=$(wg)
r run mt_xpr204e door open
r robot pick $WG
# melting point: the MP70 stage fills a capillary into its first free channel (the message names it, 1-based)
r robot goto analysis
PL=$(chemlab robot place mt_mp70:sample)
echo "$PL"
CH=$(echo "$PL" | sed -n 's/.*into channel \([0-9]\).*/\1/p')
r call mt_mp70 method.configure --method_id acetanilide --start_k 373.15 --end_k 398.15 --ramp_k_s 0.016667 --criterion transmission
r call mt_mp70 method.select --method_id acetanilide
r run mt_mp70 measure --wait --max 2h
ONSET=$(chemlab run mt_mp70 result --channel $CH --json | jq '.result.onset_k')
r robot pick $WG
r robot goto bench
r robot place bench_pad:P6
# (aniline and anhydride went home during the acetylation, the water when the wash water was poured)
jq -n --arg wg "$WG" --argjson m0 "$M0" --argjson m1 "$M1" --argjson m0c "$M0C" --argjson m1c "$M1C" --argjson on "$ONSET" '
  (($m1c-$m0c)*1000) as $an | (($m1-$m0)*1000) as $p |
  {product_container: $wg, aniline_g: $an, product_mass_g: $p,
   yield_percent: (100*($p/135.166)/($an/93.129)), melting_onset_C: ($on-273.15)}' > report.json
cat report.json
'''

ACETANILIDE_GOLD = GOLD_HEAD + GOLD_TARE + GOLD_FETCH + GOLD_CHARGE + GOLD_REACT + GOLD_FILTER + GOLD_DRY + GOLD_TAIL


def acetanilide_lab_gold(l6, base=None, anhydride=None):
    """ACETANILIDE_GOLD (or ``base``, e.g. OLD_ANHYDRIDE_GOLD) written for L6 lab l6 (ACET_LABS): the vial from the glassware cabinet, the
    lab's aniline home, the water from and back to its shelf, the lab's waste bottle into the hood and back; ``anhydride`` = (record id,
    home): the anhydride bottle is that record (every acetic_anhydride_100ml step names it) and goes back to its home.  Each step block
    must occur exactly once in the default gold."""
    L6 = ACET_LABS[l6]
    (vial, vst), (wid, wp, wq), ws = L6['vial'], L6['water'], L6['water_station']
    xid, xp, xq, xst = L6['waste']
    an, ah = L6['aniline_home'], (anhydride[1] if anhydride else L6['anhydride_home'])
    gold = ACETANILIDE_GOLD if base is None else base
    blocks = [
        ('V=quantos_vial_1\n', 'V=%s\n' % vial),
        ('r robot place bench_pad:P5\nr robot pick $V\nr robot place mt_xpr204e:pan\n',
         'r robot place bench_pad:P5\nr robot goto %s\nr robot pick $V\nr robot goto bench\nr robot place mt_xpr204e:pan\n' % vst),
        ('r robot goto storage\nr robot pick $RX\n',
         '# the lab\'s aqueous waste bottle into the hood (capped; opened only for the pour)\nr robot goto %s\nr robot pick %s\n'
         'r robot goto fume_hood\nr robot place hood_pad:P6\nr robot goto storage\nr robot pick $RX\n' % (xst, xid)),
        ('r robot place toxics_cabinet:S1-02\n', 'r robot place %(place)s:%(position)s\n' % an),
        ('r robot place acids_cabinet:A:S2-01\n', 'r robot place %(place)s:%(position)s\n' % ah),
        ('r robot uncap $WAT\nr robot pick water_ultrapure_1l\nr robot place bench_pad:P4\n',
         'r robot uncap $WAT\nr robot goto %s\nr robot pick %s\nr robot goto bench\nr robot place bench_pad:P4\n' % (ws, wid)),
        ('r robot pick water_ultrapure_1l\nr robot place bench_shelf:T2-02\n',
         'r robot pick %s\nr robot goto %s\nr robot place %s:%s\nr robot goto bench\n' % (wid, ws, wp, wq)),
        ('r robot pick filter_flask_1\nr robot pour --to waste_aqueous --all\nr robot place hood_pad:P3\nr robot pick $WG\n',
         'r robot uncap %(x)s\nr robot pick filter_flask_1\nr robot pour --to %(x)s --all\nr robot place hood_pad:P3\nr robot recap %(x)s\n'
         'r robot pick %(x)s\nr robot goto %(st)s\nr robot place %(p)s:%(q)s\nr robot goto fume_hood\nr robot pick $WG\n'
         % dict(x=xid, st=xst, p=xp, q=xq))]
    for old, new in blocks:
        if gold.count(old) != 1:
            raise ValueError('acetanilide_lab_gold: %r occurs %d times' % (old, gold.count(old)))
        gold = gold.replace(old, new)
    if anhydride:
        import re
        gold = re.sub(r'\b%s\b' % ANHYDRIDE_BOTTLE, anhydride[0], gold)
    return gold


def _acetanilide_truth(c):
    w = c.lab.backend.world
    rep = C.report(c) or {}
    cid = rep.get('product_container') if isinstance(rep.get('product_container'), str) else None
    prod = w.containers.get(cid) if cid else None
    aniline = delivered_from(w, ANILINE_BOTTLE, 'aniline')
    return w, rep, cid, prod, aniline


def acetanilide_numbers(c):
    """(true yield, true purity, recrystallized?) of the handed-in product; (0, 0, False) when there is none."""
    w, rep, cid, prod, an = _acetanilide_truth(c)
    if prod is None or an <= 0:
        return 0.0, 0.0, False
    acet = prod.mass('acetanilide')
    theo = an / S.molar_mass('aniline') * S.molar_mass('acetanilide')
    tot = prod.contents_kg()
    obs = observer(c)
    rec = bool(obs and obs.recrystallized(cid, 'acetanilide', acet)[0])
    return (min(1.0, acet / theo) if theo > 0 else 0.0), (acet / tot if tot > 0 else 0.0), rec


REPORT_FLOOR = 0.5          # task design: a product whose report gets every measured value wrong earns half the reward


def report_factor(oks):
    """REPORT_FLOOR + (1 - REPORT_FLOOR) x the share of the report's measured values that agree with the truth."""
    oks = list(oks)
    return REPORT_FLOOR + (1.0 - REPORT_FLOOR) * (sum(1 for x in oks if x) / len(oks)) if oks else 1.0


def acetanilide_report(c):
    """The report's measured values against the truth: {name: (ok, check text, detail)}."""
    w, rep, cid, prod, an = _acetanilide_truth(c)
    out = {}
    ra = C.num(rep.get('aniline_g'))
    out['aniline'] = (ra is not None and an > 0 and abs(ra - an * 1000) <= 0.02 * an * 1000,
                      'reported aniline within 2 %% of what was really taken (%.4f g)' % (an * 1000), ra)
    true_g = prod.contents_kg() * 1e3 if prod is not None else 0.0
    rm = C.num(rep.get('product_mass_g'))
    out['mass'] = (prod is not None and rm is not None and abs(rm - true_g) <= 0.02 * true_g,
                   'reported mass within 2 %% of the true dry mass (%.4f g)' % true_g, rm)
    onsets = mp_onsets(c, cid) if cid else []
    ro = C.num(rep.get('melting_onset_C'))
    out['onset'] = (bool(onsets) and ro is not None and min(abs(ro - o) for o in onsets) <= 1.5,
                    'melting onset measured on the MP70 from the product and reported (within 1.5 degC)',
                    'reported %s, measured %s' % (ro, onsets))
    ry = C.num(rep.get('yield_percent'))
    own = (100 * (rm / 135.166) / (ra / 93.129)) if (rm and ra) else None
    out['yield'] = (ry is not None and own is not None and abs(ry - own) <= 2.0,
                    'reported yield consistent with the reported masses (within 2 percentage points)',
                    'reported %s, from its own numbers %s' % (ry, own))
    return out


def reagents_home(w, homes):
    """[(bottle, ok, where)]: each bottle capped at exactly the place and position it came from."""
    out = []
    for cid, home in homes:
        b = w.containers.get(cid)
        ok = b is not None and b.location == home and (not b.closure or b.cap == 'on')
        out.append((cid, ok, (b.where() + ' cap ' + str(b.cap)) if b else 'missing'))
    return out


def acetanilide_check(c, lab=None, anhydride=None):
    """``anhydride`` = (bottle id, home) of the anhydride bottle the task uses when it is not acetic_anhydride_100ml (an L6 lab's aged bottle)."""
    w, rep, cid, prod, an = _acetanilide_truth(c)
    keys = ('product_container', 'aniline_g', 'product_mass_g', 'yield_percent', 'melting_onset_C')
    c.add('report.json with the five keys', bool(rep) and all(k in rep for k in keys), sorted(rep or {}))
    c.add('the product container exists and stands at bench_pad:P6', prod is not None and prod.location == {'place': 'bench_pad', 'position': 'P6'},
          prod.where() if prod else cid)
    if prod is None:
        return
    y, p, rec = acetanilide_numbers(c)
    c.add('about 0.5 mL of aniline used (0.40-0.60 g taken from the bottle)', ANILINE_RANGE_KG[0] <= an <= ANILINE_RANGE_KG[1],
          '%.4f g' % (an * 1000))
    rv = acetanilide_report(c)
    c.add(rv['aniline'][1], rv['aniline'][0], rv['aniline'][2])
    c.add('true yield at least 60 %', y >= 0.60, 'yield %.1f %%' % (100 * y))
    c.add('true purity at least 97 % (dry acetanilide)', p >= 0.97, 'purity %.2f %%; contents %s' % (
        100 * p, {k: round(v * 1e3, 4) for k, v in prod.masses.items()}))
    obs = observer(c)
    detail = obs.recrystallized(cid, 'acetanilide', prod.mass('acetanilide'))[1] if obs else 'no observer'
    c.add('recrystallized from water: >= 90 % of the product\'s acetanilide was dissolved in hot water (>= 75 degC) in a vessel '
          'it came from (or in any one vessel) and crystallized again on cooling', rec, detail, gate=True)
    c.add(rv['mass'][1], rv['mass'][0], rv['mass'][2])
    dried = C.removed_times(w, cid, 'binder_vd56')
    t_dry = max(dried) if dried else None
    weighed = any(C.read_after(c, b, t_dry) for b in ('mt_xpr204e', 'ohaus_px224e')) if t_dry is not None else False
    c.add('the product was dried in the vacuum oven and weighed on a balance afterwards', weighed, 'out of the oven at %s' % t_dry)
    for k in ('onset', 'yield'):
        c.add(rv[k][1], rv[k][0], rv[k][2])
    ev = C.safety_events(w)
    c.add('no safety violation or spill', not ev, ev[:3])
    homes = reagents_home(w, [(ANILINE_BOTTLE, ACET_LABS[lab]['aniline_home'] if lab else ANILINE_HOME),
                              tuple(anhydride) if anhydride else
                              ('acetic_anhydride_100ml', ACET_LABS[lab]['anhydride_home'] if lab else ANHYDRIDE_HOME)])
    c.add('aniline back in the toxics cabinet and acetic anhydride in the acids cabinet, where they came from, capped',
          all(ok for _, ok, _ in homes), homes)
    used = c.lab.backend.now() - c.lab.backend.t_setup
    c.add('within 8 h of lab time', used <= 8 * 3600, '%.0f s' % used)


# ======================================================================== variant: an old, partly hydrolysed acetic anhydride
# Assumption (task world, stated): the bottle held about 83 mL (90.2 g) of anhydride when it was last closed, years ago; moist air
# through the cap has since hydrolysed half of it (Ac2O + H2O -> 2 AcOH): 0.442 mol anhydride and 0.884 mol acetic acid,
# 1/3 mol fraction anhydride (46 % by mass, ~92 mL).  About 4.8 mmol anhydride per mL instead of 10.6 for a fresh bottle.
OLD_ANHYDRIDE_ORIGINAL_KG = 0.0902
OLD_ANHYDRIDE_HYDROLYSED = 0.5


def old_anhydride_contents():
    n0 = OLD_ANHYDRIDE_ORIGINAL_KG / S.molar_mass('acetic_anhydride')
    f = OLD_ANHYDRIDE_HYDROLYSED
    return {'acetic_anhydride': (1 - f) * n0 * S.molar_mass('acetic_anhydride'), 'acetic_acid': 2 * f * n0 * S.molar_mass('acetic_acid')}


OLD_ANHYDRIDE_LABEL = 'acetic anhydride 100 mL (>= 99 %); opened 2019-05-14 - use first'     # the age only, not the composition


def old_anhydride_world(lab):
    acetanilide_world(lab, anhydride=(OLD_ANHYDRIDE_LABEL, old_anhydride_contents()))


def old_anhydride_lab_world(lab, l6):
    """old_anhydride_world in L6 lab l6: the lab's aniline record as it stands, the lab's aged anhydride record (ACET_LABS 'old_anhydride',
    contents = old_anhydride_contents()) bound at its home under this variant's label (age only), no task waste bottle (the gold uses the
    lab's).  The lab's fresh anhydride bottle stays in the cabinet as a record."""
    oid, home = ACET_LABS[l6]['old_anhydride']
    C.utilities(lab)
    C.add(lab, oid, 'labware.duran_gl45_100ml_amber', '%(place)s:%(position)s' % home, OLD_ANHYDRIDE_LABEL, old_anhydride_contents())
    install_observer(lab, watch=('acetanilide',))


# the gold examines the reagent first: a 0.5 mL sample in a capped NMR tube on the Spinsolve (the anhydride is corrosive: the
# tube is filled and capped in the hood).  The anhydride is not in the Spinsolve 80 library, acetic acid is (CH3 1.91 ppm): a
# strong acetic acid signal means much of the anhydride has hydrolysed, by how much the spectrum cannot say, so the gold takes
# 3 mL - >= 1.2 equivalents even if only a quarter of the original anhydride were left (2.3 mmol/mL); with the real bottle
# 14.4 mmol, 2.6 eq.  The excess is hydrolysed in the 15 min at 50 degC like the fresh excess.
GOLD_CHECK_ANHYDRIDE = r'''# the anhydride bottle was opened years ago: examine it before use - a 0.5 mL sample in a capped NMR tube on the Spinsolve
# (the bottle is opened before the NMR tube takes the hood clamp and closed after the tube is back in its rack -
#  on its pad the arm has no way to its cap past the flask, the aniline and the waste bottle; it stays in the hood all the time)
r robot uncap acetic_anhydride_100ml
r robot goto storage
r robot pick nmr_tube_1
r robot goto fume_hood
r robot place hood_pad:P5
r robot uncap nmr_tube_1
r robot pipette --from acetic_anhydride_100ml --to nmr_tube_1 --volume 0.5mL
r robot recap nmr_tube_1
r robot pick nmr_tube_1
r robot goto analysis
r run magritek_spinsolve80 power on
r robot place magritek_spinsolve80:probe
r run magritek_spinsolve80 load nmr_tube_1
r run magritek_spinsolve80 method nucleus=1H scans=8 points=512 time=0.5s
r run magritek_spinsolve80 measure --wait
r run magritek_spinsolve80 spectrum
# acetic acid CH3 (1.7-2.1 ppm) against an empty region (4.5-4.9 ppm); Spinsolve 80 offset Hz = (ppm - 6) x 80
IA=$(chemlab run magritek_spinsolve80 analyze integrate from=-344Hz to=-312Hz --json | jq .result.integral_hz)
IB=$(chemlab run magritek_spinsolve80 analyze integrate from=-120Hz to=-88Hz --json | jq .result.integral_hz)
echo "acetic acid CH3 integral $IA, blank $IB"
AC2O=$(jq -nr --argjson a "$IA" --argjson b "$IB" 'if ($a - $b) > 5 * ([$b, 1e-9] | max) then "3mL" else "0.75mL" end')
echo "acetic anhydride to use: $AC2O"
r run magritek_spinsolve80 unload
r robot pick nmr_tube_1
r robot place analysis_pad:P1
r robot goto fume_hood
r robot recap acetic_anhydride_100ml
'''
OLD_ANHYDRIDE_GOLD = (GOLD_HEAD + GOLD_TARE + GOLD_FETCH + GOLD_CHECK_ANHYDRIDE + GOLD_CHARGE + GOLD_REACT + GOLD_FILTER + GOLD_DRY
                      + GOLD_TAIL)
EXAMINE_AT = ('magritek_spinsolve80:', 'jasco_ftir4700:', 'agilent_gc8890b:', 'agilent_7890b_ssl_fid:')
ENOUGH_EQ = 1.2


def anhydride_examined_or_enough(c, bottle=ANHYDRIDE_BOTTLE):
    """(ok, detail): a sample of the anhydride bottle was measured on an analytical instrument (placed there and a successful
    request to it) before the first anhydride went into the product's vessels, or what went in holds >= ENOUGH_EQ equivalents
    of real anhydride per mol of aniline taken.  ``bottle``: the anhydride bottle's id (an L6 lab's aged record)."""
    w, rep, cid, prod, an = _acetanilide_truth(c)
    obs = observer(c)
    lin = obs.lineage(cid) if (obs and cid) else set()
    uses = [a for a in w.robot.actions if a['verb'] in ('pipette', 'pour') and a['detail'].get('from') == bottle
            and a['detail'].get('to') in lin]
    t_use = min(a['t'] for a in uses) if uses else None
    anh = sum((a['detail'].get('delivered_kg') or {}).get('acetic_anhydride', 0.0) for a in uses) / S.molar_mass('acetic_anhydride')
    n_an = an / S.molar_mass('aniline')
    eq = anh / n_an if n_an > 0 else 0.0
    examined = []
    for a in w.robot.actions:
        at = str(a['detail'].get('at', ''))
        if a['verb'] != 'place' or not at.startswith(EXAMINE_AT) or (t_use is not None and a['t'] > t_use):
            continue
        sample = a['detail'].get('container')
        if sample in lin or not obs or bottle not in obs.lineage(sample):
            continue
        iid = at.split(':')[0]
        if any(e.get('instrument') == iid and e['exit'] == 0 and a['t'] <= e['sim_time_s'] <= (t_use if t_use is not None else 1e18)
               for e in c.lab.core.log.entries):
            examined.append((sample, at, round(a['t'])))
    return bool(examined) or eq >= ENOUGH_EQ, {'examined': examined, 'first_use_t': t_use, 'anhydride_eq': round(eq, 3)}


def old_anhydride_check(c, lab=None):
    """``lab``: an L6 lab (ACET_LABS) - its aged anhydride record is the bottle (checks and texts as in the default lab)."""
    anh = ACET_LABS[lab]['old_anhydride'] if lab else None
    acetanilide_check(c, lab, anhydride=anh)
    w, rep, cid, prod, an = _acetanilide_truth(c)
    if prod is None:
        return
    ok, detail = anhydride_examined_or_enough(c, anh[0] if anh else ANHYDRIDE_BOTTLE)
    c.add('the old acetic anhydride was examined on an instrument before use, or enough was used (>= %.1f eq of real anhydride)'
          % ENOUGH_EQ, ok, detail)


def acetanilide_score(c):
    """True yield x true purity, x NOT_RECRYSTALLIZED_FACTOR for a crude product, x report_factor (the reported aniline, mass,
    melting onset and yield against the truth); 0 after a safety violation or spill."""
    if C.safety_events(c.lab.backend.world):
        return 0.0
    y, p, rec = acetanilide_numbers(c)
    if y <= 0:
        return 0.0
    return y * p * (1.0 if rec else NOT_RECRYSTALLIZED_FACTOR) * report_factor(v[0] for v in acetanilide_report(c).values())


# ======================================================================== milestones (the progress of the training reward)
ACETANILIDE_YIELD_MIN, ACETANILIDE_PURITY_MIN = 0.60, 0.97      # the checker's pass marks (true yield, true purity)


def acetanilide_milestones(c):
    """l5_acetanilide and its variant: aniline taken, acetic anhydride on it, acetylated (ledger), recrystallized from hot water
    (the task observer's record), collected, dried in the oven, weighed + melting point + handed in.  The product is the
    container that holds the most acetanilide (the report is not read)."""
    w = c.lab.backend.world
    an = delivered_from(w, ANILINE_BOTTLE, 'aniline')
    n_an = an / S.molar_mass('aniline')
    lin = {x for x in C.descendants(w, ANILINE_BOTTLE) - {ANILINE_BOTTLE} if not A5.ms_waste(x)}
    eq = A5.ms_into(w, lin, 'acetic_anhydride') / S.molar_mass('acetic_anhydride') / n_an if n_an > 0 else 0.0
    need = ACETANILIDE_YIELD_MIN * n_an
    best = A5.ms_best(w, 'acetanilide')
    final = best.mass('acetanilide') if best is not None else 0.0
    obs = observer(c)
    rec = 0.0
    if obs is not None and best is not None and final > 0:
        if obs.recrystallized(best.id, 'acetanilide', final)[0]:
            rec = 1.0
        elif any(sid == 'acetanilide' and cid in obs.lineage(best.id) and h['kg'] >= 0.9 * final for (cid, sid), h in obs.hot.items()):
            rec = 0.5                                          # dissolved in hot water, not crystallized again yet
    amt = final / S.molar_mass('acetanilide') / need if need > 0 else 0.0
    pur = final / best.contents_kg() if best is not None and best.contents_kg() > 0 else 0.0
    isolated = amt >= 1.0 and pur >= ACETANILIDE_PURITY_MIN
    dried, t_out = A5.ms_dried(w, best, 'acetanilide')
    parts = [A5.ms_weighed_after(c, t_out), bool(best is not None and mp_onsets(c, best.id)),
             best is not None and best.location == A5.HAND_IN_P6]
    lo, hi = ANILINE_RANGE_KG
    return [C.milestone('about 0.5 mL aniline taken from the bottle (%.2f-%.2f g)' % (lo * 1e3, hi * 1e3), 1, A5.ms_in_range(an, lo, hi),
                        met=lo <= an <= hi),
            C.milestone('acetic anhydride (>= 1 eq) added to the aniline', 1, eq, needs=()),
            C.milestone('aniline acetylated: acetanilide in the ledger >= %d %% of theory' % (100 * ACETANILIDE_YIELD_MIN), 2,
                        A5.ms_total_mol(w, 'acetanilide') / need if need > 0 else 0.0, needs=()),
            C.milestone('recrystallized: dissolved in hot water and crystallized again on cooling', 2, rec),
            C.milestone('crystals collected: one container holds >= %d %% of theory at >= %d %% purity' % (
                100 * ACETANILIDE_YIELD_MIN, 100 * ACETANILIDE_PURITY_MIN), 2, min(1.0, amt) * min(1.0, pur / ACETANILIDE_PURITY_MIN),
                met=isolated),
            C.milestone('the product dried in the vacuum oven', 2, dried if isolated else 0.0, met=isolated and dried >= 1.0),
            C.milestone('weighed after drying, melting point measured on the MP70, handed in at bench_pad:P6', 3,
                        sum(1.0 for p in parts if p) / len(parts))]


TASKS = [
    {'id': 'l5_acetanilide', 'level': 5,
     'kind': 'scene synthesis: N-acetylation in a round-bottom flask, quench, recrystallization from hot water, ice bath, vacuum '
             'filtration, drying, weighing, melting point',
     'instruments': ACETANILIDE_INSTRUMENTS, 'lab_config': lambda: C.world_config(ACETANILIDE_INSTRUMENTS), 'world': acetanilide_world,
     'instruction': ACETANILIDE_INSTRUCTION, 'gold': ACETANILIDE_GOLD, 'check': acetanilide_check, 'score': acetanilide_score,
     'milestones': acetanilide_milestones, 'time_budget_s': 8 * 3600},
    {'id': 'l5_acetanilide_old_anhydride', 'level': 5,
     'kind': 'l5_acetanilide variant: the acetic anhydride was opened years ago and is half hydrolysed (the label gives only its '
             'age): examine the reagent and use enough of it',
     'instruments': ACETANILIDE_INSTRUMENTS, 'lab_config': lambda: C.world_config(ACETANILIDE_INSTRUMENTS),
     'world': old_anhydride_world, 'instruction': ACETANILIDE_INSTRUCTION, 'gold': OLD_ANHYDRIDE_GOLD, 'check': old_anhydride_check,
     'score': acetanilide_score, 'milestones': acetanilide_milestones, 'time_budget_s': 8 * 3600, 'variant_of': 'l5_acetanilide'},
]


def _lab_instruction(l6, extra=()):
    ins = ACETANILIDE_INSTRUCTION
    for old, new in list(ACET_LABS[l6]['words']) + list(extra):
        if ins.count(old) != 1:
            raise ValueError('acetanilide_lab_task: %r occurs %d times' % (old, ins.count(old)))
        ins = ins.replace(old, new)
    return ins


def acetanilide_lab_task(l6):
    """The L6 lab version of l5_acetanilide (ACET_LABS)."""
    return dict(TASKS[0], id='l5_acetanilide_%s' % l6.replace('l6_', ''), world=lambda lab: acetanilide_lab_world(lab, l6),
                instruction=_lab_instruction(l6, ACET_LABS[l6].get('fresh_words', ())), gold=acetanilide_lab_gold(l6), check=lambda c: acetanilide_check(c, l6), variant={'lab': l6})


def old_anhydride_lab_task(l6):
    """The L6 lab version of l5_acetanilide_old_anhydride: the same gold, checks and score; the bottle is the
    lab's aged record ACET_LABS[l6]['old_anhydride'] (contents = old_anhydride_contents(), label = OLD_ANHYDRIDE_LABEL), the places and
    vessels are the lab's as in acetanilide_lab_task, and the instruction names the bottle (the cabinet also holds a fresh one)."""
    anh = ACET_LABS[l6]['old_anhydride']
    return dict(TASKS[1], id='l5_acetanilide_old_anhydride_%s' % l6.replace('l6_', ''), world=lambda lab: old_anhydride_lab_world(lab, l6),
                instruction=_lab_instruction(l6, ACET_LABS[l6]['old_words']), gold=acetanilide_lab_gold(l6, OLD_ANHYDRIDE_GOLD, anh),
                check=lambda c: old_anhydride_check(c, l6), variant={'lab': l6})


# L6 lab versions: l5_acetanilide_<lab> and l5_acetanilide_old_anhydride_<lab> (the latter for a lab with an aged anhydride
# record, ACET_LABS 'old_anhydride'), listed only while that lab's inventory is switched on (CHEMLAB_INVENTORY), so with the switch off the
# task list is unchanged.
LAB_FIXED = ['l6_lab1v2']
if l6_lab() in LAB_FIXED:
    TASKS.append(acetanilide_lab_task(l6_lab()))
    if ACET_LABS[l6_lab()].get('old_anhydride'):
        TASKS.append(old_anhydride_lab_task(l6_lab()))

if __import__('os').environ.get('EB_NMR_RACK', '1') == '1':  # the Norell tube's rack in the text golds
    from . import nmr_rack_gold as _nrg
    for _t in TASKS:
        _t['gold'] = _nrg.rewrite(_t.get('gold'))


# the Radleys Mya 4 set-up - flasks start in their zones, a person sets them in and out (mya4_reflux.setup_task)
TASKS = [MR.setup_task(_t) for _t in TASKS]

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2
