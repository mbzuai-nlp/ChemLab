"""The lab robot: one mobile manipulator with one gripper, driven by ``chemlab robot VERB ...``.

What it can do and what each costs is what the Matterix bench robot does (pick, place, uncap, recap, pour) plus driving between
stations and a pipette for small volumes.  Every action takes lab time (layout.DURATION_S, travel = distance / speed); the
instruments run on while it works.  The rules are the physical ones the bench run has:

* one gripper: hold one container at a time; uncapping and recapping need the container standing (in a place or a slot), the
  gripper empty;
* reach: the robot works only at the station it is at (``goto`` first); a container in an instrument comes out and goes in
  only when the instrument lets it (door open, no run going: the instrument's bridge decides);
* pouring: from the held, open container into an open one at the same station.  A pour delivers the asked volume with a
  relative error (POUR_REL_SD, seeded); what does not fit in the receiver spills (an event).  The agent is told what it
  asked for, not what arrived - a balance tells the rest, as at the bench;
* pipetting: 0.1-10 mL with PIPETTE_REL_SD, from an open container to an open container at the same station; into a syringe larger than
  10 mL the draw goes up to the syringe's own capacity (SYRINGE_STROKE: the syringe draws the liquid itself, one stroke of its plunger);
* a pour carries heat (the receiver takes the enthalpy-mixed temperature, workup.mix_temperature) and, from a container mixed
  in the last moments (swirled, stirred up by an addition), the suspended solid: SUSPENDED_SHARE of the solid in proportion
  to the liquid poured (the rest sticks to the glass); from a settled container only the liquid goes (decanting), except
  that pouring all of it off also carries DECANT_FINES_SHARE of the solid; a container taken off a running stirrer counts as
  freshly mixed (its solid still suspended) for MIX_AFTER_ADDING_S; the size classes of a metal black (world/particles.py,
  FILTER_AIDS) travel with every pour, pipetting and spatula transfer, and from a settled liquid its fine classes go
  with the liquid as far as they are still suspended (Stokes settling);
* work-up: a round-bottom flask stands only in a cork ring (pad positions R1, R2), the ice bath, an instrument slot made
  for it or the glassware cabinet; a Büchner funnel goes on a suction flask (``place FLASK:top``) and needs a filter paper
  (``fit-paper``, from a paper box at the station; ``fit-paper FUNNEL --box BOX`` with a box of membrane filters lays a membrane on
  the paper); ``scrape`` moves a solid with a spatula (workup.RECOVERY) - also a filter aid onto the paper (a Celite pad);
* reflux tubes (Radleys RR99918/1, Mya 4 manual issue 16 p.58-61): ``place TUBE at FLASK:top`` fits the
  held tube onto a standard B24/29 round-bottom flask standing at this station (cone into the neck, connecting cap screwed
  down: a place plus a recap); ``pick TUBE`` unscrews it again (a pick plus an uncap, p.61).  Both only with the flask outside an
  instrument (the tube goes on before the flask goes into the Mya 4, p.59-61 then p.69).  A flask carries its tube along; the
  tube's neck takes no spatula and the flask is not poured out through it, while liquid can go in down the tube (pour, pipette)
  and be pipetted out (aliquots through the Easy-On cap septum, p.64).  The Mya 4 zone rules are its bridge's
  (process_bridges.Mya4Bridge: the reflux inserts of the head, head_1 ... head_4, are picked and placed like containers).

* needles: ``fit-needle SYRINGE --needle BOX`` twists a needle from a box at this station
  (B. Braun Sterican, layout.NEEDLE_TRAYS) onto the Luer tip of the held syringe; ``remove-needle SYRINGE`` turns it off in the
  station's sharps container (Medibox twist-off inlet).  The syringe keeps the needle (info['needle']; its mass is on the balance):
  a septum (an instrument slot with port 'septum': the Metrohm 899 cell, the CPC 250 needle port) takes a syringe only with a
  needle, a female Luer fitting (port 'luer') only without one.  A container whose catalog closure has a septum (e.g. a Sure/Seal
  bottle) is drawn from / injected into with a needled syringe while its cap stays on; a crimped cap does not come off by hand.

Safety rules are recorded as events (the checker reads them), not refused, except where the physics refuses (a capped bottle
does not pour).
"""
import os as _os

from . import layout as L
from . import lle as LLE
from . import particles as P
from . import workup as WU
from .world import SEALED_CLOSED, WorldError
from .. import reply_style as _RS



def closure_note(c, said=''):
    """The closure of container c as it stands, in the words of the recap / uncap replies: 'X is capped' / 'X is open'; '' for a
    vessel without a closure (a beaker, a watch glass) and when ``said`` (the text the reply already carries) states it already.
    Env fix 12-03: every `robot place` reply ends with it, wherever the container is set down (pad, rack, shelf, balance
    pan, instrument slot), and so does `robot pick`.  A statement of state and nothing else: no rule, nothing refused, no event,
    no lab time - what `robot look CONTAINER` shows as ``cap``."""
    if not c.closure:
        return ''
    note = '%s is %s' % (c.id, 'capped' if c.cap == 'on' else 'open')
    return '' if note in said else note


MIX_AFTER_ADDING_S = 30.0     # a pour or a pipetted jet mixes the receiver for about this long (then it settles unless stirred)
POUR_REL_SD = 0.02            # Matterix bench pours: 89.3 of 90 mL (one run), splashes up to 5 % in task b; 2 % as the typical spread
PIPETTE_REL_SD = 0.005        # air-displacement pipette, 1-10 mL, ISO 8655 systematic error limit order of magnitude
PIPETTE_RANGE_M3 = (1e-7, 1e-5)
# CHEMLAB_SYRINGE_STROKE, 0 = before: ``pipette --to SYRINGE`` is the syringe drawing the liquid up
# itself through its Luer tip / needle (a syringe is not filled by pouring) - no pipette takes part.  A syringe is filled in one
# pull of its plunger, up to its graduated capacity: for a syringe larger than the pipette's 10 mL (B-D 20 / 60 mL) the draw's upper limit
# is the syringe's own nominal capacity.  Syringes of 10 mL and less, and every other target, keep the 0.1-10 mL range as before.
SYRINGE_STROKE = _os.environ.get('CHEMLAB_SYRINGE_STROKE', '1') == '1'
HOOD_CLASSES = ('acid', 'base', 'toxic')     # storage classes that must only be open in the fume hood
SUSPENDED_SHARE = 0.9         # assumption: of a swirled slurry poured out, the share of the crystals that goes with the liquid
DECANT_FINES_SHARE = 0.02     # assumption: pouring off all the liquid of a settled solid carries ~2 % of the solid (its fines and what
                              # the last of the liquid lifts from the bed); careful decanting leaves the bulk but never all of it.  No
                              # measured value for hand decanting of lab crystals was found; set well below the swirled-slurry 0.9
MEMBRANE_FAMILY = 'membrane_filter'   # a box of membrane filters, laid on the paper with fit-paper --box
SPATULA_MASS_REL_SD = 0.2     # assumption: a spatula portion taken by eye ("about 5 mg") is within ~20 % of what was meant
REFLUX_TUBE_FAMILY = 'reflux_tube'   # Radleys RR99918/1, scripts/labware/reflux_ware.py
PARTS_FAMILIES = ('reflux_tube', 'mya4_reflux_insert',   # glass and instrument parts the robot moves; they hold no matter
                  'electrode')                           # plated metal is booked by the bridges, never by the robot
SEP_FUNNEL_FAMILY = 'separatory_funnel'   # scripts/labware/separatory_funnels.py
VENT_RULE_PA = 5000.0         # assumption: an overpressure above ~5 kPa (5 % of an atmosphere: ethyl acetate's vapour pressure is
                              # ~10 kPa at 22 C, toluene's ~3 kPa) in a stoppered separatory funnel must be vented after each shake
                              # (Nichols, Organic Chemistry Lab Techniques, LibreTexts 4.6, single extraction steps 8-9: "Pressure may
                              # build up inside the separatory funnel when solutions are mixed", "periodically stopping to vent")
FIRST_SHAKE_MAX_S = 10.0      # assumption: the first shake of a fresh fill is a few inversions (~10 s) before the first vent (same source:
                              # invert, vent, then shake with venting); longer, the pressure builds up unvented (safety event)
VENT_S = 5.0                  # assumption: invert and open the stopcock for a moment
DRAIN_S_PER_ML = 0.25         # assumption: ~4 mL/s through a 2-4 mm PTFE stopcock bore, controlled by eye near the interface


def S_density(sid):
    from . import substances as S
    return S.density(sid) or 1000.0


def _mass(text):
    from ..compile.units import parse
    t = str(text).strip()
    if t and t[-1].isdigit():
        raise WorldError('UNIT_REQUIRED', 'mass %r has no unit.' % text, 'write it with a unit, e.g. 5mg or 0.2g.')
    try:
        return float(parse(t, 'mass'))
    except Exception as exc:                                                # noqa: BLE001 - the parser's own usage error
        raise WorldError('BAD_MASS', 'mass %r: %s' % (text, getattr(exc, 'message', exc)), 'e.g. 5mg, 0.2g.')


def _volume(text, what='volume'):
    from ..compile.units import parse
    t = str(text).strip()
    if t and t[-1].isdigit():
        raise WorldError('UNIT_REQUIRED', '%s %r has no unit.' % (what, text), 'write it with a unit, e.g. 40mL or 500uL.')
    try:
        return float(parse(t, 'volume'))
    except Exception as exc:                                                # noqa: BLE001 - the parser's own usage error
        raise WorldError('BAD_VOLUME', '%s %r: %s' % (what, text, getattr(exc, 'message', exc)), 'e.g. 40mL, 2.5mL, 500uL.')



@__import__('functools').lru_cache(maxsize=None)
def _manifest_mass(rel, component):
    """Mass (kg) of one component in a labware geometry manifest (Chemistry-Sim path), or None."""
    import json
    from ..hosts import CHEMSIM_ROOT
    try:
        m = json.loads((CHEMSIM_ROOT / rel).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    for comp in m.get('components') or []:
        if (comp.get('id') or comp.get('component_id')) == component and comp.get('mass_kg') is not None:
            return float(comp['mass_kg'])
    return None


def _extra(text):
    """Round 5: what an instrument's bridge says when something is filled into it (on_fill)."""
    return ('; ' + text) if isinstance(text, str) and text else ''

class Robot:
    def __init__(self, world, spec):
        self.world = world
        self.station = spec.get('station', 'bench')
        self.holding = None
        self.actions = []              # (t, verb, args, outcome) for the evaluator
        self.physical_log = []         #: every call of the world's physical executor (world/executor.py)
        self.physical_sim_s = 0.0      # the executor's simulated seconds (the lab clock keeps layout.DURATION_S)
        _T = getattr(world, 'lab_stations', None)   # L6 (world/lab_stations.py): the room's stations, with a lab inventory only
        if _T is not None:
            self.spot = _T.zone_pads.get(self.station)   # the room station it stands at (the zone's default work surfaces)
            self.walks, self.travel_m, self._walk_plan = [], 0.0, None

    # ================================================================ helpers
    def state(self):
        if getattr(self, 'spot', None) is not None:    # L6 room stations (world/lab_stations.py)
            return {'station': self.station, 'holding': self.holding, 'standing_at': self.spot}
        return {'station': self.station, 'holding': self.holding}

    def _physical(self, verb, args, kwargs, plan, seconds):
        """(world/executor.py): called only when the world has a physical executor, after the verb's own
        checks and before its effect.  The executor runs the verb; on a physical failure what happened is applied, the attempt's
        lab time passes and WorldError is raised (exit 3)."""
        from . import executor as EX
        return EX.run(self.world, self, verb, args, kwargs, plan, seconds)

    def _spend(self, seconds, verb, detail):
        if getattr(self, '_walk_plan', None):           # L6 room stations: the verb's checks passed - walk to where it works first
            from . import lab_stations as LS
            plan, self._walk_plan = self._walk_plan, None
            for sid in plan:
                LS.walk(self, sid, verb)
        self.world.backend.advance(seconds)
        self.actions.append({'t': self.world.backend.now(), 'verb': verb, 'detail': detail, 'took_s': seconds})

    def _here(self, c, doing):
        st = self.world.station_of(c.location)
        if st != self.station:
            raise WorldError('NOT_AT_STATION', '%s is at the %s; the robot is at the %s.' % (c.id, st, self.station),
                             '`chemlab robot goto %s` first.' % st)
        if getattr(self.world, 'lab_stations', None) is not None:   # L6 doors: a container behind a shut storage door
            from . import part_moves_world as _PMW
            _PMW.check_door(self.world, c.location, doing, what=c.id)
        from . import strict
        strict.check_hand(self.world, c.location, doing)             # a closed draft shield, a shut sash (world/strict.py)

    def _all_unmet(self, verb, checks, containers):
        """Compact replies (CHEMLAB_REPLY_STYLE=compact, chemlab/reply_style.py): run the verb's own checks in their order (none
        changes anything) and, when one fails, refuse once with every failing one and where each container is - the first
        failing check's code, as without the compact replies.  Nothing fails: return (the verb goes on as before)."""
        errs = []
        for f in checks:
            try:
                f()
            except WorldError as e:
                errs.append(e)
        if not errs:
            return
        first = errs[0]
        station_errs = [e for e in errs if e.code == 'NOT_AT_STATION']
        if len(errs) == 1 and not station_errs:
            raise first
        msgs, fixes = [], []
        station_msg, station_fix = None, None
        if station_errs:
            at = {c.id: self.world.station_of(c.location) for c in containers}
            where = '; '.join('%s is at the %s%s' % (c.id, at[c.id], ' (in the gripper)' if c.location.get('robot') else '')
                              for c in containers)
            off = sorted({st for cid, st in at.items() if st != self.station})
            station_msg = '%s needs %s at the robot\'s station; the robot is at the %s: %s' % (
                verb, ' and '.join(c.id for c in containers), self.station, where)
            loose = [c for c in containers if not c.location.get('robot')]
            if len(off) == 1 and all(at[c.id] == off[0] for c in loose):
                station_fix = '`chemlab robot goto %s` first' % off[0]
            elif len(off) >= 1 and len({at[c.id] for c in loose}) > 1:
                station_msg += '; they are at different stations (%s)' % ', '.join(sorted({at[c.id] for c in loose}))
        for e in errs:
            if e.code == 'NOT_AT_STATION':
                if station_msg is not None:
                    msgs.append(station_msg)
                    if station_fix:
                        fixes.append(station_fix)
                    station_msg = None
                continue
            msgs.append(e.message.rstrip('.'))
            if e.fix:
                fixes.append(e.fix.rstrip('.'))
        raise WorldError(first.code, '; '.join(msgs) + '.', ('; '.join(fixes) + '.') if fixes else None, changed=first.changed)

    def _held(self):
        if self.holding is None:
            raise WorldError('NOTHING_HELD', 'the gripper is empty.', 'pick a container first: `chemlab robot pick CONTAINER`.')
        return self.world.container(self.holding)

    def _open(self, c, through=None):
        """c must be open for the verb - or closed with a septum that ``through``, a syringe with a
        needle on, pierces: the needle goes through the closed cap.  Assumptions: the septum reseals after the needle; the headspace
        volume drawn out is not tracked (in practice an inert-gas needle replaces it)."""
        if c.closure and c.cap == 'on':
            if c.info.get('septum') and through is not None and through.family == 'syringe' and through.info.get('needle'):
                return
            if c.info.get('septum') and c.info.get('crimped'):
                raise WorldError('SEPTUM_CLOSED', '%s is closed with a septum under a crimped cap: only a needle goes through it.' % c.id)
            raise WorldError('CAPPED', '%s is capped.' % c.id, '`chemlab robot uncap %s` (it must stand, not be held).' % c.id)

    def _tube_on(self, c):
        """The reflux tube fitted on container c, or None."""
        for o in self.world.containers.values():
            if o.location.get('on') == c.id and o.family == REFLUX_TUBE_FAMILY:
                return o
        return None

    def _vessel(self, c, verb):
        """A reflux tube or a Mya 4 reflux insert is a part, not a vessel: nothing is poured, pipetted or scraped into or out of it."""
        if c.family in PARTS_FAMILIES:
            under = self.world.containers.get(c.location.get('on') or '')
            raise WorldError('NOT_A_VESSEL', '%s is a %s, not a vessel: it cannot be used to %s.' % (c.id, c.info.get('name'), verb),
                             ('the flask it sits on is %s.' % under.id) if under is not None else 'use a flask, beaker or vial.')

    def _neck_free(self, c, verb):
        t = self._tube_on(c)
        if t is not None:
            raise WorldError('REFLUX_TUBE_FITTED', '%s carries reflux tube %s in its neck: the robot cannot %s through it.' % (c.id, t.id, verb),
                             'unscrew the tube first (`chemlab robot pick %s` with the flask outside the Mya 4, manual p.61).' % t.id)

    def _fit_reflux_tube(self, tube, flask):
        """place TUBE at FLASK:top - Radleys RR99918/1 onto a standard B24/29 round-bottom flask (Mya 4 manual p.58-61)."""
        st = self.world.station_of(flask.location)
        if st != self.station:
            raise WorldError('NOT_AT_STATION', '%s is at the %s; the robot is at the %s.' % (flask.id, st, self.station),
                             '`chemlab robot goto %s` first.' % st)
        joint = str(((flask.info.get('labware') or {}).get('joint')) or '')
        want = str(self.world.type_info(tube.type_id).get('fits_flask_joint') or 'NS 24/29')
        if flask.family != 'round_bottom_flask' or want.split()[-1] not in joint:
            raise WorldError('DOES_NOT_FIT', '%s fits standard %s round-bottom flasks only (Mya 4 manual p.58); %s is a %s.' % (
                tube.id, want, flask.id, flask.info.get('name')), 'fit it on a Radleys Carousel 6 Plus flask (rbf_50ml_*, rbf_100ml_*).')
        if flask.location.get('instrument'):
            raise WorldError('NO_ACCESS', 'the neck of %s is not free where it stands (%s): the reflux tube goes on before the flask goes '
                             'into the instrument (Mya 4 manual p.59-61, then p.69).' % (flask.id, flask.where()),
                             'take the flask out to a cork ring, fit the tube, then set it back.')
        other = self.world.occupant({'on': flask.id})
        if other is not None:
            raise WorldError('OCCUPIED', '%s already carries %s.' % (flask.id, other.id))
        if self.world.executor is not None:
            self._physical('place', ['%s:top' % flask.id], {}, {
                'container': tube.id, 'type_id': tube.type_id, 'family': tube.family, 'to': {'on': flask.id}, 'to_text': '%s:top' % flask.id,
                'fit': 'reflux_tube', 'flask': flask.id, 'flask_at': dict(flask.location)}, L.DURATION_S['place'] + L.DURATION_S['recap'])
        self._spend(L.DURATION_S['place'] + L.DURATION_S['recap'], 'place', {'container': tube.id, 'at': '%s:top' % flask.id,
                                                                             'fitted': 'reflux tube'})
        tube.location = {'on': flask.id}
        self.holding = None
        if 'posture' in tube.info or 'rest' in tube.info:     # fitted upright
            tube.info.pop('posture', None)
            tube.info.pop('rest', None)
        return 'placed %s at %s:top (reflux tube fitted: cone in the neck, connecting cap screwed down)' % (tube.id, flask.id)

    def _reach(self, c, verb):
        """A container standing in an instrument is reached only when the instrument lets the robot in (Bridge.check_reach)."""
        loc = c.location
        if loc.get('instrument'):
            self.world.bridges[loc['instrument']].check_reach(c, loc.get('slot'), verb)
        if c.info.get('rest'):                  # one lying loose inside an instrument chamber (world/executor.loose)
            self._loose_inside(c, verb)

    def _loose_inside(self, c, verb):
        """12-13 (physical executor only): a container resting loose inside an instrument (info['rest']['inside_instrument']) is
        reached as one in its slots is: the bridge's door / remove check (pick) and its reach check."""
        from . import executor as EX
        rest = c.info.get('rest') or {}
        b = self.world.bridges.get(rest.get('inside_instrument') or '')
        if b is None or not EX.is_loose(self.world, c):
            return
        slot = rest.get('slot') if rest.get('slot') in b.slots else next(iter(b.slots), None)
        checks = ([lambda: b.check_remove(c, slot)] if verb == 'pick' else []) + [lambda: b.check_reach(c, slot, verb)]
        for f in checks:
            try:
                f()
            except WorldError:
                raise
            except Exception:                   # noqa: BLE001 - a check written for containers in its slots only
                pass

    def _upright(self, c, verb):
        """a container lying on its side (info['posture'], set by the physical executor) is not poured into or out of,
        pipetted, scraped, opened, closed or swirled where it lies."""
        if c.info.get('posture') == 'lying' and not c.location.get('robot'):
            raise WorldError('NOT_UPRIGHT', '%s lies on its side at %s.' % (c.id, c.where()),
                             'look at what is where (`chemlab robot status`, `chemlab robot look ...`), then try again.')

    def _hood_rule(self, c, verb):
        # world.SEALED_CLOSED: a draw out of a container that stays closed opens nothing - a bottle
        # drawn through its septum with the cap on (_open: only a needled syringe gets there), or a syringe (sealed by its plunger)
        if SEALED_CLOSED and verb == 'pipette' and ((c.closure and c.cap == 'on') or c.family == 'syringe'):
            return
        if self.station == 'fume_hood' and self.world.in_hood(c.location):   # in the hood only while it protects
                                                                             # (a fume_hood place outside the hood is not in it)
            ok, why = self.world.hood_protects()
            if ok:
                return
            rule, extra = 'open_corrosive_or_toxic_in_hood_not_protecting', {'cause': why}
        else:
            # where it stood, and that a place of the hood station is beside the hood (for the notice)
            rule, extra = 'open_corrosive_or_toxic_outside_hood', {'where_note': 'beside the fume hood, outside it'
                                                                   if self.station == 'fume_hood' else 'not at the fume hood'}
        from . import substances as S
        bad = sorted({sid for sid in c.masses if (S.table().get(sid) or {}).get('storage_class') in HOOD_CLASSES})
        tot = sum(c.masses.values())
        share = sum(c.masses[sid] for sid in bad) / tot if tot > 0 else 0.0
        if bad and share >= self.world.HOOD_FRACTION:
            self.world.event('safety', rule=rule, container=c.id, verb=verb, station=self.station, substances=bad, where=c.where(), **extra)

    def _take_liquid(self, src, volume_m3, first='upper'):
        """Liquid out of src: from a settled two-phase liquid the ``first`` layer first (world/lle.py), else all of it in proportion."""
        if LLE.state(src, self.world.backend.now()) == 'settled':
            return LLE.take_layer(src, volume_m3, first)
        return src.take_liquid(volume_m3)

    # ================================================================ verbs
    def goto(self, station):
        if getattr(self.world, 'lab_stations', None) is not None:     # L6 room stations (world/lab_stations.py)
            from . import lab_stations as LS
            return LS.goto(self, station)
        if station not in L.STATIONS:
            raise WorldError('UNKNOWN_STATION', 'no station %r.' % station, 'stations: %s.' % ', '.join(L.STATIONS))
        if self.holding:
            self._carry_rule(self.world.container(self.holding), {'station': station}, 'goto')
        t = L.travel_s(self.station, station)
        frm = self.station
        if self.world.executor is not None:
            self._physical('goto', [station], {}, {'from': frm, 'to': station, 'travel_s': t}, t)
        if t > 0:
            self._spend(t, 'goto', {'from': frm, 'to': station})
        self.station = station
        return 'at the %s (drove %.0f s from the %s)%s' % (station, t, frm, (', holding %s' % self.holding) if self.holding else '')

    def pick(self, cid):
        c = self.world.container(cid)
        if self.holding is not None:
            raise WorldError('GRIPPER_FULL', 'the gripper already holds %s.' % self.holding, 'place it first.')
        if c.location.get('robot'):
            raise WorldError('ALREADY_HELD', '%s is already in the gripper.' % cid)
        self._here(c, 'pick')
        if __import__('os').environ.get('CHEMLAB_PART_MOVES', '1') == '1':   # a shut freezer drawer
            from . import part_moves_world as _PMW
            _PMW.check_access(self.world, c.location, 'pick')
        if not c.info.get('graspable', True):
            raise WorldError('NOT_GRASPABLE', '%s cannot be grasped by the robot gripper (too wide or no grasp frame).' % cid)
        from . import robot_limits as _RL       # L6 robot (lab inventory on only): the Franka's net payload (robot_limits.py)
        _RL.check_payload(self.world, c)
        loc = dict(c.location)
        top = self.world.occupant({'on': cid}) if (c.family == 'filter_flask' or c.info.get('holds')) else None   # (a holder too)
        if top is not None and c.info.get('carried_with_load'):   # a holder made to be carried with what lies in it (the
            top = None                                            # HX204 sample pan handler); the load stays {'on': holder}
        if top is not None:
            raise WorldError('SOMETHING_ON_TOP', '%s carries %s.' % (cid, top.id), 'take %s off first.' % top.id)
        unscrew = 0.0
        if loc.get('on'):
            under = self.world.containers.get(loc['on'])
            if loc.get('position') and not (under is not None and loc['position'] in (under.info.get('hold_positions') or ())):
                self.world.check_lid_position(c, loc, 'pick')
            if under is not None and self.world.line_pressure(under) < 0.9 * WU.P_ATM:
                raise WorldError('VACUUM_HOLDS', '%s is held onto %s by the vacuum.' % (cid, under.id),
                                 'stop the pump and vent the line first (the vacuum source of %s).' % under.where())
            if c.family == REFLUX_TUBE_FAMILY and under is not None:
                if under.location.get('instrument'):
                    raise WorldError('NO_ACCESS', 'reflux tube %s is screwed onto %s, which stands in %s: its connecting cap is out of '
                                     'reach under the head.' % (cid, under.id, under.where()),
                                     'take the flask out with its tube first, then unscrew the tube (Mya 4 manual p.61).')
                unscrew = L.DURATION_S['uncap']                # unscrew the connecting cap onto the loosening ring (p.61)
        if loc.get('instrument'):
            self.world.bridges[loc['instrument']].check_remove(c, loc.get('slot'))
        if c.info.get('rest'):
            self._loose_inside(c, 'pick')
        if self.world.executor is not None:
            self._physical('pick', [cid], {}, {'container': cid, 'type_id': c.type_id, 'family': c.family, 'from': dict(loc),
                                               'from_text': c.where(), 'on': loc.get('on'), 'unscrew': unscrew > 0},
                           L.DURATION_S['pick'] + unscrew)
        self._spend(L.DURATION_S['pick'] + unscrew, 'pick', {'container': cid, 'from': c.where()})
        if loc.get('instrument'):
            self.world.bridges[loc['instrument']].on_remove(c, loc.get('slot'))
            if c.stirred:                       # taken off a running stirrer: the solid is still suspended (l4wu)
                c.info['mixed_until'] = max(c.info.get('mixed_until', -1.0), self.world.backend.now() + MIX_AFTER_ADDING_S)
        c.location = {'robot': 'gripper', 'from': loc}
        self.holding = cid
        _RL.record(self.world, self, 'pick', c, loc)
        cap = closure_note(c)                   # env fix 12-03: the closure as it stands (a fact)
        return 'holding %s (from %s)%s' % (cid, self._where_text(loc), ('; ' + cap) if cap else '')

    def place(self, where):
        c = self._held()
        head, _, rest = str(where).partition(':')
        if c.family == REFLUX_TUBE_FAMILY and head in self.world.containers and rest in ('', 'top'):
            return self._fit_reflux_tube(c, self.world.containers[head])
        loc = self.world.parse_location(where)
        if str(loc.get('place') or '').startswith(('floor_', 'loose_')):     # made by the physical executor (world/executor.py)
            from . import executor as EX
            if EX.generated_place(self.world, loc['place']):
                raise WorldError('UNKNOWN_LOCATION', 'no place %r to set things down at: it is where things lie that fell or came to rest '
                                 'at no named place.' % loc['place'], 'set it down at a named place (`chemlab robot look STATION`).')
        if loc.get('on') and loc['on'] in self.world.containers:     # set on an item that stands in an instrument - its
            _u = self.world.containers[loc['on']]                    # bridge says where that is (Bridge.seat_on_item, optional)
            _f = getattr(self.world.bridges.get(_u.location.get('instrument')), 'seat_on_item', None) if _u.location.get('instrument') else None
            if _f is not None:
                loc = _f(c, _u, loc)
        st = self.world.station_of(loc)
        if st != self.station:
            raise WorldError('NOT_AT_STATION', '%s is at the %s; the robot is at the %s.' % (where, st, self.station),
                             '`chemlab robot goto %s` first.' % st)
        other = self.world.occupant(loc)
        if other is not None:
            raise WorldError('OCCUPIED', '%s is taken by %s.' % (self._where_text(loc), other.id), 'choose a free position.')
        if __import__('os').environ.get('CHEMLAB_PART_MOVES', '1') == '1':   # a shut freezer drawer
            from . import part_moves_world as _PMW
            _PMW.check_access(self.world, loc, 'place')
        elif getattr(self.world, 'lab_stations', None) is not None:          # L6 doors: a shut storage door
            from . import part_moves_world as _PMW
            _PMW.check_door(self.world, loc, 'place')
        from . import strict
        strict.check_hand(self.world, loc, 'place')
        self._support_rules(c, loc)
        self._carry_rule(c, loc, 'place')
        if loc.get('instrument'):
            self.world.bridges[loc['instrument']].check_place(c, loc['slot'])
            self._port_rule(c, loc)
        if self.world.executor is not None:
            self._physical('place', [where], {}, {'container': c.id, 'type_id': c.type_id, 'family': c.family, 'to': dict(loc),
                                                  'to_text': self._where_text(loc), 'from': c.location.get('from')}, L.DURATION_S['place'])
        self._spend(L.DURATION_S['place'], 'place', {'container': c.id, 'at': self._where_text(loc)})
        if loc.get('place') and st == 'storage' and loc['place'] != 'storage_pad' and not (c.closure and c.cap == 'on') \
                and c.liquid_volume_phase_m3() > 0 and not self._freezing_aqueous(c, loc['place']):
            self.world.event('safety', rule='open_container_stored', container=c.id, place=loc['place'])
        c.location = loc
        self.holding = None
        if 'posture' in c.info or 'rest' in c.info:     # set down upright at a named place by the robot's own place
            c.info.pop('posture', None)
            c.info.pop('rest', None)
        if getattr(self.world, 'lab_stations', None) is not None:          # L6 robot: carried mass + reach, report only
            from . import robot_limits as _RL
            _RL.record(self.world, self, 'place', c, loc)
        note = ''
        if loc.get('instrument'):
            note = self.world.bridges[loc['instrument']].on_place(c, loc['slot']) or ''
        cap = closure_note(c, note)             # env fix 12-03: the closure as it stands where it was set down (a fact), last
        return 'placed %s at %s%s%s' % (c.id, self._where_text(loc), ('; ' + note) if note else '', ('; ' + cap) if cap else '')

    def _carry_rule(self, c, to, verb):
        """Round 5: an enclosure (the glovebox) keeps its inside apart from the lab: a container
        goes between inside and outside only through the antechamber.  The bridges of the place it comes from and of the place it
        goes to decide (Bridge.check_carry(c, frm, to, verb); ``to`` is a location dict, or {'station': id} for goto).  Bridges
        without check_carry are not asked."""
        frm = c.location.get('from') if c.location.get('robot') else c.location
        for loc in (frm or {}, to or {}):
            br = self.world.bridges.get(loc.get('instrument')) if loc.get('instrument') else None
            f = getattr(br, 'check_carry', None)
            if f is not None:
                f(c, frm or {}, to or {}, verb)

    @staticmethod
    def _freezing_aqueous(c, place):
        """An open dish of an aqueous sample set into the freezer to freeze (freeze-drying preparation) is normal practice, not an
        open container stored: freezer places, liquid at least 95 % water by mass."""
        if not place.startswith('freezer'):
            return False
        liquid = c.phases()[0]
        tot = sum(liquid.values())
        return tot > 0 and liquid.get('water', 0.0) >= 0.95 * tot

    def _support_rules(self, c, loc):
        """What the labware itself stands on: a funnel on a suction flask, round-bottom flasks in a ring, small vessels in the
        ice bath."""
        if loc.get('on'):
            _u = self.world.containers.get(loc['on'])
            if loc.get('position') and _u is not None and loc['position'] in (_u.info.get('hold_positions') or ()):
                # a named position of a holder item (the PA 800 sample tray): the families it holds, and its own rule
                if c.family not in (_u.info.get('holds') or ()) or (_u.info.get('holds_types') and c.type_id not in _u.info['holds_types']):
                    raise WorldError('DOES_NOT_FIT', '%s:%s takes %s, not %s.' % (_u.id, loc['position'], _u.info.get('holds_text') or
                                     ' / '.join(_u.info.get('holds') or ()), c.info.get('name') or c.id))
                _f = _u.info.get('check_hold')
                if _f is not None:
                    _f(c, loc)
                return
            if loc.get('position'):             # a position of a container's lid (world-text-3: the ElectraSyn vial's W / C)
                self.world.check_lid_position(c, loc, 'place')
                return
            holds = (self.world.containers[loc['on']].info.get('holds') or ()) if loc['on'] in self.world.containers else ()
            if holds:                           # a stand-in holder seats only the families it names
                if c.family not in holds:
                    raise WorldError('DOES_NOT_FIT', '%s holds only %s (%s is a %s).' % (loc['on'], ' / '.join(holds), c.id, c.family))
                return
            if c.family != 'buchner_funnel':
                raise WorldError('DOES_NOT_FIT', 'only a Büchner funnel goes on a suction flask (%s is a %s).' % (c.id, c.info.get('name')))
            return
        if loc.get('instrument'):
            b = self.world.bridges[loc['instrument']]
            if c.family == 'round_bottom_flask' and loc.get('slot') not in b.RBF_SLOTS:
                raise WorldError('NO_STABLE_SUPPORT', 'a round-bottom flask has nothing to stand in at %s:%s.' % (loc['instrument'], loc.get('slot')),
                                 ('slots for it here: %s.' % ', '.join(b.RBF_SLOTS)) if b.RBF_SLOTS else
                                 'use an instrument made for flasks (radleys_mya4 zone_3 / zone_4), or move the contents.')
            return
        place = loc.get('place')
        p = self.world.places.get(place) or {}
        if p.get('clamp'):                  # layout.CLAMPS: the V-jaws hold any container up to 140 mm across, a flask too
            od = c.info.get('od_m')
            if od and od > L.CLAMP_MAX_OD_M + 1e-9:
                raise WorldError('DOES_NOT_FIT', '%s is %.0f mm across: the clamp\'s jaws open to %.0f mm.' % (c.id, od * 1e3, L.CLAMP_MAX_OD_M * 1e3))
            return
        if p.get('syringe_stand') and loc.get('position') == 'base' and c.family == 'round_bottom_flask':
            # layout.STAND_CORK_RING (labware 11-01): the witeg 80 mm cork ring on the stand's base seats a 50-250 mL flask
            lo, hi = (self.world.catalog().get(L.STAND_CORK_RING) or {}).get('holds_rbf_m3') or (5e-05, 0.00025)
            cap = c.capacity_m3 or 0.0
            if not (lo * 0.999 <= cap <= hi * 1.001):
                raise WorldError('DOES_NOT_FIT', 'the cork ring on the stand\'s base seats round-bottom flasks of %g-%g mL; %s holds %g mL.' % (
                    lo * 1e6, hi * 1e6, c.id, round(cap * 1e6)))
            return
        if p.get('bath'):
            bad = self.world.baths[p['bath']].check_place(c, loc.get('position'))
            if bad:
                raise WorldError(*bad)
            return
        if c.family == 'round_bottom_flask' and place and not loc.get('instrument'):
            if place == 'glassware_cabinet' or loc.get('position') in (p.get('cork_rings') or ()):
                return
            rings = ['%s:%s' % (q, r) for q, e in self.world.places.items() for r in (e.get('cork_rings') or ())
                     if e.get('station') == self.station]
            raise WorldError('NO_STABLE_SUPPORT', 'a round-bottom flask does not stand on a flat %s position: it would roll over.' % place,
                             'set it in a cork ring (%s), the ice bath or an instrument made for it.' % (', '.join(rings) or
                                                                                                     'the bench and hood pads have R1, R2'))

    def uncap(self, cid):
        c = self.world.container(cid)
        self._here(c, 'uncap')
        if c.location.get('robot'):
            raise WorldError('HELD', '%s is in the gripper; uncapping needs it standing.' % cid, 'place it first.')
        if self.holding is not None:
            raise WorldError('GRIPPER_FULL', 'the gripper holds %s; uncapping needs it empty.' % self.holding, 'place it first.')
        if not c.closure:
            raise WorldError('NO_CAP', '%s has no cap (open vessel).' % cid)
        if c.cap == 'off':
            raise WorldError('ALREADY_OPEN', '%s is already open.' % cid)
        if c.info.get('crimped'):
            raise WorldError('CRIMPED', 'the cap of %s is crimped on: it does not come off by hand.' % cid)
        self._upright(c, 'uncap')
        if c.location.get('instrument'):
            self.world.bridges[c.location['instrument']].check_uncap(c, c.location.get('slot'))
        self._reach(c, 'uncap')
        if self.world.executor is not None:
            self._physical('uncap', [cid], {}, {'container': cid, 'at': dict(c.location), 'at_text': c.where(), 'closure': c.closure},
                           L.DURATION_S['uncap'])
        self._spend(L.DURATION_S['uncap'], 'uncap', {'container': cid})
        c.cap = 'off'
        self._hood_rule(c, 'uncap')
        return '%s is open; its cap lies next to it' % cid

    def recap(self, cid):
        c = self.world.container(cid)
        self._here(c, 'recap')
        if c.location.get('robot'):
            raise WorldError('HELD', '%s is in the gripper; recapping needs it standing.' % cid, 'place it first.')
        if self.holding is not None:
            raise WorldError('GRIPPER_FULL', 'the gripper holds %s; recapping needs it empty.' % self.holding, 'place it first.')
        if not c.closure:
            raise WorldError('NO_CAP', '%s has no cap (open vessel).' % cid)
        if c.cap == 'on':
            raise WorldError('ALREADY_CLOSED', '%s is already capped.' % cid)
        self._upright(c, 'recap')
        self._reach(c, 'recap')
        if self.world.executor is not None:
            self._physical('recap', [cid], {}, {'container': cid, 'at': dict(c.location), 'at_text': c.where(), 'closure': c.closure},
                           L.DURATION_S['recap'])
        self._spend(L.DURATION_S['recap'], 'recap', {'container': cid})
        c.cap = 'on'
        c.info.pop('lle_vapour', None)              # fresh air under the stopper
        return '%s is capped' % cid

    def _receive(self, src, dst, parcel, verb, T_parcel=None, classes=None):
        """Put parcel (at T_parcel: its temperature when it was taken, default the source's now) into dst (temperatures mix);
        what overflows its brim spills (event).  ``classes``: the size classes of its tracked solids (particles.py), booked into
        dst.  Returns the spilled {sid: kg}."""
        dst.temperature_K = WU.mix_temperature(dst, parcel, src.temperature_K if T_parcel is None else T_parcel)
        if classes:
            P.sync(dst)
        dst.put(parcel)
        P.credit(dst, classes)
        # a solute made up dissolved (an inventory solution's solute) stays dissolved in
        # the liquid that carries it (world._dry_floor still drops it once the liquid cannot hold it)
        moved = [sid for sid in parcel if sid in (src.info.get('dissolved') or ())]
        if moved:
            dst.info['dissolved'] = set(dst.info.get('dissolved') or ()) | set(moved)
        dst.info['mixed_until'] = max(dst.info.get('mixed_until', -1.0), self.world.backend.now() + MIX_AFTER_ADDING_S)
        brim = dst.info.get('brim_capacity_m3') or (dst.capacity_m3 * 1.15 if dst.capacity_m3 else None)
        spilled = {}
        if brim and dst.fill_m3() > brim:
            over = dst.fill_m3() - brim
            spilled = dst.take_liquid(over)
            self.world.event('spill', container=dst.id, verb=verb, from_container=src.id, spilled_kg=spilled)
        return spilled

    def pour(self, to, volume=None, all_=False, mass=None):
        src = self._held()
        dst = self.world.container(to)
        if dst.id == src.id:
            raise WorldError('SAME_CONTAINER', 'cannot pour %s into itself.' % to)
        if _RS.compact():
            self._all_unmet('pour', [lambda: self._here(dst, 'pour'), lambda: self._vessel(src, 'pour'), lambda: self._vessel(dst, 'pour'),
                                     lambda: self._neck_free(src, 'pour out'), lambda: self._open(src), lambda: self._open(dst)],
                            [src, dst])
        self._here(dst, 'pour')
        self._vessel(src, 'pour')
        self._vessel(dst, 'pour')
        self._neck_free(src, 'pour out')                # liquid may go in down a reflux tube, but a flask is not emptied through it
        self._open(src)
        self._open(dst)
        self._upright(dst, 'pour')
        if dst.location.get('instrument'):
            self.world.bridges[dst.location['instrument']].check_fill(dst, dst.location.get('slot'))
            self.world.bridges[dst.location['instrument']].check_fill_from(dst, dst.location.get('slot'), src)
        self._carry_rule(src, dst.location, 'pour')
        have = src.liquid_volume_phase_m3()
        if mass is not None or (all_ and src.phases()[1] and (have <= 0 or self._soaked(src))):
            return self._pour_solid(src, dst, mass, all_)
        if have <= 0:
            raise WorldError('NO_LIQUID', '%s has no liquid to pour.' % src.id)
        if all_:
            want = have
            asked = 'all'
        else:
            want = _volume(volume)
            asked = '%g mL' % round(want * 1e6, 3)
        delivered = want if all_ else max(0.0, want * (1.0 + self.world.rng.gauss(0.0, POUR_REL_SD)))
        ran_dry = delivered >= have
        if self.world.executor is not None:
            go_m3 = min(delivered, have)
            self._physical('pour', [], {'to': to, **({'all': True} if all_ else {'volume': volume})}, {
                'container': src.id, 'source': src.id, 'target': dst.id, 'target_at': dict(dst.location), 'target_text': dst.where(),
                'all': bool(all_), 'asked_m3': None if all_ else want, 'volume_m3': go_m3, 'source_liquid_m3': have,
                'kg': sum(src.phases()[0].values()) * min(1.0, go_m3 / have)},
                L.DURATION_S['pour_base'] + L.DURATION_S['pour_per_ml'] * go_m3 * 1e6)
        classes = {}
        if self.world.backend.now() < src.info.get('mixed_until', -1.0):        # stirred up: the slurry goes, crystals and all
            liquid, solid, _ = src.phases()
            f = min(1.0, delivered / have)
            P.sync(src, solid)
            parcel = WU.take_fraction(src, liquid, f)
            taken = WU.take_fraction(src, solid, f * SUSPENDED_SHARE)
            classes = P.debit(src, taken)
            for sid, kg in taken.items():
                parcel[sid] = parcel.get(sid, 0.0) + kg
        else:
            # free fine classes of a metal black stay suspended by their Stokes velocity (particles.py)
            free = P.carried_by_liquid(src, min(1.0, delivered / have), self.world.backend.now(), all_off=(all_ or ran_dry),
                                       decant_share=DECANT_FINES_SHARE)
            parcel = self._take_liquid(src, min(delivered, have), 'upper')    # settled layers: the upper one leaves first
            for sid, want in (free or {}).items():
                got = P.take_classes(src, sid, want)
                if got:
                    classes[sid] = got
                    parcel[sid] = parcel.get(sid, 0.0) + sum(got.values())
            extra_kg, cls = P.carry_dispersed(src, min(1.0, delivered / have), self.world.backend.now())   # a sol /
            for sid, kg in extra_kg.items():                                                                # suspension goes with its liquid
                parcel[sid] = parcel.get(sid, 0.0) + kg
            classes = P.merge(classes, cls)
            if all_ or ran_dry:                 # decanting to the last drop: the fines of the settled solid follow (l4wu)
                _, solid, _ = src.phases()
                rest = {sid: kg for sid, kg in solid.items() if free is None or not P.is_tracked(sid)}
                P.sync(src, solid)
                taken = WU.take_fraction(src, rest, DECANT_FINES_SHARE)
                classes = P.merge(classes, P.debit(src, taken))
                for sid, kg in taken.items():
                    parcel[sid] = parcel.get(sid, 0.0) + kg
        T_parcel = src.temperature_K            # the parcel's temperature as it leaves (the emptied vessel cools on its own meanwhile)
        self._spend(L.DURATION_S['pour_base'] + L.DURATION_S['pour_per_ml'] * min(delivered, have) * 1e6, 'pour',
                    {'from': src.id, 'to': dst.id, 'asked_m3': None if all_ else want, 'delivered_kg': parcel})
        spilled = self._receive(src, dst, parcel, 'pour', T_parcel, classes)
        self._hood_rule(src, 'pour')
        dst.agent_log.append('poured %s from %s' % (asked, src.id))
        dst.label = dst.label if dst.label and not dst.label.startswith('clean, empty') else 'mixture made in this lab'
        extra = None
        if dst.location.get('instrument'):
            extra = self.world.bridges[dst.location['instrument']].on_fill(dst, dst.location.get('slot'))
        msg = 'poured %s from %s into %s' % (asked, src.id, dst.id)
        if ran_dry and not all_:
            msg += '; %s ran dry before the asked volume' % src.id
        if spilled:
            msg += '; %s overflowed and some liquid spilled' % dst.id
        return msg + _extra(extra)

    @staticmethod
    def _soaked(src):
        """asset-2 11-07: all of the liquid is held in the pores of the solid (damp granules, a damp powder): ``pour --all`` tips out the
        solid with it, as _pour_solid does - there is no free liquid to decant."""
        liquid, solid, _ = src.phases()
        vs, vl = WU._volume(solid), WU._volume(liquid)
        return vl - min(vl, WU.CAKE_POROSITY / (1 - WU.CAKE_POROSITY) * vs) <= 1e-9

    def _pour_solid(self, src, dst, mass, all_):
        """bulk powder poured from the held container (instead of hundreds of spatula loads): ``mass`` a
        portion of about that much (by eye, as a spatula portion: SPATULA_MASS_REL_SD), ``all_`` everything that leaves the tipped container
        (what sticks to the walls stays: the same share as a spatula leaves, WU.scrape_recovery).  A slurry or wet cake does not pour."""
        liquid, solid, _ = src.phases()
        if not solid:
            raise WorldError('NO_SOLID', '%s holds no solid to pour.' % src.id)
        vs, vl = WU._volume(solid), WU._volume(liquid)
        held = min(vl, WU.CAKE_POROSITY / (1 - WU.CAKE_POROSITY) * vs)
        if vl - held > 1e-9:
            raise WorldError('LIQUID_ON_TOP', '%s holds liquid beyond what its solid soaks up: it pours as a slurry, not as a powder.' % src.id,
                             'pour with --volume / --all for the liquid, or filter it first.')
        r, kind = WU.scrape_recovery(self.world, src)
        f_liq = 1.0 if vl > 0 else 0.0
        tot = sum(solid.values()) + f_liq * sum(liquid.values())
        want = None
        if mass is not None:
            want = _mass(mass)
            r = min(r, max(0.0, want * (1.0 + self.world.rng.gauss(0.0, SPATULA_MASS_REL_SD))) / tot) if tot > 0 else 0.0
            kind += ' portion'
        bulk_m3 = r * (vs / (1.0 - WU.CAKE_POROSITY) if vs > 0 else 0.0)
        seconds = L.DURATION_S['pour_base'] + L.DURATION_S['pour_per_ml'] * bulk_m3 * 1e6
        if self.world.executor is not None:
            self._physical('pour', [], {'to': dst.id, **({'mass': mass} if mass is not None else {'all': True})}, {
                'container': src.id, 'source': src.id, 'target': dst.id, 'target_at': dict(dst.location), 'target_text': dst.where(),
                'all': mass is None, 'asked_m3': None, 'volume_m3': bulk_m3, 'source_liquid_m3': 0.0, 'solid': True,
                'mass_kg': want, 'fraction': r, 'kind': kind, 'kg': r * tot}, seconds)
        P.sync(src, solid)
        parcel = WU.take_fraction(src, solid, r)
        if mass is not None:
            P.portion(self.world, src, parcel)
        classes = P.debit(src, parcel)
        for sid, kg in WU.take_fraction(src, liquid, f_liq * r).items():
            parcel[sid] = parcel.get(sid, 0.0) + kg
        T_parcel = src.temperature_K
        self._spend(seconds, 'pour', {'from': src.id, 'to': dst.id, 'asked_m3': None, 'delivered_kg': parcel, 'kind': 'solid, ' + kind})
        spilled = self._receive(src, dst, parcel, 'pour', T_parcel, classes)
        self._hood_rule(src, 'pour')
        dst.agent_log.append(('poured about %s of the solid of %s in' % (mass, src.id)) if mass else ('poured the solid of %s in' % src.id))
        if dst.label.startswith('clean, empty'):
            dst.label = 'solid made in this lab'
        extra = None
        if dst.location.get('instrument'):
            extra = self.world.bridges[dst.location['instrument']].on_fill(dst, dst.location.get('slot'))
        msg = 'poured %s of the solid of %s into %s (some always stays behind)' % ('about %s' % mass if mass else 'all', src.id, dst.id)
        if spilled:
            msg += '; %s overflowed and some spilled' % dst.id
        return msg + _extra(extra)

    def swirl(self, cid, seconds='30s'):
        """Swirl a container by hand (held or standing at this station) to mix it: it counts as stirred while swirled."""
        c = self.world.container(cid)
        if not c.location.get('robot'):
            self._here(c, 'swirl')
            if self.holding is not None:
                raise WorldError('GRIPPER_FULL', 'the gripper holds %s; swirling %s needs it.' % (self.holding, cid), 'place it first.')
            self._upright(c, 'swirl')
        if c.location.get('instrument'):
            raise WorldError('IN_INSTRUMENT', '%s stands in %s; use its stirrer, or take it out first.' % (cid, c.location['instrument']))
        from ..compile.units import parse
        try:
            secs = float(parse(str(seconds), 'duration'))
        except Exception:                                                   # noqa: BLE001
            raise WorldError('BAD_TIME', 'swirl time %r is not a duration.' % seconds, 'e.g. 30s or 2min.')
        if not 1 <= secs <= 600:
            raise WorldError('BAD_TIME', 'swirl 1 s to 10 min.')
        shaken = c.family == SEP_FUNNEL_FAMILY and c.closure and c.cap == 'on' and c.liquid_volume_phase_m3() > 0
        if self.world.executor is not None:
            self._physical('swirl', [cid], {'time': seconds}, {'container': cid, 'held': bool(c.location.get('robot')),
                                                               'at': dict(c.location), 'seconds': secs, 'shaken': bool(shaken)}, secs)
        if shaken:                              # a stoppered separatory funnel is shaken - the vent rule
            self._vent_rule(c, secs)
        c.info['mixed_until'] = self.world.backend.now() + secs + MIX_AFTER_ADDING_S     # it takes as long again to settle
        self._spend(secs, 'swirl', {'container': cid, **({'shaken_stoppered': True} if shaken else {})})
        if shaken:                              # the vapour builds up once per stoppering; after a vent only new gas adds
            c.info['lle_vapour'] = 'shaken' if c.info.get('lle_vapour') in (None, 'shaken') else 'vented_shaken'
            return 'shook %s (stoppered) for %.0f s - vent it (`chemlab robot vent %s`)' % (cid, secs, cid)
        return 'swirled %s for %.0f s' % (cid, secs)

    def _vent_rule(self, c, secs):
        """Safety events of an unvented separatory funnel (constants above): a shake that starts with an unvented overpressure from
        the previous one, or a first shake longer than a few inversions while the shaken liquid would build up pressure."""
        was = c.info.get('lle_vapour')
        if was in ('shaken', 'vented_shaken'):
            p = LLE.overpressure_pa(c)
            if p >= VENT_RULE_PA:
                self.world.event('safety', rule='separatory_funnel_not_vented', container=c.id, overpressure_pa=round(p),
                                 detail='shaken again without venting the pressure of the previous shake')
            return
        if was != 'vented' and secs > FIRST_SHAKE_MAX_S:
            c.info['lle_vapour'] = 'shaken'                    # the pressure this shake builds
            p = LLE.overpressure_pa(c)
            c.info['lle_vapour'] = was
            if p >= VENT_RULE_PA:
                self.world.event('safety', rule='separatory_funnel_not_vented', container=c.id, overpressure_pa=round(p),
                                 detail='first shake of %.0f s without venting (over %.0f s)' % (secs, FIRST_SHAKE_MAX_S))   # the fact, no advice

    def vent(self, cid):
        """Vent a stoppered separatory funnel (inverted, stopcock opened for a moment): its gas and the vapour overpressure go."""
        c = self.world.container(cid)
        if not c.location.get('robot'):
            self._here(c, 'vent')
            if self.holding is not None:
                raise WorldError('GRIPPER_FULL', 'the gripper holds %s; venting %s needs it.' % (self.holding, cid), 'place it first.')
        if c.family != SEP_FUNNEL_FAMILY:
            raise WorldError('NOT_A_SEPARATORY_FUNNEL', '%s has no stopcock to vent through.' % cid,
                             'vent a stoppered separatory funnel; other vessels are opened with `chemlab robot uncap`.')
        p = LLE.overpressure_pa(c)
        if self.world.executor is not None:
            self._physical('vent', [cid], {}, {'container': cid, 'held': bool(c.location.get('robot')), 'at': dict(c.location),
                                               'overpressure_pa': round(p)}, VENT_S)
        _, _, gas = c.phases()
        for sid, kg in gas.items():
            c.add(sid, -kg)
            c.vented_kg[sid] = c.vented_kg.get(sid, 0.0) + kg
        if c.info.get('lle_vapour') in ('shaken', 'vented_shaken'):
            c.info['lle_vapour'] = 'vented'
        self._spend(VENT_S, 'vent', {'container': cid, 'overpressure_pa': round(p)})
        self._hood_rule(c, 'vent')
        return 'vented %s (%s)' % (cid, 'a hiss of gas' if p >= VENT_RULE_PA else 'little pressure')

    def drain(self, funnel_id, to, volume=None, phase=None):
        """Drain liquid from a separatory funnel standing at this station through its stopcock into an open container here: the
        lower layer first (from a settled liquid), ``phase='lower'`` stops at the interface, ``volume`` stops after about that much
        (by eye, POUR_REL_SD).  The stopper must be off (with it in, a vacuum stops the flow)."""
        f = self.world.container(funnel_id)
        dst = self.world.container(to)
        if f.family != SEP_FUNNEL_FAMILY:
            raise WorldError('NOT_A_SEPARATORY_FUNNEL', '%s has no stopcock to drain through.' % funnel_id, 'pour it instead.')
        if dst.id == f.id:
            raise WorldError('SAME_CONTAINER', 'cannot drain %s into itself.' % to)
        if self.holding is not None:
            raise WorldError('GRIPPER_FULL', 'the gripper holds %s; the stopcock needs the hand.' % self.holding, 'place it first.')
        for c in (f, dst):
            self._here(c, 'drain')
            if c.location.get('robot'):
                raise WorldError('HELD', '%s is in the gripper.' % c.id, 'set it down first (the funnel in its ring, the receiver under it).')
        self._vessel(dst, 'drain into')
        self._upright(f, 'drain')
        self._upright(dst, 'drain into')
        self._open(dst)
        if f.closure and f.cap == 'on':
            raise WorldError('STOPPERED', '%s is stoppered: with the stopper in, the liquid will not run (a vacuum forms above it).' % funnel_id,
                             'take the stopper out first (`chemlab robot uncap %s`).' % funnel_id)
        if dst.location.get('instrument'):
            self.world.bridges[dst.location['instrument']].check_fill(dst, dst.location.get('slot'))
            self.world.bridges[dst.location['instrument']].check_fill_from(dst, dst.location.get('slot'), f)
        self._carry_rule(f, dst.location, 'drain')
        have = f.liquid_volume_phase_m3()
        if have <= 0:
            raise WorldError('NO_LIQUID', '%s holds no liquid.' % funnel_id)
        if (volume is None) == (phase is None):
            raise WorldError('BAD_ARGUMENTS', 'drain needs --volume V or --phase lower.', 'e.g. chemlab robot drain %s --to beaker_100ml_1 --phase lower' % funnel_id)
        st = LLE.state(f, self.world.backend.now())
        if phase is not None:
            if phase != 'lower':
                raise WorldError('BAD_PHASE', 'only the lower phase runs out through the stopcock (%r).' % phase,
                                 'pour the upper phase out of the top (`chemlab robot pick %s` then pour).' % funnel_id)
            if st == 'single':
                raise WorldError('ONE_PHASE', '%s holds one liquid: there is no interface to stop at.' % funnel_id, 'drain --volume V.')
            if st != 'settled':
                raise WorldError('NOT_SETTLED', 'the liquid in %s is still %s: no interface to stop at yet.' % (funnel_id, st),
                                 'let it stand (look at it) until two layers show, then drain.')
            want = LLE.layers(f)['V_lower']
            asked = 'the lower phase'
        else:
            want = max(0.0, _volume(volume) * (1.0 + self.world.rng.gauss(0.0, POUR_REL_SD)))
            asked = '%g mL' % round(_volume(volume) * 1e6, 3)
        if self.world.executor is not None:
            go_m3 = min(want, have)
            self._physical('drain', [funnel_id], dict({'to': to}, **({'phase': phase} if phase is not None else {'volume': volume})), {
                'container': f.id, 'funnel': f.id, 'target': dst.id, 'target_at': dict(dst.location), 'phase': phase, 'asked': asked,
                'volume_m3': go_m3, 'kg': sum(f.phases()[0].values()) * min(1.0, go_m3 / have), 'state': st},
                L.DURATION_S['pour_base'] + DRAIN_S_PER_ML * go_m3 * 1e6)
        parcel = self._take_liquid(f, min(want, have), 'lower')
        T_parcel = f.temperature_K
        moved = sum(m / (S_density(s)) for s, m in parcel.items())
        self._spend(L.DURATION_S['pour_base'] + DRAIN_S_PER_ML * moved * 1e6, 'drain',
                    {'from': f.id, 'to': dst.id, 'asked': asked, 'state': st, 'delivered_kg': parcel})
        spilled = self._receive(f, dst, parcel, 'drain', T_parcel)
        self._hood_rule(f, 'drain')
        dst.agent_log.append('drained %s from %s' % (asked, f.id))
        if dst.label.startswith('clean, empty') or not dst.label:
            dst.label = 'liquid drained from %s' % f.id
        extra = None
        if dst.location.get('instrument'):
            extra = self.world.bridges[dst.location['instrument']].on_fill(dst, dst.location.get('slot'))
        msg = 'drained %s from %s into %s' % (asked, funnel_id, to)
        if st in ('dispersed', 'settling'):
            msg += ' (the liquid was still mixed)'
        if spilled:
            msg += '; %s overflowed and some liquid spilled' % to
        return msg + _extra(extra)

    def _port_rule(self, c, loc):
        """Round E2 (needles): what a syringe's Luer tip meets in an instrument slot (the bridge's slot entry 'port'): a septum is
        pierced only by a needle; a female Luer fitting takes the bare tip, not a needle hub."""
        if c.family != 'syringe':
            return
        b = self.world.bridges[loc['instrument']]
        spec = b.slots.get(loc['slot']) or b.slots.get(str(loc['slot']).split(':')[0]) or {}
        port, needle = spec.get('port'), c.info.get('needle')
        where = self._where_text(loc)
        if port == 'septum' and not needle:
            raise WorldError('NO_NEEDLE', '%s has no needle on its Luer tip: the bare tip does not go through the septum at %s.' % (c.id, where))
        if port == 'luer' and needle:
            raise WorldError('NEEDLE_ON', 'a %s needle is on the Luer tip of %s: the Luer fitting at %s takes the bare tip, not a needle '
                                          'hub.' % (needle.get('size') or 'hypodermic', c.id, where))

    @staticmethod
    def _needle_of(t):
        """The needle a box of type t gives: size, length, outer diameter and the mass on the syringe (the needle without its sheath:
        the labware manifest's body component; else the catalog mass)."""
        n = dict(t.get('needle') or {})
        mass = n.get('mass_kg')
        if mass is None and t.get('manifest'):
            mass = _manifest_mass(t['manifest'], 'body')
        if mass is None:
            mass = float(t.get('empty_mass_kg') or 0.0)
        od, length = n.get('od_m'), n.get('length_m')
        size = ('%.2f x %d mm' % (od * 1e3, round(length * 1e3))) if od and length else (t.get('model') or t.get('type_id'))
        return {'type': t.get('type_id'), 'size': size, 'od_m': od, 'length_m': length, 'mass_kg': float(mass),
                'name': t.get('name_en') or t.get('type_id')}

    def fit_needle(self, syringe_id, box_id=None):
        """Round E2: a needle out of a box at this station (sheath off) twisted onto the Luer tip of the held syringe."""
        c = self.world.container(syringe_id)
        if c.family != 'syringe':
            raise WorldError('NOT_A_SYRINGE', '%s is not a syringe.' % syringe_id)
        if self.holding != c.id:
            raise WorldError('NOT_HELD', '%s is not in the gripper: a needle goes onto the Luer tip of the syringe in the hand.' % syringe_id)
        if c.info.get('needle'):
            raise WorldError('NEEDLE_ON', 'a %s needle is already on %s.' % (c.info['needle'].get('size'), syringe_id))
        boxes = sorted((b for b in self.world.containers.values() if b.family == 'needle' and self.world.station_of(b.location) == self.station
                        and not b.location.get('robot')), key=lambda b: b.id)
        if box_id is not None:
            box = self.world.container(box_id)
            if box.family != 'needle':
                raise WorldError('NOT_A_NEEDLE_BOX', '%s is not a box of needles.' % box_id)
            self._here(box, 'fit-needle')
        elif len(boxes) == 1:
            box = boxes[0]
        elif not boxes:
            raise WorldError('NO_NEEDLES', 'no box of needles at the %s.' % self.station)
        else:
            raise WorldError('WHICH_NEEDLE', 'there are %d boxes of needles at the %s (%s): the command names one with --needle BOX.' % (
                len(boxes), self.station, ', '.join(b.id for b in boxes)))
        if (box.info.get('count') or 0) <= 0:
            raise WorldError('NO_NEEDLES', '%s is empty.' % box.id)
        n = self._needle_of(self.world.type_info(box.type_id))
        if self.world.executor is not None:
            self._physical('fit-needle', [syringe_id], {'needle': box_id} if box_id is not None else {}, {
                'container': c.id, 'syringe': c.id, 'box': box.id, 'box_at': dict(box.location), 'needle_type': n['type'],
                'needle_length_m': n['length_m'], 'needle_od_m': n['od_m']}, L.DURATION_S['fit_needle'])
        self._spend(L.DURATION_S['fit_needle'], 'fit-needle', {'syringe': c.id, 'box': box.id, 'needle': n['type']})
        box.info['count'] -= 1
        c.info['needle'] = n
        return 'a %s needle (%s) is on %s' % (n['size'], box.id, c.id)

    def remove_needle(self, syringe_id, into=None):
        """Round E2: the needle of the held syringe turned off in the twist-off inlet of the station's sharps container; it drops in."""
        c = self.world.container(syringe_id)
        if c.family != 'syringe':
            raise WorldError('NOT_A_SYRINGE', '%s is not a syringe.' % syringe_id)
        if self.holding != c.id:
            raise WorldError('NOT_HELD', '%s is not in the gripper: its needle is turned off with the syringe in the hand.' % syringe_id)
        n = c.info.get('needle')
        if not n:
            raise WorldError('NO_NEEDLE', 'no needle is on %s.' % syringe_id)
        if into is not None:
            bin_ = self.world.container(into)
            if bin_.family != 'sharps_container':
                raise WorldError('NOT_A_SHARPS_CONTAINER', '%s is not a sharps container.' % into)
            self._here(bin_, 'remove-needle')
        else:
            bins = sorted((b for b in self.world.containers.values() if b.family == 'sharps_container'
                           and self.world.station_of(b.location) == self.station), key=lambda b: b.id)
            if not bins:
                raise WorldError('NO_SHARPS_CONTAINER', 'no sharps container at the %s.' % self.station)
            bin_ = bins[0]
        cap = bin_.info.get('needle_capacity')
        if cap is not None and (bin_.info.get('needles') or 0) >= cap:
            raise WorldError('SHARPS_FULL', '%s is filled to its line (%d needles).' % (bin_.id, cap))
        if self.world.executor is not None:
            self._physical('remove-needle', [syringe_id], {'into': into} if into is not None else {}, {
                'container': c.id, 'syringe': c.id, 'sharps': bin_.id, 'sharps_at': dict(bin_.location), 'needle_type': n.get('type'),
                'needle_length_m': n.get('length_m')}, L.DURATION_S['remove_needle'])
        self._spend(L.DURATION_S['remove_needle'], 'remove-needle', {'syringe': c.id, 'sharps': bin_.id, 'needle': n.get('type')})
        c.info.pop('needle', None)
        bin_.info['needles'] = (bin_.info.get('needles') or 0) + 1
        return 'the %s needle of %s is in %s' % (n.get('size'), c.id, bin_.id)

    def fit_paper(self, funnel_id, box_id=None):
        """Lay a filter paper from a box at this station into a Büchner funnel (a used one goes to the waste, with what is on it
        and a membrane on it).  With ``box_id`` a box of membrane filters (catalog family membrane_filter; round 4, agent
        celite): a membrane is laid on the paper already in the funnel - the paper is its support on the perforated plate - before
        anything goes in."""
        f = self.world.container(funnel_id)
        self._here(f, 'fit-paper')
        if f.family != 'buchner_funnel':
            raise WorldError('NOT_A_FUNNEL', '%s is not a Büchner funnel.' % funnel_id)
        if self.holding is not None:
            raise WorldError('GRIPPER_FULL', 'the gripper holds %s; fitting a paper needs it.' % self.holding, 'place it first.')
        if f.location.get('robot'):
            raise WorldError('HELD', '%s is in the gripper.' % funnel_id, 'set it down first.')
        boxes = [c for c in self.world.containers.values() if c.family == 'filter_paper' and (c.info.get('count') or 0) > 0
                 and self.world.station_of(c.location) == self.station]
        if box_id is not None:
            b = self.world.container(box_id)
            if b.family not in ('filter_paper', MEMBRANE_FAMILY):
                raise WorldError('NOT_A_PAPER_BOX', '%s is not a box of filter paper or membrane filters.' % box_id)
            self._here(b, 'fit-paper')
            if (b.info.get('count') or 0) <= 0:
                raise WorldError('NO_FILTER_PAPER', '%s is empty.' % box_id, 'use another box (see `chemlab list --inventory`).')
            boxes = [b]
        if not boxes:
            raise WorldError('NO_FILTER_PAPER', 'no box of filter paper at the %s.' % self.station,
                             'bring one (see `chemlab list --inventory`; the hood shelf keeps a box).')
        box = boxes[0]
        t = box.info.get('labware') or {}
        d_paper, d_plate = t.get('diameter_m'), (f.info.get('labware') or {}).get('paper_diameter_m')
        if d_paper and d_plate and abs(d_paper - d_plate) > 0.006:
            raise WorldError('PAPER_SIZE', 'the %s in %s are %g mm; %s takes %g mm papers.' % (
                'membranes' if box.family == MEMBRANE_FAMILY else 'papers', box.id, d_paper * 1e3, funnel_id, d_plate * 1e3))
        if box.family == MEMBRANE_FAMILY:
            return self._fit_membrane(f, box, t, d_paper)
        if self.world.executor is not None:
            self._physical('fit-paper', [funnel_id], {'box': box_id} if box_id is not None else {}, {
                'container': f.id, 'funnel': f.id, 'funnel_at': dict(f.location), 'box': box.id, 'membrane': False,
                'replaces_used': bool(f.info.get('paper'))}, L.DURATION_S['fit_paper'])
        old = f.info.get('paper')
        lost = {}
        if old:
            liquid, solid, _ = f.phases()
            if solid:
                lost = WU.take_fraction(f, solid, 1.0)
                self.world.event('discarded', container=f.id, what='used filter paper with solid', kg=lost)
            P.clear(f)
        self._spend(L.DURATION_S['fit_paper'], 'fit-paper', {'funnel': funnel_id, 'box': box.id})
        box.info['count'] -= 1
        f.info['paper'] = {'type': box.type_id, 'R_m': WU.paper_resistance(t), 'diameter_m': d_paper,
                           'retention_m': t.get('particle_retention_m')}
        f.info.pop('membrane', None)
        f.info['cake_S'] = 1.0
        f.info.pop('_no_paper_reported', None)
        return 'a filter paper (%s) lies in %s%s' % (box.info.get('name'), funnel_id, '; the used one went to the waste' if old else '')

    def _fit_membrane(self, f, box, t, d):
        if not f.info.get('paper'):
            raise WorldError('NO_SUPPORT', 'a membrane on the bare perforated plate of %s would tear under vacuum.' % f.id,
                             'fit a filter paper first (`chemlab robot fit-paper %s`): the membrane lies on it.' % f.id)
        if f.masses:
            raise WorldError('NOT_EMPTY', '%s already holds matter on its paper; the membrane goes in first.' % f.id,
                             'fit a fresh paper (the used one goes to the waste), then the membrane.')
        if f.info.get('membrane'):
            raise WorldError('ALREADY_FITTED', '%s already has a membrane on its paper.' % f.id)
        if self.world.executor is not None:
            self._physical('fit-paper', [f.id], {'box': box.id}, {'container': f.id, 'funnel': f.id, 'funnel_at': dict(f.location),
                                                                  'box': box.id, 'membrane': True, 'replaces_used': False},
                           L.DURATION_S['fit_paper'])
        self._spend(L.DURATION_S['fit_paper'], 'fit-paper', {'funnel': f.id, 'box': box.id, 'membrane': True})
        box.info['count'] -= 1
        f.info['membrane'] = {'type': box.type_id, 'R_m': WU.membrane_resistance(t), 'diameter_m': d,
                              'retention_m': t.get('pore_size_m')}
        return 'a membrane filter (%s) lies on the paper in %s' % (box.info.get('name'), f.id)

    def scrape(self, frm, to, mass=None):
        """Move the undissolved solid (and the liquid wetting it) from one open container to another with a spatula; with
        ``mass`` only a portion of about that much (by eye: SPATULA_MASS_REL_SD) - a sample for a melting point, an NMR tube or
        a split batch."""
        if self.holding is not None:
            raise WorldError('GRIPPER_FULL', 'the gripper holds %s; the spatula needs it.' % self.holding, 'place it first.')
        src, dst = self.world.container(frm), self.world.container(to)
        if src.id == dst.id:
            raise WorldError('SAME_CONTAINER', 'cannot scrape %s into itself.' % frm)
        for c in (src, dst):
            self._here(c, 'scrape')
            self._vessel(c, 'scrape')
            self._neck_free(c, 'pass a spatula')
            self._open(c)
            self._upright(c, 'scrape')
            self._reach(c, 'scrape')
            if c.location.get('robot'):
                raise WorldError('HELD', '%s is in the gripper.' % c.id, 'set it down first.')
        self._carry_rule(src, dst.location, 'scrape')
        if dst.location.get('instrument'):     # the destination bridge may refuse what a spatula brings, as in pour
            self.world.bridges[dst.location['instrument']].check_fill(dst, dst.location.get('slot'))
            self.world.bridges[dst.location['instrument']].check_fill_from(dst, dst.location.get('slot'), src)
        liquid, solid, _ = src.phases()
        if not solid:
            raise WorldError('NO_SOLID', '%s holds no solid to scrape out.' % frm)
        vs, vl = WU._volume(solid), WU._volume(liquid)
        held = vl if src.family == 'buchner_funnel' else min(vl, WU.CAKE_POROSITY / (1 - WU.CAKE_POROSITY) * vs)
        if vl - held > 0.5 * vs + 2e-7:
            raise WorldError('LIQUID_ON_TOP', '%s holds more liquid than its solid soaks up: a spatula cannot take a slurry.' % frm,
                             'filter it, or pour the liquid off (let it settle first).')
        r, kind = WU.scrape_recovery(self.world, src)
        f_liq = 1.0 if vl > 0 else 0.0          # a wet paste goes with the spatula as it is: its liquid in the share taken (
                                                # it used to leave the liquid beyond the solid's pores behind, so a cake whose liquid
                                                # holds dissolved product - e.g. benzoic acid in ethanol, now cited - came out drier)
        if mass is not None:
            want = _mass(mass)
            # the operator judges the portion as it lands - the wet paste, solid and its liquid together (metering
            # only the solid put 4.5 g of wet cake on a pan asked for 2.5 g); the portion keeps the paste's composition
            tot = sum(solid.values()) + f_liq * sum(liquid.values())
            r = min(r, max(0.0, want * (1.0 + self.world.rng.gauss(0.0, SPATULA_MASS_REL_SD))) / tot) if tot > 0 else 0.0
            kind += ' portion'
        if self.world.executor is not None:
            self._physical('scrape', [], dict({'from': frm, 'to': to}, **({'mass': mass} if mass is not None else {})), {
                'container': src.id, 'source': src.id, 'target': dst.id, 'source_at': dict(src.location), 'target_at': dict(dst.location),
                'mass_kg': want if mass is not None else None, 'fraction': r, 'kind': kind,
                'kg': r * (sum(solid.values()) + f_liq * sum(liquid.values()))}, L.DURATION_S['scrape'])
        P.sync(src, solid)
        parcel = WU.take_fraction(src, solid, r)
        if mass is not None:
            P.portion(self.world, src, parcel)      # Gy sampling error of a spatula portion of a mixture
        classes = P.debit(src, parcel)
        for sid, kg in WU.take_fraction(src, liquid, f_liq * r).items():
            parcel[sid] = parcel.get(sid, 0.0) + kg
        T_parcel = src.temperature_K
        self._spend(L.DURATION_S['scrape'], 'scrape', {'from': frm, 'to': to, 'moved_kg': parcel, 'kind': kind})
        self._receive(src, dst, parcel, 'scrape', T_parcel, classes)
        dst.agent_log.append(('scraped about %s of the solid of %s in' % (mass, frm)) if mass else ('scraped the solid of %s in' % frm))
        if dst.label.startswith('clean, empty'):
            dst.label = 'solid made in this lab'
        extra = None
        if dst.location.get('instrument'):
            extra = self.world.bridges[dst.location['instrument']].on_fill(dst, dst.location.get('slot'))
        return 'scraped the solid of %s into %s (some always stays behind)%s' % (frm, to, _extra(extra))

    def pipette(self, frm, to, volume, layer=None):
        if _RS.compact() and self.holding is not None and frm in self.world.containers and to in self.world.containers:
            src, dst = self.world.container(frm), self.world.container(to)

            def full():
                raise WorldError('GRIPPER_FULL', 'the gripper holds %s; the pipette needs the gripper.' % self.holding, 'place it first.')
            self._all_unmet('pipette', [full, lambda: self._here(src, 'pipette'), lambda: self._here(dst, 'pipette'),
                                        lambda: self._vessel(src, 'pipette'), lambda: self._vessel(dst, 'pipette'),
                                        lambda: self._open(src, through=dst), lambda: self._open(dst, through=src)], [src, dst])
        if self.holding is not None:
            raise WorldError('GRIPPER_FULL', 'the gripper holds %s; the pipette needs the gripper.' % self.holding, 'place it first.')
        src, dst = self.world.container(frm), self.world.container(to)
        if _RS.compact():
            self._all_unmet('pipette', [lambda: self._here(src, 'pipette'), lambda: self._here(dst, 'pipette'),
                                        lambda: self._vessel(src, 'pipette'), lambda: self._vessel(dst, 'pipette'),
                                        lambda: self._open(src, through=dst), lambda: self._open(dst, through=src)], [src, dst])
        self._here(src, 'pipette')
        self._here(dst, 'pipette')
        self._vessel(src, 'pipette')
        self._vessel(dst, 'pipette')
        self._open(src, through=dst)
        self._open(dst, through=src)
        self._upright(src, 'pipette')
        self._upright(dst, 'pipette')
        self._reach(src, 'pipette')
        self._reach(dst, 'pipette')
        if dst.location.get('instrument'):
            self.world.bridges[dst.location['instrument']].check_fill(dst, dst.location.get('slot'))
            self.world.bridges[dst.location['instrument']].check_fill_from(dst, dst.location.get('slot'), src)
        self._carry_rule(src, dst.location, 'pipette')
        rest = str(volume).strip().lower() == 'rest' and getattr(self.world, 'lab_stations', None) is not None
        if rest:                                 # L6 (request lab5_parr_vessel_free_liquid; lab inventory on): the tip draws the
            have = src.liquid_volume_phase_m3()  # free liquid until it sucks air - at most one 10 mL fill; the settled solid stays
            if have <= 0:
                raise WorldError('NO_LIQUID', '%s has no free liquid to draw.' % frm)
            volume = '%.6gmL' % (min(have, PIPETTE_RANGE_M3[1]) * 1e6)
        want = _volume(volume)
        if rest:
            want = min(want, src.liquid_volume_phase_m3())     # the text form rounds: never more than what is there
        stroke = dst.capacity_m3 if (SYRINGE_STROKE and dst.family == 'syringe' and (dst.capacity_m3 or 0.0) > PIPETTE_RANGE_M3[1]) else None
        if stroke is not None and not (PIPETTE_RANGE_M3[0] <= want <= stroke + 1e-12):     # one stroke of its plunger
            raise WorldError('PIPETTE_RANGE', '%s draws 0.1-%g mL in one stroke of its plunger; asked %g mL.' % (
                to, round(stroke * 1e6, 3), round(want * 1e6, 4)), 'draw at most its capacity.')
        if stroke is None and not (PIPETTE_RANGE_M3[0] <= want <= PIPETTE_RANGE_M3[1]):
            raise WorldError('PIPETTE_RANGE', 'the pipette takes 0.1-10 mL; asked %g mL.' % round(want * 1e6, 4),
                             'pour larger volumes; pipette several times for 10-20 mL.')
        have = src.liquid_volume_phase_m3()
        if have < want:
            some = getattr(self.world, 'lab_stations', None) is not None and have >= PIPETTE_RANGE_M3[0]     # there --volume rest works
            raise WorldError('NOT_ENOUGH_LIQUID', '%s holds less liquid than %g mL.' % (frm, round(want * 1e6, 3)),
                             'draw what is there: --volume rest' if some else None)
        if layer not in (None, 'upper', 'lower'):
            raise WorldError('BAD_LAYER', 'layer %r: the pipette tip goes into the upper or the lower layer.' % layer, '--layer upper | lower.')
        delivered = want * (1.0 + self.world.rng.gauss(0.0, PIPETTE_REL_SD)) if not rest else want
        if self.world.executor is not None:
            self._physical('pipette', [], dict({'from': frm, 'to': to, 'volume': volume}, **({'layer': layer} if layer else {})), {
                'container': src.id, 'source': src.id, 'target': dst.id, 'source_at': dict(src.location), 'target_at': dict(dst.location),
                'asked_m3': want, 'volume_m3': delivered, 'layer': layer,
                'kg': sum(src.phases()[0].values()) * min(1.0, delivered / have) if have > 0 else 0.0}, L.DURATION_S['pipette'])
        free = P.carried_by_liquid(src, min(1.0, delivered / have), self.world.backend.now()) if have > 0 else None
        # the tip takes the layer it is in - the upper one unless the agent asks for the lower (tip pushed through
        # the upper layer to the bottom); a dispersed liquid comes in proportion
        parcel = self._take_liquid(src, delivered, layer or 'upper')
        classes = {}
        for sid, w in (free or {}).items():            # suspended fines of a metal black go with the liquid (particles.py)
            got = P.take_classes(src, sid, w)
            if got:
                classes[sid] = got
                parcel[sid] = parcel.get(sid, 0.0) + sum(got.values())
        extra_kg, cls = P.carry_dispersed(src, min(1.0, delivered / have), self.world.backend.now())   # a sol /
        for sid, kg in extra_kg.items():                                                                # suspension goes with its liquid
            parcel[sid] = parcel.get(sid, 0.0) + kg
        classes = P.merge(classes, cls)
        T_parcel = src.temperature_K
        self._spend(L.DURATION_S['pipette'], 'pipette', {'from': frm, 'to': to, 'asked_m3': want, 'delivered_kg': parcel})
        spilled = self._receive(src, dst, parcel, 'pipette', T_parcel, classes)
        self._hood_rule(src, 'pipette')
        dst.agent_log.append('pipetted %g mL from %s' % (round(want * 1e6, 3), frm))
        if dst.label.startswith('clean, empty'):
            dst.label = 'mixture made in this lab'
        extra = None
        if dst.location.get('instrument'):
            extra = self.world.bridges[dst.location['instrument']].on_fill(dst, dst.location.get('slot'))
        if rest:
            return 'drew the free liquid of %s, %g mL, into %s (the tip drew air%s)%s%s' % (
                frm, round(want * 1e6, 3), to, '' if src.liquid_volume_phase_m3() <= 1e-9 else '; one 10 mL fill: more is left',
                '; it overflowed' if spilled else '', _extra(extra))
        return 'pipetted %g mL from %s into %s%s%s' % (round(want * 1e6, 3), frm, to, '; it overflowed' if spilled else '', _extra(extra))

    @staticmethod
    def _where_text(loc):
        if loc.get('on'):
            return '%s:%s' % (loc['on'], loc.get('position') or 'top')
        if loc.get('instrument'):
            return '%s:%s' % (loc['instrument'], loc.get('slot'))
        return '%s:%s' % (loc.get('place'), loc.get('position'))
