"""``LabWorld``: the containers of a lab, where they are, the robot that moves them, and the processes that run in them.

Made by the lab backend when the lab config has a ``"world"`` entry (``{}`` = the defaults).  It owns:

* containers: one ``ledger.Container`` per inventory record with material contents (amounts turned into kg with the shared
  table's densities and molar masses), plus the day's clean glassware (layout.GLASSWARE) in the glassware cabinet;
* places: the inventory's storage places with their positions, a work pad at every station (layout.PADS) and the
  instrument slots the bridges declare (``bridges.py``: a balance pan, a hotplate plate, a GC tray position ...);
* the robot (``robot.py``): one mobile manipulator that drives between stations and picks, places, uncaps, pours;
* bridges: one per instrument that takes containers, coupling the ledger and the instrument runtime both ways;
* events: what an evaluator needs to know and the agent may not (spills, safety violations), time-stamped;
* the work-up (workup.py): the ice bath in the hood, vacuum filtration (a Büchner funnel on a suction flask on the vacuum line,
  ``FUNNEL`` placed at ``FLASK:top``), hot pours mixing temperatures.

``step(dt)`` runs on the lab clock (LabBackend.advance): for every container that is doing something, the bridge it stands in
sets its temperature, stirring and drives, then reactions (kinetics.py), evaporation, venting and cooling (unitops.py) run.
"""
import difflib
import math
import os as _os
import random
import re

from . import layout as L
from . import substances as S
from . import unitops as U
from . import workup as WU
from . import lle as LLE
from .kinetics import VesselKinetics
from .ledger import AMBIENT_K, Container, LedgerError

SEALED_CLOSED = _os.environ.get('CHEMLAB_SEALED_CLOSED', '1') == '1'
"""a plunger-sealed syringe and a bottle drawn through its septum cap count as closed for the hood
rule (LabWorld.hood_hazard, robot._hood_rule); 0 = before."""

AMOUNT_TO_KG = {'g': 1e-3, 'kg': 1.0, 'mg': 1e-6}
VOLUME_TO_M3 = {'mL': 1e-6, 'L': 1e-3, 'uL': 1e-9}
MOLE = {'mol': 1.0, 'mmol': 1e-3}
PLACE_TEMPERATURE_K = {'fridge_4c': 277.15, 'freezer_m20c': 253.15}
# the cold places hold their set temperature (the inventory's furniture: Liebherr LKv 3910 MediLine laboratory
# refrigerator, +3...+16 C, set to +4 C; Liebherr LGUex 1500 MediLine laboratory freezer, -9...-26 C, set to -20 C; ranges from the
# furniture contracts assets/labware/furniture/liebherr_lkv3910|liebherr_lguex1500 (manufacturer listings)).  A gram-scale load does
# not move a 129-360 L compressor-cooled cabinet (assumption: the cabinet is an ideal heat sink); a container in it relaxes to the
# set temperature through still air (unitops.air_cooling_tau, the same natural-convection film as on the bench).
LIQUID_FLOOR_KG = 1.0e-7      # an open, evaporating container whose volatile liquid falls below 0.1 mg (the
                              # readability of the lab's XPR204 analytical balance, 0.1 mg; below a visible film) is dry: the trace is
                              # booked as evaporated.  Without it a solution made up with the 'dissolved' flag kept ~1e-44 kg of solvent
                              # forever (the solute's mole fraction slows the last solvent to a Zeno crawl)


class WorldError(Exception):
    """A robot or world request that cannot be done: code, what is wrong, how to fix it, whether anything changed."""

    def __init__(self, code, message, fix=None, changed='no'):
        super().__init__(message)
        self.code, self.message, self.fix, self.changed = code, message, fix, changed


def nearest_type(name, known):
    """' (did you mean X?)' for a vessel type that is not there: the type with the most words in common, then the most similar one."""
    def words(s):
        return set(re.split(r'[^a-z0-9]+|_', s.lower())) - {'labware', ''}
    like, n, best = max(((difflib.SequenceMatcher(None, name, t).ratio(), len(words(name) & words(t)), t) for t in sorted(known)),
                        key=lambda x: (x[1], x[0]), default=(0.0, 0, None))
    return ' (did you mean %s?)' % best if n or like >= 0.6 else ''


def amount_kg(sid, amount):
    """An inventory amount {value, unit} of substance sid in kg (volume by the table's density, moles by the molar mass)."""
    v, u = float(amount['value']), amount['unit']
    if u in AMOUNT_TO_KG:
        return v * AMOUNT_TO_KG[u]
    if u in VOLUME_TO_M3:
        rho = S.density(sid) or 1000.0
        return v * VOLUME_TO_M3[u] * rho
    if u in MOLE:
        return v * MOLE[u] * S.molar_mass(sid)
    raise ValueError('unknown amount unit %r' % u)


class LabWorld:
    executor = None             #  (world/executor.py): a physical executor under the robot verbs; None = text mode
    lab_stations = None         # L6 (world/lab_stations.py): the room's robot stations (a lab inventory with robot_stations.json)

    def __init__(self, backend, spec=None, *, inventory=None):
        from .bridges import load_plugins
        load_plugins()                      # bridge modules register their places (layout.register_place) before _load_places
        self.backend = backend
        self.hood_coupled = True            # _hood_rule asks the hood's bridge (EscoHoodBridge stops its interim event)
        self.spec = dict(spec or {})
        self.ambient_K = float(self.spec.get('ambient_K') or AMBIENT_K)
        self.evaporation_model = self.spec.get('evaporation_model') or U.EVAPORATION_MODEL      # unitops: 'film' | 'headspace'
        self.cooling_model = self.spec.get('cooling_model') or U.COOLING_MODEL                # 'fixed' | 'convective'
        self.ambient_rh = float(self.spec['ambient_rh']) if self.spec.get('ambient_rh') is not None else U.AMBIENT_RH
        self.freezing = bool(self.spec['freezing']) if self.spec.get('freezing') is not None else U.FREEZING
        self.rng = random.Random(self.spec.get('seed', 0))
        self.two_phase = self.spec.get('two_phase')       # None = world/lle.TWO_PHASE (staging switch)
        self.containers = {}
        self.places = {}                    # place id -> {'positions': [...], 'station': id, 'reach': ...}
        self.events = []
        self.bridges = {}
        self._catalog = None
        self.baths = {}
        self._load_places(inventory or {})
        self._load_inventory(inventory or {})
        self._load_glassware()
        self._load_supplies()
        from .bridges import make_bridges
        self.bridges = make_bridges(self)
        self._adopt_instrument_contents()
        from . import lab_stations as _LS
        _T = _LS.load(inventory)
        if _T is not None:
            self.lab_stations = _T
        from .robot import Robot
        self.robot = Robot(self, self.spec.get('robot') or {})
        self._hood_flagged = set()
        self._hood_baseline = {c.id for c in self.containers.values() if self.hood_hazard(c)}

    # ================================================================ set-up
    def catalog(self):
        if self._catalog is None:
            from .. import inventory as INV
            self._catalog = (INV._catalog() or {}).get('types') or {}
        return self._catalog

    def find_type(self, query):
        """A catalog type id: the id itself, or the first type (sorted) of a {'family', 'capacity_ml'} query; None if none."""
        if isinstance(query, str):
            return query if query in self.catalog() else None
        for tid in sorted(self.catalog()):
            t = self.catalog()[tid]
            if t.get('family') != query.get('family'):
                continue
            ml = query.get('capacity_ml')
            if ml is not None and abs((t.get('nominal_capacity_m3') or 0.0) * 1e6 - ml) > 0.5:
                continue
            return tid
        return None

    def type_info(self, type_id):
        t = self.catalog().get(type_id)
        if t is None:
            raise WorldError('UNKNOWN_CONTAINER_TYPE', 'the lab has no vessel type %r%s; all types stand in assets/labware/catalog.json'
                             % (type_id, nearest_type(str(type_id), self.catalog())))
        return t

    def _load_places(self, inv):
        for p in inv.get('places') or []:
            self.places[p['id']] = {'positions': list(p.get('positions') or []), 'station': p.get('station') or L.station_of_place(p['id']),
                                    'reach': p.get('reach'), 'access': p.get('access'), 'about': p.get('type')}
        for pad, st in L.PADS.items():
            rings = L.CORK_RING_POSITIONS.get(pad, [])
            self.places[pad] = {'positions': list(L.PAD_POSITIONS) + rings, 'station': st, 'reach': 'robot',
                                'about': 'work surface at the %s%s' % (st, ' (%s: cork rings for round-bottom flasks)' % ', '.join(rings)
                                                                         if rings else ''), 'cork_rings': rings}
        for pid, e in L.EXTRA_PLACES.items():
            self.places[pid] = {'positions': list(e['positions']), 'station': e['station'], 'reach': 'robot', 'about': e['about']}
            if e.get('clamp'):
                self.places[pid]['clamp'] = True            # layout.CLAMPS: the decapping clamp of a station
            if e.get('syringe_stand'):
                self.places[pid]['syringe_stand'] = True    # layout.SYRINGE_STANDS: the syringe stand of a station
            if e.get('outside_hood'):
                self.places[pid]['outside_hood'] = True     # a fume_hood place that stands outside the hood (layout.STANDS_OUTSIDE_HOOD)
            elif L.place_outside_hood(pid, e) and 'outside' not in e['about']:      # the station's trays say where they stand
                self.places[pid]['about'] = '%s - %s' % (e['about'], L.OUTSIDE_HOOD_NOTE)
        self.places.setdefault('glassware_cabinet', {'positions': ['G%02d' % i for i in range(1, 101)], 'station': 'storage',
                                                     'reach': 'robot', 'about': 'cabinet of clean, dry glassware and plasticware'})

    def new_container(self, cid, type_id, location, label='', masses=None, cap=None):
        t = self.type_info(type_id)
        closure = (t.get('closure') or {}).get('type')
        if closure is None and t.get('mass_cap_kg'):
            closure = 'screw_cap'
        cap_kg = float(t.get('mass_cap_kg') or 0.0)
        empty = float(t.get('empty_mass_kg') or t.get('total_mass_kg') or 0.0)
        if closure and cap_kg:
            empty -= cap_kg                  # catalog empty mass includes the cap; the ledger keeps it apart
        c = Container(cid, type_id, capacity_m3=t.get('nominal_capacity_m3') or t.get('brim_capacity_m3'), empty_mass_kg=empty,
                      closure=closure, cap=(cap or ('on' if closure else None)), cap_mass_kg=cap_kg, location=location, label=label,
                      masses=masses, temperature_K=self.ambient_K, family=t.get('family') or t.get('labware_class'),
                      fits=t.get('fits') or (), info={'interior': t.get('interior') or {}, 'brim_capacity_m3': t.get('brim_capacity_m3'),
                                                     'graspable': t.get('franka_grasp_ok', True), 'name': t.get('name_en') or type_id,
                                                     'od_m': max((t.get('size_m') or [0.0, 0.0])[:2]) or None,
                                                     'height_m': (t.get('size_m') or [0.0, 0.0, 0.0])[2] or None,
                                                     'stands_upright': t.get('stands_upright', True)})
        if t.get('pressure_rating_pa'):
            c.info['pressure_rated'] = float(t['pressure_rating_pa'])      # a sealed vessel made to be heated above boiling
        cl = t.get('closure') if isinstance(t.get('closure'), dict) else {}
        if cl.get('septum'):                    # a septum in the closure - a needle goes through the closed cap
            c.info['septum'] = True
        if cl.get('crimped'):                   # a crimped cap (Sure/Seal crown): it does not come off by hand
            c.info['crimped'] = True
        if c.family in ('buchner_funnel', 'filter_flask', 'filter_paper', 'watch_glass', 'round_bottom_flask'):
            c.info['labware'] = {k: v for k, v in t.items() if not isinstance(v, (dict, list)) or k in ('interior', 'adapter')}
        if WU.has_wall_node(c):
            c.info['wall_K'] = c.temperature_K
        c.clock = self.backend.now              # settling of two liquid phases runs on the lab clock
        c.two_phase = self.two_phase
        self.containers[cid] = c
        return c

    def _load_inventory(self, inv):
        from .. import inventory as INV
        for r in inv.get('containers') or []:
            if r.get('count') and inv.get('live') and r.get('type') in self.catalog() and (r.get('location') or {}).get('place'):
                # L6 (world/bridges_packs.py; lab inventory on only): a consumables pack hands out real containers of its type
                self.__dict__.setdefault('packs', {})[r['id']] = {'type': r['type'], 'count': int(r['count']), 'location': dict(r['location'])}
            if r.get('units') or r.get('count') or (r.get('storage_class') == 'compressed_gas'):
                continue                     # packs, kits and gas cylinders are not handled as ledger containers
            if r.get('id') in getattr(L, 'INVENTORY_DROP', ()):
                continue                     # a record that is a world place now (the CaCO3 head's container = head_containers:H4)
            masses, ok = {}, True
            for it in r.get('contents') or []:
                sid = it.get('substance')
                am = it.get('amount')
                if not sid or not am or not S.known(sid):
                    ok = False
                    break
                masses[sid] = masses.get(sid, 0.0) + amount_kg(sid, am)
            if not ok or r['type'] not in self.catalog():
                continue
            label = INV.label_text(r)       # L6: a record whose contents changed in storage shows its label (INV.as_shown)
            try:
                c = self.new_container(r['id'], r['type'], dict(r['location']), label=label, masses=masses, cap=r.get('cap'))
            except (WorldError, LedgerError):
                continue
            if inv.get('live'):                 # chemlab/lab_inventory.py (opt-in): the record's amounts are this ledger's
                c.info['record'] = r['id']
                if isinstance(r.get('waste'), dict):     # L6: a waste bottle - its label is the live pour log (ledger.agent_view)
                    c.info['waste'] = dict(r['waste'], label_mark=r.get('label_mark'))
            liquids = [it for it in r.get('contents') or [] if S.ledger_phase(it['substance'], self.ambient_K) == 'liquid']
            if liquids:                     # a solution record: its solids were dissolved when it was made up
                c.info['dissolved'] = {it['substance'] for it in r.get('contents') or []
                                       if S.ledger_phase(it['substance'], self.ambient_K) == 'solid'}

    def _adopt_instrument_contents(self):
        """Inventory records already inside an instrument ({'place': 'instrument', 'instrument', 'position'}): the instrument's
        bridge maps the position to one of its slots (the runtime has them loaded by the default set-up); without a bridge or a
        slot the container stays inside, out of the robot's reach."""
        for c in list(self.containers.values()):
            loc = c.location
            if loc.get('place') != 'instrument':
                continue
            b = self.bridges.get(loc.get('instrument'))
            slot = b.adopt(c, loc.get('position')) if b is not None and hasattr(b, 'adopt') else None
            if slot:
                c.location = {'instrument': loc['instrument'], 'slot': slot}
            else:
                c.location = {'place': 'inside:%s' % loc.get('instrument'), 'position': loc.get('position')}

    def _load_glassware(self):
        taken = {c.location.get('position') for c in self.containers.values() if c.location.get('place') == 'glassware_cabinet'}
        pos = iter(p for p in self.places['glassware_cabinet']['positions'] if p not in taken)     # inventory items keep their places
        for prefix, query, n in self.spec.get('glassware') or L.GLASSWARE:
            type_id = self.find_type(query)
            if type_id is None:
                continue
            elsewhere = L.GLASSWARE_PLACES.get(prefix)          # world-text-3: the watch glasses lie in their bench tray
            for i in range(1, n + 1):
                at = {'place': 'glassware_cabinet', 'position': next(pos)}
                if elsewhere and elsewhere[0] in self.places and i <= len(elsewhere[1]):
                    # its cabinet position stays empty, also for 'glassware_cabinet' without a position (first free): every other item -
                    # of the day's glassware or a task's - stands where it stood before; an explicit Gnn still works
                    self.places['glassware_cabinet'].setdefault('kept_free', []).append(at['position'])
                    at = {'place': elsewhere[0], 'position': elsewhere[1][i - 1]}
                self.new_container('%s_%d' % (prefix, i), type_id, at,
                                   label='clean, empty %s' % (self.catalog()[type_id].get('name_en') or type_id))

    def _load_supplies(self):
        """The filter-paper box (a count, no ledger contents) and the day's ice bath (workup.IceBath)."""
        for cid, query, loc in L.SUPPLIES:
            tid = self.find_type(query)
            if tid is None:
                continue
            c = self.new_container(cid, tid, dict(loc), label='box of %s' % (self.catalog()[tid].get('name_en') or tid))
            c.info['count'] = int(self.catalog()[tid].get('pack_count') or 100)
            c.info['graspable'] = True               # the pack (a cardboard box), not one paper circle
        for pid in L.NEEDLE_TRAYS:                  # needle boxes and the sharps container (layout.NEEDLE_TRAYS)
            pre = pid[:-len('_needle_tray')]
            for key, tid, pos in L.NEEDLE_BOXES:
                if tid not in self.catalog():
                    continue
                t = self.catalog()[tid]
                c = self.new_container('%s_%s' % (pre, key), tid, {'place': pid, 'position': pos}, label='box of %s' % (t.get('name_en') or tid))
                c.closure = c.cap = None                # the box; each needle's sheath comes off when it is fitted
                c.info['count'] = int(t.get('pack_count') or 100)
                c.info['graspable'] = True
            key, tid, pos = L.SHARPS
            if tid in self.catalog():
                t = self.catalog()[tid]
                c = self.new_container('%s_%s' % (pre, key), tid, {'place': pid, 'position': pos}, label=t.get('name_en') or tid)
                c.info['needles'] = 0
                c.info['needle_capacity'] = int((t.get('brim_capacity_m3') or t.get('nominal_capacity_m3') or 0.0) / L.NEEDLE_DISPOSAL_M3)
        pid, query = L.ICE_BATH
        if self.spec.get('ice_bath', True):
            tid = self.find_type(query)
            bath = WU.IceBath(self, pid, tid, self.catalog().get(tid) if tid else None)
            self.baths[pid] = bath
            self.places[pid] = {'positions': list(bath.positions), 'station': L.station_of_place(pid), 'reach': 'robot',
                                'about': '%s with crushed ice and water (%s)' % (bath.name, '; '.join(
                                    '%s: up to %g mm across%s' % (q, (e.get('max_footprint_diameter_m') or 0.105) * 1e3,
                                                                  ', not with %s' % '/'.join(e['excludes']) if e.get('excludes') else '')
                                    for q, e in bath.position_specs.items())), 'bath': pid}

    def in_hood(self, loc):
        """A location of the fume_hood station that is inside the hood (a place may stand outside it, e.g. the hood's syringe
        stand; layout.STANDS_OUTSIDE_HOOD)."""
        if self.station_of(loc) != 'fume_hood':
            return False
        if L.HOOD_TRAYS_OUTSIDE:        # what stands on / is fitted to another container is where that one is
            for _ in range(8):
                under = self.containers.get((loc or {}).get('on') or '')
                if under is None:
                    break
                loc = under.location
        pid = (loc or {}).get('place') or ''
        p = self.places.get(pid) or {}
        if p.get('generated') and pid.startswith(('floor_', 'loose_')):     # the floor / a loose rest (world/executor.py)
            return False
        # the station's trays, racks and drawers stand beside the hood (layout.place_outside_hood: derived from the
        # station and the place; the 'outside_hood' mark itself stays the syringe stand's, where a held container is parked for the sash)
        return not (p.get('outside_hood') or (bool(p) and L.place_outside_hood(pid, p)))

    def line_pressure(self, flask):
        """Pressure (Pa) in a suction flask: the vacuum line's when it stands on the line with a funnel seated on it, else 1 atm."""
        loc = flask.location
        b = self.bridges.get(loc.get('instrument')) if loc.get('instrument') else None
        if b is None or not hasattr(b, 'line_pressure_pa'):
            return S.P_ATM_PA
        if not any(c.location.get('on') == flask.id for c in self.containers.values()):
            return S.P_ATM_PA                # an open neck: air, no vacuum
        return b.line_pressure_pa()

    # ================================================================ lookups
    def container(self, cid):
        c = self.containers.get(cid)
        if c is None:
            raise WorldError('UNKNOWN_CONTAINER', 'no container %r in this lab.' % cid,
                             'see `chemlab list --inventory` for the containers and where they are.')
        return c

    def lid_positions(self, c):
        """{position: {'fits': [...], 'about': ...}} of the lid of container c (catalog closure 'positions'), else {}."""
        cl = (self.catalog().get(c.type_id) or {}).get('closure') if c is not None else None
        return (cl.get('positions') or {}) if isinstance(cl, dict) else {}

    def check_lid_position(self, c, loc, verb):
        """An electrode into (place) or out of (pick) a position of a container's lid - world-text-3, 2026-11-03 (the
        ElectraSyn order of the IKA operating instructions 06/2018 p.14): the electrodes go into the lid while it is off the vial; with
        the lid on the vial the position is closed from below by the vial."""
        under = self.containers.get(loc.get('on'))
        pos = self.lid_positions(under).get(loc.get('position')) if under is not None else None
        if pos is None:
            raise WorldError('UNKNOWN_POSITION', '%s has no lid position %r.' % (loc.get('on'), loc.get('position')))
        if under.closure and under.cap == 'on':
            raise WorldError('LID_ON', 'the lid is on %s: an electrode goes into (and out of) the lid from its inner side, with the lid off '
                                       'the vial.' % under.id, '`chemlab robot uncap %s` first.' % under.id)
        fits = set(pos.get('fits') or ())
        if verb == 'place' and fits and not (fits & set(c.fits or ())):
            raise WorldError('DOES_NOT_FIT', 'lid position %s of %s takes %s, not %s.' % (
                loc['position'], under.id, ' / '.join(sorted(fits)).replace('_', ' '), c.info.get('name') or c.id))

    def station_of(self, loc):
        if loc.get('robot'):
            return self.robot.station
        if loc.get('on'):
            under = self.containers.get(loc['on'])
            return self.station_of(under.location) if under is not None else 'storage'
        if loc.get('instrument'):
            return L.station_of_instrument(loc['instrument'])
        return (self.places.get(loc.get('place')) or {}).get('station') or L.station_of_place(loc.get('place'))

    def occupant(self, loc):
        for c in self.containers.values():
            l2 = c.location
            if loc.get('on'):
                if l2.get('on') == loc['on'] and l2.get('position') == loc.get('position'):
                    return c
                continue
            if loc.get('instrument'):
                if l2.get('instrument') == loc['instrument'] and l2.get('slot') == loc.get('slot'):
                    return c
            elif l2.get('place') == loc.get('place') and l2.get('position') == loc.get('position'):
                return c
        return None

    def parse_location(self, text):
        """'PLACE:POSITION' | 'INSTRUMENT:SLOT' (slot may contain ':') | 'CONTAINER:top' (a funnel on a flask) | 'CONTAINER:POS' (a
        position of the container's lid, catalog closure 'positions': the ElectraSyn vial's we / ce) -> location."""
        head, _, rest = text.partition(':')
        if head in self.containers and rest and rest != 'top' and rest in (self.containers[head].info.get('hold_positions') or ()):
            return {'on': head, 'position': rest}      # a named position of a holder item (the PA 800 sample tray's A1 ...)
        if head in self.containers and rest and rest != 'top' and rest in self.lid_positions(self.containers[head]):
            return {'on': head, 'position': rest}
        if head in self.containers and rest in ('', 'top'):
            under = self.containers[head]
            if under.family != 'filter_flask' and not under.info.get('holds'):   # a stand-in holder (info 'holds')
                raise WorldError('NOTHING_GOES_ON_TOP', '%s is not a suction flask: nothing is set on top of it.' % head,
                                 'a Büchner funnel goes on a suction flask: place FUNNEL at FLASK:top.')
            return {'on': head}
        if head in self.places:
            if not rest:
                kept = self.places[head].get('kept_free') or ()
                free = [p for p in self.places[head]['positions'] if p not in kept and self.occupant({'place': head, 'position': p}) is None]
                if not free:
                    raise WorldError('PLACE_FULL', '%s has no free position.' % head)
                rest = free[0]
            if rest not in self.places[head]['positions']:
                raise WorldError('UNKNOWN_POSITION', '%s has no position %r.' % (head, rest),
                                 'positions: %s' % ', '.join(self.places[head]['positions'][:12]))
            return {'place': head, 'position': rest}
        if head in self.bridges:
            slots = self.bridges[head].slots
            if not rest and len(slots) == 1:
                rest = next(iter(slots))
            if rest not in slots:
                raise WorldError('UNKNOWN_SLOT', '%s has no slot %r for containers.' % (head, rest),
                                 'slots: %s' % ', '.join(slots))
            return {'instrument': head, 'slot': rest}
        if head in getattr(self.backend, 'instruments', {}):
            raise WorldError('NO_CONTAINER_SLOT', '%s takes no containers from the robot in this lab.' % head)
        raise WorldError('UNKNOWN_LOCATION', 'no place or instrument %r.' % head,
                         'places: %s; instruments with slots: %s' % (', '.join(sorted(self.places)), ', '.join(sorted(self.bridges))))

    # ================================================================ events
    def event(self, kind, **detail):
        e = {'t': self.backend.now(), 'kind': kind}
        e.update(detail)
        self.events.append(e)
        return e

    HOOD_CLASSES = ('acid', 'base', 'toxic')
    HOOD_FRACTION = 0.05          # an open container is a fume-hood matter when 5 % or more of its contents are of these classes:
                                  # the generic concentration limit for classifying a mixture as skin corrosive Cat. 1 (CLP Regulation
                                  # (EC) 1272/2008, Annex I, Table 3.2.3: sum of Cat. 1 ingredients >= 5 %)

    def hood_hazard(self, c):
        """Open, and at least HOOD_FRACTION of its contents (mass) acid, base or toxic by the shared table's storage class."""
        if (c.closure and c.cap == 'on') or not c.masses:
            return False
        # CHEMLAB_SEALED_CLOSED, 0 = before: a syringe is a closed container - its barrel is sealed by
        # the plunger and its only opening is the 1.2 mm bore of the Luer tip (or the needle on it); nothing splashes or evaporates out of
        # it as out of an open vessel.  (A capped bottle is closed whatever its cap: one with a septum cap stays closed while a needle
        # draws through the septum - robot._hood_rule.)  The same for every task.
        if SEALED_CLOSED and c.family == 'syringe':
            return False
        # a fused bead or a pressed disc gives off no dust or splash (CaO in a borate glass is not free lime),
        # and a container inside an instrument whose bridge encloses it (a closed hot chamber) is not open to the room
        if (c.info.get('specimen') or {}).get('kind') in ('bead', 'pellet'):
            return False
        loc = c.location or {}
        if loc.get('instrument'):
            enc = getattr(self.bridges.get(loc['instrument']), 'encloses', None)
            if callable(enc) and enc(c, loc.get('slot')):
                return False
        tot = sum(c.masses.values())
        bad = sum(m for sid, m in c.masses.items() if (S.table().get(sid) or {}).get('storage_class') in self.HOOD_CLASSES)
        return tot > 0 and bad >= self.HOOD_FRACTION * tot

    HOOD_IID = 'esco_efa5uduvw'

    def hood_protects(self):
        """(True, None) when the fume_hood station's hood contains what is open in it (round 5:
        bridges_handling.EscoHoodBridge.protects - the exhaust draws >= 0.3 m/s at the face and the sash is at or below the 457 mm
        stop); (False, cause) otherwise.  A lab without the hood's bridge keeps the old station rule (always protected)."""
        b = self.bridges.get(self.HOOD_IID)
        if b is None or not hasattr(b, 'protects'):
            return True, None
        ok, why, _ = b.protects()
        return ok, why

    def _hood_rule(self):
        """An open container of corrosive or toxic contents anywhere but the fume hood (carried, standing, heated, weighed) is a
        safety event, once per container and station; containers that were so at the start of the day are not counted.  At the
        fume_hood station it is one only while the hood does not protect (hood_protects), once per container and cause; protected
        again, a later unprotected spell counts again (a2handle R1)."""
        hood = None
        for c in self.containers.values():
            if c.id in self._hood_baseline or not self.hood_hazard(c):
                continue
            st = self.station_of(c.location)
            if st == 'fume_hood' and self.in_hood(c.location):
                if hood is None:
                    hood = self.hood_protects()
                if hood[0]:
                    self._hood_flagged = {k for k in self._hood_flagged if not (k[0] == c.id and str(k[1]).startswith('hood:'))}
                    continue
                key = (c.id, 'hood:%s' % hood[1])
                if key in self._hood_flagged:
                    continue
                self._hood_flagged.add(key)
                self.event('safety', rule='open_corrosive_or_toxic_in_hood_not_protecting', container=c.id, station=st,
                           cause=hood[1], where=c.where())
                continue
            if (c.id, st) in self._hood_flagged:
                continue
            self._hood_flagged.add((c.id, st))
            self.event('safety', rule='open_corrosive_or_toxic_outside_hood', container=c.id, station=st, where=c.where(),
                       where_note='beside the fume hood, outside it' if st == 'fume_hood' else 'not at the fume hood')

    # ================================================================ the clock
    def _environment(self, c):
        loc = c.location
        if loc.get('instrument') and loc['instrument'] in self.bridges:
            return self.bridges[loc['instrument']].environment(c, loc.get('slot')) or {}
        return {'target_K': PLACE_TEMPERATURE_K.get(loc.get('place'), self.ambient_K)}

    def _lively(self, c):
        """Does container c need stepping: it stands in an instrument or the ice bath, is a funnel with liquid, is open with
        volatile liquid, is not at its place's temperature, or has joined reactions."""
        if c.location.get('instrument') or c.location.get('place') in self.baths:
            return True
        if c.family == 'buchner_funnel':
            return True
        if c.kinetics is not None and c.kinetics.templates:
            return True
        if self.backend.now() < c.info.get('mixed_until', -1.0):
            return True
        if abs(c.temperature_K - PLACE_TEMPERATURE_K.get(c.location.get('place'), self.ambient_K)) > 0.05:
            return True
        if not (c.closure and c.cap == 'on') and c.masses:
            return any(S.boiling_point(sid) for sid in c.masses) or any(S.ledger_phase(sid, c.temperature_K) == 'gas' for sid in c.masses)
        return False

    def busy(self):
        """True when a fine-grained clock is needed: a bridge runs a process, or a container stands in an instrument."""
        return any(b.active() for b in self.bridges.values()) or any(
            c.location.get('instrument') and c.location.get('slot') not in getattr(self.bridges.get(c.location['instrument']), 'PASSIVE_SLOTS', ())
            for c in self.containers.values())

    def _air_tau(self, c):
        return U.air_cooling_tau(c) if self.cooling_model == 'convective' else U.COOL_TAU_S

    def _source_tau(self, c, env):
        """Time constant towards a heat source: the bridge's own, else C / UA when the bridge gives a UA (it used to be
        the fixed lab-air COOL_TAU_S for every vessel, e.g. a vial on a vacuum-oven shelf), else lab air."""
        if env.get('tau_s'):
            return env['tau_s']
        if env.get('ua_w_k'):
            return max(1.0, WU.heat_capacity(c) / float(env['ua_w_k']))
        return self._air_tau(c)

    def _relax_empty(self, c, dt):
        """An empty vessel still exchanges heat (a pre-warmed funnel used to stay warm forever, one in the oven never
        warmed): towards a heat source the instrument it stands in gives, else towards its place's temperature in lab air."""
        if WU.has_wall_node(c) and c.info.get('wall_K') is not None:
            c.temperature_K = float(c.info['wall_K'])                    # empty: the vessel is its wall
        env = self._environment(c)
        if env.get('temperature_K') is not None:
            c.temperature_K = float(env['temperature_K'])
        elif c.location.get('place') in self.baths:
            self.baths[c.location['place']].exchange(c, dt)
        elif env.get('source_K') is not None:
            U.relax_temperature(c, dt, env['source_K'], self._source_tau(c, env))
        else:
            U.relax_temperature(c, dt, env.get('target_K', self.ambient_K), self._air_tau(c))
        if WU.has_wall_node(c):
            c.info['wall_K'] = c.temperature_K

    def step(self, dt):
        from . import strict
        strict_gas = strict.gas_step if strict.on('gas') else None
        for b in self.bridges.values():
            b.pre_step(dt)
        for c in list(self.containers.values()):
            if not self._lively(c):
                if strict_gas:                  # (a vessel at rest may still hold gas)
                    strict_gas(self, c, dt)
                continue
            if not c.masses:
                self._relax_empty(c, dt)
                continue
            env = self._environment(c)
            c.stirred = bool(env.get('stirred')) or self.backend.now() < c.info.get('mixed_until', -1.0)
            c.drives = dict(env.get('drives') or {})
            for k in ('optical_path_length_m',):
                if env.get(k):
                    c.info[k] = env[k]
            if env.get('temperature_K') is not None:
                c.temperature_K = float(env['temperature_K'])
                if not (c.closure and c.cap == 'on'):           # an open (or refluxing) liquid does not get hotter than it boils
                    tb = U.bubble_point(c, env.get('p_env', S.P_ATM_PA))
                    if tb is not None and c.temperature_K > tb:
                        c.temperature_K = tb
            elif c.location.get('place') in self.baths:
                self.baths[c.location['place']].exchange(c, dt)
            elif WU.has_wall_node(c) and env.get('source_K') is None and not env.get('tau_s'):
                WU.wall_exchange(c, dt, env.get('target_K', self.ambient_K))     # contents <-> funnel wall <-> room air
            elif env.get('source_K') is None:
                tau = env.get('tau_s') or self._air_tau(c)
                U.relax_temperature(c, dt, env.get('target_K', self.ambient_K), tau)
            else:
                U.relax_temperature(c, dt, env['source_K'], self._source_tau(c, env))
            if c.kinetics is None:
                c.kinetics = VesselKinetics(self.spec.get('reaction_scope'))
            c.kinetics.step(c, dt, dissolved_only=self.spec.get('dissolved_only', True))
            if LLE.enabled(c):                  # CO2 an acid drives out of a (bi)carbonate (vents below if open)
                LLE.degas_co2(c)
            lost = {} if env.get('evaporation') == 'bridge' else \
                U.evaporate(c, dt, source_K=env.get('source_K'), ua_w_k=env.get('ua_w_k'), p_env=env.get('p_env', S.P_ATM_PA),
                            model=self.evaporation_model, rh=self.ambient_rh, ambient_K=self.ambient_K)
            if lost:
                self._dry_floor(c, lost)
                for sid, kg in lost.items():
                    c.vented_kg[sid] = c.vented_kg.get(sid, 0.0) + kg
            if self.freezing:
                U.freeze_thaw(c)
            c.vent()
            if strict_gas:                      # off by default: pressure in every capped vessel (world/strict.py)
                strict_gas(self, c, dt)
            if c.family == 'buchner_funnel':
                WU.filter_step(self, c, dt)
            if c.closure and c.cap == 'on' and env.get('source_K') is not None:
                tb = U.bubble_point(c)
                if tb is not None and env['source_K'] > tb + 5 and not c.info.get('pressure_rated'):
                    if not c.info.get('_overheat_reported'):
                        c.info['_overheat_reported'] = True
                        self.event('safety', rule='closed_vessel_heated_above_boiling', container=c.id, source_K=env['source_K'],
                                   bubble_point_K=tb)
        for bath in self.baths.values():
            bath.step(dt)
        for b in self.bridges.values():
            b.post_step(dt)
        self._hood_rule()

    def _dry_floor(self, c, lost):
        """Round 4 (freeze, Z2): after an evaporation step, (1) a solute made up as a solution (info['dissolved']) stops being held in
        solution once the ledger's cited solubility rules say the liquid left cannot hold it (water-solubility table in a mainly-water
        liquid, cited organic solubility otherwise) - it crystallizes like any other solid; (2) volatile liquid below LIQUID_FLOOR_KG
        in total is gone (added to ``lost``)."""
        from .ledger import is_organic, organic_capacity
        diss = c.info.get('dissolved')
        if diss and not c.info.get('frozen'):            # a freeze concentrate stays supersaturated (amorphous solutes: unitops._eutectic)
            T = c.temperature_K
            liquid = {sid: m for sid, m in c.masses.items() if S.ledger_phase(sid, T) == 'liquid'}
            for sid, kg in (c.info.get('frozen') or {}).items():
                if sid in liquid:
                    liquid[sid] = max(0.0, liquid[sid] - kg)
            tot, water = sum(liquid.values()), liquid.get('water', 0.0)
            for sid in list(diss):
                m = c.mass(sid)
                if m <= 0:
                    continue
                if tot > 0 and water > 0.5 * tot:
                    s = S.water_solubility(sid, T)
                    cap = None if s is None else s * water
                elif is_organic(sid):
                    cap = organic_capacity(sid, [(k, v) for k, v in liquid.items() if k != 'water'], T)
                else:
                    cap = None
                if tot <= 0 or (cap is not None and m > cap * (1 + 1e-9)):
                    diss = set(diss) - {sid}
            if diss != c.info.get('dissolved'):
                c.info['dissolved'] = diss
        vol = {sid: m for sid, m in c.masses.items() if S.ledger_phase(sid, c.temperature_K) == 'liquid' and S.boiling_point(sid)
               and sid not in (c.info.get('frozen') or {})}
        if vol and sum(vol.values()) < LIQUID_FLOOR_KG:
            for sid, kg in vol.items():
                c.add(sid, -kg)
                lost[sid] = lost.get(sid, 0.0) + kg

    def idle_piece_s(self):
        """the longest clock piece a bridge allows in an idle wait (None: any) - see LabBackend.advance."""
        ps = [p for p in (getattr(b, 'idle_piece_s', lambda: None)() for b in self.bridges.values()) if p]
        return min(ps) if ps else None

    def idle(self, seconds):
        """The clock moved without fine steps (nothing busy): step the lively containers once, in pieces of at most 60 s."""
        left = float(seconds)
        while left > 1e-9:
            d = min(60.0, left)
            self.step(d)
            left -= d

    # ================================================================ instrument calls (hooks around the agent's invokes)
    def before_invoke(self, iid, cap, args):
        from . import lid_clearance as LC               # a lid / cover does not come down through an item under it
        LC.check(self, iid, cap, args)
        b = self.bridges.get(iid)
        if b is not None:
            b.before_invoke(cap, args)

    def after_invoke(self, iid, cap, args, response):
        b = self.bridges.get(iid)
        if b is not None:
            b.after_invoke(cap, args, response)

    def after_read(self, iid, values):
        """the agent read state slots of iid ({slot: value} it obtained): the bridge may note a reading it took."""
        b = self.bridges.get(iid)
        if b is not None and hasattr(b, 'after_read'):
            return b.after_read(values)
        return None

    # ================================================================ views
    def agent_list(self, key=None):
        out = []
        for c in self.containers.values():
            v = c.agent_view()
            if key is not None:
                loc = c.location
                st = self.station_of(loc)
                if key not in (loc.get('place'), loc.get('instrument'), st):
                    continue
            v['station'] = self.station_of(c.location)
            out.append(v)
        for bath in self.baths.values():
            if key is None or key in (bath.id, self.station_of({'place': bath.id})):
                out.append(bath.agent_row())
        return out

    def snapshot(self):
        """Evaluator view: every container's ledger, the robot, the events."""
        return {'time_s': self.backend.now(), 'containers': {cid: c.evaluator_view() for cid, c in self.containers.items()},
                'robot': self.robot.state(), 'events': list(self.events),
                'baths': {bid: b.evaluator_view() for bid, b in self.baths.items()},
                'reactions': {cid: c.kinetics.report() for cid, c in self.containers.items() if c.kinetics and c.kinetics.templates}}
