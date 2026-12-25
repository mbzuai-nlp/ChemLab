"""Robot stations of a real L6 room (opt-in with a lab inventory).

Off unless the world runs on a lab inventory (chemlab/lab_inventory.py: CHEMLAB_INVENTORY, the config names the default inventory)
AND a station table ``robot_stations.json`` stands beside that inventory (made by robot_stations.py from
the room's layout.json).  Without both, nothing here runs and the robot drives between the default lab's stations as before
(layout.STATIONS, DISTANCE_M, travel_s).

With a table:
* the zones stay what they were: ``layout.STATIONS`` (bench, fume_hood, ..., storage) is what a place or an instrument is "at"
  (world.station_of) and the robot works only on what is at its zone (robot._here and the bridges' checks, unchanged);
* under them, the robot stands at one of the room's stations (``robot.spot``): an instrument unit's front, a storage unit's front
  (cabinet, fridge, freezer, shelf, cylinder stand), a working-stock place on a bench, or the zone's default work surfaces
  (``pads_<zone>``: bench_pad, hood_pad, the trays and drawers every chemlab world has; they are not L6 furniture).
  Every place, position and instrument of the lab maps to one station; a place or an instrument the room does not have stands
  at its zone's pads;
* a robot verb that works on something at another station of its zone first walks there (``plan`` / ``walk``): the shortest
  walking path through the room's free floor (the table's distance_m) / the robot speed.  The walk happens when the verb's
  checks have passed (Robot._spend); a refused verb walks nowhere;
* ``goto ZONE`` sets the zone; the robot then walks to the station of each thing it works on there.  ``goto STATION`` (or a
  place / an instrument id) drives there at once (``goto``);
* speed: CHEMLAB_ROBOT_SPEED_M_S, else the table's robot.speed_m_s, else layout.ROBOT_SPEED_M_S (0.5 m/s; no robot model picked
  yet).  No payload or reach refusals.
"""
import json
import os
from functools import lru_cache
from pathlib import Path

from . import layout as L
from .world import WorldError

FILE = 'robot_stations.json'
SPEED_ENV = 'CHEMLAB_ROBOT_SPEED_M_S'
NO_WALK = ('status', 'stations', 'goto', 'look')     # robot verbs that do not work on anything (plus the read-only plugin verbs)


class Table:
    """The room's station table (static: shared, never copied by a snapshot)."""

    def __init__(self, path, data):
        self.path = path
        self.lab = data.get('lab')
        self.stations = data['stations']
        self.order = list(data['order'])
        self._k = {s: i for i, s in enumerate(self.order)}
        self._d = data['distance_m']
        self.places = dict(data.get('places') or {})
        self.instruments = dict(data.get('instruments') or {})
        self.zone_pads = dict(data.get('zone_pads') or {})
        self._speed = (data.get('robot') or {}).get('speed_m_s')
        # 11-25 doors round (l6/tools/station_doors.py, from the stage scan): storage stations whose unit has hinged doors; one door
        # state per unit (world/part_moves_world.py: world.part_state['<station>:door'], shut at the start)
        self.doors = {s: r['door'] for s, r in self.stations.items() if r.get('kind') == 'storage' and r.get('door')}
        self.door_of_place = {p: s for s in self.doors for p in self.stations[s].get('places') or []}

    def __deepcopy__(self, memo):
        return self

    def speed(self):
        v = os.environ.get(SPEED_ENV)
        return float(v) if v else float(self._speed or L.ROBOT_SPEED_M_S)

    def path_m(self, a, b):
        if a == b or a is None or b is None:
            return 0.0
        return float(self._d[self._k[a]][self._k[b]])


def load(inventory):
    """The table beside the world's lab inventory, or None (no lab inventory, or no table beside it)."""
    live = (inventory or {}).get('live') if isinstance(inventory, dict) else None
    if not live or not live.get('inventory'):
        return None
    p = Path(live['inventory']).with_name(FILE)
    try:
        m = p.stat().st_mtime
    except OSError:
        return None
    return _load(str(p), m)


@lru_cache(maxsize=8)
def _load(path, _m):
    return Table(path, json.loads(Path(path).read_text(encoding='utf-8')))


def table(world):
    return getattr(world, 'lab_stations', None)


# ------------------------------------------------------------------------------------------------ where things are
def spot_of(world, loc, _depth=0):
    """The room station of a location (None: no table, or nowhere in the room)."""
    T = table(world)
    if T is None or not loc:
        return None
    if loc.get('robot'):
        return world.robot.spot
    if loc.get('on'):
        under = world.containers.get(loc['on'])
        return spot_of(world, under.location, _depth + 1) if under is not None and _depth < 20 else None
    if loc.get('instrument'):
        iid = loc['instrument']
        return T.instruments.get(iid) or T.zone_pads.get(L.station_of_instrument(iid))
    pid = loc.get('place')
    if pid in T.places:
        return T.places[pid]
    return T.zone_pads.get((world.places.get(pid) or {}).get('station') or L.station_of_place(pid))


def zone_of(world, sid):
    """The zone (layout.STATIONS id) a room station belongs to, as the world has its places and instruments now."""
    r = table(world).stations[sid]
    if r.get('kind') == 'zone_pads':
        return r['zone']
    for pid in r.get('places') or []:
        if pid in world.places:
            return world.places[pid].get('station') or r['zone']
    return L.station_of_instrument(r['model']) if r.get('model') and r.get('kind') == 'instrument' else r['zone']


def _loc_of_token(world, t):
    """What a robot argument names, as a location: a container, a place, an instrument, a gas cylinder (a port id 'X:port' by its
    X).  None for anything else (a volume, a time, a word) and for the container in the gripper."""
    if not isinstance(t, str) or not t:
        return None
    head = t.partition(':')[0]
    c = world.containers.get(head)
    if c is not None:
        return None if c.location.get('robot') else c.location
    if head in world.places:
        return {'place': head}
    pk = (world.__dict__.get('packs') or {}).get(head)      # a consumables pack (world/bridges_packs.py)
    if pk is not None:
        return dict(pk['location'])
    if head in world.bridges or head in (getattr(world.backend, 'instruments', None) or {}):
        return {'instrument': head}
    net = world.__dict__.get('gas')
    cyl = (getattr(net, 'cylinders', None) or {}).get(head) if net is not None else None
    if cyl is not None and getattr(cyl, 'location', None):
        return cyl.location
    drop = net.drop(head) if net is not None and getattr(net, 'drops', None) else None   # round 'pou': a drop regulator, at its instrument
    if drop is not None and drop.serves:
        return {'instrument': drop.serves[0]}
    hc = (getattr(net, 'header_alias', None) or {}).get(head) if net is not None else None   # a header panel (lab 5 S 201), at its cylinder
    if hc is not None and getattr(net.cylinders.get(hc), 'location', None):
        return net.cylinders[hc].location
    T = table(world)                        # 11-25 doors: a storage station by its id (open-door / close-door name the unit)
    r = T.stations.get(head) if T is not None else None
    if r is not None and r.get('kind') == 'storage' and r.get('places') and r['places'][0] in world.places:
        return {'place': r['places'][0]}
    return None


def plan(world, robot, verb, pos, opts, read_only=()):
    """The stations a robot verb works at, in the order its arguments name them, that are in the robot's zone (anything in
    another zone the verb's own check refuses, NOT_AT_STATION).  The robot walks there when the verb's checks have passed."""
    if table(world) is None or verb in NO_WALK or verb in read_only:
        return []
    out = []
    for t in list(pos) + [v for v in (opts or {}).values() if isinstance(v, str)]:
        loc = _loc_of_token(world, t)
        if not loc:
            continue
        try:
            if world.station_of(loc) != robot.station:
                continue
        except Exception:                   # noqa: BLE001 - an argument the verb itself will refuse
            continue
        sid = spot_of(world, loc)
        if sid and sid not in out:
            out.append(sid)
    return out


def walk(robot, sid, why):
    """The robot walks from its station to ``sid`` (lab time = path / speed); logged in robot.walks, not in robot.actions."""
    T = table(robot.world)
    frm = robot.spot
    if T is None or sid is None or sid == frm:
        return 0.0
    m = T.path_m(frm, sid)
    robot.spot = sid
    if m <= 0.0:                            # another station at the same standing point (an instrument in the same hood)
        return 0.0
    s = m / T.speed()
    robot.world.backend.advance(s)
    robot.travel_m = getattr(robot, 'travel_m', 0.0) + m
    robot.__dict__.setdefault('walks', []).append({'t': robot.world.backend.now(), 'from': frm, 'to': sid, 'm': round(m, 3),
                                                   'took_s': s, 'for': why})
    return s


def resolve_goto(world, target):
    """goto TARGET with a table: (zone, station) - a zone gives (zone, None); a room station, a place or an instrument gives the
    station and its zone.  (None, None) when nothing has that name."""
    T = table(world)
    if target in L.STATIONS:
        return target, None
    if target in T.stations:
        return zone_of(world, target), target
    if target in world.places:
        return world.places[target].get('station') or L.station_of_place(target), spot_of(world, {'place': target})
    if target in world.bridges or target in (getattr(world.backend, 'instruments', None) or {}):
        z = L.station_of_instrument(target)
        return (z, spot_of(world, {'instrument': target})) if z in L.STATIONS else (None, None)
    return None, None


def goto(robot, target):
    world = robot.world
    T = table(world)
    zone, sid = resolve_goto(world, target)
    if zone is None:
        raise WorldError('UNKNOWN_STATION', 'no station %r.' % target,
                         'zones: %s; the room\'s stations, places and instruments: chemlab robot stations.' % ', '.join(L.STATIONS))
    if robot.holding:
        robot._carry_rule(world.container(robot.holding), {'station': zone}, 'goto')
    held = (', holding %s' % robot.holding) if robot.holding else ''
    frm_zone, frm = robot.station, robot.spot
    if sid is None:
        robot.station = zone
        return ('at the %s: the robot walks to the station of each thing it works on here (it stands at %s)%s'
                % (zone, frm, held))
    m = T.path_m(frm, sid)
    t = m / T.speed()
    if world.executor is not None:
        robot._physical('goto', [zone], {}, {'from': frm_zone, 'to': zone, 'travel_s': t}, t)
    if t > 0:
        robot._spend(t, 'goto', {'from': frm_zone, 'to': zone, 'station': sid, 'm': round(m, 3)})
        robot.travel_m = getattr(robot, 'travel_m', 0.0) + m
        robot.__dict__.setdefault('walks', []).append({'t': world.backend.now(), 'from': frm, 'to': sid, 'm': round(m, 3), 'took_s': t,
                                                       'for': 'goto'})
    robot.spot = sid
    robot.station = zone
    return 'at %s (the %s; drove %.1f m in %.0f s from %s)%s' % (sid, zone, m, t, frm, held)


# ------------------------------------------------------------------------------------------------ what the agent sees
def stations_view(world, robot):
    """`chemlab robot stations` with a table: the zones, then the room's stations with the walking metres from the robot."""
    T = table(world)
    lines = ['zones (goto ZONE: the robot then walks to the station of each thing it works on in that zone):']
    lines += ['  %-16s %s' % (k, v['about']) for k, v in L.STATIONS.items()]
    lines += ['', 'stations of this room (goto STATION, PLACE or INSTRUMENT drives there now; M = walking metres from where the robot '
                  'stands, at %g m/s):' % T.speed(), '  %-34s %-16s %7s  %s' % ('STATION', 'ZONE', 'M', 'WHAT IS THERE')]
    rows = []
    for sid in T.order:
        r = T.stations[sid]
        if r.get('kind') == 'zone_pads':
            what = 'the %s\'s default work surfaces, trays and drawers (bench_pad, hood_pad, ... of every chemlab lab)' % r['zone']
        elif r.get('kind') == 'instrument':
            what = r['model'] if r.get('chemlab_instrument') else 'another %s unit (not a chemlab instrument here)' % r['model']
        else:
            what = 'places %s' % ', '.join(r.get('places') or [])
        door = None
        if sid in T.doors:                  # 11-25 doors: what anyone in the room sees - the doors stand open or shut
            from . import part_moves_world as PMW
            door = PMW.door_text(world, sid)
            what += '; %s' % door
        m = T.path_m(robot.spot, sid)
        rows.append({'id': sid, 'zone': zone_of(world, sid), 'm': round(m, 1), 'kind': r.get('kind'), 'places': list(r.get('places') or []),
                     'instrument': r.get('chemlab_instrument'), 'what': what})
        if door is not None:
            rows[-1]['door'] = 'open' if PMW.door_open(world, sid) else 'shut'
        lines.append('  %-34s %-16s %7.1f  %s' % (sid, rows[-1]['zone'], m, what))
    lines.append('the robot is at the %s, standing at %s' % (robot.station, robot.spot))
    return {'text': '\n'.join(lines) + '\n', 'json': {'stations': list(L.STATIONS), 'at': robot.station, 'standing_at': robot.spot,
                                                      'speed_m_s': T.speed(), 'room_stations': rows}}


def walk_note(walks):
    if not walks:
        return ''
    m = sum(w['m'] for w in walks)
    s = sum(w['took_s'] for w in walks)
    return '; walked %.1f m first (%s, %.0f s)' % (m, ' -> '.join([walks[0]['from']] + [w['to'] for w in walks]), s)
