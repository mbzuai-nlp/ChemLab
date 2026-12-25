"""Parts the hand moves (CHEMLAB_PART_MOVES=1, default off): world state and robot verbs.

* freezer_m20c (Liebherr LGUex 1500, 3 plain drawers): `chemlab robot open-drawer freezer_m20c:D1` / `close-drawer`.  ``world.part_state`` holds where each
  drawer stands; a pick or place in a shut drawer is refused (50 mm over each drawer's front wall: a hand does not fit, measured in Isaac).
* sonics_vcx750 (stand with the converter clamped round its upper housing, instructions 2-23 step 9): `chemlab robot raise-probe sonics_vcx750` / `lower-probe`.  With the
  probe down the tip stands 33.5 mm over the stand plate, so no vessel goes in or comes out; raised, the probe is out of the liquid and does not sonicate.

No verb, no motion: nothing opens or rises by itself.  The Isaac executor runs these verbs as gestures (chemlab_embodied/part_moves.py).

each behind its own flag, default off:
* CHEMLAB_PINE_HEAD=1  pine_wavevortex10 (Pine WaveVortex 10 RRDE rotator): `chemlab robot raise-probe pine_wavevortex10` / `lower-probe` move the motor unit on its
  support rod (user guide DRU10158 4.4 / 4.5: loosen the lift knob, slide the motor unit to the top of the rod - hold it so it does not fall - tighten the knob; slide it
  down until the tip is in the cell).  The asset's motor_head_joint has 60 mm of travel; raised = 40 mm (the hand pinching the housing passes under the raised window's
  frame up to that height, Isaac + offline).  With the motor unit down the
  shaft end stands 35.5 mm over the friction mat (asset: shaft + tip shroud end at 0.0825 m, the mat at 0.047 m): no RRDE tip goes on or comes off (30 mm + its thread
  travel), no cell beaker goes in or comes out; raised, the tip is above the solution and no acquisition starts.
* CHEMLAB_LYO_CHAMBER=1  buchi_lyovapor_l250_pro: the drying chamber's state (open = acrylic cylinder and cover off, operation manual 7.9.6-7.9.7) is listed by
  `chemlab robot parts`; the embodied scene takes the cylinder and the cover out when it is open (a symbolic step, not physically verified: the hand does not hold a
  0.28 m cylinder) and puts them back when it is closed, so a shelf with the chamber closed is refused by the physics."""
import os
import re

from .world import WorldError
from . import bridges as _B
from . import layout as L

DRAWERS = {'freezer_m20c': ('D1', 'D2', 'D3')}
PINE_HEAD = os.environ.get('CHEMLAB_PINE_HEAD', '1') == '1'
LYO_CHAMBER = os.environ.get('CHEMLAB_LYO_CHAMBER', '1') == '1'
PROBE = {'sonics_vcx750': 'probe', **({'pine_wavevortex10': 'head'} if PINE_HEAD else {})}
DRAWER_OPEN_M = 0.29      # 10 mm short of the model's 0.30 m stop
PROBE_UP_M = 0.075        # 5 mm short of the asset's +80 mm stop
PROBE_UP = {'sonics_vcx750': PROBE_UP_M, 'pine_wavevortex10': 0.040}   # Pine: as high as a hand pinching the motor housing passes under the raised window
if PINE_HEAD and os.environ.get('CHEMLAB_PINE_TRAVEL', '1') == '1':   # gest-2: the asset's travel corrected to 0.13 m (manual Fig. 4-4 photographs, an estimate)
    PROBE_UP['pine_wavevortex10'] = 0.125
# CHEMLAB_OMNIS_HEAD=0 = before: the titration head of the Metrohm OMNIS (OMNIS Titrator product manual 5.5 'Magnetic
# stirrer - Installing the accessories', printed p.42-45): the electrode holder 6.02005.000 with the electrode and the titration tip sits on the 30 cm support
# rod 6.2016.050; its green locking lever pressed, it is slid along the rod by hand and stays where the lever is released; the clamping ring 6.2013.010 under
# it is the lower stop.  The titrator has no drive for it.  `chemlab robot raise-probe metrohm_omnis` / `lower-probe metrohm_omnis` (world part
# 'metrohm_omnis:head': 0 = down on the clamping ring, where the lab's start leaves it over the previous user's beaker).  With the head down the electrode
# (Metrohm dEcotrode Plus 6.00201.300, O 12 mm shaft) ends 11.9 mm and the titration tip (6.1543.200, 151 mm) 14.4 mm over the stirrer plate (the Matterix
# asset variant of 'just above the stirring bar', manual printed p.56): no beaker goes under them or comes out, they stand in the liquid of the
# beaker on the stirrer.  Raised they are above it and no titration starts.
OMNIS_IID = 'metrohm_omnis'
OMNIS_HEAD = os.environ.get('CHEMLAB_OMNIS_HEAD', '1') == '1'
OMNIS_HEAD_UP_M = 0.120          # raised 120 mm up the rod (labelled assumption, the manual says 'the desired height'): the electrode's end then stands 62 mm over
                                 # the rim of a 100 mL beaker on the stirrer and 36 mm over a 250 mL one's (the largest the stirrer takes)
OMNIS_ELECTRODE_END_M = 0.0119   # head down: the electrode's end over the stirrer plate (asset variant: 113 mm under the holder's top, an assumption)
OMNIS_TIP_END_M = 0.0144         # head down: the titration tip's antidiffusion valve over the stirrer plate
OMNIS_SEAT_TOL_M = 0.003         # down = within 3 mm of the clamping ring (a hand lets go within a few mm of where it was going); a head left higher by a
                                 # gesture that stopped short (the executor's measured value) is neither down (no titration) nor raised (no beaker passes)
if OMNIS_HEAD:
    PROBE[OMNIS_IID] = 'head'
    PROBE_UP[OMNIS_IID] = OMNIS_HEAD_UP_M
PINE_SHAFT_END_M = 0.0355  # motor unit down: the shaft end over the friction mat (asset: 0.0825 - 0.047 m)
PINE_THREAD_M = 0.010      # the tip's thread travel onto the shaft (the mount travel; an assumption)
PINE_DIP = os.environ.get('CHEMLAB_PINE_DIP', '1') == '1'
# CHEMLAB_PINE_DIP=0 = before: always down to the support collar: lower-probe stops the motor unit where the
# tip's face is bridges_echem.PINE_IMMERSION_M (7.5 mm, the middle of the guide's 5-10 mm; DRU10158 4.5 step 6 and p. 31: 'no more than half the length
# of the electrode tip', the gap between shaft and tip never under the surface) under the surface of the solution in the cell under the shaft.  No tip,
# no cell or no liquid there, or liquid so shallow that the collar comes first: down to the collar as before.


def _pine_dip_m():
    from . import bridges_echem as BE
    return BE.PINE_IMMERSION_M


def probe_down_m(world, iid):
    """Where lower-probe leaves the part (m over its lowest position)."""
    if not (PINE_HEAD and PINE_DIP and iid == 'pine_wavevortex10'):
        return 0.0
    br = (getattr(world, 'bridges', None) or {}).get(iid)
    tip = br.tip() if br is not None and hasattr(br, 'tip') else None
    cell = br.cell() if br is not None and hasattr(br, 'cell') else None
    if tip is None or cell is None:
        return 0.0
    from . import bridges_echem as BE
    from . import echem as E
    fill = E.fill_height_m(cell)
    if fill <= 0.0:
        return 0.0
    floor = float((cell.info.get('interior') or {}).get('floor_m') or 0.0)
    face_at_collar = PINE_SHAFT_END_M - float(tip.info.get('height_m') or 0.0)      # the tip's face over the mat with the unit on the collar
    up = floor + fill - BE.PINE_IMMERSION_M - face_at_collar
    return round(max(0.0, min(up, 0.4 * PROBE_UP.get(iid, PROBE_UP_M))), 4)
LYOVAPOR = ('buchi_lyovapor_l250_pro',)
OPEN_ENOUGH_M = 0.20
SECONDS = {'open-drawer': 10.0, 'close-drawer': 10.0, 'raise-probe': 20.0, 'lower-probe': 20.0}   # assumptions: a hand's pull; loosen the clamp, move, reseat
# the CHI220 Simple Cell Stand of the Gamry Reference 620 (CH Instruments brochure p.41, drawing 'CHI220 Cell
# Stand': O 6 x 150 mm stainless steel rod on a 150 x 100 mm Teflon plate, O 30 x 40 mm Teflon pedestal under the O 25 x 40 mm glass cell, O 30 mm Teflon cap
# with the electrode holes).  The working, reference and counter electrodes stay mounted in the cap (as in daily use); to change the cell the cap is slid
# up the rod with them (the clamp's thumbscrew loosened, slid, tightened), and slid down onto the cell for a measurement: its plug goes into the cell and the
# electrode tips into the solution.  `chemlab robot raise-top gamry_reference620` / `lower-top`.  Where the electrodes stand is the bridge's business
# (bridges_echem.Reference620Bridge: the cell goes in or out only with the top raised; a complete cell only with the top down).
TOPS = {'gamry_reference620': 'top'}
TOP_UP_M = 0.055          # raised 55 mm up the rod (labelled assumption: in the drawing the clamp has about 59 mm of rod over it with the cap on the cell - the asset's
                          # travel is 57.5 mm, the clamp 2 mm under the rod's end; raised 55 mm the electrode tips stand 21.5 mm over the cell's rim)
SECONDS.update({'raise-top': 15.0, 'lower-top': 15.0})   # assumption: loosen the thumbscrew, slide the cap with its electrodes, tighten


def state(world):
    d = world.__dict__.get('part_state')
    if d is None:
        d = world.part_state = {}
    return d


def value(world, part):
    return float(state(world).get(part, 0.0))


def probe_up(world, iid):
    return value(world, '%s:%s' % (iid, PROBE.get(iid, 'probe'))) >= 0.5 * PROBE_UP.get(iid, PROBE_UP_M)


# ---- L6 storage doors (11-25 doors round; doors start shut) --------------------------------------------------
# Only with a lab inventory's station table (world/lab_stations.py; l6/tools/station_doors.py marks the storage units whose stage has
# hinged doors: asecos Q90 / SL / CS / G90, Liebherr LKv 3910 and LGUex 1500, Dutscher Clearline).  In the L6 stages every such door
# stands shut and a shut door physically blocks what is behind it (the LGUex door held at 0 stops a drawer after 30 mm).
# State: world.part_state['<station>:door'] = how far the doors stand open (degrees; absent = 0 = shut), beside the drawers' state, so
# snapshots carry it.  `chemlab robot open-door UNIT` / `close-door UNIT` (UNIT = the storage station or one of its places), built
# like open-drawer: free hand, the robot at the unit's zone, lab time layout.DURATION_S['open_door' / 'close_door'].  A shut door
# refuses (DOOR_SHUT, factual) every reach behind it: pick / place, any verb on a container standing there, a freezer drawer, the
# valve or regulator of a cylinder in a gas cabinet.  Without a table nothing here runs.
DOOR_OPEN_DEG = 90.0          # a door swung open: 90 degrees, or the joint's own limit when smaller (asecos Q90: 89.5)
DOOR_OPEN_ENOUGH_DEG = 60.0   # assumption: from 60 degrees a hand with a 2.5 L bottle passes the door leaf of a 0.6 m wide door


def _table(world):
    return getattr(world, 'lab_stations', None)


def door_of(world, loc, _depth=0):
    """The storage station (with doors) a location stands in - following containers on containers - or None."""
    T = _table(world)
    if T is None or not T.doors or not loc:
        return None
    if loc.get('on'):
        under = world.containers.get(loc['on'])
        return door_of(world, under.location, _depth + 1) if under is not None and _depth < 20 else None
    return T.door_of_place.get(loc.get('place'))


def door_deg(world, sid):
    return float(state(world).get('%s:door' % sid, 0.0))


def door_open(world, sid):
    return door_deg(world, sid) >= DOOR_OPEN_ENOUGH_DEG


def _door_name(world, sid):
    r = _table(world).stations[sid]
    n = len(r['door'].get('joints') or [])
    return '%s (%s, %s)' % (sid, r.get('model'), 'one hinged door' if n == 1 else '%d hinged doors' % n)


def door_text(world, sid):
    d = door_deg(world, sid)
    n = len(_table(world).stations[sid]['door'].get('joints') or [])
    word = 'door' if n == 1 else 'doors'
    return '%s open (%.0f deg)' % (word, d) if d >= DOOR_OPEN_ENOUGH_DEG else ('%s shut' % word if d <= 0.0 else '%s ajar (%.0f deg)' % (word, d))


def check_door(world, loc, verb, what=None):
    """A reach behind a shut storage door: refused.  Factual, no way out named."""
    sid = door_of(world, loc)
    if sid is None or door_open(world, sid) or os.environ.get('CHEMLAB_PART_WORLD_RULE') == '0':
        return
    n = len(_table(world).stations[sid]['door'].get('joints') or [])
    where = what or ('%s:%s' % (loc.get('place'), loc.get('position')) if loc.get('place') and loc.get('position') else
                     loc.get('place') or 'what stands there')
    raise WorldError('DOOR_SHUT', 'the %s of %s %s shut: the hand does not reach %s behind %s.' % (
        'door' if n == 1 else 'doors', _door_name(world, sid), 'is' if n == 1 else 'are', where, 'it' if n == 1 else 'them'))


def _door_unit(world, arg):
    """open-door / close-door UNIT: a storage station with doors, one of its places, or its 3D unit id."""
    T = _table(world)
    if T is None:
        return None
    if arg in T.doors:
        return arg
    if arg in T.door_of_place:
        return T.door_of_place[arg]
    return next((s for s in T.doors if T.stations[s].get('unit') == arg), None)


def _drawers_out(world, sid):
    """Drawers behind a door that stand out (the freezer's D1-D3, part_moves_world DRAWERS), as [(drawer, metres)]."""
    out = []
    for place in _table(world).stations[sid].get('places') or []:
        for d in DRAWERS.get(place, ()):
            v = value(world, '%s:%s' % (place, d))
            if v > 0.0:
                out.append(('%s:%s' % (place, d), v))
    return out


def _door_verb(world, robot, verb, pos, opts):
    T = _table(world)
    if T is None or not T.doors:
        raise WorldError('NO_DOORS', 'no storage unit of this lab has doors the robot works.')
    if len(pos) != 1:
        raise WorldError('BAD_ARGUMENTS', 'usage: chemlab robot %s UNIT (a storage station with doors: %s)' % (verb, ', '.join(T.doors)))
    sid = _door_unit(world, str(pos[0]))
    if sid is None:
        raise WorldError('NO_DOOR', '%s is not a storage unit with doors in this room.' % pos[0], 'units with doors: %s.' % ', '.join(T.doors))
    places = [p for p in T.stations[sid].get('places') or [] if p in world.places]
    zone = world.station_of({'place': places[0]}) if places else 'storage'
    if zone != robot.station:
        raise WorldError('NOT_AT_STATION', '%s is at the %s; the robot is at the %s.' % (sid, zone, robot.station),
                         '`chemlab robot goto %s` first.' % zone)
    if robot.holding is not None:
        raise WorldError('GRIPPER_FULL', 'the gripper holds %s; this takes the free hand.' % robot.holding)
    d0 = door_deg(world, sid)
    if verb == 'open-door':
        if d0 >= DOOR_OPEN_ENOUGH_DEG:
            raise WorldError('ALREADY_OPEN', 'the %s of %s already stand%s open.' % (
                'door' if len(T.doors[sid].get('joints') or []) == 1 else 'doors', sid, 's' if len(T.doors[sid].get('joints') or []) == 1 else ''))
        goal = min([DOOR_OPEN_DEG] + [float(x) for x in T.doors[sid].get('open_deg') or []])
    else:
        if d0 <= 0.0:
            raise WorldError('ALREADY_SHUT', 'the %s of %s %s already shut.' % (
                'door' if len(T.doors[sid].get('joints') or []) == 1 else 'doors', sid, 'is' if len(T.doors[sid].get('joints') or []) == 1 else 'are'))
        out = _drawers_out(world, sid)
        if out:
            raise WorldError('DRAWER_OUT', 'drawer %s stands %.2f m out: the door does not close over it.' % out[0])
        goal = 0.0
    if getattr(robot, 'spot', None) is not None and robot.spot != sid and sid not in (getattr(robot, '_walk_plan', None) or []):
        robot._walk_plan = list(getattr(robot, '_walk_plan', None) or []) + [sid]   # (a unit named by its 3D id: walk there too)
    robot._spend(L.DURATION_S['open_door' if verb == 'open-door' else 'close_door'], verb, {'part': '%s:door' % sid, 'from_deg': d0, 'to_deg': goal})
    state(world)['%s:door' % sid] = goal
    n = len(T.doors[sid].get('joints') or [])
    if goal:
        return 'the %s of %s swung open %.0f deg' % ('door' if n == 1 else 'doors', _door_name(world, sid), goal)
    return 'the %s of %s shut' % ('door' if n == 1 else 'doors', _door_name(world, sid))


def check_access(world, loc, verb):
    """A pick or place in a drawer: refused when it is shut.  Factual, no way out named."""
    check_door(world, loc, verb)       # L6 doors: a shut storage door first (no table: nothing)
    place, pos = (loc or {}).get('place'), str((loc or {}).get('position') or '')
    if place not in DRAWERS or os.environ.get('CHEMLAB_PART_WORLD_RULE') == '0':   # (=0: test only, what the physics alone says)
        return
    d = pos.split('-', 1)[0]
    if d in DRAWERS[place] and value(world, '%s:%s' % (place, d)) < OPEN_ENOUGH_M:
        raise WorldError('DRAWER_SHUT', 'drawer %s of %s stands %.2f m out: the gap over its front wall is 50 mm, a hand does not fit in.'
                         % (d, place, value(world, '%s:%s' % (place, d))))


def check_vessel(world, iid, c, verb):
    if os.environ.get('CHEMLAB_PART_WORLD_RULE') == '0':
        return
    if not probe_up(world, iid):
        raise WorldError('PROBE_DOWN', 'the probe of %s is down, its tip 33.5 mm over the stand plate: %s does not %s under it.'
                         % (iid, c.id, 'go in' if verb == 'place' else 'come out'))


def check_start(world, iid):
    if probe_up(world, iid):
        raise WorldError('PROBE_RAISED', 'the probe of %s stands raised %.0f mm: its tip is above the vessel, not in the liquid.'
                         % (iid, value(world, '%s:probe' % iid) * 1e3))


def _rule_off():
    return os.environ.get('CHEMLAB_PART_WORLD_RULE') == '0'


def check_pine(world, iid, c, slot, verb):
    """gest-2: the motor unit down - the shaft end 35.5 mm over the mat.  Factual, no way out named."""
    if _rule_off() or probe_up(world, iid):
        return
    h = float(c.info.get('height_m') or 0.0)
    if slot == 'shaft' and h + PINE_THREAD_M > PINE_SHAFT_END_M:
        raise WorldError('HEAD_DOWN', 'the motor unit of %s is down: the shaft end stands %.1f mm over the mat; %s (%.0f mm) and its %.0f mm of thread travel do '
                         'not fit under it.' % (iid, PINE_SHAFT_END_M * 1e3, c.id, h * 1e3, PINE_THREAD_M * 1e3))
    if slot == 'cell':
        br = world.bridges.get(iid)
        tip = br.tip() if br is not None and hasattr(br, 'tip') else None
        gap = PINE_SHAFT_END_M + value(world, '%s:head' % iid) - (float(tip.info.get('height_m') or 0.0) if tip is not None else 0.0)
        if h > gap:
            raise WorldError('HEAD_DOWN', 'the motor unit of %s is down: %s stands %.1f mm over the mat; %s (%.0f mm tall) does not %s under it.'
                             % (iid, 'the tip on the shaft' if tip is not None else 'the shaft end', gap * 1e3, c.id, h * 1e3,
                                'go in' if verb == 'place' else 'come out'))


def _call_refused(code, msg):
    """A refused instrument call (raised in a bridge's before_invoke): the CLI shows it as refused / CODE.  (A WorldError raised there reads 'unexpected/INTERNAL
    ... (WorldError)' with the reason hidden - 11-06; the VCX's PROBE_RAISED above has that form.)"""
    from ..generic import CmdError
    return CmdError('refused', code, msg, side_effects='none (nothing was sent)')


def check_pine_start(world, iid):
    if not _rule_off() and probe_up(world, iid):
        raise _call_refused('HEAD_RAISED', 'the motor unit of %s stands raised %.0f mm: the tip is above the solution, not in it.'
                            % (iid, value(world, '%s:head' % iid) * 1e3))


def _usage(verb):
    what = 'freezer_m20c:D1 | D2 | D3' if 'drawer' in verb else ' | '.join(sorted(PROBE))
    return WorldError('BAD_ARGUMENTS', 'usage: chemlab robot %s %s' % (verb, what))


def _verb(world, robot, verb, pos, opts):
    if len(pos) != 1:
        raise _usage(verb)
    arg = str(pos[0])
    if 'drawer' in verb:
        place, _, d = arg.partition(':')
        if place not in DRAWERS or d not in DRAWERS[place]:
            raise _usage(verb)
        part, goal = '%s:%s' % (place, d), (DRAWER_OPEN_M if verb == 'open-drawer' else 0.0)
        st, text = world.station_of({'place': place, 'position': DRAWERS[place][0] + '-01'}), 'drawer %s of %s' % (d, place)
        done = 'pulled out %.2f m' % goal if goal else 'pushed in'
    else:
        if arg not in PROBE:
            raise _usage(verb)
        part, goal = '%s:%s' % (arg, PROBE[arg]), (PROBE_UP.get(arg, PROBE_UP_M) if verb == 'raise-probe' else probe_down_m(world, arg))
        st, text = world.station_of({'instrument': arg}), ('the probe of %s' % arg if PROBE[arg] == 'probe' else
                                                         'the titration head of %s' % arg if arg == OMNIS_IID else 'the motor unit of %s' % arg)
        on = 'on the stand' if PROBE[arg] == 'probe' else 'on its support rod'
        if verb == 'raise-probe':
            done = 'raised %.0f mm %s' % (goal * 1e3, on)
        elif goal > 0.0:
            done = 'slid down until the tip dips %.1f mm into the solution (the unit stands %.1f mm over the support collar)' % (
                _pine_dip_m() * 1e3, goal * 1e3)
        else:
            done = ('lowered back to its seat' if PROBE[arg] == 'probe' else
                    'slid down onto the clamping ring' if arg == OMNIS_IID else 'slid down to the support collar')
    if st != robot.station:
        raise WorldError('NOT_AT_STATION', '%s is at the %s; the robot is at the %s.' % (text, st, robot.station), '`chemlab robot goto %s` first.' % st)
    if robot.holding is not None:
        raise WorldError('GRIPPER_FULL', 'the gripper holds %s; this takes the free hand.' % robot.holding)
    if 'drawer' in verb:                       # L6 doors: the freezer's drawers stand behind its door (no table: nothing)
        sid = door_of(world, {'place': place})
        if sid is not None and not door_open(world, sid) and os.environ.get('CHEMLAB_PART_WORLD_RULE') != '0':
            raise WorldError('DOOR_SHUT', 'the door of %s is shut: drawer %s stops %s against it.' % (
                _door_name(world, sid), d, '30 mm out' if verb == 'open-drawer' else 'behind it, out of reach'))
    br = (getattr(world, 'bridges', None) or {}).get(arg) if 'drawer' not in verb else None
    if br is not None and hasattr(br, 'check_head'):
        br.check_head(verb)                    # the bridge's facts (a running titration) - WorldError
    robot._spend(SECONDS[verb], verb, {'part': part, 'from_m': value(world, part), 'to_m': goal})
    state(world)[part] = goal
    note = br.head_note(verb) if br is not None and hasattr(br, 'head_note') else ''
    return '%s %s' % (text, done) + ('; ' + note if note else '')


def chamber_open(world, iid):
    """The Lyovapor drying chamber as its runtime has it (None: no such instrument)."""
    br = (getattr(world, 'bridges', None) or {}).get(iid)
    if br is None or not hasattr(br, '_rt'):
        return None
    br._state = None
    return bool(br._rt().get('open'))


def top_raised(world, iid):
    """The cell top of the stand of ``iid`` stands raised on its rod (down = on the cell)."""
    return value(world, '%s:%s' % (iid, TOPS.get(iid, 'top'))) >= 0.5 * TOP_UP_M


def _top_verb(world, robot, verb, pos, opts):
    """raise-top / lower-top <instrument> - the cell top with its mounted electrodes slides on the stand's rod (free hand)."""
    if len(pos) != 1 or str(pos[0]) not in TOPS:
        raise WorldError('BAD_ARGUMENTS', 'usage: chemlab robot %s %s' % (verb, ' | '.join(sorted(TOPS))))
    iid = str(pos[0])
    part = '%s:%s' % (iid, TOPS[iid])
    st = world.station_of({'instrument': iid})
    if st != robot.station:
        raise WorldError('NOT_AT_STATION', 'the cell stand of %s is at the %s; the robot is at the %s.' % (iid, st, robot.station),
                         '`chemlab robot goto %s` first.' % st)
    if robot.holding is not None:
        raise WorldError('GRIPPER_FULL', 'the gripper holds %s; this takes the free hand.' % robot.holding)
    br = world.bridges.get(iid)
    if br is not None and hasattr(br, 'check_top'):
        br.check_top(verb)                     # the bridge's facts: running technique, nothing under the cap (WorldError)
    goal = TOP_UP_M if verb == 'raise-top' else 0.0
    robot._spend(SECONDS[verb], verb, {'part': part, 'from_m': value(world, part), 'to_m': goal})
    state(world)[part] = goal
    note = br.sync() if br is not None and hasattr(br, 'sync') else ''
    if verb == 'raise-top':
        text = 'the cell top of %s slid %.0f mm up the stand\'s rod with its electrodes (their tips over the cell)' % (iid, goal * 1e3)
    else:
        text = 'the cell top of %s slid down the rod onto %s: its plug in the cell, the electrode tips in the cell' % (
            iid, ', '.join(c.id for c in (br.holding('cell') if br is not None else [])) or 'the cell')
    return text + ('; ' + note if note else '')


def _parts(world, robot, verb, pos, opts):
    T = _table(world)
    if T is not None and T.doors:              # L6 doors: every storage door of the room, as anyone in it sees them
        rows = ['%s:door: %s' % (s, door_text(world, s)) for s in T.doors]
        rows += ['%s: %.3f m' % (k, v) for k, v in sorted(state(world).items()) if not k.endswith(':door')]
        if LYO_CHAMBER:
            for iid in LYOVAPOR:
                o = chamber_open(world, iid)
                if o is not None:
                    rows.append('%s:chamber: %s' % (iid, 'open (acrylic cylinder and cover off)' if o else 'closed (acrylic cylinder and cover on)'))
        return '\n'.join(rows)
    rows = ['%s: %.3f m' % (k, v) for k, v in sorted(state(world).items())]
    if LYO_CHAMBER:
        for iid in LYOVAPOR:
            o = chamber_open(world, iid)
            if o is not None:
                rows.append('%s:chamber: %s' % (iid, 'open (acrylic cylinder and cover off)' if o else 'closed (acrylic cylinder and cover on)'))
    return ('\n'.join(rows) if rows else 'every drawer shut, every probe down')


def part_key(scene_part):
    """'freezer_m20c:drawer_1_joint' -> 'freezer_m20c:D1'; 'sonics_vcx750:converter_joint' -> 'sonics_vcx750:probe'."""
    iid, _, j = str(scene_part).partition(':')
    if iid in TOPS:                            # the stand's top joint
        return '%s:%s' % (iid, TOPS[iid])
    if j.startswith('drawer_'):
        return '%s:D%s' % (iid, j.split('_')[1])
    return '%s:%s' % (iid, PROBE.get(iid, 'probe'))


def apply_measured(world, part, value_m):
    """Where the hand really left the part (a gesture that stopped short): the executor's failure effect."""
    state(world)[part] = float(value_m)


# ---- the golds that use these parts (the only golds that change) -----------------------------------------------------------------
def _sub(gold, old, new):
    assert gold.count(old) == 1, old
    return gold.replace(old, new)


def freeze_gold(gold):
    gold = _sub(gold, 'r robot pick $W\nr robot goto storage\nr robot place freezer_m20c\n',
                'r robot goto storage\nr robot open-drawer freezer_m20c:D1\nr robot goto workup\nr robot pick $W\nr robot goto storage\nr robot place freezer_m20c\nr robot close-drawer freezer_m20c:D1\n')
    gold = _sub(gold, 'r call $L chamber.set_open --open true\nr robot pick $W\nr robot goto workup\n',
                'r call $L chamber.set_open --open true\nr robot open-drawer freezer_m20c:D1\nr robot pick $W\nr robot goto workup\n')
    return _sub(gold, 'r call $L process.start\n', 'r call $L process.start\nr robot goto storage\nr robot close-drawer freezer_m20c:D1\nr robot goto workup\n')


def _T(gold):
    return re.search(r'r run sonics_vcx750 time (\d+)s', gold).group(1)


def _A(gold):
    return re.search(r'r run sonics_vcx750 intensity (\d+%)', gold).group(1)


def sonic_gold(gold):
    gold = _sub(gold, 'r robot goto workup\nr robot pick cal_beaker\n', 'r robot goto workup\nr robot raise-probe sonics_vcx750\nr robot pick cal_beaker\n')
    # (the 20 s of the lowering come off the 2 min wait: weighing to start stays as long as it was; the check allows the water 2 mg of evaporation)
    return _sub(gold, 'r robot place sonics_vcx750:vessel\nr run sonics_vcx750 time %(t)ds\nr run sonics_vcx750 intensity %(a)d%%\nr wait 2min\n'.replace('%(t)d', str(_T(gold))).replace('%(a)d%%', _A(gold)),
                'r robot place sonics_vcx750:vessel\nr robot lower-probe sonics_vcx750\nr run sonics_vcx750 time %ss\nr run sonics_vcx750 intensity %s\nr wait 100\n' % (_T(gold), _A(gold)))


def levich_gold(gold):
    """raise the motor unit before the rotator is assembled (user guide 4.4 / 4.5: the tip goes on, then the cell under it), lower it after.
    the unit is lowered right after the cell is set, BEFORE the reference and counter electrodes go into
    the side ports.  This is NOT the order of the Pine user guide: DRU10158 REV 002, 4.5, p. 30 lists 'Mount any other electrodes (reference and
    counter)' as step 4 and 'Carefully slide the motor unit down' as step 5.  The two steps are swapped here because the one-armed robot cannot lower
    the unit with a rod in the cell's front port (the hand that slides the unit holds the shaft / housing from the front)."""
    gold = _sub(gold, 'rq run pine_wavevortex10 power off\n', 'rq run pine_wavevortex10 power off\nrq robot raise-probe pine_wavevortex10\n')
    return _sub(gold, 'rq robot pick $CELL;           rq robot place pine_wavevortex10:cell\n',
                'rq robot pick $CELL;           rq robot place pine_wavevortex10:cell\nrq robot lower-probe pine_wavevortex10\n')


def omnis_gold(gold):
    """the titration head is slid up its support rod before a beaker leaves or reaches the stirrer and down onto the clamping ring
    before the titration (manual 5.5; the 'Placing beaker and stirring bar' figure shows the holder raised)."""
    gold = _sub(gold, 'r robot pick beaker_omnis_previous\n', 'r robot raise-probe $O\nr robot pick beaker_omnis_previous\n')
    gold = _sub(gold, '  rq robot place $O:stirrer\n', '  rq robot place $O:stirrer\n  rq robot lower-probe $O\n')
    return _sub(gold, '  rq robot pick $1\n', '  rq robot raise-probe $O\n  rq robot pick $1\n')


HELP = ['  chemlab robot open-drawer freezer_m20c:D1|D2|D3   pull a freezer drawer out (free hand)',
        '  chemlab robot close-drawer freezer_m20c:D1|D2|D3  push it shut (free hand)',
        '  chemlab robot raise-probe sonics_vcx750           raise the converter and probe on the stand (free hand)',
        '  chemlab robot lower-probe sonics_vcx750           lower it back to its seat (free hand)',
        *(['  chemlab robot raise-probe pine_wavevortex10       slide the motor unit (shaft and tip) up its support rod (free hand)',
           '  chemlab robot lower-probe pine_wavevortex10       slide it back down: until the tip dips 5-10 mm into the solution of the cell under it, else to the support collar (free hand)'] if PINE_HEAD else []),
        *(['  chemlab robot raise-probe metrohm_omnis           slide the titration head (electrode holder with electrode and titration tip) up its support rod (free hand)',
           '  chemlab robot lower-probe metrohm_omnis           slide it down onto the clamping ring: electrode and tip in the beaker on the stirrer (free hand)'] if OMNIS_HEAD else []),
        '  chemlab robot raise-top gamry_reference620        slide the cell top of its CHI220 stand (the electrodes mounted in it) up the rod (free hand)',
        '  chemlab robot lower-top gamry_reference620        slide it down onto the cell on the pedestal: plug in the cell, electrodes in it (free hand)',
        '  chemlab robot parts                               where the drawers and the probe stand' + (', whether the drying chamber is open' if LYO_CHAMBER else '')]
_B.register_robot_verbs({'open-drawer': _verb, 'close-drawer': _verb, 'raise-probe': _verb, 'lower-probe': _verb, 'parts': _parts,
                         'raise-top': _top_verb, 'lower-top': _top_verb}, HELP, read_only=('parts',))
if os.environ.get('CHEMLAB_INVENTORY'):       # L6 doors: the verbs exist only while a lab inventory is switched on (off: as before)
    _B.register_robot_verbs({'open-door': _door_verb, 'close-door': _door_verb}, [
        '  chemlab robot open-door UNIT                      swing the door(s) of a storage unit (cabinet, fridge, freezer) open (free hand)',
        '  chemlab robot close-door UNIT                     swing them shut (free hand); `chemlab robot parts` shows which doors stand open'])


# ---- gest-2: the bridges' questions (flags above) ----------------------------------------------------------------------------------
if PINE_HEAD:
    from . import bridges_echem as _BE

    _pine_place0, _pine_remove0, _pine_invoke0 = _BE.WaveVortex10Bridge.check_place, _BE.WaveVortex10Bridge.check_remove, _BE.WaveVortex10Bridge.before_invoke

    def _pine_place(self, c, slot):
        r = _pine_place0(self, c, slot)
        check_pine(self.world, self.iid, c, slot, 'place')
        return r

    def _pine_remove(self, c, slot):
        r = _pine_remove0(self, c, slot)
        check_pine(self.world, self.iid, c, slot, 'pick')
        return r

    def _pine_invoke(self, cap, args):
        if str(cap) == 'acquisition.start':
            check_pine_start(self.world, self.iid)
        if str(cap) == 'head.set' and not _rule_off():   # (the runtime's head.set moved the scene's head with no hand: hs1)
            raise _call_refused('BY_HAND', 'the motor unit of %s slides on its support rod by hand (the lift knob loosened, the unit held, the knob tightened); '
                                'the rotator has no drive for it.' % self.iid)
        return _pine_invoke0(self, cap, args)

    _BE.WaveVortex10Bridge.check_place, _BE.WaveVortex10Bridge.check_remove, _BE.WaveVortex10Bridge.before_invoke = _pine_place, _pine_remove, _pine_invoke

if LYO_CHAMBER:
    from . import bridges_lyovapor as _BL

    _lyo_need0 = _BL.LyovaporBridge._need_open

    def _lyo_need(self, c, verb):
        if _rule_off():   # (=0: test only, what the physics alone says: the cylinder and cover stand in the scene)
            return None
        return _lyo_need0(self, c, verb)

    _BL.LyovaporBridge._need_open = _lyo_need

if OMNIS_HEAD:   # the OMNIS bridge's questions about its titration head (flag above)
    from . import bridges_props as _BP

    _omn_place0, _omn_remove0, _omn_invoke0, _omn_on_place0 = (_BP.OmnisBridge.check_place, _BP.OmnisBridge.check_remove, _BP.OmnisBridge.before_invoke,
                                                               _BP.OmnisBridge.on_place)

    def _omn_down(self):
        return not _rule_off() and not probe_up(self.world, self.iid)

    def _omn_stands(self):
        v = value(self.world, '%s:head' % self.iid)
        return 'is down on its clamping ring' if v <= OMNIS_SEAT_TOL_M else 'stands %.0f mm over its clamping ring' % (v * 1e3)

    def _omn_place(self, c, slot):
        r = _omn_place0(self, c, slot)
        if slot == _BP.OMNIS_SLOT and _omn_down(self):
            v = value(self.world, '%s:head' % self.iid)
            raise WorldError('HEAD_DOWN', 'the titration head of %s %s: the electrode ends %.1f mm and the titration tip %.1f mm over the stirrer plate; %s '
                             'does not go under them.' % (self.iid, _omn_stands(self), (OMNIS_ELECTRODE_END_M + v) * 1e3, (OMNIS_TIP_END_M + v) * 1e3, c.id))
        return r

    def _omn_remove(self, c, slot):
        r = _omn_remove0(self, c, slot)
        if slot == _BP.OMNIS_SLOT and _omn_down(self):
            v = value(self.world, '%s:head' % self.iid)
            raise WorldError('HEAD_DOWN', 'the titration head of %s %s: the electrode and the titration tip stand inside %s (their ends %.1f mm and %.1f mm '
                             'over the stirrer plate); it does not come out from under them.'
                             % (self.iid, _omn_stands(self), c.id, (OMNIS_ELECTRODE_END_M + v) * 1e3, (OMNIS_TIP_END_M + v) * 1e3))
        return r

    def _omn_invoke(self, cap, args):
        if str(cap) == 'titration.start' and not _rule_off() and value(self.world, '%s:head' % self.iid) > OMNIS_SEAT_TOL_M:
            raise _call_refused('HEAD_RAISED', 'the titration head of %s stands %.0f mm up its support rod, not on its clamping ring: the electrode and the '
                                'titration tip are not down in the liquid.' % (self.iid, value(self.world, '%s:head' % self.iid) * 1e3))
        return _omn_invoke0(self, cap, args)

    def _omn_on_place(self, c, slot):
        r = _omn_on_place0(self, c, slot)
        if slot == _BP.OMNIS_SLOT and isinstance(r, str) and r.startswith('the titration head dips into') and probe_up(self.world, self.iid):
            return '%s stands on the stirrer under the raised titration head (register it: `chemlab run %s connect cell=%s`)' % (c.id, self.iid, c.id)
        return r

    def _omn_check_head(self, verb):
        """The facts a raise-probe / lower-probe meets (the verb above)."""
        if self._running():
            raise WorldError('BUSY', '%s is titrating: the electrode and the titration tip dip into %s.'
                             % (self.iid, ', '.join(c.id for c in self.holding(_BP.OMNIS_SLOT)) or 'the beaker'), 'wait for it to end or stop it.')

    def _omn_head_note(self, verb):
        cs = self.holding(_BP.OMNIS_SLOT)
        if verb == 'lower-probe':
            return ('the electrode and the titration tip stand in %s' % cs[0].id) if cs else 'nothing stands on the stirrer under it'
        return 'the electrode and the titration tip stand %.0f mm over the stirrer plate' % ((OMNIS_ELECTRODE_END_M + value(self.world, '%s:head' % self.iid)) * 1e3)

    _BP.OmnisBridge.check_place, _BP.OmnisBridge.check_remove, _BP.OmnisBridge.before_invoke = _omn_place, _omn_remove, _omn_invoke
    _BP.OmnisBridge.on_place, _BP.OmnisBridge.check_head, _BP.OmnisBridge.head_note = _omn_on_place, _omn_check_head, _omn_head_note
    _BP.OmnisBridge.slots = dict(_BP.OmnisBridge.slots)
    _BP.OmnisBridge.slots[_BP.OMNIS_SLOT] = dict(_BP.OmnisBridge.slots[_BP.OMNIS_SLOT], about=_BP.OmnisBridge.slots[_BP.OMNIS_SLOT]['about'] + (
        '.  The titration head (the electrode holder with the electrode and the titration tip on the support rod; manual 5.5, printed p.43-45: green locking '
        'lever, the clamping ring as the lower stop) is slid by hand: up the rod to change the beaker (`chemlab robot raise-probe %s`), down onto the clamping '
        'ring for a titration (`chemlab robot lower-probe %s`); `chemlab robot parts` shows where it stands' % (OMNIS_IID, OMNIS_IID)))
