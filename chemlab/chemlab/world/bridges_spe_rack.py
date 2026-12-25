"""A person's step at the Biotage Extrahera Classic (CHEMLAB_SPE_RACK_PERSON=1, default on).

The 24-position sample rack (deck position 4) and the collection rack (carousel position A) are loaded into the workstation as a whole,
by hand (Extrahera user manual 414158-M: 'Load the sample plate or rack into position 4 on the working area', collection plates / racks
are loaded 'onto the carousel').  They are SBS-footprint items (85.5 mm on the short side): the robot's hand (80 mm) does not take them,
and under the gantry behind the safety shield it does not work at their tubes.  A person does the loading and unloading:

* ``chemlab robot person-rack-out biotage_extrahera_classic:sample_rack``   (or ``:collection_rack``)  the person unloads the rack: its
  tubes now stand in the 13 mm tube rack on the bench row of the fume hood station, where the robot handles them (pick, place, pipette);
* ``chemlab robot person-rack-in biotage_extrahera_classic:sample_rack``    the person loads it again: the tubes are back in the instrument.

Both need the safety shield (door) open and no run going, as every access to the deck.  The rack's positions keep their names in both
states (``biotage_extrahera_classic:load``, ``:sample_2`` ..., ``:collection`` ...).  While a rack is out its positions are outside the
instrument: the door does not matter for them, and the Extrahera starts no run (world/bridges_sep.ExtraheraBridge).  The embodied
executor records these steps as person steps, not physically verified (as the Mya 4 flask steps, world/bridges_mya4_person.py), and its
scene follows the world.  No verb, no move: no rack goes in or out by itself."""
import os

from . import bridges as _B
from . import bridges_sep as _BS
from . import bridges_selekt as _SB
from .world import WorldError

FLAG = os.environ.get('CHEMLAB_SPE_RACK_PERSON', '1') == '1'
IID = _BS.SPE_IID
PERSON_S = 30.0
"""Lab time of one person's step (an assumption, as world/bridges_mya4_person.PERSON_S)."""
VERBS = ('person-rack-out', 'person-rack-in')


def _parse(world, verb, pos):
    if len(pos) != 1 or ':' not in str(pos[0]):
        raise WorldError('USAGE', 'usage: chemlab robot %s %s:sample_rack | %s:collection_rack' % (verb, IID, IID))
    iid, rack = str(pos[0]).split(':', 1)
    br = (getattr(world, 'bridges', None) or {}).get(IID)
    if iid != IID or br is None:
        raise WorldError('NO_INSTRUMENT', 'this lab has no Biotage Extrahera (%s).' % pos[0])
    if rack not in _BS.SPE_RACKS:
        raise WorldError('NOT_A_RACK', '%s is not a rack of the Extrahera.' % pos[0], 'its racks: %s.' % ', '.join(
            '%s:%s' % (IID, r) for r in _BS.SPE_RACKS))
    return br, rack


def _tubes(br, rack):
    return ['%s (%s)' % (c.id, s) for s in _BS.SPE_RACKS[rack] for c in br.holding(s)]


def rack_out(world, robot, verb, pos, opts):
    if pos and str(pos[0]).split(':', 1)[0] == SELEKT_IID:             # the Selekt's collection racks
        return selekt_rack_out(world, robot, verb, pos, opts)
    if not (FLAG and _BS.SPE_RACK_PERSON):
        raise WorldError('USAGE', 'usage: chemlab robot %s %s:rack_A | rack_B | rack_C PLACE' % (verb, SELEKT_IID))
    br, rack = _parse(world, verb, pos)
    if br.racks.get(rack) == 'out':
        raise WorldError('RACK_OUT', 'the %s of %s is out already (%s).' % (_BS.SPE_RACK_NAMES[rack], IID, _BS.SPE_RACK_OUT_AT))
    br._check_access('the %s stays where it is' % _BS.SPE_RACK_NAMES[rack])
    tubes = _tubes(br, rack)
    robot._spend(PERSON_S, verb, {'rack': '%s:%s' % (IID, rack), 'state': 'out', 'at': _BS.SPE_RACK_OUT_AT, 'tubes': tubes, 'by': 'person'})
    br.racks[rack] = 'out'
    br.note(rack_out=rack, tubes=tubes)
    return 'a person unloaded the %s of %s (not the robot): %s %s' % (
        _BS.SPE_RACK_NAMES[rack], IID, ('its tubes %s now stand' % ', '.join(tubes)) if tubes else 'its positions now are', _BS.SPE_RACK_OUT_AT)


def rack_in(world, robot, verb, pos, opts):
    if pos and str(pos[0]).split(':', 1)[0] == SELEKT_IID:
        return selekt_rack_in(world, robot, verb, pos, opts)
    if not (FLAG and _BS.SPE_RACK_PERSON):
        raise WorldError('USAGE', 'usage: chemlab robot %s %s:rack_A | rack_B | rack_C' % (verb, SELEKT_IID))
    br, rack = _parse(world, verb, pos)
    if br.racks.get(rack) != 'out':
        raise WorldError('RACK_IN', 'the %s of %s is in the instrument.' % (_BS.SPE_RACK_NAMES[rack], IID))
    br._check_access('the %s does not go in now' % _BS.SPE_RACK_NAMES[rack])
    tubes = _tubes(br, rack)
    robot._spend(PERSON_S, verb, {'rack': '%s:%s' % (IID, rack), 'state': 'in', 'at': IID, 'tubes': tubes, 'by': 'person'})
    br.racks[rack] = 'in'
    br.note(rack_in=rack, tubes=tubes)
    return 'a person loaded the %s into %s again (not the robot)%s' % (_BS.SPE_RACK_NAMES[rack], IID, (': ' + ', '.join(tubes)) if tubes else '')


HELP = ['  chemlab robot person-rack-out biotage_extrahera_classic:sample_rack | :collection_rack   a person unloads that rack of the '
        'Extrahera (door open, no run): its tubes stand in the 13 mm tube rack at the fume hood, where the robot handles them',
        '  chemlab robot person-rack-in biotage_extrahera_classic:sample_rack | :collection_rack    a person loads it into the instrument again']


# ================================================================ the Biotage Selekt's collection racks
# The fraction tubes (Chromatography Direct TT-B-13100, 13 x 100 mm) stand in the Selekt's three 416301SP racks on the collection tray, in
# the collection bay under the bay's top (141 mm over the tube rims) with the collector needle 19 mm over them: a 1 mL pipette (Eppendorf
# Research plus, 242 mm + tip) at its working depth in a tube stands through the bay's top, and a 13 mm tube leaves no tilt (seen in the
# simulator).  The racks come off the tray by hand (Selekt user manual P/N 416183 p.12: three racks per tray; p.15:
# racks out only while no run goes); the rack (148 x 108 mm, catalog labware.biotage_selekt_rack_416301sp, not graspable) is no robot item.
# So a person does it, the same way as the Extrahera racks above and the Mya 4 flasks (world/bridges_mya4_person.py):
#   chemlab robot person-rack-out biotage_selekt:rack_A hood_pad:P6   the person lifts rack A off the tray and sets it on the hood worktop at
#                                                                   that position; its tubes stand in it there, the robot works at them
#   chemlab robot person-rack-in biotage_selekt:rack_A                 the person sets it back onto the tray
# The positions keep their names (biotage_selekt:A1 ... A48) in both states, as the Extrahera's; while a rack is out the Selekt starts no
# flow (no fraction would have a tube under it) and the rack stays out of the way of nothing else in the text world (the worktop position is
# checked free when the rack is set down).  CHEMLAB_SELEKT_RACK_PERSON=0: no such verb for the Selekt.  The embodied executor records both
# as person steps, not physically verified, and its scene follows the world (Matterix chemlab_embodied/spe_racks.py).
SELEKT_FLAG = os.environ.get('CHEMLAB_SELEKT_RACK_PERSON', '1') == '1'
SELEKT_IID = 'biotage_selekt'
SELEKT_RACKS = ('rack_A', 'rack_B', 'rack_C')
SELEKT_WORKTOP = ('hood_pad',)
"""Where the person sets a rack down: the hood's worktop positions (the open fractions stay inside the hood)."""


def _selekt(world, verb, pos, n):
    if not SELEKT_FLAG:
        raise WorldError('USAGE', 'usage: chemlab robot %s %s:sample_rack | %s:collection_rack' % (verb, IID, IID))
    if len(pos) != n or ':' not in str(pos[0]):
        raise WorldError('USAGE', 'usage: chemlab robot %s %s:rack_A | rack_B | rack_C%s' % (verb, SELEKT_IID, ' PLACE' if n == 2 else ''))
    br = (getattr(world, 'bridges', None) or {}).get(SELEKT_IID)
    if br is None:
        raise WorldError('NO_INSTRUMENT', 'this lab has no Biotage Selekt (%s).' % pos[0])
    rack = str(pos[0]).split(':', 1)[1]
    if rack not in SELEKT_RACKS:
        raise WorldError('NOT_A_RACK', '%s is not a collection rack of the Selekt.' % pos[0], 'its racks: %s.' % ', '.join(
            '%s:%s' % (SELEKT_IID, r) for r in SELEKT_RACKS))
    if br._running_on():
        raise WorldError('RUNNING', '%s is running a separation: its racks stay on the tray until the run ends (manual p.15).' % SELEKT_IID,
                         'wait for the end of the run (`chemlab run %s status`).' % SELEKT_IID)
    return br, rack


def selekt_racks_out(br):
    """rack -> the worktop location where a person set it (the rack is out), for the racks that are out."""
    return br.__dict__.setdefault('racks_out', {})


def _selekt_tubes(br, rack):
    k = rack[-1]
    return ['%s (%s)' % (c.id, s) for s in ('%s%d' % (k, j) for j in range(1, _SB.RACK_SIZE + 1)) for c in br.holding(s)]


def selekt_rack_out(world, robot, verb, pos, opts):
    br, rack = _selekt(world, verb, pos, 2)
    out = selekt_racks_out(br)
    if rack in out:
        raise WorldError('RACK_OUT', '%s of %s is out already (%s).' % (rack, SELEKT_IID, robot._where_text(out[rack])))
    loc = world.parse_location(str(pos[1]))
    if loc.get('place') not in SELEKT_WORKTOP or not loc.get('position') or world.station_of(loc) != world.station_of({'instrument': SELEKT_IID}):
        raise WorldError('NOT_HERE', 'the person sets the rack down on the hood worktop (%s), not at %s.' % (
            ' / '.join('%s:P1 ... P6' % p for p in SELEKT_WORKTOP), pos[1]))
    other = world.occupant(loc)
    if other is not None or any(v == loc for v in out.values()):
        raise WorldError('OCCUPIED', '%s is taken by %s.' % (pos[1], other.id if other is not None else 'another rack'), 'choose a free position.')
    tubes = _selekt_tubes(br, rack)
    at = robot._where_text(loc)
    robot._spend(PERSON_S, verb, {'rack': '%s:%s' % (SELEKT_IID, rack), 'state': 'out', 'at': at, 'at_location': dict(loc), 'tubes': tubes,
                                  'by': 'person'})
    out[rack] = dict(loc)
    br.note(rack_out=rack, at=dict(loc), tubes=tubes)
    return 'a person lifted %s (Biotage 416301SP) off the collection tray of %s and set it down at %s (not the robot): %s' % (
        rack, SELEKT_IID, at, ('its tubes %s stand in it there' % ', '.join(tubes)) if tubes else 'it holds clean tubes only')


def selekt_rack_in(world, robot, verb, pos, opts):
    br, rack = _selekt(world, verb, pos, 1)
    out = selekt_racks_out(br)
    if rack not in out:
        raise WorldError('RACK_IN', '%s of %s is on the collection tray.' % (rack, SELEKT_IID))
    tubes = _selekt_tubes(br, rack)
    robot._spend(PERSON_S, verb, {'rack': '%s:%s' % (SELEKT_IID, rack), 'state': 'in', 'at': SELEKT_IID, 'from_location': dict(out[rack]),
                                  'tubes': tubes, 'by': 'person'})
    del out[rack]
    br.note(rack_in=rack, tubes=tubes)
    return 'a person set %s back onto the collection tray of %s (not the robot)%s' % (rack, SELEKT_IID, (': ' + ', '.join(tubes)) if tubes else '')


_SELEKT_ORIG = {}


def _wrap_selekt():
    """While a rack is out the Selekt starts no flow (a refused call, as world/part_moves_world's)."""
    cls = _SB.SelektBridge
    if not SELEKT_FLAG or _SELEKT_ORIG:
        return
    _SELEKT_ORIG['before_invoke'] = cls.before_invoke

    def before_invoke(self, cap, args, _o=_SELEKT_ORIG['before_invoke']):
        out = self.__dict__.get('racks_out') or {}
        if out and str(cap) in _SB.CHANNEL_FLOW_CAPS and str(cap) != 'method.configure':
            from ..generic import CmdError
            r = sorted(out)[0]
            raise CmdError('refused', 'RACK_OUT', '%s of %s is off the collection tray (at %s): no fraction would have a tube under it.' % (
                r, self.iid, '%s:%s' % (out[r].get('place'), out[r].get('position'))), side_effects='none (nothing was sent)')
        return _o(self, cap, args)
    cls.before_invoke = before_invoke


_wrap_selekt()
SELEKT_HELP = ['  chemlab robot person-rack-out biotage_selekt:rack_A | rack_B | rack_C PLACE   a person lifts that collection rack of the Selekt off '
               'the tray (no run going) and sets it on the hood worktop at PLACE (hood_pad:P1 ... P6); its tubes keep their positions, the '
               'robot works at them there',
               '  chemlab robot person-rack-in biotage_selekt:rack_A | rack_B | rack_C          a person sets it back onto the collection tray']
if (FLAG and _BS.SPE_RACK_PERSON) or SELEKT_FLAG:
    _B.register_robot_verbs({'person-rack-out': rack_out, 'person-rack-in': rack_in},
                            (HELP if (FLAG and _BS.SPE_RACK_PERSON) else []) + (SELEKT_HELP if SELEKT_FLAG else []))
