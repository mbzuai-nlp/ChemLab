"""A person's step at the Radleys Mya 4 (CHEMLAB_MYA4_PERSON=1, default on).

The Reflux Head RR40402 is bolted over the zones (Mya 4 manual issue 16, 6.7; Component Catalogue p.26-27: 500 x 250 x 70 mm, 8.8 kg,
two securing bolts) and a 50 / 100 mL round-bottom flask does not pass through it: with its reflux tube (RR99918/1) it is angled into
the zone under the fixed head with the zone's reflux insert pulled out, and the insert is seated again (manual p.69).  The robot does
not do that; a person does:

* ``chemlab robot person-load FLASK radleys_mya4:zone_N``   the person takes FLASK where it stands at the Mya 4's station, or from a
  cork ring on the bench (the person carries the flask with its reflux tube over), and sets it into zone N (the
  zone's reflux insert pulled out and seated again);
* ``chemlab robot person-unload FLASK PLACE``             the person takes FLASK out of its zone and sets it down at PLACE (a cork
  ring or the ice bath at the same station).

Only round-bottom flasks, only with the Reflux Head on (without it the robot reaches the zones itself), only at the Mya 4's station.
The zone's own rules stand (which zone takes which flask, the runtime's vessel.configure, a free zone).  The embodied executor records
these steps as person steps, not physically verified (as the Lyovapor chamber), and its scene follows the world.  No verb, no move:
nothing goes in or out by itself."""
import os

from . import bridges as _B
from .world import WorldError

FLAG = os.environ.get('CHEMLAB_MYA4_PERSON', '1') == '1'
IID = 'radleys_mya4'
OTHER_HOSTS = {}
"""other instruments whose positions a person loads with the same two verbs - instrument id ->
(load(world, robot, verb, pos, opts), unload(world, robot, verb, pos, opts)), registered by their own bridge modules (world/
bridges_af4_person.py: the HPLC autosampler that feeds the Wyatt Eclipse).  ``person-load ITEM IID:SLOT`` goes to the target's
instrument, ``person-unload ITEM PLACE`` to the instrument ITEM is in; everything else is the Mya 4's, as before."""
PERSON_S = 30.0
"""Lab time of one person's step: reflux insert out, the flask angled in or out, the insert seated (an assumption)."""
MIX_AFTER_ADDING_S = 30.0       # as robot.MIX_AFTER_ADDING_S: a flask taken off a running stirrer stays suspended this long
CARRY_FROM = ('bench',) if os.environ.get('CHEMLAB_MYA4_PERSON_BENCH', '1') == '1' else ()
"""stations from whose cork rings (pad positions R1, R2) the person also takes a flask for person-load and
carries it, with its reflux tube on, over to the Mya 4 (a real lab: the tube is fitted at the bench, a person carries the flask to the
hood).  CHEMLAB_MYA4_PERSON_BENCH=0: only the Mya 4's own station, as before."""


def _usage(verb):
    return WorldError('USAGE', 'usage: chemlab robot %s FLASK %s' % (verb, 'radleys_mya4:zone_N' if verb == 'person-load' else 'PLACE'))


def _bridge(world):
    br = (getattr(world, 'bridges', None) or {}).get(IID)
    if br is None:
        raise WorldError('NO_INSTRUMENT', 'this lab has no Radleys Mya 4.')
    if not getattr(br, 'head_on', True):
        raise WorldError('NO_REFLUX_HEAD', 'the Reflux Head is off the Mya 4: nothing is in the way, the robot sets vessels into the zones '
                         'and takes them out itself.', '`chemlab robot pick ...` / `chemlab robot place %s:zone_N`.' % IID)
    return br


def _flask(world, robot, cid):
    c = world.container(cid)
    if c.family != 'round_bottom_flask':
        raise WorldError('NOT_A_FLASK', '%s is a %s: the person sets only round-bottom flasks in and out under the Reflux Head.' % (
            cid, c.info.get('name')), 'vials and tubes the robot handles itself.')
    if robot.holding == cid or c.location.get('robot'):
        raise WorldError('HELD', '%s is in the gripper.' % cid, 'set it down at the %s first.' % world.station_of({'instrument': IID}))
    return c


def person_load(world, robot, verb, pos, opts):
    if len(pos) != 2:
        raise _usage(verb)
    _iid = str(pos[1]).split(':', 1)[0]
    if _iid in OTHER_HOSTS:                                             # another instrument's person-load
        return OTHER_HOSTS[_iid][0](world, robot, verb, pos, opts)
    br = _bridge(world)
    c = _flask(world, robot, str(pos[0]))
    loc = world.parse_location(str(pos[1]))
    if loc.get('instrument') != IID or loc.get('slot') not in br.ZONE_SLOTS:
        raise WorldError('NOT_A_ZONE', '%s is not a zone of the Mya 4.' % pos[1], 'the zones are %s:zone_1 ... zone_4.' % IID)
    st = world.station_of({'instrument': IID})
    here = world.station_of(c.location)
    carried = here in CARRY_FROM and c.location.get('position') in ((world.places.get(c.location.get('place')) or {}).get('cork_rings') or ())
    if c.location.get('instrument') or c.location.get('on') or (here != st and not carried):
        raise WorldError('NOT_AT_STATION', '%s is %s; the person takes it from the %s, where the Mya 4 stands%s.' % (
            c.id, c.where(), st, ''.join(', or from a cork ring at the %s' % s for s in CARRY_FROM)),
                         'set it down there first (a cork ring).')
    other = world.occupant(loc)
    if other is not None:
        raise WorldError('OCCUPIED', '%s:%s is taken by %s.' % (IID, loc['slot'], other.id))
    robot._support_rules(c, loc)
    br._person = True
    try:
        br.check_place(c, loc['slot'])
    finally:
        br._person = False
    frm = c.where()
    robot._spend(PERSON_S, verb, {'container': c.id, 'at': '%s:%s' % (IID, loc['slot']), 'from': frm, 'by': 'person'})
    c.location = loc
    note = br.on_place(c, loc['slot']) or ''
    return 'a person set %s from %s into %s:%s (reflux insert pulled and seated again; not the robot)%s' % (
        c.id, frm, IID, loc['slot'], ('; ' + note) if note else '')


def person_unload(world, robot, verb, pos, opts):
    if len(pos) != 2:
        raise _usage(verb)
    _c = world.containers.get(str(pos[0]))
    _iid = (_c.location.get('instrument') if _c is not None else None) or ''
    if _iid in OTHER_HOSTS:                                             # out of another instrument by a person
        return OTHER_HOSTS[_iid][1](world, robot, verb, pos, opts)
    br = _bridge(world)
    c = _flask(world, robot, str(pos[0]))
    slot = c.location.get('slot')
    if c.location.get('instrument') != IID or slot not in br.ZONE_SLOTS:
        raise WorldError('NOT_IN_A_ZONE', '%s is %s, not in a zone of the Mya 4.' % (c.id, c.where()))
    loc = world.parse_location(str(pos[1]))
    st = world.station_of({'instrument': IID})
    if loc.get('instrument') or loc.get('on') or world.station_of(loc) != st:
        raise WorldError('NOT_AT_STATION', 'the person sets the flask down at the %s, beside the Mya 4 (a cork ring or the ice bath), not at %s.' % (
            st, pos[1]))
    other = world.occupant(loc)
    if other is not None:
        raise WorldError('OCCUPIED', '%s is taken by %s.' % (pos[1], other.id), 'choose a free position.')
    robot._support_rules(c, loc)
    br._person = True
    try:
        br.check_remove(c, slot)
    finally:
        br._person = False
    to = robot._where_text(loc)
    robot._spend(PERSON_S, verb, {'container': c.id, 'at': to, 'from': '%s:%s' % (IID, slot), 'by': 'person'})
    br.on_remove(c, slot)
    if c.stirred:
        c.info['mixed_until'] = max(c.info.get('mixed_until', -1.0), world.backend.now() + MIX_AFTER_ADDING_S)
    c.location = loc
    return 'a person took %s out of %s:%s (reflux insert pulled and seated again; not the robot) and set it down at %s' % (c.id, IID, slot, to)


HELP = ['  chemlab robot person-load FLASK radleys_mya4:zone_N   a person sets a round-bottom flask (with its reflux tube) from its cork ring '
        '(at the Mya 4\'s station%s) into a Mya 4 zone under the Reflux Head (the robot cannot: the head is bolted on)'
        % ''.join(' or at the %s' % s for s in CARRY_FROM),
        '  chemlab robot person-unload FLASK PLACE              a person takes it out of its zone to PLACE (cork ring / ice bath, same station)']
if FLAG:
    _B.register_robot_verbs({'person-load': person_load, 'person-unload': person_unload}, HELP)
