"""A person's step at the IKA ElectraSyn 2.0 vial (CHEMLAB_ESYN_ELECTRODES_PERSON=1,
default on).

The plate electrodes are pushed into the vial's lid from its inner side with the lid held in the other hand (IKA operating instructions
06/2018 p.14 'Prepare vial': 'insert electrodes into lid ... attach lid to vial'; positions W / C, p.17-18), and they are pulled out of
it the same way.  That is two hands' work, not the one-armed robot's.  A person does it:

* ``chemlab robot person-electrode-in ELECTRODE VIAL:we``  (or ``VIAL:ce``)   the person lifts the lid off VIAL, pushes ELECTRODE into
  that position of the lid and sets the lid back onto the vial (the electrode then hangs in the vial);
* ``chemlab robot person-electrode-out ELECTRODE PLACE``                     the person lifts the lid, pulls ELECTRODE out of it, sets
  the lid back onto the vial and the electrode down at PLACE.

The vial stands at a place (a pad, its tray) with its lid on, not in the gripper and not in an instrument; the electrode comes from / goes
to a place at the same station.  The lid position's own rule stands (what fits it, one electrode per position).  ``chemlab robot place
ELECTRODE VIAL:we`` by the robot is unchanged (text mode).  The embodied executor records these steps as person steps, not physically
verified (as the Extrahera racks, world/bridges_spe_rack.py), and its scene follows the world.  No verb, no move: nothing goes in or out
by itself."""
import os

from . import bridges as _B
from .world import WorldError

FLAG = os.environ.get('CHEMLAB_ESYN_ELECTRODES_PERSON', '1') == '1'
PERSON_S = 30.0
"""Lab time of one person's step (an assumption, as world/bridges_spe_rack.PERSON_S)."""
VERBS = ('person-electrode-in', 'person-electrode-out')


def _usage(verb):
    return WorldError('USAGE', 'usage: chemlab robot %s ELECTRODE %s' % (verb, 'VIAL:we|ce' if verb == 'person-electrode-in' else 'PLACE'))


def _free_item(world, robot, cid, what):
    c = world.container(cid)
    if robot.holding == cid or c.location.get('robot'):
        raise WorldError('HELD', '%s is in the gripper.' % cid, 'set it down first.')
    return c


def _vial(world, robot, vid):
    """The vial whose lid the person works on: standing at a place, lid on."""
    v = _free_item(world, robot, vid, 'vial')
    if not world.lid_positions(v):
        raise WorldError('NO_LID_POSITIONS', 'the lid of %s holds no electrodes.' % vid)
    if v.location.get('instrument') or v.location.get('on') or not v.location.get('place'):
        raise WorldError('NOT_ON_A_PLACE', '%s is %s: the person works on the lid of a vial that stands at a place (a pad or its tray).' % (
            vid, v.where()), 'set the vial down there first.')
    if not (v.closure and v.cap == 'on'):
        raise WorldError('LID_OFF', 'the lid of %s is off the vial: the person takes the lid from the vial and sets it back onto it.' % vid,
                         '`chemlab robot recap %s` first.' % vid)
    return v


def electrode_in(world, robot, verb, pos, opts):
    if len(pos) != 2 or ':' not in str(pos[1]):
        raise _usage(verb)
    c = _free_item(world, robot, str(pos[0]), 'electrode')
    vid, position = str(pos[1]).split(':', 1)
    v = _vial(world, robot, vid)
    p = world.lid_positions(v).get(position)
    if p is None:
        raise WorldError('UNKNOWN_POSITION', '%s has no lid position %r.' % (vid, position),
                         'its lid positions: %s.' % ', '.join('%s:%s' % (vid, k) for k in sorted(world.lid_positions(v))))
    fits = set(p.get('fits') or ())
    if fits and not (fits & set(c.fits or ())):
        raise WorldError('DOES_NOT_FIT', 'lid position %s of %s takes %s, not %s.' % (
            position, vid, ' / '.join(sorted(fits)).replace('_', ' '), c.info.get('name') or c.id))
    st = world.station_of(v.location)
    if c.location.get('instrument') or c.location.get('on') or not c.location.get('place') or world.station_of(c.location) != st:
        raise WorldError('NOT_AT_STATION', '%s is %s; the person takes it from a place at the %s, where %s stands.' % (c.id, c.where(), st, vid),
                         'set it down there first.')
    loc = {'on': vid, 'position': position}
    other = world.occupant(loc)
    if other is not None:
        raise WorldError('OCCUPIED', 'lid position %s of %s holds %s.' % (position, vid, other.id))
    frm = c.where()
    robot._spend(PERSON_S, verb, {'container': c.id, 'at': '%s:%s' % (vid, position), 'from': frm, 'by': 'person'})
    c.location = loc
    return 'a person lifted the lid of %s, pushed %s (from %s) into lid position %s and set the lid back onto the vial (not the robot)' % (
        vid, c.id, frm, position)


def electrode_out(world, robot, verb, pos, opts):
    if len(pos) != 2:
        raise _usage(verb)
    c = _free_item(world, robot, str(pos[0]), 'electrode')
    vid, position = c.location.get('on'), c.location.get('position')
    under = world.containers.get(vid) if vid else None
    if under is None or position not in world.lid_positions(under):
        raise WorldError('NOT_IN_A_LID', '%s is %s, not in a lid position.' % (c.id, c.where()))
    v = _vial(world, robot, vid)
    loc = world.parse_location(str(pos[1]))
    st = world.station_of(v.location)
    if loc.get('instrument') or loc.get('on') or not loc.get('place') or not loc.get('position') or world.station_of(loc) != st:
        raise WorldError('NOT_AT_STATION', 'the person sets the electrode down at a place position of the %s, where %s stands, not at %s.' % (
            st, vid, pos[1]))
    other = world.occupant(loc)
    if other is not None:
        raise WorldError('OCCUPIED', '%s is taken by %s.' % (pos[1], other.id), 'choose a free position.')
    robot._support_rules(c, loc)
    to = robot._where_text(loc)
    robot._spend(PERSON_S, verb, {'container': c.id, 'at': to, 'from': '%s:%s' % (vid, position), 'by': 'person'})
    c.location = loc
    return 'a person lifted the lid of %s, pulled %s out of lid position %s, set the lid back onto the vial and the electrode down at %s (not the robot)' % (
        vid, c.id, position, to)


HELP = ['  chemlab robot person-electrode-in ELECTRODE VIAL:we|ce   a person pushes a plate electrode into a position of the lid of an '
        'ElectraSyn vial (the vial at a place, lid on; the lid is lifted for it and set back)',
        '  chemlab robot person-electrode-out ELECTRODE PLACE       a person pulls it out of the lid and sets it down at PLACE (same station)']
if FLAG:
    _B.register_robot_verbs({'person-electrode-in': electrode_in, 'person-electrode-out': electrode_out}, HELP)
