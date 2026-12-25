"""A person fills a small working bottle from a 2.5 L Winchester where the Winchester stands (L6 lab robot).

A full 2.5 L Winchester (about 2.8-3.5 kg) is more than the arm's net payload (world/robot_limits.py: Franka FR3 3 kg incl. the
0.73 kg Franka Hand).  So in a real lab the Winchester stays in its cabinet and a person decants the day's working amount into a
small bottle the robot can carry (lab practice: solvent working bottles refilled from the stock bottle).  In the L6 labs the robot only handles
the working bottle.

    chemlab robot person-refill BOTTLE --from STOCK --volume 50mL

* STOCK and BOTTLE stand at the same station, the robot is there (it set the bottle down beside the stock).
* The person uncaps both, pours, and recaps what was capped: the pour is the world's pour (the same 2 % scatter of a hand pour as the
  robot's, robot.POUR_REL_SD; the source's free liquid only: NO_LIQUID / ran dry; overflow spills), booked as a transfer from STOCK to
  BOTTLE ('pour', by 'person'), so provenance and the inventory ledger follow it.
* Lab time: uncap + recap of both and the pour (layout.DURATION_S).

Only while a lab inventory is switched on (CHEMLAB_INVENTORY at import), so with the switch off the robot's verbs are as before."""
import os

from . import bridges as _B
from .world import WorldError

VERB = 'person-refill'


def _usage():
    return WorldError('USAGE', 'usage: chemlab robot %s BOTTLE --from STOCK --volume V (e.g. 50mL)' % VERB)


def person_refill(world, robot, verb, pos, opts):
    from . import layout as L
    from . import robot as RB
    if len(pos) != 1 or not opts.get('from') or not opts.get('volume'):
        raise _usage()
    dst = world.container(str(pos[0]))
    src = world.container(str(opts['from']))
    if src.id == dst.id:
        raise WorldError('SAME_CONTAINER', 'cannot fill %s from itself.' % dst.id)
    for c in (src, dst):
        if c.location.get('robot') or c.location.get('instrument') or c.location.get('on'):
            raise WorldError('NOT_STANDING', '%s is %s: the person fills a bottle that stands, from a stock bottle that stands.' % (
                c.id, c.where()), 'set it down at the stock bottle\'s place first.')
        robot._here(c, verb)
        robot._vessel(c, verb)
    if world.station_of(src.location) != world.station_of(dst.location):
        raise WorldError('NOT_AT_STATION', '%s and %s stand at different stations.' % (src.id, dst.id),
                         'set the bottle down beside %s.' % src.id)
    want = RB._volume(opts['volume'])
    have = src.liquid_volume_phase_m3()
    if have <= 0:
        raise WorldError('NO_LIQUID', '%s has no liquid to pour.' % src.id)
    delivered = max(0.0, want * (1.0 + world.rng.gauss(0.0, RB.POUR_REL_SD)))
    go = min(delivered, have)
    caps = {c.id: c.cap for c in (src, dst)}
    parcel = robot._take_liquid(src, go, 'upper')
    secs = (2 * L.DURATION_S['uncap'] + 2 * L.DURATION_S['recap'] + L.DURATION_S['pour_base'] + L.DURATION_S['pour_per_ml'] * go * 1e6)
    robot._spend(secs, 'pour', {'from': src.id, 'to': dst.id, 'asked_m3': want, 'delivered_kg': parcel, 'by': 'person', 'verb': VERB})
    spilled = robot._receive(src, dst, parcel, 'pour', src.temperature_K)
    for c in (src, dst):                     # the person closes what was closed
        c.cap = caps[c.id]
    dst.agent_log.append('a person filled %g mL from %s' % (round(want * 1e6, 3), src.id))
    dst.label = dst.label if dst.label and not dst.label.startswith('clean, empty') else 'filled from %s in this lab' % src.id
    msg = 'a person filled %g mL from %s into %s at %s (both uncapped and recapped; not the robot)' % (
        round(want * 1e6, 3), src.id, dst.id, dst.where())
    if delivered >= have:
        msg += '; %s ran dry' % src.id
    if spilled:
        msg += '; %s overflowed and some liquid spilled' % dst.id
    return msg


HELP = ['  chemlab robot person-refill BOTTLE --from STOCK --volume V   a person fills BOTTLE (standing beside STOCK, at the robot\'s '
        'station) from a stock bottle the robot cannot lift (e.g. a full 2.5 L Winchester)']
if os.environ.get('CHEMLAB_INVENTORY'):
    _B.register_robot_verbs({VERB: person_refill}, HELP)
