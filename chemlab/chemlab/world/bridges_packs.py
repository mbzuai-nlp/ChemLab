"""Consumable packs hand out real containers (L6 design G5; request lab4_consumables_packs).

A pack record of the lab inventory (a record with ``count``: a box of 2 mL vials, a rack of 15 mL tubes, a box of NMR tubes) is a
number of clean, empty containers of one catalog type standing at one place.  The robot takes one out:

    chemlab robot take PACK                 -> holding PACK_k (a clean, empty container of the pack's catalog type)

* the robot is at the pack's station, the gripper is empty, the pack's storage door is open (as for a pick);
* the count goes down by one; at 0 the pack is empty (PACK_EMPTY);
* the new container is an ordinary world container (ledger, cap as the catalog type closes, provenance, waste...).
Only while a lab inventory is switched on (CHEMLAB_INVENTORY at import; world._load_inventory keeps the packs as world.packs only
for a live lab inventory), so with the switch off nothing changes.  `chemlab list --inventory` shows a pack's count as it is now."""
import os

from . import bridges as _B
from .world import WorldError

VERB = 'take'


def take(world, robot, verb, pos, opts):
    from . import layout as L
    if len(pos) != 1:
        raise WorldError('USAGE', 'usage: chemlab robot take PACK (a consumables pack of the lab inventory)')
    packs = getattr(world, 'packs', None) or {}
    pid = str(pos[0])
    p = packs.get(pid)
    if p is None:
        raise WorldError('NOT_A_PACK', '%s is not a consumables pack of this lab.' % pid, '`chemlab list --inventory` lists the packs (a count).')
    if robot.holding is not None:
        raise WorldError('GRIPPER_FULL', 'the gripper already holds %s.' % robot.holding, 'place it first.')
    loc = dict(p['location'])
    st = world.station_of(loc)
    if st != robot.station:
        raise WorldError('NOT_AT_STATION', '%s is at the %s; the robot is at the %s.' % (pid, st, robot.station),
                         '`chemlab robot goto %s` first.' % st)
    if getattr(world, 'lab_stations', None) is not None:
        from . import part_moves_world as _PMW
        _PMW.check_door(world, loc, 'take', what=pid)
    if p['count'] <= 0:
        raise WorldError('PACK_EMPTY', '%s is empty.' % pid)
    p['taken'] = p.get('taken', 0) + 1
    k = p['taken']
    cid = '%s_%d' % (pid, k)
    while cid in world.containers:
        k += 1
        cid = '%s_%d' % (pid, k)
    name = (world.type_info(p['type']) or {}).get('name_en') or p['type']
    robot._spend(L.DURATION_S['pick'], 'pick', {'container': cid, 'from': '%s (pack %s)' % (
        '%s:%s' % (loc.get('place'), loc.get('position')) if loc.get('position') else loc.get('place'), pid)})
    c = world.new_container(cid, p['type'], {'robot': 'gripper', 'from': loc}, label='clean, empty %s' % name)
    c.info['from_pack'] = pid
    robot.holding = cid
    p['count'] -= 1
    return 'holding %s, a clean, empty %s from %s (%d left)' % (cid, name, pid, p['count'])


HELP = ['  chemlab robot take PACK                                 take one clean, empty container (vial, tube) out of a consumables pack']
if os.environ.get('CHEMLAB_INVENTORY'):
    _B.register_robot_verbs({VERB: take}, HELP)
