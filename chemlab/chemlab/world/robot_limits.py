"""The L6 lab robot's limits: only while a lab inventory is switched on (world.lab_stations is set);
with the switch off nothing here runs.

The robot: a Franka Research 3 arm with the Franka Hand, on an Ewellix LIFTKIT-00-601 lift column, on a Clearpath Ridgeback
omnidirectional base.  Numbers from the products' own sheets (copies of the sheet text
robot_limits/):

* FR3 (Franka datasheet R02212, release 2.6, July 2026): rated payload 3 kg, maximum reach 855 mm, mounting horizontal only.
  The 3 kg includes the end effector.
* Franka Hand (franka.de/franka-hand): weight 730 g.  So the arm carries at most 3.0 - 0.73 = 2.27 kg.
* Clearpath Ridgeback (Ridgeback User Manual, docs.clearpathrobotics.com): max speed 1.1 m/s, max payload 100 kg, 960 x 793 x 311 mm
  (311 mm from serial R100-0111; 296 mm before).  The text robot's speed (layout.ROBOT_SPEED_M_S, 0.5 m/s, CHEMLAB_ROBOT_SPEED_M_S)
  is within it.
* Ewellix LIFTKIT-00-601 (datasheet PUB EL-07022/1-EN, March 2020): stroke 500-900 mm, retracted length stroke/2 + 275 mm,
  attachment plate 1 x 15 mm, push load 1500 N, 80 mm/s.  Chosen stroke 500 mm: column 525-1025 mm, so the arm base stands
  0.311 + 0.015 + 0.525 = 0.851 m to 1.351 m above the floor (assumption: the column stands on the top plate, the arm on its plate).

What the world does with them:
* payload (refusal, physics): ``pick`` of a container whose world mass (vessel + cap + contents, Container.gross_kg) is above the net
  payload is refused PAYLOAD_EXCEEDED; nothing moves.
* reach (report only): every pick / place in the lab records the carried mass and the reach distance from the
  standing point to the target (robot.limits_log), from the lab's reach table ``robot_reach.json`` beside the inventory
  (: instrument primary slot frames and inventory records' settled
  poses, from the layout).  No UNREACHABLE refusal yet: that needs a standing point per target (the base driving along the bench to
  the item), a later step.
"""
import json
import math
from functools import lru_cache
from pathlib import Path

FR3_RATED_PAYLOAD_KG = 3.0
FRANKA_HAND_KG = 0.73
NET_PAYLOAD_KG = round(FR3_RATED_PAYLOAD_KG - FRANKA_HAND_KG, 3)
FR3_REACH_M = 0.855
RIDGEBACK_TOP_M = 0.311
RIDGEBACK_MAX_SPEED_M_S = 1.1
RIDGEBACK_HALF_WIDTH_M = 0.793 / 2
LIFT_STROKE_M = 0.5
LIFT_RETRACTED_M = LIFT_STROKE_M / 2 + 0.275
LIFT_PLATE_M = 0.015
ARM_BASE_Z_M = (RIDGEBACK_TOP_M + LIFT_PLATE_M + LIFT_RETRACTED_M, RIDGEBACK_TOP_M + LIFT_PLATE_M + LIFT_RETRACTED_M + LIFT_STROKE_M)
SOURCES = {
    'FR3': 'Franka Research 3 datasheet R02212 v2.6 (July 2026): rated payload 3 kg, maximum reach 855 mm',
    'hand': 'franka.de/franka-hand: Franka Hand weight 730 g',
    'ridgeback': 'Clearpath Ridgeback User Manual: max speed 1.1 m/s, payload 100 kg, 960 x 793 x 311 mm',
    'lift': 'Ewellix LIFTKIT-00-601, PUB EL-07022/1-EN (March 2020): stroke 500-900 mm, retracted stroke/2 + 275 mm, plate 15 mm'}


def active(world):
    return getattr(world, 'lab_stations', None) is not None


def check_payload(world, c):
    """Refuse (PAYLOAD_EXCEEDED) a pick of c heavier than the arm's net payload; only in an L6 lab world."""
    if not active(world):
        return
    from .world import WorldError
    kg = c.gross_kg()
    if kg > NET_PAYLOAD_KG + 1e-9:
        raise WorldError('PAYLOAD_EXCEEDED', '%s weighs %.2f kg with its contents; the arm carries at most %.2f kg (Franka FR3 rated '
                         'payload 3 kg incl. the 0.73 kg Franka Hand).' % (c.id, kg, NET_PAYLOAD_KG),
                         'leave it where it stands: work from it there, or have a smaller container filled from it.')


@lru_cache(maxsize=8)
def _table(path, _mtime):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def reach_table():
    from .. import lab_inventory as LI
    p = LI.active()
    if not p:
        return {}
    f = Path(p).with_name('robot_reach.json')
    try:
        m = f.stat().st_mtime
    except OSError:
        return {}
    return _table(str(f), m)


def reach_of(world, loc, cid=None):
    """{'dh_m', 'z_m', 'r_min_m', 'within'} of a target (an instrument slot, or a record at its home position), None without data.
    r_min_m: the shortest distance from the arm base to the target over the lift's range (the column set to the best height)."""
    T = reach_table()
    row = None
    if loc.get('instrument'):
        row = (T.get('slots') or {}).get(loc['instrument'])
    elif cid is not None:
        r = (T.get('records') or {}).get(cid)
        if r and r.get('place') == loc.get('place') and (not r.get('position') or r.get('position') == loc.get('position')):
            row = r
    if not row:
        return None
    dh, z = float(row['dh_m']), float(row['z_m'])
    lo, hi = ARM_BASE_Z_M
    dz = 0.0 if lo <= z <= hi else min(abs(z - lo), abs(z - hi))
    r = math.hypot(dh, dz)
    return {'dh_m': round(dh, 3), 'z_m': round(z, 3), 'r_min_m': round(r, 3), 'within': r <= FR3_REACH_M, 'model': T.get('model')}


def record(world, robot, verb, c, loc):
    """Report only: the carried mass and the reach of a pick / place (robot.limits_log); nothing is refused here."""
    if not active(world) or c is None:
        return
    robot.__dict__.setdefault('limits_log', []).append({
        't': world.backend.now(), 'verb': verb, 'container': c.id, 'carried_kg': round(c.gross_kg(), 4), 'at': dict(loc or {}),
        'spot': getattr(robot, 'spot', None), 'reach': reach_of(world, loc or {}, c.id)})
