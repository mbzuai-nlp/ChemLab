"""Three things that a hand and a gas cannot do in a real laboratory, each a rule of its own.  Without the variable the rules in DEFAULT below
hold; a list names all the rules that shall hold instead:

    export CHEMLAB_STRICT_PHYSICS=all          # or a list: shield,sash,gas; 0: none of them

shield   the hand does not reach through a balance's closed draft shield: scraping, pipetting or pouring onto the pan, opening and closing what
         stands there is refused (DOOR_CLOSED), as picking and placing always is
sash     the hand does not reach through the fume hood's shut sash: every verb on what stands inside is refused (SASH_CLOSED) while the sash is
         open less than HAND_M
gas      gas that comes free in a capped vessel builds up pressure there (Henry's law, ideal gas); past the vessel's rating, or 0.5 bar above
         the room without one, it is a safety event (closed_vessel_overpressure) and the excess escapes.  A cap that is only pushed or laid on
         (a digestion vial's plug, a stopper, a lid) lets gas out by itself: no event.  Without the rule only vessels on a gas line are watched
"""
import os

from . import gas as G
from . import substances as S

ENV = 'CHEMLAB_STRICT_PHYSICS'
DEFAULT = 'shield'            # the rules that hold when the variable is not set ('0' or an empty variable: none)
RULES = ('shield', 'sash', 'gas')
GAS_TIGHT = ('screw_cap', 'crimp', 'snap_cap', 'tube_fitting_cap')
HAND_M = 0.20                 # assumption: the opening a hand with a bottle needs (the sash's working height is 0.457 m)


def asked():
    return {x.strip() for x in os.environ.get(ENV, DEFAULT).split(',') if x.strip()}


def problem():
    """None, or one sentence: the variable names a rule that does not exist (checked when a lab starts)."""
    wrong = asked() - set(RULES) - {'all', '0'}
    return '%s=%s: no rule %s; there are %s, or all' % (ENV, os.environ[ENV], ', '.join(sorted(wrong)), ', '.join(RULES)) if wrong else None


def on(rule):
    return bool(asked() & {rule, 'all'})


def check_hand(world, loc, verb):
    """The robot's hand goes to ``loc`` (a container's location or a free place)."""
    if not asked():
        return
    from .world import WorldError
    for _ in range(8):                                                      # on another container: where that one stands
        under = world.containers.get((loc or {}).get('on') or '')
        if under is None:
            break
        loc = under.location
    loc = loc or {}
    if on('shield') and loc.get('instrument'):
        b = world.bridges.get(loc['instrument'])
        if getattr(b, 'DOOR_SLOTS', None):
            b._check_door(None, verb)
    if on('sash') and not loc.get('robot') and world.in_hood(loc):
        b = world.bridges.get(world.HOOD_IID)
        if b is not None and hasattr(b, 'protects') and b.state()['sash_m'] < HAND_M:
            raise WorldError('SASH_CLOSED', 'the sash of %s stands at %.0f mm: the hand does not reach under it.' % (b.iid, b.state()['sash_m'] * 1e3))


def gas_step(world, c, dt):
    """Pressure in a capped vessel that is on no gas line (those are world/gas.py's)."""
    if c.closure not in GAS_TIGHT or c.cap != 'on' or not G._ledger_gas_mol(c) or on_a_line(world, c.id):
        return
    G.equilibrate(world, c, dt)
    hs = G.headspace(world, c)
    limit = float(c.info.get('pressure_rated') or G.P_ATM + G.OVERPRESSURE_UNRATED_PA)
    if hs['p_pa'] <= limit:
        return
    if not c.info.get('_overpressure_reported'):
        c.info['_overpressure_reported'] = True
        world.event('safety', rule='closed_vessel_overpressure', container=c.id, p_pa=hs['p_pa'], limit_pa=limit)
    have = sum(hs['n_mol'].values())
    out = min(have, (hs['p_pa'] - G.P_ATM) * hs['V_m3'] / (G.R * hs['T_K']))
    for sid, mol in hs['n_mol'].items():
        kg = min(c.mass(sid), out * mol / have * S.molar_mass(sid)) if have > 0 else 0.0
        if kg > 0:
            c.add(sid, -kg)
            c.vented_kg[sid] = c.vented_kg.get(sid, 0.0) + kg


def on_a_line(world, cid):
    net = getattr(world, 'gas', None)
    return net is not None and any(cid in n['vessels'] for n in net.nodes().values())
