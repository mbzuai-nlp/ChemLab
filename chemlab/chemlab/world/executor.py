"""The physical executor under the material world .

The material world (world.py, robot.py) stays the one source of truth.  A physical executor (Isaac / Matterix: the IsaacExecutor
of the Matterix side) runs each robot verb in a physics scene, between the world's validation and the world's effect:

    1. the world validates the verb exactly as in text mode: the same rules, the same refusals, the same messages;
    2. the executor runs it physically: ``executor.execute(world, verb, args, kwargs, plan)`` (``goto``: ``executor.goto(world,
       station)``) and returns an Outcome;
    3. ok: the world applies the verb's effect exactly as in text mode (ledger, location, events, lab time from layout.DURATION_S);
    4. not ok: the world applies what physically happened (``outcome['effect']``, apply_effect below), charges the verb's lab time as
       a failed attempt and raises WorldError(outcome code, outcome message): the agent gets exit 3 (refused - not an invalid
       command), the side-effects line says what changed.

``LabWorld.executor`` is None by default; then nothing in this module runs and the world behaves byte for byte as before.

The plan (what the world resolved before acting; enough to translate the verb without re-parsing argv).  Every plan has 'verb',
'station' (where the robot is), 'holding' (the gripper before the verb) and 'lab_s' (the lab seconds the world charges); a
location is a world location dict ({'place', 'position'} | {'instrument', 'slot'} | {'on': container} | {'robot': 'gripper'}),
``*_text`` its 'PLACE:POS' / 'INSTRUMENT:SLOT' / 'C:top' spelling; amounts in SI (m3, kg):

    goto        from, to (stations), travel_s                                      (the executor's goto(world, station) is called)
    pick        container, type_id, family, from, from_text, on (container it sits on or None), unscrew (a reflux tube)
    place       container, type_id, family, to, to_text   (a reflux tube onto a flask: fit='reflux_tube', flask, flask_at)
    uncap/recap container, at, at_text, closure
    pour        container (= source, held), source, target, target_at, target_text, all, asked_m3, volume_m3 (what the world
                will move, after its pour scatter), kg (the liquid mass that goes), source_liquid_m3
    pipette     container (= source), source, target, source_at, target_at, asked_m3, volume_m3, kg, layer
    swirl       container, held, at, seconds, shaken (a stoppered separatory funnel)
    vent        container, held, at, overpressure_pa
    drain       container (= funnel), funnel, target, target_at, phase, asked, volume_m3, kg, state (two-phase state)
    fit-paper   container (= funnel), funnel, funnel_at, box, membrane, replaces_used (paper)
    fit-needle  container (= syringe, held), syringe, box, box_at, needle_type, needle_length_m, needle_od_m
    remove-needle  container (= syringe, held), syringe, sharps, sharps_at, needle_type, needle_length_m
    scrape      container (= source), source, target, source_at, target_at, mass_kg (asked portion or None), fraction, kg, kind
    plugin verbs (world/bridges.register_robot_verbs: connect, disconnect, valve, regulator, fit-head, remove-head, spot,
                develop, fill-to-mark, calorimeter, feed-line, clamp, unclamp, extract, grind)
                args, kwargs, steps (every robot.actions entry the verb made: {'verb', 'took_s', **detail}), reply (the text-mode
                reply), and the first step's detail keys flattened in (e.g. valve: cylinder, open; connect: a, b, connection;
                fill-to-mark: from, to, mark_m3, delivered_kg; feed-line: pump, into; clamp: instrument; spot: from, to, track,
                volume_m3)

Plugin verbs mix their checks with their effects, so they run differently: the world takes a rollback point
(snapshot.backend_state), runs the verb in text mode, then calls the executor with the plan read from what the verb did; on a
physical failure it rolls the lab back to that point before applying the failure's effect.  On success the world is exactly the
text-mode result, as for the core verbs.

Outcome effect kinds (several keys may be combined; applied in this order):

    {'transfer': {'from': A, 'to': B, 'fraction': f | 'volume_m3': v | 'kg': m, 'layer': 'upper' | 'lower', 'solid': bool}}
            part of the verb's delivery arrived before the failure (a pipette that stopped at stroke k of n: f = (k - 1) / n; a
            scrape after some spoonfuls).  A / B default to the plan's source (else container) and target.  The amount: 'fraction'
            of what the verb was to move (plan volume_m3; for a solid transfer the plan's fraction of the source's solid paste),
            'volume_m3' of the source's liquid (taken as the pipette takes it: the 'layer' of a settled two-phase liquid, default
            the plan's layer, 'lower' for a drain of the lower phase, else upper), or 'kg' of what the verb was to move (scaled by
            plan kg).  'solid' (default: verb scrape) moves the solid with the liquid wetting it, as the spatula does; else liquid.
            Booked as the verb books its delivery (temperatures mix, an overflow spills, an instrument slot is told on_fill); no
            fines carried by the liquid and no hood rule.  A 'transfer' event (partial=True, moved_kg); applied before the
            other kinds, so a spill of the stroke that failed comes after it.
    {'spill': {'container': C, 'fraction': f | 'kg': {sid: kg} | 'volume_m3': v, 'location': LOC}}
            part of C's contents left it (default C: the plan's container) and lies at LOC (default: the floor at the robot's
            station).  A world 'spill' event.
    {'dropped': C | {'container': C, 'location': LOC, 'fraction': f}}
            C fell (default: the held container): it lies at LOC (default: the floor at the station), the gripper is empty; an
            open C loses fraction f (default 1) of its liquid and solid, a capped one nothing.  A 'spill' event (always, with the
            container and its location).
    {'broken': C | {'container': C, 'location': LOC}}
            C broke: it is unusable (info['broken']; later verbs that name it are refused with BROKEN), its contents spill, it
            lies at LOC (default the floor), the gripper is empty.  A 'spill' event (when it held anything) and a 'safety' event
            (rule container_broken).
    {'location': LOC, 'container': C}
            C (default: the plan's container) stands at LOC; the gripper is empty (a misplace, or a pick that left it where it
            was).  LOC: a location dict, 'PLACE:POS' text, or 'floor'.  A taken position or an unknown one: the first free
            position of that place, else the floor.
    {'containers': {C1: SUB, C2: SUB, ...}}   |   {'containers': [{'container': C1, **SUB}, ...]}
            what happened to several containers at once (a failed move that knocked neighbours over, a held bottle that fell
            onto a vial ...).  SUB is a dict of the one-container kinds for that container (no 'container' key needed):
            'spill', 'dropped', 'broken', 'location' as above, and
                'toppled': True | {'location': LOC, 'fraction': f}
                        C tipped over: it lies at LOC (default: where it stood; an unknown or taken LOC as for 'location'),
                        an open C loses fraction f (default 1) of its liquid and solid onto that place, a capped one nothing.
                        A 'spill' event (always, with toppled=True).
            A SUB may also be just the kind's name ('dropped', 'broken', 'toppled').  A kind applies when its key is there
            with any value but None / False (True or {} = its defaults; so do 'spill' / 'dropped' / 'broken' at the top
            level, where every round E1 form keeps its meaning).  Applied after the one-container keys,
            in the order given; ids the world does not know are skipped.  Events of a container that is not the verb's own
            (the plan's container or what the robot held) carry knocked=True.
            fall_effect(world, C, height_m) below gives the SUB of a container that fell: 'broken' for glass and ceramics
            falling at least BREAK_FALL_M (a rigid-body simulator cannot break glass), else 'dropped'.
    {'instrument_call': {'instrument': I, 'capability': CAP, 'arguments': {...}} | [ {...}, ... ]}
            a manual mechanism the hand moved but did not bring to its goal (a door left at 0.062 m of 0.109, a lid at 0.62 rad of
            1.6): the instrument's own scene / route capability records where the part physically is (XPR204E scene.set_door
            --side --opening_m, VD 56 scene.set_door --angle_rad ...), so the runtime and its interlocks see the real state, not the
            commanded one.  I defaults to the hook's instrument (plan 'instrument').  Sent as the robot's caller (the hand is the
            agent's; else the lab operator) through the lab protocol (LabBackend.invoke: the world's before / after_invoke run;
            not the generic service, so the instrument hook is not called again).  A runtime that refuses it changes nothing; the
            side-effects line says so.  An 'instrument_call' event (instrument, capability, arguments, status).
    {'station': S}  (goto) the robot ended at station S (default: it stays where it was).
    None    nothing happened physically: the world stays as it was (a time-out before contact, no IK solution, ...).

Additions of 2026-12-13 (the physics scene is the only truth; the text record can say whatever physically happened):

    LOC may also be {'loose': {'station': S (default: the robot's), 'xyz': [x, y, z], 'surface': 'bench' | 'instrument' |
            'other', 'inside_instrument': IID | None, 'near': 'PLACE:POS' | None, 'note': str, 'near_m': m (optional, the
            distance to 'near'), 'slot': the slot of inside_instrument whose checks apply (optional)}}: C rests at no named place -
            the place loose_<S> (made on first need as the floor; positions L1, L2, ...; reach 'robot') and c.info['rest'] = those
            keys.  Accepted wherever a LOC is ('location', 'dropped' / 'toppled' / 'broken' 'location', the 'containers' SUBs).
            Any other move of C clears info['rest'].  The robot picks from a loose place through its normal checks (with
            inside_instrument: also that bridge's check_remove / check_reach); floor_<S> and loose_<S> are never targets of
            `robot place` (UNKNOWN_LOCATION) and never inside the hood.  `robot look`, `robot look loose_<S>` and `list
            --inventory` show how it rests (rest_text).
    posture 'toppled' and 'dropped' leave C lying on its side (c.info['posture'] = 'lying'); a SUB may say 'posture': 'lying' |
            'upright' ('upright' clears it).  The robot's own successful place sets it upright.  A lying container that is not
            held is refused NOT_UPRIGHT by pour (target), pipette, scrape, drain, uncap, recap and swirl; pick is allowed.
    quiet_if_nothing_lost: True   (in a 'dropped' / 'toppled' spec, a SUB, or next to a top-level 'dropped'): when nothing left
            C, the event is 'knocked_over' (same fields) instead of 'spill'.  Absent: a 'spill' event as before.
    {'facts': [LINE, ...]}   physical facts the executor states about what it saw (a part the instrument's own drive moved back,
            a cap that lies out of reach): nothing is applied; the lines join the reply's side effects as they are.
    instrument_call entries may carry 'principal': 'evaluator': sent through world.before_invoke / backend.evaluator_invoke /
            world.after_invoke (the scene's own read-back), not as the agent or the operator.  Event and line as before.

OK outcomes with side effects.  A verb that reached its goal may still have moved other things (a neighbour knocked
over, the container set down off its pad).  The executor hands them over with ``note_ok_effect(world, effect)`` during
``execute`` / ``goto`` / ``instrument`` (or returns an ok Outcome that carries 'effect'; both are kept, notes first).  run()
keeps them pending on an ok answer and drops the notes on a failure; ``flush_ok_effect(world) -> [lines]`` applies them with
apply_effect after the verb's own text effect (event 'physical' = {'n', 'verb', 'code': 'OK'}; the physical_log record's
'applied' and 'ok_effects'), no lab time, no physical_failure action.  generic.GenericCore._robot calls it once per robot
command (core and plugin verbs) and ends the ok reply with '; physically also: LINE; LINE', or appends that to the side effects
of a later text refusal.  A caller that drives world.robot directly calls flush_ok_effect itself.  The instrument hook applies
an ok call's effects at once (both phases; the record's 'applied', the Outcome's 'applied'); generic adds a note
'physically also: ...' to the command's reply (or to a refusal's side effects).

Every event made here carries ``physical`` = {'n': physical_log index, 'verb', 'code'} so checkers can tell them apart.  The
floor at a station is the place ``floor_<station>`` (positions F1, F2, ... made as needed).  Each executor call is recorded in
``world.robot.physical_log`` ({'n', 't_lab_s', 'verb', 'args', 'kwargs', 'plan', 'outcome', 'sim_s', 'applied'}); the
executor's simulated seconds add up in ``world.robot.physical_sim_s`` (the lab clock keeps layout.DURATION_S).

The instrument hook.  An executor may also have

    instrument(world, iid, phase, request) -> Outcome | dict | None

which the generic service calls around every native operation an agent command sends to an instrument's runtime: `chemlab
call` and `chemlab panel` (invoke), `chemlab write`, `chemlab cancel`, and each native call of a class verb (`chemlab run`,
compile/ctx.Ctx.call; also a class job's cancel).  Reads, `screen` (a look at the display), `describe`, `help`, dry runs and the
lab's own (task / evaluator / other users') calls are not hooked.  Without a world, without an executor or with an executor that has no ``instrument`` method nothing of
this runs and every reply is byte for byte the same as before.

    phase 'before'  the agent's operation is about to reach the runtime.  ok: it is sent.  not ok: it is NOT sent; the outcome's
                    effect is applied (the kinds above: an arm that knocked a beaker over while it reached for a key), no lab time
                    passes, and the command is refused with the outcome's code and message (exit 3; a class verb reports the
                    steps it had done before, as for a refused native call).  An executor that raises: EXECUTOR_ERROR, not sent.
    phase 'after'   the runtime has answered (request['response'] = {'status', 'code', 'operation_id'}); informational: the
                    outcome is only logged (the scene can settle: doors that the runtime moved).  Exceptions are logged too.

    request: {'command': 'run' | 'call' | 'panel' | 'write' | 'cancel'   the agent's command
              'op': 'invoke' | 'write' | 'cancel'                        the native operation
              'instrument': iid, 'capability': the native capability (write: the slot's write_via capability or None;
                            cancel: the operation's capability), 'arguments': its arguments (a copy; write: the write_via
                            capability's arguments, {state_id: value} without one)
              'verb', 'verb_args', 'step'   (run) the class verb (None in a class job's cancel), its parsed arguments {'pos',
                                            'opts', 'raw'} and the plain text of this native step; absent for the other commands
              'query'      (run) True for a read-only native call of the class verb (absent for the other commands)
              'gesture'    (panel) press | turn | ...;  'state_id', 'value' (write);  'operation_id' (cancel)
              'index'      this operation's number within the agent's request (1, 2, ... - a class verb may send several)
              'caller', 'request_id' (the native request id), 'agent_request_id'
              'station', 'holding'        the robot's station and what it holds
              'instrument_station', 'bridged'   the instrument's station (layout) and whether it has a material-world bridge
              't_lab_s'    the lab time}
    Both phases are recorded in ``world.robot.physical_log`` as verb 'instrument' (with 'instrument', 'phase'; 'plan' = request).
"""
import random
import traceback

from .world import WorldError

FLOOR_PREFIX = 'floor_'
FAILED_VERB = 'physical_failure'        # robot.actions entry of a failed attempt (not 'pick', 'pour', ...: checkers read those)
PLAN_CONTAINER_KEYS = ('container', 'source', 'target', 'funnel', 'box', 'flask')


# ================================================================================================ outcome and protocol
class Outcome(dict):
    """{'ok': bool, 'code': str, 'message': str, 'details': dict, 'sim_s': float, 'effect': dict | None} (module doc)."""

    def __init__(self, ok=True, code=None, message='', details=None, sim_s=0.0, effect=None, fix=None):
        super().__init__(ok=bool(ok), code=code or ('OK' if ok else 'PHYSICAL_FAILURE'), message=str(message or ''),
                         details=dict(details or {}), sim_s=float(sim_s or 0.0), effect=effect if effect else None)
        if fix:
            self['fix'] = str(fix)

    @property
    def ok(self):
        return self['ok']

    @classmethod
    def success(cls, sim_s=0.0, details=None, message=''):
        return cls(True, 'OK', message, details, sim_s)

    @classmethod
    def failure(cls, code, message, effect=None, sim_s=0.0, details=None, fix=None):
        return cls(False, code, message, details, sim_s, effect, fix)

    @classmethod
    def coerce(cls, x):
        """An executor's answer as an Outcome: None or True = ok, False = a failure without effect, a dict = its keys."""
        if isinstance(x, Outcome):
            return x
        if x is None or x is True:
            return cls.success()
        if x is False:
            return cls.failure('PHYSICAL_FAILURE', 'the robot could not do it.')
        if isinstance(x, dict):
            return cls(x.get('ok', True), x.get('code'), x.get('message', ''), x.get('details'), x.get('sim_s', 0.0),
                       x.get('effect'), x.get('fix'))
        raise TypeError('an executor returns an Outcome (dict), not %r' % type(x).__name__)


class PhysicalExecutor:
    """The protocol (duck-typed: any object with these two methods will do).  Both return an Outcome (or a dict like one)."""

    def execute(self, world, verb, args, kwargs, plan):
        """Run one validated robot verb physically.  plan: what the world resolved (module doc); args / kwargs: the verb's
        positional arguments and --options as typed."""
        raise NotImplementedError

    def goto(self, world, station):
        """Drive (or teleport) the robot base to the station's stand-off pose; world.robot.station is still the start and
        world.robot.holding what it carries."""
        raise NotImplementedError


# ================================================================================================ the hook (robot.py calls run)
def run(world, robot, verb, args, kwargs, plan, seconds=0.0, rollback=None):
    """The executor call of one validated verb (robot.Robot._physical; plugin verbs through plugin_verb with a rollback point).
    Returns the ok Outcome; on a failure applies its effect, charges ``seconds`` of lab time and raises WorldError.  On ok the
    side effects the executor handed over (note_ok_effect, or the ok Outcome's own 'effect') wait for flush_ok_effect."""
    ex = world.executor
    plan = dict(plan)
    plan.setdefault('verb', verb)
    plan.setdefault('station', robot.station)
    plan.setdefault('holding', robot.holding)
    plan.setdefault('lab_s', float(seconds or 0.0))
    bad = _broken_in(world, plan)
    if bad is not None:
        if rollback is not None:
            _rollback(world, rollback)
        raise WorldError('BROKEN', '%s is broken (%s): it cannot be used.' % (bad.id, (bad.info.get('broken') or {}).get('what', 'it fell')),
                         'use another container (see `chemlab list --inventory`).')
    t_lab = world.backend.now()
    robot.__dict__.pop(OK_NOTE_KEY, None)
    try:
        if verb == 'goto':
            out = ex.goto(world, plan['to'])
        else:
            out = ex.execute(world, verb, list(args), dict(kwargs), plan)
        out = Outcome.coerce(out)
    except Exception as exc:                                                # noqa: BLE001 - an executor crash: the robot did not do it
        out = Outcome.failure('EXECUTOR_ERROR', 'the physical executor failed (%s: %s); the robot did not do it.' % (
            type(exc).__name__, exc), details={'traceback': traceback.format_exc(limit=8)})
    notes = _take_notes(world, robot)
    if not out['ok'] and rollback is not None:
        _rollback(world, rollback)
        robot = world.robot
    log = robot.__dict__.setdefault('physical_log', [])
    rec = {'n': len(log) + 1, 't_lab_s': t_lab, 'verb': verb, 'args': list(args), 'kwargs': dict(kwargs), 'plan': plan,
           'outcome': dict(out), 'sim_s': out['sim_s'], 'applied': None}
    log.append(rec)
    robot.physical_sim_s = getattr(robot, 'physical_sim_s', 0.0) + out['sim_s']
    if out['ok']:
        effects = notes + ([out['effect']] if out.get('effect') else [])
        if effects:                         # applied by flush_ok_effect, after the verb's own text effect
            robot.__dict__.setdefault(OK_PENDING_KEY, []).append({
                'n': rec['n'], 'verb': verb, 'plan': plan, 'effects': effects, 'phys': {'n': rec['n'], 'verb': verb, 'code': 'OK'}})
            rec['ok_effects'] = list(effects)
        return out
    phys = {'n': rec['n'], 'verb': verb, 'code': out['code']}
    applied = apply_effect(world, robot, verb, plan, out.get('effect'), phys)
    rec['applied'] = applied
    if seconds and seconds > 0:
        robot._spend(seconds, FAILED_VERB, {'verb': verb, 'code': out['code'], 'n': rec['n']})
    took = ('the attempt took %.0f s of lab time' % seconds) if seconds and seconds > 0 else 'no lab time passed'
    changed = '%s; %s' % (took, '; '.join(applied) if applied else 'nothing moved')
    raise WorldError(out['code'], out['message'] or 'the robot could not %s.' % verb,
                     out.get('fix') or 'look at what is where (`chemlab robot status`, `chemlab robot look ...`), then try again.',
                     changed=changed)


def _rollback(world, state):
    from .snapshot import backend_restore
    backend_restore(world.backend, state)


# ================================================================================================ ok outcomes with side effects
OK_NOTE_KEY = '_ok_effect_notes'            # robot.__dict__: effects noted (note_ok_effect) during the executor call in flight
OK_PENDING_KEY = '_ok_effect_pending'       # robot.__dict__: effects of verbs that succeeded, waiting for flush_ok_effect
INSTRUMENT_ALSO_KEY = '_instrument_also'    # robot.__dict__: lines of the instrument hook's ok effects (generic: a note on the reply)


def note_ok_effect(world, effect):
    """Called by a physical executor during ``execute`` / ``goto`` / ``instrument``: side effects of a call that will answer ok
    (an effect dict as a failure's 'effect', module doc).  Applied after the verb's own text effect (flush_ok_effect; for the
    instrument hook right after the call).  Dropped when the call answers not ok (the failure's own effect is what happened)."""
    if not effect:
        return
    if not isinstance(effect, dict):
        raise TypeError('an effect is a dict, not %r' % type(effect).__name__)
    world.robot.__dict__.setdefault(OK_NOTE_KEY, []).append(effect)


def _take_notes(world, robot):
    out = []
    for r in (robot, getattr(world, 'robot', None)):
        if r is not None:
            out += r.__dict__.pop(OK_NOTE_KEY, None) or []
    return out


def flush_ok_effect(world):
    """Apply the side effects of the verbs that physically succeeded since the last flush (in order; after the verb's own text
    effect; no lab time, no physical_failure action).  Each physical_log record gets them in 'applied'.  Returns the lines of what
    changed ([] when nothing is pending - always in text mode)."""
    robot = getattr(world, 'robot', None)
    pend = robot.__dict__.pop(OK_PENDING_KEY, None) if robot is not None else None
    if not pend:
        return []
    lines = []
    log = robot.__dict__.get('physical_log') or []
    for p in pend:
        done = []
        for eff in p['effects']:
            done += apply_effect(world, robot, p['verb'], p['plan'], eff, p['phys'])
        rec = next((r for r in reversed(log) if r.get('n') == p['n']), None)
        if rec is not None:
            rec['applied'] = list(rec.get('applied') or []) + done
        lines += done
    return lines


def take_instrument_also(world):
    """The lines of the instrument hook's ok effects since the last call (generic.GenericCore: a 'physically also' note)."""
    robot = getattr(world, 'robot', None)
    return (robot.__dict__.pop(INSTRUMENT_ALSO_KEY, None) or []) if robot is not None else []


def _broken_in(world, plan):
    for k in PLAN_CONTAINER_KEYS:
        cid = plan.get(k)
        c = world.containers.get(cid) if isinstance(cid, str) else None
        if c is not None and c.info.get('broken'):
            return c
    return None


# ================================================================================================ the instrument hook
INSTRUMENT_VERB = 'instrument'          # physical_log verb of the instrument hook's calls


def has_instrument_hook(world):
    ex = getattr(world, 'executor', None) if world is not None else None
    return ex is not None and callable(getattr(ex, 'instrument', None))


def _instrument_station(world, iid):
    try:
        return world.station_of({'instrument': iid})
    except Exception:                                                       # noqa: BLE001 - an instrument the layout does not place
        return None


def run_instrument(world, iid, phase, request):
    """The executor's instrument hook around one native operation of an agent command (module doc).  None when the world's
    executor has no ``instrument`` method.  'before': the ok Outcome, or (not ok) the effect is applied and WorldError raised;
    'after': the Outcome, never raises."""
    if not has_instrument_hook(world):
        return None
    import copy
    ex = world.executor
    robot = world.robot
    req = dict(request)
    if isinstance(req.get('arguments'), (dict, list)):
        req['arguments'] = copy.deepcopy(req['arguments'])
    req['instrument'] = iid
    req.setdefault('station', robot.station)
    req.setdefault('holding', robot.holding)
    req.setdefault('instrument_station', _instrument_station(world, iid))
    req.setdefault('bridged', iid in getattr(world, 'bridges', {}))
    t_lab = world.backend.now()
    req.setdefault('t_lab_s', t_lab)
    robot.__dict__.pop(OK_NOTE_KEY, None)
    try:
        out = Outcome.coerce(ex.instrument(world, iid, phase, req))
    except Exception as exc:                                                # noqa: BLE001 - an executor crash: the robot did not do it
        out = Outcome.failure('EXECUTOR_ERROR', 'the physical executor failed (%s: %s); the robot did not operate %s.' % (
            type(exc).__name__, exc, iid), details={'traceback': traceback.format_exc(limit=8)})
    notes = _take_notes(world, robot)
    log = robot.__dict__.setdefault('physical_log', [])
    rec = {'n': len(log) + 1, 't_lab_s': t_lab, 'verb': INSTRUMENT_VERB, 'instrument': iid, 'phase': phase, 'args': [],
           'kwargs': {}, 'plan': req, 'outcome': dict(out), 'sim_s': out['sim_s'], 'applied': None}
    log.append(rec)
    robot.physical_sim_s = getattr(robot, 'physical_sim_s', 0.0) + out['sim_s']
    plan = {'verb': INSTRUMENT_VERB, 'instrument': iid, 'station': robot.station, 'holding': robot.holding,
            'container': robot.holding, 'caller': req.get('caller')}
    if out['ok']:
        effects = notes + ([out['effect']] if out.get('effect') else [])
        if effects:                         # ok with side effects: applied now; generic adds a 'physically also' note
            phys = {'n': rec['n'], 'verb': INSTRUMENT_VERB, 'code': 'OK', 'instrument': iid, 'phase': phase}
            done = []
            for eff in effects:
                done += apply_effect(world, robot, INSTRUMENT_VERB, plan, eff, phys)
            rec['ok_effects'] = list(effects)
            rec['applied'] = done
            out['applied'] = done
            if done:
                robot.__dict__.setdefault(INSTRUMENT_ALSO_KEY, []).extend(done)
        return out
    if phase != 'before':
        return out
    phys = {'n': rec['n'], 'verb': INSTRUMENT_VERB, 'code': out['code'], 'instrument': iid}
    applied = apply_effect(world, robot, INSTRUMENT_VERB, plan, out.get('effect'), phys)
    rec['applied'] = applied
    changed = 'no lab time passed; %s' % ('; '.join(applied) if applied else 'nothing moved')
    raise WorldError(out['code'], out['message'] or 'the robot could not operate %s.' % iid,
                     out.get('fix') or 'look at what is where (`chemlab robot status`, `chemlab robot look ...`), then try again.',
                     changed=changed)


# ================================================================================================ plugin verbs
def plugin_verb(verb, fn):
    """The registered form of a plugin robot verb (bridges.register_robot_verbs): fn itself when the world has no executor."""
    def run_plugin(world, robot, verb_, pos, opts):
        if getattr(world, 'executor', None) is None:
            return fn(world, robot, verb_, pos, opts)
        return _run_plugin(fn, world, robot, verb_, pos, opts)
    run_plugin.__wrapped__ = fn
    run_plugin.__name__ = getattr(fn, '__name__', 'plugin_verb')
    run_plugin.__doc__ = getattr(fn, '__doc__', None)
    return run_plugin


def _run_plugin(fn, world, robot, verb, pos, opts):
    from .snapshot import backend_state
    station, holding = robot.station, robot.holding
    point = backend_state(world.backend)          # the rollback point: the text-mode effects go again if the executor fails
    n0 = len(robot.actions)
    msg = fn(world, robot, verb, pos, opts)        # its own checks (a WorldError: refused as today, nothing physical ran)
    steps = [dict({'verb': a.get('verb'), 'took_s': a.get('took_s')}, **(a.get('detail') or {})) for a in robot.actions[n0:]]
    plan = {'verb': verb, 'station': station, 'holding': holding, 'args': list(pos), 'kwargs': dict(opts), 'steps': steps,
            'reply': msg, 'lab_s': sum(float(s.get('took_s') or 0.0) for s in steps)}
    for s in steps[:1]:
        for k, v in s.items():
            if k not in ('verb', 'took_s'):
                plan.setdefault(k, v)
    run(world, robot, verb, pos, opts, plan, plan['lab_s'], rollback=point)
    return msg


# ================================================================================================ failure effects
def _station_pad(station):
    from . import layout as L
    for pad, st in L.PADS.items():
        if st == station:
            return pad
    return None


def floor(world, station):
    """The floor at a station (place floor_<station>, made on first need) and a free position on it."""
    pid = FLOOR_PREFIX + str(station).replace(':', '_')
    p = world.places.get(pid)
    if p is None:
        p = world.places[pid] = {'positions': [], 'station': station, 'reach': 'robot',
                                 'about': 'the floor at the %s: what fell from the robot lies here' % station, 'generated': 'floor'}
    for pos in p['positions']:
        if world.occupant({'place': pid, 'position': pos}) is None:
            return {'place': pid, 'position': pos}
    pos = 'F%d' % (len(p['positions']) + 1)
    p['positions'].append(pos)
    return {'place': pid, 'position': pos}


LOOSE_PREFIX = 'loose_'
REST_SURFACES = ('bench', 'instrument', 'other')


def loose(world, station):
    """Where a container rests at a station at no named place or position (on the bench between pads, inside an instrument
    chamber, under something): the place loose_<station> (made on first need, as the floor) and a free position L1, L2, ..."""
    pid = LOOSE_PREFIX + str(station).replace(':', '_')
    p = world.places.get(pid)
    if p is None:
        p = world.places[pid] = {'positions': [], 'station': station, 'reach': 'robot',
                                 'about': 'resting loose at the %s, at no named place' % station, 'generated': 'loose'}
    for pos in p['positions']:
        if world.occupant({'place': pid, 'position': pos}) is None:
            return {'place': pid, 'position': pos}
    pos = 'L%d' % (len(p['positions']) + 1)
    p['positions'].append(pos)
    return {'place': pid, 'position': pos}


def generated_place(world, pid):
    """'floor' / 'loose' for the places this module makes (floor_<station>, loose_<station>), else None."""
    if not isinstance(pid, str) or not pid.startswith((FLOOR_PREFIX, LOOSE_PREFIX)):
        return None
    p = world.places.get(pid) or {}
    if p.get('generated'):
        return p['generated']
    about = str(p.get('about') or '')
    if pid.startswith(FLOOR_PREFIX) and about.startswith('the floor at the '):
        return 'floor'
    if pid.startswith(LOOSE_PREFIX) and about.startswith('resting loose at the '):
        return 'loose'
    return None


def _loose_spec(loc):
    """The {'loose': {...}} form of a location: its spec dict (True / {} = all defaults), else None."""
    if isinstance(loc, dict) and 'loose' in loc and loc['loose'] is not None and loc['loose'] is not False:
        return dict(loc['loose']) if isinstance(loc['loose'], dict) else {}
    return None


def _rest_of(spec):
    """c.info['rest'] from a loose spec: xyz, surface, inside_instrument, near, note (and near_m, slot when given)."""
    xyz = spec.get('xyz')
    surface = spec.get('surface') if spec.get('surface') in REST_SURFACES else ('instrument' if spec.get('inside_instrument') else 'other')
    rest = {'xyz': [float(v) for v in xyz] if isinstance(xyz, (list, tuple)) else None, 'surface': surface,
            'inside_instrument': spec.get('inside_instrument') or None, 'near': spec.get('near') or None,
            'note': str(spec.get('note') or '')}
    for k in ('near_m', 'slot'):
        if spec.get(k) is not None:
            rest[k] = spec[k]
    return rest


def is_loose(world, c):
    """True when container c rests at a loose_<station> place (its info['rest'] says how)."""
    loc = c.location or {}
    return not loc.get('robot') and generated_place(world, loc.get('place')) == 'loose'


def rest_text(world, c):
    """One line of how container c rests at a loose place ('' when it does not): 'rests loose on the bench, 62 mm from
    analysis_pad:P4' / 'lies inside tuttnauer_3870elvd'."""
    if not is_loose(world, c):
        return ''
    r = c.info.get('rest') or {}
    st = (world.places.get(c.location.get('place')) or {}).get('station')
    if r.get('inside_instrument'):
        s = 'lies inside %s' % r['inside_instrument']
    elif r.get('surface') == 'bench':
        s = 'rests loose on the bench'
    elif r.get('surface') == 'instrument':
        s = 'rests loose on an instrument at the %s' % st
    else:
        s = 'rests loose at the %s' % st
    if r.get('near'):
        try:
            s += ', %.0f mm from %s' % (float(r['near_m']) * 1e3, r['near'])
        except (KeyError, TypeError, ValueError):
            s += ', near %s' % r['near']
    if r.get('note'):
        s += ' (%s)' % r['note']
    return s


def posture_text(c):
    """'lies on its side' when container c lies (info['posture']), else ''."""
    return 'lies on its side' if c.info.get('posture') == 'lying' and not c.location.get('robot') else ''


def _text(loc):
    if loc.get('robot'):
        return 'the gripper'
    if loc.get('on'):
        return '%s:%s' % (loc['on'], loc.get('position') or 'top')
    if loc.get('instrument'):
        return '%s:%s' % (loc['instrument'], loc.get('slot'))
    return '%s:%s' % (loc.get('place'), loc.get('position')) if loc.get('position') else str(loc.get('place'))


def resolve_location(world, robot, loc, c):
    """A location an effect names -> a world location where c can stand: free and known, else the first free position of that
    place, else the floor at the robot's station.  'floor' / None: the floor.  {'loose': {...}}: loose(world, its
    'station', default the robot's) - the position c already has there when it rests there already."""
    if loc is None or loc == 'floor' or (isinstance(loc, dict) and loc.get('floor')):
        return floor(world, robot.station)
    ls = _loose_spec(loc)
    if ls is not None:
        st = ls.get('station') or robot.station
        pid = LOOSE_PREFIX + str(st).replace(':', '_')
        here = c.location.get('from') if c.location.get('robot') else c.location
        if (here or {}).get('place') == pid and world.occupant(here) in (None, c):
            return {'place': pid, 'position': here.get('position')}
        return loose(world, st)
    if isinstance(loc, str):
        try:
            loc = world.parse_location(loc)
        except WorldError:
            return floor(world, robot.station)
    loc = dict(loc)
    here = c.location.get('from') if c.location.get('robot') else c.location
    if not loc.get('robot') and _same_place(loc, here or {}):
        return dict(here)                       # it stays (or goes back) where it stood: no check, the world had it there
    if loc.get('robot'):
        return {'robot': 'gripper', 'from': c.location.get('from') if c.location.get('robot') else dict(c.location)}
    if loc.get('on'):
        under = world.containers.get(loc['on'])
        on = {'on': loc['on'], 'position': loc['position']} if loc.get('position') else {'on': loc['on']}
        occ = world.occupant(on)
        return on if under is not None and occ in (None, c) else floor(world, robot.station)
    if loc.get('instrument'):
        b = world.bridges.get(loc['instrument'])
        if b is None or loc.get('slot') not in b.slots or world.occupant(loc) not in (None, c):
            return floor(world, robot.station)
        try:
            b.check_place(c, loc['slot'])
        except WorldError:
            return floor(world, robot.station)
        return {'instrument': loc['instrument'], 'slot': loc['slot']}
    place = loc.get('place')
    p = world.places.get(place)
    if p is None:
        return floor(world, robot.station)
    pos = loc.get('position')
    if pos in p['positions'] and world.occupant({'place': place, 'position': pos}) in (None, c):
        return {'place': place, 'position': pos}
    for q in p['positions']:
        if world.occupant({'place': place, 'position': q}) in (None, c):
            return {'place': place, 'position': q}
    return floor(world, robot.station)


def _same_place(a, b):
    for keys in (('on',), ('instrument', 'slot'), ('place', 'position')):
        if a.get(keys[0]) or b.get(keys[0]):
            return all(a.get(k) == b.get(k) for k in keys)
    return False


def _move(world, robot, c, loc):
    """Container c is now at loc (the instrument it left and the one it lands in are told: on_remove / on_place)."""
    old = dict(c.location)
    same = not old.get('robot') and not loc.get('robot') and _same_place(old, loc)
    if same:
        if robot.holding == c.id and not loc.get('robot'):
            robot.holding = None
        return
    if old.get('instrument') and old['instrument'] in world.bridges:
        try:
            world.bridges[old['instrument']].on_remove(c, old.get('slot'))
        except WorldError:
            pass
    if 'rest' in c.info and not loc.get('robot') and not (old.get('robot') and _same_place(old.get('from') or {}, loc)):
        c.info.pop('rest', None)            # it rests elsewhere now (back where it was picked from: as it rested there)
    c.location = loc
    if loc.get('robot'):
        robot.holding = c.id
    elif robot.holding == c.id:
        robot.holding = None
    if loc.get('instrument'):
        world.bridges[loc['instrument']].on_place(c, loc['slot'])


def _spill_matter(world, c, fraction=None, kg=None, volume_m3=None):
    """Take matter out of c (lost to a spill): a fraction of its liquid and solid, given kg, or a liquid volume.  {sid: kg}."""
    from . import particles as P
    from . import substances as S
    if volume_m3 is not None:
        return c.take_liquid(float(volume_m3))
    liquid, solid, _ = c.phases()
    P.sync(c, solid)
    if kg:
        want = {sid: min(float(v), c.masses.get(sid, 0.0)) for sid, v in dict(kg).items() if S.known(sid)}
    else:
        f = max(0.0, min(1.0, 1.0 if fraction is None else float(fraction)))
        want = {sid: m * f for sid, m in c.masses.items() if S.ledger_phase(sid, c.temperature_K) != 'gas'}
    out = {}
    for sid, m in want.items():
        m = min(m, c.masses.get(sid, 0.0))
        if m > 0:
            c.add(sid, -m)
            out[sid] = m
    P.debit(c, out)
    return out


def _spec(v, key='container'):
    if isinstance(v, dict):
        return dict(v)
    if isinstance(v, str):
        return {key: v}
    return {}


def _target(world, robot, spec, plan):
    cid = spec.get('container') or plan.get('container') or plan.get('holding') or robot.holding
    c = world.containers.get(cid) if isinstance(cid, str) else None
    return c


def _do_spill(world, robot, verb, c, s, phys, extra, done):
    got = _spill_matter(world, c, s.get('fraction'), s.get('kg'), s.get('volume_m3'))
    loc = s.get('location')
    where = resolve_location(world, robot, loc, c) if loc not in (None, 'floor') else floor(world, robot.station)
    world.event('spill', container=c.id, verb=verb, spilled_kg=got, location=where, where=_text(where), physical=phys, **extra)
    done.append('%.3g g spilled from %s onto %s' % (sum(got.values()) * 1e3, c.id, _text(where)))


def _settle(world, robot, c, where, spec):
    """After _move: a {'loose': {...}} location gives c its info['rest'].  Returns ' (how it rests)' or ''."""
    ls = _loose_spec(spec)
    if ls is not None and generated_place(world, where.get('place')) == 'loose':
        c.info['rest'] = _rest_of(ls)
    r = rest_text(world, c) if ls is not None else ''
    return (' (%s)' % r) if r else ''


def _knock_kind(s, got):
    """'spill', or 'knocked_over' when the spec asks for quiet_if_nothing_lost and nothing left the container."""
    return 'knocked_over' if s.get('quiet_if_nothing_lost') and not any(v > 0 for v in (got or {}).values()) else 'spill'


def _do_dropped(world, robot, verb, c, s, phys, extra, done):
    where = resolve_location(world, robot, s.get('location'), c)
    open_ = not (c.closure and c.cap == 'on')
    got = _spill_matter(world, c, s.get('fraction', 1.0)) if open_ and c.masses else {}
    _move(world, robot, c, where)
    how = _settle(world, robot, c, where, s.get('location'))
    c.info['posture'] = 'lying'
    world.event(_knock_kind(s, got), container=c.id, verb=verb, spilled_kg=got, location=dict(where), where=_text(where),
                dropped=True, physical=phys, **extra)
    done.append('%s fell to %s%s%s' % (c.id, _text(where), how, (' and %.3g g of its contents spilled' % (sum(got.values()) * 1e3))
                                       if got else ''))


def _do_broken(world, robot, verb, c, s, phys, extra, done):
    where = resolve_location(world, robot, s.get('location'), c)
    got = _spill_matter(world, c, 1.0) if c.masses else {}
    _move(world, robot, c, where)
    how = _settle(world, robot, c, where, s.get('location'))
    c.info['broken'] = {'t': world.backend.now(), 'verb': verb, 'code': phys.get('code'),
                        'what': 'it broke during %s' % verb}
    if got:
        world.event('spill', container=c.id, verb=verb, spilled_kg=got, location=dict(where), where=_text(where),
                    broken=True, physical=phys, **extra)
    world.event('safety', rule='container_broken', container=c.id, verb=verb, location=dict(where), where=_text(where),
                physical=phys, **extra)
    done.append('%s broke (it lies at %s%s%s)' % (c.id, _text(where), how, ', its contents spilled' if got else ''))


def _do_toppled(world, robot, verb, c, s, phys, extra, done):
    loc = s.get('location')
    if loc is None:
        where = floor(world, robot.station) if c.location.get('robot') else dict(c.location)
    else:
        where = resolve_location(world, robot, loc, c)
    open_ = not (c.closure and c.cap == 'on')
    got = _spill_matter(world, c, s.get('fraction', 1.0)) if open_ and c.masses else {}
    _move(world, robot, c, where)
    how = _settle(world, robot, c, where, loc)
    c.info['posture'] = 'lying'
    world.event(_knock_kind(s, got), container=c.id, verb=verb, spilled_kg=got, location=dict(where), where=_text(where),
                toppled=True, physical=phys, **extra)
    done.append('%s was knocked over (it lies at %s%s%s)' % (c.id, _text(where), how, (', %.3g g of its contents spilled' % (
        sum(got.values()) * 1e3)) if got else ''))


def _do_location(world, robot, c, loc, done):
    if c.info.get('broken'):
        return
    where = resolve_location(world, robot, loc, c)
    before = c.where()
    _move(world, robot, c, where)
    how = _settle(world, robot, c, where, loc)
    done.append(('%s stays at %s%s' % (c.id, before, how)) if c.where() == before else ('%s is at %s%s' % (c.id, c.where(), how)))


def _do_posture(world, robot, verb, c, posture, phys, done):
    """SUB 'posture': 'lying' - c lies on its side where it is; 'upright' - it stands."""
    if posture == 'lying':
        if c.info.get('posture') != 'lying':
            c.info['posture'] = 'lying'
            done.append('%s lies on its side at %s' % (c.id, c.where()))
    elif posture == 'upright':
        if c.info.pop('posture', None) is not None:
            done.append('%s stands upright at %s' % (c.id, c.where()))


SUB_KINDS = ('spill', 'dropped', 'broken', 'toppled', 'location', 'posture')


def _per_container(spec):
    """The 'containers' entry of an effect as [(cid, SUB)] in the order given (module doc)."""
    if not spec:
        return []
    if isinstance(spec, dict):
        items = list(spec.items())
    elif isinstance(spec, (list, tuple)):
        items = [((x or {}).get('container'), x) for x in spec if isinstance(x, dict)]
    else:
        raise TypeError("an effect's 'containers' is a dict {container: effect} or a list, not %r" % type(spec).__name__)
    out = []
    for cid, sub in items:
        if isinstance(sub, str):
            sub = {sub: True}
        elif sub is True:
            sub = {'dropped': True}
        if isinstance(cid, str) and isinstance(sub, dict):
            out.append((cid, {k: v for k, v in sub.items() if k != 'container'}))
    return out


def _sub_spec(v):
    return dict(v) if isinstance(v, dict) else {}


def _given(d, k):
    """A kind is given when its key is there with any value but None / False ({} = all defaults)."""
    return k in d and d[k] is not None and d[k] is not False


def _own(plan, robot):
    return {x for x in (plan.get('container'), plan.get('holding')) if isinstance(x, str)}


def _do_transfer(world, robot, verb, plan, s, phys, done):
    from . import particles as P
    from . import workup as WU
    src = world.containers.get(s.get('from') or plan.get('source') or plan.get('container'))
    dst = world.containers.get(s.get('to') or plan.get('target'))
    if src is None or dst is None or src is dst or src.info.get('broken') or dst.info.get('broken'):
        return
    solid = bool(s.get('solid', verb == 'scrape'))
    plan_kg = plan.get('kg')
    if 'fraction' in s:
        f = float(s['fraction'])
    elif 'kg' in s and plan_kg:
        f = float(s['kg']) / float(plan_kg)
    else:
        f = None
    n_ev = len(world.events)
    if solid:
        liquid, sol, _ = src.phases()
        r = (f if f is not None else 0.0) * float(plan.get('fraction') if plan.get('fraction') is not None else 1.0)
        r = max(0.0, min(1.0, r))
        if not sol or r <= 0:
            return
        P.sync(src, sol)
        parcel = WU.take_fraction(src, sol, r)
        classes = P.debit(src, parcel)
        f_liq = 1.0 if WU._volume(liquid) > 0 else 0.0
        for sid, kg in WU.take_fraction(src, liquid, f_liq * r).items():
            parcel[sid] = parcel.get(sid, 0.0) + kg
    else:
        if s.get('volume_m3') is not None:
            v = float(s['volume_m3'])
        elif f is not None and plan.get('volume_m3'):
            v = f * float(plan['volume_m3'])
        else:
            return
        v = max(0.0, min(v, src.liquid_volume_phase_m3()))
        if v <= 0:
            return
        layer = s.get('layer') or plan.get('layer') or ('lower' if plan.get('phase') == 'lower' else 'upper')
        parcel, classes = robot._take_liquid(src, v, layer), None
    T_parcel = src.temperature_K
    robot._receive(src, dst, parcel, verb, T_parcel, classes)
    for e in world.events[n_ev:]:
        e.setdefault('physical', phys)
    world.event('transfer', container=src.id, to=dst.id, verb=verb, moved_kg=dict(parcel), partial=True, physical=phys)
    g = sum(parcel.values()) * 1e3
    dst.agent_log.append('%s: about %.3g g from %s arrived before the robot stopped' % (verb, g, src.id))
    if dst.label.startswith('clean, empty'):
        dst.label = 'mixture made in this lab' if not solid else 'solid made in this lab'
    if dst.location.get('instrument') and dst.location['instrument'] in world.bridges:
        try:
            world.bridges[dst.location['instrument']].on_fill(dst, dst.location.get('slot'))
        except WorldError:
            pass
    done.append('%.3g g went from %s into %s before the robot stopped' % (g, src.id, dst.id))


def _calls(spec):
    if not spec:
        return []
    if isinstance(spec, dict):
        return [spec]
    if isinstance(spec, (list, tuple)):
        return [x for x in spec if isinstance(x, dict)]
    raise TypeError("an effect's 'instrument_call' is a dict or a list of dicts, not %r" % type(spec).__name__)


def _do_instrument_call(world, robot, verb, plan, call, phys, done):
    b = world.backend
    iid = call.get('instrument') or plan.get('instrument')
    cap = call.get('capability')
    if not iid or not cap or iid not in getattr(b, 'instruments', {}):
        return
    args = dict(call.get('arguments') or {})
    caller = plan.get('caller') if plan.get('caller') in (getattr(b, 'callers', None) or []) else None
    rid = 'physical-%s-%s' % (phys.get('n'), len(done))
    try:
        if call.get('principal') == 'evaluator':   # the scene's own read-back (as chemlab_embodied/scene_readback.record)
            world.before_invoke(iid, cap, args)
            r = b.evaluator_invoke(iid, cap, args, rid) or {}
            world.after_invoke(iid, cap, args, r)
        elif caller is not None:
            r = b.invoke(caller, iid, cap, args, rid)
        else:                                       # no agent caller known: the lab operator's session
            from ..labbackend import OPERATOR
            world.before_invoke(iid, cap, args)
            r = b._invoke_raw(b.instruments[iid], OPERATOR, cap, args, rid)
            world.after_invoke(iid, cap, args, r)
    except Exception as exc:                        # noqa: BLE001 - a runtime that raises: nothing recorded
        r = {'status': 'failed', 'error': {'code': type(exc).__name__, 'message': str(exc)}}
    status = (r or {}).get('status')
    world.event('instrument_call', instrument=iid, capability=cap, arguments=args, status=status,
                code=((r or {}).get('error') or {}).get('code'), verb=verb, physical=phys)
    if status in ('succeeded', 'accepted', 'running'):
        done.append('%s records where the hand left it (%s %s)' % (iid, cap, ', '.join('%s=%s' % kv for kv in sorted(args.items()))))
    else:
        done.append('%s did not take %s (%s)' % (iid, cap, ((r or {}).get('error') or {}).get('code') or status))


def apply_effect(world, robot, verb, plan, effect, phys):
    """Apply what physically happened (module doc); returns the list of what changed (text, for the reply's side effects)."""
    done = []
    if not effect:
        return done
    if not isinstance(effect, dict):
        raise TypeError('an outcome effect is a dict, not %r' % type(effect).__name__)
    if effect.get('part_state'):             # the part stands where the hand left it
        from . import part_moves_world as _PMW
        ps_ = effect['part_state']
        _PMW.apply_measured(world, _PMW.part_key(ps_['part']), ps_['value_m'])
        done.append('%s stands at %.3f m' % (ps_['part'], ps_['value_m']))
    if _given(effect, 'transfer'):
        _do_transfer(world, robot, verb, plan, _sub_spec(effect['transfer']), phys, done)
    if _given(effect, 'spill'):
        s = _spec(effect['spill'])
        c = _target(world, robot, s, plan)
        if c is not None:
            _do_spill(world, robot, verb, c, s, phys, {}, done)
    if _given(effect, 'dropped'):
        s = _spec(effect['dropped'])
        if effect.get('quiet_if_nothing_lost'):
            s.setdefault('quiet_if_nothing_lost', True)
        c = _target(world, robot, s, plan)
        if c is not None:
            _do_dropped(world, robot, verb, c, s, phys, {}, done)
    if _given(effect, 'broken'):
        s = _spec(effect['broken'])
        c = _target(world, robot, s, plan)
        if c is not None:
            _do_broken(world, robot, verb, c, s, phys, {}, done)
    if effect.get('location'):
        c = _target(world, robot, effect, plan)
        if c is not None:
            _do_location(world, robot, c, effect['location'], done)
    own = _own(plan, robot)
    for cid, sub in _per_container(effect.get('containers')):
        c = world.containers.get(cid)
        if c is None:
            continue
        extra = {} if cid in own else {'knocked': True}
        quiet = {'quiet_if_nothing_lost': True} if sub.get('quiet_if_nothing_lost') else {}
        if _given(sub, 'spill'):
            _do_spill(world, robot, verb, c, _sub_spec(sub['spill']), phys, extra, done)
        if _given(sub, 'dropped'):
            _do_dropped(world, robot, verb, c, dict(quiet, **_sub_spec(sub['dropped'])), phys, extra, done)
        if _given(sub, 'broken'):
            _do_broken(world, robot, verb, c, _sub_spec(sub['broken']), phys, extra, done)
        if _given(sub, 'toppled') and not c.info.get('broken'):
            _do_toppled(world, robot, verb, c, dict(quiet, **_sub_spec(sub['toppled'])), phys, extra, done)
        if sub.get('location'):
            _do_location(world, robot, c, sub['location'], done)
        if sub.get('posture') in ('lying', 'upright') and not c.info.get('broken'):
            _do_posture(world, robot, verb, c, sub['posture'], phys, done)
    for call in _calls(effect.get('instrument_call')):
        _do_instrument_call(world, robot, verb, plan, call, phys, done)
    if effect.get('station'):
        from . import layout as L
        st = effect['station']
        if st in L.STATIONS and st != robot.station:
            robot.station = st
            done.append('the robot is at the %s' % st)
    for line in (effect.get('facts') or []):           # physical facts the executor states (nothing is applied)
        if isinstance(line, str) and line.strip():
            done.append(line.strip())
    return done


# ================================================================================================ falls: what breaks
# A rigid-body simulator (Isaac / PhysX) does not break glass, so the executor asks here what a fall did.  Assumption (flagged):
# glass, quartz and ceramic labware that falls BREAK_FALL_M or more onto the lab floor breaks; plastic and metal stay whole; a
# container that only tips over on the bench (toppled) does not break.  The material is the catalog's ('materials.body',
# 'material'), else read from the type's name and family.
BREAK_FALL_M = 0.5
BENCH_FALL_M = 0.9                    # a fall from the bench top (or the gripper over it) to the floor
FRAGILE_WORDS = ('glass', 'borosilicate', 'quartz', 'fused_silica', 'fused silica', 'silica_glass', 'soda_lime', 'porcelain',
                 'alumina', 'alsint', 'agate', 'ceramic', 'duran', 'pyrex')
SOLID_WORDS = ('pp', 'pe', 'hdpe', 'ldpe', 'ptfe', 'pfa', 'peek', 'pet', 'pmma', 'polystyrene', 'polypropylene', 'polyethylene',
               'plastic', 'nylon', 'polyamide', 'cellulose', 'paper', 'steel', 'stainless', 'aluminium', 'aluminum', 'titanium',
               'nickel', 'platinum', 'gold', 'tin', 'copper', 'brass', 'eva', 'foam', 'zirconia', 'zirconium', 'tungsten')
GLASS_FAMILIES = ('beaker', 'erlenmeyer', 'flask', 'round_bottom_flask', 'filter_flask', 'separatory_funnel', 'watch_glass',
                  'graduated_cylinder', 'test_tube', 'kjeldahl_tube', 'reflux_tube', 'nmr_tube', 'cuvette', 'polarimeter_cell')


def _words(text):
    import re
    return set(re.split(r'[^a-z0-9_]+', str(text).lower().replace('-', '_'))) | {str(text).lower()}


def fragile(world, cid):
    """True when container cid is glass, quartz or ceramic (catalog material, else its type's name / family): see BREAK_FALL_M."""
    c = world.containers.get(cid) if isinstance(cid, str) else cid
    if c is None:
        return False
    t = world.catalog().get(c.type_id) or {}
    mats = t.get('materials')
    body = mats.get('body') if isinstance(mats, dict) else mats
    for text in (body, t.get('material')):
        if not text:
            continue
        low = str(text).lower()
        if any(w in low for w in FRAGILE_WORDS):
            return True
        if _words(low) & set(SOLID_WORDS) or any(w in low for w in SOLID_WORDS if len(w) > 3):
            return False
    name = ' '.join(str(x) for x in (t.get('name_en'), c.type_id, c.family, t.get('family')) if x).lower()
    if any(w in name for w in ('polystyrene', 'polypropylene', 'plastic', ' ps ', 'hdpe', 'falcon', 'eppendorf', 'syringe',
                               'stainless', 'steel', 'aluminium', 'aluminum')):
        return False
    if any(w in name for w in ('glass', 'quartz', 'porcelain', 'ceramic', 'alumina')):
        return True
    fam = str(c.family or t.get('family') or '')
    return fam in GLASS_FAMILIES or any(w in c.type_id for w in ('beaker', 'erlenmeyer', 'flask', 'graduated_cylinder'))


def fall_effect(world, cid, height_m=None, location=None, fraction=None):
    """The SUB effect (module doc, 'containers') of container cid that fell height_m (default BENCH_FALL_M) and lies at location
    (default the floor): {'broken': {...}} for fragile labware from BREAK_FALL_M up, else {'dropped': {...}} (an open one loses
    fraction, default 1)."""
    h = BENCH_FALL_M if height_m is None else float(height_m)
    spec = {} if location is None else {'location': location}
    if fragile(world, cid) and h >= BREAK_FALL_M:
        return {'broken': spec}
    if fraction is not None:
        spec['fraction'] = fraction
    return {'dropped': spec}


# ================================================================================================ the mock
def slip(code='PICK_SLIPPED'):
    """A grasp that slips: nothing moves (the container stays where it stood; the gripper stays empty)."""
    def spec(world, verb, args, kwargs, plan):
        c = plan.get('container')
        where = plan.get('from_text') or plan.get('at_text') or ''
        return {'code': code, 'message': 'the gripper slipped on %s: it was not picked up%s.' % (c, (' (it is still at %s)' % where) if where else ''),
                'effect': {'location': plan.get('from'), 'container': c} if plan.get('from') else None}
    return spec


def misplace(to=None, code='MISPLACED'):
    """A place that lands elsewhere: ``to`` (a location), default the next free position of the aimed-at place, or the station's
    pad when it was aimed at an instrument slot or a flask top."""
    def spec(world, verb, args, kwargs, plan):
        c = world.containers.get(plan.get('container'))
        aim = plan.get('to') or {}
        loc = to
        if loc is None:
            place = aim.get('place') or _station_pad(plan.get('station'))
            cand = [q for q in (world.places.get(place) or {}).get('positions', [])
                    if q != aim.get('position') and world.occupant({'place': place, 'position': q}) is None]
            loc = {'place': place, 'position': cand[0]} if cand else 'floor'
        return {'code': code, 'message': '%s was not set down at %s: it slipped while it was released.' % (
            plan.get('container'), plan.get('to_text') or _text(aim)), 'effect': {'location': loc, 'container': c.id if c else None}}
    return spec


def drop(fraction=1.0, location=None, code='DROPPED'):
    """The held container falls (during a goto, a pour, a place ...): it lies on the floor, an open one empties."""
    def spec(world, verb, args, kwargs, plan):
        cid = plan.get('holding') or plan.get('container')
        return {'code': code, 'message': '%s slipped out of the gripper during the %s and fell.' % (cid, verb),
                'effect': {'dropped': {'container': cid, 'fraction': fraction, 'location': location}}}
    return spec


def spill(fraction=0.2, code='SPILLED'):
    """Part of the source's contents misses (a splash in a pour, a dripping pipette): it lands on the floor at the station."""
    def spec(world, verb, args, kwargs, plan):
        cid = plan.get('source') or plan.get('container')
        return {'code': code, 'message': 'part of what was in %s splashed out during the %s.' % (cid, verb),
                'effect': {'spill': {'container': cid, 'fraction': fraction}}}
    return spec


def broken(code='BROKEN_GLASS'):
    def spec(world, verb, args, kwargs, plan):
        cid = plan.get('holding') or plan.get('container')
        return {'code': code, 'message': '%s hit the edge and broke.' % cid, 'effect': {'broken': cid}}
    return spec


def timeout(code='TIMEOUT'):
    def spec(world, verb, args, kwargs, plan):
        return {'code': code, 'message': 'the robot did not finish the %s in time (it stopped before touching anything).' % verb}
    return spec


def effect(eff, code='PHYSICAL_FAILURE', message=None):
    """A failure with exactly this effect dict (any of the module doc's kinds, e.g. {'containers': {...}})."""
    def spec(world, verb, args, kwargs, plan):
        return {'code': code, 'message': message or 'the robot could not %s.' % verb, 'effect': eff}
    return spec


def _aimed_at(plan):
    """The locations a verb works at (a pick's from, a place's to, a pour's target ...; an instrument operation: its slots)."""
    out = []
    for k in ('to', 'target_at', 'source_at', 'at', 'funnel_at', 'from'):
        v = plan.get(k)
        if isinstance(v, dict) and not v.get('robot'):
            out.append(v)
    if plan.get('instrument') and not out:
        out.append({'instrument': plan['instrument']})
    return out


def _near(world, plan, limit):
    """Containers next to where the verb works, nearest first: the same place (pad, instrument) as the aimed-at location, then
    the rest of the robot's station; never the verb's own containers or what the robot holds."""
    robot = world.robot
    own = {plan.get(k) for k in PLAN_CONTAINER_KEYS + ('holding',)} | {robot.holding}
    st = plan.get('station') or robot.station
    aims = _aimed_at(plan)
    ranked = []
    for c in world.containers.values():
        if c.id in own or c.location.get('robot') or c.location.get('on') or c.info.get('broken'):
            continue
        if world.station_of(c.location) != st:
            continue
        loc = c.location
        rank = next((i for i, a in enumerate(aims) if (a.get('instrument') and a.get('instrument') == loc.get('instrument'))
                     or (a.get('place') and a.get('place') == loc.get('place'))), len(aims))
        ranked.append((rank, len(ranked), c.id))
    return [cid for _, _, cid in sorted(ranked)][:max(0, int(limit))]


def knock(containers=None, *, how='fall', limit=2, height_m=None, main=None, code='KNOCKED', message=None):
    """The arm (or what it carries) knocks neighbours over.  containers: ids (default: up to ``limit`` containers next to
    where the verb works, see _near), or {cid: SUB} given as is.  how: 'fall' - they fall to the floor (fall_effect: glass breaks,
    the rest lies there and an open one empties); 'topple' - they tip over where they stand; 'slide' - they are pushed to the next
    free position of their place (nothing spills).  main: an effect for the verb's own container (merged in as is, e.g.
    {'dropped': {}} or {'location': 'bench_pad:P4'}); default none: it stays as the verb found it."""
    def spec(world, verb, args, kwargs, plan):
        if isinstance(containers, dict):
            subs = dict(containers)
        else:
            ids = list(containers) if containers is not None else _near(world, plan, limit)
            subs, given = {}, set()
            for cid in ids:
                c = world.containers.get(cid)
                if c is None:
                    continue
                if how == 'topple':
                    subs[cid] = {'toppled': {}}
                elif how == 'slide':
                    place = c.location.get('place')
                    free = [q for q in (world.places.get(place) or {}).get('positions', [])
                            if (place, q) not in given and world.occupant({'place': place, 'position': q}) is None]
                    if free:
                        given.add((place, free[0]))
                    subs[cid] = {'location': {'place': place, 'position': free[0]} if free else 'floor'}
                else:
                    subs[cid] = fall_effect(world, cid, height_m)
        eff = dict(main or {})
        if subs:
            eff['containers'] = subs
        what = ', '.join(subs) or 'nothing'
        own = plan.get('container') or plan.get('holding') or (plan.get('instrument') if verb == INSTRUMENT_VERB else '')
        return {'code': code, 'message': message or 'the arm hit %s during the %s%s.' % (what, verb, (' of %s' % own) if own else ''),
                'effect': eff or None}
    return spec


def partial(fraction=0.5, then=None, code='PARTIAL', message=None):
    """A delivery that stopped part way: ``fraction`` of what the verb was to move arrived (the 'transfer' kind), then
    ``then`` (an effect dict merged in, e.g. {'spill': {'volume_m3': 1e-6}} for the stroke that failed)."""
    def spec(world, verb, args, kwargs, plan):
        eff = dict(then or {})
        eff['transfer'] = {'fraction': fraction}
        return {'code': code, 'message': message or 'the %s stopped part way: about %d %% of it went from %s into %s.' % (
            verb, round(100 * fraction), plan.get('source') or plan.get('container'), plan.get('target')), 'effect': eff}
    return spec


def gesture_missed(code='GESTURE_MISSED'):
    """An instrument operation that did not happen physically (the finger slipped off the key, the knob did not turn): nothing
    moved and the runtime is not called (the instrument hook's 'before' phase)."""
    def spec(world, verb, args, kwargs, request):
        what = request.get('gesture') or request.get('verb') or request.get('capability') or request.get('op')
        return {'code': code, 'message': 'the robot did not manage to operate %s (%s): the instrument did not get it.' % (
            request.get('instrument'), what)}
    return spec


DEFAULT_FAILURE = {'goto': timeout('NAV_TIMEOUT'), 'pick': slip(), 'place': misplace(), 'pour': drop()}


class MockExecutor(PhysicalExecutor):
    """Scripted physical outcomes for tests: every call succeeds unless scripted.

    fail_at   {k: spec}: the k-th call (1-based; execute and goto calls counted together) fails
    fail_verb {verb: spec | {n: spec}}: the first call of that verb fails (a spec), or its n-th calls (a dict)
    rate, seed  each call fails with probability rate (its own random.Random(seed), never the world's rng): the spec of
              random_spec, else DEFAULT_FAILURE of the verb (pick slip, place misplace, pour drop, goto time-out), else timeout
    sim_s     simulated seconds per call: a number or callable(verb, plan)

    The instrument hook (``instrument(world, iid, phase, request)``, module doc): every operation succeeds unless
    fail_instrument {key: spec | {n: spec}} - key 'IID', 'IID:VERB' (class verb), 'IID:CAPABILITY' or 'IID:GESTURE' (panel);
              the n-th 'before' call that matches the key fails (a plain spec: the first); the most specific key wins
    instrument_rate, instrument_seed  each 'before' call fails with that probability (its own rng): random_instrument_spec,
              else gesture_missed()
    The 'after' phase always answers ok.  ``instrument_calls`` keeps (n, iid, phase, request).  Instrument calls are not in
    ``calls`` and do not move fail_at / rate (the robot verbs' scripts stay as they were).

    ok_effect {verb: EFF | {n: EFF}}: the verb's call (the first, or its n-th) succeeds and hands over side effects
              through note_ok_effect; EFF: an effect dict or callable(world, verb, args, kwargs, plan) -> one.  The instrument
              hook: ok_instrument_effect {key: EFF | {n: EFF}} with the keys of fail_instrument, for 'before' calls that succeed.

    spec: a dict {'code', 'message', 'effect', 'sim_s'}, an Outcome, or callable(world, verb, args, kwargs, plan) -> one of
    those (slip(), misplace(), drop(), spill(), broken(), timeout(), effect(), knock() above; for the instrument hook it is
    called as (world, 'instrument', [iid], {}, request): gesture_missed(), knock(), effect()).  ``calls`` keeps (n, verb, args,
    kwargs, plan)."""

    def __init__(self, *, fail_at=None, fail_verb=None, rate=0.0, seed=0, random_spec=None, sim_s=0.0, fail_instrument=None,
                 instrument_rate=0.0, instrument_seed=0, random_instrument_spec=None, ok_effect=None, ok_instrument_effect=None):
        self.fail_at = dict(fail_at or {})
        self.ok_effect = {v: self._by_n(e) for v, e in (ok_effect or {}).items()}
        self.ok_instrument_effect = {k: self._by_n(e) for k, e in (ok_instrument_effect or {}).items()}
        self.n_ok_instrument = {}
        self.fail_verb = {}
        for v, s in (fail_verb or {}).items():
            self.fail_verb[v] = dict(s) if isinstance(s, dict) and all(isinstance(k, int) for k in s) else {1: s}
        self.rate = float(rate or 0.0)
        self.rng = random.Random(seed)
        self.random_spec = random_spec
        self.sim_s = sim_s
        self.calls = []
        self.n_verb = {}
        self.fail_instrument = {}
        for key, s in (fail_instrument or {}).items():
            self.fail_instrument[key] = dict(s) if isinstance(s, dict) and s and all(isinstance(k, int) for k in s) else {1: s}
        self.instrument_rate = float(instrument_rate or 0.0)
        self.instrument_rng = random.Random(instrument_seed)
        self.random_instrument_spec = random_instrument_spec
        self.instrument_calls = []
        self.n_instrument = {}

    def execute(self, world, verb, args, kwargs, plan):
        return self._outcome(world, verb, args, kwargs, plan)

    def goto(self, world, station):
        r = world.robot
        plan = {'verb': 'goto', 'from': r.station, 'to': station, 'holding': r.holding, 'station': r.station}
        return self._outcome(world, 'goto', [station], {}, plan)

    def instrument(self, world, iid, phase, request):
        n = len(self.instrument_calls) + 1
        self.instrument_calls.append((n, iid, phase, dict(request)))
        t = self.sim_s(INSTRUMENT_VERB, request) if callable(self.sim_s) else float(self.sim_s or 0.0)
        if phase != 'before':
            return Outcome.success(sim_s=t)
        keys = ['%s:%s' % (iid, request[k]) for k in ('capability', 'gesture', 'verb') if request.get(k)] + [iid]
        spec = None
        for key in keys:
            if key in self.fail_instrument:
                k = self.n_instrument[key] = self.n_instrument.get(key, 0) + 1
                if spec is None:
                    spec = self.fail_instrument[key].get(k)
        if spec is None and self.instrument_rate > 0 and self.instrument_rng.random() < self.instrument_rate:
            spec = self.random_instrument_spec or gesture_missed()
        if spec is None:
            for key in keys:
                if key in self.ok_instrument_effect:
                    k = self.n_ok_instrument[key] = self.n_ok_instrument.get(key, 0) + 1
                    eff = self.ok_instrument_effect[key].get(k)
                    if callable(eff):
                        eff = eff(world, INSTRUMENT_VERB, [iid], {}, request)
                    if eff:
                        note_ok_effect(world, eff)
                        break
            return Outcome.success(sim_s=t)
        return self._failure(spec, world, INSTRUMENT_VERB, [iid], {}, request, t)

    @staticmethod
    def _by_n(e):
        return dict(e) if isinstance(e, dict) and e and all(isinstance(k, int) for k in e) else {1: e}

    def _outcome(self, world, verb, args, kwargs, plan):
        n = len(self.calls) + 1
        k = self.n_verb[verb] = self.n_verb.get(verb, 0) + 1
        self.calls.append((n, verb, list(args), dict(kwargs), plan))
        spec = self.fail_at.get(n)
        if spec is None:
            spec = (self.fail_verb.get(verb) or {}).get(k)
        if spec is None and self.rate > 0 and self.rng.random() < self.rate:
            spec = self.random_spec or DEFAULT_FAILURE.get(verb) or timeout()
        t = self.sim_s(verb, plan) if callable(self.sim_s) else float(self.sim_s or 0.0)
        if spec is None:
            eff = (self.ok_effect.get(verb) or {}).get(k)
            if callable(eff):
                eff = eff(world, verb, list(args), dict(kwargs), plan)
            if eff:
                note_ok_effect(world, eff)
            return Outcome.success(sim_s=t)
        return self._failure(spec, world, verb, args, kwargs, plan, t)

    @staticmethod
    def _failure(spec, world, verb, args, kwargs, plan, t):
        if callable(spec):
            spec = spec(world, verb, args, kwargs, plan)
        if isinstance(spec, Outcome):
            return spec
        spec = dict(spec)
        return Outcome.failure(spec.get('code') or 'PHYSICAL_FAILURE', spec.get('message') or 'the robot could not %s.' % verb,
                               effect=spec.get('effect'), sim_s=spec.get('sim_s', t), details=spec.get('details'), fix=spec.get('fix'))
