"""``lowlevel`` profile: RoboWild-style tools - the LLM moves the arm itself.

Tools: ``bash`` + ``submit`` (the chemlab shell, as the shell profile: instruments, reads, and the robot verbs, which with the
``lowlevel`` executor only *commit* what the arm physically did, see executors/lowlevel.py) plus
    move_robot(goals)      goals = [{xyz: [x, y, z], quat_xyzw?: [x, y, z, w]}, ...] end-effector waypoints in the robot base frame
                           (metres), followed in order by the arm's IK controller in physics; stops at the first goal not reached
    gripper(command)       'open' | 'close' | an opening in metres (e.g. '0.04')
    get_image(camera)      'scene' | 'wrist' camera frame(s) (on the H200 host: marked placeholders, no render)
    robot_state()          station, held item, EE pose, finger width, joint angles, poses of the objects within reach (base frame)
Needs an embodied backend whose executor has ``tool_call`` (lowlevel); with another backend the low-level tools answer that they are
not available (no invented motion).
"""
from . import StepOut
from .shell import ShellProfile

LOWLEVEL_TOOLS = [
    {'type': 'function', 'function': {
        'name': 'move_robot',
        'description': 'Move the gripper (end effector) through waypoints, in the robot base frame (metres; quaternion x,y,z,w). '
                       'Physics: the arm may stop short (collision, reach) - the reply says what was reached.',
        'parameters': {'type': 'object', 'properties': {'goals': {'type': 'array', 'items': {'type': 'object', 'properties': {
            'xyz': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 3, 'maxItems': 3},
            'quat_xyzw': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 4, 'maxItems': 4}}, 'required': ['xyz']}}},
            'required': ['goals']}}},
    {'type': 'function', 'function': {
        'name': 'gripper', 'description': "Open or close the gripper: 'open', 'close' or an opening in metres such as '0.04'.",
        'parameters': {'type': 'object', 'properties': {'command': {'type': 'string'}}, 'required': ['command']}}},
    {'type': 'function', 'function': {
        'name': 'get_image', 'description': "Camera image: 'scene' (station camera) or 'wrist'.",
        'parameters': {'type': 'object', 'properties': {'camera': {'type': 'string', 'enum': ['scene', 'wrist']}}}}},
    {'type': 'function', 'function': {
        'name': 'robot_state', 'description': 'Robot state and the poses of the objects within reach (robot base frame).',
        'parameters': {'type': 'object', 'properties': {}}}},
]
NAMES = {t['function']['name'] for t in LOWLEVEL_TOOLS}


class LowLevelProfile(ShellProfile):
    name = 'lowlevel'

    def tools(self):
        return list(super().tools()) + LOWLEVEL_TOOLS

    def system_extra(self):
        return ('You control the robot arm directly: use robot_state to see where things are, move_robot to move the gripper, '
                'gripper to grasp or release, get_image to look.  After the arm has physically done a pick or place, record it '
                'with the matching `chemlab robot pick X` / `chemlab robot place X at PLACE:POS` command (it is checked against '
                'the physics).  `chemlab robot goto STATION` moves the base.')

    def handle(self, call, session):
        name = (call or {}).get('name')
        if name not in NAMES:
            return super().handle(call, session)
        args = (call or {}).get('arguments') or {}
        ex = session.executor
        fn = getattr(ex, 'tool_call', None)
        if fn is None:
            out = {'text': 'low-level tool %s is not available with the %s backend.' % (name, getattr(ex, 'name', '?'))}
        else:
            out = fn(name, dict(args) if isinstance(args, dict) else {}, session.ctx({'verb': name}))
        text = out.get('text') or ('error: %s' % out.get('error'))
        from ..executors.base import Frame
        frames = [Frame(**f) if isinstance(f, dict) else f for f in out.get('frames') or []]
        # a step record without an env turn (the session logs it like a turn; lab time does not move)
        session._pending = {'step': len(session.steps) + 1, 'tool': name, 'command': '%s %s' % (name, args), 'reply': text,
                            'exit': 0 if 'error' not in out else 2, 'invalid': 'error' in out, 'lab_time_s': None, 'dt_lab_s': 0.0,
                            'wall_s': None, 'world_delta': None, 'executor_calls': [], 'failure_codes': [], 'frames': [f.to_json() for f in frames],
                            'refused_codes': [], 'lowlevel': {k: v for k, v in out.items() if k in ('result', 'state')}}
        return StepOut(text, images=frames, done=False, turn=None, extra={'lowlevel_tool': name})
