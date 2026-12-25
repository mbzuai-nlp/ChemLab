"""``shell`` (default): the chemlab terminal.  Tools = the env's own ``bash`` + ``submit`` (chemlab rl/tools.tool_schema, the
same schema text_rl trains with).  A call that is not one of them goes to the env as an invalid action (usage error back, counted)."""
from . import Profile, StepOut


class ShellProfile(Profile):
    name = 'shell'

    def tools(self):
        from chemlab.rl import tools as T
        return T.tool_schema('bash', 'openai')

    def to_action(self, call):
        name = (call or {}).get('name')
        args = (call or {}).get('arguments') or {}
        if name == 'submit':
            return {'tool': 'submit'}
        if name == 'bash':
            cmd = args.get('command') if isinstance(args, dict) else None
            if not isinstance(cmd, str) or not cmd.strip():
                return {'tool': 'invalid', 'error': 'bash needs a non-empty "command" argument'}
            return {'tool': 'bash', 'command': cmd}
        if name is None:
            return {'tool': 'invalid', 'error': (call or {}).get('error') or 'no tool call: call `bash` with a command, or `submit`'}
        return {'tool': 'invalid', 'error': 'unknown tool %r: the tools are bash and submit' % name}

    def handle(self, call, session):
        action = self.to_action(call)
        turn = session.act(action)
        return StepOut(turn['observation'], done=action['tool'] == 'submit', turn=turn)
