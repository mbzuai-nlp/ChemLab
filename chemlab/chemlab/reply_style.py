"""Reply style of the agent-facing replies (for the text-RL env server).

``CHEMLAB_REPLY_STYLE=compact`` (environment variable; ``ChemLabEnv(reply_style='compact')`` / ``EnvPool(..., reply_style=
'compact')`` set it in the worker process) switches on the compact replies:

* ``chemlab describe INST``: class verbs first, one line per capability (name + arguments), one line per state slot; each
  capability's error list is in ``chemlab help INST CAP`` (as before); ``describe INST verbs|caps|state|PREFIX`` shows one section
  or the names starting with PREFIX; the footer states the size of ``--json``.
* ``chemlab help INST``: a compact index of names (header says so); ``help INST PREFIX`` lists matching names.
* the turn's clip note (rl/episode.py) states the full length and only the options of that command.
* refusals: pipette / pour list every unmet station and cap condition with where each container is; HELD and CAPPED-while-held
  list the free positions at the robot's station; ``see chemlab describe INST`` pointers in errors name the specific entry.

Unset (or any other value): every reply is byte-identical to before.  Nothing here changes what the lab does, a check or a score.
"""
import os

ENV = 'CHEMLAB_REPLY_STYLE'


def compact():
    return os.environ.get(ENV, '') == 'compact'


def set_style(style):
    """Set the style for this process (None: leave it as it is)."""
    if style is None:
        return
    if style in ('', 'default'):
        os.environ.pop(ENV, None)
    elif style == 'compact':
        os.environ[ENV] = 'compact'
    else:
        raise ValueError('reply_style must be "default" or "compact", not %r' % (style,))
