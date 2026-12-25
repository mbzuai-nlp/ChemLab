"""``shell+vision``: the shell profile plus camera images.  ``chemlab robot look TARGET --image`` (TARGET: a container, place or
instrument, or ``scene``) runs the text look as usual (``--image`` is taken off before the command reaches chemlab) and adds the
executor's camera frames as image parts for a multimodal model.  A backend without cameras (oracle / text mode) answers with a
clear note instead: no image is invented.  ``--image`` anywhere else in a command is left alone.
"""
import re

from ..executors.base import NoCamera
from . import StepOut
from .shell import ShellProfile

LOOK_IMAGE_RE = re.compile(r'chemlab\s+robot\s+look\s+(?P<target>[^\s;&|]+)?(?P<mid>[^\n;&|]*?)\s--image\b')


class ShellVisionProfile(ShellProfile):
    name = 'shell_vision'

    def __init__(self, max_images=4):
        self.max_images = int(max_images)

    def system_extra(self):
        return ('You can also see: `chemlab robot look TARGET --image` (TARGET a container, place, instrument, or `scene`) returns '
                'camera images of it after the text description.')

    def handle(self, call, session):
        action = self.to_action(call)
        targets = []
        if action['tool'] == 'bash':
            cmd = action['command']
            targets = [m.group('target') or 'scene' for m in LOOK_IMAGE_RE.finditer(cmd)]
            if targets:
                action = dict(action, command=LOOK_IMAGE_RE.sub(lambda m: 'chemlab robot look %s%s' % (
                    m.group('target') or 'scene', m.group('mid') or ''), cmd).replace('chemlab robot look scene', 'chemlab robot status'))
        turn = session.act(action)
        out = StepOut(turn['observation'], done=action['tool'] == 'submit', turn=turn)
        if not targets:
            return out
        notes, frames = [], []
        ex = session.executor
        for t in targets:
            try:
                if not getattr(ex, 'has_camera', False):
                    raise NoCamera(NoCamera.TEXT)
                got = ex.look_frames(t, session.ctx({'verb': 'look', 'target': t})) or []
                frames += got
                notes.append('[image: %d frame(s) of %s attached]' % (len(got), t) if got else '[image: the camera returned no frame of %s]' % t)
            except NoCamera as exc:
                notes.append('[image: %s]' % exc)
            except Exception as exc:                        # noqa: BLE001 - a camera failure is reported, never a crash
                notes.append('[image: camera error %s: %s]' % (type(exc).__name__, exc))
        out.images = frames[:self.max_images]
        out.text = out.text.rstrip('\n') + '\n' + '\n'.join(notes) + '\n'
        out.extra['look_image_targets'] = targets
        return out
