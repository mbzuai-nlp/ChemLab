"""``mock``: a test backend for harness plumbing (not an evaluation backend).  Wraps chemlab's own world/executor.MockExecutor
(scripted / random physical failures with real chemlab effects: slip, misplace, drop, time-out ...), so failure codes, world
deltas on the ledger and refusal replies can be exercised without Isaac.  ``camera=True`` draws a plain schematic PNG per
``look --image`` (the world's text view of the target written into an image) to exercise the image path of shell_vision."""
import os

from .base import Executor, Frame, Result


class MockExecutor(Executor):
    name = 'mock'

    def __init__(self, rate=0.0, seed=0, fail_verb=None, fail_at=None, camera=False, frames_per_verb=False):
        from chemlab.world.executor import MockExecutor as M
        self.m = M(rate=rate, seed=seed, fail_verb=fail_verb, fail_at={int(k): v for k, v in (fail_at or {}).items()})
        self.has_camera = bool(camera)
        self.frames_per_verb = bool(frames_per_verb)
        self.n = 0

    def start_episode(self, task_id, world, episode_dir, info):
        self.m.calls = []
        self.n = 0

    def execute(self, verb, args, ctx):
        if verb == 'goto':
            out = self.m.goto(ctx.world, args[0])
        else:
            out = self.m.execute(ctx.world, verb, list(args), dict(ctx.kwargs), dict(ctx.plan))
        r = Result.from_outcome(out)
        if self.frames_per_verb and ctx.frames_dir:
            r.frames.append(self._draw(ctx, '%s %s -> %s' % (verb, ' '.join(map(str, args)), r.status)))
        return r

    def look_frames(self, target, ctx):
        w = ctx.world
        txt = target
        if w is not None and target in w.containers:
            c = w.containers[target]
            txt = '%s\n%s\ncap %s' % (c.id, c.where(), c.cap)
        return [self._draw(ctx, 'look %s\n%s' % (target, txt))]

    def _draw(self, ctx, text):
        from PIL import Image, ImageDraw
        self.n += 1
        rel = os.path.join('frames', 'mock_%04d.png' % self.n)
        img = Image.new('RGB', (320, 180), (235, 235, 230))
        d = ImageDraw.Draw(img)
        d.rectangle([4, 4, 315, 175], outline=(90, 90, 90))
        d.multiline_text((12, 12), 'MOCK CAMERA (test backend)\n' + text[:300], fill=(20, 20, 20))
        img.save(os.path.join(ctx.episode_dir, rel))
        return Frame(path=rel, camera='mock', t_lab_s=ctx.t_lab_s, width=320, height=180)
