"""``oracle``: today's chemlab text world.  The verb's physics-checked refusals come from chemlab itself; success is instant.

Installs nothing on the world (LabWorld.executor stays None), so an oracle episode is byte-identical to plain chemlab.  ``execute``
exists only for direct calls/tests (it always succeeds: chemlab has already validated the verb when an executor is reached).
"""
from .base import Executor, NoCamera, Result


class OracleExecutor(Executor):
    name = 'oracle'
    installs_hook = False
    has_camera = False

    def execute(self, verb, args, ctx):
        return Result.success(message='text world')

    def look_frames(self, target, ctx):
        raise NoCamera(NoCamera.TEXT)
