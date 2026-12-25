"""Compare deterministic room motions on freshly reset diagnostic hosts.

From the repository root use python -B -m rua.host2.diag.bench_step PORT EP OUTPUT
after opening l4_acid_assay_ph_1/1/base on a room:lab1 perf host.
Use --compare ORIGINAL NEW with two output files to compare runs.
"""
import json
from pathlib import Path

from rua.host2.client import Client


# Extra timers belong to the diagnostic host only. Time the room callbacks
# separately from the PhysX calls. Both are already included in sim.step().
PROBE = """
from isaaclab_physx.physics.physx_manager import PhysxManager
from rua.host2.room import place
from rua.host2 import scene
class TimedInterface:
    def __init__(self, interface):
        self.interface = interface
        self.simulate = T.timed(interface.simulate, 'native.simulate')
        self.fetch_results = T.timed(interface.fetch_results, 'native.fetch_results')

    def __getattr__(self, name):
        return getattr(self.interface, name)

if not getattr(PhysxManager._physx_sim.simulate, '_perf_name', None):
    PhysxManager._physx_sim = TimedInterface(PhysxManager._physx_sim)
hook = place.STATE.get('hook')
if hook is not None:
    T.wrap(hook, 'before_step', 'room.rockers')
    T.wrap(hook, 'after_step', 'room.follow')
for kind in ('SlotAttach', 'ScrewCap'):
    for rule in scene.semantics_of(env, kind):
        T.wrap(rule, 'step', 'sem.' + kind)
out.update(speed=proxy.fast['settings'])
"""

DETAIL = """
out['joint_values'] = {k: _t(a.data.joint_pos)[0].tolist() for k, a in sc.articulations.items()}
out['object_values'] = {k: _t(o.data.root_link_pose_w)[0].tolist() for k, o in sc.rigid_objects.items()}
out['slot_rest'] = {str(a.name): a._rest_n[0].tolist() for a in SC.semantics_of(env, 'SlotAttach')}
out['contacts'] = s._hits()
"""


def measure(port, ep, output):
    client = Client(port)
    digest = (Path(__file__).resolve().parents[1] / "checks/perf3_tools/digest.py").read_text()

    def probe(code):
        return client.post("/rua/x/py", dict(ep=ep, code=code))

    results = dict(settings=probe(PROBE)["speed"], runs=[])
    samples = []
    for action in (dict(control="hold", steps=120), dict(control="tuck", hand="both"),
                   dict(control="base", station="bench", u_m=0.3),
                   dict(control="base", station="bench", u_m=1.0)):
        client.post("/rua/x/perf", {"clear": True})
        outcome = client.post("/rua/act", dict(ep=ep, action=action))["outcome"]
        perf = client.post("/rua/x/perf", {"clear": True})
        state = probe(digest + "\n" + DETAIL)
        samples.append({k: state[k] for k in ("joint_values", "object_values", "slot_rest", "contacts")})
        output.with_suffix(".states.json").write_text(json.dumps(samples))
        row = dict(action=action, status=outcome["status"], reason=outcome.get("reason"),
                   physics_steps=perf["physics_steps"], wall_s=outcome["wall_s"], sha=state["sha"],
                   timers={k: v["incl_ms_per_physics_step"] for k, v in perf["rows"].items()})
        results["runs"].append(row)
        results["fast"] = state["fast"]
        output.write_text(json.dumps(results, indent=2) + "\n")
        print(row["action"], row["status"], row["physics_steps"], row["wall_s"], flush=True)


def compare(original, new):
    """Compare the complete path including the back-out and final approach."""
    import numpy as np

    def load(path):
        return json.loads(path.read_text())["runs"], json.loads(path.with_suffix(".states.json").read_text())

    before, left = load(original)
    after, right = load(new)
    if not len(before) == len(after) == len(left) == len(right) == 4:
        raise ValueError("incomplete benchmark")
    result = []
    for a, b, x, y in zip(before, after, left, right):
        if a["action"] != b["action"]:
            raise ValueError("different commands")
        row = dict(action=a["action"], same_outcome=all(a[k] == b[k] for k in ("physics_steps", "status", "reason")),
                   same_hashes=a["sha"] == b["sha"], same_contacts=x["contacts"] == y["contacts"],
                   same_rest_counts=x["slot_rest"] == y["slot_rest"])
        for key in ("object_values", "joint_values"):
            if x[key].keys() != y[key].keys():
                raise ValueError("different scene inventories")
            diff = {k: float(np.max(np.abs(np.array(x[key][k]) - y[key][k]))) for k in x[key]}
            row[key] = {"changed": sum(v != 0.0 for v in diff.values()), "max_abs": max(diff.values())}
        result.append(row)
    return result


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "--compare":
        print(json.dumps(compare(Path(sys.argv[2]), Path(sys.argv[3])), indent=2))
    else:
        measure(int(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
