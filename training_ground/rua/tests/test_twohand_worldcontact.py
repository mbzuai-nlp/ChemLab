"""Round 4, offline: the whole-body contact stop's naming helper, the G1-D's drive effort limits against its URDF, the fingertip
points the scene's rules read against both URDFs, and the manuals' statement of the rule.  No simulator."""
import ast
import math
import os
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from rua.bodies._twohand import worldcontact as W
from rua.bodies.unitree_g1d_dex3 import manual as MG, spec as SG
from rua.bodies.unitree_h2plus import manual as MH, spec as SH

BODIES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bodies")
G1D_URDF = os.path.join(BODIES, "unitree_g1d_dex3", "model", "g1_d_with_dex3_1.urdf")
H2_URDF = os.path.join(BODIES, "_vendor", "unitree_ros", "robots", "h2_plus", "H2_Plus.urdf")
DEX3_MESHES = os.path.join(BODIES, "_vendor", "unitree_ros", "robots", "dexterous_hand_description", "dex3_1", "meshes")


# ---------------------------------------------------------------------------------------------------------------- naming
def test_short_name_prefers_the_known_object_name():
    names = {"/World/envs/env_0/Scene/bench_7": "post_place_bench"}
    assert W.short_name("/World/envs/env_0/Scene/bench_7/top/geometry/mesh", names) == "post_place_bench"
    assert W.short_name("/World/envs/env_0/Scene/bench_7", names) == "post_place_bench"


def test_short_name_without_a_name_drops_the_generic_tail_and_the_env_prefix():
    assert W.short_name("/World/envs/env_0/bench/geometry/mesh") == "bench"
    assert W.short_name("/World/envs/env_3/rack/tube_2/collisions") == "rack/tube_2"
    assert W.short_name("/World/button") == "button"
    assert W.short_name("/World/envs/env_0/Fixture/door/handle") == "door/handle"


def test_short_name_takes_a_callable_free_dict_only_when_given():
    assert W.short_name("/World/floor/geometry", None) == "floor"
    assert W.short_name("/World/floor/geometry", {}) == "floor"


def test_by_link_sums_per_link_and_skips():
    pairs = [{"link": "left_elbow_link", "other": "/World/bench", "force": np.array([0.0, 0.0, 10.0])},
             {"link": "left_elbow_link", "other": "/World/rack", "force": np.array([3.0, 0.0, 0.0])},
             {"link": "torso_link", "other": "/World/bench", "force": np.array([0.0, 4.0, 0.0])}]
    got = W.WorldContact.by_link(pairs)
    assert np.allclose(got["left_elbow_link"], [3.0, 0.0, 10.0]) and np.allclose(got["torso_link"], [0.0, 4.0, 0.0])
    got = W.WorldContact.by_link(pairs, skip=lambda e: e["other"].endswith("rack"))
    assert np.allclose(got["left_elbow_link"], [0.0, 0.0, 10.0])


def test_world_contact_knows_its_own_links_and_reads_nothing_without_a_simulator():
    wc = W.WorldContact("/World/envs/env_0/Robot/", 1 / 120)
    assert wc._own("/World/envs/env_0/Robot/torso_link") and wc._own("/World/envs/env_0/Robot")
    assert not wc._own("/World/envs/env_0/Robot2/torso_link") and not wc._own("/World/envs/env_0/bench")
    assert wc.pairs() == [] and wc.error                              # no omni here: an empty report and the reason, not an exception


# ---------------------------------------------------------------------------------------------------------------- G1-D effort limits
def _urdf_effort(path):
    return {j.get("name"): float(j.find("limit").get("effort")) for j in ET.parse(path).getroot().iter("joint")
            if j.find("limit") is not None and j.find("limit").get("effort") is not None}


def _cfg_source():
    return open(os.path.join(BODIES, "unitree_g1d_dex3", "sim", "cfg.py")).read()


def test_g1d_drive_effort_limits_are_the_urdf_limits():
    """sim/cfg.py cannot be imported without the simulator; its URDF_EFFORT literal is read from the source."""
    tree = ast.parse(_cfg_source())
    lit = next(ast.literal_eval(n.value) for n in tree.body
               if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "URDF_EFFORT" for t in n.targets))
    eff = _urdf_effort(G1D_URDF)
    assert math.isclose(lit["wheel"], eff["Left_Wheel_Joint"]) and math.isclose(lit["wheel"], eff["Right_Wheel_Joint"])
    for n in SG.COLUMN_JOINTS:
        assert math.isclose(lit["column"], eff[n]), n
    assert math.isclose(lit["waist_pitch"], eff[SG.WAIST_PITCH_JOINT]) and math.isclose(lit["waist_yaw"], eff[SG.WAIST_YAW_JOINT])


def test_g1d_cfg_uses_the_urdf_numbers_and_not_the_vendor_sim_ones():
    src = _cfg_source()
    code = "\n".join(ln.split("#", 1)[0] for ln in src.split('"""')[-1].splitlines())       # code after the docstring, comments off
    for old in ("effort_limit_sim=5000", "effort_limit_sim=2000"):
        assert old not in code.replace(" ", "")
    for part in ('effort_limit_sim=URDF_EFFORT["wheel"]', 'effort_limit_sim=URDF_EFFORT["column"]', 'URDF_EFFORT["waist_pitch"]',
                 'URDF_EFFORT["waist_yaw"]'):
        assert part in code, part


# ---------------------------------------------------------------------------------------------------------------- fingertip points
def _rpy(r):
    cr, sr, cp, sp, cy, sy = math.cos(r[0]), math.sin(r[0]), math.cos(r[1]), math.sin(r[1]), math.cos(r[2]), math.sin(r[2])
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def test_h2plus_fingertip_point_is_the_urdf_fingertip_frame():
    by_child = {j.find("child").get("link"): j for j in ET.parse(H2_URDF).getroot().iter("joint")}
    for side in ("left", "right"):
        for f, want in SH.TIP_IN_DP.items():
            link, chain = f"{side}_{f}_fingertip", []
            while not link.endswith("_DP"):
                j = by_child[link]
                assert j.get("type") == "fixed", link                 # the fingertip frame is rigid on the last link
                chain.append(j)
                link = j.find("parent").get("link")
            p, R = np.zeros(3), np.eye(3)
            for j in reversed(chain):
                o = j.find("origin")
                p = p + R @ np.array([float(v) for v in (o.get("xyz") or "0 0 0").split()])
                R = R @ _rpy([float(v) for v in (o.get("rpy") or "0 0 0").split()])
            assert np.allclose(p, want, atol=1e-4), (side, f, p.tolist(), want)


def test_h2plus_finger_surface_beyond_the_fingertip_frame_is_the_urdf_meshes():
    """spec.TIP_INSIDE_SURFACE_MM: how far the index finger's collision meshes reach beyond the fingertip frame along the last link."""
    trimesh = pytest.importorskip("trimesh")
    root = ET.parse(H2_URDF).getroot()
    links = {l.get("name"): l for l in root.iter("link")}
    by_child = {j.find("child").get("link"): j for j in root.iter("joint")}
    got = {}
    for side in ("left", "right"):
        for name in (f"{side}_index_elastomer", f"{side}_index_DP"):
            p, R = np.zeros(3), np.eye(3)
            if name.endswith("elastomer"):                              # the elastomer link in the DP link's frame
                o = by_child[name].find("origin")
                p, R = np.array([float(v) for v in o.get("xyz").split()]), _rpy([float(v) for v in (o.get("rpy") or "0 0 0").split()])
            c = links[name].find("collision")
            o = c.find("origin")
            cp = np.zeros(3) if o is None else np.array([float(v) for v in (o.get("xyz") or "0 0 0").split()])
            cR = np.eye(3) if o is None else _rpy([float(v) for v in (o.get("rpy") or "0 0 0").split()])
            m = trimesh.load(os.path.join(os.path.dirname(H2_URDF), c.find("geometry").find("mesh").get("filename")), force="mesh")
            v = (R @ (cR @ np.asarray(m.vertices).T + cp[:, None]) + p[:, None]).T
            got[name] = (float(v[:, 0].max()) - SH.TIP_IN_DP["index"][0]) * 1e3
        assert math.isclose(got[f"{side}_index_elastomer"], SH.TIP_INSIDE_SURFACE_MM[0], abs_tol=0.06), got
        assert math.isclose(got[f"{side}_index_DP"], SH.TIP_INSIDE_SURFACE_MM[1], abs_tol=0.06), got
    assert SH.TIP_INSIDE_SURFACE_MM[1] < SH.PRESS_FLAT_FACE_SHORT_MEASURED_MM < 2 * SH.TIP_INSIDE_SURFACE_MM[1]      # the lab reading is of that size


def test_g1d_fingertip_point_is_the_end_of_the_urdf_distal_mesh():
    """The Dex3-1 URDF has no fingertip frame: the point is the distal link's farthest mesh point along its x; the straight-finger
    chain through the palm (FINGERTIP_X_M) is the same point."""
    trimesh = pytest.importorskip("trimesh")
    names = {l.get("name") for l in ET.parse(G1D_URDF).getroot().iter("link")}
    assert not [n for n in names if "fingertip" in n or n.endswith("_tip")]
    joints = {j.get("name"): j for j in ET.parse(G1D_URDF).getroot().iter("joint")}
    for side, sy in (("left", 1.0), ("right", -1.0)):
        for f in SG.SPEC.fingertips:
            m = trimesh.load(os.path.join(DEX3_MESHES, f"{side}_hand_{f}_1_link.STL"), force="mesh")
            v = np.asarray(m.vertices)
            tip = v[int(np.argmax(v[:, 0]))]                          # the mesh's farthest vertex along the link's x
            assert math.isclose(tip[0], SG.TIP_IN_DISTAL[0], abs_tol=3e-4) and abs(tip[1]) < 0.003 and abs(tip[2]) < 1e-3, (side, f, tip.tolist())
            assert SG.TIP_IN_DISTAL[1] == 0.0 and SG.TIP_IN_DISTAL[2] == 0.0      # on the link's axis: the point the session's press aims
            on_axis, _i, _t = m.ray.intersects_location([[0.2, 0.0, 0.0]], [[-1.0, 0.0, 0.0]])
            assert 0.0 <= SG.TIP_IN_DISTAL[0] - float(on_axis[:, 0].max()) < 1.5e-3      # the surface on the axis is within 1.5 mm of it
            x0 = float(joints[f"{side}_hand_{f}_0_joint"].find("origin").get("xyz").split()[0])
            x1 = float(joints[f"{side}_hand_{f}_1_joint"].find("origin").get("xyz").split()[0])
            assert math.isclose(x0 + x1 + SG.TIP_IN_DISTAL[0], SG.FINGERTIP_X_M, abs_tol=5e-4)


def test_host2_adapters_read_the_tip_from_the_distal_link():
    src = open(os.path.join(os.path.dirname(BODIES), "host2", "bodies.py")).read()
    assert "TIP_IN_DISTAL" in src and "TIP_IN_DP" in src


# ---------------------------------------------------------------------------------------------------------------- the manuals
@pytest.mark.parametrize("mod", [MG, MH], ids=["g1d", "h2plus"])
def test_manual_states_the_whole_body_rule(mod):
    flat = " ".join(" ".join(str(p) for p in mod.parts()).split())
    for part in ("every other link", "contact_with", "contact_at", "contact_by", "touched", "Nothing is planned around obstacles"):
        assert part in flat, part
    assert "are not watched" not in flat and "watch the moving arm" not in flat
