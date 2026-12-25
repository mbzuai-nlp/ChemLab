"""Physics numbers of an articulation as PhysX has them (for comparing the body in its own check scene and in the lab)."""
import numpy as np


def _a(x):
    x = x.torch if hasattr(x, "torch") else x
    return np.asarray(x.detach().cpu() if hasattr(x, "detach") else x, float)


def dump(art):
    d = art.data
    names = list(art.joint_names)
    out = {"n_joints": len(names), "mass_kg": round(float(_a(d.body_mass)[0].sum()), 3)}
    pick = [i for i, n in enumerate(names) if "Wheel" in n or "Caster" in n or "LZ" in n or "torso" in n or "Yaw" in n][:12]
    for k in ("joint_stiffness", "joint_damping", "joint_armature", "joint_friction_coeff", "joint_effort_limits", "joint_vel_limits"):
        try:
            v = _a(getattr(d, k))[0]
            out[k] = {names[i]: round(float(v[i]), 4) for i in pick}
        except Exception as e:  # noqa: BLE001
            out[k] = f"n/a {type(e).__name__}"
    v = art.root_physx_view
    for k in ("get_solver_position_iteration_counts", "get_solver_velocity_iteration_counts", "get_sleep_thresholds", "get_stabilization_thresholds"):
        try:
            out[k] = _a(getattr(v, k)()).reshape(-1)[:2].tolist()
        except Exception as e:  # noqa: BLE001
            out[k] = f"n/a {type(e).__name__}"
    try:
        out["disable_gravity"] = None
        out["fixed_base"] = bool(art.is_fixed_base)
    except Exception:  # noqa: BLE001
        pass
    return out


def usd_wheels(stage, root):
    """Authored physics attributes on the body's wheel / caster links and their colliders (USD as PhysX parsed it)."""
    from pxr import Usd, UsdPhysics

    out = {}
    for p in Usd.PrimRange(stage.GetPrimAtPath(root)):
        n = str(p.GetPath())
        if not (("Left_Wheel" in n or "Caster_FL" in n or n.endswith("AGV_link")) and (p.HasAPI(UsdPhysics.RigidBodyAPI) or p.HasAPI(UsdPhysics.CollisionAPI))):
            continue
        attrs = {a.GetName(): str(a.Get()) for a in p.GetAttributes() if a.HasAuthoredValue() and a.GetName().startswith(("physx", "physics:"))
                 and "Inertia" not in a.GetName() and "velocity" not in a.GetName().lower()}
        out[n.split(root)[-1]] = {"schemas": [str(s) for s in p.GetAppliedSchemas()], "attrs": attrs, "type": p.GetTypeName()}
        if len(out) > 12:
            break
    return out


def carb_physics():
    """The Kit physics settings that change how shapes are made (cylinders / cones) and how contacts are processed."""
    import carb

    s = carb.settings.get_settings()
    keys = ["/physics/collisionCylinderCustomGeometry", "/physics/collisionConeCustomGeometry", "/physics/collisionApproximateCylinders",
            "/physics/collisionApproximateCones", "/physics/disableContactProcessing", "/physics/numThreads", "/persistent/physics/numThreads",
            "/physics/updateToUsd", "/physics/updateVelocitiesToUsd", "/physics/useFastCache", "/physics/fabricUpdateTransformations",
            "/physics/suppressReadback", "/physics/physxDispatcher"]
    return {k: s.get(k) for k in keys}
