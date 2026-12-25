"""The lab's friction rule for a robot's gripping pads, bound to a hand's links (12-22 h2plus; the G1-D's session has carried the same lines since the picks
area's work and keeps them: its code identity is frozen).

HOST2_FINGER_SKIN=1 (rua/rl_lab/host_up.sh sets it; default "0" = as before) gives the finger, thumb and palm colliders the material SKIN when the robot is
made.  Without it those links have no material: PhysX's default 0.5 / 0.5, which the lab's table turns into 0.5 / 0.4 on glass and 0.30 / 0.26 on a PP cap."""
import os

ENV = "HOST2_FINGER_SKIN"
SKIN = (0.75, 0.70, "max")      # static, dynamic, combine mode: the lab build's rule "pad - anything is exactly 0.75 / 0.70" (chemlab_embodied/phys1214_materials.py PAD_PAIR)


def bind(stage, robot_prim, is_hand_link) -> int:
    """Bind the pad material to every rigid link of the robot whose name is_hand_link accepts; returns how many (0 with the setting off).  Before sim.reset().
    On the link prims, stronger than what lies below: finger meshes inside instances take it from their link."""
    if os.environ.get(ENV, "0") != "1":
        return 0
    from pxr import Sdf, Usd, UsdPhysics, UsdShade

    mat = UsdShade.Material.Define(stage, robot_prim.rstrip("/") + "_finger_material")
    p = mat.GetPrim()
    api = UsdPhysics.MaterialAPI.Apply(p)
    api.CreateStaticFrictionAttr(SKIN[0])
    api.CreateDynamicFrictionAttr(SKIN[1])
    api.CreateRestitutionAttr(0.0)
    p.AddAppliedSchema("PhysxMaterialAPI")
    p.CreateAttribute("physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token).Set(SKIN[2])
    n = 0
    for q in Usd.PrimRange(stage.GetPrimAtPath(robot_prim)):
        if q.HasAPI(UsdPhysics.RigidBodyAPI) and is_hand_link(q.GetName()):
            UsdShade.MaterialBindingAPI.Apply(q).Bind(mat, bindingStrength=UsdShade.Tokens.strongerThanDescendants, materialPurpose="physics")
            n += 1
    return n
