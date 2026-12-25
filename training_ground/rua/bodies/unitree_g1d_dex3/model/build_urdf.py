"""Builds g1_d_with_dex3_1.urdf: Unitree's official G1-D body with its Dex1-1 grippers replaced by Dex3-1 hands.

Sources (rua/bodies/_vendor/unitree_ros, github.com/unitreerobotics/unitree_ros, BSD-3-Clause, commit in _vendor/SOURCE.txt):
  robots/g1_d_description/g1_d_with_dex1_1.urdf          the body (chassis, 2-stage column, waist pitch + yaw, two 7-joint arms)
  robots/dexterous_hand_description/dex3_1/dex3_1_{l,r}.urdf   the hands (7 joints each)
  robots/g1_description/g1_29dof_with_hand_rev_1_0.urdf  where Unitree mounts the Dex3-1 palm on the same wrist (the G1-D arm's
                                                         joint offsets are identical to the G1's: checked below)
Nothing is tuned here: every number comes from those files.  Run: python3 -I build_urdf.py
"""
import copy
import os
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
V = os.path.join(HERE, "..", "..", "_vendor", "unitree_ros", "robots")
BODY = os.path.join(V, "g1_d_description", "g1_d_with_dex1_1.urdf")
HAND = os.path.join(V, "dexterous_hand_description", "dex3_1", "dex3_1_{s}.urdf")
G1 = os.path.join(V, "g1_description", "g1_29dof_with_hand_rev_1_0.urdf")
OUT = os.path.join(HERE, "g1_d_with_dex3_1.urdf")


def joints(root):
    return {j.get("name"): j for j in root.findall("joint")}


def main():
    body = ET.parse(BODY).getroot()
    g1 = ET.parse(G1).getroot()
    jb, jg = joints(body), joints(g1)
    for side in ("left", "right"):                           # the same arm: the G1's hand mount is valid on the G1-D
        for n in ("shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"):
            a, b = jb[f"{side}_{n}_joint"].find("origin").get("xyz").split(), jg[f"{side}_{n}_joint"].find("origin").get("xyz").split()
            assert all(abs(float(x) - float(y)) < 1e-6 for x, y in zip(a, b)), (side, n, a, b)
        assert jb[f"{side}_dex1_base_joint"].find("parent").get("link") == f"{side}_wrist_yaw_link"
    for el in list(body):                                    # the Dex1-1 gripper (base, two fingers, its camera) goes
        name = el.get("name") or ""
        if el.tag in ("link", "joint") and "dex1" in name.lower():
            body.remove(el)
    for el in body.iter("mesh"):                             # body meshes stay where Unitree put them
        el.set("filename", "../../_vendor/unitree_ros/robots/g1_d_description/" + el.get("filename"))
    for side, s in (("left", "l"), ("right", "r")):
        hand = ET.parse(HAND.format(s=s)).getroot()
        for el in hand.iter("mesh"):
            el.set("filename", "../../_vendor/unitree_ros/robots/dexterous_hand_description/dex3_1/" + el.get("filename"))
        body.append(copy.deepcopy(jg[f"{side}_hand_palm_joint"]))    # fixed, wrist_yaw_link -> hand_palm_link, Unitree's offset
        for el in hand:
            if el.tag in ("link", "joint"):
                body.append(el)
    body.set("name", "G1_D_Dex3_1")
    names = [e.get("name") for e in body.findall("link")]
    assert len(names) == len(set(names))
    kids = {j.find("child").get("link") for j in body.findall("joint")}
    assert set(names) - kids == {"AGV_link"}, set(names) - kids        # one tree, rooted at the chassis
    ET.indent(body)
    ET.ElementTree(body).write(OUT, xml_declaration=True, encoding="utf-8")
    mov = [j for j in body.findall("joint") if j.get("type") != "fixed"]
    mass = sum(float(l.find("inertial/mass").get("value")) for l in body.findall("link") if l.find("inertial/mass") is not None)
    print(f"{OUT}: {len(names)} links, {len(mov)} moving joints, {mass:.2f} kg")


main()
