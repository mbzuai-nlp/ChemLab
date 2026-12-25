"""What the scene sets up when a pipette / scrape step starts: the tool episode (the planned strokes and their work points; a pipette into a hanging syringe is the scene's syringe draw); the episode's caps grow with the planned strokes.

begin(sess, ctx, cid, own, plan, args): sess = the primitives' session of this step (rua.isaac.primitives.RuaSession, main thread),
ctx = the step's start context the judge will read (already holds container, plan, gesture, instrument, the collateral baseline and
the own container's start position), cid / own = the step's own container (chemlab id / scene name, or None), plan = chemlab's
resolved plan, args = the command's positional arguments.  (12-17: moved here from RuaSession._start, statement for statement.)"""
from __future__ import annotations

from contextlib import contextmanager

from rua import api as A


def doors_seen(st, opened, read) -> tuple:
    """The doors of an enclosure (a balance's draft shield, a dosing chamber) as the scene has them: (st, opened) of the build's
    enclosure.door_state with every joint the scene can tell laid over.  read(joint) -> its position, None = not in the scene.  Pure."""
    st, opened, side = dict(st), dict(opened), []
    for j in ("door_left_joint", "door_right_joint", "door_top_joint", "side_door_left_joint", "side_door_right_joint"):      # slides, m
        v = read(j) if j in st else None
        if v is not None:
            st[j] = v = round(max(0.0, float(v)), 3)          # whole mm: the build keeps its boxes by this value
            if j.startswith("side_"):
                side.append(v)
            else:
                opened[j.split("_")[1]] = v
    if side:
        opened["side"] = min(side)
    if "front" in opened:                                      # the dosing chamber's front leaf, hinged at its top: 0.4 m long (its URDF)
        v = read("front_door_joint")
        if v is not None:
            opened["front"] = round(0.4 * abs(float(v)), 3)
            for j in ("front_door_joint", "front_door_lever_joint"):
                st.pop(j, None)
                if opened["front"] > 0.05:                      # the build's own rule: an open front leaf is out of the way
                    st[j] = "off"
    return st, opened


@contextmanager
def scene_doors(inner):
    """12-22: a pipetting or a scrape on a balance's pan is planned through its doors, and the planner asks the scene's own world
    whether they are open.  That world is never told what a hand (or the helper) opened in the scene: it said "doors closed" with the top
    door open 109 mm, and the step had no tool plan (lab 2: icp k 28, 42, 172, water k 162).  So for the length of the planning the doors
    stand where the scene's joints are; an instrument the scene does not have, or a joint it does not know, stays as the world says."""
    from matterix_tasks.chemlab_embodied import enclosure as EN

    said = EN.door_state
    try:
        joint = inner.attach_gestures().runner.joint_value
    except Exception:  # noqa: BLE001 - no scene to ask (offline stand-ins): the world's word stays
        yield
        return

    def door_state(world, iid):
        def read(j):
            try:
                return joint(iid, j)
            except Exception:  # noqa: BLE001
                return None
        return doors_seen(*said(world, iid), read)
    EN.door_state = door_state
    try:
        yield
    finally:
        EN.door_state = said


def _begin(cls, sess, ctx, cid, own, plan, args) -> None:
    inner = sess.inner
    # 12-10 (amendment TL): model-driven tool use (rua/isaac/tool_rua.py)
    from rua.isaac import tool_rua as TU

    wd = getattr(inner, "world", None)
    if wd is None:
        try:
            from rua.isaac import step_reset as SR

            wd = (SR.GATE.captured or {}).get("world")
        except Exception:  # noqa: BLE001
            wd = None
    from rua.isaac import syringe_rua as SY                 # 12-13 (amendment SY): a pipette into a syringe = the scene's syringe draw
    from rua.host2 import syringe_plunger as SPL
    from rua.host2 import syringe_hand as SH                # 12-22: on a body with two hands a syringe out of a stand is filled as a person does it (HOST2_SYRINGE_HAND=1)
    with scene_doors(inner):
        sess.tooluse = SPL.start(sess, cls, plan, wd) or SH.start(sess, cls, plan, wd) or SY.start(sess, cls, plan, wd) or TU.ToolUse(sess, cls, plan, wd)      # (HOST2_SYRINGE_PLUNGER; None without such a syringe): the draw by the plunger's own way
    ctx["tooluse"] = sess.tooluse
    if not sess.tooluse.error:                     # 12-12 HS-4: the caps of this episode follow the planned strokes
        sess.max_prims, sess.wall_s = A.episode_caps(getattr(sess.tooluse, "strokes", None))


def begin(sess, ctx, cid, own, plan, args) -> None:
    _begin('pipette', sess, ctx, cid, own, plan, args)
