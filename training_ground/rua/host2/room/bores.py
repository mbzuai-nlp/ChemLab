"""places in a bore that runs level (a tube furnace's work tube, an injection port in an instrument's front).

The build's slot row gives such a slot's frame along the bore, and everything else in the lab reads a place as "stands upright, heading 0".  Set at the open, for
the places the task's inventory names under 'uses' only (no such place: nothing is touched):
- an item that goes in along its own axis (the build's axis mounts, skills_mount.JOINT_DATA: a syringe's tip in a Luer port) rests with its axis along the port:
  Target.item_rot_w says so (read by where(), the facts, the rewards and the helper), and it counts as there only when the build's own mount test calls it seated
  (hang_judge._mount_offsets: across, along and tilt against the port's axis; stricter than where()'s own 40 mm);
  The port's own fit holds it there, as the build does at the end of its own place step (skills_mount.MountJoints: 'friction fit'): the joint goes on when it is seated
  and no hand holds it, off when a hand holds it or it is written elsewhere.  The helper writes an item 2 mm above its rest and lifts it when it is pushed; in a bore
  with 0.14 mm of play that left the tip outside, so an item written at its port gets the build's exact seat pose and the joint at once;
  Ports for a syringe's tip are taken in whichever way they point, and as they stand now: a port can ride on a part of the instrument that turns (the channels under
  the NanoAssemblr's rotating block: straight down with the block down, 77 deg off the vertical with it up);
- any other item (a combustion boat) lies in the bore: the slot's hold must not turn it to the slot's frame, which stands it on its end (the build's own rod verbs
  switch that off with tools_extra._slots_upright, nobody else did), and its rest heading has its long side along the bore.
"""
import copy
import math
import os

LEVEL_Z = 0.7                      # a slot row's insert axis with less than this along the vertical runs level


def _row(unit, slot):
    from matterix_tasks.chemlab_embodied import scene_more as SMO

    try:
        r = (SMO.slot_rule(unit, slot) or {}).get("row")
    except Exception:  # noqa: BLE001 - an instrument without slot rules
        return None
    ax = [float(c) for c in ((r or {}).get("insert_axis") or (0.0, 0.0, 1.0))]
    return r if r and abs(ax[2]) < LEVEL_Z else None


def _q_z_to(a):
    """(x, y, z, w) of the shortest turn that takes +z to the unit vector a."""
    w = 1.0 + float(a[2])
    if w < 1e-6:
        return (1.0, 0.0, 0.0, 0.0)
    n = math.sqrt(a[0] ** 2 + a[1] ** 2 + w * w)
    return (-a[1] / n, a[0] / n, 0.0, w / n)


def _long_side(inner, n):
    """The heading (rad) of the item's longer side in its own frame: 0 = its x side, pi / 2 = its y side (its geometry's box)."""
    import isaaclab.sim as sim_utils
    from pxr import Usd, UsdGeom

    p = sim_utils.get_current_stage().GetPrimAtPath(inner.env.scene[n].cfg.prim_path.replace("env_.*", f"env_{int(getattr(inner, 'env_index', 0))}"))
    s = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"]).ComputeUntransformedBound(p).ComputeAlignedRange().GetSize()
    return 0.0 if s[0] >= s[1] else math.pi / 2


def _hangs(unit, slot):
    """(HOST2_SPRAY_VESSEL, else never): the place is a vessel's hang under its seat (the spray dryer's collection vessel under the cover): held
    by the same fit as a tip in its port, seated by the same test."""
    from rua.host2 import spray_vessel as SV

    return SV.hangs(unit, slot)


NEAR_M = 0.06                      # a write this near to the port's seat means the port (the helper's lifts go up to 50 mm)


def _tip_first(unit, slot):
    """The slot is a port for a syringe's tip (the build's axis mounts)."""
    from matterix_tasks.chemlab_embodied import skills_mount as MNT

    d = MNT.JOINT_DATA.get(unit)
    return bool(d and slot in d["slots"] and {**d, **((d.get("slot_over") or {}).get(slot) or {})}.get("tip_first"))


def _hold_in_port(inner, st):
    """The port's fit, once per env step and at every write of the helper."""
    from matterix_tasks.chemlab_embodied import god_assist as GA, hang_judge as HJ, skills_mount as MNT

    mj = inner.__dict__.setdefault("_mount_joints", MNT.MountJoints(inner))
    ports, live = st["ports"], st["live"]                # {body name: [(container, location, the seat at the open), ...]}; live(...) = (target, mount info) as it stands now
    write0, hook0 = GA._write_pose, inner.step_hook

    def on(n, mi):
        return mj.joint_on(mi["iid"], mi["link"], n, {"joint": mi["data"]["joint"], "hold": mi["data"]["hold"], "slot": mi["slot"]}, asset_slot=mi.get("asset_slot"))

    def seat(n, mi):
        from matterix_tasks.chemlab_embodied import crosswalk as X

        bo = float(X.asset_spec(inner.scene.assets[n]).get("base_offset_m", 0.0))
        return tuple(float(mi["base"][i]) + bo * float(mi["axis"][i]) for i in range(3)), _q_z_to([float(c) for c in mi["axis"]])

    def write(ex, name, p, q):
        if ex is inner and name in ports:
            at = [(math.dist(seat(name, mi)[0], tuple(float(c) for c in p)), i, mi) for i, (cid, loc, _s) in enumerate(ports[name]) for _t, mi in [live(cid, name, loc)] if mi]
            d, _i, mi = min(at) if at else (1.0, 0, None)
            if d < NEAR_M:
                if (mj.on.get(name) or {}).get("slot") != mi["slot"]:
                    mj.joint_off(name)
                    write0(ex, name, *seat(name, mi))
                    on(name, mi)
                return
            mj.joint_off(name)
        write0(ex, name, p, q)

    # (HOST2_PORT_FIT=1; 0 = as before): a Luer slip cone holds the tip from the moment it is pushed home, a hand on the barrel or not.
    # The old rule waited for "no hand holds it", and this hook looks once an env step: a hand that had pushed the tip home (seated: 0.0 mm across, +0.2 mm
    # along) opened, the syringe dropped out of the 1.5 mm it may be off the axis before the next look, and the instrument's slot hold caught it at the
    # slot's own point, 6.8 mm short of the seat: "off the port" (lab 2, water k 47, three tries).  Now the fit goes on when the tip is seated; the hand that
    # pushed it home does not take it off again, any later grip does (the pick), as before.
    fit_in_hand = os.environ.get("HOST2_PORT_FIT", "0") == "1"
    pushed = st.setdefault("pushed_home", set())

    def hand_on(n):
        try:
            return bool(inner.held(n)) or n in (getattr(inner, "hand_grips", None) or (lambda: ()))()
        except Exception:  # noqa: BLE001
            return bool(inner.held(n))

    taken = st.setdefault("taken_out", set())                # gripped while the cone held it: no fit again before it has left the seat or the hand
    # (HOST2_SPRAY_VESSEL; without it the set is empty and nothing here differs): a vessel that hangs under its seat by a nut or clip.  The build's own
    # rule for such a mount is "grip, the joint off, down the axis, out" (skills_mount, P5): the hand that grips it opens the nut.  "Held" (nothing else carries it)
    # cannot be the test here: the rim lies under the cover, and the cover presses on it as soon as fingers squeeze (measured: 11.7 N, the grip 11 to 14 N a finger).
    # So for these the fit works as HOST2_PORT_FIT has it for a cone: on when seated, the hand that brought it home does not take it off, any later grip does.
    hang = {n for n, rows in ports.items() if any(_hangs((loc or {}).get("instrument"), (loc or {}).get("slot")) for _c, loc, _s in rows)}

    from rua.host2 import spray_vessel as _SVM

    left = st.setdefault("hang_left", {})                    # a hanging vessel whose nut a grip has opened: has it left its seat since?

    def hang_look(n, rows):
        """One look at a hanging vessel.  Nut on: a hand that grips it opens the nut (not the hand that has just brought it home, until that hand lets go).
        Nut off: with the rim up at the seal (spray_vessel.nut_takes) the nut goes on again - in the hand that brought the vessel back up, or when the hand
        that opened it lets go without having drawn it down; not while the grip that opened the nut still has it there.  Anywhere else nothing holds it but
        the hand."""
        if n in mj.on:
            if n in pushed:
                if not hand_on(n):
                    pushed.discard(n)
            elif hand_on(n):
                mj.joint_off(n)
                left[n] = False
            return
        pushed.discard(n)
        pos = [float(c) for c in inner.pose(n)[0]]
        for cid, loc, s0 in rows:
            if math.dist(pos, s0) < 0.45:
                t, mi = live(cid, n, loc)
                m = HJ._mount_offsets(inner, n, t) if mi else None
                if m and _SVM.nut_takes(m):
                    hand_ = hand_on(n)
                    if hand_ and not left.get(n, True):
                        return
                    on(n, mi)
                    if hand_:
                        pushed.add(n)
                    left.pop(n, None)
                    return
        left[n] = True

    def hook(ex):
        if hook0 is not None:
            hook0(ex)
        for n, rows in ports.items():
            if n in hang:
                hang_look(n, rows)
                continue
            fih = fit_in_hand
            if n in mj.on:
                if n in pushed:
                    if not hand_on(n):
                        pushed.discard(n)                                    # the hand that pushed it home has let go
                elif inner.held(n):
                    mj.joint_off(n)
                    if fih:
                        taken.add(n)
                continue
            pushed.discard(n)
            pos, seated = [float(c) for c in inner.pose(n)[0]], False
            for cid, loc, s0 in rows:
                if math.dist(pos, s0) < 0.45 and (fih or not inner.held(n)):          # (near where the port was at the open: a turning part carries it 0.1 m)
                    t, mi = live(cid, n, loc)
                    m = HJ._mount_offsets(inner, n, t) if mi else None
                    if m and m["seated"]:
                        seated = True
                        if n in taken and hand_on(n):                        # the grip that took it off the fit is still drawing it out of the cone
                            break
                        taken.discard(n)
                        on(n, mi)
                        if fit_in_hand and hand_on(n):
                            pushed.add(n)
                        break
            if not seated:
                taken.discard(n)

    GA._write_pose, inner.step_hook = write, hook
    st.update(write0=write0, hook0=hook0, hook=hook, mj=mj)


def install(inner, uses, locate) -> dict:
    """uses: the inventory's [[container, 'unit:slot', station], ...]; locate(inner, place name) -> world location.  -> what was set, for the record."""
    from matterix_tasks.chemlab_embodied import hang_judge as HJ, skills_mount as MNT

    scene, st = inner.scene, inner.__dict__.get("_room_bores")
    if st is not None:                                   # an earlier open on the same scene: its wrappers come off first
        scene.target, scene.rest_yaw, inner.where = st["target"], st["rest_yaw"], st["where"]
        if st.get("mj") is not None:
            from matterix_tasks.chemlab_embodied import god_assist as GA

            GA._write_pose = st["write0"]
            if inner.step_hook is st["hook"]:
                inner.step_hook = st["hook0"]
            for n in list(st["ports"]):
                st["mj"].joint_off(n)
        inner.__dict__.pop("_room_bores")
    along, lying, out, ports, seen = {}, {}, {}, {}, {}
    target0 = scene.target

    def live(cid, n, loc):
        """The port's target and mount info as the port stands now (worked out again only when the part it rides on has moved)."""
        t = target0(dict(loc), cid)
        sig = [round(float(c), 5) for c in t.rest_w] + [round(float(c), 5) for r in (getattr(t, "link_live", None) or {}).get("R", ()) for c in r]
        if (seen.get((cid, t.key)) or (None,))[0] != sig:
            seen[(cid, t.key)] = (sig, MNT.mount_info(scene, t, n))
        return t, seen[(cid, t.key)][1]

    for cid, key, *_ in uses:
        n = (getattr(scene, "containers", None) or {}).get(cid)
        loc = locate(inner, key) if n is not None and ":" in str(key) else None
        unit, slot = (loc or {}).get("instrument"), (loc or {}).get("slot")
        row = _row(unit, slot) if unit and slot else None
        t = scene.target(dict(loc), cid) if row or (unit and slot and (_tip_first(unit, slot) or _hangs(unit, slot))) else None
        if t is None or n not in inner.env.scene.keys():
            continue
        mi = MNT.mount_info(scene, t, n)
        if mi is not None:
            along[(cid, t.key)] = (n, dict(loc))
            ports.setdefault(n, []).append((cid, dict(loc), [float(c) for c in mi["seat"]]))
            out[f"{cid} @ {t.key}"] = f"goes in along its axis ({mi['data'].get('joint')})"
            continue
        if row is None:
            continue
        inner._slots_upright(unit, (row["name"],))
        sp = ((getattr(getattr(inner.P(f"{unit}/SlotAttach"), "cfg", None), "objects", None) or {}).get(n)) or {}
        if row["name"] in (sp.get("fits") or ()):            # its hold, asked by the helper to take the item, writes the slot's frame onto it: on its end in the bore
            sp["fits"] = [s for s in sp["fits"] if s != row["name"]]
        a, c, s = row["insert_axis"], math.cos(float(t.yaw_w)), math.sin(float(t.yaw_w))
        yaw = math.atan2(s * float(a[0]) + c * float(a[1]), c * float(a[0]) - s * float(a[1])) - _long_side(inner, n)
        lying[(cid, t.key)] = math.atan2(math.sin(yaw), math.cos(yaw))
        out[f"{cid} @ {t.key}"] = f"lies in the bore, heading {math.degrees(lying[(cid, t.key)]):.0f} deg; the slot does not turn it"
    if not out:
        return out
    yaw0, where0 = scene.rest_yaw, inner.where

    def target(loc, cid=None, *a, **k):
        t = target0(loc, cid, *a, **k)
        a = along.get((cid, getattr(t, "key", None)))
        mi = live(cid, *a)[1] if a is not None else None
        if mi is not None:
            t = copy.copy(t)
            t.item_rot_w = _q_z_to([float(c) for c in mi["axis"]])
            if mi["data"].get("mouth_along_m"):          # the slot row is not at the port: the place is where the item stands when it is in
                if getattr(t, "link_live", None) is None:
                    r0 = tuple(float(c) for c in t.rest_w)
                    t.link_live = {"R": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), "p_now": r0, "p_zero": r0, "rest0": r0, "yaw0": float(t.yaw_w), "link": mi["link"]}
                t.rest_w = tuple(float(c) for c in mi["base"])       # (link_live: what the build's mount computation starts from)
        return t

    def rest_yaw(cid, t=None):
        y = lying.get((cid, getattr(t, "key", None)))
        return yaw0(cid, t) if y is None else y

    def where(obj):
        loc, text, nums = where0(obj)
        cid = (getattr(scene, "cid_of", None) or {}).get(obj)
        if not loc or (cid, text) not in along:
            return loc, text, nums
        m = HJ._mount_offsets(inner, obj, target0(dict(loc), cid))
        if m is None or m["seated"]:
            return loc, text, dict(nums, seat=m)
        return None, f"off the port {text}: {m['across_mm']} mm across, {m['along_mm']:+.1f} mm along, {m['tilt_deg']} deg off its axis", dict(nums, seat=m)

    st = inner.__dict__["_room_bores"] = {"target": target0, "rest_yaw": yaw0, "where": where0, "ports": ports, "live": live}
    scene.target, scene.rest_yaw, inner.where = target, rest_yaw, where
    if ports:
        _hold_in_port(inner, st)
    return out
