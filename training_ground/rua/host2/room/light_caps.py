"""Caps too light for the solver.  A 5 mm NMR tube's cap weighs 0.15 g; between two finger links of 50 g the contact solver gives it
0.4 .. 0.8 N at most and the fingertips go through its 1 mm wall onto the glass inside, so no grip on the cap ever counts and it cannot be
unscrewed.  Measured on pads_fume_hood / hood_clamp:C1 (slot 16, 16:55 .. 17:25): 0.15 g: fingers on the glass with 14 N, on the cap 0.7 N, 0 deg
counted in 98 deg of turn; 2 g: 2 .. 3 N on the cap alone, 23 of 23 deg counted, cap off and in the hand.
Inventory field cap_mass_min_kg (absent: nothing is changed): the caps of the task's own containers below it get that mass, their inertia scaled with it."""
from __future__ import annotations


def _torch(x):
    import torch

    if isinstance(x, torch.Tensor):
        return x.clone(), lambda t: t
    import warp as wp

    return wp.to_torch(x).clone(), lambda t: wp.from_torch(t.contiguous(), dtype=wp.float32)


def _index(like, n):
    import torch

    i = torch.arange(n, dtype=torch.int32)
    if isinstance(like, torch.Tensor):
        return i
    import warp as wp

    return wp.from_torch(i, dtype=wp.int32)


def raise_mass(view, least_kg: float):
    """The body's mass brought up to least_kg (inertia with it) -> (before, after) kg, None when it is that heavy already."""
    m0, i0 = view.get_masses(), view.get_inertias()
    m, back_m = _torch(m0)
    i, back_i = _torch(i0)
    was = float(m.flatten()[0])
    if was >= least_kg or was <= 0.0:
        return None
    k = least_kg / was
    ix = _index(m0, m.shape[0])
    view.set_masses(back_m(m * k), ix)
    view.set_inertias(back_i(i * k), ix)
    return was, float(_torch(view.get_masses())[0].flatten()[0])


def install(inner, inv) -> dict:
    least = float((inv or {}).get("cap_mass_min_kg") or 0.0)
    if least <= 0.0:
        return {}
    out, names = {}, getattr(inner.scene, "containers", None) or {}
    for cid in (inv.get("items") or {}):
        cap = f"{names.get(cid, cid)}_cap"
        if cap not in inner.env.scene.keys():
            continue
        a = inner.env.scene[cap]
        r = raise_mass(a.root_view if hasattr(a, "root_view") else a.root_physx_view, least)
        if r is not None:
            out[cid] = [round(1e3 * r[0], 3), round(1e3 * r[1], 3)]
    return {"least_g": round(1e3 * least, 3), "caps_g": out}
