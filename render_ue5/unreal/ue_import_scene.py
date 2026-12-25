"""Import a scene made by build_ue_stage.py into the Unreal project (runs INSIDE the editor; started by ue.sh import).

Reads $CHEMLAB_UE5_HOME/scenes/<name>/scene.usda, makes the level /Game/ChemLab/<name>/Level and the assets beside it.  Every
/Root/Bodies/<rb_*> and /Root/Static/<st_*> prim is kind=component, so the importer makes one static mesh and one component of it.
Nanite off.  Writes ue_import.json next to the scene: which bodies have a component, how long it took.
"""
from __future__ import annotations

import json
import os
import re
import time

import unreal

NAME = os.environ["CHEMLAB_UE5_SCENE"]
HOME = os.environ.get("CHEMLAB_UE5_HOME") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work")
SCN = f"{HOME}/scenes/{NAME}"
LEVEL = f"/Game/ChemLab/{NAME}/Level"


def setp(obj, name, value):
    try:
        obj.set_editor_property(name, value)
    except Exception as e:  # noqa: BLE001
        unreal.log_warning(f"[chemlab import] {name}: {e}")


def main():
    t0 = time.time()
    if unreal.EditorAssetLibrary.does_directory_exist(f"/Game/ChemLab/{NAME}"):        # a re-import replaces the whole scene
        unreal.EditorAssetLibrary.delete_directory(f"/Game/ChemLab/{NAME}")
    if not unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).new_level(LEVEL):
        raise RuntimeError(f"new_level {LEVEL} failed")
    opt = unreal.UsdStageImportOptions()
    for k, v in [("import_actors", True), ("import_geometry", True), ("import_materials", True), ("import_skeletal_animations", False),
                 ("import_level_sequences", False), ("import_groom_assets", False), ("import_sounds", False),
                 ("import_only_used_materials", True), ("purposes_to_import", 1 | 4), ("nanite_triangle_threshold", 2**31 - 1),
                 ("share_assets_for_identical_prims", True), ("prim_path_folder_structure", False), ("use_prim_kinds_for_collapsing", True),
                 ("kinds_to_collapse", 2), ("merge_identical_material_slots", True), ("material_purpose", "preview"),
                 ("render_context_to_import", "universal")]:
        setp(opt, k, v)
    task = unreal.AssetImportTask()
    task.set_editor_property("filename", f"{SCN}/scene.usda")
    task.set_editor_property("destination_path", f"/Game/ChemLab/{NAME}/Assets")
    task.set_editor_property("automated", True)
    task.set_editor_property("replace_existing", True)
    task.set_editor_property("save", True)
    task.set_editor_property("options", opt)
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    n_obj = len(list(task.get_editor_property("imported_object_paths") or []))
    # The importer gives every UsdPreviewSurface the OPAQUE parent, whatever its opacity: glassware (opacity 0.15-0.6) then came out
    # invisible (masked away).  Materials with opacity < 1 are re-parented to the importer's own translucent two-sided parent.
    trans = unreal.load_asset("/USDCore/Materials/UsdPreviewSurfaceTranslucentTwoSided")
    n_trans = 0
    for p in unreal.EditorAssetLibrary.list_assets(f"/Game/ChemLab/{NAME}/Assets", recursive=True):
        m = unreal.load_asset(p)
        if not isinstance(m, unreal.MaterialInstanceConstant):
            continue
        try:
            op = unreal.MaterialEditingLibrary.get_material_instance_scalar_parameter_value(m, "Opacity")
        except Exception:  # noqa: BLE001
            continue
        if op < 0.999 and trans is not None:
            unreal.MaterialEditingLibrary.set_material_instance_parent(m, trans)
            unreal.EditorAssetLibrary.save_loaded_asset(m)
            n_trans += 1
    unreal.log(f"[chemlab import] translucent materials: {n_trans}")
    acts = unreal.get_editor_subsystem(unreal.EditorActorSubsystem).get_all_level_actors()
    kinds, labels = {}, {}
    for a in acts:                    # the importer makes ONE actor (label Root) holding a component per collapsed prim: <prim>_<k>
        k = a.get_class().get_name()
        kinds[k] = kinds.get(k, 0) + 1
        labels.setdefault(a.get_actor_label(), []).append(k)
        for c in a.get_components_by_class(unreal.SceneComponent):
            nm = re.sub(r"_\d+$", "", c.get_name())
            if nm.startswith(("rb_", "st_")):
                labels.setdefault(nm, []).append(c.get_class().get_name())
                if nm.startswith("rb_"):
                    c.set_mobility(unreal.ComponentMobility.MOVABLE)
    bodies = json.load(open(f"{SCN}/bodies.json"))["bodies"]
    have = {n: (v["prim"] in labels) for n, v in bodies.items()}
    unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).save_current_level()
    unreal.EditorLoadingAndSavingUtils.save_dirty_packages(True, True)
    rep = {"scene": NAME, "level": LEVEL, "import_s": round(time.time() - t0, 1), "imported_objects": n_obj, "actor_classes": kinds,
           "bodies_with_actor": sum(have.values()), "bodies_without_actor": [n for n, ok in have.items() if not ok],
           "labels": sorted(labels)[:4000], "translucent_materials": n_trans}
    json.dump(rep, open(f"{SCN}/ue_import.json", "w"), indent=1)
    unreal.log(f"[chemlab import] done {json.dumps({k: v for k, v in rep.items() if k != 'labels'})}")


try:
    main()
finally:
    unreal.SystemLibrary.quit_editor()
