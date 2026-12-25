"""Import a whole lab into the Unreal project, with Nanite (runs INSIDE the editor's Python; started by ue.sh import-lab).

    env CHEMLAB_UE5_USD     the stage written by usd_for_ue5.py (every material as a UsdPreviewSurface)
    env CHEMLAB_UE5_LEVEL   level to create (default /Game/ChemLab/Lab/Level)
    env CHEMLAB_UE5_NANITE  Nanite from this many triangles on (default 5000; 0 = Nanite off)
Meshes, materials and textures go to Assets beside the level; meshes and lights become actors of the new level, which is saved.
"""
from __future__ import annotations

import os
import time

import unreal

USD = os.environ["CHEMLAB_UE5_USD"]
LEVEL = os.environ.get("CHEMLAB_UE5_LEVEL", "/Game/ChemLab/Lab/Level")
NANITE = int(os.environ.get("CHEMLAB_UE5_NANITE", "5000"))


def setp(obj, name, value):
    try:
        obj.set_editor_property(name, value)
    except Exception as e:  # noqa: BLE001
        unreal.log_warning(f"[chemlab import] {name}: {e}")


def main():
    t0 = time.time()
    lvl = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    lvl.new_level(LEVEL)
    opt = unreal.UsdStageImportOptions()
    setp(opt, "import_actors", True)
    setp(opt, "import_geometry", True)
    setp(opt, "import_materials", True)
    setp(opt, "import_skeletal_animations", False)
    setp(opt, "import_level_sequences", False)
    setp(opt, "import_groom_assets", False)
    setp(opt, "import_sounds", False)
    setp(opt, "import_only_used_materials", True)
    setp(opt, "purposes_to_import", 1 | 4)  # default + render (Hydra/RTX default), no proxy/guide
    setp(opt, "nanite_triangle_threshold", NANITE if NANITE > 0 else 2**31 - 1)
    setp(opt, "share_assets_for_identical_prims", True)
    setp(opt, "prim_path_folder_structure", False)
    try:
        opt.set_editor_property("fallback_collision_type", unreal.UsdCollisionType.NO_COLLISION)
    except Exception as e:  # noqa: BLE001
        unreal.log_warning(f"[chemlab import] collision: {e}")
    task = unreal.AssetImportTask()
    task.set_editor_property("filename", USD)
    task.set_editor_property("destination_path", LEVEL.rsplit("/", 1)[0] + "/Assets")
    task.set_editor_property("automated", True)
    task.set_editor_property("replace_existing", True)
    task.set_editor_property("save", True)
    task.set_editor_property("options", opt)
    unreal.log(f"[chemlab import] start {USD}")
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    paths = list(task.get_editor_property("imported_object_paths") or [])
    unreal.log(f"[chemlab import] imported objects: {len(paths)} in {time.time() - t0:.0f}s")
    acts = unreal.get_editor_subsystem(unreal.EditorActorSubsystem).get_all_level_actors()
    kinds = {}
    for a in acts:
        k = a.get_class().get_name()
        kinds[k] = kinds.get(k, 0) + 1
    unreal.log(f"[chemlab import] actors: {kinds}")
    lvl.save_current_level()
    unreal.EditorLoadingAndSavingUtils.save_dirty_packages(True, True)
    unreal.log(f"[chemlab import] saved {LEVEL} after {time.time() - t0:.0f}s")
    if os.environ.get("CHEMLAB_UE5_QUIT", "1") == "1":
        unreal.SystemLibrary.quit_editor()


main()
