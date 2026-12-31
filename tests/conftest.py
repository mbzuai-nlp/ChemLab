"""Test configuration for the public ChemLab release.

The release does not redistribute cached third-party source documents (outputs/**/sources, source_cache, raw/
folders, references/). Some tests re-hash those caches to prove provenance; when a cache is absent, the test is
reported as skipped with the missing path instead of failing. Contract checks with check_files=True skip only the
artifacts that release_manifest.json lists as not published.
After `tools/download_assets.py --data-only` the 3D files are not there: a test that reads an instrument's URDF, GLB, Blender file or
meshes is skipped too, as long as that instrument has none of them (a single missing file is still a failure).
"""
import json
import re
import sys
from pathlib import Path

import pytest

UNPUBLISHED = ("/outputs/", "/references/", "/raw/", "source_cache", "/sources/", "/vendor/")
FILES_3D = (".urdf", ".glb", ".blend", ".obj", ".stl")


def _unpublished(exc):
    name = getattr(exc, "filename", None)
    return isinstance(exc, FileNotFoundError) and name and any(k in str(name) for k in UNPUBLISHED)


def _without_3d_files(exc):
    """The instrument's folder when ``exc`` is about a 3D file and the folder holds none (--data-only), else None."""
    return _bare_folder(getattr(exc, "filename", None)) if isinstance(exc, FileNotFoundError) else None


def _bare_folder(path):
    """The instrument's folder when ``path`` is a 3D file in it and it holds none at all, else None."""
    p = Path(str(path or ""))
    if not (p.suffix in FILES_3D or "meshes" in p.parts or "textures" in p.parts) or "assets" not in p.parts:
        return None
    d = next((d for d in p.parents if (d / "asset.contract.json").is_file()), None)
    return d if d and not any(q.suffix in FILES_3D for q in d.rglob("*")) else None


def _release_validator():
    """Contracts list the files of the original build; release_manifest.json names the artifacts this release does not ship.
    validate_contract(..., check_files=True) reports those as missing files. Drop exactly those reports, so every shipped
    file is still checked, including its sha256 pin."""
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "skills" / "chemistry-lab-assets" / "scripts"))
    try:
        import asset_tool
        manifest = json.load(open(root / "release_manifest.json", encoding="utf-8"))["assets"]
    except Exception:  # noqa: BLE001
        return
    real = asset_tool.validate_contract
    missing = re.compile(r"^\$\.artifacts\.(.+)\.path: the available file is missing or not a plain file: ")

    def validate_contract(contract, asset_root=None, check_files=False, schema=None):
        errors = real(contract, asset_root, check_files=check_files, schema=schema)
        if not check_files or not isinstance(contract, dict):
            return errors
        rows = (manifest.get(contract.get("asset_type_id")) or {}).get("not_published") or {}
        unpublished = {a for ids in rows.values() for a in ids}
        unpublished |= {a for a, x in (contract.get("artifacts") or {}).items()
                        if isinstance(x, dict) and x.get("path") and _bare_folder(Path(asset_root or ".").absolute() / x["path"])}
        return [e for e in errors if not ((m := missing.match(e)) and m.group(1) in unpublished)]

    asset_tool.validate_contract = validate_contract


_release_validator()


def pytest_collectstart(collector):
    """Several instruments have an example_setup.py of their own; every test file gets its own one."""
    if isinstance(collector, pytest.Module):
        sys.modules.pop("example_setup", None)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if call.excinfo is None or call.when not in ("setup", "call"):
        return
    if _unpublished(call.excinfo.value):
        why = f"needs an unpublished source cache ({call.excinfo.value.filename})"
    elif _without_3d_files(call.excinfo.value):
        why = f"needs the 3D files: python tools/download_assets.py {_without_3d_files(call.excinfo.value).name}"
    else:
        return
    rep.outcome = "skipped"
    rep.longrepr = (str(item.path), item.location[1] or 0, f"Skipped: {why}")
