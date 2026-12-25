"""B4: perception providers (CONTRACT.md section 4).

  truth     simulator poses in the scene-graph schema; debug/plumbing only, flagged; only when the config names it
  detector  X-Harness PerceptionClient (Grounding DINO + SAM 2 + depth) on real frames; refuses placeholder frames

The returned object is what a program gets as ``vision``: X-Harness Vision's public methods, text and budgets.
"""
from __future__ import annotations

MODES = ("truth", "detector")


def make(mode: str, *, host=None, ep=None, frames=None, url=None, truth_source=None, cameras=None, places=None):
    """-> an object with X-Harness Vision's public methods (detect, get_scene_graph, stats, start_window, describe).

    truth:    host (rua.api.HostClient) + ep, or truth_source (rua.isaac.truth.TruthSource, in process) [+ cameras()]
    detector: frames (a real FrameProvider) + url (or RUA_PERCEPTION_URL) [+ places = {row_meta | ledger, place_map}: the
              identity-by-place tools of rua.perception.places]
    """
    if mode == "truth":
        from rua.perception import truth as T
        if truth_source is not None:
            return T.from_source(truth_source, cameras=cameras)
        if host is None or ep is None:
            raise ValueError("truth perception needs host and ep (or truth_source)")
        return T.from_host(host, ep)
    if mode == "detector":
        from rua.perception.detector import make_detector
        return make_detector(frames=frames, url=url, places=places)
    raise ValueError("perception mode %r unknown (have %s)" % (mode, MODES))
