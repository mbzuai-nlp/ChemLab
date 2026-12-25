"""x_harness import (B2's working copy third_party/x-as-policies; installed in the venv rua-xharness, found by path under
the matterix python).  Never the read-only reference under research_notes."""
from __future__ import annotations

import sys

from rua import REPO

try:
    import x_harness  # noqa: F401
except ImportError:
    sys.path.insert(0, str(REPO / "third_party" / "x-as-policies"))

from x_harness.core.errors import InfrastructureError  # noqa: E402,F401
from x_harness.tools import scene_graph as SG  # noqa: E402,F401
from x_harness.tools.vision import VISION_TEXT, Vision  # noqa: E402,F401
