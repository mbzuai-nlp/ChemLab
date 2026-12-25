"""worldcontact.solid_pair is remembered; what it answers depends on the two names alone."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import pytest

from rua.bodies._twohand import worldcontact as W

B = Path(W.__file__).resolve().parents[1]
FILES = sorted(B.glob("*/model/spheres.json"))


@pytest.mark.parametrize("f", FILES, ids=lambda f: f.parents[1].name)
def test_the_same_answer_for_every_pair_of_links(f):
    links = sorted(json.loads(f.read_text())["links"]) + ["table_top", "vial_2ml_6"]
    raw = W.solid_pair.__wrapped__
    for _again in range(2):
        for a, b in itertools.product(links, links):
            assert W.solid_pair(a, b) is raw(a, b), (a, b)
    assert W.solid_pair.cache_info().hits > 0
