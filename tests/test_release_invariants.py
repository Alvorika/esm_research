#!/usr/bin/env python3
"""Reviewer-facing lightweight invariant test entry point.

This delegates to the packaged smoke tests so the same checks are used by
`make smoke-test` and by direct test execution.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from rebuild_release_materials import smoke_tests


if __name__ == "__main__":
    smoke_tests()
