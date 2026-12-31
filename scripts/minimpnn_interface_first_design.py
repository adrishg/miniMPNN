#!/usr/bin/env python3
"""Backwards-compatible CLI wrapper around `minimpnn.design` (also installed as `minimpnn-design`)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from minimpnn.design import (  # noqa: E402, F401
    _sample_from_preencoded,
    load_checkpoint_model,
    main,
    resolve_device,
    run_interface_first_pipeline,
)

if __name__ == "__main__":
    main()
