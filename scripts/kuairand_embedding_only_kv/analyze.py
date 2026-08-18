#!/usr/bin/env python3
"""Generate canonical plots for the isolated embedding-only experiment."""

from __future__ import annotations

import os
import sys

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "kuairand_stale_kv")
)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from analyze import main


if __name__ == "__main__":
    main()
