"""Synthetic checks for SmartAdaptor.  No GPU checkpoint required."""

from __future__ import annotations

import os
import sys

PACKAGE_DIR = os.path.abspath(os.path.dirname(__file__))
if PACKAGE_DIR not in sys.path:
    sys.path.insert(0, PACKAGE_DIR)

from smart_adaptor import _run_synthetic_test


if __name__ == "__main__":
    _run_synthetic_test()
