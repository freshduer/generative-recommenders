"""Back-compat wrappers. New code should import topology.py."""

from __future__ import annotations

from typing import List, Optional, Sequence

from topology import numa_cpus, pin_current, pin_to_numa, pin_workers_local

__all__ = ["numa_cpus", "pin_current", "pin_to_numa", "pin_workers_local"]
