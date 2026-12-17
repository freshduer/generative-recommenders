#!/usr/bin/env python3
"""data.json is produced by measure_adapter_motivation.py on the HSTU walk caches."""

from __future__ import annotations

import os

HERE = os.path.abspath(os.path.dirname(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
SCRIPT = os.path.join(
    REPO, "scripts", "kuairand_embedding_only_kv", "measure_adapter_motivation.py"
)


def main() -> None:
    path = os.path.join(HERE, "data.json")
    if os.path.isfile(path):
        print(path)
        return
    raise RuntimeError(
        "missing data.json; run "
        f"python {SCRIPT} --device cuda:0"
    )


if __name__ == "__main__":
    main()
