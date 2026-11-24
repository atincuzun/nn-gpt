#!/usr/bin/env python3
"""Run the random network generator from the nn-gpt directory."""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from random_nn.cli import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
