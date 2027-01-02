#!/usr/bin/env python3
"""Entry point: python3 scripts/scene_tools.py contact|ground|match|detail|flip|depth|shading|lod|shadow|ao|rays|budget ..."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from via.scene_tools import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
