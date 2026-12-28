#!/usr/bin/env python3
"""Entry point: python3 scripts/perspective.py IMAGE MARKS.json --svg out.svg --png out.png --plan floor.png"""

import sys
from pathlib import Path

HERE = str(Path(__file__).resolve().parent)
sys.path.insert(0, HERE)

from via.perspective import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
