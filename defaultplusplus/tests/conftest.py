"""Ensure the package is importable in tests.

We add two paths to ``sys.path``:

  - the package folder, so the training driver's ``import src.*`` imports
    resolve;
  - ``src/``, so ``import defaultplusplus`` works as it does after
    ``pip install -e .``.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"

for path in (ROOT, SRC):
    spath = str(path)
    if spath not in sys.path:
        sys.path.insert(0, spath)
