"""Paths used by the training and evaluation drivers, resolved from this
file's location so the scripts work from any working directory."""

from __future__ import annotations

import os
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = CODE_ROOT.parent

# Folder holding the DEFault-bench CSVs ({arch}_dataset.csv). Set
# DEFAULTPP_DATA to use a folder other than ./data.
DATA_ROOT = Path(os.environ.get("DEFAULTPP_DATA", REPO_ROOT / "data"))
RESULTS_ROOT = REPO_ROOT / "results"
CONFIGS_ROOT = CODE_ROOT / "configs"
