"""app - GammaMind CLI.

Entry point:  python -m app <command> [options]

Commands:
    analyze       Full multi-signal analysis for a given horizon.
    weekly-close  Friday close range forecast focused on options pinning.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow `python -m app ...` from the repo root without requiring an editable install.
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.is_dir():
    src_path = str(_SRC_DIR)
    if src_path not in sys.path:
        sys.path.insert(0, src_path)

__version__ = "0.1.0"
