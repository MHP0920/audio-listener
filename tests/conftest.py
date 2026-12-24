"""Make the project importable when pytest is invoked from any directory."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Headless test machines must never try to open a display.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
