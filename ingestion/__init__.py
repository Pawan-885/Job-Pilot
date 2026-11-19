"""Offline data pipeline: clean → load → embed, plus the `refresh` simulator."""

import sys
from pathlib import Path

# The backend package (`app`) lives in backend/; make it importable for scripts run from repo root.
_BACKEND = str(Path(__file__).resolve().parents[1] / "backend")
if _BACKEND not in sys.path:
    sys.path.insert(0, _BACKEND)
