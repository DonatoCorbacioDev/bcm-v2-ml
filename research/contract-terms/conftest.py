"""Makes `pipeline` importable for the tests in tests/ (this folder's name has a hyphen)."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
