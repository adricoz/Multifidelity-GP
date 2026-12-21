"""Puts ../benchmark on sys.path (its problems.py then adds mfego, cosa and cosa/tests)."""
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parent.parent / "benchmark"
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))
