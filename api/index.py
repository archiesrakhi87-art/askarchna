"""Vercel function for projects set to the "Other" preset: every path is rewritten here (see vercel.json)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from askarchna.server import app  # noqa: E402,F401
