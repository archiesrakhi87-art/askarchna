"""Vercel entrypoint: Vercel finds `app` here and serves it as one Python function."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from askarchna.server import app  # noqa: E402,F401
