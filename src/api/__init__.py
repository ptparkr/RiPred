"""RiPred API package — exposes the FastAPI app for Vercel serverless hosting.

Entrypoint declared in pyproject.toml: [tool.vercel] entrypoint = "src.api:app".
"""
import sys
from pathlib import Path

# Ensure the project root is importable so `src.api.main` resolves in the
# Vercel serverless runtime (which loads this module directly as the entrypoint).
ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.api.main import app

__all__ = ["app"]
