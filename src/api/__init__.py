"""RiPred API package — exposes the FastAPI app for Vercel serverless hosting.

Entrypoint declared in pyproject.toml: [tool.vercel] entrypoint = "src.api:app".

main.py is loaded by absolute file path (importlib) so it works regardless of
how the Vercel Python runtime sets up sys.path / package context.
"""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAIN_PATH = HERE / "main.py"

spec = importlib.util.spec_from_file_location("src.api.main", str(MAIN_PATH))
main = importlib.util.module_from_spec(spec)
sys.modules["src.api.main"] = main
spec.loader.exec_module(main)

app = main.app
__all__ = ["app"]
