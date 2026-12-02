"""Vercel Serverless Function entrypoint for the RiPred FastAPI application."""

import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from src.api.main import app
except Exception as exc:  # pragma: no cover - surfaced only if Vercel runtime fails import
    _err = f"{type(exc).__name__}: {exc}"
    _tb = traceback.format_exc()
    try:
        from fastapi import FastAPI
        from fastapi.responses import JSONResponse

        app = FastAPI(title="RiPred Startup Diagnostic")

        @app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])
        def _startup_error(full_path: str = ""):
            return JSONResponse(
                status_code=500,
                content={"status": "startup_error", "error": _err, "traceback": _tb},
            )
    except Exception:
        import json

        async def app(scope, receive, send):
            body = json.dumps({"status": "startup_error", "error": _err, "traceback": _tb}).encode()
            await send(
                {
                    "type": "http.response.start",
                    "status": 500,
                    "headers": [(b"content-type", b"application/json")],
                }
            )
            await send({"type": "http.response.body", "body": body})
