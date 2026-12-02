# RiPred Vercel Hosting & Deployment Guide

**RiPred is hosted on Vercel at [https://ripred.vercel.app](https://ripred.vercel.app).**

- **Live Web Dashboard:** [https://ripred.vercel.app](https://ripred.vercel.app)
- **Live Swagger API Docs:** [https://ripred.vercel.app/docs](https://ripred.vercel.app/docs)

---

## Architecture on Vercel

- **Static Web UI (`public/index.html`):** Served directly from Vercel's static Edge CDN at `/` so the interactive dashboard loads instantaneously without a Python cold start.
- **Serverless Inference Entrypoint (`api/index.py`):** Exposes the FastAPI `app` instance from `src/api/main.py` with the repository root added to `sys.path` and lazy artifact loading on demand.
- **Routing (`vercel.json`):** Rewrites API and OpenAPI paths (`/health`, `/meta`, `/clusters`, `/evaluation`, `/insights`, `/docs`, `/redoc`, `/openapi.json`, `/predict/:path*`, `/api/:path*`) to `/api/index.py`.
- **Bundle Size Optimization (`.vercelignore` & `vercel.json`):**
  - Excludes raw/processed CSV datasets (`data/`), local Streamlit app (`dashboard/`), notebooks (`notebooks/`), tests (`tests/`), static PNG charts (`reports/figures/`), root training script (`main.py`), and non-selected candidate `.joblib` checkpoints (`models/classifier_*.joblib`, `models/regression_*.joblib`).
  - Only the production inference models (`preprocessor.joblib`, `best_yield_regressor.joblib`, `best_risk_classifier.joblib`, `crop_condition_clusterer.joblib`, `conformal_predictor.joblib`) and lightweight JSON/CSV metadata are bundled.
- **Lean Runtime Dependencies (`requirements.txt`):**
  - Contains strictly inference-time packages (`fastapi`, `uvicorn`, `pydantic`, `numpy`, `scikit-learn`, `joblib`)—omitting `pandas`, `xgboost`, and `streamlit`—so the serverless deployment stays comfortably within Vercel's Python function size limits.
  - Full training, data analysis, and local visualization packages (`pandas`, `scipy`, `xgboost`, `streamlit`, `matplotlib`, `seaborn`, `pytest`, `requests`, `pyyaml`) live in `requirements-dev.txt`.
- **Python Version (`.python-version`):** Targets Python `3.12` on Vercel.

---

## Deploying to Vercel

### Option 1: GitHub Integration (Recommended)
1. Push the repository to GitHub.
2. Open [Vercel](https://vercel.com/new) and import the `RiPred` repository.
3. Keep the default **Framework Preset** (`Other` or `FastAPI` auto-detected) with no custom build command required.
4. Click **Deploy**.

### Option 2: Vercel CLI
```bash
npm i -g vercel
vercel --prod
```

---

## Local Verification of the Vercel Entrypoint

```bash
pip install -r requirements.txt
python -m uvicorn api.index:app --host 127.0.0.1 --port 8000 --reload
```

Then visit:
- Web Dashboard: `http://127.0.0.1:8000/`
- Health Check: `http://127.0.0.1:8000/health`
- Swagger UI: `http://127.0.0.1:8000/docs`

> **Note on Streamlit (`dashboard/app.py`):** Streamlit requires a persistent WebSocket server and cannot run inside stateless Vercel Serverless Functions. The static HTML/JS dashboard served at `/` (`public/index.html`) provides interactive inference, benchmark leaderboards, cluster archetypes, and feature importance/drift analytics directly on Vercel, while `dashboard/app.py` remains available for local Streamlit execution (`pip install -r requirements-dev.txt && streamlit run dashboard/app.py`).
