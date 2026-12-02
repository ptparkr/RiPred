# RiPred Vercel Hosting & Deployment Guide

**RiPred is hosted on Vercel.** Both the FastAPI machine learning inference engine and the interactive web dashboard (`/`) are deployed using Vercel Python Serverless Functions (`@vercel/python`).

---

## Architecture on Vercel

- **Entrypoint (`api/index.py`):** Exposes the FastAPI `app` instance from `src/api/main.py` with the repository root added to `sys.path`.
- **Routing (`vercel.json`):** Rewrites all incoming HTTP requests (`/(.*)`) to `/api/index`, enabling the web dashboard (`/`), Swagger UI (`/docs`), ReDoc (`/redoc`), and all inference/metadata endpoints (`/predict/*`, `/health`, `/meta`, `/clusters`, `/evaluation`, `/insights`) from a single deployment.
- **Bundle Size Optimization (`.vercelignore` & `vercel.json`):**
  - Excludes raw/processed CSV datasets (`data/`), local Streamlit app (`dashboard/`), notebooks (`notebooks/`), tests (`tests/`), static PNG charts (`reports/figures/`), root training script (`main.py`), and non-selected candidate `.joblib` checkpoints (`models/classifier_*.joblib`, `models/regression_*.joblib`).
  - Only the production inference models (`preprocessor.joblib`, `best_yield_regressor.joblib`, `best_risk_classifier.joblib`, `crop_condition_clusterer.joblib`, `conformal_predictor.joblib`) and lightweight JSON/CSV metadata are bundled.
- **Runtime Dependencies (`requirements.txt`):**
  - Contains strictly inference-time packages (`fastapi`, `uvicorn`, `pydantic`, `numpy`, `pandas`, `scikit-learn`, `scipy`, `joblib`) so the serverless deployment stays comfortably within Vercel's Python function size limits.
  - Heavy training and local visualization packages (`xgboost`, `streamlit`, `matplotlib`, `seaborn`, `pytest`, `requests`, `pyyaml`) live in `requirements-dev.txt`.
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

> **Note on Streamlit (`dashboard/app.py`):** Streamlit requires a persistent WebSocket server and cannot run inside stateless Vercel Serverless Functions. The static HTML/JS dashboard served at `/` provides interactive inference, benchmark leaderboards, cluster archetypes, and feature importance/drift analytics directly on Vercel, while `dashboard/app.py` remains available for local Streamlit execution (`pip install -r requirements-dev.txt && streamlit run dashboard/app.py`).
