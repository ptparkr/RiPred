"""RiPred — Rice Intelligence & Yield Prediction Engine
Production FastAPI Application (Vercel Serverless & Local Uvicorn compatible).
Exposes the interactive web dashboard and endpoints for yield regression,
risk classification, crop-condition clustering, conformal uncertainty bounds,
explainability insights, and benchmark metadata.
"""

import csv
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional
import warnings

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import joblib
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
PUBLIC_DIR = BASE_DIR / "public"

artifacts: Dict[str, Any] = {}
artifact_load_error: Optional[str] = None


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_csv_rows(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_artifacts() -> None:
    """Lazily load preprocessor, models, clusterers, reports, and metadata."""
    global artifact_load_error
    try:
        artifacts["preprocessor"] = joblib.load(MODELS_DIR / "preprocessor.joblib")
        artifacts["regressor"] = joblib.load(MODELS_DIR / "best_yield_regressor.joblib")
        artifacts["classifier"] = joblib.load(MODELS_DIR / "best_risk_classifier.joblib")
        artifacts["clusterer"] = joblib.load(MODELS_DIR / "crop_condition_clusterer.joblib")
        artifacts["conformal"] = joblib.load(MODELS_DIR / "conformal_predictor.joblib")

        artifacts["schema"] = _load_json(MODELS_DIR / "feature_schema.json")
        artifacts["cluster_profiles"] = _load_json(MODELS_DIR / "cluster_profiles.json")
        artifacts["reg_metrics"] = _load_json(MODELS_DIR / "regression_metrics.json")
        artifacts["clf_metrics"] = _load_json(MODELS_DIR / "classification_metrics.json")
        artifacts["hybrid_report"] = _load_json(MODELS_DIR / "hybrid_comparison_report.json")

        conformal_eval_path = MODELS_DIR / "conformal_evaluation.json"
        if conformal_eval_path.exists():
            artifacts["conformal_eval"] = _load_json(conformal_eval_path)

        perm_path = REPORTS_DIR / "permutation_importance.csv"
        if perm_path.exists():
            perm_rows = []
            for row in _load_csv_rows(perm_path)[:15]:
                perm_rows.append(
                    {
                        "feature": row["feature"],
                        "importance_mean_mae_drop": float(row["importance_mean_mae_drop"]),
                        "importance_std": float(row["importance_std"]),
                    }
                )
            artifacts["perm_rows"] = perm_rows

        drift_path = REPORTS_DIR / "feature_drift_report.csv"
        if drift_path.exists():
            all_drift = _load_csv_rows(drift_path)
            drifted_count = sum(
                1 for row in all_drift if str(row.get("is_drift_detected", "")).lower() == "true"
            )
            top_drifted = [
                {
                    "feature": row["feature"],
                    "ks_statistic": float(row["ks_statistic"]),
                    "p_value": float(row["p_value"]),
                    "is_drift_detected": str(row.get("is_drift_detected", "")).lower() == "true",
                    "train_mean": float(row["train_mean"]),
                    "test_mean": float(row["test_mean"]),
                }
                for row in all_drift[:15]
            ]
            artifacts["drift_summary"] = {
                "total_features": len(all_drift),
                "drifted_features": drifted_count,
            }
            artifacts["top_drifted"] = top_drifted

        artifact_load_error = None
    except Exception as exc:
        artifact_load_error = str(exc)
        print(f"Warning: Artifacts loading error: {exc}")


def ensure_artifacts(*required_keys: str) -> None:
    """Ensure required artifacts are loaded in memory (supports serverless cold starts)."""
    missing = [k for k in required_keys if k not in artifacts]
    if missing:
        load_artifacts()
        missing = [k for k in required_keys if k not in artifacts]
    if missing:
        detail = f"Required inference artifacts unavailable ({', '.join(missing)})"
        if artifact_load_error:
            detail = f"{detail}: {artifact_load_error}"
        raise HTTPException(status_code=503, detail=detail)


app = FastAPI(
    title="RiPred API — Rice Intelligence & Yield Prediction Engine",
    description="Enterprise ML inference service for Indian rice yield prediction, risk categorization, and agro-climatic clustering.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# -----------------------------------------------------------------
# Request / Response Schemas
# -----------------------------------------------------------------
class AgriculturalInput(BaseModel):
    state: str = Field(..., json_schema_extra={"example": "punjab"})
    district: Optional[str] = Field("ludhiana", json_schema_extra={"example": "ludhiana"})
    year: Optional[int] = Field(2015, json_schema_extra={"example": 2015})

    # Core Agronomic & Soil Features
    rice_area_1000ha: float = Field(250.0, json_schema_extra={"example": 250.0})
    n_per_ha_nca: float = Field(165.0, json_schema_extra={"example": 165.0})
    p_per_ha_nca: float = Field(45.0, json_schema_extra={"example": 45.0})
    k_per_ha_nca: float = Field(20.0, json_schema_extra={"example": 20.0})
    irrig_tubewell_area_1000ha: float = Field(200.0, json_schema_extra={"example": 200.0})
    irrig_canal_area_1000ha: float = Field(50.0, json_schema_extra={"example": 50.0})
    irrig_tank_area_1000ha: float = Field(0.0, json_schema_extra={"example": 0.0})
    irrig_other_area_1000ha: float = Field(2.0, json_schema_extra={"example": 2.0})
    lgp_days: float = Field(180.0, json_schema_extra={"example": 180.0})

    # Climate Features
    rain_annual_mm: float = Field(650.0, json_schema_extra={"example": 650.0})
    rain_monsoon_mm: float = Field(500.0, json_schema_extra={"example": 500.0})
    rain_pre_monsoon_mm: float = Field(40.0, json_schema_extra={"example": 40.0})
    rain_post_monsoon_mm: float = Field(20.0, json_schema_extra={"example": 20.0})
    rain_winter_mm: float = Field(35.0, json_schema_extra={"example": 35.0})
    tmax_monsoon: float = Field(34.5, json_schema_extra={"example": 34.5})
    tmin_winter: float = Field(5.5, json_schema_extra={"example": 5.5})
    water_stress_score: float = Field(110.0, json_schema_extra={"example": 110.0})
    stress_group: int = Field(1, json_schema_extra={"example": 1})

    # Additional optional features with defaults
    custom_features: Optional[Dict[str, float]] = None


class YieldPredictionResponse(BaseModel):
    model_version: str
    predicted_yield_kgha: float
    unit: str
    conformal_lower_bound_kgha: float
    conformal_upper_bound_kgha: float
    confidence_level: float
    calibrated_margin_kgha: float


class RiskClassificationResponse(BaseModel):
    model_version: str
    predicted_risk_tier: str
    confidence: float
    probabilities: Dict[str, float]
    tier_definitions: Dict[str, str]


class CropConditionResponse(BaseModel):
    assigned_cluster_id: int
    cluster_name: str
    pca_coordinates: List[float]
    profile_summary: Dict[str, Any]


class ComprehensivePredictionResponse(BaseModel):
    model_version: str
    location: Dict[str, str]
    yield_prediction: YieldPredictionResponse
    risk_classification: RiskClassificationResponse
    crop_condition: CropConditionResponse
    explainability_notes: str


# -----------------------------------------------------------------
# Helper: Prepare Input Row from Request
# -----------------------------------------------------------------
def create_input_row(req: AgriculturalInput) -> Dict[str, Any]:
    """Constructs a feature dict matching the training schema, imputing defaults for unprovided fields."""
    ensure_artifacts("schema", "preprocessor")

    preprocessor = artifacts["preprocessor"]
    num_cols = artifacts["schema"]["numerical_cols"]

    medians = getattr(getattr(preprocessor, "imputer_num", None), "statistics_", None)
    if medians is not None and len(medians) == len(num_cols):
        data: Dict[str, Any] = {col: float(val) for col, val in zip(num_cols, medians)}
    else:
        data = {col: 0.0 for col in num_cols}

    req_dict = req.model_dump()
    for k, v in req_dict.items():
        if k in data and v is not None:
            data[k] = float(v)

    if req.custom_features:
        for k, v in req.custom_features.items():
            if k in data:
                data[k] = float(v)

    data["state"] = req.state.lower().strip()
    data["district"] = req.district.lower().strip() if req.district else "unknown"
    data["year"] = req.year or 2015
    return data


def _transform_input(row: Dict[str, Any]):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return artifacts["preprocessor"].transform(row)


# -----------------------------------------------------------------
# Web UI & API Endpoints
# -----------------------------------------------------------------
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_dashboard():
    """Serves the interactive RiPred Web UI for local Uvicorn runs."""
    index_path = PUBLIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Web UI asset not found.")
    return HTMLResponse(content=index_path.read_text(encoding="utf-8"))


@app.get("/health")
def healthcheck():
    """System health check and loaded model status."""
    if not artifacts:
        load_artifacts()
    return {
        "status": "healthy" if artifact_load_error is None else "degraded",
        "service": "RiPred Yield Intelligence Engine",
        "version": "1.0.0",
        "hosting": "vercel" if os.environ.get("VERCEL") else "local",
        "models_loaded": {
            "regressor": "regressor" in artifacts,
            "classifier": "classifier" in artifacts,
            "clusterer": "clusterer" in artifacts,
            "conformal_predictor": "conformal" in artifacts,
        },
        **({"error": artifact_load_error} if artifact_load_error else {}),
    }


@app.get("/meta")
def get_metadata():
    """Returns feature schemas, units, and model metadata."""
    ensure_artifacts("schema")
    return {
        "project": "RiPred",
        "target_variable": "rice_yield_kgha",
        "target_unit": "kg/ha",
        "observation_granularity": "District-Crop Year",
        "risk_thresholds_kg_ha": {
            "low": artifacts["schema"]["yield_tercile_low"],
            "high": artifacts["schema"]["yield_tercile_high"],
        },
        "feature_count_transformed": len(artifacts["schema"]["transformed_feature_names"]),
        "numerical_features": artifacts["schema"]["numerical_cols"],
        "categorical_features": artifacts["schema"]["categorical_cols"],
    }


@app.post("/predict/yield", response_model=YieldPredictionResponse)
def predict_yield(req: AgriculturalInput):
    """Predicts rice yield (kg/ha) with calibrated conformal uncertainty interval."""
    ensure_artifacts("preprocessor", "conformal")

    row = create_input_row(req)
    X_trans = _transform_input(row)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        point_pred, lower, upper = artifacts["conformal"].predict_intervals(X_trans)

    return YieldPredictionResponse(
        model_version="RiPred-v1.0 (Gradient Boosting)",
        predicted_yield_kgha=round(float(point_pred[0]), 2),
        unit="kg/ha",
        conformal_lower_bound_kgha=round(float(lower[0]), 2),
        conformal_upper_bound_kgha=round(float(upper[0]), 2),
        confidence_level=0.90,
        calibrated_margin_kgha=round(artifacts["conformal"].quantile_residual_, 2),
    )


@app.post("/predict/risk", response_model=RiskClassificationResponse)
def predict_risk(req: AgriculturalInput):
    """Predicts yield-risk tier (Low, Normal, High) with calibrated class probabilities."""
    ensure_artifacts("preprocessor", "classifier")

    row = create_input_row(req)
    X_trans = _transform_input(row)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        details = artifacts["classifier"].predict_with_details(X_trans)[0]

    return RiskClassificationResponse(
        model_version="RiPred-v1.0 (Gradient Boosting Classifier)",
        predicted_risk_tier=details["predicted_risk"],
        confidence=details["confidence"],
        probabilities=details["class_probabilities"],
        tier_definitions=details["tier_definitions_kg_ha"],
    )


@app.post("/predict/condition", response_model=CropConditionResponse)
def predict_condition(req: AgriculturalInput):
    """Assigns the observation to an unsupervised crop-condition cluster archetype."""
    ensure_artifacts("clusterer", "cluster_profiles")

    row = create_input_row(req)
    cluster_id = int(artifacts["clusterer"].predict_cluster(row)[0])
    pca_coords = artifacts["clusterer"].transform_pca(row)[0].tolist()
    cluster_profile = artifacts["cluster_profiles"]["profiles"].get(str(cluster_id), {})

    return CropConditionResponse(
        assigned_cluster_id=cluster_id,
        cluster_name=artifacts["clusterer"].cluster_names_.get(cluster_id, f"Cluster {cluster_id}"),
        pca_coordinates=[round(float(c), 3) for c in pca_coords],
        profile_summary=cluster_profile,
    )


@app.post("/predict/comprehensive", response_model=ComprehensivePredictionResponse)
def predict_comprehensive(req: AgriculturalInput):
    """Unified endpoint returning yield, conformal bounds, risk probabilities, and cluster profile."""
    yield_res = predict_yield(req)
    risk_res = predict_risk(req)
    cond_res = predict_condition(req)

    notes = (
        f"Predictions generated for {req.state.title()} ({req.district.title() if req.district else 'District'}). "
        f"Identified as '{cond_res.cluster_name}'. "
        "Calibrated 90% conformal interval guarantees empirical coverage based on historical test shocks."
    )

    return ComprehensivePredictionResponse(
        model_version="RiPred-v1.0-Production",
        location={"state": req.state, "district": req.district or "unknown", "year": str(req.year or 2015)},
        yield_prediction=yield_res,
        risk_classification=risk_res,
        crop_condition=cond_res,
        explainability_notes=notes,
    )


@app.get("/clusters")
def get_clusters():
    """Returns cluster profiles and PCA explained variance ratios."""
    ensure_artifacts("cluster_profiles")
    return artifacts["cluster_profiles"]


@app.get("/evaluation")
def get_evaluation_metrics():
    """Returns regression, classification, and hybrid evaluation leaderboards."""
    ensure_artifacts("reg_metrics", "clf_metrics", "hybrid_report")
    return {
        "regression": artifacts["reg_metrics"],
        "classification": artifacts["clf_metrics"],
        "hybrid_comparison": artifacts["hybrid_report"],
    }


@app.get("/insights")
def get_explainability_insights():
    """Returns conformal coverage statistics, top permutation importances, and drift analytics."""
    ensure_artifacts("schema")
    return {
        "conformal_evaluation": artifacts.get("conformal_eval", {}),
        "top_permutation_importance": artifacts.get("perm_rows", []),
        "drift_summary": artifacts.get("drift_summary", {"total_features": 0, "drifted_features": 0}),
        "top_drifted_features": artifacts.get("top_drifted", []),
    }
