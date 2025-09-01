import os, json, datetime as dt
from typing import List, Optional, Dict, Any
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib, numpy as np

from db import get_conn, put_conn
from features import build_latest_row, fuse_risk

app = FastAPI(title="AI Scoring (Personalized)")

# ---- optional global model (XGBoost) ----
MODEL_PATH = os.getenv("MODEL_PATH")  # e.g., /app/models/respiratory_xgb.joblib
MODEL = None
MODEL_FEATURES: List[str] = []
MODEL_VERSION = None
try:
    if MODEL_PATH and os.path.exists(MODEL_PATH):
        bundle = joblib.load(MODEL_PATH)  # {"model": xgb, "features": [...]}
        MODEL = bundle.get("model")
        MODEL_FEATURES = bundle.get("features", [])
        MODEL_VERSION = os.path.basename(MODEL_PATH)
        print(f"[AI] Loaded model '{MODEL_VERSION}' with {len(MODEL_FEATURES)} features")
    else:
        print("[AI] No model loaded: using anomaly/baseline only")
except Exception as e:
    print(f"[AI] Model load failed: {e}; continuing without model")

# ---- request/response models ----
class Sample(BaseModel):
    ts: str
    spo2: Optional[float] = None
    rpm: Optional[float] = None
    bb: Optional[float] = None
    hrv: Optional[float] = None
    steps: Optional[float] = None

class ScoreRequest(BaseModel):
    username: str
    windowDays: int = 28
    series: List[Sample]

def fetch_baseline(username: str) -> Optional[Dict[str, float]]:
    sql = """
      SELECT spo2_mean, spo2_std, rpm_mean, rpm_std, hrv_mean, hrv_std,
             steps_mean, steps_std, bb_mean, bb_std, window_days
      FROM user_health_baseline WHERE username = %s
    """
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, (username,))
            row = cur.fetchone()
            if not row:
                return None
            keys = ["spo2_mean","spo2_std","rpm_mean","rpm_std","hrv_mean","hrv_std",
                    "steps_mean","steps_std","bb_mean","bb_std","window_days"]
            return {k: (None if row[i] is None else float(row[i])) for i,k in enumerate(keys)}
    finally:
        put_conn(conn)

@app.post("/score")
def score(req: ScoreRequest):
    if not req.series:
        raise HTTPException(400, "series is required")

    # 1) Build latest row (last value + small rolling means)
    latest = build_latest_row([s.model_dump() for s in req.series])

    # 2) Get baseline (per user); cold-start if missing
    base = fetch_baseline(req.username)
    cold = False
    if base is None:
        cold = True
        # compute provisional baseline from the posted window
        # (means/stds across the whole window)
        vals = {m: [getattr(s, m) for s in req.series if getattr(s, m) is not None] for m in ["spo2","rpm","bb","hrv","steps"]}
        base = {
          "window_days": req.windowDays,
          "spo2_mean": float(np.mean(vals["spo2"])) if vals["spo2"] else None,
          "spo2_std":  float(np.std(vals["spo2"]))  if vals["spo2"] else None,
          "rpm_mean":  float(np.mean(vals["rpm"]))  if vals["rpm"]   else None,
          "rpm_std":   float(np.std(vals["rpm"]))   if vals["rpm"]   else None,
          "bb_mean":   float(np.mean(vals["bb"]))   if vals["bb"]    else None,
          "bb_std":    float(np.std(vals["bb"]))    if vals["bb"]    else None,
          "hrv_mean":  float(np.mean(vals["hrv"]))  if vals["hrv"]   else None,
          "hrv_std":   float(np.std(vals["hrv"]))   if vals["hrv"]   else None,
          "steps_mean":float(np.mean(vals["steps"]))if vals["steps"] else None,
          "steps_std": float(np.std(vals["steps"])) if vals["steps"] else None,
        }

    # 3) Optional global model score (0..1) from XGBoost
    model_prob = None
    if MODEL is not None and MODEL_FEATURES:
        # Build feature vector that matches training columns (robustness: fill missing with 0)
        feat_map: Dict[str, float] = {}
        # Example: use last, 7d mean, 14d mean, deltas
        for m in ["spo2","rpm","bb","hrv","steps"]:
            feat_map[f"{m}_last"]     = latest.get(f"{m}_last", 0.0) or 0.0
            feat_map[f"{m}_7d_mean"]  = latest.get(f"{m}_7d_mean", 0.0) or 0.0
            feat_map[f"{m}_14d_mean"] = latest.get(f"{m}_14d_mean", 0.0) or 0.0
            feat_map[f"{m}_d7"]       = latest.get(f"{m}_d7", 0.0) or 0.0
            feat_map[f"{m}_d14"]      = latest.get(f"{m}_d14", 0.0) or 0.0
        X = np.array([[ feat_map.get(k, 0.0) for k in MODEL_FEATURES ]])
        try:
            model_prob = float(MODEL.predict_proba(X)[0,1])
        except Exception as e:
            print(f"[AI] model inference failed: {e}")
            model_prob = None

    # 4) Fuse personalized risks
    overall, resp, fatigue, activity, reasons = fuse_risk(latest, base, model_prob)

    # 5) Build response
    last = req.series[-1]
    trends = reasons[:]  # you can append more structured trend lines here
    payload = {
      "generatedAt": dt.datetime.utcnow().isoformat()+"Z",
      "scores": {
        "overall": overall, "respiratory": resp, "fatigue": fatigue, "activity": activity
      },
      "trends": trends,
      "explain": [{"feature": r, "impact": 0.2} for r in trends[:3]],
      "snapshot": {
        "spo2": last.spo2, "rpm": last.rpm, "steps": last.steps, "bb": last.bb, "hrv": last.hrv
      },
      "coldStart": cold,
      "modelVersion": MODEL_VERSION or "baseline-only"
    }
    return payload

@app.post("/reload")
def reload_model():
    global MODEL, MODEL_FEATURES, MODEL_VERSION
    path = os.getenv("MODEL_PATH")
    if not path or not os.path.exists(path):
        raise HTTPException(404, "MODEL_PATH not set or file missing")
    try:
        bundle = joblib.load(path)
        MODEL = bundle.get("model"); MODEL_FEATURES = bundle.get("features", [])
        MODEL_VERSION = os.path.basename(path)
        return {"status":"ok","modelVersion":MODEL_VERSION,"features":len(MODEL_FEATURES)}
    except Exception as e:
        raise HTTPException(500, f"failed to load model: {e}")
