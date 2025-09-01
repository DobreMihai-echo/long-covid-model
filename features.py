from typing import List, Dict, Any, Tuple
import numpy as np
import pandas as pd

METRICS = ["spo2","rpm","bb","hrv","steps"]

def _nanmean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.nan) if not xs else float(np.mean(xs))

def build_latest_row(series: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    series: list[{ts, spo2, rpm, bb, hrv, steps}]
    returns: last sample + last7/14 means (for deltas)
    """
    if not series:
        return {}
    df = pd.DataFrame(series)
    for c in METRICS:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df.sort_values("ts")

    last = df.tail(1).iloc[0].to_dict()
    last7  = df.tail(7)
    last14 = df.tail(14)

    row = {f"{m}_last": float(last.get(m)) if last.get(m) == last.get(m) else None for m in METRICS}
    for m in METRICS:
        row[f"{m}_7d_mean"]  = float(last7[m].mean())  if len(last7)>0  else None
        row[f"{m}_14d_mean"] = float(last14[m].mean()) if len(last14)>0 else None
        row[f"{m}_d7"]  = (row[f"{m}_last"] - row[f"{m}_7d_mean"])  if row[f"{m}_7d_mean"]  not in (None, np.nan) and row[f"{m}_last"]==row[f"{m}_last"] else None
        row[f"{m}_d14"] = (row[f"{m}_last"] - row[f"{m}_14d_mean"]) if row[f"{m}_14d_mean"] not in (None, np.nan) and row[f"{m}_last"]==row[f"{m}_last"] else None
    return row

def zscore(x, mu, sigma):
    if x is None or mu is None or sigma is None or sigma == 0 or sigma != sigma:
        return 0.0
    return float((x - mu) / max(sigma, 1e-6))

def clamp01(x): return max(0.0, min(1.0, x))
def clamp100(x): return int(max(0, min(100, round(x))))

def anomaly_flags(latest: Dict[str, float], base: Dict[str, float]) -> Dict[str, bool]:
    flags = {}
    for m in METRICS:
        mu = base.get(f"{m}_mean"); sd = base.get(f"{m}_std") or 0.0
        x  = latest.get(f"{m}_last")
        if x is None or mu is None:
            flags[m] = False
            continue
        # personalized ±2σ; plus safety floor for SpO2
        if m == "spo2":
            flags[m] = (x < max(mu - 2*sd, 92))
        elif m == "rpm":
            flags[m] = (x > mu + 2*sd)
        elif m == "hrv":
            flags[m] = (x < mu - 2*sd)
        elif m == "bb":
            flags[m] = (x < mu - 2*sd)
        elif m == "steps":
            flags[m] = (x < 0.6 * (base.get("steps_mean") or 1))  # >40% drop
    return flags

def fuse_risk(latest: Dict[str, float], base: Dict[str, float],
              model_prob: float | None) -> Tuple[int,int,int,int, list]:
    """
    Returns (overall, respiratory, fatigue, activity, reasons[])
    model_prob: optional global risk (0..1). If None, use 0.
    """
    # z-scores
    z_spo2 = zscore(latest.get("spo2_last"), base.get("spo2_mean"), base.get("spo2_std"))
    z_rpm  = zscore(latest.get("rpm_last"),  base.get("rpm_mean"),  base.get("rpm_std"))
    z_hrv  = zscore(latest.get("hrv_last"),  base.get("hrv_mean"),  base.get("hrv_std"))
    z_bb   = zscore(latest.get("bb_last"),   base.get("bb_mean"),   base.get("bb_std"))
    z_steps= zscore(latest.get("steps_last"),base.get("steps_mean"),base.get("steps_std"))

    flags = anomaly_flags(latest, base)

    # component risks
    risk_global = (model_prob or 0.0) * 100.0
    risk_resp   = clamp100( max(0, -z_spo2)*30 + max(0, z_rpm)*25 + (20 if flags["spo2"] else 0) + (15 if flags["rpm"] else 0) )
    risk_fatigue= clamp100( max(0, -z_bb)*25 + max(0, -z_hrv)*20 + (10 if flags["bb"] else 0) + (10 if flags["hrv"] else 0) )
    risk_act    = clamp100( max(0, -z_steps)*15 + (10 if flags["steps"] else 0) )

    overall = clamp100( 0.5*risk_global + 0.3*risk_resp + 0.2*risk_fatigue )

    # reasons
    reasons = []
    if flags["spo2"] or z_spo2 < -1.5: reasons.append("SpO₂ below your usual")
    if flags["rpm"]  or z_rpm  >  1.5: reasons.append("Breathing rate above your usual")
    if z_hrv < -1.0: reasons.append("HRV lower than baseline")
    if z_bb  < -1.0: reasons.append("Recovery score lower than baseline")
    if flags["steps"]: reasons.append("Activity drop vs your average")

    return overall, risk_resp, risk_fatigue, risk_act, reasons
