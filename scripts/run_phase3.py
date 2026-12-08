from pathlib import Path
import numpy as np
import pandas as pd
from tan.dem_loader import DEMLoader, load_route_window
from tan.eval_harness import generate_route
from tan.models.r3_pf_raw import run_r3_pf_raw
from tan.monitor import (
    compute_errors_m,
    find_severe_divergence,
    calibrate_conformal_threshold,
    run_cusum_conformal_monitor,
)

Path("outputs").mkdir(exist_ok=True)
dem = DEMLoader()

def run_and_extract(route, dem_win, drift_bias, baro_noise, seed=42):
    rng = np.random.default_rng(seed)
    est_lat, est_lon = run_r3_pf_raw(
        route, dem_win, drift_bias_mps=drift_bias, baro_noise_m=baro_noise, seed=seed
    )
    true_elev = dem_win.query(route["lat"], route["lon"])
    meas_elev = true_elev + rng.normal(0.0, baro_noise, size=len(route["lat"]))
    residuals = np.abs(meas_elev - dem_win.query(est_lat, est_lon))
    return compute_errors_m(route, est_lat, est_lon), residuals

cal_routes = [
    generate_route(21.11, 79.08, n_steps=300, heading_deg=80.0, seed=11),
    generate_route(21.13, 79.06, n_steps=300, heading_deg=95.0, seed=12),
]
cal_res = np.concatenate([
    run_and_extract(r, load_route_window(dem, r["lat"], r["lon"]), 0.20, 3.0)[1]
    for r in cal_routes
])

test_cases = [
    ("test_nom_1", generate_route(21.16, 79.08, 300, heading_deg=30.0, seed=101), 0.20, 2.0),
    ("test_nom_2", generate_route(21.20, 79.12, 300, heading_deg=120.0, seed=202), 0.20, 3.0),
    ("test_drift_1", generate_route(21.16, 79.08, 300, heading_deg=30.0, seed=101), 0.50, 6.0),
    ("test_drift_2", generate_route(21.20, 79.12, 300, heading_deg=120.0, seed=202), 0.50, 6.0),
]

test_data = []
for name, r, drift, baro in test_cases:
    dw = load_route_window(dem, r["lat"], r["lon"])
    err_m, res = run_and_extract(r, dw, drift, baro)
    dist_km = float(np.sum(np.hypot(r["dx_m"], r["dy_m"])) / 1000.0)
    test_data.append((name, err_m, res, dist_km))

curve_rows, event_rows = [], []
for alpha in [0.05, 0.10, 0.20]:
    c_thresh = calibrate_conformal_threshold(cal_res, alpha=alpha)
    for h_alarm in [8.0, 15.0, 25.0]:
        tp = fp = fn = 0
        total_km, leads = 0.0, []
        for name, err_m, res, dist_km in test_data:
            total_km += dist_km
            _, div_idx = find_severe_divergence(err_m, 50.0, 5)
            _, states, alarms = run_cusum_conformal_monitor(res, c_thresh, 1.0, h_alarm)
            hits = np.where(alarms)[0]
            first_alarm = int(hits[0]) if len(hits) > 0 else None
            if div_idx is not None:
                if first_alarm is not None:
                    tp += 1
                    leads.append(div_idx - first_alarm)
                else:
                    fn += 1
            elif first_alarm is not None:
                fp += 1
            if alpha == 0.10 and h_alarm == 15.0:
                event_rows.append({
                    "route_id": name, "first_alarm_s": first_alarm, "severe_div_s": div_idx,
                    "lead_time_s": (div_idx - first_alarm) if (div_idx is not None and first_alarm is not None) else None,
                    "trusted_pct": round(100.0 * states.count("Trusted") / len(states), 1),
                    "degraded_pct": round(100.0 * states.count("Degraded") / len(states), 1),
                    "fallback_pct": round(100.0 * states.count("Fallback") / len(states), 1),
                })
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        curve_rows.append({
            "alpha": alpha, "conformal_m": round(c_thresh, 2), "h_alarm": h_alarm,
            "precision": round(prec, 2), "recall": round(rec, 2),
            "missed_rate": round(1.0 - rec, 2), "fa_per_100km": round((fp / max(total_km, 1e-6)) * 100.0, 1),
            "mean_lead_s": round(float(np.mean(leads)), 1) if leads else None,
        })

curve_df, events_df = pd.DataFrame(curve_rows), pd.DataFrame(event_rows)
curve_df.to_csv("outputs/phase3_operating_curve.csv", index=False)
events_df.to_csv("outputs/monitor_events.csv", index=False)
print("=== Phase 3 Operating Curve ===")
print(curve_df.to_string(index=False), "\n")
print("=== Monitor Events & Trust States (alpha=0.10, h_alarm=15.0) ===")
print(events_df.to_string(index=False))
dem.close()
