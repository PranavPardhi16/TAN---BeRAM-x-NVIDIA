import time
from pathlib import Path
import pandas as pd
from tan.dem_loader import DEMLoader, load_route_window
from tan.eval_harness import generate_route
from tan.analytics import build_spatial_grid, build_flight_segments
from tan.models.r1_ins import run_r1_ins
from tan.models.r2_ekf_tercom import run_r2_ekf_tercom
from tan.models.r3_pf_raw import run_r3_pf_raw

Path("outputs").mkdir(exist_ok=True)
dem = DEMLoader()

# Held-out test routes (lat >= 21.15)
routes = {
    "test_north_1": generate_route(21.16, 79.08, n_steps=300, heading_deg=30.0, seed=101),
    "test_north_2": generate_route(21.20, 79.12, n_steps=300, heading_deg=120.0, seed=202),
}

drift_levels = [0.20, 0.50]
baro_levels = [2.0, 6.0]

all_segments = []
all_grids = []

for r_id, route in routes.items():
    dem_win = load_route_window(dem, route["lat"], route["lon"])
    grid_df = build_spatial_grid(dem_win)
    grid_df["route_id"] = r_id
    all_grids.append(grid_df)

    for drift in drift_levels:
        for baro in baro_levels:
            specs = [
                ("R1_INS", lambda: run_r1_ins(route, drift_bias_mps=drift, seed=42)),
                ("R2_EKF_TERCOM", lambda: run_r2_ekf_tercom(route, dem_win, drift_bias_mps=drift, baro_noise_m=baro, seed=42)),
                ("R3_PF_RAW", lambda: run_r3_pf_raw(route, dem_win, drift_bias_mps=drift, baro_noise_m=baro, seed=42)),
            ]
            for m_name, fn in specs:
                t0 = time.perf_counter()
                est_lat, est_lon = fn()
                ms_upd = ((time.perf_counter() - t0) * 1000.0) / len(route["lat"])
                seg_df = build_flight_segments(
                    r_id, m_name, route, est_lat, est_lon, dem_win, drift, baro, ms_upd
                )
                all_segments.append(seg_df)

segments_df = pd.concat(all_segments, ignore_index=True)
spatial_df = pd.concat(all_grids, ignore_index=True)

segments_df.to_csv("outputs/flight_segments.csv", index=False)
spatial_df.to_csv("outputs/spatial_grid.csv", index=False)

print(f"Saved outputs/flight_segments.csv ({len(segments_df)} rows)")
print(f"Saved outputs/spatial_grid.csv ({len(spatial_df)} rows)\n")

print("=== Error Profile by Model & Terrain Class ===")
profile = segments_df.groupby(["model", "terrain_class"]).agg(
    segments=("rmse_m", "count"),
    mean_rmse_m=("rmse_m", "mean"),
    p95_max_m=("max_m", lambda s: s.quantile(0.95)),
).round(2)
print(profile, "\n")

print("=== Top 5 Worst Slices (Model x Drift x Baro x Terrain) ===")
worst = segments_df.groupby(["model", "drift_bias_mps", "baro_noise_m", "terrain_class"]).agg(
    mean_rmse_m=("rmse_m", "mean"),
    max_err_m=("max_m", "max"),
).round(2).sort_values("mean_rmse_m", ascending=False).head(5)
print(worst)

dem.close()
