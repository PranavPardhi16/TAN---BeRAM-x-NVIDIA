from tan.dem_loader import DEMLoader, load_route_window
from tan.eval_harness import generate_route, evaluate_model
from tan.models.r1_ins import run_r1_ins
from tan.models.r2_ekf_tercom import run_r2_ekf_tercom
from tan.models.r3_pf_raw import run_r3_pf_raw

dem = DEMLoader()
route = generate_route(start_lat=21.16, start_lon=79.08, n_steps=300, seed=42)
dem_win = load_route_window(dem, route["lat"], route["lon"])

results = {
    "R1 (INS-Only)": evaluate_model(run_r1_ins, route, seed=42),
    "R2 (EKF + TERCOM)": evaluate_model(run_r2_ekf_tercom, route, dem_win=dem_win, seed=42),
    "R3 (Bootstrap PF)": evaluate_model(run_r3_pf_raw, route, dem_win=dem_win, seed=42),
}

print(f"{'Model':<20} {'RMSE(m)':>8} {'Med(m)':>8} {'p95(m)':>8} {'Max(m)':>8} {'Drift/km':>9} {'ms/upd':>8}")
print("-" * 75)
for name, m in results.items():
    print(f"{name:<20} {m['rmse_m']:>8.2f} {m['median_m']:>8.2f} {m['p95_m']:>8.2f} {m['max_m']:>8.2f} {m['drift_m_per_km']:>9.2f} {m['ms_per_update']:>8.4f}")

dem.close()
