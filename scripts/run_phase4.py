from pathlib import Path
import pandas as pd
from tan.dem_loader import DEMLoader, DEMWindow, load_route_window
from tan.eval_harness import generate_route, evaluate_model
from tan.models.r1_ins import run_r1_ins
from tan.models.r3_pf_raw import run_r3_pf_raw
from tan.models.pf_gated import run_pf_gated

Path("outputs").mkdir(exist_ok=True)
dem = DEMLoader()
route = generate_route(21.16, 79.08, n_steps=300, heading_deg=30.0, seed=101)
dem_win = load_route_window(dem, route["lat"], route["lon"])

comp_rows = []
for label, drift, baro in [("Nominal", 0.20, 2.0), ("High-Drift/Noisy", 0.50, 6.0)]:
    for m_name, fn, kw in [
        ("R1_INS", run_r1_ins, {"drift_bias_mps": drift, "seed": 42}),
        ("R3_PF_RAW", run_r3_pf_raw, {"dem_win": dem_win, "drift_bias_mps": drift, "baro_noise_m": baro, "seed": 42}),
        ("P4_PF_GATED", run_pf_gated, {"dem_win": dem_win, "drift_bias_mps": drift, "baro_noise_m": baro, "seed": 42}),
    ]:
        comp_rows.append({"scenario": label, "model": m_name, **evaluate_model(fn, route, **kw)})

abl_rows = []
for stride, res_m in [(1, 30), (2, 60), (3, 90)]:
    t = type("T", (), {"a": dem_win.a * stride, "c": dem_win.c, "e": dem_win.e * stride, "f": dem_win.f})()
    sub_win = DEMWindow(dem_win.data[::stride, ::stride], t)
    for n_p in [100, 300, 600]:
        m = evaluate_model(run_pf_gated, route, dem_win=sub_win, n_particles=n_p, drift_bias_mps=0.50, baro_noise_m=6.0, seed=42)
        abl_rows.append({"dem_res_m": res_m, "n_particles": n_p, **m})

comp_df, abl_df = pd.DataFrame(comp_rows), pd.DataFrame(abl_rows)
comp_df.to_csv("outputs/phase4_comparison.csv", index=False)
abl_df.to_csv("outputs/phase4_ablations.csv", index=False)

print("=== Phase 4: R1 vs R3 vs Gated PF ===")
print(comp_df[["scenario", "model", "rmse_m", "p95_m", "max_m", "ms_per_update"]].to_string(index=False), "\n")
print("=== Phase 4 Ablations: DEM Resolution x Particle Count ===")
print(abl_df[["dem_res_m", "n_particles", "rmse_m", "max_m", "ms_per_update"]].to_string(index=False))
dem.close()
