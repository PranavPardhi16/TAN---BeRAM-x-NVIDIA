from pathlib import Path
import pandas as pd
from tan.dem_loader import DEMLoader, load_route_window
from tan.eval_harness import generate_route, evaluate_model
from tan.models.r1_ins import run_r1_ins
from tan.models.r3_pf_raw import run_r3_pf_raw
from tan.models.pf_gated import run_pf_gated
from tan.models.pf_encoder import run_pf_encoder

Path("outputs").mkdir(exist_ok=True)
dem = DEMLoader()
route = generate_route(21.16, 79.08, n_steps=300, heading_deg=30.0, seed=101)
dem_win = load_route_window(dem, route["lat"], route["lon"])

rows = []
for label, drift, baro in [("Nominal", 0.20, 2.0), ("High-Drift/Noisy", 0.50, 6.0)]:
    for m_name, fn, kw in [
        ("R1_INS", run_r1_ins, {"drift_bias_mps": drift, "seed": 42}),
        ("R3_PF_RAW", run_r3_pf_raw, {"dem_win": dem_win, "drift_bias_mps": drift, "baro_noise_m": baro, "seed": 42}),
        ("P4_PF_GATED", run_pf_gated, {"dem_win": dem_win, "drift_bias_mps": drift, "baro_noise_m": baro, "seed": 42}),
        ("P5_PF_ENCODER", run_pf_encoder, {"dem_win": dem_win, "drift_bias_mps": drift, "baro_noise_m": baro, "seed": 42}),
    ]:
        rows.append({"scenario": label, "model": m_name, **evaluate_model(fn, route, **kw)})

df = pd.DataFrame(rows)
df.to_csv("outputs/phase5_comparison.csv", index=False)
print("=== Phase 5: R1 vs R3 vs Gated PF vs Learned Encoder PF ===")
print(df[["scenario", "model", "rmse_m", "p95_m", "max_m", "ms_per_update"]].to_string(index=False))
dem.close()
