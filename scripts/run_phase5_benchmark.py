from pathlib import Path
import pandas as pd
from tan.dem_loader import DEMLoader, load_route_window
from tan.eval_harness import generate_route, evaluate_model
from tan.models.r1_ins import run_r1_ins
from tan.models.r3_pf_raw import run_r3_pf_raw
from tan.models.b2_gradient_pf import run_b2_gradient_pf
from tan.models.pf_gated import run_pf_gated
from tan.models.pf_encoder import run_pf_encoder

Path("outputs").mkdir(exist_ok=True)
dem = DEMLoader()

# 3 held-out test routes strictly above lat 21.15
test_routes = [
    ("test_r1", generate_route(21.16, 79.08, n_steps=300, heading_deg=30.0, seed=101)),
    ("test_r2", generate_route(21.20, 79.12, n_steps=300, heading_deg=120.0, seed=202)),
    ("test_r3", generate_route(21.24, 79.05, n_steps=300, heading_deg=60.0, seed=303)),
]
seeds = [42, 43, 44]

rows = []
for r_name, route in test_routes:
    dw = load_route_window(dem, route["lat"], route["lon"])
    for label, drift, baro in [("Nominal", 0.20, 2.0), ("High-Drift/Noisy", 0.50, 6.0)]:
        for s in seeds:
            for m_name, fn, kw in [
                ("R1_INS", run_r1_ins, {"drift_bias_mps": drift, "seed": s}),
                ("R3_PF_RAW", run_r3_pf_raw, {"dem_win": dw, "drift_bias_mps": drift, "baro_noise_m": baro, "seed": s}),
                ("B2_GRADIENT_PF", run_b2_gradient_pf, {"dem_win": dw, "drift_bias_mps": drift, "baro_noise_m": baro, "seed": s}),
                ("P4_PF_GATED", run_pf_gated, {"dem_win": dw, "drift_bias_mps": drift, "baro_noise_m": baro, "seed": s}),
                ("P5_PF_ENCODER", run_pf_encoder, {"dem_win": dw, "drift_bias_mps": drift, "baro_noise_m": baro, "seed": s}),
            ]:
                m = evaluate_model(fn, route, **kw)
                rows.append({"route": r_name, "scenario": label, "seed": s, "model": m_name, **m})

df = pd.DataFrame(rows)
df.to_csv("outputs/phase5_benchmark.csv", index=False)

summary = (
    df.groupby(["scenario", "model"], sort=False)
    .agg(
        rmse_mean=("rmse_m", "mean"),
        rmse_std=("rmse_m", "std"),
        p95_mean=("p95_m", "mean"),
        max_mean=("max_m", "mean"),
        ms_upd=("ms_per_update", "mean"),
    )
    .round(2)
    .reset_index()
)
print("=== Phase 5.3 Multi-Route x Multi-Seed Benchmark (3 routes x 3 seeds = 9 runs/cell) ===")
print(summary.to_string(index=False))
dem.close()
