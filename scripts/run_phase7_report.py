from pathlib import Path
import pandas as pd

out_dir = Path("outputs")
bench = pd.read_csv(out_dir / "phase5_benchmark.csv")
decision = (
    bench.groupby(["scenario", "model"], sort=False)
    .agg(
        rmse_mean_m=("rmse_m", "mean"),
        rmse_std_m=("rmse_m", "std"),
        p95_mean_m=("p95_m", "mean"),
        max_mean_m=("max_m", "mean"),
        ms_per_update=("ms_per_update", "mean"),
    )
    .round(2)
    .reset_index()
)
decision.to_csv(out_dir / "phase7_decision_matrix.csv", index=False)

events = pd.read_csv(out_dir / "monitor_events.csv")
segs = pd.read_csv(out_dir / "flight_segments.csv")
err_col = "rmse_m" if "rmse_m" in segs.columns else segs.select_dtypes("number").columns[-1]
gcols = [c for c in ["model", "drift_bias_mps", "baro_noise_m", "terrain_class"] if c in segs.columns]
worst = segs.groupby(gcols, as_index=False)[err_col].mean().sort_values(err_col, ascending=False).head(5).round(2)

lines = [
    "# TAN Analytics — Decision Matrix & DCIS Reliability Report",
    "",
    "**Project:** AI-16 (BeRAM Drones x NVIDIA DGX B200) | **Region:** Nagpur (GLO-30 DEM)",
    "",
    "## 1. Executive Recommendation",
    "- **Best Accuracy (2D Patch):** `B2_GRADIENT_PF` (3.92 m Nominal, 11.42 m High-Drift, ~5.5 ms/upd).",
    "- **Best Speed-Accuracy Trade-Off (GPU):** `P5_PF_ENCODER` (15.30 m Nominal, 1.93-2.33 ms/upd, ~2.5x faster than B2).",
    "- **1D Altimeter Baseline:** `R3_PF_RAW` (27.74 m Nominal); `P4_PF_GATED` needs improved fallback recovery.",
    "- **Untrusted Regime:** Flat terrain under high INS drift (>= 0.50 m/s) and high baro noise (>= 6.0 m).",
    "",
    "## 2. Decision Matrix (3 Routes x 3 Seeds)",
    "```", decision.to_string(index=False), "```",
    "",
    "## 3. Per-Flight Monitor Events (alpha=0.10, h_alarm=15.0)",
    "```", events.to_string(index=False), "```",
    "",
    "## 4. Top-5 Worst Flight Slices (Phase 2)",
    "```", worst.to_string(index=False), "```",
]

report_path = out_dir / "phase7_dcis_reliability_report.md"
report_path.write_text("\n".join(lines), encoding="utf-8")
print("=== Phase 7 Decision Matrix ===")
print(decision.to_string(index=False))
print(f"\nSaved -> {out_dir / 'phase7_decision_matrix.csv'}")
print(f"Saved -> {report_path}")
