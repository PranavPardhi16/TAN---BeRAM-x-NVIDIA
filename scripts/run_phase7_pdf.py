from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

out_dir = Path("outputs")
rep_dir = Path("reports")
rep_dir.mkdir(exist_ok=True)

dec = pd.read_csv(out_dir / "phase7_decision_matrix.csv")
events = pd.read_csv(out_dir / "monitor_events.csv")
segs = pd.read_csv(out_dir / "flight_segments.csv")
err_col = "rmse_m" if "rmse_m" in segs.columns else segs.select_dtypes("number").columns[-1]
gcols = [c for c in ["model", "drift_bias_mps", "baro_noise_m", "terrain_class"] if c in segs.columns]
worst = segs.groupby(gcols, as_index=False)[err_col].mean().sort_values(err_col, ascending=False).head(5).round(2)

pdf_path = out_dir / "phase7_tan_report.pdf"
with PdfPages(pdf_path) as pdf:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.suptitle("TAN Analytics — Phase 7 Results & Decision Matrix", fontsize=14, fontweight="bold", y=0.97)
    fig.text(0.5, 0.94, "AI-16 (BeRAM Drones x NVIDIA DGX B200) | Nagpur GLO-30 DEM | 3 Routes x 3 Seeds", ha="center", fontsize=9, color="#444")

    summary = (
        "Executive Highlights:\n"
        "• Best Accuracy (2D Patch): B2_GRADIENT_PF — 3.92 m Nominal, 11.42 m High-Drift (~5.5 ms/upd).\n"
        "• Best GPU Speed-Accuracy Trade-Off: P5_PF_ENCODER — 15.30 m Nominal, 1.93-2.33 ms/upd (~2.5x faster than B2).\n"
        "• 1D Altimeter Baseline: R3_PF_RAW (27.74 m Nominal); P4_PF_GATED needs improved fallback recovery."
    )
    fig.text(0.06, 0.84, summary, fontsize=8.5, va="top", family="sans-serif",
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#f4f6f8", edgecolor="#cccccc"))

    ax_tbl = fig.add_axes([0.05, 0.48, 0.90, 0.30])
    ax_tbl.axis("off")
    ax_tbl.set_title("1. Phase 7 Decision Matrix", loc="left", fontsize=10, fontweight="bold")
    tbl = ax_tbl.table(cellText=dec.values, colLabels=dec.columns, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(7.5); tbl.scale(1, 1.35)

    ax_bar = fig.add_axes([0.09, 0.08, 0.85, 0.34])
    models = dec["model"].unique()
    x = np.arange(len(models))
    nom = dec[dec["scenario"] == "Nominal"].set_index("model").loc[models, "rmse_mean_m"]
    hi = dec[dec["scenario"] == "High-Drift/Noisy"].set_index("model").loc[models, "rmse_mean_m"]
    ax_bar.bar(x - 0.18, nom, 0.35, label="Nominal", color="#2b6cb0")
    ax_bar.bar(x + 0.18, hi, 0.35, label="High-Drift/Noisy", color="#c53030")
    ax_bar.set_xticks(x); ax_bar.set_xticklabels(models, fontsize=8, rotation=12)
    ax_bar.set_ylabel("Mean RMSE (m)"); ax_bar.set_title("2. Model RMSE Comparison", fontsize=10, fontweight="bold")
    ax_bar.grid(axis="y", linestyle="--", alpha=0.4); ax_bar.legend()
    pdf.savefig(fig); plt.close(fig)

    fig2 = plt.figure(figsize=(8.27, 11.69))
    fig2.suptitle("TAN Analytics — Reliability Diagnostics & Latency Profile", fontsize=13, fontweight="bold", y=0.97)

    ax_lat = fig2.add_axes([0.10, 0.64, 0.83, 0.26])
    nom_df = dec[dec["scenario"] == "Nominal"]
    ax_lat.scatter(nom_df["ms_per_update"], nom_df["rmse_mean_m"], s=90, color="#2f855a")
    for _, r in nom_df.iterrows():
        ax_lat.annotate(r["model"], (r["ms_per_update"], r["rmse_mean_m"]), xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax_lat.set_xlabel("Latency (ms / update)"); ax_lat.set_ylabel("Nominal RMSE (m)")
    ax_lat.set_title("3. Accuracy vs. Inference Latency (Nominal)", fontsize=10, fontweight="bold")
    ax_lat.grid(True, linestyle="--", alpha=0.4)

    ax_ev = fig2.add_axes([0.05, 0.34, 0.90, 0.22])
    ax_ev.axis("off")
    ax_ev.set_title("4. Phase 3 Per-Flight Monitor Events (alpha=0.10, h_alarm=15.0)", loc="left", fontsize=10, fontweight="bold")
    t_ev = ax_ev.table(cellText=events.values, colLabels=events.columns, loc="center", cellLoc="center")
    t_ev.auto_set_font_size(False); t_ev.set_fontsize(7.2); t_ev.scale(1, 1.35)

    ax_w = fig2.add_axes([0.05, 0.07, 0.90, 0.21])
    ax_w.axis("off")
    ax_w.set_title("5. Top-5 Worst Flight Slices (Phase 2 Diagnostics)", loc="left", fontsize=10, fontweight="bold")
    t_w = ax_w.table(cellText=worst.values, colLabels=worst.columns, loc="center", cellLoc="center")
    t_w.auto_set_font_size(False); t_w.set_fontsize(7.5); t_w.scale(1, 1.35)

    pdf.savefig(fig2); plt.close(fig2)

(rep_dir / "phase7_tan_report.pdf").write_bytes(pdf_path.read_bytes())
print(f"Saved -> {pdf_path}")
print(f"Copied -> {rep_dir / 'phase7_tan_report.pdf'}")
