# TAN Analytics — Decision Matrix & DCIS Reliability Report

**Project:** AI-16 (BeRAM Drones x NVIDIA DGX B200) | **Region:** Nagpur (GLO-30 DEM)

## 1. Executive Recommendation
- **Best Accuracy (2D Patch):** `B2_GRADIENT_PF` (3.92 m Nominal, 11.42 m High-Drift, ~5.5 ms/upd).
- **Best Speed-Accuracy Trade-Off (GPU):** `P5_PF_ENCODER` (15.30 m Nominal, 1.93-2.33 ms/upd, ~2.5x faster than B2).
- **1D Altimeter Baseline:** `R3_PF_RAW` (27.74 m Nominal); `P4_PF_GATED` needs improved fallback recovery.
- **Untrusted Regime:** Flat terrain under high INS drift (>= 0.50 m/s) and high baro noise (>= 6.0 m).

## 2. Decision Matrix (3 Routes x 3 Seeds)
```
        scenario          model  rmse_mean_m  rmse_std_m  p95_mean_m  max_mean_m  ms_per_update
         Nominal         R1_INS        39.13        1.90       63.79       66.53           0.00
         Nominal      R3_PF_RAW        27.74        5.82       43.80       46.30           0.04
         Nominal B2_GRADIENT_PF         3.92        0.22        6.88        9.54           5.51
         Nominal    P4_PF_GATED        29.60        5.89       55.93       62.59           0.12
         Nominal  P5_PF_ENCODER        15.30        1.76       29.60       34.79           2.33
High-Drift/Noisy         R1_INS        97.05        1.90      158.89      166.79           0.00
High-Drift/Noisy      R3_PF_RAW        83.68       12.96      135.77      143.11           0.04
High-Drift/Noisy B2_GRADIENT_PF        11.42        3.83       21.74       28.82           5.47
High-Drift/Noisy    P4_PF_GATED        98.48        7.72      169.69      183.17           0.10
High-Drift/Noisy  P5_PF_ENCODER        63.15       14.05      105.11      120.70           1.93
```

## 3. Per-Flight Monitor Events (alpha=0.10, h_alarm=15.0)
```
    route_id  first_alarm_s  severe_div_s  lead_time_s  trusted_pct  degraded_pct  fallback_pct
  test_nom_1            NaN           NaN          NaN         97.7           2.3           0.0
  test_nom_2            NaN           NaN          NaN         92.3           7.7           0.0
test_drift_1          139.0          99.0        -40.0         30.3          16.0          53.7
test_drift_2          138.0         118.0        -20.0         30.0          16.0          54.0
```

## 4. Top-5 Worst Flight Slices (Phase 2)
```
        model  drift_bias_mps  baro_noise_m terrain_class  rmse_m
       R1_INS             0.5           6.0          flat   84.15
       R1_INS             0.5           2.0          flat   84.15
R2_EKF_TERCOM             0.5           6.0          flat   79.26
    R3_PF_RAW             0.5           6.0          flat   76.85
    R3_PF_RAW             0.5           2.0          flat   69.07
```