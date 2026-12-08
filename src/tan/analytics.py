import numpy as np
import pandas as pd


def classify_terrain(roughness_m: float, relief_m: float) -> str:
    if roughness_m < 3.0 and relief_m < 12.0:
        return "flat"
    elif roughness_m < 8.0 and relief_m < 30.0:
        return "rolling"
    return "hilly"


def build_spatial_grid(dem_win, cell_pixels: int = 8) -> pd.DataFrame:
    """Aggregate GLO-30 DEM window into ~250 m cells (8 x 30m pixels)."""
    data = dem_win.data
    h, w = data.shape
    dy, dx = np.gradient(data, 30.0)  # approx 30m pixel spacing
    slope_deg = np.degrees(np.arctan(np.hypot(dx, dy)))

    rows = []
    for r in range(0, h - cell_pixels + 1, cell_pixels):
        for c in range(0, w - cell_pixels + 1, cell_pixels):
            patch = data[r : r + cell_pixels, c : c + cell_pixels]
            s_patch = slope_deg[r : r + cell_pixels, c : c + cell_pixels]
            mean_e = float(np.mean(patch))
            relief = float(np.max(patch) - np.min(patch))
            rough = float(np.std(patch))
            lat_c = dem_win.f + (r + cell_pixels / 2.0) * dem_win.e
            lon_c = dem_win.c + (c + cell_pixels / 2.0) * dem_win.a
            rows.append({
                "cell_id": f"r{r}_c{c}",
                "lat_center": round(lat_c, 6),
                "lon_center": round(lon_c, 6),
                "mean_elev_m": round(mean_e, 2),
                "relief_m": round(relief, 2),
                "roughness_m": round(rough, 2),
                "mean_slope_deg": round(float(np.mean(s_patch)), 2),
                "max_slope_deg": round(float(np.max(s_patch)), 2),
                "terrain_class": classify_terrain(rough, relief),
            })
    return pd.DataFrame(rows)


def build_flight_segments(
    route_id: str,
    model_name: str,
    route: dict,
    est_lat: np.ndarray,
    est_lon: np.ndarray,
    dem_win,
    drift_bias_mps: float,
    baro_noise_m: float,
    ms_per_update: float,
    window_steps: int = 10,
) -> pd.DataFrame:
    """Slice a flight into 10-second segments with error & local terrain stats."""
    d_north = (est_lat - route["lat"]) * 111320.0
    d_east = (est_lon - route["lon"]) * 111320.0 * np.cos(np.deg2rad(route["lat"]))
    err_m = np.hypot(d_north, d_east)
    step_dist_m = np.hypot(route["dx_m"], route["dy_m"])
    cum_dist_km = np.cumsum(step_dist_m) / 1000.0
    elev = dem_win.query(route["lat"], route["lon"])

    rows = []
    n = len(err_m)
    for s_idx, start in enumerate(range(0, n, window_steps)):
        end = min(start + window_steps, n)
        seg_err = err_m[start:end]
        seg_elev = elev[start:end]
        rough = float(np.std(seg_elev))
        relief = float(np.max(seg_elev) - np.min(seg_elev))
        rows.append({
            "route_id": route_id,
            "model": model_name,
            "segment_id": s_idx,
            "dist_km": round(float(cum_dist_km[end - 1]), 3),
            "drift_bias_mps": drift_bias_mps,
            "baro_noise_m": baro_noise_m,
            "terrain_class": classify_terrain(rough, relief),
            "rmse_m": round(float(np.sqrt(np.mean(seg_err**2))), 2),
            "median_m": round(float(np.median(seg_err)), 2),
            "max_m": round(float(np.max(seg_err)), 2),
            "tan_active": model_name != "R1_INS",
            "ms_per_update": round(ms_per_update, 4),
        })
    return pd.DataFrame(rows)
