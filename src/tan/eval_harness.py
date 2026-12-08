import time
import numpy as np


def generate_route(
    start_lat: float,
    start_lon: float,
    n_steps: int = 300,
    dt: float = 1.0,
    speed_mps: float = 15.0,
    heading_deg: float = 45.0,
    seed: int = 42,
):
    """Generate a synthetic ground-truth trajectory (lat, lon, dx_m, dy_m) in Nagpur."""
    rng = np.random.default_rng(seed)
    heading = np.deg2rad(heading_deg)
    lat, lon = start_lat, start_lon
    lats, lons, dxs, dys = [lat], [lon], [0.0], [0.0]

    for _ in range(n_steps - 1):
        heading += rng.normal(0.0, np.deg2rad(1.5))  # gentle heading wander
        dx = speed_mps * dt * np.sin(heading)       # East (m)
        dy = speed_mps * dt * np.cos(heading)       # North (m)
        lat += dy / 111320.0
        lon += dx / (111320.0 * np.cos(np.deg2rad(lat)))
        lats.append(lat)
        lons.append(lon)
        dxs.append(dx)
        dys.append(dy)

    return {
        "lat": np.array(lats),
        "lon": np.array(lons),
        "dx_m": np.array(dxs),
        "dy_m": np.array(dys),
        "dt": dt,
    }


def evaluate_model(model_fn, route: dict, **kwargs) -> dict:
    """Run a localization model on a route and return standard Phase 1 metrics."""
    t0 = time.perf_counter()
    est_lat, est_lon = model_fn(route, **kwargs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    d_north = (est_lat - route["lat"]) * 111320.0
    d_east = (est_lon - route["lon"]) * 111320.0 * np.cos(np.deg2rad(route["lat"]))
    err_m = np.hypot(d_north, d_east)

    dist_km = np.sum(np.hypot(route["dx_m"], route["dy_m"])) / 1000.0
    return {
        "rmse_m": round(float(np.sqrt(np.mean(err_m**2))), 2),
        "median_m": round(float(np.median(err_m)), 2),
        "p95_m": round(float(np.percentile(err_m, 95)), 2),
        "max_m": round(float(np.max(err_m)), 2),
        "drift_m_per_km": round(float(err_m[-1] / max(dist_km, 1e-6)), 2),
        "ms_per_update": round(elapsed_ms / len(err_m), 4),
    }
