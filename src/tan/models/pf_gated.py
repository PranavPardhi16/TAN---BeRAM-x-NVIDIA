import numpy as np


def dominant_cluster_estimate(p_lat: np.ndarray, p_lon: np.ndarray, weights: np.ndarray):
    mean_lat = float(np.sum(weights * p_lat))
    mean_lon = float(np.sum(weights * p_lon))
    mask = (p_lat >= mean_lat) if np.var(p_lat) >= np.var(p_lon) else (p_lon >= mean_lon)
    w1, w2 = float(np.sum(weights[mask])), float(np.sum(weights[~mask]))
    if w1 >= w2 and w1 > 0:
        return float(np.sum(weights[mask] * p_lat[mask]) / w1), float(np.sum(weights[mask] * p_lon[mask]) / w1)
    if w2 > 0:
        return float(np.sum(weights[~mask] * p_lat[~mask]) / w2), float(np.sum(weights[~mask] * p_lon[~mask]) / w2)
    return mean_lat, mean_lon


def run_pf_gated(
    route: dict, dem_win, n_particles: int = 300,
    drift_bias_mps: float = 0.35, noise_std_mps: float = 0.25,
    baro_noise_m: float = 3.0, obs_sigma_m: float = 5.0,
    conformal_thresh: float = 4.95, k_slack: float = 1.0, h_alarm: float = 15.0,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    n, dt = len(route["lat"]), route["dt"]
    meas_elev = dem_win.query(route["lat"], route["lon"]) + rng.normal(0.0, baro_noise_m, size=n)

    cos0 = np.cos(np.deg2rad(route["lat"][0]))
    p_lat = np.full(n_particles, route["lat"][0]) + rng.normal(0.0, 5.0, n_particles) / 111320.0
    p_lon = np.full(n_particles, route["lon"][0]) + rng.normal(0.0, 5.0, n_particles) / (111320.0 * cos0)
    weights = np.full(n_particles, 1.0 / n_particles)

    est_lat, est_lon = np.zeros(n), np.zeros(n)
    est_lat[0], est_lon[0] = route["lat"][0], route["lon"][0]
    cusum = 0.0

    for i in range(1, n):
        ndx = route["dx_m"][i] + (drift_bias_mps + rng.normal(0.0, noise_std_mps)) * dt
        ndy = route["dy_m"][i] + (drift_bias_mps * 0.5 + rng.normal(0.0, noise_std_mps)) * dt
        p_lat += (ndy + rng.normal(0.0, 1.5, n_particles)) / 111320.0
        p_lon += (ndx + rng.normal(0.0, 1.5, n_particles)) / (111320.0 * np.cos(np.deg2rad(p_lat)))

        pred_lat, pred_lon = dominant_cluster_estimate(p_lat, p_lon, weights)
        res = abs(meas_elev[i] - float(dem_win.query(np.array([pred_lat]), np.array([pred_lon]))[0]))
        cusum = max(0.0, cusum + max(0.0, res - conformal_thresh) - k_slack)
        state = "Fallback" if cusum >= h_alarm else ("Degraded" if res > conformal_thresh else "Trusted")

        if state != "Fallback":
            sigma = obs_sigma_m if state == "Trusted" else obs_sigma_m * 3.0
            log_w = np.log(weights + 1e-300) - 0.5 * ((meas_elev[i] - dem_win.query(p_lat, p_lon)) / sigma) ** 2
            weights = np.exp(log_w - np.max(log_w))
            weights /= np.sum(weights)
            if (1.0 / np.sum(weights**2)) < n_particles / 2.0:
                pos = (rng.random() + np.arange(n_particles)) / n_particles
                idx = np.clip(np.searchsorted(np.cumsum(weights), pos), 0, n_particles - 1)
                p_lat, p_lon = p_lat[idx], p_lon[idx]
                weights.fill(1.0 / n_particles)

        est_lat[i], est_lon[i] = dominant_cluster_estimate(p_lat, p_lon, weights)

    return est_lat, est_lon
