import numpy as np
from tan.models.pf_gated import dominant_cluster_estimate


def _extract_grad_vectors(dem_win, lats: np.ndarray, lons: np.ndarray, half: int = 7) -> np.ndarray:
    """Extract normalized 2D elevation-gradient templates around each (lat, lon)."""
    cols = np.clip(np.floor((lons - dem_win.c) / dem_win.a).astype(int), half, dem_win.w - half - 1)
    rows = np.clip(np.floor((lats - dem_win.f) / dem_win.e).astype(int), half, dem_win.h - half - 1)
    size = 2 * half + 1
    vecs = np.empty((len(lats), 2 * size * size), dtype=np.float32)
    for k, (r, c) in enumerate(zip(rows, cols)):
        p = dem_win.data[r - half : r + half + 1, c - half : c + half + 1]
        gy, gx = np.gradient(p)
        v = np.concatenate([gx.ravel(), gy.ravel()])
        vecs[k] = v / (np.linalg.norm(v) + 1e-8)
    return vecs


def run_b2_gradient_pf(
    route: dict,
    dem_win,
    n_particles: int = 300,
    drift_bias_mps: float = 0.35,
    noise_std_mps: float = 0.25,
    baro_noise_m: float = 3.0,
    temp_sim: float = 0.15,
    seed: int = 42,
):
    """B2: Heightmap-gradient template matching + dominant-cluster Particle Filter."""
    rng = np.random.default_rng(seed)
    n, dt = len(route["lat"]), route["dt"]

    # Observed noisy gradient templates along true trajectory
    cols = np.clip(np.floor((route["lon"] - dem_win.c) / dem_win.a).astype(int), 7, dem_win.w - 8)
    rows = np.clip(np.floor((route["lat"] - dem_win.f) / dem_win.e).astype(int), 7, dem_win.h - 8)
    obs_vecs = np.empty((n, 2 * 15 * 15), dtype=np.float32)
    for k, (r, c) in enumerate(zip(rows, cols)):
        p = dem_win.data[r - 7 : r + 8, c - 7 : c + 8] + rng.normal(0.0, baro_noise_m, (15, 15))
        gy, gx = np.gradient(p)
        v = np.concatenate([gx.ravel(), gy.ravel()])
        obs_vecs[k] = v / (np.linalg.norm(v) + 1e-8)

    cos0 = np.cos(np.deg2rad(route["lat"][0]))
    p_lat = np.full(n_particles, route["lat"][0]) + rng.normal(0.0, 5.0, n_particles) / 111320.0
    p_lon = np.full(n_particles, route["lon"][0]) + rng.normal(0.0, 5.0, n_particles) / (111320.0 * cos0)
    weights = np.full(n_particles, 1.0 / n_particles)

    est_lat, est_lon = np.zeros(n), np.zeros(n)
    est_lat[0], est_lon[0] = route["lat"][0], route["lon"][0]

    for i in range(1, n):
        ndx = route["dx_m"][i] + (drift_bias_mps + rng.normal(0.0, noise_std_mps)) * dt
        ndy = route["dy_m"][i] + (drift_bias_mps * 0.5 + rng.normal(0.0, noise_std_mps)) * dt
        p_lat += (ndy + rng.normal(0.0, 1.5, n_particles)) / 111320.0
        p_lon += (ndx + rng.normal(0.0, 1.5, n_particles)) / (111320.0 * np.cos(np.deg2rad(p_lat)))

        p_vecs = _extract_grad_vectors(dem_win, p_lat, p_lon)
        sim = p_vecs @ obs_vecs[i]

        log_w = np.log(weights + 1e-300) + (sim / temp_sim)
        weights = np.exp(log_w - np.max(log_w))
        weights /= np.sum(weights)

        if (1.0 / np.sum(weights**2)) < n_particles / 2.0:
            pos = (rng.random() + np.arange(n_particles)) / n_particles
            idx = np.clip(np.searchsorted(np.cumsum(weights), pos), 0, n_particles - 1)
            p_lat, p_lon = p_lat[idx], p_lon[idx]
            weights.fill(1.0 / n_particles)

        est_lat[i], est_lon[i] = dominant_cluster_estimate(p_lat, p_lon, weights)

    return est_lat, est_lon
