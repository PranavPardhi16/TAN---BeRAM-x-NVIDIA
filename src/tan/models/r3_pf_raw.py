import numpy as np


def run_r3_pf_raw(
    route: dict,
    dem_win,
    n_particles: int = 300,
    drift_bias_mps: float = 0.35,
    noise_std_mps: float = 0.25,
    baro_noise_m: float = 3.0,
    obs_sigma_m: float = 5.0,
    seed: int = 42,
):
    """R3: Bootstrap Particle Filter using raw GLO-30 elevation likelihood."""
    rng = np.random.default_rng(seed)
    n, dt = len(route["lat"]), route["dt"]
    true_elev = dem_win.query(route["lat"], route["lon"])
    meas_elev = true_elev + rng.normal(0.0, baro_noise_m, size=n)

    p_lat = np.full(n_particles, route["lat"][0]) + rng.normal(0.0, 5.0, n_particles) / 111320.0
    cos0 = np.cos(np.deg2rad(route["lat"][0]))
    p_lon = np.full(n_particles, route["lon"][0]) + rng.normal(0.0, 5.0, n_particles) / (111320.0 * cos0)
    weights = np.full(n_particles, 1.0 / n_particles)

    est_lat = np.zeros(n)
    est_lon = np.zeros(n)
    est_lat[0], est_lon[0] = route["lat"][0], route["lon"][0]

    for i in range(1, n):
        ndx = route["dx_m"][i] + (drift_bias_mps + rng.normal(0.0, noise_std_mps)) * dt
        ndy = route["dy_m"][i] + (drift_bias_mps * 0.5 + rng.normal(0.0, noise_std_mps)) * dt

        # Predict with particle process spread
        cos_lat = np.cos(np.deg2rad(p_lat))
        p_lat += (ndy + rng.normal(0.0, 1.5, n_particles)) / 111320.0
        p_lon += (ndx + rng.normal(0.0, 1.5, n_particles)) / (111320.0 * cos_lat)

        # Update weights from raw elevation likelihood
        p_elev = dem_win.query(p_lat, p_lon)
        log_w = np.log(weights + 1e-300) - 0.5 * ((meas_elev[i] - p_elev) / obs_sigma_m) ** 2
        log_w -= np.max(log_w)
        weights = np.exp(log_w)
        weights /= np.sum(weights)

        est_lat[i] = float(np.sum(weights * p_lat))
        est_lon[i] = float(np.sum(weights * p_lon))

        # Systematic resampling when ESS < N/2
        ess = 1.0 / np.sum(weights**2)
        if ess < n_particles / 2.0:
            positions = (rng.random() + np.arange(n_particles)) / n_particles
            idx = np.searchsorted(np.cumsum(weights), positions)
            idx = np.clip(idx, 0, n_particles - 1)
            p_lat, p_lon = p_lat[idx], p_lon[idx]
            weights.fill(1.0 / n_particles)

    return est_lat, est_lon
