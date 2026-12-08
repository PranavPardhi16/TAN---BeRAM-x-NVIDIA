import numpy as np


def run_r1_ins(route: dict, drift_bias_mps: float = 0.35, noise_std_mps: float = 0.25, seed: int = 42):
    """R1: Pure dead reckoning with constant velocity bias + white noise (no terrain correction)."""
    rng = np.random.default_rng(seed)
    n = len(route["lat"])
    dt = route["dt"]

    est_lat = np.zeros(n)
    est_lon = np.zeros(n)
    est_lat[0], est_lon[0] = route["lat"][0], route["lon"][0]

    for i in range(1, n):
        noisy_dx = route["dx_m"][i] + (drift_bias_mps + rng.normal(0.0, noise_std_mps)) * dt
        noisy_dy = route["dy_m"][i] + (drift_bias_mps * 0.5 + rng.normal(0.0, noise_std_mps)) * dt
        est_lat[i] = est_lat[i - 1] + noisy_dy / 111320.0
        est_lon[i] = est_lon[i - 1] + noisy_dx / (111320.0 * np.cos(np.deg2rad(est_lat[i - 1])))

    return est_lat, est_lon
