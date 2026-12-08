import numpy as np


def run_r2_ekf_tercom(
    route: dict,
    dem_win,
    drift_bias_mps: float = 0.35,
    noise_std_mps: float = 0.25,
    baro_noise_m: float = 3.0,
    profile_len: int = 15,
    search_radius_m: float = 150.0,
    grid_step_m: float = 30.0,
    seed: int = 42,
):
    """R2: 2D EKF with periodic TERCOM-style elevation-profile correlation."""
    rng = np.random.default_rng(seed)
    n, dt = len(route["lat"]), route["dt"]
    true_elev = dem_win.query(route["lat"], route["lon"])
    meas_elev = true_elev + rng.normal(0.0, baro_noise_m, size=n)

    est_lat = np.zeros(n)
    est_lon = np.zeros(n)
    est_lat[0], est_lon[0] = route["lat"][0], route["lon"][0]

    P = np.diag([25.0, 25.0])  # position covariance (m^2)
    Q = np.diag([2.0, 2.0])    # process noise per step
    R = np.diag([400.0, 400.0])  # TERCOM measurement variance (m^2)

    offsets = np.arange(-search_radius_m, search_radius_m + 1e-6, grid_step_m)
    gx, gy = np.meshgrid(offsets, offsets)
    gx, gy = gx.ravel(), gy.ravel()

    rel_dx = np.zeros(n)
    rel_dy = np.zeros(n)

    for i in range(1, n):
        ndx = route["dx_m"][i] + (drift_bias_mps + rng.normal(0.0, noise_std_mps)) * dt
        ndy = route["dy_m"][i] + (drift_bias_mps * 0.5 + rng.normal(0.0, noise_std_mps)) * dt
        rel_dx[i], rel_dy[i] = ndx, ndy

        cos_lat = np.cos(np.deg2rad(est_lat[i - 1]))
        est_lat[i] = est_lat[i - 1] + ndy / 111320.0
        est_lon[i] = est_lon[i - 1] + ndx / (111320.0 * cos_lat)
        P += Q

        # Periodic TERCOM profile match
        if i >= profile_len and i % profile_len == 0:
            win_lats = est_lat[i - profile_len + 1 : i + 1]
            win_lons = est_lon[i - profile_len + 1 : i + 1]
            win_meas = meas_elev[i - profile_len + 1 : i + 1]

            cand_lats = win_lats[None, :] + (gy[:, None] / 111320.0)
            cand_lons = win_lons[None, :] + (gx[:, None] / (111320.0 * cos_lat))
            cand_elev = dem_win.query(cand_lats, cand_lons)

            mse = np.mean((cand_elev - win_meas[None, :]) ** 2, axis=1)
            best = int(np.argmin(mse))
            z_off = np.array([gx[best], gy[best]])  # innovation in meters (E, N)

            K = P @ np.linalg.inv(P + R)
            corr = K @ z_off
            est_lon[i] += corr[0] / (111320.0 * cos_lat)
            est_lat[i] += corr[1] / 111320.0
            P = (np.eye(2) - K) @ P

    return est_lat, est_lon
