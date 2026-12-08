import numpy as np


def compute_errors_m(route: dict, est_lat: np.ndarray, est_lon: np.ndarray) -> np.ndarray:
    d_north = (est_lat - route["lat"]) * 111320.0
    d_east = (est_lon - route["lon"]) * 111320.0 * np.cos(np.deg2rad(route["lat"]))
    return np.hypot(d_north, d_east)


def find_severe_divergence(err_m: np.ndarray, err_thresh_m: float = 50.0, consec_steps: int = 5):
    """Return (is_divergent_mask, first_divergence_idx or None)."""
    above = (err_m > err_thresh_m).astype(int)
    run = np.convolve(above, np.ones(consec_steps, dtype=int), mode="valid")
    hits = np.where(run == consec_steps)[0]
    first_idx = int(hits[0] + consec_steps - 1) if len(hits) > 0 else None
    mask = np.zeros(len(err_m), dtype=bool)
    if first_idx is not None:
        mask[first_idx:] = True
    return mask, first_idx


def calibrate_conformal_threshold(cal_residuals: np.ndarray, alpha: float = 0.10) -> float:
    """Finite-sample split-conformal quantile on calibration residuals only."""
    scores = np.sort(np.asarray(cal_residuals, dtype=float))
    n = len(scores)
    q_idx = min(int(np.ceil((n + 1) * (1.0 - alpha))) - 1, n - 1)
    return float(scores[max(q_idx, 0)])


def run_cusum_conformal_monitor(
    residuals: np.ndarray,
    conformal_thresh: float,
    k_slack: float = 1.0,
    h_alarm: float = 15.0,
):
    """
    Combine conformal residual gating with one-sided CUSUM.
    Trust states:
      - Trusted:  residual <= conformal_thresh and CUSUM < h_alarm
      - Degraded: residual > conformal_thresh  and CUSUM < h_alarm
      - Fallback: CUSUM >= h_alarm
    """
    n = len(residuals)
    cusum = np.zeros(n)
    states = []
    alarms = np.zeros(n, dtype=bool)

    for i in range(n):
        excess = max(0.0, residuals[i] - conformal_thresh)
        prev = cusum[i - 1] if i > 0 else 0.0
        cusum[i] = max(0.0, prev + excess - k_slack)

        if cusum[i] >= h_alarm:
            states.append("Fallback")
            alarms[i] = True
        elif residuals[i] > conformal_thresh:
            states.append("Degraded")
        else:
            states.append("Trusted")

    return cusum, states, alarms
