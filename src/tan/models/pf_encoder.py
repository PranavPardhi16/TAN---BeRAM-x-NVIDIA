import numpy as np
import torch
from tan.models.encoder import TerrainPatchEncoder
from tan.models.pf_gated import dominant_cluster_estimate


def _extract_patches(dem_win, lats: np.ndarray, lons: np.ndarray, half: int = 7) -> np.ndarray:
    cols = np.clip(np.floor((lons - dem_win.c) / dem_win.a).astype(int), half, dem_win.w - half - 1)
    rows = np.clip(np.floor((lats - dem_win.f) / dem_win.e).astype(int), half, dem_win.h - half - 1)
    patches = np.empty((len(lats), 1, 2 * half + 1, 2 * half + 1), dtype=np.float32)
    for k, (r, c) in enumerate(zip(rows, cols)):
        p = dem_win.data[r - half : r + half + 1, c - half : c + half + 1]
        patches[k, 0] = p - p.mean()
    return patches


@torch.no_grad()
def run_pf_encoder(
    route: dict,
    dem_win,
    ckpt_path: str = "outputs/terrain_encoder.pt",
    n_particles: int = 300,
    drift_bias_mps: float = 0.35,
    noise_std_mps: float = 0.25,
    baro_noise_m: float = 3.0,
    temp_sim: float = 0.15,
    seed: int = 42,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TerrainPatchEncoder(emb_dim=32).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    rng = np.random.default_rng(seed)
    n, dt = len(route["lat"]), route["dt"]

    # Pre-encode noisy observed patches along the true trajectory
    obs_patches = _extract_patches(dem_win, route["lat"], route["lon"])
    obs_patches += rng.normal(0.0, baro_noise_m, size=obs_patches.shape).astype(np.float32)
    obs_embs = model(torch.from_numpy(obs_patches).to(device))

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

        p_patches = _extract_patches(dem_win, p_lat, p_lon)
        p_embs = model(torch.from_numpy(p_patches).to(device))
        sim = (p_embs @ obs_embs[i]).cpu().numpy()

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
