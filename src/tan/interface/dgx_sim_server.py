import asyncio, json, math, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
GRID = 128

class LiveTerrainEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 32)
        )
    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)

ENCODER = LiveTerrainEncoder().to(DEVICE)

def build_terrain_gpu(preset="nagpur", relief=55.0, roughness=0.45, seed=42):
    torch.manual_seed(int(seed))
    y = torch.linspace(-1, 1, GRID, device=DEVICE).view(-1, 1).expand(GRID, GRID)
    x = torch.linspace(-1, 1, GRID, device=DEVICE).view(1, -1).expand(GRID, GRID)
    if preset == "flat":
        dem = 2.0 * torch.sin(3 * x) + 1.5 * torch.cos(3 * y)
    elif preset == "hills":
        dem = 0.65 * torch.sin(4.5 * x) * torch.cos(4.5 * y) + 0.45 * torch.sin(7 * x + 2 * y)
    elif preset == "ridge":
        dem = torch.exp(-((x - 0.3 * y) ** 2) / 0.12) + 0.4 * torch.sin(9 * y)
    else:
        dem = 0.65 * torch.sin(4.2 * x + 2.8 * y) + 0.45 * torch.cos(5.0 * y - 3.2 * x) + 0.35 * torch.exp(-((x + 0.15) ** 2 + (y + 0.05) ** 2) / 0.14)
    sm = F.avg_pool2d(torch.randn((1, 1, GRID, GRID), device=DEVICE), 5, 1, 2).squeeze()
    dem = 300.0 + relief * ((dem - dem.min()) / (dem.max() - dem.min() + 1e-6) + roughness * 0.30 * sm)
    gy, gx = torch.gradient(dem)
    return dem, torch.stack([gx, gy], dim=0)

def ground_z(dem_cpu, x, y):
    x, y = float(np.clip(x, 0.0, GRID - 1.001)), float(np.clip(y, 0.0, GRID - 1.001))
    x0, y0 = int(x), int(y)
    dx, dy = x - x0, y - y0
    if dx + dy <= 1.0:
        h = (1 - dx - dy) * dem_cpu[y0, x0] + dx * dem_cpu[y0, x0 + 1] + dy * dem_cpu[y0 + 1, x0]
    else:
        h = (dx + dy - 1) * dem_cpu[y0 + 1, x0 + 1] + (1 - dy) * dem_cpu[y0, x0 + 1] + (1 - dx) * dem_cpu[y0 + 1, x0]
    return float((h - 300.0) * 0.32)

def extract_patches(dem, xs, ys):
    pad = F.pad(dem[None, None], (7, 7, 7, 7), mode="reflect")[0, 0]
    xi, yi = xs.long().clamp(0, GRID - 1).tolist(), ys.long().clamp(0, GRID - 1).tolist()
    ps = [pad[y0:y0 + 15, x0:x0 + 15] - pad[y0:y0 + 15, x0:x0 + 15].mean() for x0, y0 in zip(xi, yi)]
    return torch.stack(ps).unsqueeze(1)

app = FastAPI()

@app.get("/")
async def index():
    return HTMLResponse(Path("reports/dgx_live_studio.html").read_text(encoding="utf-8"))

@app.websocket("/ws")
async def ws_sim(ws: WebSocket):
    await ws.accept()
    cfg = {"terrain": "nagpur", "relief": 55.0, "roughness": 0.45, "cruise_agl": 16.5, "wind_mps": 4.0, "wind_deg": 45.0, "rain": 0.1, "baro_noise": 1.5, "drift_bias": 0.18, "model": "P5_PF_ENCODER", "gps_denied": False, "epochs": 25}
    dem, grad = build_terrain_gpu(cfg["terrain"], cfg["relief"], cfg["roughness"])
    dem_cpu = dem.detach().cpu().numpy()
    running, t1, t2, tx, ty = False, [82, 78], [110, 106], 96.0, 92.0
    pos = np.array([16.0, 18.0], dtype=np.float32)
    est = pos.copy()
    z = ground_z(dem_cpu, pos[0], pos[1]) + float(cfg["cruise_agl"])
    particles = np.random.normal(loc=pos, scale=1.5, size=(160, 2)).astype(np.float32)
    stage, soc, latch, t_sim, cusum, hold, leg = "CORRIDOR_TRANSIT", 42.0, 0.0, 0.0, 0.0, 0, 0

    def wire_heights():
        z1, z2 = ground_z(dem_cpu, t1[0], t1[1]), ground_z(dem_cpu, t2[0], t2[1])
        return z1, z2, 0.5 * (z1 + z2) + 12.8

    async def send_dem():
        z1, z2, wz = wire_heights()
        vram = round(torch.cuda.memory_allocated() / 1e6, 1) if torch.cuda.is_available() else 0
        await ws.send_json({"type": "terrain", "gpu": GPU_NAME, "vram_mb": vram, "dem": np.round(dem_cpu, 1).tolist(), "tower1": t1, "tower2": t2, "t1_z": round(z1, 2), "t2_z": round(z2, 2), "wire_z": round(wz, 2)})

    await send_dem()
    try:
        while True:
            try:
                msg = json.loads(await asyncio.wait_for(ws.receive_text(), timeout=0.06))
                cmd = msg.get("cmd")
                if cmd == "config":
                    cfg.update(msg.get("cfg", {}))
                    dem, grad = build_terrain_gpu(cfg["terrain"], float(cfg["relief"]), float(cfg["roughness"]))
                    dem_cpu = dem.detach().cpu().numpy()
                    await send_dem()
                    if not running:
                        z = ground_z(dem_cpu, pos[0], pos[1]) + float(cfg["cruise_agl"])
                elif cmd == "start":
                    pos = np.array([16.0, 18.0], dtype=np.float32)
                    est = pos.copy()
                    z = ground_z(dem_cpu, pos[0], pos[1]) + float(cfg["cruise_agl"])
                    particles = np.random.normal(loc=pos, scale=1.5, size=(160, 2)).astype(np.float32)
                    stage, soc, latch, t_sim, cusum, hold, leg, running = "CORRIDOR_TRANSIT", 42.0, 0.0, 0.0, 0.0, 0, 0, True
                elif cmd == "stop":
                    running = False
                elif cmd == "gps_toggle":
                    cfg["gps_denied"] = bool(msg.get("val", True))
                elif cmd == "train":
                    running = False
                    opt = torch.optim.Adam(ENCODER.parameters(), lr=3e-3)
                    ENCODER.train()
                    n_ep = int(cfg.get("epochs", 25))
                    nstd = float(cfg["baro_noise"]) + 3.0 * float(cfg["rain"])
                    for ep in range(1, n_ep + 1):
                        t0 = time.perf_counter()
                        xs, ys = torch.randint(8, GRID - 8, (128,), device=DEVICE), torch.randint(8, GRID - 8, (128,), device=DEVICE)
                        p1 = extract_patches(dem, xs, ys)
                        p2 = p1 + torch.randn_like(p1) * nstd
                        loss = F.cross_entropy((ENCODER(p1) @ ENCODER(p2).T) / 0.15, torch.arange(128, device=DEVICE))
                        opt.zero_grad(); loss.backward(); opt.step()
                        await ws.send_json({"type": "train", "epoch": ep, "total": n_ep, "loss": round(float(loss), 4), "ms": round((time.perf_counter() - t0) * 1000, 1)})
                        await asyncio.sleep(0.02)
                    ENCODER.eval()
                    torch.save(ENCODER.state_dict(), "outputs/live_terrain_encoder.pt")
                    await ws.send_json({"type": "train_done", "path": "outputs/live_terrain_encoder.pt"})
            except asyncio.TimeoutError:
                pass

            if running:
                t0 = time.perf_counter(); t_sim += 0.1; prev_pos = pos.copy(); cruise_agl = float(cfg["cruise_agl"])
                _, _, wz = wire_heights()
                gust = float(cfg["wind_mps"]) * (1.0 + 0.25 * math.sin(t_sim * 1.7))
                wrad = math.radians(float(cfg["wind_deg"]))
                w_vec = np.array([0.035 * gust * math.cos(wrad), 0.035 * gust * math.sin(wrad)], dtype=np.float32)
                u_along = np.array([0.7071, 0.7071], dtype=np.float32)
                u_perp = np.array([-0.7071, 0.7071], dtype=np.float32)
                wp_entry = np.array([tx, ty], dtype=np.float32) - 26.0 * u_along + 13.0 * u_perp
                wp_mid = np.array([tx, ty], dtype=np.float32) + 13.0 * u_perp

                if stage == "CORRIDOR_TRANSIT":
                    tgt = wp_entry if leg == 0 else wp_mid
                    spd = 1.50 if leg == 0 else 1.35
                    d_leg = float(np.linalg.norm(tgt - pos))
                    pos = np.clip(pos + ((tgt - pos) / (d_leg + 1e-6)) * spd + w_vec * 0.12, 2, GRID - 3)
                    soc = max(15.0, soc - 0.05)
                    gz_now = ground_z(dem_cpu, pos[0], pos[1])
                    d_wire = float(np.linalg.norm(np.array([tx, ty]) - pos))
                    z = max(gz_now + cruise_agl, (wz + 6.5) if (leg == 1 or d_wire < 26.0) else -1e9)
                    if leg == 0 and d_leg < 3.0: leg = 1
                    elif leg == 1 and d_leg < 2.5: stage, hold = "HANDOFF_DETECT", 0
                elif stage == "HANDOFF_DETECT":
                    pos = np.clip(pos + 0.40 * (wp_mid - pos) + w_vec * 0.05, 2, GRID - 3)
                    gz_now = ground_z(dem_cpu, pos[0], pos[1])
                    z += 0.35 * (max(gz_now + cruise_agl, wz + 6.5) - z); hold += 1
                    if hold >= 8: stage = "TERMINAL_ALIGN"
                elif stage == "TERMINAL_ALIGN":
                    d_w = float(np.linalg.norm(np.array([tx, ty]) - pos))
                    pos = pos + ((np.array([tx, ty]) - pos) / (d_w + 1e-6)) * min(0.85, 0.45 * d_w)
                    z_goal = (wz + 6.0) if d_w > 0.65 else wz
                    z += 0.32 * (z_goal - z)
                    if d_w < 0.35 and abs(z - wz) < 0.28: stage = "PERCH_LATCH"
                elif stage == "PERCH_LATCH":
                    pos = np.array([tx, ty], dtype=np.float32); z = wz; latch = min(100.0, latch + 14.0)
                    if latch >= 100.0: stage = "PHS_HARVEST"
                elif stage == "PHS_HARVEST":
                    pos = np.array([tx, ty], dtype=np.float32); z = wz; soc = min(98.0, soc + 2.8)
                    if soc >= 98.0: stage = "UNDOCK_RESUME"
                elif stage == "UNDOCK_RESUME":
                    latch = max(0.0, latch - 25.0)
                    d_away = float(np.linalg.norm(pos - np.array([tx, ty])))
                    if z < wz + 6.0 and d_away < 3.0:
                        z += 0.70
                    else:
                        pos = np.clip(pos + 0.85 * u_along + 0.85 * u_perp, 2, GRID - 3)
                        gz_now = ground_z(dem_cpu, pos[0], pos[1])
                        z = max(gz_now + cruise_agl, (wz + 6.5) if d_away < 16.0 else -1e9)
                    if pos[0] > 118 or pos[1] > 118 or pos[0] < 12: running = False

                for tw in (t1, t2):
                    dv = pos - np.array(tw, dtype=np.float32); dt = float(np.linalg.norm(dv))
                    if dt < 10.5: pos = np.clip(pos + (dv / (dt + 1e-6)) * (10.5 - dt) * 0.7, 2, GRID - 3)
                gz_here = ground_z(dem_cpu, pos[0], pos[1]); step_vel = pos - prev_pos

                drift, noise_m = float(cfg["drift_bias"]) + 0.05 * gust, float(cfg["baro_noise"]) + 2.5 * float(cfg["rain"])
                if not cfg["gps_denied"]:
                    est = pos + np.random.normal(0, 0.35, 2)
                    particles = np.random.normal(loc=est, scale=0.8, size=particles.shape)
                else:
                    particles = np.clip(particles + step_vel + np.random.normal(0, 0.55 + 0.25 * drift, particles.shape), 2, GRID - 3)
                    px, py = torch.tensor(particles[:, 0], device=DEVICE), torch.tensor(particles[:, 1], device=DEVICE)
                    if cfg["model"] == "P5_PF_ENCODER":
                        with torch.no_grad():
                            q = ENCODER(extract_patches(dem, torch.tensor([pos[0]], device=DEVICE), torch.tensor([pos[1]], device=DEVICE)) + torch.randn((1, 1, 15, 15), device=DEVICE) * noise_m * 0.2)
                            w = torch.softmax((ENCODER(extract_patches(dem, px, py)) @ q.T).squeeze(-1) * 8.0, dim=0).cpu().numpy()
                    elif cfg["model"] == "B2_GRADIENT_PF":
                        d2 = ((grad[:, py.long(), px.long()] - grad[:, int(pos[1]), int(pos[0])].unsqueeze(1)) ** 2).sum(dim=0)
                        w = torch.softmax(-d2 / (0.6 + noise_m * 0.2), dim=0).cpu().numpy()
                    else:
                        zq = dem[int(pos[1]), int(pos[0])] + float(np.random.normal(0, noise_m))
                        w = torch.softmax(-((dem[py.long(), px.long()] - zq) ** 2) / (2.0 * (noise_m ** 2 + 1.0)), dim=0).cpu().numpy()
                    est = (particles * w[:, None]).sum(axis=0)
                    particles = particles[np.random.choice(len(particles), len(particles), p=w)] + np.random.normal(0, 0.35, particles.shape)

                rmse = float(np.linalg.norm(est - pos)) * 3.0
                cusum = max(0.0, cusum + (rmse - 4.95) * 0.35)
                trust = "FALLBACK" if cusum > 15.0 else ("DEGRADED" if rmse > 8.0 else "TRUSTED")
                await ws.send_json({"type": "step", "t": round(t_sim, 1), "pos": pos.round(2).tolist(), "z": round(z, 2), "gz": round(gz_here, 2), "est": est.round(2).tolist(), "particles": particles[::3].round(1).tolist(), "rmse": round(rmse, 2), "trust": trust, "stage": stage, "soc": round(soc, 1), "latch": round(latch, 0), "ms": round((time.perf_counter() - t0) * 1000, 2), "wind_mps": round(gust, 1), "wind_deg": cfg["wind_deg"], "rain": cfg["rain"]})
    except WebSocketDisconnect:
        pass
