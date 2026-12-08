from pathlib import Path
import numpy as np
import torch
from tan.dem_loader import DEMLoader, load_route_window
from tan.models.encoder import TerrainPatchEncoder, info_nce_loss

Path("outputs").mkdir(exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)
rng = np.random.default_rng(42)

# Train split strictly below lat 21.10 (no cal/test leakage)
dem = DEMLoader()
lats = np.linspace(21.02, 21.09, 20)
lons = np.linspace(79.02, 79.12, 20)
win = load_route_window(dem, lats, lons)
grid = win.data.astype(np.float32)
dem.close()

H, W = grid.shape
P = 15
half = P // 2


def sample_batch(batch_size: int = 128):
    r = rng.integers(half + 1, H - half - 1, size=batch_size)
    c = rng.integers(half + 1, W - half - 1, size=batch_size)
    v1, v2 = [], []
    for ri, ci in zip(r, c):
        patch = grid[ri - half : ri + half + 1, ci - half : ci + half + 1]
        patch = patch - patch.mean()
        dr, dc = rng.integers(-1, 2), rng.integers(-1, 2)
        pos = grid[ri + dr - half : ri + dr + half + 1, ci + dc - half : ci + dc + half + 1]
        pos = (pos - pos.mean()) + rng.normal(0.0, 2.0, size=pos.shape).astype(np.float32)
        v1.append(patch[None, :, :])
        v2.append(pos[None, :, :])
    return torch.from_numpy(np.stack(v1)).to(device), torch.from_numpy(np.stack(v2)).to(device)


model = TerrainPatchEncoder(emb_dim=32).to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

print(f"Training TerrainPatchEncoder on {device} (grid shape: {grid.shape})")
for epoch in range(1, 51):
    x1, x2 = sample_batch(128)
    loss = info_nce_loss(model(x1), model(x2))
    opt.zero_grad()
    loss.backward()
    opt.step()
    if epoch % 10 == 0 or epoch == 1:
        print(f"Epoch {epoch:02d}/50 | InfoNCE Loss: {loss.item():.4f}")

torch.save(model.state_dict(), "outputs/terrain_encoder.pt")
print("Saved checkpoint -> outputs/terrain_encoder.pt")
