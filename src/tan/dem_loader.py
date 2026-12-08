from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window


class DEMLoader:
    def __init__(self, dem_dir: str = "data/dem"):
        self.files = sorted(Path(dem_dir).glob("*.tif"))
        if not self.files:
            raise FileNotFoundError(f"No .tif files found in {dem_dir}")
        self.datasets = [rasterio.open(f) for f in self.files]

    def run_dq_checks(self) -> dict:
        """Basic data-quality checks: CRS, dimensions, and sample validity."""
        report = {}
        for ds in self.datasets:
            win = Window(0, 0, min(256, ds.width), min(256, ds.height))
            sample = ds.read(1, window=win)
            valid = np.isfinite(sample)
            if ds.nodata is not None:
                valid &= sample != ds.nodata
            report[Path(ds.name).name] = {
                "crs": str(ds.crs),
                "shape": (ds.width, ds.height),
                "valid_pct": round(float(valid.mean() * 100), 2),
                "min_m": round(float(sample[valid].min()), 2),
                "max_m": round(float(sample[valid].max()), 2),
            }
        return report

    def get_elevation(self, lat: float, lon: float) -> float:
        """Windowed 1x1 elevation lookup at (lat, lon)."""
        for ds in self.datasets:
            b = ds.bounds
            if b.left <= lon <= b.right and b.bottom <= lat <= b.top:
                row, col = ds.index(lon, lat)
                val = float(ds.read(1, window=Window(col, row, 1, 1))[0, 0])
                if not np.isfinite(val) or (ds.nodata is not None and val == ds.nodata):
                    raise ValueError(f"Invalid DEM value at ({lat}, {lon})")
                return val
        raise ValueError(f"Coordinates ({lat}, {lon}) outside loaded DEM tiles.")

    def close(self):
        for ds in self.datasets:
            ds.close()


class DEMWindow:
    """In-memory windowed slice of a GLO-30 tile for fast vectorized NumPy lookups."""
    def __init__(self, data: np.ndarray, transform):
        self.data = data
        self.a, self.c = transform.a, transform.c
        self.e, self.f = transform.e, transform.f
        self.h, self.w = data.shape

    def query(self, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
        cols = np.clip(np.floor((lons - self.c) / self.a).astype(int), 0, self.w - 1)
        rows = np.clip(np.floor((lats - self.f) / self.e).astype(int), 0, self.h - 1)
        return self.data[rows, cols]


def load_route_window(dem: DEMLoader, lats: np.ndarray, lons: np.ndarray, pad_deg: float = 0.05) -> DEMWindow:
    lat_min, lat_max = float(lats.min()) - pad_deg, float(lats.max()) + pad_deg
    lon_min, lon_max = float(lons.min()) - pad_deg, float(lons.max()) + pad_deg
    lat_c, lon_c = float(lats.mean()), float(lons.mean())
    for ds in dem.datasets:
        b = ds.bounds
        if b.left <= lon_c <= b.right and b.bottom <= lat_c <= b.top:
            r1, c1 = ds.index(lon_min, lat_max)
            r2, c2 = ds.index(lon_max, lat_min)
            r0, c0 = max(0, min(r1, r2)), max(0, min(c1, c2))
            h = min(ds.height - r0, abs(r2 - r1) + 1)
            w = min(ds.width - c0, abs(c2 - c1) + 1)
            win = Window(c0, r0, w, h)
            return DEMWindow(ds.read(1, window=win).astype(np.float32), ds.window_transform(win))
    raise ValueError("Route center outside loaded DEM tiles.")
