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
