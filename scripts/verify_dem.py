from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window

dem_files = sorted(Path("data/dem").glob("*.tif"))
if not dem_files:
    raise FileNotFoundError("No .tif files found in data/dem")

for path in dem_files:
    with rasterio.open(path) as src:
        window = Window(0, 0, min(256, src.width), min(256, src.height))
        elev = src.read(1, window=window)
        valid = np.isfinite(elev)
        if src.nodata is not None:
            valid &= elev != src.nodata
        vals = elev[valid]

        print(f"\n{path.name}")
        print(f"  CRS: {src.crs} | Shape: {src.width}x{src.height} | Res: {src.res}")
        print(f"  Window {elev.shape} -> min: {vals.min():.1f} m, max: {vals.max():.1f} m, mean: {vals.mean():.1f} m")
