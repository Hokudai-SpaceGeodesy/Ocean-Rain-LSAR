"""Write full-resolution, pixel-centered SAR fields as geographic GeoTIFFs."""
from pathlib import Path

import numpy as np


def write_geotiffs(prefix, lat, lon, fields):
    try:
        import rasterio
        from rasterio.transform import from_origin
    except ImportError as exc:
        raise RuntimeError("GeoTIFF output requires rasterio") from exc

    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    spacing = []
    for axis in (lat, lon):
        delta = np.diff(axis)
        if (axis.ndim != 1 or axis.size < 2 or not np.isfinite(axis).all()
                or delta[0] == 0 or not np.allclose(delta, delta[0], rtol=1e-5, atol=1e-10)):
            raise ValueError("GeoTIFF requires regularly spaced latitude and longitude pixel centers")
        spacing.append(abs(delta[0]))
    dy, dx = spacing
    transform = from_origin(lon.min() - dx / 2, lat.max() + dy / 2, dx, dy)
    row_order = slice(None, None, -1) if lat[0] < lat[-1] else slice(None)
    col_order = slice(None, None, -1) if lon[0] > lon[-1] else slice(None)
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, values in fields.items():
        if values.shape != (lat.size, lon.size):
            raise ValueError(f"GeoTIFF field {name} does not match the SAR grid")
        path = prefix.with_name(f"{prefix.name}_{name}.tif")
        with rasterio.open(
            path, "w", driver="GTiff", height=lat.size, width=lon.size, count=1,
            dtype="float32", crs="EPSG:4326", transform=transform,
            nodata=np.nan, compress="deflate", predictor=3, tiled=True,
        ) as dataset:
            dataset.write(values[row_order, col_order].astype(np.float32, copy=False), 1)
            dataset.set_band_description(1, name)
        paths.append(str(path))
    return paths
