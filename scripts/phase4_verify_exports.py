"""Verify all Phase 4 GeoTIFF exports (Gangotri optical, Sentinel-1, and training basins)."""

from pathlib import Path
import numpy as np
import rasterio

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

OPTICAL_BANDS = ["blue", "green", "red", "nir", "swir1", "swir2", "elev", "slope"]
S1_BANDS = ["VV", "VH"]


def summarize_file(path: Path) -> None:
    mb = path.stat().st_size / (1024 * 1024)
    with rasterio.open(path) as src:
        b1 = src.read(1)
        valid = np.isfinite(b1)
        nan_pct = 100.0 * (1.0 - valid.mean())
        rng = f"[{b1[valid].min():6.2f}, {b1[valid].max():6.2f}]" if valid.any() else "ALL NaN"
        status = "OK" if nan_pct <= 7.0 else ("WARN" if nan_pct <= 20.0 else "HIGH NaN")
        print(
            f"{path.name:30s} | {mb:6.2f} MB | {str(src.crs):10s} | "
            f"{src.width:4d}x{src.height:4d} | {src.count}b | "
            f"NaN={nan_pct:5.2f}% | B1={rng} | {status}"
        )


def main() -> None:
    files = sorted(RAW_DIR.glob("*.tif"))
    print(f"Found {len(files)} GeoTIFF files in {RAW_DIR}\n")
    print(
        f"{'FILE':30s} | {'SIZE':>9s} | {'CRS':10s} | {'SIZE (px)':9s} | "
        f"{'BD':2s} | {'B1 NaN%':10s} | {'B1 RANGE':19s} | STATUS"
    )
    print("-" * 116)
    for path in files:
        summarize_file(path)


if __name__ == "__main__":
    main()
