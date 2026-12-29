"""Sanity-check script for Phase 2 GEE export (gangotri_2025.tif)."""

from pathlib import Path
import numpy as np
import rasterio

PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "gangotri_2025.tif"
BAND_NAMES = [
    "B2 (Blue)",
    "B3 (Green)",
    "B4 (Red)",
    "B8 (NIR)",
    "B11 (SWIR1)",
    "B12 (SWIR2)",
    "elev (m)",
    "slope (deg)",
]


def main() -> None:
    if not PATH.exists():
        raise FileNotFoundError(f"Export file not found: {PATH}")

    with rasterio.open(PATH) as src:
        print("File:", PATH)
        print("CRS:", src.crs)
        print("Size (width x height):", src.width, "x", src.height)
        print("Pixel size (m):", src.res)
        print("Band count:", src.count)
        print("Bounds:", src.bounds)
        print("-" * 60)

        for i in range(1, src.count + 1):
            arr = src.read(i)
            valid = arr[np.isfinite(arr)]
            nan_pct = 100.0 * (arr.size - valid.size) / arr.size
            label = BAND_NAMES[i - 1] if i - 1 < len(BAND_NAMES) else f"Band {i}"
            if valid.size == 0:
                print(f"Band {i} [{label:12s}]: ALL NaN")
            else:
                print(
                    f"Band {i} [{label:12s}]: min={valid.min():8.2f}, "
                    f"max={valid.max():8.2f}, NaN={nan_pct:.2f}%"
                )


if __name__ == "__main__":
    main()
