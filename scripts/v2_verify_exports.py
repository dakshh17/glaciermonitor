"""Verify Upgrade A (S1 rel_orbit CSVs) and Upgrade B (14 V2 9-band GeoTIFFs)."""

from pathlib import Path
import numpy as np
import pandas as pd
import rasterio

ROOT = Path(__file__).resolve().parent.parent
LAKES_DIR = ROOT / "results" / "lakes"
RAW_V2 = ROOT / "data" / "raw_v2"


def main() -> None:
    print("=== UPGRADE A: S1 REL-ORBIT CSVs ===")
    rel_files = sorted(LAKES_DIR.glob("*_s1_relorbit.csv"))
    if not rel_files:
        print("  (none downloaded yet)")
    for p in rel_files:
        df = pd.read_csv(p)
        orbits = sorted(int(x) for x in df["rel_orbit"].dropna().unique())
        print(f"  {p.name:32s} | rows={len(df):4d} | orbits={orbits}")

    print("\n=== UPGRADE B: V2 9-BAND GEOTIFFs ===")
    tifs = sorted(RAW_V2.glob("*.tif"))
    print(f"Found {len(tifs)} / 14 GeoTIFFs\n")
    if not tifs:
        return
    print(f"{'FILE':32s} | {'MB':>6s} | {'CRS':10s} | {'SIZE':9s} | {'BD':>2s} | {'B1 NaN%':>7s} | THERMAL_K")
    print("-" * 108)
    for p in tifs:
        mb = p.stat().st_size / (1024 * 1024)
        with rasterio.open(p) as src:
            b1 = src.read(1)
            nan1 = 100.0 * (1.0 - np.isfinite(b1).mean())
            if src.count >= 9:
                b9 = src.read(9)
                ok9 = np.isfinite(b9)
                tstr = (
                    f"[{b9[ok9].min():.1f}, {b9[ok9].max():.1f}] K  NaN={100.0*(1.0-ok9.mean()):.1f}%"
                    if ok9.any()
                    else "ALL NaN"
                )
            else:
                tstr = "N/A"
            status = "OK" if nan1 <= 10.0 else ("WARN" if nan1 <= 20.0 else "HIGH NaN")
            print(
                f"{p.name:32s} | {mb:6.1f} | {str(src.crs):10s} | "
                f"{src.width:4d}x{src.height:4d} | {src.count:2d} | {nan1:6.2f}% | {tstr} | {status}"
            )


if __name__ == "__main__":
    main()
