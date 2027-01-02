"""V2: Rasterize RGI 7.0 & cut 11-band 256x256 Train/Val/Test tiles + zip for Kaggle.

11 bands:
  0: blue, 1: green, 2: red, 3: nir, 4: swir1, 5: swir2,
  6: elev (m), 7: slope (deg), 8: thermal_k (K),
  9: NDSI, 10: NDWI

Strict basin-level split (ZERO overlap with Val/Test):
  train (11 basins, stride 128): zanskar, karakoram_hunza, annapurna, manaslu,
                                 makalu, bhutan, chandra_lahaul, nanda_devi,
                                 api_west_nepal, khumbu_everest, zemu_sikkim
  val   ( 2 basins, stride 256): spiti_kinnaur, langtang_nepal
  test  ( 1 basin , stride 256): v2_gangotri_2025_thermal (paired with Phase 5 gpkg)
"""

from __future__ import annotations

import csv
import zipfile
from pathlib import Path
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from shapely.geometry import box

ROOT = Path(__file__).resolve().parent.parent
RAW_V2 = ROOT / "data" / "raw_v2"
LABEL_DIR = ROOT / "data" / "labels"
TILES_V2 = ROOT / "data" / "tiles_v2"
ZIP_OUT = ROOT / "data" / "glaciermonitor_tiles_v2.zip"

RGI_FILES = [
    LABEL_DIR / "rgi7" / "RGI2000-v7.0-G-14_south_asia_west.shp",
    LABEL_DIR / "rgi7" / "RGI2000-v7.0-G-15_south_asia_east.shp",
]
GANGOTRI_TEST_GPKG = LABEL_DIR / "gangotri_2025_hand_corrected.gpkg"

TILE_SIZE = 256
MAX_NAN_FRAC = 0.20
NEG_KEEP_PROB_TRAIN = 0.20
RNG = np.random.default_rng(42)

SPLIT_CONFIG = [
    # 11 TRAIN basins
    ("train", "v2_train_zanskar.tif",         "rgi", 128),
    ("train", "v2_train_karakoram_hunza.tif", "rgi", 128),
    ("train", "v2_train_annapurna.tif",       "rgi", 128),
    ("train", "v2_train_manaslu.tif",         "rgi", 128),
    ("train", "v2_train_makalu.tif",          "rgi", 128),
    ("train", "v2_train_bhutan.tif",          "rgi", 128),
    ("train", "v2_train_chandra_lahaul.tif",  "rgi", 128),
    ("train", "v2_train_nanda_devi.tif",      "rgi", 128),
    ("train", "v2_train_api_west_nepal.tif",  "rgi", 128),
    ("train", "v2_train_khumbu_everest.tif",  "rgi", 128),
    ("train", "v2_train_zemu_sikkim.tif",     "rgi", 128),
    # 2 VAL basins (same exact Val split as V1 for apples-to-apples comparison!)
    ("val",   "v2_train_spiti_kinnaur.tif",   "rgi", 256),
    ("val",   "v2_train_langtang_nepal.tif",  "rgi", 256),
    # 1 TEST basin (Gangotri 2025 with Landsat 8/9 thermal band!)
    ("test",  "v2_gangotri_2025_thermal.tif", "gangotri_2025", 256),
]


def load_polygons(bounds, crs, source: str) -> gpd.GeoDataFrame:
    bbox_gdf = gpd.GeoDataFrame(geometry=[box(*bounds)], crs=crs)
    if source == "gangotri_2025":
        g = gpd.read_file(GANGOTRI_TEST_GPKG).to_crs(crs)
        g["geometry"] = g.geometry.make_valid()
        return g[g.geometry.notnull() & ~g.geometry.is_empty].copy()

    parts = []
    for shp in RGI_FILES:
        sample = gpd.read_file(shp, rows=1)
        sub = gpd.read_file(shp, bbox=tuple(bbox_gdf.to_crs(sample.crs).total_bounds))
        if len(sub) > 0:
            sub = sub.to_crs(crs)
            sub["geometry"] = sub.geometry.make_valid()
            parts.append(sub[["geometry"]])
    if not parts:
        return gpd.GeoDataFrame(geometry=[], crs=crs)
    out = gpd.GeoDataFrame({"geometry": np.concatenate([p.geometry.values for p in parts])}, crs=crs)
    return out[out.geometry.notnull() & ~out.geometry.is_empty].copy()


def main() -> None:
    for s in ("train", "val", "test"):
        (TILES_V2 / s / "images").mkdir(parents=True, exist_ok=True)
        (TILES_V2 / s / "masks").mkdir(parents=True, exist_ok=True)

    index_path = TILES_V2 / "tiles_index_v2.csv"
    totals = {"train": [0, 0], "val": [0, 0], "test": [0, 0]}

    with open(index_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "basin", "tile_id", "row", "col", "nan_frac", "glacier_frac"])

        for split, fname, source, stride in SPLIT_CONFIG:
            path = RAW_V2 / fname
            if not path.exists():
                print(f"[SKIP] Missing {fname}")
                continue
            basin = path.stem
            with rasterio.open(path) as src:
                img9 = src.read().astype(np.float32)  # (9, H, W)
                transform, crs, h, w, bounds = src.transform, src.crs, src.height, src.width, src.bounds

            assert img9.shape[0] == 9, f"{fname}: expected 9 bands, got {img9.shape[0]}"

            # Derive NDSI & NDWI cleanly (channels 9 & 10)
            green, nir, swir1 = img9[1], img9[3], img9[4]
            ndsi = np.clip((green - swir1) / (green + swir1 + 1e-6), -1.0, 1.0)
            ndwi = np.clip((green - nir) / (green + nir + 1e-6), -1.0, 1.0)
            img11 = np.concatenate([img9, ndsi[None], ndwi[None]], axis=0).astype(np.float32)

            polys = load_polygons(bounds, crs, source)
            shapes = [(geom, 1) for geom in polys.geometry if geom is not None and not geom.is_empty]
            mask = rasterize(shapes=shapes, out_shape=(h, w), transform=transform, fill=0, dtype=np.uint8)

            saved = skipped_nan = skipped_empty = 0
            gpx = 0
            for r in range(0, h - TILE_SIZE + 1, stride):
                for c in range(0, w - TILE_SIZE + 1, stride):
                    tile_img = img11[:, r:r + TILE_SIZE, c:c + TILE_SIZE]
                    tile_msk = mask[r:r + TILE_SIZE, c:c + TILE_SIZE]

                    nan_frac = float(1.0 - (np.isfinite(tile_img[0]) & np.isfinite(tile_img[8])).mean())
                    if nan_frac > MAX_NAN_FRAC:
                        skipped_nan += 1
                        continue

                    glacier_px = int(tile_msk.sum())
                    if split == "train" and glacier_px == 0:
                        if RNG.random() > NEG_KEEP_PROB_TRAIN:
                            skipped_empty += 1
                            continue

                    # Fill minor NaNs cleanly: thermal with tile median if valid, else 273.15 K
                    tile_clean = tile_img.copy()
                    t_band = tile_clean[8]
                    t_ok = np.isfinite(t_band)
                    if t_ok.any() and not t_ok.all():
                        t_band[~t_ok] = float(np.median(t_band[t_ok]))
                    tile_clean = np.nan_to_num(tile_clean, nan=0.0, posinf=0.0, neginf=0.0)

                    tid = f"{basin}_r{r:04d}_c{c:04d}"
                    np.save(TILES_V2 / split / "images" / f"{tid}.npy", tile_clean)
                    np.save(TILES_V2 / split / "masks" / f"{tid}.npy", tile_msk)
                    writer.writerow([split, basin, tid, r, c, f"{nan_frac:.4f}", f"{glacier_px/(TILE_SIZE*TILE_SIZE):.4f}"])
                    saved += 1
                    gpx += glacier_px

            totals[split][0] += saved
            totals[split][1] += gpx
            print(f"[{split:5s}] {basin:26s} | saved={saved:3d} | skip_nan={skipped_nan:3d} | skip_empty={skipped_empty:3d} | polys={len(shapes):4d}")

    print("\n=== V2 TILES SUMMARY (11 BANDS) ===")
    for s in ("train", "val", "test"):
        nt, gpx = totals[s]
        pct = 100.0 * gpx / (nt * TILE_SIZE * TILE_SIZE) if nt else 0.0
        print(f"  {s:5s}: {nt:4d} tiles | glacier pixels = {pct:5.2f}%")

    print(f"\nZipping to {ZIP_OUT} (fast deflate level 1)...")
    with zipfile.ZipFile(ZIP_OUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for s in ("train", "val", "test"):
            for p in sorted((TILES_V2 / s).rglob("*.npy")):
                z.write(p, p.relative_to(TILES_V2))
        z.write(index_path, index_path.relative_to(TILES_V2))
    print(f"Created {ZIP_OUT} ({ZIP_OUT.stat().st_size / (1024*1024):.1f} MB)")


if __name__ == "__main__":
    main()
