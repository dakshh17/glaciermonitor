"""Phase 6: Rasterize RGI 7.0 outlines & cut 256x256 Train/Val/Test tiles.

Strict basin-level split (ZERO random shuffling between neighboring tiles):
  train : train_chandra_lahaul, train_nanda_devi, train_api_west_nepal,
          train_khumbu_everest, train_zemu_sikkim
  val   : train_spiti_kinnaur, train_langtang_nepal
  test  : gangotri_2025_S2 (paired with hand-corrected 2025 GeoPackage)

Outputs:
  data/tiles/{train,val,test}/images/<tile_id>.npy  -> float32 (8, 256, 256)
  data/tiles/{train,val,test}/masks/<tile_id>.npy   -> uint8   (256, 256) in {0, 1}
  data/tiles/tiles_index.csv                        -> metadata for every saved tile
  data/tiles/qgis_check/                            -> sample GeoTIFF pairs for visual QA
"""

from __future__ import annotations

import csv
from pathlib import Path
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from shapely.geometry import box

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
LABEL_DIR = ROOT / "data" / "labels"
TILES_DIR = ROOT / "data" / "tiles"
QA_DIR = TILES_DIR / "qgis_check"

RGI_FILES = [
    LABEL_DIR / "rgi7" / "RGI2000-v7.0-G-14_south_asia_west.shp",
    LABEL_DIR / "rgi7" / "RGI2000-v7.0-G-15_south_asia_east.shp",
]
GANGOTRI_TEST_GPKG = LABEL_DIR / "gangotri_2025_hand_corrected.gpkg"

TILE_SIZE = 256
MAX_NAN_FRAC = 0.20          # drop tiles with >20% missing/cloudy pixels
NEG_KEEP_PROB_TRAIN = 0.20   # keep 20% of pure-rock tiles as hard negatives in train

SPLIT_CONFIG = [
    # (split, filename, label_source, stride)
    ("train", "train_chandra_lahaul.tif", "rgi", 128),
    ("train", "train_nanda_devi.tif",     "rgi", 128),
    ("train", "train_api_west_nepal.tif", "rgi", 128),
    ("train", "train_khumbu_everest.tif", "rgi", 128),
    ("train", "train_zemu_sikkim.tif",    "rgi", 128),
    ("val",   "train_spiti_kinnaur.tif",  "rgi", 256),
    ("val",   "train_langtang_nepal.tif", "rgi", 256),
    ("test",  "gangotri_2025_S2.tif",     "gangotri_2025", 256),
]

RNG = np.random.default_rng(42)


def ensure_dirs() -> None:
    for split in ("train", "val", "test"):
        (TILES_DIR / split / "images").mkdir(parents=True, exist_ok=True)
        (TILES_DIR / split / "masks").mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)


def load_polygons_for_raster(raster_bounds, raster_crs, label_source: str) -> gpd.GeoDataFrame:
    bbox_gdf = gpd.GeoDataFrame(geometry=[box(*raster_bounds)], crs=raster_crs)

    if label_source == "gangotri_2025":
        gdf = gpd.read_file(GANGOTRI_TEST_GPKG).to_crs(raster_crs)
        gdf["geometry"] = gdf.geometry.make_valid()
        return gdf[gdf.geometry.notnull() & ~gdf.geometry.is_empty].copy()

    parts = []
    for shp in RGI_FILES:
        sample = gpd.read_file(shp, rows=1)
        bbox_rgi = bbox_gdf.to_crs(sample.crs).total_bounds
        sub = gpd.read_file(shp, bbox=tuple(bbox_rgi))
        if len(sub) > 0:
            sub = sub.to_crs(raster_crs)
            sub["geometry"] = sub.geometry.make_valid()
            parts.append(sub[["geometry"]])

    if not parts:
        return gpd.GeoDataFrame(geometry=[], crs=raster_crs)

    combined = gpd.GeoDataFrame(
        {"geometry": np.concatenate([p.geometry.values for p in parts])},
        crs=raster_crs,
    )
    return combined[combined.geometry.notnull() & ~combined.geometry.is_empty].copy()


def save_qa_geotiff(img_tile: np.ndarray, mask_tile: np.ndarray, src_meta: dict, row: int, col: int, tile_id: str) -> None:
    t = src_meta["transform"]
    x0, y0 = t * (col, row)
    tile_transform = from_origin(x0, y0, abs(t.a), abs(t.e))

    img_out = QA_DIR / f"{tile_id}_img.tif"
    mask_out = QA_DIR / f"{tile_id}_mask.tif"

    img_profile = {
        "driver": "GTiff",
        "height": TILE_SIZE,
        "width": TILE_SIZE,
        "count": img_tile.shape[0],
        "dtype": "float32",
        "crs": src_meta["crs"],
        "transform": tile_transform,
    }
    with rasterio.open(img_out, "w", **img_profile) as dst:
        dst.write(img_tile)

    mask_profile = dict(img_profile, count=1, dtype="uint8")
    with rasterio.open(mask_out, "w", **mask_profile) as dst:
        dst.write(mask_tile, 1)


def process_basin(split: str, filename: str, label_source: str, stride: int, writer: csv.writer) -> tuple[int, int, int, int]:
    path = RAW_DIR / filename
    if not path.exists():
        print(f"[SKIP] Missing file: {path}")
        return 0, 0, 0, 0

    basin = path.stem
    with rasterio.open(path) as src:
        img = src.read().astype(np.float32)  # (8, H, W)
        src_meta = {
            "crs": src.crs,
            "transform": src.transform,
            "bounds": src.bounds,
            "height": src.height,
            "width": src.width,
        }

    # Check alignment & band count
    assert img.shape[0] == 8, f"{filename}: expected 8 bands, got {img.shape[0]}"

    polys = load_polygons_for_raster(src_meta["bounds"], src_meta["crs"], label_source)
    shapes = [(geom, 1) for geom in polys.geometry if geom is not None and not geom.is_empty]

    mask = rasterize(
        shapes=shapes,
        out_shape=(src_meta["height"], src_meta["width"]),
        transform=src_meta["transform"],
        fill=0,
        dtype=np.uint8,
    )

    saved = skipped_nan = skipped_empty = qa_saved = 0
    total_glacier_px = 0

    for row in range(0, src_meta["height"] - TILE_SIZE + 1, stride):
        for col in range(0, src_meta["width"] - TILE_SIZE + 1, stride):
            tile_img = img[:, row:row + TILE_SIZE, col:col + TILE_SIZE]
            tile_mask = mask[row:row + TILE_SIZE, col:col + TILE_SIZE]

            nan_frac = float(1.0 - np.isfinite(tile_img[0]).mean())
            if nan_frac > MAX_NAN_FRAC:
                skipped_nan += 1
                continue

            glacier_px = int(tile_mask.sum())
            glacier_frac = glacier_px / float(TILE_SIZE * TILE_SIZE)

            if split == "train" and glacier_px == 0:
                if RNG.random() > NEG_KEEP_PROB_TRAIN:
                    skipped_empty += 1
                    continue

            # Replace any minor leftover NaNs with 0.0 cleanly for PyTorch
            tile_img_clean = np.nan_to_num(tile_img, nan=0.0, posinf=0.0, neginf=0.0)
            tile_id = f"{basin}_r{row:04d}_c{col:04d}"

            np.save(TILES_DIR / split / "images" / f"{tile_id}.npy", tile_img_clean)
            np.save(TILES_DIR / split / "masks" / f"{tile_id}.npy", tile_mask)

            writer.writerow([
                split, basin, tile_id, row, col,
                f"{nan_frac:.4f}", f"{glacier_frac:.4f}",
                str(src_meta["crs"]),
            ])

            # Save 1 glacier-bearing GeoTIFF pair per split/basin (first ~20%+ glacier tile) for QGIS QA
            if qa_saved < 1 and glacier_frac >= 0.15:
                save_qa_geotiff(tile_img_clean, tile_mask, src_meta, row, col, tile_id)
                qa_saved += 1

            saved += 1
            total_glacier_px += glacier_px

    print(
        f"[{split:5s}] {basin:22s} | saved={saved:3d} | "
        f"skipped_nan={skipped_nan:3d} | skipped_empty={skipped_empty:3d} | "
        f"glacier_polys={len(shapes):4d}"
    )
    return saved, skipped_nan, skipped_empty, total_glacier_px


def main() -> None:
    ensure_dirs()
    index_path = TILES_DIR / "tiles_index.csv"
    totals = {"train": [0, 0], "val": [0, 0], "test": [0, 0]}

    with open(index_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "basin", "tile_id", "row", "col", "nan_frac", "glacier_frac", "crs"])

        for split, filename, label_source, stride in SPLIT_CONFIG:
            saved, _, _, gpx = process_basin(split, filename, label_source, stride, writer)
            totals[split][0] += saved
            totals[split][1] += gpx

    print("\n=== PHASE 6 SUMMARY ===")
    for split in ("train", "val", "test"):
        n_tiles, gpx = totals[split]
        pct = 100.0 * gpx / (n_tiles * TILE_SIZE * TILE_SIZE) if n_tiles else 0.0
        print(f"  {split:5s}: {n_tiles:4d} tiles | glacier pixels = {pct:5.2f}%")
    print(f"\nMetadata saved to: {index_path}")
    print(f"QGIS QA GeoTIFFs : {QA_DIR}")


if __name__ == "__main__":
    main()
