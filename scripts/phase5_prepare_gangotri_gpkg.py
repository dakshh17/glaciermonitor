"""Clip RGI 7.0 (Region 15) to the Gangotri 2025 raster bounds in EPSG:32644.

Creates:
  1. data/labels/gangotri_rgi2000_clip.gpkg          (untouched ~2000 reference copy)
  2. data/labels/gangotri_2025_hand_corrected.gpkg   (working copy for QGIS editing in Phase 5)
"""

from pathlib import Path
import geopandas as gpd
import rasterio
from shapely.geometry import box

ROOT = Path(__file__).resolve().parent.parent
RGI_PATH = ROOT / "data" / "labels" / "rgi7" / "RGI2000-v7.0-G-15_south_asia_east.shp"
RASTER_PATH = ROOT / "data" / "raw" / "gangotri_2025_S2.tif"
REF_OUT = ROOT / "data" / "labels" / "gangotri_rgi2000_clip.gpkg"
EDIT_OUT = ROOT / "data" / "labels" / "gangotri_2025_hand_corrected.gpkg"


def main() -> None:
    if not RGI_PATH.exists():
        raise FileNotFoundError(f"Missing RGI shapefile: {RGI_PATH}")
    if not RASTER_PATH.exists():
        raise FileNotFoundError(f"Missing Gangotri 2025 raster: {RASTER_PATH}")

    with rasterio.open(RASTER_PATH) as src:
        raster_crs = src.crs
        raster_bbox = box(*src.bounds)
        print("Raster CRS:", raster_crs)
        print("Raster bounds:", src.bounds)

    # Read RGI bbox in its native CRS first for speed
    bbox_gdf = gpd.GeoDataFrame(geometry=[raster_bbox], crs=raster_crs)
    rgi_sample = gpd.read_file(RGI_PATH, rows=1)
    bbox_rgi = bbox_gdf.to_crs(rgi_sample.crs).total_bounds

    rgi = gpd.read_file(RGI_PATH, bbox=tuple(bbox_rgi))
    rgi = rgi.to_crs(raster_crs)
    rgi["geometry"] = rgi.geometry.make_valid()
    rgi = gpd.clip(rgi, bbox_gdf)

    # Keep valid polygon geometries only
    rgi = rgi[rgi.geometry.notnull() & ~rgi.geometry.is_empty].copy()

    # Save untouched ~2000 reference
    rgi.to_file(REF_OUT, driver="GPKG")
    print(f"Saved reference (~2000): {REF_OUT} ({len(rgi)} glacier polygons)")

    # Save editable working copy only if it doesn't already exist (never clobber manual edits!)
    if not EDIT_OUT.exists():
        rgi.to_file(EDIT_OUT, driver="GPKG")
        print(f"Saved editable copy:     {EDIT_OUT} ({len(rgi)} glacier polygons)")
    else:
        print(f"Skipped overwrite (already exists): {EDIT_OUT}")

    # Quick summary of source dates & largest glacier
    if "src_date" in rgi.columns:
        years = rgi["src_date"].astype(str).str[:4].value_counts().sort_index()
        print("\nRGI source years in Gangotri clip:")
        print(years.to_string())

    if "area_km2" in rgi.columns:
        top = rgi.nlargest(5, "area_km2")[["rgi_id", "area_km2", "src_date"]]
        print("\nTop 5 largest glaciers in Gangotri clip:")
        print(top.to_string(index=False))


if __name__ == "__main__":
    main()
