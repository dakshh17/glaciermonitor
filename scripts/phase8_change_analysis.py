"""Phase 8: Multi-Year Gangotri Glacier Change & Snout Retreat Analysis (2000-2025).

Runs the winning Phase 7 Ensemble (U-Net + DeepLabV3+ + SegFormer) locally on all
5 harmonized Gangotri epochs (2000, 2010, 2015, 2020, 2025) over their COMMON
valid footprint (so edge/cloud NaNs never masquerade as glacier melt!).

Outputs:
  results/glaciers/gangotri_area_change.csv
  results/glaciers/gangotri_<year>.geojson          (EPSG:4326, simplified for dashboard)
  results/glaciers/gangotri_snout_positions.geojson (EPSG:4326 snout points per year)
  results/glaciers/gangotri_<year>_mask.tif         (local QA raster, ignored by Git)
  results/figures/gangotri_change_2000_2025.png
  results/figures/gangotri_snout_zoom_2000_2025.png
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize, shapes
from shapely.geometry import Point, shape
from shapely.ops import unary_union
import segmentation_models_pytorch as smp
import torch

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
MODEL_DIR = ROOT / "results" / "models"
OUT_GLACIERS = ROOT / "results" / "glaciers"
OUT_FIGURES = ROOT / "results" / "figures"
RGI_REF = ROOT / "data" / "labels" / "gangotri_rgi2000_clip.gpkg"

EPOCHS = [
    (2000, "gangotri_2000_clean.tif"),
    (2010, "gangotri_2010_L5.tif"),
    (2015, "gangotri_2015_L8.tif"),
    (2020, "gangotri_2020_S2.tif"),
    (2025, "gangotri_2025_S2.tif"),
]

WINDOW = 256
STRIDE = 128
MIN_PATCH_PIXELS = 55   # ~0.05 km2 at 30m x 30m
PIXEL_M = 30.0
PIXEL_KM2 = (PIXEL_M * PIXEL_M) / 1e6
GANGOTRI_RGI_ID = "RGI2000-v7.0-G-15-00467"


def load_ensemble(device: torch.device) -> list[torch.nn.Module]:
    specs = [
        (smp.Unet, "resnet34", "best_u-net.pt"),
        (smp.DeepLabV3Plus, "resnet34", "best_deeplabv3plus.pt"),
        (smp.Segformer, "mit_b1", "best_segformer.pt"),
    ]
    models = []
    for cls, encoder, fname in specs:
        ckpt = MODEL_DIR / fname
        if not ckpt.exists():
            raise FileNotFoundError(f"Missing model weights: {ckpt}")
        m = cls(encoder_name=encoder, encoder_weights=None, in_channels=8, classes=1)
        m.load_state_dict(torch.load(ckpt, map_location=device))
        m.to(device).eval()
        models.append(m)
    print(f"Loaded {len(models)}-model Ensemble on {device}")
    return models


@torch.no_grad()
def predict_scene(
    img: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    models: list[torch.nn.Module],
    device: torch.device,
) -> np.ndarray:
    """Sliding-window ensemble probability map with smooth overlap averaging."""
    _, h, w = img.shape
    norm = (np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0) - mean[:, None, None]) / std[:, None, None]

    # Pad right/bottom so the entire scene is covered cleanly
    pad_h = max(0, math.ceil((h - WINDOW) / STRIDE) * STRIDE + WINDOW - h)
    pad_w = max(0, math.ceil((w - WINDOW) / STRIDE) * STRIDE + WINDOW - w)
    padded = np.pad(norm, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
    _, ph, pw = padded.shape

    prob_sum = np.zeros((ph, pw), dtype=np.float32)
    weight = np.zeros((ph, pw), dtype=np.float32)

    for r in range(0, ph - WINDOW + 1, STRIDE):
        batch = []
        cols = list(range(0, pw - WINDOW + 1, STRIDE))
        for c in cols:
            batch.append(padded[:, r:r + WINDOW, c:c + WINDOW])
        xt = torch.from_numpy(np.stack(batch, axis=0)).to(device)
        p_ens = sum(torch.sigmoid(m(xt)) for m in models) / len(models)
        p_np = p_ens[:, 0].cpu().numpy()
        for c, patch in zip(cols, p_np):
            prob_sum[r:r + WINDOW, c:c + WINDOW] += patch
            weight[r:r + WINDOW, c:c + WINDOW] += 1.0

    prob = (prob_sum / np.maximum(weight, 1e-6))[:h, :w]
    return prob


def clean_mask(binary: np.ndarray, min_pixels: int = MIN_PATCH_PIXELS) -> np.ndarray:
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    out = np.zeros_like(binary, dtype=np.uint8)
    for lbl in range(1, n_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_pixels:
            out[labels == lbl] = 1
    return out


def compute_perimeter_m(mask: np.ndarray) -> float:
    """Count exposed 4-connected boundary pixel edges * 30 m."""
    m = mask.astype(np.uint8)
    edges = 0
    edges += np.sum(m[:-1, :] != m[1:, :])
    edges += np.sum(m[:, :-1] != m[:, 1:])
    edges += int(m[0, :].sum() + m[-1, :].sum() + m[:, 0].sum() + m[:, -1].sum())
    return float(edges * PIXEL_M)


def mask_to_gdf(mask: np.ndarray, transform, crs) -> gpd.GeoDataFrame:
    geoms = []
    for geom, val in shapes(mask.astype(np.uint8), mask=(mask == 1), transform=transform):
        if val == 1:
            g = shape(geom).buffer(0)
            if not g.is_empty:
                geoms.append(g)
    if not geoms:
        return gpd.GeoDataFrame(geometry=[], crs=crs)
    return gpd.GeoDataFrame(geometry=geoms, crs=crs)


def main() -> None:
    OUT_GLACIERS.mkdir(parents=True, exist_ok=True)
    OUT_FIGURES.mkdir(parents=True, exist_ok=True)

    stats = json.loads((MODEL_DIR / "norm_stats.json").read_text(encoding="utf-8"))
    mean = np.array(stats["mean"], dtype=np.float32)
    std = np.array(stats["std"], dtype=np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_ensemble(device)

    # First pass: load metadata & compute COMMON valid footprint across ALL 5 epochs
    images = {}
    ref_meta = None
    common_valid = None

    for year, fname in EPOCHS:
        path = RAW_DIR / fname
        with rasterio.open(path) as src:
            arr = src.read().astype(np.float32)
            if ref_meta is None:
                ref_meta = {
                    "crs": src.crs,
                    "transform": src.transform,
                    "height": src.height,
                    "width": src.width,
                    "bounds": src.bounds,
                }
            valid = np.all(np.isfinite(arr[:6]), axis=0)
            common_valid = valid if common_valid is None else (common_valid & valid)
            images[year] = arr

    common_pct = 100.0 * common_valid.mean()
    print(f"Common valid footprint across all 5 epochs: {common_pct:.2f}% ({common_valid.sum()} px)")

    # Build Gangotri Glacier (00467) corridor mask for consistent snout tracking
    rgi = gpd.read_file(RGI_REF).to_crs(ref_meta["crs"])
    gangotri_poly = rgi[rgi["rgi_id"] == GANGOTRI_RGI_ID]
    # Use a 600 m buffer around the lower tongue (max y) to track terminus cleanly
    gang_geom = unary_union(gangotri_poly.geometry).buffer(600)
    gang_corridor = rasterize(
        [(gang_geom, 1)],
        out_shape=(ref_meta["height"], ref_meta["width"]),
        transform=ref_meta["transform"],
        fill=0,
        dtype=np.uint8,
    )

    rows = []
    snout_rows = []
    masks_by_year: dict[int, np.ndarray] = {}
    area_2000 = None
    snout_2000_xy = None

    for year, _ in EPOCHS:
        print(f"Running Ensemble inference for {year}...")
        prob = predict_scene(images[year], mean, std, models, device)
        raw_bin = (prob > 0.5) & common_valid
        mask = clean_mask(raw_bin)
        masks_by_year[year] = mask

        area_px = int(mask.sum())
        area_km2 = area_px * PIXEL_KM2
        perim_m = compute_perimeter_m(mask)
        # Conservative ±1 pixel (30 m) perimeter buffer uncertainty
        unc_km2 = (perim_m * PIXEL_M) / 1e6

        if area_2000 is None:
            area_2000 = area_km2

        delta_km2 = area_km2 - area_2000
        delta_pct = 100.0 * delta_km2 / area_2000 if area_2000 else 0.0
        dt = year - 2000
        rate_km2_yr = (delta_km2 / dt) if dt > 0 else 0.0

        # Track Gangotri main terminus: northernmost (smallest row = largest Northing)
        # inside the largest connected component overlapping Gangotri corridor
        tongue = (mask == 1) & (gang_corridor == 1)
        # Keep only pixels belonging to the largest connected component in corridor
        n_l, lbls, st, _ = cv2.connectedComponentsWithStats(tongue.astype(np.uint8), connectivity=8)
        if n_l > 1:
            main_lbl = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            rs, cs = np.where(lbls == main_lbl)
            min_r = rs.min()
            # Take median col of pixels within 2 rows of terminus tip for robustness
            tip_cs = cs[rs <= min_r + 1]
            tip_c = float(np.median(tip_cs))
            tip_r = float(min_r)
            sx, sy = ref_meta["transform"] * (tip_c + 0.5, tip_r + 0.5)
        else:
            sx, sy = np.nan, np.nan

        if snout_2000_xy is None and np.isfinite(sx):
            snout_2000_xy = (sx, sy)

        retreat_m = (
            math.hypot(sx - snout_2000_xy[0], sy - snout_2000_xy[1])
            if (snout_2000_xy is not None and np.isfinite(sx) and year > 2000)
            else 0.0
        )
        # Sign: positive = retreated south (up-valley, lower Northing)
        if snout_2000_xy is not None and np.isfinite(sy) and sy > snout_2000_xy[1]:
            retreat_m = -retreat_m
        retreat_rate = (retreat_m / dt) if dt > 0 else 0.0

        rows.append({
            "year": year,
            "area_km2": round(area_km2, 2),
            "uncertainty_km2_1px": round(unc_km2, 2),
            "change_vs_2000_km2": round(delta_km2, 2),
            "change_vs_2000_pct": round(delta_pct, 2),
            "loss_rate_km2_per_yr": round(rate_km2_yr, 3),
            "snout_easting_m": round(sx, 1) if np.isfinite(sx) else None,
            "snout_northing_m": round(sy, 1) if np.isfinite(sy) else None,
            "snout_retreat_vs_2000_m": round(retreat_m, 1),
            "snout_retreat_rate_m_yr": round(retreat_rate, 1),
            "common_valid_pct": round(common_pct, 2),
        })
        if np.isfinite(sx):
            snout_rows.append({
                "year": year,
                "retreat_vs_2000_m": round(retreat_m, 1),
                "geometry": Point(sx, sy),
            })

        # Save local QA mask GeoTIFF (ignored by GitHub)
        mask_tif = OUT_GLACIERS / f"gangotri_{year}_mask.tif"
        with rasterio.open(
            mask_tif,
            "w",
            driver="GTiff",
            height=ref_meta["height"],
            width=ref_meta["width"],
            count=1,
            dtype="uint8",
            crs=ref_meta["crs"],
            transform=ref_meta["transform"],
        ) as dst:
            dst.write(mask, 1)

        # Save lightweight simplified WGS84 GeoJSON for Streamlit dashboard
        gdf = mask_to_gdf(mask, ref_meta["transform"], ref_meta["crs"])
        gdf["geometry"] = gdf.geometry.simplify(30.0, preserve_topology=True)
        gdf["year"] = year
        gdf_wgs = gdf.to_crs("EPSG:4326")
        gj_path = OUT_GLACIERS / f"gangotri_{year}.geojson"
        gdf_wgs.to_file(gj_path, driver="GeoJSON")
        print(
            f"  [{year}] area={area_km2:.2f} ± {unc_km2:.2f} km² | "
            f"Δ={delta_km2:+.2f} km² ({delta_pct:+.2f}%) | "
            f"snout retreat={retreat_m:+.0f} m ({retreat_rate:+.1f} m/yr) | "
            f"GeoJSON={gj_path.stat().st_size/1024:.0f} KB"
        )

    df = pd.DataFrame(rows)
    csv_path = OUT_GLACIERS / "gangotri_area_change.csv"
    df.to_csv(csv_path, index=False)

    snout_gdf = gpd.GeoDataFrame(snout_rows, crs=ref_meta["crs"]).to_crs("EPSG:4326")
    snout_gdf.to_file(OUT_GLACIERS / "gangotri_snout_positions.geojson", driver="GeoJSON")

    # --- Figure 1: Area over time + 2000 vs 2025 overlay ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    axes[0].errorbar(
        df["year"], df["area_km2"], yerr=df["uncertainty_km2_1px"],
        marker="o", linewidth=2.2, capsize=5, color="#1f77b4",
    )
    axes[0].set_title("Gangotri Basin Glacier Area (2000–2025)\n(Common Valid Footprint, ±1 px Uncertainty)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Year")
    axes[0].set_ylabel("Glacier Area (km²)")
    axes[0].grid(True, alpha=0.3)
    for _, r in df.iterrows():
        axes[0].annotate(f"{r['area_km2']:.1f}", (r["year"], r["area_km2"]),
                         textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9)

    rgb25 = np.clip(np.transpose(images[2025][[2, 1, 0]], (1, 2, 0)) / 0.8, 0, 1)
    axes[1].imshow(rgb25)
    axes[1].contour(masks_by_year[2000], levels=[0.5], colors=["#ff3b30"], linewidths=0.8)
    axes[1].contour(masks_by_year[2025], levels=[0.5], colors=["#00e5ff"], linewidths=0.8)
    axes[1].set_title("2000 (Red) vs 2025 (Cyan) Ensemble Outlines\nover Sentinel-2 2025", fontsize=11, fontweight="bold")
    axes[1].axis("off")

    plt.tight_layout()
    fig1 = OUT_FIGURES / "gangotri_change_2000_2025.png"
    plt.savefig(fig1, dpi=180)
    plt.close()

    # --- Figure 2: Zoomed Gaumukh Snout Progression (2000-2025) ---
    s2000 = rows[0]
    if s2000["snout_easting_m"] is not None:
        inv_t = ~ref_meta["transform"]
        tc, tr = inv_t * (s2000["snout_easting_m"], s2000["snout_northing_m"])
        tc, tr = int(tc), int(tr)
        half = 60  # 120x120 px = 3.6 km x 3.6 km zoom
        r0, r1 = max(0, tr - 30), min(ref_meta["height"], tr + 90)
        c0, c1 = max(0, tc - half), min(ref_meta["width"], tc + half)

        fig, ax = plt.subplots(figsize=(7, 7))
        # False colour (SWIR1, NIR, Red) makes debris vs riverbed clear
        fc = np.clip(np.transpose(images[2025][[4, 3, 2], r0:r1, c0:c1], (1, 2, 0)) / 0.6, 0, 1)
        ax.imshow(fc)
        palette = {2000: "#ff3b30", 2010: "#ff9500", 2015: "#ffd60a", 2020: "#34c759", 2025: "#00e5ff"}
        for yr, col in palette.items():
            ax.contour(masks_by_year[yr][r0:r1, c0:c1], levels=[0.5], colors=[col], linewidths=1.4)
            ax.plot([], [], color=col, linewidth=2, label=str(yr))
        ax.legend(title="Year", loc="upper right")
        ax.set_title("Gaumukh Snout Zoom (SWIR1-NIR-Red 2025)\nEnsemble Outlines 2000–2025 (Verify in QGIS!)", fontsize=11, fontweight="bold")
        ax.axis("off")
        plt.tight_layout()
        fig2 = OUT_FIGURES / "gangotri_snout_zoom_2000_2025.png"
        plt.savefig(fig2, dpi=180)
        plt.close()

    print("\n=== PHASE 8 AREA & SNOUT RETREAT TABLE ===")
    print(df.to_string(index=False))
    print(f"\nSaved CSV     : {csv_path}")
    print(f"Saved Figures : {fig1}")
    print(f"                {OUT_FIGURES / 'gangotri_snout_zoom_2000_2025.png'}")


if __name__ == "__main__":
    main()
