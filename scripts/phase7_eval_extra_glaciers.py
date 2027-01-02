"""Evaluate the saved V1 3-model Ensemble on 3 extra unseen Himalayan basins.

Basins (zero overlap with ALL V1/V2 Train, Val, and Gangotri):
  - Dhaulagiri (West-Central Nepal)
  - Miyar / Kishtwar (Western Himalaya)
  - Dolpo / Kagmara (Mid-West Nepal)

Reports per-basin IoU, Precision, Recall, F1, Clean-Ice Recall, Debris Recall,
plus Gangotri 2025 V1 reference row for a 4-basin cross-Himalayan table.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from shapely.geometry import box
import segmentation_models_pytorch as smp
import torch

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
LABEL_DIR = ROOT / "data" / "labels" / "rgi7"
MODEL_DIR = ROOT / "results" / "models"
FIG_DIR = ROOT / "results" / "figures"

RGI_FILES = [
    LABEL_DIR / "RGI2000-v7.0-G-14_south_asia_west.shp",
    LABEL_DIR / "RGI2000-v7.0-G-15_south_asia_east.shp",
]

EXTRA_BASINS = [
    ("Dhaulagiri (Nepal)", "ext_test_dhaulagiri.tif"),
    ("Miyar / Kishtwar", "ext_test_miyar.tif"),
    ("Dolpo / Kagmara", "ext_test_dolpo.tif"),
]

WINDOW = 256
STRIDE = 256


def load_ensemble(device: torch.device):
    specs = [
        (smp.Unet, "resnet34", "best_u-net.pt"),
        (smp.DeepLabV3Plus, "resnet34", "best_deeplabv3plus.pt"),
        (smp.Segformer, "mit_b1", "best_segformer.pt"),
    ]
    models = []
    for cls, enc, fname in specs:
        m = cls(encoder_name=enc, encoder_weights=None, in_channels=8, classes=1)
        m.load_state_dict(torch.load(MODEL_DIR / fname, map_location=device))
        m.to(device).eval()
        models.append(m)
    return models


@torch.no_grad()
def predict_scene(img8: np.ndarray, mean: np.ndarray, std: np.ndarray, models, device) -> np.ndarray:
    _, h, w = img8.shape
    norm = (np.nan_to_num(img8, nan=0.0, posinf=0.0, neginf=0.0) - mean[:, None, None]) / std[:, None, None]
    pad_h = max(0, math.ceil((h - WINDOW) / STRIDE) * STRIDE + WINDOW - h)
    pad_w = max(0, math.ceil((w - WINDOW) / STRIDE) * STRIDE + WINDOW - w)
    padded = np.pad(norm, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
    _, ph, pw = padded.shape

    out = np.zeros((ph, pw), dtype=np.float32)
    for r in range(0, ph - WINDOW + 1, STRIDE):
        cols = list(range(0, pw - WINDOW + 1, STRIDE))
        batch = np.stack([padded[:, r:r + WINDOW, c:c + WINDOW] for c in cols], axis=0)
        xt = torch.from_numpy(batch).to(device)
        p_ens = sum(torch.sigmoid(m(xt)) for m in models) / len(models)
        p_np = p_ens[:, 0].cpu().numpy()
        for c, patch in zip(cols, p_np):
            out[r:r + WINDOW, c:c + WINDOW] = patch
    return out[:h, :w]


def load_rgi_mask(bounds, crs, h, w, transform) -> tuple[np.ndarray, int]:
    bbox_gdf = gpd.GeoDataFrame(geometry=[box(*bounds)], crs=crs)
    parts = []
    for shp in RGI_FILES:
        sample = gpd.read_file(shp, rows=1)
        sub = gpd.read_file(shp, bbox=tuple(bbox_gdf.to_crs(sample.crs).total_bounds))
        if len(sub) > 0:
            sub = sub.to_crs(crs)
            sub["geometry"] = sub.geometry.make_valid()
            parts.append(sub[["geometry"]])
    if not parts:
        return np.zeros((h, w), dtype=np.uint8), 0
    geoms = [g for p in parts for g in p.geometry if g is not None and not g.is_empty]
    mask = rasterize([(g, 1) for g in geoms], out_shape=(h, w), transform=transform, fill=0, dtype=np.uint8)
    return mask, len(geoms)


def main() -> None:
    stats = json.loads((MODEL_DIR / "norm_stats.json").read_text(encoding="utf-8"))
    mean = np.array(stats["mean"], dtype=np.float32)
    std = np.array(stats["std"], dtype=np.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_ensemble(device)

    rows = [
        {
            "Basin": "Gangotri 2025 (ref)",
            "CRS": "EPSG:32644",
            "NaN_pct": 3.36,
            "Glacier_polys": 345,
            "Glacier_pct": 37.79,
            "IoU": 0.7641,
            "Precision": 0.9118,
            "Recall": 0.8250,
            "F1": 0.8663,
            "Clean_Recall": 0.8574,
            "Debris_Recall": 0.6784,
        }
    ]

    fig, axes = plt.subplots(len(EXTRA_BASINS), 3, figsize=(12.5, 4.0 * len(EXTRA_BASINS)))

    for r_i, (label, fname) in enumerate(EXTRA_BASINS):
        path = RAW_DIR / fname
        if not path.exists():
            print(f"[MISSING] {path}")
            continue

        with rasterio.open(path) as src:
            img = src.read().astype(np.float32)
            bounds, crs, h, w, transform = src.bounds, src.crs, src.height, src.width, src.transform

        img8 = img[:8]
        valid = np.all(np.isfinite(img8), axis=0)
        nan_pct = 100.0 * (1.0 - valid.mean())

        gt, n_polys = load_rgi_mask(bounds, crs, h, w, transform)
        prob = predict_scene(img8, mean, std, models, device)
        pred = ((prob > 0.5) & valid).astype(np.uint8)
        gt_v = (gt == 1) & valid

        tp = int(np.logical_and(pred == 1, gt_v).sum())
        fp = int(np.logical_and(pred == 1, ~gt_v & valid).sum())
        fn = int(np.logical_and(pred == 0, gt_v).sum())
        iou = tp / (tp + fp + fn + 1e-8)
        prec = tp / (tp + fp + 1e-8)
        rec = tp / (tp + fn + 1e-8)
        f1 = 2 * prec * rec / (prec + rec + 1e-8)

        ndsi = (img8[1] - img8[4]) / (img8[1] + img8[4] + 1e-6)
        clean_gt = gt_v & (ndsi >= 0.4)
        debris_gt = gt_v & (ndsi < 0.4)
        c_rec = int(np.logical_and(clean_gt, pred == 1).sum()) / (int(clean_gt.sum()) + 1e-8)
        d_rec = int(np.logical_and(debris_gt, pred == 1).sum()) / (int(debris_gt.sum()) + 1e-8)

        row = {
            "Basin": label,
            "CRS": str(crs),
            "NaN_pct": round(nan_pct, 2),
            "Glacier_polys": n_polys,
            "Glacier_pct": round(100.0 * gt_v.sum() / max(int(valid.sum()), 1), 2),
            "IoU": round(iou, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1": round(f1, 4),
            "Clean_Recall": round(c_rec, 4),
            "Debris_Recall": round(d_rec, 4),
        }
        rows.append(row)
        print(f"DONE {label:20s} | IoU={iou:.4f} | F1={f1:.4f} | CleanRec={c_rec:.4f} | DebrisRec={d_rec:.4f} | NaN={nan_pct:.2f}%")

        # Visual panel: True Colour | RGI Ground Truth | Ensemble Prediction
        rgb = np.clip(np.transpose(np.nan_to_num(img8[[2, 1, 0]]), (1, 2, 0)) / 0.8, 0, 1)
        ax_row = axes[r_i] if len(EXTRA_BASINS) > 1 else axes
        ax_row[0].imshow(rgb)
        ax_row[0].set_title(f"{label}\nTrue Colour (L5+L7)", fontsize=10, fontweight="bold")
        ax_row[1].imshow(rgb)
        ax_row[1].contour(gt, levels=[0.5], colors=["#FF3B30"], linewidths=0.7)
        ax_row[1].set_title(f"RGI 7.0 Ground Truth\n({n_polys} polygons, {row['Glacier_pct']:.1f}% ice)", fontsize=10, fontweight="bold")
        ax_row[2].imshow(rgb)
        ax_row[2].contour(pred, levels=[0.5], colors=["#00E5FF"], linewidths=0.7)
        ax_row[2].set_title(f"V1 Ensemble Prediction\nIoU={iou:.4f} | F1={f1:.4f}", fontsize=10, fontweight="bold")
        for a in ax_row:
            a.axis("off")

    df = pd.DataFrame(rows)
    out_csv = MODEL_DIR / "cross_basin_generalization_v1.csv"
    df.to_csv(out_csv, index=False)

    plt.tight_layout()
    out_fig = FIG_DIR / "cross_basin_generalization_v1.png"
    plt.savefig(out_fig, dpi=160)
    plt.close()

    print("\n=== 4-BASIN CROSS-HIMALAYAN GENERALIZATION TABLE (V1 ENSEMBLE) ===")
    print(df.to_string(index=False))
    print(f"\nSaved CSV: {out_csv}")
    print(f"Saved Fig: {out_fig}")


if __name__ == "__main__":
    main()
