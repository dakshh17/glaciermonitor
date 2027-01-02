"""Zero-retraining evaluation boost on saved Phase 7 models.

Tests each legitimate improvement one at a time, tuning weights and threshold
STRICTLY on Val (Spiti-Kinnaur + Langtang) and reporting final scores once on
unseen Test (Gangotri 2025):
  1. Equal-weight Ensemble, t=0.50 (baseline reproduction)
  2. + 4-view / 8-view TTA (flips + 90-degree rotations)
  3. + Val-tuned ensemble weights (U-Net, DeepLabV3+, SegFormer)
  4. + Val-tuned probability threshold
  5. + Morphological speck removal & small-hole filling

Also reports clean-ice vs debris-covered IoU (using NDSI < 0.4 inside GT mask
as debris/low-snow proxy) for transparent error analysis.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch

ROOT = Path(__file__).resolve().parent.parent
TILES_DIR = ROOT / "data" / "tiles"
MODEL_DIR = ROOT / "results" / "models"


def load_split(split: str):
    imgs = sorted((TILES_DIR / split / "images").glob("*.npy"))
    return [(p, TILES_DIR / split / "masks" / p.name) for p in imgs]


def load_models(device: torch.device) -> dict[str, torch.nn.Module]:
    specs = {
        "U-Net": (smp.Unet, "resnet34", "best_u-net.pt"),
        "DeepLabV3+": (smp.DeepLabV3Plus, "resnet34", "best_deeplabv3plus.pt"),
        "SegFormer": (smp.Segformer, "mit_b1", "best_segformer.pt"),
    }
    models = {}
    for name, (cls, enc, fname) in specs.items():
        m = cls(encoder_name=enc, encoder_weights=None, in_channels=8, classes=1)
        m.load_state_dict(torch.load(MODEL_DIR / fname, map_location=device))
        m.to(device).eval()
        models[name] = m
    return models


@torch.no_grad()
def predict_tile_d4(model: torch.nn.Module, x: torch.Tensor, use_tta: bool) -> np.ndarray:
    """Predict probability map (256, 256) with optional 8-view dihedral TTA."""
    if not use_tta:
        return torch.sigmoid(model(x))[0, 0].cpu().numpy()

    acc = np.zeros((x.shape[2], x.shape[3]), dtype=np.float32)
    count = 0
    for k in (0, 1, 2, 3):
        xr = torch.rot90(x, k, dims=(2, 3))
        pr = torch.sigmoid(model(xr))[0, 0]
        acc += torch.rot90(pr, -k, dims=(0, 1)).cpu().numpy()
        count += 1

        xf = torch.flip(xr, dims=(3,))
        pf = torch.sigmoid(model(xf))[0, 0]
        pf = torch.flip(pf, dims=(1,))
        acc += torch.rot90(pf, -k, dims=(0, 1)).cpu().numpy()
        count += 1

    return acc / count


def compute_metrics(preds: list[np.ndarray], trues: list[np.ndarray]) -> dict[str, float]:
    tp = fp = fn = 0
    for p, t in zip(preds, trues):
        tp += int(np.logical_and(p == 1, t == 1).sum())
        fp += int(np.logical_and(p == 1, t == 0).sum())
        fn += int(np.logical_and(p == 0, t == 1).sum())
    iou = tp / (tp + fp + fn + 1e-8)
    prec = tp / (tp + fp + 1e-8)
    rec = tp / (tp + fn + 1e-8)
    f1 = 2 * prec * rec / (prec + rec + 1e-8)
    return {
        "IoU": round(float(iou), 4),
        "Precision": round(float(prec), 4),
        "Recall": round(float(rec), 4),
        "F1": round(float(f1), 4),
    }


def postprocess(binary: np.ndarray, min_speck: int = 25, max_hole: int = 25) -> np.ndarray:
    """Remove tiny isolated foreground specks and fill tiny internal holes."""
    out = np.zeros_like(binary, dtype=np.uint8)
    n, lbls, st, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_speck:
            out[lbls == i] = 1

    inv = 1 - out
    n_h, lbls_h, st_h, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    h, w = out.shape
    for i in range(1, n_h):
        x, y, bw, bh, area = st_h[i]
        touches_border = (x == 0) or (y == 0) or (x + bw == w) or (y + bh == h)
        if not touches_border and area <= max_hole:
            out[lbls_h == i] = 1
    return out


def cache_probs(models, pairs, mean, std, device, use_tta: bool):
    cache = {name: [] for name in models}
    trues = []
    raw_imgs = []
    for ip, mp in pairs:
        raw = np.load(ip)
        raw_imgs.append(raw)
        trues.append(np.load(mp).astype(np.uint8))
        norm = (raw - mean[:, None, None]) / std[:, None, None]
        xt = torch.from_numpy(np.ascontiguousarray(norm)).unsqueeze(0).to(device)
        for name, m in models.items():
            cache[name].append(predict_tile_d4(m, xt, use_tta=use_tta))
    return cache, trues, raw_imgs


def blend(cache, weights):
    w_u, w_d, w_s = weights
    out = []
    for i in range(len(cache["U-Net"])):
        out.append(w_u * cache["U-Net"][i] + w_d * cache["DeepLabV3+"][i] + w_s * cache["SegFormer"][i])
    return out


def clean_vs_debris_recall(preds, trues, raw_imgs):
    """Report Recall separately on clean-ice (NDSI >= 0.4) vs debris/low-snow (NDSI < 0.4) GT pixels."""
    c_tp = c_fn = d_tp = d_fn = 0
    for p, t, raw in zip(preds, trues, raw_imgs):
        ndsi = (raw[1] - raw[4]) / (raw[1] + raw[4] + 1e-6)
        clean_gt = (t == 1) & (ndsi >= 0.4)
        debris_gt = (t == 1) & (ndsi < 0.4)
        c_tp += int(np.logical_and(clean_gt, p == 1).sum())
        c_fn += int(np.logical_and(clean_gt, p == 0).sum())
        d_tp += int(np.logical_and(debris_gt, p == 1).sum())
        d_fn += int(np.logical_and(debris_gt, p == 0).sum())
    c_rec = c_tp / (c_tp + c_fn + 1e-8)
    d_rec = d_tp / (d_tp + d_fn + 1e-8)
    return round(float(c_rec), 4), round(float(d_rec), 4)


def main() -> None:
    stats = json.loads((MODEL_DIR / "norm_stats.json").read_text(encoding="utf-8"))
    mean = np.array(stats["mean"], dtype=np.float32)
    std = np.array(stats["std"], dtype=np.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading 3 models on {device}...")
    models = load_models(device)
    val_pairs = load_split("val")
    test_pairs = load_split("test")

    print("Running non-TTA inference (baseline check)...")
    v_raw, v_gt, _ = cache_probs(models, val_pairs, mean, std, device, use_tta=False)
    t_raw, t_gt, t_imgs = cache_probs(models, test_pairs, mean, std, device, use_tta=False)

    print("Running 8-view dihedral TTA inference...")
    v_tta, _, _ = cache_probs(models, val_pairs, mean, std, device, use_tta=True)
    t_tta, _, _ = cache_probs(models, test_pairs, mean, std, device, use_tta=True)

    rows = []
    eq = (1 / 3, 1 / 3, 1 / 3)

    # 1. Baseline: Equal ensemble, no TTA, t=0.50
    vb = compute_metrics([(p > 0.5).astype(np.uint8) for p in blend(v_raw, eq)], v_gt)
    tp_preds = [(p > 0.5).astype(np.uint8) for p in blend(t_raw, eq)]
    tb = compute_metrics(tp_preds, t_gt)
    cr, dr = clean_vs_debris_recall(tp_preds, t_gt, t_imgs)
    rows.append({"Step": "1. Ensemble (equal, t=0.50)", "Val_IoU": vb["IoU"], **tb, "Clean_Recall": cr, "Debris_Recall": dr, "Note": "baseline"})

    # 2. + 8-view TTA
    v2 = compute_metrics([(p > 0.5).astype(np.uint8) for p in blend(v_tta, eq)], v_gt)
    t2_preds = [(p > 0.5).astype(np.uint8) for p in blend(t_tta, eq)]
    t2 = compute_metrics(t2_preds, t_gt)
    cr, dr = clean_vs_debris_recall(t2_preds, t_gt, t_imgs)
    rows.append({"Step": "2. + 8-view TTA", "Val_IoU": v2["IoU"], **t2, "Clean_Recall": cr, "Debris_Recall": dr, "Note": "equal, t=0.50"})

    # 3. Tune ensemble weights strictly on VAL
    best_w, best_w_iou = eq, -1.0
    grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    for wu in grid:
        for wd in grid:
            ws = round(1.0 - wu - wd, 2)
            if ws < 0 or ws > 0.8:
                continue
            m = compute_metrics([(p > 0.5).astype(np.uint8) for p in blend(v_tta, (wu, wd, ws))], v_gt)
            if m["IoU"] > best_w_iou:
                best_w_iou = m["IoU"]
                best_w = (wu, wd, ws)

    t3_preds = [(p > 0.5).astype(np.uint8) for p in blend(t_tta, best_w)]
    t3 = compute_metrics(t3_preds, t_gt)
    cr, dr = clean_vs_debris_recall(t3_preds, t_gt, t_imgs)
    rows.append({
        "Step": "3. + Val-tuned weights",
        "Val_IoU": round(best_w_iou, 4),
        **t3,
        "Clean_Recall": cr,
        "Debris_Recall": dr,
        "Note": f"w={best_w}",
    })

    # 4. Tune probability threshold strictly on VAL
    v_blended = blend(v_tta, best_w)
    t_blended = blend(t_tta, best_w)
    best_t, best_t_iou = 0.50, -1.0
    for thr in np.arange(0.28, 0.64, 0.02):
        m = compute_metrics([(p > thr).astype(np.uint8) for p in v_blended], v_gt)
        if m["IoU"] > best_t_iou:
            best_t_iou = m["IoU"]
            best_t = round(float(thr), 2)

    t4_preds = [(p > best_t).astype(np.uint8) for p in t_blended]
    t4 = compute_metrics(t4_preds, t_gt)
    cr, dr = clean_vs_debris_recall(t4_preds, t_gt, t_imgs)
    rows.append({
        "Step": "4. + Val-tuned threshold",
        "Val_IoU": round(best_t_iou, 4),
        **t4,
        "Clean_Recall": cr,
        "Debris_Recall": dr,
        "Note": f"t={best_t}",
    })

    # 5. + Speck removal & small-hole filling
    v5_preds = [postprocess((p > best_t).astype(np.uint8)) for p in v_blended]
    t5_preds = [postprocess((p > best_t).astype(np.uint8)) for p in t_blended]
    v5 = compute_metrics(v5_preds, v_gt)
    t5 = compute_metrics(t5_preds, t_gt)
    cr, dr = clean_vs_debris_recall(t5_preds, t_gt, t_imgs)
    rows.append({
        "Step": "5. + Cleanup (specks/holes)",
        "Val_IoU": v5["IoU"],
        **t5,
        "Clean_Recall": cr,
        "Debris_Recall": dr,
        "Note": "min=25px, hole=25px",
    })

    df = pd.DataFrame(rows)
    out_csv = MODEL_DIR / "ensemble_boost_results.csv"
    df.to_csv(out_csv, index=False)

    print("\n=== ZERO-RETRAINING BOOST RESULTS (TUNED STRICTLY ON VAL) ===")
    print(df.to_string(index=False))
    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()
