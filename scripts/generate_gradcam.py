"""Generate Seg-Grad-CAM visual explanations for U-Net (resnet34) on Gangotri 2025.

Implements segmentation Grad-CAM (mean logit over predicted glacier pixels)
hooked on the final decoder block (fine boundary focus) and final encoder stage
(coarse semantic focus). Zero extra dependencies beyond PyTorch + Matplotlib.

Outputs:
  results/figures/gradcam_explanations.png
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import segmentation_models_pytorch as smp
import torch

ROOT = Path(__file__).resolve().parent.parent
TEST_IMG_DIR = ROOT / "data" / "tiles" / "test" / "images"
TEST_MSK_DIR = ROOT / "data" / "tiles" / "test" / "masks"
MODEL_DIR = ROOT / "results" / "models"
OUT_FIG = ROOT / "results" / "figures" / "gradcam_explanations.png"


class SegGradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None
        self._h1 = target_layer.register_forward_hook(self._save_act)
        self._h2 = target_layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, _module, _inp, out):
        self.activations = out

    def _save_grad(self, _module, _gin, gout):
        self.gradients = gout[0]

    def __call__(self, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        self.model.zero_grad()
        logits = self.model(x)  # (1, 1, H, W)
        probs = torch.sigmoid(logits).detach()
        pred_mask = (probs > 0.5).float()
        if pred_mask.sum() < 10:
            score = logits.mean()
        else:
            score = (logits * pred_mask).sum() / (pred_mask.sum() + 1e-6)
        score.backward()

        acts = self.activations.detach()[0].cpu().numpy()   # (C, h, w)
        grads = self.gradients.detach()[0].cpu().numpy()    # (C, h, w)
        weights = grads.mean(axis=(1, 2))                   # (C,)
        cam = np.maximum(np.tensordot(weights, acts, axes=(0, 0)), 0.0)
        cam = cv2.resize(cam, (x.shape[3], x.shape[2]), interpolation=cv2.INTER_LINEAR)
        if cam.max() > 1e-8:
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return probs[0, 0].cpu().numpy(), cam

    def close(self):
        self._h1.remove()
        self._h2.remove()


def main() -> None:
    stats = json.loads((MODEL_DIR / "norm_stats.json").read_text(encoding="utf-8"))
    mean = np.array(stats["mean"], dtype=np.float32)
    std = np.array(stats["std"], dtype=np.float32)

    device = torch.device("cpu")
    model = smp.Unet("resnet34", encoder_weights=None, in_channels=8, classes=1)
    model.load_state_dict(torch.load(MODEL_DIR / "best_u-net.pt", map_location=device))
    model.eval()

    # Pick 4 informative Gangotri tiles: mix of debris-covered & clean-ice!
    candidates = []
    for ip in sorted(TEST_IMG_DIR.glob("*.npy")):
        raw = np.load(ip)
        gt = np.load(TEST_MSK_DIR / ip.name)
        g_frac = float(gt.mean())
        if g_frac < 0.15 or g_frac > 0.85:
            continue
        ndsi = (raw[1] - raw[4]) / (raw[1] + raw[4] + 1e-6)
        debris_frac = float(((gt == 1) & (ndsi < 0.4)).sum() / max(gt.sum(), 1))
        candidates.append((debris_frac, g_frac, ip))

    # Top 2 highest debris-fraction tiles + 2 balanced clean/mixed tiles
    candidates.sort(key=lambda t: t[0], reverse=True)
    chosen = candidates[:2] + candidates[-2:]

    cam_enc = SegGradCAM(model, model.encoder.layer4)
    cam_dec = SegGradCAM(model, model.decoder.blocks[-1])

    fig, axes = plt.subplots(len(chosen), 5, figsize=(16, 3.2 * len(chosen)))
    headers = [
        "False Colour\n(SWIR1-NIR-Red)",
        "Ground Truth\n(2025 Mask)",
        "U-Net Prediction\n(Prob > 0.5)",
        "Grad-CAM\n(Encoder layer4)",
        "Grad-CAM\n(Decoder final)",
    ]
    for c, h in enumerate(headers):
        axes[0, c].set_title(h, fontsize=11, fontweight="bold")

    for r, (d_frac, g_frac, ip) in enumerate(chosen):
        raw = np.load(ip)
        gt = np.load(TEST_MSK_DIR / ip.name)
        norm = (raw - mean[:, None, None]) / std[:, None, None]
        xt = torch.from_numpy(norm).unsqueeze(0).to(device).requires_grad_(True)

        prob, h_enc = cam_enc(xt)
        _, h_dec = cam_dec(xt)

        # False colour (SWIR1, NIR, Red): clean ice cyan, debris grey-brown
        fc = np.clip(np.transpose(raw[[4, 3, 2]], (1, 2, 0)) / 0.6, 0, 1)
        rgb_gray = np.clip(np.transpose(raw[[2, 1, 0]], (1, 2, 0)) / 0.8, 0, 1)

        axes[r, 0].imshow(fc)
        axes[r, 0].set_ylabel(f"{ip.stem.replace('gangotri_2025_S2_', '')}\n{100*d_frac:.0f}% debris", fontsize=9, fontweight="bold")
        axes[r, 1].imshow(gt, cmap="gray", vmin=0, vmax=1)
        axes[r, 2].imshow(prob > 0.5, cmap="Blues_r", vmin=0, vmax=1)
        axes[r, 3].imshow(rgb_gray)
        axes[r, 3].imshow(h_enc, cmap="jet", alpha=0.48, vmin=0, vmax=1)
        axes[r, 4].imshow(rgb_gray)
        axes[r, 4].imshow(h_dec, cmap="jet", alpha=0.48, vmin=0, vmax=1)

        for c in range(5):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    cam_enc.close()
    cam_dec.close()

    fig.suptitle(
        "Seg-Grad-CAM Explainability — U-Net (ResNet-34) on Unseen Gangotri 2025 Tiles\n"
        "Warm colors (red/yellow) indicate regions most strongly driving glacier predictions",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    plt.savefig(OUT_FIG, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Saved: {OUT_FIG}")


if __name__ == "__main__":
    main()
