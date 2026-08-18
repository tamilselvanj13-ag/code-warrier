#!/usr/bin/env python3
"""
evaluate_metrics.py
KLA i4C Hackathon — AI-Based Restoration of Degraded Images

Computes PSNR, SSIM, and a tolerance-based pixel accuracy between this
model's restored output and ground truth — averaged across a whole split,
not just eyeballed on a few samples.

REQUIRES GROUND TRUTH. Point this at your own train/val split (paired
NoisyLR/GT .npy files), NOT the competition Test_NoisyLR set — KLA doesn't
give you ground truth for that, so there's nothing to compare against.

Accepts one or more --weights, so you can compare all 3 checkpoints
(V1 MAX / V2_MAX / V3_SSIM) in a single run and see which one to submit.

Usage:
    python evaluate_metrics.py --noisy_dir val/NoisyLR --gt_dir val/GT
    python evaluate_metrics.py --noisy_dir val/NoisyLR --gt_dir val/GT \
        --weights restoration_model_MAX.pth restoration_model_V2_MAX.pth restoration_model_V3_SSIM.pth
    python evaluate_metrics.py --noisy_dir val/NoisyLR --gt_dir val/GT --tta --csv results.csv
"""

import argparse
import csv
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from pytorch_msssim import ssim as ssim_fn
except ImportError:
    print("ERROR: pytorch-msssim is required for this script.\n  pip install pytorch-msssim", file=sys.stderr)
    sys.exit(1)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


# ============================================================================
# 1. MODEL ARCHITECTURE — identical to inference.py / predict.py
# ============================================================================

class SqueezeExcitation(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(channels, max(1, channels // reduction), bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(max(1, channels // reduction), channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        return x * self.fc(x).view(b, c, 1, 1)


class SEResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se = SqueezeExcitation(out_channels)
        self.shortcut = (
            nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=1), nn.BatchNorm2d(out_channels))
            if in_channels != out_channels else nn.Identity()
        )

    def forward(self, x):
        res = self.relu(self.bn1(self.conv1(x)))
        res = self.se(self.bn2(self.conv2(res)))
        return self.relu(res + self.shortcut(x))


class SEResidualUNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, base_channels=32):
        super().__init__()
        self.enc1 = SEResidualBlock(in_channels, base_channels)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.enc2 = SEResidualBlock(base_channels, base_channels * 2)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.bottleneck = SEResidualBlock(base_channels * 2, base_channels * 4)
        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 2, stride=2)
        self.dec2 = SEResidualBlock(base_channels * 4, base_channels * 2)
        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, 2, stride=2)
        self.dec1 = SEResidualBlock(base_channels * 2, base_channels)
        self.final_conv = nn.Conv2d(base_channels, out_channels, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return torch.sigmoid(self.final_conv(d1))


class ResidualBlock(nn.Module):
    """Plain block, no SE — matches restoration_model_MAX.pth (V1) only."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = (
            nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=1), nn.BatchNorm2d(out_channels))
            if in_channels != out_channels else nn.Identity()
        )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class ResidualUNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, base_channels=32):
        super().__init__()
        self.enc1 = ResidualBlock(in_channels, base_channels)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.enc2 = ResidualBlock(base_channels, base_channels * 2)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.bottleneck = ResidualBlock(base_channels * 2, base_channels * 4)
        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 2, stride=2)
        self.dec2 = ResidualBlock(base_channels * 4, base_channels * 2)
        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, 2, stride=2)
        self.dec1 = ResidualBlock(base_channels * 2, base_channels)
        self.final_conv = nn.Conv2d(base_channels, out_channels, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return torch.sigmoid(self.final_conv(d1))


def predict_with_tta(model, x):
    preds = []
    for k in range(4):
        rot_x = torch.rot90(x, k=k, dims=(-2, -1))
        preds.append(torch.rot90(model(rot_x), k=-k, dims=(-2, -1)))
    flip_x = torch.flip(x, dims=[-1])
    for k in range(4):
        rot_x = torch.rot90(flip_x, k=k, dims=(-2, -1))
        pred_back = torch.rot90(model(rot_x), k=-k, dims=(-2, -1))
        preds.append(torch.flip(pred_back, dims=[-1]))
    return torch.mean(torch.stack(preds), dim=0)


def load_model(weights_path, device):
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f"Model weights not found at '{weights_path}'.")
    checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint and not any(
        k.startswith(("enc1.", "enc2.", "bottleneck.", "dec1.", "dec2.", "final_conv.")) for k in checkpoint
    ):
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    if any(k.startswith("module.") for k in state_dict.keys()):
        state_dict = {(k[7:] if k.startswith("module.") else k): v for k, v in state_dict.items()}
    has_se = any(".se." in k for k in state_dict.keys())
    model = (SEResidualUNet if has_se else ResidualUNet)(in_channels=1, out_channels=1, base_channels=32)
    model.load_state_dict(state_dict)
    return model.to(device).eval(), ("SE-ResUNet" if has_se else "ResUNet (no SE)")


# ============================================================================
# 2. METRICS
# ============================================================================

def compute_psnr(pred, target, data_range=1.0):
    mse = F.mse_loss(pred, target).item()
    if mse == 0:
        return float("inf")
    return 10 * np.log10((data_range ** 2) / mse)


def compute_pixel_accuracy(pred, target, tolerance=0.05):
    """NOT a standard image-restoration metric — included because it was
    asked for. % of pixels within `tolerance` of the true value (default
    0.05 on the [0,1] scale, ~13 gray levels out of 255). PSNR/SSIM are
    what KLA actually scores; treat this as a supplementary sanity number,
    not a headline metric for your slides."""
    return (torch.abs(pred - target) <= tolerance).float().mean().item()


# ============================================================================
# 3. DATA
# ============================================================================

def load_npy_gray(path):
    arr = np.load(path, allow_pickle=True).astype(np.float32)
    arr = np.squeeze(arr)
    if arr.ndim == 3:
        arr = arr.mean(axis=-1) if arr.shape[-1] <= 4 else arr.mean(axis=0)
    return arr


def find_pairs(noisy_dir, gt_dir):
    noisy_files = {os.path.splitext(f)[0]: f for f in os.listdir(noisy_dir) if f.endswith(".npy")}
    gt_files = {os.path.splitext(f)[0]: f for f in os.listdir(gt_dir) if f.endswith(".npy")}
    stems = sorted(set(noisy_files) & set(gt_files))
    missing = sorted(set(noisy_files) - set(gt_files))
    if missing:
        print(f"WARNING: {len(missing)} noisy file(s) have no matching GT file, skipping "
              f"(e.g. {missing[:3]}). This is expected if noisy_dir points at the competition "
              f"Test_NoisyLR set rather than your val split.", file=sys.stderr)
    return [(noisy_files[s], gt_files[s]) for s in stems]


# ============================================================================
# 4. MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Compute PSNR / SSIM / pixel-accuracy against ground truth.")
    parser.add_argument("--noisy_dir", required=True, help="Degraded input .npy files (your val split, NOT Test_NoisyLR)")
    parser.add_argument("--gt_dir", required=True, help="Matching ground-truth .npy files, same filenames as --noisy_dir")
    parser.add_argument("--weights", nargs="+", default=[
        os.path.join(SCRIPT_DIR, "restoration_model_V3_SSIM.pth"),
        os.path.join(SCRIPT_DIR, "restoration_model_V2_MAX.pth"),
        os.path.join(SCRIPT_DIR, "restoration_model_MAX.pth"),
    ], help="One or more .pth files to evaluate and compare (default: all 3, if present next to this script)")
    parser.add_argument("--tolerance", type=float, default=0.05, help="Tolerance for pixel accuracy (default 0.05)")
    parser.add_argument("--tta", action="store_true", help="Enable 8-fold TTA (to check if it's actually worth it on YOUR data)")
    parser.add_argument("--csv", default=None, help="Optional path to write per-image + summary results as CSV")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if not os.path.isdir(args.noisy_dir):
        print(f"ERROR: --noisy_dir '{args.noisy_dir}' does not exist.", file=sys.stderr); sys.exit(1)
    if not os.path.isdir(args.gt_dir):
        print(f"ERROR: --gt_dir '{args.gt_dir}' does not exist.", file=sys.stderr); sys.exit(1)

    pairs = find_pairs(args.noisy_dir, args.gt_dir)
    if not pairs:
        print("ERROR: no matching noisy/GT filename pairs found. Wrong folders?", file=sys.stderr); sys.exit(1)
    print(f"Found {len(pairs)} noisy/GT pairs.\n")

    weights_list = [w for w in args.weights if os.path.isfile(w)]
    if not weights_list:
        print(f"ERROR: none of the given --weights files exist: {args.weights}", file=sys.stderr); sys.exit(1)

    csv_rows = []
    summary_rows = []

    for weights_path in weights_list:
        model, arch_name = load_model(weights_path, device)
        label = os.path.basename(weights_path)
        print(f"=== {label}  ({arch_name}) ===")

        psnrs, ssims, accs = [], [], []
        with torch.no_grad():
            for noisy_f, gt_f in pairs:
                noisy = load_npy_gray(os.path.join(args.noisy_dir, noisy_f))
                gt = load_npy_gray(os.path.join(args.gt_dir, gt_f))

                x = torch.from_numpy(noisy)[None, None, :, :].to(device)
                y = torch.from_numpy(gt)[None, None, :, :].to(device)
                x = F.interpolate(x, size=y.shape[-2:], mode="bilinear", align_corners=False)

                pad_h = (4 - x.shape[-2] % 4) % 4
                pad_w = (4 - x.shape[-1] % 4) % 4
                x_in = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect") if (pad_h or pad_w) else x
                out = predict_with_tta(model, x_in) if args.tta else model(x_in)
                if pad_h or pad_w:
                    out = out[:, :, :x.shape[-2], :x.shape[-1]]
                out = torch.clamp(out, 0.0, 1.0)
                y_clamped = torch.clamp(y, 0.0, 1.0)

                p = compute_psnr(out, y_clamped)
                s = ssim_fn(out, y_clamped, data_range=1.0, size_average=True).item()
                a = compute_pixel_accuracy(out, y_clamped, args.tolerance)
                psnrs.append(p); ssims.append(s); accs.append(a)
                csv_rows.append([label, noisy_f, f"{p:.4f}", f"{s:.4f}", f"{a:.4f}"])

        psnrs, ssims, accs = np.array(psnrs), np.array(ssims), np.array(accs)
        print(f"  PSNR:            {psnrs.mean():.2f} dB  (± {psnrs.std():.2f}, min {psnrs.min():.2f}, max {psnrs.max():.2f})")
        print(f"  SSIM:            {ssims.mean():.4f}  (± {ssims.std():.4f}, min {ssims.min():.4f}, max {ssims.max():.4f})")
        print(f"  Pixel accuracy*: {accs.mean()*100:.2f}%  (tolerance={args.tolerance}, *not a standard metric)")
        print()
        summary_rows.append((label, arch_name, psnrs.mean(), ssims.mean(), accs.mean()))
        csv_rows.append([label, "MEAN", f"{psnrs.mean():.4f}", f"{ssims.mean():.4f}", f"{accs.mean():.4f}"])

    if len(summary_rows) > 1:
        print("=== Comparison ===")
        print(f"{'checkpoint':32s} {'arch':16s} {'PSNR':>8s} {'SSIM':>8s} {'pix-acc*':>9s}")
        for label, arch_name, p, s, a in summary_rows:
            print(f"{label:32s} {arch_name:16s} {p:8.2f} {s:8.4f} {a*100:8.2f}%")
        best = max(summary_rows, key=lambda r: r[3])  # best by SSIM, the competition's primary metric
        print(f"\nHighest SSIM: {best[0]} ({best[3]:.4f}) — likely your strongest submission candidate on this data.")

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["checkpoint", "file", "psnr_db", "ssim", "pixel_accuracy"])
            writer.writerows(csv_rows)
        print(f"\nWrote per-image + summary results to: {os.path.abspath(args.csv)}")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)