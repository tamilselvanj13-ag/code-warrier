#!/usr/bin/env python3
"""
predict.py
KLA i4C Hackathon — AI-Based Restoration of Degraded Images

Convenience prediction/visualization script. Same restoration pipeline as
inference.py, plus one extra thing: it also converts every input .npy into
a viewable .png and writes those to their own folder, separate from the
restored outputs — handy for building comparison figures / slides without
opening each .npy by hand.

(inference.py is the one KLA's benchmarking actually runs — keep that one
untouched as the required evaluation script. This is a second, personal
tool, not a replacement.)

Usage:
    python predict.py --input_dir NoisyLR --output_dir restored_test_outputs
    python predict.py --input_dir NoisyLR --output_dir out --weights restoration_model_MAX.pth
    python predict.py --input_dir NoisyLR --output_dir out --input_preview_dir NoisyLR_png
    python predict.py --input_dir NoisyLR --output_dir out --tta

Writes, per input file NAME.npy:
    <output_dir>/NAME.npy               restored, float32, full precision
    <output_dir>/NAME.png               restored, 8-bit grayscale preview
    <input_preview_dir>/NAME.png        the ORIGINAL noisy input, converted
                                         to 8-bit grayscale, native resolution
                                         (not upscaled) — a straight format
                                         conversion, not a restoration.
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WEIGHTS = os.path.join(SCRIPT_DIR, "restoration_model_V3_SSIM.pth")
SUPPORTED_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


# ============================================================================
# 1. MODEL ARCHITECTURE — identical to inference.py, must match training.
# ============================================================================

class SqueezeExcitation(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, max(1, channels // reduction), bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(max(1, channels // reduction), channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        weight = self.fc(x).view(b, c, 1, 1)
        return x * weight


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
        res = self.bn2(self.conv2(res))
        res = self.se(res)
        return self.relu(res + self.shortcut(x))


class SEResidualUNet(nn.Module):
    """SE architecture — matches restoration_model_V3_SSIM.pth and
    restoration_model_V2_MAX.pth (both use Squeeze-Excitation)."""
    def __init__(self, in_channels=1, out_channels=1, base_channels=32):
        super().__init__()
        self.enc1 = SEResidualBlock(in_channels, base_channels)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.enc2 = SEResidualBlock(base_channels, base_channels * 2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bottleneck = SEResidualBlock(base_channels * 2, base_channels * 4)
        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=2, stride=2)
        self.dec2 = SEResidualBlock(base_channels * 4, base_channels * 2)
        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=2, stride=2)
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
        out = out + self.shortcut(x)
        return self.relu(out)


class ResidualUNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, base_channels=32):
        super().__init__()
        self.enc1 = ResidualBlock(in_channels, base_channels)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.enc2 = ResidualBlock(base_channels, base_channels * 2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bottleneck = ResidualBlock(base_channels * 2, base_channels * 4)
        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=2, stride=2)
        self.dec2 = ResidualBlock(base_channels * 4, base_channels * 2)
        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=2, stride=2)
        self.dec1 = ResidualBlock(base_channels * 2, base_channels)
        self.final_conv = nn.Conv2d(base_channels, out_channels, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return torch.sigmoid(self.final_conv(d1))


# ============================================================================
# 2. TEST-TIME AUGMENTATION (optional, off by default — see inference.py's
#    README notes: measured gain was +0.01 to +0.15 dB for ~8x the runtime)
# ============================================================================

def predict_with_tta(model, x):
    preds = []
    for k in range(4):
        rot_x = torch.rot90(x, k=k, dims=(-2, -1))
        pred = model(rot_x)
        preds.append(torch.rot90(pred, k=-k, dims=(-2, -1)))
    flip_x = torch.flip(x, dims=[-1])
    for k in range(4):
        rot_x = torch.rot90(flip_x, k=k, dims=(-2, -1))
        pred = model(rot_x)
        pred_back = torch.rot90(pred, k=-k, dims=(-2, -1))
        preds.append(torch.flip(pred_back, dims=[-1]))
    return torch.mean(torch.stack(preds), dim=0)


# ============================================================================
# 3. WEIGHT LOADING — auto-detects SE vs. plain, and a DataParallel prefix,
#    from the checkpoint itself. Verified against all 3 of your real .pth
#    files: V3_SSIM (SE) / V2_MAX (SE) / MAX (plain) all load correctly.
# ============================================================================

def load_model(weights_path, device):
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(
            f"Model weights not found at '{weights_path}'.\n"
            f"Pass the correct file with --weights, e.g.:\n"
            f"  python predict.py --input_dir ... --output_dir ... --weights restoration_model_V3_SSIM.pth"
        )

    checkpoint = torch.load(weights_path, map_location=device, weights_only=False)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint and not any(
        k.startswith(("enc1.", "enc2.", "bottleneck.", "dec1.", "dec2.", "final_conv."))
        for k in checkpoint
    ):
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    if any(k.startswith("module.") for k in state_dict.keys()):
        state_dict = {(k[7:] if k.startswith("module.") else k): v for k, v in state_dict.items()}

    has_se = any(".se." in k for k in state_dict.keys())
    model_cls = SEResidualUNet if has_se else ResidualUNet
    model = model_cls(in_channels=1, out_channels=1, base_channels=32)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    arch_name = "SEResidualUNet (Squeeze-Excitation)" if has_se else "ResidualUNet (plain, no SE)"
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded weights: '{weights_path}'")
    print(f"Detected architecture: {arch_name}  |  {n_params:,} parameters")
    return model


# ============================================================================
# 4. I/O HELPERS
# ============================================================================

def discover_inputs(input_dir):
    files = []
    for f in sorted(os.listdir(input_dir)):
        if f.startswith(".") or f.startswith("__MACOSX"):
            continue
        ext = os.path.splitext(f)[1].lower()
        if ext == ".npy" or ext in SUPPORTED_IMAGE_EXTS:
            files.append(f)
    return files


def load_input_array(path):
    """Returns a float32 (H, W) array, values NOT clipped/renormalized —
    matches what the model was trained on (raw degraded pixel values,
    which may fall outside [0, 1] due to speckle noise)."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        arr = np.load(path, allow_pickle=True).astype(np.float32)
        arr = np.squeeze(arr)
        if arr.ndim == 3:
            arr = arr.mean(axis=-1) if arr.shape[-1] <= 4 else arr.mean(axis=0)
        if arr.ndim != 2:
            raise ValueError(f"Expected a 2D grayscale array, got shape {arr.shape}")
        return arr
    elif ext in SUPPORTED_IMAGE_EXTS:
        img = Image.open(path).convert("L")
        return np.asarray(img).astype(np.float32) / 255.0
    else:
        raise ValueError(f"Unsupported file type: '{path}'")


def array_to_uint8(arr):
    """Clip to [0, 1] and scale to 8-bit — for PNG previews only, never for
    the .npy outputs (those stay full-precision float32)."""
    return (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def save_restored(arr, out_path_no_ext, save_npy=True, save_png=True):
    if save_npy:
        np.save(out_path_no_ext + ".npy", arr.astype(np.float32))
    if save_png:
        Image.fromarray(array_to_uint8(arr), mode="L").save(out_path_no_ext + ".png")


def save_input_preview(arr, out_path_png):
    """Straight format conversion of the ORIGINAL degraded input to a
    viewable 8-bit PNG, at its native resolution — not restored, not
    resized, just made visible."""
    Image.fromarray(array_to_uint8(arr), mode="L").save(out_path_png)


# ============================================================================
# 5. MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="KLA i4C Hackathon — restoration prediction + input-preview script"
    )
    parser.add_argument("--input_dir", required=True, help="Directory of degraded input images (.npy or image files)")
    parser.add_argument("--output_dir", required=True, help="Directory to write restored outputs to (.npy + .png)")
    parser.add_argument("--input_preview_dir", default="input_preview",
                         help="Separate directory to write the original inputs as .png (default: ./input_preview)")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS,
                         help="Path to trained model weights — any of your 3 .pth files work (auto-detected)")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for same-shape inputs (default: 16)")
    parser.add_argument("--tta", action="store_true", help="Enable 8-fold test-time augmentation (higher quality, ~8x slower)")
    parser.add_argument("--no-png", action="store_true", help="Skip restored .png previews, write .npy only")
    parser.add_argument("--no-input-preview", action="store_true", help="Skip writing input .png previews entirely")
    parser.add_argument("--device", default=None, help="Force 'cuda' or 'cpu' (default: auto-detect)")
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if not os.path.isdir(args.input_dir):
        print(f"ERROR: input_dir '{args.input_dir}' does not exist.", file=sys.stderr)
        sys.exit(1)
    os.makedirs(args.output_dir, exist_ok=True)
    if not args.no_input_preview:
        os.makedirs(args.input_preview_dir, exist_ok=True)

    model = load_model(args.weights, device)

    filenames = discover_inputs(args.input_dir)
    if not filenames:
        print(f"No supported input files (.npy or image) found in '{args.input_dir}'.")
        return
    print(f"Found {len(filenames)} input file(s). TTA={'ON (8x forward passes)' if args.tta else 'OFF'}")

    arrays = {}
    for fname in filenames:
        try:
            arrays[fname] = load_input_array(os.path.join(args.input_dir, fname))
        except Exception as e:
            print(f"  WARNING: skipping '{fname}' — failed to load: {e}", file=sys.stderr)
    filenames = [f for f in filenames if f in arrays]

    # Input-preview PNGs: independent of restoration, so write these up front —
    # if inference crashes partway through, you still have the "before" images.
    if not args.no_input_preview:
        for fname in filenames:
            stem = os.path.splitext(fname)[0]
            save_input_preview(arrays[fname], os.path.join(args.input_preview_dir, stem + ".png"))
        print(f"Wrote {len(filenames)} input preview PNG(s) to: {os.path.abspath(args.input_preview_dir)}")

    groups = {}
    for fname in filenames:
        groups.setdefault(arrays[fname].shape, []).append(fname)

    total_start = time.time()
    n_done = 0

    with torch.no_grad():
        for shape, group_files in groups.items():
            h, w = shape
            out_h, out_w = h * 2, w * 2
            for i in range(0, len(group_files), args.batch_size):
                batch_files = group_files[i:i + args.batch_size]
                batch_np = np.stack([arrays[f] for f in batch_files], axis=0)[:, None, :, :]
                batch_t = torch.from_numpy(batch_np).to(device)
                batch_t = F.interpolate(batch_t, size=(out_h, out_w), mode="bilinear", align_corners=False)

                # Pad to a multiple of 4 (2 pooling levels) so skip-connections
                # always line up, then crop back — a no-op for 256/512 sizes.
                pad_h = (4 - out_h % 4) % 4
                pad_w = (4 - out_w % 4) % 4
                batch_in = F.pad(batch_t, (0, pad_w, 0, pad_h), mode="reflect") if (pad_h or pad_w) else batch_t

                out = predict_with_tta(model, batch_in) if args.tta else model(batch_in)
                if pad_h or pad_w:
                    out = out[:, :, :out_h, :out_w]

                out_np = out.squeeze(1).cpu().numpy()
                for fname, single_out in zip(batch_files, out_np):
                    stem = os.path.splitext(fname)[0]
                    save_restored(
                        single_out,
                        os.path.join(args.output_dir, stem),
                        save_npy=True,
                        save_png=not args.no_png,
                    )
                n_done += len(batch_files)
                print(f"  [{n_done}/{len(filenames)}] restored (shape {h}x{w} -> {out_h}x{out_w})")

    elapsed = time.time() - total_start
    ms_per_img = (elapsed / max(n_done, 1)) * 1000
    print(f"\nDone. {n_done} image(s) restored in {elapsed:.2f}s ({ms_per_img:.1f} ms/image avg).")
    print(f"Restored outputs: {os.path.abspath(args.output_dir)}")
    if not args.no_input_preview:
        print(f"Input previews:   {os.path.abspath(args.input_preview_dir)}")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)