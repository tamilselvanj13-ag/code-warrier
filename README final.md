# AI-Based Restoration of Degraded Semiconductor Inspection Images

KLA i4C Hackathon — Team **[Team Name]**, **[College Name]**

Restores semiconductor inspection images that have been degraded by speckle
noise, Gaussian noise, and 2x spatial downsampling (512→256 or 256→128),
recovering a clean, full-resolution image in one forward pass.

---

## Repository Contents

| File / Folder | Description |
|---|---|
| `inference.py` | Standalone evaluation script — run this to restore a folder of degraded images. |
| `SE_ResUNet_Restoration.ipynb` | Training notebook — full pipeline from raw data to trained weights. |
| `requirements.txt` | Python dependencies. |
| `restoration_model_V3_SSIM.pth` | Trained model weights (place here, see [Setup](#setup)). |
| `restored_test_outputs/` | This model's restored outputs on the provided test set. |

## Setup

```bash
git clone <this-repo-url>
cd <repo-folder>
pip install -r requirements.txt
```

Requires Python 3.10+. A CUDA GPU is used automatically if available; falls
back to CPU otherwise.

Make sure `restoration_model_V3_SSIM.pth` is present in the repo root (same
folder as `inference.py`) — if it's hosted externally (Drive/HuggingFace)
because of its size, download it there first. *(This model is small, ~2 MB
— see [Model Details](#model-details) — so it's committed directly rather
than via Git LFS.)*

## Running Inference

```bash
python inference.py --input_dir <path/to/NoisyLR> --output_dir <path/to/output>
```

For the provided test set specifically:

```bash
python inference.py --input_dir NoisyLR --output_dir restored_test_outputs
```

For each input file `NAME.npy` (or `NAME.png`/`.jpg`), this writes:
- `NAME.npy` — the restored image, float32, full precision, same value
  range as the ground truth (for accurate PSNR/SSIM scoring)
- `NAME.png` — an 8-bit grayscale preview, for quick visual inspection

**Optional flags:**

| Flag | Default | Description |
|---|---|---|
| `--weights PATH` | `restoration_model_V3_SSIM.pth` (next to the script) | Use a different checkpoint |
| `--batch_size N` | `16` | Batch size for same-shape inputs |
| `--tta` | off | Enable 8-fold test-time augmentation (higher quality, ~8x slower — see [note](#test-time-augmentation) below) |
| `--no-png` | off | Write `.npy` only, skip PNG previews |
| `--device` | auto-detect | Force `cuda` or `cpu` |

The script accepts `.npy` (the format the KLA test set actually ships —
float32 grayscale arrays) as well as standard image files as a fallback. It
auto-detects the model architecture from the checkpoint itself, batches
same-resolution inputs together for speed, and prints total/average
inference time on completion.

## Approach

**Pipeline:** the degraded low-resolution input is first bilinearly
upsampled 2x to the target resolution, then passed through the network,
which jointly denoises and reconstructs fine detail in a single pass.

**Architecture — SE-Residual U-Net** (`SEResidualUNet`):
- 2-level U-Net (encoder: 32→64→128 channels at the bottleneck)
- Every conv block is a residual block with a Squeeze-and-Excitation
  attention gate (`SqueezeExcitation`, reduction=8), so the network can
  reweight channels by how relevant they are per-image before adding the
  residual — helpful when speckle noise and real structure occupy the same
  spatial frequencies
- Sigmoid output activation, constraining outputs to `[0, 1]` to match the
  ground-truth range
- ~495K parameters, ~2 MB as float32 weights

**Loss — SSIM-Compound Loss:**
```
loss = 0.85 * (1 - SSIM(pred, target)) + 0.15 * L1(pred, target)
```
SSIM is weighted heavily since it directly targets structural/perceptual
fidelity (the hackathon's own primary metric); L1 is kept as a smaller term
for pixel-level stability.

**Training configuration:**
- Optimizer: AdamW, `lr=1e-3`, `weight_decay=1e-4`
- Scheduler: CosineAnnealingLR, `eta_min=1e-6`
- Train/val split: 85/15, fixed seed (42)
- Batch size: 16
- Validated every epoch on PSNR + SSIM; best-SSIM checkpoint is the one saved

> **Note:** the final training script loads paired `NoisyLR`/`GT` `.npy`
> files directly, with no random-flip/rotation augmentation applied at
> train time (the model instead sees 8-fold flip/rotation views only at
> *inference* time, via TTA — see below). If your submission slides
> describe an augmentation strategy, double check that against this
> notebook, since earlier drafts did include random flips but the final
> training cell doesn't.

## Test-Time Augmentation

`inference.py` implements the same 8-fold TTA used during evaluation in the
notebook (4 rotations × {no-flip, horizontal-flip}, averaged), but **it's
off by default**. On the sample comparisons generated during development,
TTA improved PSNR by roughly +0.01 to +0.15 dB — for 8x the inference time.
Given the hackathon explicitly benchmarks inference speed, that trade-off
isn't worth it by default; pass `--tta` if you want it anyway.

## Model Details

| | |
|---|---|
| Input | Grayscale, `.npy` float32 (also accepts .png/.jpg) |
| Output | 2x input resolution (128→256 or 256→512), grayscale |
| Parameters | ~495,000 |
| Weights size | ~2 MB |
| Framework | PyTorch |

## Results

*(Fill in with your validation-set numbers — averaged across the full val
split, not individual samples.)*

| Metric | Value |
|---|---|
| PSNR (val) | — dB |
| SSIM (val) | — |
| LPIPS (val) | — |
| Inference time (H100) | — ms/image |

For Slide 6's before/after comparisons, pull the qualitative examples
straight from a fresh `inference.py` run against `restoration_model_V3_SSIM.pth`
— some of the comparison images generated earlier in development were from
older checkpoints (the plain `ResidualUNet`, pre-SE), so re-generate rather
than reuse those to keep the slide consistent with the model you're
actually submitting.

## Reproducing Training

Open `SE_ResUNet_Restoration.ipynb` and run top to bottom. It expects the
KLA-provided dataset structure:

```
dataset/
├── NoisyLR/   # degraded inputs, .npy
└── GT/        # ground truth, .npy
```

The notebook auto-unzips from Google Drive if `dataset/` isn't already
present locally, trains for the configured number of epochs, and saves the
best-SSIM checkpoint to `restoration_model_V3_SSIM.pth`.

## References

*(add papers, datasets, and tools cited on your Slide 9 here)*
