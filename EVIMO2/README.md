# EVIMO2v2 event motion segmentation (Full)

This folder contains the Full CCNN + Gaussian-derivative wavelet + sign-threshold
model, its data loader, ResNet-34 segmentation network, training, validation,
evaluation and checkpoint/resume code. It is the Full branch of the supplied
EVIMO2v2 experiment, with the wavelet scales revised from 1–10 to 1–3.

## Setup

Install the dependencies in a Python environment with compatible PyTorch and
torchvision (CUDA is optional):

```bash
python -m pip install -r requirements.txt
```

Download the official [EVIMO2v2 Samsung mono motion segmentation NPZ archive](https://better-flow.github.io/evimo/download_evimo_2.html).
Extract it so that the data root contains the official `train/` and `eval/`
folders, each containing sequence directories with:

- `dataset_info.npz`
- `dataset_mask.npz`
- `dataset_events_t.npy`
- `dataset_events_xy.npy`
- `dataset_events_p.npy`

Use the supplied `splits_v2.json` with the root pointing to `samsung_mono/imo`.
It records 18 training, 2 validation and 8 evaluation sequences. One sequence
without aligned masks was excluded; see `splits_v2_excluded.json`.
For a different extracted dataset, inspect it and generate a fresh split.
Official evaluation sequences are held out of training and validation; validation
uses held-out training scenes.

## Run

From this directory (PowerShell example):

```powershell
$dataRoot = 'D:\path\to\samsung_mono\imo'
python run.py inspect --data $dataRoot --out inspection
python run.py train --data $dataRoot --split splits_v2.json --out runs/full_scale3 --dynamic-subset --seed 2024 --epochs 20 --batch-size 2 --workers 4
```

To create a new split if needed:
```powershell
python run.py split --data $dataRoot --split splits_local.json --seed 2024
```

Inspect the saved overlays before training. Use `--dynamic-subset` only for
audited `_dyn_` sequences where nonzero mask IDs represent the intended moving
objects. For other categories, provide audited `--foreground-ids` (object IDs
before multiplication by 1000); do not assume every object is moving.

A short real-data smoke run (separate output directory):
```powershell
python run.py train --data $dataRoot --split splits_v2.json --out runs/smoke --dynamic-subset --seed 2024 --epochs 1 --batch-size 2 --workers 0
```

Resume an interrupted run by reissuing the same command with `--resume`.
Use a fresh output directory for revised settings; the protocol and cache
namespace include the wavelet scales, preventing reuse of old 1–10 features.
ImageNet weights are downloaded by torchvision if not cached. For a training
run without pretrained weights, add `--no-pretrained`; this changes the
initialization and is not the default protocol.

## Configuration and outputs

The default Full configuration is unchanged apart from scales:

- 50 ms event window, 64 events per pixel, frame stride 3;
- polarity 0/1, repeat-last padding, independent zero-initialized CCNN states;
- alpha_f = 0.875, alpha_e = 0.293, V_E = 50 (configurable);
- signed first Gaussian derivative via scipy.ndimage.gaussian_filter1d
  (order=1, nearest boundary mode), scales 1, 2, 3, averaged signed coefficient
  sums; negative scores gate the sign-threshold channel;
- six log-count polarity voxel channels plus two Full representation channels;
- ImageNet-pretrained ResNet-34, segmentation decoder, 192 x 256 inputs,
  AdamW, BCE + Dice loss, learning rate 2e-4, 20 epochs, batch size 2.

The Gaussian derivative implementation is retained from the supplied experiment;
it is not identical to the discrete PyWavelets gaus1 implementation.
The numerical defaults are those of the supplied code, not independently
verified manuscript parameters.

Outputs: `protocol.json`, `summary.csv`, `feature_cache/`, and
`full/last.pt`, `full/best.pt`, `full/test.json`. The best checkpoint is
selected using validation pooled foreground IoU. Test predictions are resized to
the original mask resolution; the report includes pooled foreground IoU,
two-class mIoU, sequence-mean foreground IoU, F1, precision, recall, frame count,
and per-sequence scores. Empty-union IoU is zero; scores are fractions in [0,1].

## Smoke test

```bash
python -m unittest discover -s tests -v
```

The synthetic fixture exercises independent pixel states, timestamp/mask
alignment, representation, model forward/backward, checkpoint creation,
training/validation/test and resume without downloading pretrained weights.
Real-data reproduction requires the official dataset and a compatible runtime.
