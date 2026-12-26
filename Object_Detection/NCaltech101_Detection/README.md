# N-Caltech101 object detection (Full)

Full CCNN + signed Gaussian-derivative wavelet + sign threshold, followed by
Faster R-CNN with MobileNetV3-Large FPN. This release retains the Full branch
of the supplied scale-1–3 detection experiment. It offers two fixed seed modes.

## Setup

Install compatible PyTorch and torchvision (CUDA recommended) and the other
dependencies:

```bash
python -m pip install -r requirements.txt
```

Use the N-Caltech101 raw events and bounding-box annotations. The data root
must contain both directories:

```text
dataset/
  Caltech101/<class>/image_0001.bin
  Caltech101_annotations/<class>/annotation_0001.bin
```

Check the raw event and box alignment first:
```powershell
python run.py inspect --data-root "D:\sirui\LRDR\dataset" --sample-class accordion --sample-id 0001
```

## Single seed (2024)

```powershell
python run.py train --data-root "D:\sirui\LRDR\dataset" --output-dir results_full_2024
```

## Five seeds (2024–2028)

```powershell
python run.py multiseed --data-root "D:\sirui\LRDR\dataset" --output-dir results_full_5seeds
```

Both commands use the exact same fixed data split, generated with split seed
2024 unless an original split is supplied. The original class-stratified
approximately 80/10/10 train/validation/test rule is retained. The training seed
controls initialization, shuffling and augmentation, not the data split.

To reproduce an existing experiment's exact split, append
`--reference-dir PATH_TO_ORIGINAL_RESULTS` to either command. The reference
directory must contain the original `manifest.json` and `split.json`; record
order, classes and training settings are checked before reuse. Use the same
reference in both modes for a matched comparison. If the original split is not
provided, the generated split is reproducible but is not independently verified
against a historical run.

Defaults (unchanged): 40 epochs, batch size 4, 4 workers, learning rate 2e-4,
160×128 event representation, 10 temporal bins, alpha_f=0.875, alpha_e=0.293,
V_E=50, COCO-pretrained detector. The supplied detector has its native
320–426-pixel resizing configuration. The Full encoder uses exponential
decays, independent zero states for each spatial pixel/sample, and
scipy.ndimage.gaussian_filter1d (order=1, reflect boundary mode) on scales
1, 2, 3. It retains the centered signal, polarity-weighted coefficient sum,
sign gate and continuous third channel of the original detection experiment.
This is not a substitution with PyWavelets gaus1.

Both modes automatically resume from valid checkpoints or skip completed
seeds. Reissue the same command after interruption. Use a fresh output folder
for a different protocol. If pretrained weights cannot be downloaded or loaded
from the local torchvision cache, `--no-pretrained` trains from scratch and
changes the protocol.

## Results

Each mode saves its own protocol and fixed split, shared feature cache,
and a seed-specific Full directory:

```text
results_full_5seeds/
  revision_protocol.json
  split.json
  feature_cache/
  seed_2024/full/last.pt
  seed_2024/full/best.pt
  seed_2024/full/test_metrics.json
  ...
  per_seed_metrics_percent.csv
  mean_std_percent.csv
  mean_std_percent.json
```

The best checkpoint is selected by validation COCO mAP; the test set is
evaluated with the same original COCO bounding-box metric functions:
mAP@[.50:.95], AP50, AP75, AR100. The individual JSON results are fractions,
and aggregate CSV accuracy metrics are percentages. Timing is milliseconds
per sample, including data-loading and inference time, excluding COCO metric
calculation. Five-seed summaries use sample standard deviation (n−1).
Incomplete runs do not receive a mean/std summary; single-seed std is left
blank (not zero).

## Checks

```bash
python -m unittest discover -s tests -v
```

The lightweight tests check encoding, cache and summary behavior on synthetic
data without needing model weights. Full training requires the real dataset
and a compatible PyTorch/torchvision/pycocotools runtime.
