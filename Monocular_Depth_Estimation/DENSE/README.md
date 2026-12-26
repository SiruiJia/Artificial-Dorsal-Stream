# DENSE monocular depth estimation (Full)

Full CCNN + Gaussian-derivative wavelet + sign threshold, followed by the
E2Depth-style recurrent U-Net. This release retains the Full branch of the
supplied experiment and revises the wavelet scales from 1–10 to 1–3.

## Data and installation

Install the dependencies in a compatible PyTorch environment:
```bash
python -m pip install -r requirements.txt
```

Use the raw events and depth arrays from the [DENSE dataset / E2Depth project](https://github.com/uzh-rpg/rpg_e2depth).
The expected dataset root contains:
```text
DENSE-data/
    train_sequence_00_town01/
    train_sequence_01_town02/
    train_sequence_02_town03/
    train_sequence_03_town04/
    train_sequence_04_town05/
    valid_sequence_00_town06/
    valid_sequence_01_town07/
    test_sequence_00_town10/
```
Each sequence contains `events/data/*.npy` and `depth/data/*.npy`. Raw events
are [timestamp, x, y, polarity], in N×4 or 4×N array layout. Precomputed
voxel-only inputs cannot be used to regenerate the CCNN features.

The supplied experiment uses 5000 training, 2000 validation and 1000 test
event/depth pairs before forming temporal windows (verify with inspect).
Each depth map is 260×346 on the supplied dataset.

## Run

Run the following from this folder. Replace the sample Windows path with
the actual dataset location:
```powershell
python experiment_depth.py inspect --data "D:\deep" --out inspection_dense
python experiment_depth.py smoke --data "D:\deep" --out runs/smoke_full_scale3 --device cuda --workers 0
python experiment_depth.py train --data "D:\deep" --out runs/dense_depth_full_scale3 --device cuda --epochs 100 --batch-size 2 --eval-batch-size 1 --workers 4 --seq-len 8 --window-stride 8 --seed 2024 --lr 0.0001 --resume
```

Inspect the generated JSON before training to verify pairing, event layout and
depth values. The smoke run trains and evaluates one epoch with limited windows.
Use `--device cpu --no-amp` for a CPU smoke run if needed. Use a separate
output folder for the formal run, as the manifest records the command and
wavelet scales. Repeat the formal command with `--resume` to continue from
the most recent checkpoint (or skip an already completed run). Do not reuse
an old scale-1–10 output directory or checkpoint.

## Preserved model and evaluation protocol

- Independent zero-initialized CCNN pixel states and 64-step repeat-last
  histories; six shared raw event-count voxel channels plus two Full channels.
- Direct decay factors 0.875 and 0.293, V_E = 50 by default. These are the
  settings of the supplied depth experiment; they are not exponentiated again.
- First Gaussian derivative computed with scipy.ndimage.gaussian_filter1d,
  order=1, nearest boundary mode. The signed coefficient sums are averaged
  across scales 1, 2, 3. Negative scores activate the sign-threshold channel.
  This operator is retained from the supplied code, not substituted with
  PyWavelets gaus1.
- Recurrent U-Net with three ConvLSTM encoders, two residual blocks, three
  decoders and a sigmoid normalized-log-depth prediction.
- Temporal windows of eight frames, Adam, scale-invariant and gradient loss,
  validation-based scheduling/early stopping, best checkpoint selected by
  validation AbsRel only.
- Depth mapping: D = 80 * exp[-3.7 * (1 - D_normalized)]. As in the supplied
  protocol, main evaluation excludes pixels clipped to the maximum depth of
  80 m. The 1000 m far plane is clipped for training.
- Metrics: AbsRel, SqRel, RMSE, RMSE-log, SILog, delta1/2/3 and MAE at
  10/20/30 m, unchanged from the supplied metric code.

Outputs: `protocol.json`, `full/last.pt`, `full/best.pt`,
`full/history.json`, `full/test.json`, `summary.csv` and the
`feature_cache/` directory. The smoke command writes `full/smoke_test.json`.
The revised cache signature records the scale configuration; use
`--no-cache` if disk capacity is limited.

The architecture is an independent E2Depth-style implementation, not a
byte-for-byte copy of E2Depth's original input/network. The Full model includes
shared raw voxel evidence in addition to the CCNN-based channels.
