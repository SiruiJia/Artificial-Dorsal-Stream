from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from torch.utils.data import Dataset

CWT_SCALES = (1, 2, 3)

SPLIT_PREFIX = {
    "train": "train_sequence_",
    "val": "valid_sequence_",
    "test": "test_sequence_",
}


def _last_integer(text: str) -> int | None:
    m = re.findall(r"(\d+)", text)
    return int(m[-1]) if m else None


@dataclass(frozen=True)
class Pair:
    event: Path
    depth: Path
    index: int


@dataclass
class DenseSequence:
    folder: Path
    split: str
    pairs: list[Pair]


def discover_sequence_dirs(root: Path, split: str) -> list[Path]:
    root = Path(root)
    prefix = SPLIT_PREFIX[split]
    seqs = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith(prefix))
    if not seqs:
        raise FileNotFoundError(
            f"No {split!r} DENSE sequences found under {root}. "
            f"Expected folders beginning with {prefix!r}."
        )
    return seqs


def _raw_event_files(seq: Path) -> list[Path]:
    preferred = seq / "events" / "data"
    if preferred.is_dir():
        files = sorted(preferred.glob("*.npy"))
        if files:
            return files

    # Conservative fallback: raw-event NPYs anywhere under events/, but never voxels.
    event_root = seq / "events"
    if event_root.is_dir():
        files = []
        for p in event_root.rglob("*.npy"):
            if "voxel" in {x.lower() for x in p.parts}:
                continue
            if "voxel" in p.as_posix().lower():
                continue
            files.append(p)
        if files:
            return sorted(files)
    return []


def _depth_files(seq: Path) -> list[Path]:
    preferred = seq / "depth" / "data"
    if preferred.is_dir():
        files = sorted(preferred.glob("*.npy"))
        if files:
            return files
    depth_root = seq / "depth"
    if depth_root.is_dir():
        files = sorted(depth_root.rglob("*.npy"))
        if files:
            return files
    return []


def pair_sequence(seq: Path, split: str) -> DenseSequence:
    event_files = _raw_event_files(seq)
    depth_files = _depth_files(seq)

    if not depth_files:
        raise FileNotFoundError(f"No depth NPY files found under {seq / 'depth'}")
    if not event_files:
        voxel_hint = list((seq / "events").rglob("*.npy"))[:3] if (seq / "events").exists() else []
        raise FileNotFoundError(
            f"No raw event NPY files found under {seq / 'events'}. "
            "The Full CCNN encoder requires raw events, not only precomputed voxel grids. "
            f"Example event-side NPYs found: {[str(x) for x in voxel_hint]}"
        )

    emap = {}
    for p in event_files:
        i = _last_integer(p.stem)
        if i is not None:
            emap[i] = p
    dmap = {}
    for p in depth_files:
        i = _last_integer(p.stem)
        if i is not None:
            dmap[i] = p

    common = sorted(set(emap) & set(dmap))
    if common:
        pairs = [Pair(emap[i], dmap[i], i) for i in common]
    elif len(event_files) == len(depth_files):
        # Fallback only when exact counts agree. inspect mode prints this situation.
        pairs = [Pair(e, d, k) for k, (e, d) in enumerate(zip(event_files, depth_files))]
    else:
        raise ValueError(
            f"Could not align events/depth in {seq}. "
            f"events={len(event_files)}, depth={len(depth_files)}, shared numeric indices=0."
        )

    if not pairs:
        raise ValueError(f"No event/depth pairs found in {seq}")
    return DenseSequence(seq, split, pairs)


def discover_sequences(root: Path, split: str) -> list[DenseSequence]:
    return [pair_sequence(p, split) for p in discover_sequence_dirs(root, split)]


def _dict_to_events(obj: dict) -> np.ndarray:
    keysets = [
        ("t", "x", "y", "p"),
        ("timestamp", "x", "y", "polarity"),
        ("timestamps", "x", "y", "polarity"),
        ("ts", "x", "y", "p"),
    ]
    for ks in keysets:
        if all(k in obj for k in ks):
            cols = [np.asarray(obj[k]).reshape(-1) for k in ks]
            n = len(cols[0])
            if not all(len(c) == n for c in cols):
                raise ValueError("Event dictionary columns have inconsistent lengths")
            return np.stack(cols, axis=1)
    raise ValueError(f"Unsupported event dictionary keys: {sorted(obj.keys())}")


def load_events(path: Path) -> np.ndarray:
    """Return float64/float32-compatible [N,4] events in official [t,x,y,p] order."""
    arr = np.load(path, allow_pickle=True)

    if isinstance(arr, np.ndarray) and arr.dtype.names:
        names = set(arr.dtype.names)
        candidates = [
            ("t", "x", "y", "p"),
            ("timestamp", "x", "y", "polarity"),
            ("ts", "x", "y", "p"),
        ]
        for ks in candidates:
            if all(k in names for k in ks):
                return np.stack([arr[k] for k in ks], axis=1)

    if isinstance(arr, np.ndarray) and arr.dtype == object and arr.shape == ():
        obj = arr.item()
        if isinstance(obj, dict):
            return _dict_to_events(obj)

    arr = np.asarray(arr)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D raw event array in {path}, got shape {arr.shape}")
    if arr.shape[1] == 4:
        out = arr
    elif arr.shape[0] == 4:
        out = arr.T
    else:
        raise ValueError(
            f"Expected raw events as [N,4] or [4,N] in {path}, got {arr.shape}. "
            "Do not point this experiment at events/voxels."
        )
    return np.asarray(out)


def normalize_event_columns(events: np.ndarray, height: int, width: int):
    """
    DENSE/E2Depth raw event convention is [timestamp, x, y, polarity].
    Returns t(float64), xy(int32), p01(int8), filtered to sensor bounds.
    """
    if len(events) == 0:
        return (
            np.empty((0,), np.float64),
            np.empty((0, 2), np.int32),
            np.empty((0,), np.int8),
        )

    ev = np.asarray(events)
    t = ev[:, 0].astype(np.float64, copy=False)
    x = ev[:, 1].astype(np.int64, copy=False)
    y = ev[:, 2].astype(np.int64, copy=False)
    p = ev[:, 3]

    ok = np.isfinite(t) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
    t, x, y, p = t[ok], x[ok], y[ok], p[ok]

    if len(t) and np.any(np.diff(t) < 0):
        order = np.argsort(t, kind="stable")
        t, x, y, p = t[order], x[order], y[order], p[order]

    unique_p = np.unique(p)
    if np.all(np.isin(unique_p, [0, 1])):
        p01 = p.astype(np.int8, copy=False)
    elif np.all(np.isin(unique_p, [-1, 1])):
        p01 = (p > 0).astype(np.int8)
    else:
        # Some simulators serialize polarity as bool or floating values close to +/-1.
        if np.all(np.isfinite(p)):
            p01 = (p > 0).astype(np.int8)
        else:
            raise ValueError(f"Unsupported polarity values: {unique_p[:20]}")

    return t, np.stack([x, y], axis=1).astype(np.int32), p01


def raw_six_channels(t, xy, p01, height: int, width: int) -> np.ndarray:
    """Three time bins x two polarities, matching the successful EVIMO2 experiment."""
    raw = np.zeros((6, height, width), dtype=np.float32)
    if len(t) == 0:
        return raw
    span = max(float(t[-1] - t[0]), 1e-12)
    bins = np.clip(((t - t[0]) * 3.0 / span).astype(np.int64), 0, 2)
    np.add.at(raw, (2 * bins + p01.astype(np.int64), xy[:, 1], xy[:, 0]), 1.0)
    return np.log1p(raw)


def _pixel_streams(xy: np.ndarray, p01: np.ndarray, height: int, width: int, steps: int):
    if len(p01) == 0:
        return np.empty((0,), np.int64), np.empty((0, steps), np.float32)
    flat = xy[:, 1].astype(np.int64) * width + xy[:, 0].astype(np.int64)
    order = np.argsort(flat, kind="stable")
    flat, pol = flat[order], p01[order]
    unique, start, length = np.unique(flat, return_index=True, return_counts=True)
    seq = np.empty((len(unique), steps), np.float32)
    for i, (begin, count) in enumerate(zip(start, length)):
        vals = pol[begin + max(0, count - steps): begin + count].astype(np.float32)
        seq[i, :len(vals)] = vals
        seq[i, len(vals):] = vals[-1]
    return unique, seq


def _trajectory(seq: np.ndarray, decay_f: float, decay_e: float, ve: float):
    """
    TPAMI parameter semantics requested by the user:
      U <- decay_f * U + stimulus
      Y <- sigmoid(U - E)
      E <- decay_e * E + VE * Y
    decay_f=0.875 and decay_e=0.293 are used DIRECTLY (no second exp()).
    """
    n, steps = seq.shape
    u = np.zeros(n, np.float32)
    e = np.zeros(n, np.float32)
    y = np.zeros(n, np.float32)
    traj = np.empty_like(seq)

    for k in range(steps):
        stimulus = seq[:, k]
        u = decay_f * u + stimulus
        z = np.clip(u - e, -60.0, 60.0)
        y = 1.0 / (1.0 + np.exp(-z))
        traj[:, k] = y
        e = decay_e * e + ve * y
    return traj


def full_channels(
    t,
    xy,
    p01,
    height: int,
    width: int,
    steps: int = 64,
    decay_f: float = 0.875,
    decay_e: float = 0.293,
    ve: float = 50.0,
) -> np.ndarray:
    """Return the two Full CCNN/wavelet/sign-threshold channels [2,H,W]."""
    out = np.zeros((2, height, width), np.float32)
    if len(p01) == 0:
        return out

    ids, seq = _pixel_streams(xy, p01, height, width, steps)
    for start in range(0, len(ids), 2048):
        stop = min(start + 2048, len(ids))
        tr = _trajectory(seq[start:stop], decay_f, decay_e, ve)

        # Signed first derivative of a Gaussian, scales 1, 2, 3.
        score = np.zeros(len(tr), np.float32)
        tr64 = tr.astype(np.float64)
        for scale in CWT_SCALES:
            coeff = gaussian_filter1d(
                tr64, scale, order=1, axis=1, mode="nearest"
            )
            score += coeff.sum(axis=1).astype(np.float32) / len(CWT_SCALES)
        feature = np.tanh(score / max(steps / 16.0, 1.0)).astype(np.float32)

        flat0 = out[0].reshape(-1)
        flat1 = out[1].reshape(-1)
        chunk_ids = ids[start:stop]
        flat0[chunk_ids] = feature
        flat1[chunk_ids] = (score < 0).astype(np.float32)

    return out


def _cache_signature(path: Path, settings: dict) -> str:
    stat = path.stat()
    payload = {
        "path": str(path.resolve()),
        "mtime_ns": stat.st_mtime_ns,
        "size": stat.st_size,
        "variant": "full",
        **settings,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:24]


def load_or_make_full_channels(
    pair: Pair,
    seq_name: str,
    height: int,
    width: int,
    steps: int,
    decay_f: float,
    decay_e: float,
    ve: float,
    cache_dir: Path | None,
):
    settings = {
        "steps": steps,
        "decay_f": decay_f,
        "decay_e": decay_e,
        "ve": ve,
        "height": height,
        "width": width,
        "impl": "paper_direct_decay_gauss_derivative_scale3_v2",
        "cwt_scales": CWT_SCALES,
    }
    cache_path = None
    if cache_dir is not None:
        sig = _cache_signature(pair.event, settings)
        cache_path = Path(cache_dir) / "full" / seq_name / f"{pair.index:010d}_{sig}.npz"
        if cache_path.exists():
            with np.load(cache_path) as z:
                return z["feature"].astype(np.float32)

    events = load_events(pair.event)
    t, xy, p01 = normalize_event_columns(events, height, width)
    feat = full_channels(
        t, xy, p01, height, width,
        steps=steps, decay_f=decay_f, decay_e=decay_e, ve=ve,
    )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_name(cache_path.name + f".{os.getpid()}.tmp.npz")
        np.savez_compressed(tmp, feature=feat.astype(np.float16))
        try:
            os.replace(tmp, cache_path)
        except FileNotFoundError:
            pass
        except PermissionError:
            if tmp.exists():
                tmp.unlink(missing_ok=True)

    return feat


def depth_to_normalized_log(depth: np.ndarray, max_depth: float, alpha: float):
    depth = np.asarray(depth, np.float32)
    valid = np.isfinite(depth) & (depth > 0)
    metric = np.zeros_like(depth, np.float32)
    minimum = max_depth * np.exp(-alpha)
    metric[valid] = np.clip(depth[valid], minimum, max_depth)
    target = np.zeros_like(depth, np.float32)
    target[valid] = 1.0 + np.log(metric[valid] / max_depth) / alpha
    target = np.clip(target, 0.0, 1.0)
    return target, metric, valid


class DenseWindowDataset(Dataset):
    """
    Windowed DENSE sequence dataset. Each item contains T consecutive official samples.
    This gives the recurrent depth network a controlled temporal unroll while never
    crossing Town/sequence boundaries.
    """
    def __init__(
        self,
        root: Path,
        split: str,
        seq_len: int,
        window_stride: int,
        steps: int,
        decay_f: float,
        decay_e: float,
        ve: float,
        max_depth: float,
        alpha: float,
        cache_dir: Path | None = None,
        train_augment: bool = False,
        seed: int = 2024,
        max_windows: int = 0,
    ):
        self.root = Path(root)
        self.split = split
        self.seq_len = seq_len
        self.steps = steps
        self.decay_f = decay_f
        self.decay_e = decay_e
        self.ve = ve
        self.max_depth = max_depth
        self.alpha = alpha
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.train_augment = train_augment
        self.seed = seed
        self.sequences = discover_sequences(self.root, split)
        self.windows = []

        for sid, seq in enumerate(self.sequences):
            n = len(seq.pairs)
            if n < seq_len:
                raise ValueError(f"{seq.folder} has only {n} pairs, less than seq_len={seq_len}")
            starts = list(range(0, n - seq_len + 1, window_stride))
            if not starts:
                starts = [0]
            for s in starts:
                self.windows.append((sid, s))

        if max_windows > 0:
            self.windows = self.windows[:max_windows]
        if not self.windows:
            raise ValueError(f"No windows constructed for split={split}")

    def __len__(self):
        return len(self.windows)

    def _load_one(self, seq: DenseSequence, pair: Pair):
        depth = np.load(pair.depth).astype(np.float32)
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        if depth.ndim != 2:
            raise ValueError(f"Depth must be HxW, got {depth.shape} in {pair.depth}")
        h, w = depth.shape

        events = load_events(pair.event)
        t, xy, p01 = normalize_event_columns(events, h, w)
        raw = raw_six_channels(t, xy, p01, h, w)

        feat = load_or_make_full_channels(
            pair, seq.folder.name, h, w,
            self.steps, self.decay_f, self.decay_e, self.ve, self.cache_dir,
        )
        x = np.concatenate([raw, feat], axis=0)
        target, metric, valid = depth_to_normalized_log(depth, self.max_depth, self.alpha)
        return x, target, metric, valid

    def __getitem__(self, idx):
        sid, start = self.windows[idx]
        seq = self.sequences[sid]
        xs, ys, ds, ms = [], [], [], []
        for pair in seq.pairs[start:start + self.seq_len]:
            x, y, d, m = self._load_one(seq, pair)
            xs.append(torch.from_numpy(x))
            ys.append(torch.from_numpy(y))
            ds.append(torch.from_numpy(d))
            ms.append(torch.from_numpy(m))

        x = torch.stack(xs)      # T,C,H,W
        y = torch.stack(ys)      # T,H,W
        d = torch.stack(ds)      # T,H,W
        m = torch.stack(ms)      # T,H,W bool

        if self.train_augment:
            # Deterministic-enough under DataLoader worker seeding; applied to whole temporal window.
            if torch.rand(()) < 0.5:
                x = torch.flip(x, dims=(-1,))
                y = torch.flip(y, dims=(-1,))
                d = torch.flip(d, dims=(-1,))
                m = torch.flip(m, dims=(-1,))

        return x.float(), y.float(), d.float(), m.bool(), sid, start


def inspect_dataset(root: Path):
    report = {}
    for split in ("train", "val", "test"):
        seq_reports = []
        for seq in discover_sequences(root, split):
            first = seq.pairs[0]
            depth = np.load(first.depth)
            events = load_events(first.event)
            h, w = depth.shape[:2]
            t, xy, p = normalize_event_columns(events, h, w)
            seq_reports.append({
                "sequence": seq.folder.name,
                "pairs": len(seq.pairs),
                "first_event_file": str(first.event),
                "first_depth_file": str(first.depth),
                "event_shape_raw": list(events.shape),
                "depth_shape": list(depth.shape),
                "event_count": int(len(events)),
                "timestamp_first_last": [float(t[0]), float(t[-1])] if len(t) else [],
                "xy_min": xy.min(axis=0).tolist() if len(xy) else [],
                "xy_max": xy.max(axis=0).tolist() if len(xy) else [],
                "polarity_values": np.unique(p).tolist() if len(p) else [],
                "depth_finite_min": float(np.nanmin(depth)) if np.isfinite(depth).any() else None,
                "depth_finite_max": float(np.nanmax(depth)) if np.isfinite(depth).any() else None,
            })
        report[split] = seq_reports
    return report
