"""EVIMO2v2 event-only motion segmentation representation experiment.

Inputs are event packets ending at each ground-truth mask timestamp. See README
for the exact task/label definition and differences from published ACDF code.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset


def sequence_paths(root: Path):
    return sorted(p.parent for p in root.rglob('dataset_info.npz')
                  if (p.parent / 'dataset_mask.npz').exists()
                  and (p.parent / 'dataset_events_t.npy').exists())


def relative_key(path: Path, root: Path) -> str:
    return str(path.relative_to(root)).replace('\\', '/')


def make_split(root: Path, out: Path, seed: int = 2024):
    """Honor the official train/eval folders; hold out training scenes for val."""
    paths = sequence_paths(root)
    excluded = []
    valid = []
    for path in paths:
        seq = Sequence(path)
        if seq.samples:
            valid.append(path)
        else:
            excluded.append(alignment_diagnostics(seq))
    paths = valid
    training = [p for p in paths if 'train' in p.relative_to(root).parts]
    testing = [p for p in paths if 'eval' in p.relative_to(root).parts]
    if not training or not testing:
        raise ValueError('Expected official train/ and eval/ directories under '
                         + str(root))
    # Some official train sequences have *_dyn_test_* in their filenames.
    def scene(path):
        return path.name.split('_dyn_')[0]
    groups = sorted({scene(p) for p in training})
    rng = random.Random(seed)
    rng.shuffle(groups)
    if len(groups) < 2:
        raise ValueError('Need at least two independent training scenes for validation.')
    val_groups = set(groups[:max(1, round(.2 * len(groups)))])
    val = [p for p in training if scene(p) in val_groups]
    train = [p for p in training if p not in val]
    splits = {key: [relative_key(p, root) for p in subset]
              for key, subset in [('train', train), ('val', val), ('test', testing)]}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(splits, indent=2), encoding='utf-8')
    print(json.dumps({k: len(v) for k, v in splits.items()}, indent=2))
    if excluded:
        audit = out.with_name(out.stem + '_excluded.json')
        audit.write_text(json.dumps(excluded, indent=2), encoding='utf-8')
        print(f'Excluded {len(excluded)} sequences without aligned masks; details: {audit}')
    print('Review this split against the official sequence lists before publishing:', out)


def alignment_diagnostics(seq):
    frames = [f for f in seq.frames if f.get('id') is not None and 'ts' in f]
    match = [f for f in frames if int(f['id']) in seq.mask_ids]
    times = [float(f['ts']) for f in match]
    return {'sequence': str(seq.folder), 'events': len(seq.t),
            'mask_keys': len(seq.mask_keys), 'meta_frames': len(frames),
            'matched_mask_ids': len(match), 'valid_samples': len(seq.samples),
            'sample_mask_keys': seq.mask_keys[:3],
            'sample_meta_ids': [str(f['id']) for f in frames[:3]],
            'event_time_first_last': [float(seq.t[0]), float(seq.t[-1])]
            if len(seq.t) else [],
            'matched_mask_time_first_last': [min(times), max(times)] if times else []}


class Sequence:
    def __init__(self, folder: Path):
        self.folder = folder
        self.t = self.xy = self.p = None
        self._ensure_events()
        with np.load(folder / 'dataset_info.npz', allow_pickle=True) as info:
            self.frames = info['meta'].item()['frames']
        # Do not retain a ZipFile handle: Windows DataLoader workers use spawn
        # and cannot pickle an open NpzFile.
        with np.load(folder / 'dataset_mask.npz') as masks:
            self.mask_keys = list(masks.files)
        self.mask_ids = {}
        for name in self.mask_keys:
            match = re.fullmatch(r'mask_(\d+)', name)
            if not match:
                continue
            frame_id = int(match.group(1))
            if frame_id in self.mask_ids:
                raise ValueError(f'Duplicate numeric mask ID {frame_id} in {folder}')
            self.mask_ids[frame_id] = name
        if len(self.t) != len(self.xy) or len(self.t) != len(self.p):
            raise ValueError(f'Inconsistent event array lengths in {folder}')
        if len(self.t) and np.any(np.diff(self.t[:min(len(self.t), 5000)]) < 0):
            raise ValueError(f'Unsorted event timestamps in {folder}')
        self.samples = []
        for f in self.frames:
            fid = f.get('id')
            if fid is None:
                continue
            name = self.mask_ids.get(int(fid))
            if name is not None and len(self.t) and self.t[0] <= f['ts'] <= self.t[-1]:
                self.samples.append((float(f['ts']), name))

    def _ensure_events(self):
        if self.t is None:
            self.t = np.load(self.folder / 'dataset_events_t.npy', mmap_mode='r').reshape(-1)
            self.xy = np.load(self.folder / 'dataset_events_xy.npy', mmap_mode='r')
            self.p = np.load(self.folder / 'dataset_events_p.npy', mmap_mode='r').reshape(-1)

    def __getstate__(self):
        # Keep the Windows spawn transfer small; each worker reopens the mmap.
        state = self.__dict__.copy()
        state['t'] = state['xy'] = state['p'] = None
        return state

    def get(self, index: int, window: float):
        self._ensure_events()
        timestamp, name = self.samples[index]
        start = int(np.searchsorted(self.t, timestamp - window, side='left'))
        stop = int(np.searchsorted(self.t, timestamp, side='left'))
        with np.load(self.folder / 'dataset_mask.npz') as masks:
            mask = masks[name]
        xy = np.asarray(self.xy[start:stop], dtype=np.int32)
        p = np.asarray(self.p[start:stop], dtype=np.int8)
        t = np.asarray(self.t[start:stop], dtype=np.float64)
        return xy, p, t, mask


def inspect(root: Path, out: Path, window: float):
    paths = sequence_paths(root)
    if not paths:
        raise ValueError('No EVIMO2v2 sequence found under ' + str(root))
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for folder in paths:
        seq = Sequence(folder)
        row = {'sequence': relative_key(folder, root), 'frames': len(seq.samples),
               'polarity_values': np.unique(seq.p[:min(len(seq.p), 100000)]).tolist()}
        if not seq.samples:
            row['alignment_diagnostics'] = alignment_diagnostics(seq)
        if seq.samples:
            xy, p, t, mask = seq.get(len(seq.samples)//2, window)
            row['mask_ids_times_1000'] = np.unique(mask).tolist()[:60]
            row['event_count_sample'] = len(t)
            if len(summary) < 8:
                height, width = mask.shape
                img = np.zeros((height, width, 3), dtype=np.uint8)
                if len(xy):
                    ok = ((xy[:, 0] >= 0) & (xy[:, 0] < width)
                          & (xy[:, 1] >= 0) & (xy[:, 1] < height))
                    img[xy[ok, 1], xy[ok, 0], 0] = 255
                img[mask > 0, 1] = 160
                Image.fromarray(img).save(out / (folder.name + '.png'))
        summary.append(row)
    (out / 'inspection.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('Wrote', out / 'inspection.json', 'and sample overlays')
    empty = [row for row in summary if row['frames'] == 0]
    if empty:
        print(f'WARNING: {len(empty)}/{len(summary)} sequences have zero aligned masks; '
              'first diagnostic:', json.dumps(empty[0]['alignment_diagnostics']))
    if len(empty) == len(summary):
        raise ValueError('No aligned mask samples in any sequence. See the '
                         'event/mask time and ID diagnostics above before training.')


def event_input(xy, p, t, height, width, polarity_invert=False):
    ok = ((xy[:, 0] >= 0) & (xy[:, 0] < width) &
          (xy[:, 1] >= 0) & (xy[:, 1] < height))
    xy, p, t = xy[ok], p[ok], t[ok]
    if len(p) and not np.isin(p, [0, 1]).all():
        raise ValueError(f'Expected EVIMO2v2 polarity 0/1, found {np.unique(p)}')
    if polarity_invert:
        p = 1 - p
    return xy, p, t
