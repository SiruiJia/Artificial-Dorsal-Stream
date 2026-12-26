from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn.functional as F


def _masked_mean(x, mask, eps=1e-8):
    w = mask.to(x.dtype)
    return (x * w).sum() / w.sum().clamp_min(eps)


def scale_invariant_loss(pred, target, mask):
    # Eq. (3) of E2Depth: mean(r^2) - mean(r)^2 over valid pixels.
    r = pred - target
    losses = []
    bt = pred.shape[0] * pred.shape[1]
    rr = r.reshape(bt, *r.shape[-2:])
    mm = mask.reshape(bt, *mask.shape[-2:])
    for i in range(bt):
        if mm[i].any():
            mean_r2 = _masked_mean(rr[i] ** 2, mm[i])
            mean_r = _masked_mean(rr[i], mm[i])
            losses.append(mean_r2 - mean_r ** 2)
    if not losses:
        return pred.sum() * 0.0
    return torch.stack(losses).mean()


def gradient_matching_loss(pred, target, mask, scales=(1, 2, 4, 8)):
    # Eq. (4): L1 gradients of the residual at four scales.
    r = pred - target
    losses = []
    bt = r.shape[0] * r.shape[1]
    rr = r.reshape(bt, *r.shape[-2:])
    mm = mask.reshape(bt, *mask.shape[-2:])

    for i in range(bt):
        for s in scales:
            rs = rr[i, ::s, ::s]
            ms = mm[i, ::s, ::s]
            if rs.shape[1] > 1:
                dx = torch.abs(rs[:, 1:] - rs[:, :-1])
                mx = ms[:, 1:] & ms[:, :-1]
                if mx.any():
                    losses.append(_masked_mean(dx, mx))
            if rs.shape[0] > 1:
                dy = torch.abs(rs[1:, :] - rs[:-1, :])
                my = ms[1:, :] & ms[:-1, :]
                if my.any():
                    losses.append(_masked_mean(dy, my))
    if not losses:
        return pred.sum() * 0.0
    return torch.stack(losses).mean()


def depth_loss(pred, target, mask, grad_weight=0.5):
    si = scale_invariant_loss(pred, target, mask)
    grad = gradient_matching_loss(pred, target, mask)
    return si + grad_weight * grad, {"si": float(si.detach()), "grad": float(grad.detach())}


def normalized_to_metric(pred_norm, max_depth=80.0, alpha=3.7):
    return max_depth * torch.exp(-alpha * (1.0 - pred_norm))


class DepthMetricAccumulator:
    """Frame-average metrics, matching the style used by the original E2Depth evaluator."""
    def __init__(self):
        self.sums = {
            "abs_rel": 0.0,
            "sq_rel": 0.0,
            "rmse": 0.0,
            "rmse_log": 0.0,
            "silog": 0.0,
            "delta1": 0.0,
            "delta2": 0.0,
            "delta3": 0.0,
            "mae10": 0.0,
            "mae20": 0.0,
            "mae30": 0.0,
        }
        self.counts = {k: 0 for k in self.sums}

    def update(self, pred_m: torch.Tensor, target_m: torch.Tensor, valid: torch.Tensor):
        # accepts B,T,H,W
        p = pred_m.detach().float().cpu().numpy()
        g = target_m.detach().float().cpu().numpy()
        m = valid.detach().cpu().numpy().astype(bool)

        frames = np.prod(p.shape[:2])
        p = p.reshape(frames, *p.shape[-2:])
        g = g.reshape(frames, *g.shape[-2:])
        m = m.reshape(frames, *m.shape[-2:])

        eps = 1e-6
        for pf, gf, mf in zip(p, g, m):
            if not np.any(mf):
                continue
            pp = np.clip(pf[mf], eps, None)
            gg = np.clip(gf[mf], eps, None)
            diff = pp - gg
            logdiff = np.log(pp) - np.log(gg)
            ratio = np.maximum(pp / gg, gg / pp)

            values = {
                "abs_rel": np.mean(np.abs(diff) / gg),
                "sq_rel": np.mean(diff ** 2 / (gg ** 2)),
                "rmse": np.sqrt(np.mean(diff ** 2)),
                "rmse_log": np.sqrt(np.mean(logdiff ** 2)),
                "silog": np.mean(logdiff ** 2) - np.mean(logdiff) ** 2,
                "delta1": np.mean(ratio <= 1.25),
                "delta2": np.mean(ratio <= 1.25 ** 2),
                "delta3": np.mean(ratio <= 1.25 ** 3),
            }
            for k, v in values.items():
                self.sums[k] += float(v)
                self.counts[k] += 1

            absdiff_full = np.abs(pf - gf)
            for limit in (10, 20, 30):
                lm = mf & (gf < limit)
                key = f"mae{limit}"
                if np.any(lm):
                    self.sums[key] += float(np.mean(absdiff_full[lm]))
                    self.counts[key] += 1

    def compute(self):
        out = {}
        for k in self.sums:
            out[k] = self.sums[k] / max(self.counts[k], 1)
        out["frames"] = int(self.counts["abs_rel"])
        return out
