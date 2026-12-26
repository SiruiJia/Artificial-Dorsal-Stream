from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from dense_data import CWT_SCALES, DenseWindowDataset, inspect_dataset
from losses_metrics import DepthMetricAccumulator, depth_loss, normalized_to_metric
from models import DepthFullModel


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_torch_save(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def make_loader(dataset, batch_size, workers, shuffle, seed, device):
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=False,
        persistent_workers=False,
        generator=gen if shuffle else None,
        drop_last=False,
    )


@torch.no_grad()
def evaluate(model, loader, device, max_depth, alpha, amp):
    model.eval()
    metrics = DepthMetricAccumulator()
    loss_sum = 0.0
    batches = 0
    start = time.perf_counter()

    for x, y, metric_depth, valid, _, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        metric_depth = metric_depth.to(device, non_blocking=True)
        valid = valid.to(device, non_blocking=True)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
            enabled=amp and device.type == "cuda",
        ):
            pred = model(x)
            loss, _ = depth_loss(pred, y, valid)

        pred_m = normalized_to_metric(pred.float(), max_depth=max_depth, alpha=alpha)
        # Match the official E2Depth DENSE evaluator: GT is first clipped to
        # clip_distance=80 m, and pixels equal to that maximum are excluded
        # from the main metrics. The raw DENSE files use 1000 m as the far plane,
        # so after clipping those pixels become exactly 80 m.
        eval_valid = valid & (metric_depth > 0) & (metric_depth < max_depth)
        metrics.update(pred_m, metric_depth, eval_valid)
        loss_sum += float(loss)
        batches += 1

    result = metrics.compute()
    result["loss"] = loss_sum / max(batches, 1)
    result["seconds"] = round(time.perf_counter() - start, 3)
    return result


def build_dataset(args, split, smoke=False):
    max_windows = 0
    if smoke:
        max_windows = {
            "train": args.smoke_train_windows,
            "val": args.smoke_eval_windows,
            "test": args.smoke_eval_windows,
        }[split]
    cache = None if args.no_cache else Path(args.out) / "feature_cache"
    return DenseWindowDataset(
        root=args.data,
        split=split,
        seq_len=args.seq_len,
        window_stride=args.window_stride,
        steps=args.steps,
        decay_f=args.decay_f,
        decay_e=args.decay_e,
        ve=args.ve,
        max_depth=args.max_depth,
        alpha=args.reg_factor,
        cache_dir=cache,
        train_augment=(split == "train" and not args.no_augment),
        seed=args.seed,
        max_windows=max_windows,
    )


def protocol_dict(args):
    return {
        "data": str(Path(args.data).resolve()),
        "variant": "full",
        "cwt_scales": list(CWT_SCALES),
        "command": args.command,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seq_len": args.seq_len,
        "window_stride": args.window_stride,
        "steps": args.steps,
        "decay_f": args.decay_f,
        "decay_e": args.decay_e,
        "ve": args.ve,
        "max_depth": args.max_depth,
        "reg_factor": args.reg_factor,
        "base_channels": args.base_channels,
        "grad_weight": 0.5,
        "amp": args.amp,
        "augment": not args.no_augment,
        "implementation": "paper-direct-decay / six-shared-raw-plus-two-full / e2depth-style-v1 / scales-1-3",
    }


def train_full(args, device, smoke=False):
    variant = "full"
    dest = Path(args.out) / variant
    dest.mkdir(parents=True, exist_ok=True)
    test_json = dest / "test.json"
    if args.resume and test_json.exists() and not smoke:
        print(f"[{variant}] already complete; loading {test_json}", flush=True)
        return json.loads(test_json.read_text(encoding="utf-8"))

    seed_all(args.seed)
    model = DepthFullModel(base_channels=args.base_channels).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(2, args.lr_patience)
    )
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")

    train_ds = build_dataset(args, "train", smoke)
    val_ds = build_dataset(args, "val", smoke)
    test_ds = build_dataset(args, "test", smoke)
    train_loader = make_loader(train_ds, args.batch_size, args.workers, True, args.seed, device)
    val_loader = make_loader(val_ds, args.eval_batch_size, args.workers, False, args.seed, device)
    test_loader = make_loader(test_ds, args.eval_batch_size, args.workers, False, args.seed, device)

    last = dest / "last.pt"
    best_path = dest / "best.pt"
    first_epoch = 0
    best_abs_rel = float("inf")
    bad_epochs = 0

    if args.resume and last.exists() and not smoke:
        ckpt = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        if "scaler" in ckpt and ckpt["scaler"] is not None:
            scaler.load_state_dict(ckpt["scaler"])
        first_epoch = ckpt["epoch"] + 1
        best_abs_rel = ckpt["best_abs_rel"]
        bad_epochs = ckpt.get("bad_epochs", 0)
        print(f"[{variant}] resume at epoch {first_epoch + 1}", flush=True)

    # if args.resume and not smoke and bad_epochs >= args.patience and best_path.exists():
    #     print(
    #         f"[{variant}] early stopping was already reached; "
    #         f"skip further training and evaluate best.pt",
    #         flush=True,
    # )
    # first_epoch = args.epochs

    epochs = 1 if smoke else args.epochs
    history = []
    for epoch in range(first_epoch, epochs):
        model.train()
        running = 0.0
        running_si = 0.0
        running_grad = 0.0
        batches = 0
        t0 = time.perf_counter()

        for bidx, (x, y, _, valid, _, _) in enumerate(train_loader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            valid = valid.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
                enabled=args.amp and device.type == "cuda",
            ):
                pred = model(x)
                loss, parts = depth_loss(pred, y, valid, grad_weight=0.5)

            if not torch.isfinite(loss):
                raise FloatingPointError(f"{variant}: non-finite loss at epoch {epoch+1} batch {bidx+1}")

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            running += float(loss.detach())
            running_si += parts["si"]
            running_grad += parts["grad"]
            batches += 1

            if (bidx + 1) % args.log_interval == 0:
                print(
                    f"[{variant}] epoch {epoch+1}/{epochs} "
                    f"batch {bidx+1}/{len(train_loader)} loss={running/batches:.5f}",
                    flush=True,
                )

        train_loss = running / max(batches, 1)
        val = evaluate(
            model, val_loader, device,
            max_depth=args.max_depth, alpha=args.reg_factor, amp=args.amp
        )
        scheduler.step(val["abs_rel"])
        lr = optimizer.param_groups[0]["lr"]

        row = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_si": running_si / max(batches, 1),
            "train_grad": running_grad / max(batches, 1),
            "val_abs_rel": val["abs_rel"],
            "val_rmse": val["rmse"],
            "val_rmse_log": val["rmse_log"],
            "val_delta1": val["delta1"],
            "lr": lr,
            "seconds": round(time.perf_counter() - t0, 3),
        }
        history.append(row)
        print(
            f"[{variant}] epoch {epoch+1}: train={train_loss:.5f} "
            f"val AbsRel={val['abs_rel']:.4f} RMSElog={val['rmse_log']:.4f} "
            f"d1={val['delta1']:.4f} lr={lr:.2e}",
            flush=True,
        )

        improved = val["abs_rel"] < best_abs_rel
        if improved:
            best_abs_rel = val["abs_rel"]
            bad_epochs = 0
            atomic_torch_save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "val": val,
                    "variant": variant,
                },
                best_path,
            )
        else:
            bad_epochs += 1

        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler.is_enabled() else None,
            "epoch": epoch,
            "best_abs_rel": best_abs_rel,
            "bad_epochs": bad_epochs,
            "variant": variant,
        }
        atomic_torch_save(state, last)
        save_json(history, dest / "history.json")

        if not smoke and bad_epochs >= args.patience:
            print(f"[{variant}] early stopping after {bad_epochs} non-improving epochs", flush=True)
            break

    if not best_path.exists():
        # Smoke or pathological no-evaluation case.
        atomic_torch_save(
            {"model": model.state_dict(), "epoch": 0, "val": {}, "variant": variant},
            best_path,
        )

    best = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best["model"])
    test = evaluate(
        model, test_loader, device,
        max_depth=args.max_depth, alpha=args.reg_factor, amp=args.amp
    )

    report = {
        "variant": variant,
        "seed": args.seed,
        "best_epoch": int(best.get("epoch", 0)) + 1,
        "best_val": best.get("val", {}),
        "test": test,
    }
    save_json(report, dest / ("smoke_test.json" if smoke else "test.json"))
    return report


def write_summary(out: Path):
    rows = []
    for variant in ("full",):
        fp = out / variant / "test.json"
        if not fp.exists():
            continue
        r = json.loads(fp.read_text(encoding="utf-8"))
        t = r["test"]
        rows.append({
            "variant": variant,
            "seed": r["seed"],
            "best_epoch": r["best_epoch"],
            "abs_rel": t["abs_rel"],
            "sq_rel": t["sq_rel"],
            "rmse": t["rmse"],
            "rmse_log": t["rmse_log"],
            "silog": t["silog"],
            "delta1": t["delta1"],
            "delta2": t["delta2"],
            "delta3": t["delta3"],
            "mae10": t["mae10"],
            "mae20": t["mae20"],
            "mae30": t["mae30"],
            "frames": t["frames"],
        })
    if rows:
        with (out / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


def parse_args():
    p = argparse.ArgumentParser(
        description="Full CCNN/CWT/LPF model for DENSE monocular depth."
    )
    p.add_argument("command", choices=("inspect", "smoke", "train"))
    p.add_argument("--data", type=Path, required=True, help=r"DENSE root, e.g. D:\deep")
    p.add_argument("--out", type=Path, default=Path("runs/dense_depth_full_scale3"))
    p.add_argument("--seed", type=int, default=2024)

    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=2, help="number of temporal windows per GPU batch")
    p.add_argument("--eval-batch-size", type=int, default=1)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--lr-patience", type=int, default=5)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--log-interval", type=int, default=25)

    p.add_argument("--seq-len", type=int, default=8)
    p.add_argument("--window-stride", type=int, default=8)
    p.add_argument("--steps", type=int, default=64)

    # Paper-parameter semantics requested by user: direct factors, never exponentiated again.
    p.add_argument("--decay-f", type=float, default=0.875)
    p.add_argument("--decay-e", type=float, default=0.293)
    p.add_argument("--ve", type=float, default=50.0)

    # E2Depth original mapping: Dmax=80m, alpha=3.7.
    p.add_argument("--max-depth", type=float, default=80.0)
    p.add_argument("--reg-factor", type=float, default=3.7)
    p.add_argument("--base-channels", type=int, default=32)

    p.add_argument("--amp", action="store_true", default=True)
    p.add_argument("--no-amp", action="store_false", dest="amp")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    p.add_argument("--smoke-train-windows", type=int, default=8)
    p.add_argument("--smoke-eval-windows", type=int, default=4)
    return p.parse_args()


def main():
    args = parse_args()
    if args.command == "inspect":
        report = inspect_dataset(args.data)
        args.out.mkdir(parents=True, exist_ok=True)
        save_json(report, args.out / "inspection.json")
        print(json.dumps(report, indent=2))
        print(f"\nSaved: {args.out / 'inspection.json'}")
        return

    args.out.mkdir(parents=True, exist_ok=True)
    protocol = protocol_dict(args)
    protocol_path = args.out / "protocol.json"
    if protocol_path.exists():
        old = json.loads(protocol_path.read_text(encoding="utf-8"))
        if old != protocol:
            raise ValueError(
                "Training protocol differs from existing output directory. "
                "Use a new --out folder or restore the original settings."
            )
    else:
        if any(args.out.iterdir()):
            raise ValueError("Existing output has no protocol; choose a fresh --out")
        save_json(protocol, protocol_path)

    device = torch.device(args.device)
    if device.type == "cuda":
        print("CUDA:", torch.cuda.get_device_name(device), flush=True)
        torch.backends.cudnn.benchmark = True

    smoke = args.command == "smoke"
    print("\n===== full =====", flush=True)
    train_full(args, device, smoke=smoke)
    if not smoke:
        write_summary(args.out)

    if smoke:
        print("\nSmoke run completed. Use a NEW --out folder for the formal train run.", flush=True)
    else:
        print(f"\nSummary: {args.out / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
