"""N-Caltech101 object detection: Full model, single-seed and five-seed runs.

Run ``python run.py --help``. All box coordinates are xyxy, in [0,W] x [0,H].
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **_kwargs):
        return iterable


SINGLE_SEEDS = (2024,)
MULTI_SEEDS = (2024, 2025, 2026, 2027, 2028)
CWT_SCALES = (1, 2, 3)
SENSOR_W, SENSOR_H = 240, 180


def load_events(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """ATIS N-Caltech101: each 40-bit event is x,y,p+high-t,mid-t,low-t."""
    buf = np.fromfile(path, dtype=np.uint8)
    if not len(buf) or len(buf) % 5:
        raise ValueError(f"Invalid event file length: {path}")
    b = buf.reshape(-1, 5)
    x = b[:, 0].astype(np.int32)
    y = b[:, 1].astype(np.int32)
    p = ((b[:, 2] & 128) != 0).astype(np.int8)
    t = ((b[:, 2].astype(np.int64) & 127) << 16) | (b[:, 3].astype(np.int64) << 8) | b[:, 4].astype(np.int64)
    good = (x < SENSOR_W) & (y < SENSOR_H)
    if not np.any(good):
        raise ValueError(f"No events in {SENSOR_W}x{SENSOR_H} sensor: {path}")
    return x[good], y[good], t[good], p[good]


def annotation_points(path: Path) -> np.ndarray:
    """Decode the first (rectangular) int16 boundary without assuming axis order."""
    words = np.fromfile(path, dtype="<i2")
    if len(words) < 6 or int(words[0]) != 2:
        raise ValueError(f"Invalid boundary header: {path}")
    n = int(words[1])
    if n < 2 or n > 100 or len(words) < 2 + 2 * n:
        raise ValueError(f"Invalid box boundary length: {path}")
    pts = words[2 : 2 + 2 * n].reshape(n, 2).astype(np.float32)
    # Detection only needs the first boundary. Some valid recordings contain
    # empty/malformed contour data after it; never interpret that as a bad box.
    return pts


def box_candidates(pts: np.ndarray) -> dict[str, list[float]]:
    return {order:[float(a[:,0].min()),float(a[:,1].min()),
                   float(a[:,0].max()),float(a[:,1].max())]
            for order,a in (("xy",pts),("yx",pts[:,::-1]))}


def load_box(path: Path) -> list[float]:
    """Interpret original x,y box and clip small off-sensor saccade margins."""
    candidates = box_candidates(annotation_points(path))
    raw = candidates["xy"]
    box = [max(0.0,min(float(limit),v)) for v,limit in zip(
        raw,(SENSOR_W,SENSOR_H,SENSOR_W,SENSOR_H))]
    area = max(0.0,raw[2]-raw[0])*max(0.0,raw[3]-raw[1])
    retained = max(0.0,box[2]-box[0])*max(0.0,box[3]-box[1])
    if area <= 0 or retained/area < .5 or box[2]-box[0] < 2 or box[3]-box[1] < 2:
        raise ValueError(f"Box is mostly outside the sensor or malformed: raw_xy={raw}, "
                         f"clipped_xy={box}, retained_fraction={retained/max(area,1):.3f}, file={path}")
    return box


def collect(root: Path) -> tuple[list[dict], list[str], list[dict]]:
    event_root, ann_root = root / "Caltech101", root / "Caltech101_annotations"
    if not event_root.is_dir() or not ann_root.is_dir():
        raise FileNotFoundError(f"Expected {event_root} and {ann_root}")
    classes = sorted(p.name for p in event_root.iterdir()
                     if p.is_dir() and p.name != "BACKGROUND_Google"
                     and any(p.glob("image_*.bin")))
    if len(classes) < 2:
        raise ValueError(f"Only {len(classes)} object classes found. Full dataset required for training.")
    records = []
    rejected = []
    for name in classes + (["BACKGROUND_Google"] if (event_root / "BACKGROUND_Google").is_dir() else []):
        for event in sorted((event_root / name).glob("image_*.bin")):
            ann = ann_root / name / event.name.replace("image_", "annotation_", 1)
            size = event.stat().st_size
            if size == 0 or size % 5:
                rejected.append({"event":str(event),"annotation":str(ann),
                                 "reason":f"invalid event file size {size} (must be a nonzero multiple of 5)"})
                continue
            if name != "BACKGROUND_Google" and not ann.exists():
                rejected.append({"event":str(event),"annotation":str(ann),"reason":"missing annotation"})
                continue
            try:
                box = load_box(ann) if name != "BACKGROUND_Google" else None
            except ValueError as exc:
                rejected.append({"event":str(event),"annotation":str(ann),"reason":str(exc)})
                continue
            records.append({"event":str(event.resolve()), "annotation":str(ann.resolve()) if ann.exists() and name != "BACKGROUND_Google" else None,
                            "class":name,"box":box})
    if not records:
        raise ValueError("No image_*.bin files found.")
    if len(rejected) > max(10,round(.01*(len(records)+len(rejected)))):
        raise ValueError(f"{len(rejected)} invalid/missing annotations (over 1%); first 5: {rejected[:5]}")
    present = {r["class"] for r in records}
    if set(classes)-present:
        raise ValueError(f"Object classes without a valid box: {sorted(set(classes)-present)}")
    return records, classes, rejected


def split_records(records: list[dict], seed: int) -> dict[str, list[int]]:
    by_class = defaultdict(list)
    for i, rec in enumerate(records):
        by_class[rec["class"]].append(i)
    rng = random.Random(seed)
    splits = {"train":[], "val":[], "test":[]}
    for name in sorted(by_class):
        indices = by_class[name][:]
        rng.shuffle(indices)
        n = len(indices)
        if n < 3:
            raise ValueError(f"Class {name} only has {n} samples; need at least three for train/val/test")
        nv = max(1, round(n * .1))
        nt = max(1, round(n * .1))
        splits["val"].extend(indices[:nv])
        splits["test"].extend(indices[nv:nv+nt])
        splits["train"].extend(indices[nv+nt:])
    for key in splits:
        rng.shuffle(splits[key])
    return splits


def make_bins(event_path: Path, height: int, width: int, steps: int) -> np.ndarray:
    x, y, t, p = load_events(event_path)
    # Do not subtract each sample's spatial minimum: the label uses sensor coordinates.
    gx = np.minimum((x.astype(np.int64) * width) // SENSOR_W, width - 1)
    gy = np.minimum((y.astype(np.int64) * height) // SENSOR_H, height - 1)
    t0, t1 = int(t.min()), int(t.max())
    gt = np.minimum((t - t0) * steps // max(t1 - t0 + 1, 1), steps - 1)
    a = np.zeros((steps, 2, height, width), np.float32)
    np.add.at(a, (gt, p, gy, gx), 1)
    return a


def encode(bins: np.ndarray, alpha_f: float, alpha_e: float) -> np.ndarray:
    """Full label-free three-channel event encoding; output uint8 C,H,W."""
    steps, _, height, width = bins.shape
    activity = bins.sum(axis=(0, 1))
    base = np.clip(np.log1p(activity) / np.log(24), 0, 1)
    signed = (bins[:, 1] - bins[:, 0]) / (1 + bins.sum(axis=1))
    ve = 50.0
    # Independent zero-initialized state for each spatial pixel and sample.
    u = np.zeros((height, width), np.float32)
    e = np.zeros_like(u)
    previous_y = np.zeros_like(u)
    ys = []
    for k, x in enumerate(signed):
        active = bins[k].sum(axis=0) > 0
        u_next = np.exp(-alpha_f) * u + x
        e_next = np.exp(-alpha_e) * e + ve * previous_y
        u = np.where(active, u_next, u)
        e = np.where(active, e_next, e)
        y_next = 1.0 / (1.0 + np.exp(np.clip(-(u-e), -40, 40)))
        previous_y = np.where(active, y_next, previous_y)
        ys.append(np.where(active, previous_y, 0).copy())
    signal = np.stack(ys)

    # Original Full: centered Gaussian derivative and polarity-weighted response.
    centered = signal - signal.mean(axis=0, keepdims=True)
    coeff = np.zeros_like(signal)
    for scale in CWT_SCALES:
        coeff += gaussian_filter1d(centered, sigma=scale, order=1, axis=0, mode="reflect")
    response = (coeff * signed).sum(axis=0) / (steps * len(CWT_SCALES))
    feature = (response < 0).astype(np.float32)
    polarity = np.tanh((bins[:,1] - bins[:,0]).sum(axis=0) / (1 + np.sqrt(activity)))
    polarity = (polarity + 1) / 2
    third = base * (.25 * feature + .25 * polarity + .5 * signal.mean(axis=0))
    out = np.stack((base, np.clip(feature, 0, 1), third))
    return np.rint(out * 255).astype(np.uint8)


def cache_key(rec: dict, args) -> str:
    stat = Path(rec["event"]).stat()
    payload = (rec["event"], stat.st_size, stat.st_mtime_ns, "full",
               args.height, args.width, args.steps, args.alpha_f, args.alpha_e, "encoder_v5_scale3")
    return hashlib.sha256(repr(payload).encode()).hexdigest()[:24]


def get_encoded(rec: dict, args, cache_dir: Path) -> np.ndarray:
    path = cache_dir / "full" / (cache_key(rec, args) + ".npy")
    shape = (3, args.height, args.width)
    if path.exists():
        arr = np.load(path, allow_pickle=False)
        if arr.shape == shape and arr.dtype == np.uint8:
            return arr
    bins = make_bins(Path(rec["event"]), args.height, args.width, args.steps)
    arr = encode(bins, args.alpha_f, args.alpha_e)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem + f".{os.getpid()}.tmp.npy")
    np.save(temp, arr)
    os.replace(temp, path)
    return arr


def set_seed(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def make_model(n_classes: int, pretrained: bool):
    from torchvision.models.detection import (
        FasterRCNN_MobileNet_V3_Large_FPN_Weights,
        fasterrcnn_mobilenet_v3_large_fpn,
    )
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT if pretrained else None
    model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights, weights_backbone=None,
                                              min_size=320, max_size=426,
                                              box_detections_per_img=100)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, n_classes + 1)
    return model


def box_for_model(rec: dict, width: int, height: int) -> list[float] | None:
    if rec["box"] is None:
        return None
    return [rec["box"][i] * (width / SENSOR_W if i % 2 == 0 else height / SENSOR_H) for i in range(4)]


class EventDataset:
    def __init__(self, records, indices, classes, args, cache_dir, training=False):
        self.records = records
        self.indices = indices
        self.labels = {name: i + 1 for i, name in enumerate(classes)}
        self.args, self.cache_dir = args, cache_dir
        self.training = training

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, j):
        import torch
        rec = self.records[self.indices[j]]
        # Copy because mmap-backed arrays may be read-only or shared by workers.
        arr = np.array(get_encoded(rec, self.args, self.cache_dir), copy=True)
        box = box_for_model(rec, self.args.width, self.args.height)
        if self.training and random.random() < .5:
            # Always flip the last (x) axis.
            arr = arr[..., ::-1].copy()
            if box is not None:
                box = [self.args.width-box[2],box[1],self.args.width-box[0],box[3]]
        boxes = torch.tensor([box] if box else [], dtype=torch.float32).reshape(-1,4)
        label = self.labels.get(rec["class"])
        target = {"boxes":boxes, "labels":torch.tensor([label] if label else [],dtype=torch.int64),
                  "image_id":torch.tensor(self.indices[j],dtype=torch.int64),
                  "area":((boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1])),
                  "iscrowd":torch.zeros(len(boxes),dtype=torch.int64)}
        image = torch.from_numpy(arr.copy()).float()
        image.div_(255)
        return image, target


def collate(batch):
    return tuple(zip(*batch))


def coco_gt(records, indices, classes, width, height):
    from pycocotools.coco import COCO
    ds = {"info":{"description":"N-Caltech101 single-object detection"},"licenses":[],
          "images":[],"annotations":[],
          "categories":[{"id":i+1,"name":name} for i,name in enumerate(classes)]}
    label_map = {name:i+1 for i,name in enumerate(classes)}
    for idx in indices:
        rec = records[idx]
        ds["images"].append({"id":idx,"height":height,"width":width,"file_name":rec["event"]})
        box = box_for_model(rec,width,height)
        if box is not None:
            x1,y1,x2,y2 = box
            area = (x2-x1)*(y2-y1)
            ds["annotations"].append({"id":len(ds["annotations"])+1,"image_id":idx,
                "category_id":label_map[rec["class"]],"bbox":[x1,y1,x2-x1,y2-y1],
                "area":area,"iscrowd":0,"segmentation":[]})
    obj = COCO()
    obj.dataset = ds
    obj.createIndex()
    return obj


def evaluate(model, dataset, batch_size, workers, device, classes, records, indices):
    import torch
    from torch.utils.data import DataLoader
    from pycocotools.cocoeval import COCOeval
    loader = DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=workers,
                        collate_fn=collate,pin_memory=device.type=="cuda")
    model.eval()
    predictions = []
    start = time.perf_counter()
    with torch.inference_mode():
        for images, targets in loader:
            outputs = model([x.to(device,non_blocking=True) for x in images])
            for output,target in zip(outputs,targets):
                iid = int(target["image_id"])
                for box,label,score in zip(output["boxes"].cpu().tolist(),output["labels"].cpu().tolist(),output["scores"].cpu().tolist()):
                    if label < 1 or label > len(classes):
                        continue
                    x1,y1,x2,y2 = box
                    predictions.append({"image_id":iid,"category_id":label,
                        "bbox":[x1,y1,max(0.0,x2-x1),max(0.0,y2-y1)],"score":score})
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter()-start)*1000/max(len(dataset),1)
    gt = coco_gt(records,indices,classes,dataset.args.width,dataset.args.height)
    if not predictions:
        return {"map":0.,"ap50":0.,"ap75":0.,"ar100":0.,"ms_per_sample":ms}
    dt = gt.loadRes(predictions)
    ev = COCOeval(gt,dt,"bbox")
    ev.params.imgIds = indices
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    stats = np.nan_to_num(ev.stats,nan=0.0)
    return {"map":float(max(0,stats[0])),"ap50":float(max(0,stats[1])),
            "ap75":float(max(0,stats[2])),"ar100":float(max(0,stats[8])),
            "ms_per_sample":ms}


def train_full(records, classes, split, args, device, cache_dir):
    variant = "full"
    import torch
    from torch.utils.data import DataLoader
    out = args.output_dir / variant
    out.mkdir(parents=True, exist_ok=True)
    final = out / "test_metrics.json"
    if args.resume and final.exists():
        return json.loads(final.read_text(encoding="utf8"))
    set_seed(args.seed)
    model = make_model(len(classes),not args.no_pretrained)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    train_ds = EventDataset(records,split["train"],classes,args,cache_dir,training=True)
    val_ds = EventDataset(records,split["val"],classes,args,cache_dir)
    test_ds = EventDataset(records,split["test"],classes,args,cache_dir)
    gen = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(train_ds,batch_size=args.batch_size,shuffle=True,num_workers=args.workers,
                        collate_fn=collate,generator=gen,pin_memory=device.type=="cuda")
    best, first_epoch, pending_val, pending_loss = -1., 0, False, None
    last = out / "last.pt"
    def save_last(epoch, needs_validation, train_loss):
        # Persist completed training before evaluation, which can fail independently.
        torch.save({"model":model.state_dict(),"optimizer":optimizer.state_dict(),"epoch":epoch,
                    "best_map":best,"pending_val":needs_validation,"train_loss":train_loss,
                    "loader_generator_state":gen.get_state(),
                    "python_rng":random.getstate(),"numpy_rng":np.random.get_state(),
                    "torch_rng":torch.get_rng_state(),
                    "cuda_rng":torch.cuda.get_rng_state_all() if device.type=="cuda" else None},last)
    if args.resume and last.exists():
        ckpt = torch.load(last,map_location="cpu",weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        pending_val = ckpt.get("pending_val",False)
        pending_loss = ckpt.get("train_loss")
        first_epoch = ckpt["epoch"] if pending_val else ckpt["epoch"] + 1
        best = ckpt["best_map"]
        gen.set_state(ckpt["loader_generator_state"])
        random.setstate(ckpt["python_rng"])
        np.random.set_state(ckpt["numpy_rng"])
        torch.set_rng_state(ckpt["torch_rng"])
        if device.type == "cuda" and ckpt.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
    for epoch in range(first_epoch,args.epochs):
        if pending_val:
            train_loss = pending_loss
            print(f"{variant} epoch={epoch+1}: resuming validation from last.pt",flush=True)
            pending_val = False
        else:
            model.train()
            loss_sum = 0.
            for images, targets in tqdm(loader,desc=f"{variant} {epoch+1}/{args.epochs}"):
                images = [x.to(device,non_blocking=True) for x in images]
                targets = [{k:v.to(device,non_blocking=True) for k,v in t.items()} for t in targets]
                optimizer.zero_grad(set_to_none=True)
                losses = model(images,targets)
                loss = sum(losses.values())
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss {variant}: {losses}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),10.0)
                optimizer.step()
                loss_sum += float(loss.detach())
            train_loss = loss_sum/max(len(loader),1)
            save_last(epoch,True,train_loss)
        val = evaluate(model,val_ds,args.batch_size,args.workers,device,classes,records,split["val"])
        print(f"{variant} epoch={epoch+1} loss={train_loss:.4f} val_mAP={val['map']:.4f}",flush=True)
        if val["map"] > best:
            best = val["map"]
            torch.save({"model":model.state_dict(),"epoch":epoch,"val":val},out/"best.pt")
        save_last(epoch,False,train_loss)
    if not (out/"best.pt").exists():
        raise RuntimeError(f"No checkpoint found for {variant}")
    best_ckpt = torch.load(out/"best.pt",map_location="cpu",weights_only=False)
    model.load_state_dict(best_ckpt["model"])
    result = evaluate(model,test_ds,args.batch_size,args.workers,device,classes,records,split["test"])
    result.update({"variant":variant,"seed":args.seed,"best_epoch":best_ckpt["epoch"]+1,
                   "best_val_map":best_ckpt["val"]["map"],"test_samples":len(test_ds)})
    final.write_text(json.dumps(result,indent=2),encoding="utf8")
    return result


def inspect(args):
    root = args.data_root
    event = root/"Caltech101"/args.sample_class/f"image_{args.sample_id}.bin"
    annotation = root/"Caltech101_annotations"/args.sample_class/f"annotation_{args.sample_id}.bin"
    x,y,t,p = load_events(event)
    pts = annotation_points(annotation)
    candidates = box_candidates(pts)
    diagnostic = {"annotation_points_first_8":pts[:8].tolist(),
                  "box_candidates_xyxy":candidates,
                  "event_range_xy":[[int(x.min()),int(x.max())],[int(y.min()),int(y.max())]]}
    try:
        box = load_box(annotation)
        diagnostic["selected_box_xyxy"] = box
        diagnostic["selected_order"] = "xy"
        raw = candidates["xy"]
        diagnostic["retained_box_area_fraction"] = round(
            (box[2]-box[0])*(box[3]-box[1])/((raw[2]-raw[0])*(raw[3]-raw[1])),4)
    except ValueError as exc:
        box = None
        diagnostic["annotation_error"] = str(exc)
    canvas = np.zeros((SENSOR_H,SENSOR_W,3),np.uint8)
    canvas[y[p==0],x[p==0],0] = 255
    canvas[y[p==1],x[p==1],1] = 255
    img = Image.fromarray(canvas).resize((SENSOR_W*3,SENSOR_H*3))
    if box is not None:
        ImageDraw.Draw(img).rectangle(tuple(z*3 for z in box),outline="yellow",width=3)
    out = Path("inspection.png").resolve()
    img.save(out)
    diagnostic.update({"event_file":str(event),"annotation_file":str(annotation),
                       "events":len(x),"timestamp_range_us":[int(t.min()),int(t.max())],
                       "visualization":str(out)})
    if box is not None:
        try:
            records,classes,rejected = collect(root)
            counts = defaultdict(int)
            for r in records: counts[r["class"]] += 1
            diagnostic.update({"total_examples":len(records),"object_classes":len(classes),
                               "per_class_counts":dict(counts),"rejected_annotations":rejected[:20],
                               "rejected_annotations_count":len(rejected)})
        except (ValueError,FileNotFoundError) as exc:
            diagnostic["dataset_error"] = str(exc)
    print(json.dumps(diagnostic,indent=2,ensure_ascii=False))
    if box is None:
        print("Annotation coordinate mapping remains unresolved; do not train yet. "
              "Share the box candidates and event ranges above.")


METRICS = ("map", "ap50", "ap75", "ar100")


def write_json_atomic(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf8")
    os.replace(temp, path)


def require_same_or_create(path, obj):
    if path.exists():
        if json.loads(path.read_text(encoding="utf8")) != obj:
            raise ValueError(f"Protocol differs from {path}; choose a new output directory.")
    else:
        write_json_atomic(path, obj)


def validate_split(split, count):
    if set(split) != {"train", "val", "test"}:
        raise ValueError("Split must contain train, val, test.")
    flat = [i for name in ("train", "val", "test") for i in split[name]]
    if any(not split[name] for name in split) or any(type(i) is not int for i in flat):
        raise ValueError("Invalid empty split or non-integer index.")
    if len(flat) != count or set(flat) != set(range(count)):
        raise ValueError("Split must partition all records exactly once.")


def write_full_summary(root, seeds):
    import statistics
    rows = []
    for seed in seeds:
        path = root / f"seed_{seed}" / "full" / "test_metrics.json"
        if not path.exists():
            continue
        row = json.loads(path.read_text(encoding="utf8"))
        if row["seed"] != seed or row["variant"] != "full":
            raise ValueError(f"Unexpected result identity: {path}")
        for metric in METRICS:
            if not math.isfinite(row[metric]) or not 0 <= row[metric] <= 1:
                raise ValueError(f"Invalid {metric}: {path}")
        rows.append({"variant":"full", "VE":50.0, "seed":seed,
                     "best_epoch":row["best_epoch"],
                     **{m:100*row[m] for m in METRICS},
                     "ms_per_sample":row["ms_per_sample"], "test_samples":row["test_samples"]})
    columns = ["variant", "VE", "seed", "best_epoch", *METRICS, "ms_per_sample", "test_samples"]
    with (root/"per_seed_metrics_percent.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=columns); w.writeheader(); w.writerows(rows)
    entry = {"variant":"full", "VE":50.0, "n":len(rows),
             "planned_n":len(seeds), "complete":len(rows)==len(seeds)}
    if rows and len({row["test_samples"] for row in rows}) != 1:
        raise ValueError("Test sample counts differ between seeds.")
    for m in (*METRICS, "ms_per_sample"):
        values = [row[m] for row in rows]
        unit = "_pct" if m in METRICS else ""
        mean = statistics.mean(values) if entry["complete"] else None
        std = statistics.stdev(values) if entry["complete"] and len(values)>1 else None
        entry[f"{m}_mean{unit}"] = mean
        entry[f"{m}_std{unit}"] = std
        entry[f"{m}_mean_std"] = (f"{mean:.2f} ± {std:.2f}" if std is not None
                                 else f"{mean:.2f}" if mean is not None else "")
    with (root/"mean_std_percent.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(entry)); w.writeheader(); w.writerow(entry)
    write_json_atomic(root/"mean_std_percent.json", [entry])
    print(f"Completed {len(rows)}/{len(seeds)} runs; results: {root}", flush=True)


def run_experiment(args):
    import torch
    import pycocotools.coco, pycocotools.cocoeval
    seeds = list(SINGLE_SEEDS if args.command == "train" else MULTI_SEEDS)
    args.split_seed = 2024
    args.resume = True
    if min(args.epochs, args.batch_size, args.height, args.width, args.steps) < 1 or args.workers < 0:
        raise ValueError("Invalid training dimensions or schedule.")
    args.data_root = args.data_root.resolve()
    root = args.output_dir.resolve()
    records, classes, rejected = collect(args.data_root)
    if len(records)<500:
        raise ValueError("Full paired N-Caltech101 dataset required.")
    record_keys = [str(Path(r["event"]).relative_to(args.data_root)) for r in records]
    settings = {"resolution":[args.width,args.height],"steps":args.steps,"alpha_f":args.alpha_f,
                "alpha_e":args.alpha_e,"pretrained":not args.no_pretrained,"epochs":args.epochs,
                "learning_rate":args.lr,"batch_size":args.batch_size}
    split = split_records(records,args.split_seed)
    if args.reference_dir is not None:
        reference = args.reference_dir.resolve()
        original = json.loads((reference/"manifest.json").read_text(encoding="utf8"))
        # Allow Windows/Linux path separators while preserving record order.
        normalize = lambda keys: [k.replace(chr(92), "/") for k in keys]
        if normalize(original["record_keys"]) != normalize(record_keys) or original["classes"] != classes:
            raise ValueError("Original manifest and current dataset order/classes differ; cannot reuse split safely.")
        for key, value in settings.items():
            if original.get(key) != value:
                raise ValueError(f"Original {key}={original.get(key)!r}, requested={value!r}; match the original protocol.")
        split = json.loads((reference/"split.json").read_text(encoding="utf8"))
    validate_split(split,len(records))
    split_hash = hashlib.sha256(json.dumps(split,sort_keys=True).encode()).hexdigest()
    protocol = {"training_seeds":seeds,"split_seed":args.split_seed if args.reference_dir is None else None,
                "split_source":"generated" if args.reference_dir is None else str(args.reference_dir.resolve()),
                "split_sha256":split_hash,"variant":"full","VE":50.0,"cwt_scales":list(CWT_SCALES),
                "classes":classes,"record_keys":record_keys,"rejected_annotations":rejected,
                "data_root":str(args.data_root),"settings":settings,"workers":args.workers,
                "code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    root.mkdir(parents=True,exist_ok=True)
    if not (root/"revision_protocol.json").exists() and any(root.iterdir()):
        raise ValueError("Use a fresh output directory; do not mix with a different experiment.")
    require_same_or_create(root/"revision_protocol.json",protocol)
    require_same_or_create(root/"split.json",split)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device={device}; fixed splits={ {k:len(v) for k,v in split.items()} }; seeds={seeds}",flush=True)
    cache_dir = root/"feature_cache"
    for seed in seeds:
        args.seed = seed
        args.output_dir = root/f"seed_{seed}"
        args.output_dir.mkdir(parents=True,exist_ok=True)
        require_same_or_create(args.output_dir/"split.json",split)
        print(f"=== seed={seed}, full, VE=50 ===",flush=True)
        train_full(records,classes,split,args,device,cache_dir)
        write_full_summary(root,seeds)
    print("All requested Full runs completed.",flush=True)



def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    for name in ("inspect","train","multiseed"):
        p = sub.add_parser(name)
        p.add_argument("--data-root",type=Path,required=True)
        if name == "inspect":
            p.add_argument("--sample-class",default="accordion")
            p.add_argument("--sample-id",default="0001")
        else:
            p.add_argument("--output-dir",type=Path,default=Path("results_full_5seeds" if name == "multiseed" else "results_full_2024"))
            p.add_argument("--reference-dir",type=Path,help="Original results folder containing manifest.json and split.json")
            p.add_argument("--epochs",type=int,default=40)
            p.add_argument("--batch-size",type=int,default=4)
            p.add_argument("--workers",type=int,default=4)
            p.add_argument("--lr",type=float,default=2e-4)
            p.add_argument("--height",type=int,default=128)
            p.add_argument("--width",type=int,default=160)
            p.add_argument("--steps",type=int,default=10)
            p.add_argument("--alpha-f",type=float,default=0.875)
            p.add_argument("--alpha-e",type=float,default=0.293)
            p.add_argument("--no-pretrained",action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse()
    if args.command == "inspect": inspect(args)
    else: run_experiment(args)
