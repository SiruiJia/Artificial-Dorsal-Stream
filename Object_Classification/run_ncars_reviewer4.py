"""TPAMI reviewer #4 N-CARS revision, based on uploaded ACDF and original classifier.
Official test split, zero CCNN state per independent pixel, full sample-order verification.
Original DAT decoding, scalar recurrence, gaus1 1..3, threshold and classifier retained.
Binary LabelBinarizer is expanded to two columns so ORIGINAL target argmax is valid.
--legacy-labels preserves the literal one-column label behavior for diagnostic only.
Run: python run_ncars_reviewer4.py all
Requires numpy, pywavelets, opencv-python, torch, torchvision, pretrainedmodels,
scikit-learn, tqdm.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
import random
import statistics
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pywt

DEFAULT_ROOT = r"D:\sirui\LRDR\dataset\Prophesee_Dataset_n_cars"
CLASSES = {"background": 0, "car": 1}
EXPECTED = {"train/background": 7482, "train/car": 7940,
            "test/background": 4211, "test/car": 4396}
AF, AE, VE = .1, 1., 50.
STEPS = 30
SCALES = np.arange(1, 4)
CONFIG = {"af": AF, "ae": AE, "ve": VE, "steps": STEPS,
          "scales": SCALES.tolist(), "wavelet": "gaus1", "threshold": 0,
          "polarity": "-1/+1", "crop": "legacy_x_below_100",
          "padding": "repeat_final_polarity", "truncation": "first_30",
          "state": "independent_zero_state_per_pixel", "format": "jpg_quality95",
          "decoder": "original_ACDF_contiguous_reads", "discard_last_event": True}
URL = "https://github.com/chenyu0193/ACDF/blob/main/Datasets/N-CAR.py"


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def check_or_write(path, data):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != data:
            raise RuntimeError(f"Protocol changed: {path}. Use a new --out directory.")
    else:
        dump(path, data)


def load_atis_data(filename, flipX=0, flipY=0):
    td_data = {}

    with open(filename, 'rb') as f:
        header = []
        num_comment_lines = 0
        while True:
            pos = f.tell()
            line = f.readline().decode('utf-8', errors='ignore').strip()
            if not line.startswith('%'):
                f.seek(pos)
                break
            words = line.split()
            if len(words) > 2:
                if words[1] == 'Date' and len(words) > 3:
                    header.append((words[1], f"{words[2]} {words[3]}"))
                else:
                    header.append((words[1], words[2]))
            num_comment_lines += 1

        evType, evSize = 0, 8
        if num_comment_lines > 0:
            evType = int.from_bytes(f.read(1), byteorder='little')
            evSize = int.from_bytes(f.read(1), byteorder='little')

        bof = f.tell()
        f.seek(0, 2) 
        file_size = f.tell()
        num_events = (file_size - bof) // evSize

        f.seek(bof, 0) 
        all_ts = np.fromfile(f, dtype=np.uint32, count=num_events)
        f.seek(bof + 4, 0)
        all_addr = np.fromfile(f, dtype=np.uint32, count=num_events)

    td_data['ts'] = all_ts.astype(np.float64)

    xmask = 0x00003FFF
    ymask = 0x0FFFC000
    polmask = 0x10000000
    xshift = 0
    yshift = 14
    polshift = 28

    all_addr = np.abs(all_addr) 
    td_data['x'] = ((all_addr & xmask) >> xshift)
    td_data['y'] = ((all_addr & ymask) >> yshift)
    td_data['p'] = -1 + 2 * ((all_addr & polmask) >> polshift).astype(np.float32)
    # (np.float64)
    
    if flipX > 0:
        td_data['x'] = flipX - td_data['x']
    if flipY > 0:
        td_data['y'] = flipY - td_data['y']

    return td_data


class IndependentEncoder:
    """Original scalar recurrence; state reset before each independent pixel."""
    def __init__(self):
        self.x0 = self.y0 = self.z0 = 0
        self.exp_af = math.exp(-AF)
        self.exp_ae = math.exp(-AE)

    def encode(self, path, pixel_reverse=False):
        td_data = load_atis_data(str(path))
        num = len(td_data['x']) - 1
        x = [int(v) for v in td_data['x'][:num]]
        y = [int(v) for v in td_data['y'][:num]]
        p = [int(v) for v in td_data['p'][:num]]
        under_100 = [v for v in x if v < 100]
        if not under_100 or not y:
            raise ValueError(f"Original N-CAR.py cannot derive frame dimensions: {path}")
        width, height = max(under_100)+1, max(y)+1
        polarity_dict = {}
        cropped = 0
        for i in range(num):
            if 0 <= x[i] < width and 0 <= y[i] < height:
                pixel_idx = y[i]*width+x[i]
                polarity_dict.setdefault(pixel_idx, []).append(p[i])
            else:
                cropped += 1
        sequence = np.zeros(STEPS)
        video_real = np.zeros((3, STEPS))
        result_img = np.zeros((height, width))
        items = list(polarity_dict.items())
        if pixel_reverse:
            items.reverse()
        for pixel_idx, polarity_list in items:
            polarity_list += [polarity_list[-1]] * (STEPS-len(polarity_list))
            m, n = pixel_idx % width, pixel_idx // width
            # Reviewer #4: no state inheritance from any earlier pixel or sample.
            self.x0 = self.y0 = self.z0 = 0
            for k in range(STEPS):
                st1 = polarity_list[k]
                self.x0 = self.exp_af*self.x0+st1
                self.y0 = self.exp_ae*self.y0+VE*self.z0
                self.z0 = 1/(1+math.exp(-(self.x0-self.y0)))
                sequence[k] = self.z0
            cwtmatr, _ = pywt.cwt(sequence, np.arange(1,4), "gaus1")
            for i1 in range(cwtmatr.shape[0]):
                for j1 in range(cwtmatr.shape[1]):
                    video_real[i1,j1] = cwtmatr[i1,j1].real
            result_img[n,m] = 255 if np.sum(video_real) < 0 else 0
        return result_img.astype(np.uint8), cropped


def digest(mask):
    return hashlib.sha256(np.asarray(mask.shape, dtype="<i8").tobytes()+mask.tobytes()).hexdigest()


def discover(root, allow_partial=False):
    rows = []
    for split in ("train", "test"):
        for label in CLASSES:
            folder = root / ("n-cars_"+split) / label
            if label == "car" and not folder.is_dir():
                folder = folder.with_name("cars")
            if not folder.is_dir():
                raise FileNotFoundError(f"Missing official dataset folder: {folder}")
            files = sorted(folder.glob("*_td.dat"))
            if not files:
                raise ValueError(f"No *_td.dat files in {folder}")
            for file in files:
                stat = file.stat()
                rows.append({"key": file.relative_to(root).as_posix(),
                             "split": split, "class": label, "target": CLASSES[label],
                             "size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    counts = dict(Counter(r["split"]+"/"+r["class"] for r in rows))
    print("Official folder counts:", counts, flush=True)
    if not allow_partial and counts != EXPECTED:
        raise ValueError(f"Expected full official split {EXPECTED}; got {counts}. "
                         "Check download. --allow-partial is for smoke testing only.")
    return rows


def image_path(out, row):
    return out/"frames"/Path(row["key"]).with_suffix(".jpg")


def prepare(root, out, rows):
    import cv2
    from tqdm import tqdm
    # Cache stores exact raw mask hashes and JPEG hashes, keyed by sample path.
    index = out/"encoding_index.json"
    if index.exists():
        saved = json.loads(index.read_text(encoding="utf-8"))
        if set(saved) == {r["key"] for r in rows} and all(
            image_path(out,r).exists() and
            hashlib.sha256(image_path(out,r).read_bytes()).hexdigest()==saved[r["key"]]["jpg_sha256"]
            for r in rows):
            print("Complete independent frame cache verified.", flush=True)
            return
        index.unlink()
    saved = {}
    for split in ("train","test"):
        encoder = IndependentEncoder()
        for row in tqdm([r for r in rows if r["split"]==split], desc=f"Independent encoding {split}"):
            key=row["key"]
            mask,cropped=encoder.encode(root/key)
            dest=image_path(out,row)
            dest.parent.mkdir(parents=True,exist_ok=True)
            ok,jpg=cv2.imencode(".jpg",mask,[cv2.IMWRITE_JPEG_QUALITY,95])
            if not ok:
                raise RuntimeError(f"JPEG encoding failed: {key}")
            tmp=dest.with_suffix(".tmp")
            tmp.write_bytes(jpg.tobytes())
            os.replace(tmp,dest)
            saved[key]={"mask_sha256":digest(mask),"shape":list(mask.shape),
                        "cropped_events":cropped,
                        "jpg_sha256":hashlib.sha256(jpg.tobytes()).hexdigest()}
    dump(index,saved)
    print(f"Prepared {len(saved)} frames with independent pixel states.",flush=True)


def verify_order(root,out,rows):
    """Re-encode EVERY sample in a shuffled global order, compare exact raw masks."""
    from tqdm import tqdm
    saved=json.loads((out/"encoding_index.json").read_text(encoding="utf-8"))
    if set(saved) != {r["key"] for r in rows}:
        raise RuntimeError("Incomplete baseline cache; run prepare.")
    rng=random.Random(2024)
    shuffled=list(rows)
    rng.shuffle(shuffled)
    if len(rows)>1 and [r["key"] for r in shuffled]==[r["key"] for r in rows]:
        shuffled.reverse()
    encoder=IndependentEncoder()
    details=[]
    for row in tqdm(shuffled,desc="Re-encoding shuffled samples"):
        key=row["key"]
        mask,_=encoder.encode(root/key)
        before=saved[key]["mask_sha256"]
        after=digest(mask)
        details.append({"sample":key,"split":row["split"],"identical":before==after,
                        "baseline_sha256":before,"shuffled_sha256":after})
    mismatches=sum(not d["identical"] for d in details)
    by_split={}
    for split in ("train","test"):
        subset=[d for d in details if d["split"]==split]
        by_split[split]={"samples_checked":len(subset),
                         "identical_count":sum(d["identical"] for d in subset),
                         "mismatch_count":sum(not d["identical"] for d in subset)}
    report={"samples_checked":len(details),"total_samples":len(rows),
            "mismatch_count":mismatches,"identical_count":len(details)-mismatches,
            "passed":mismatches==0 and len(details)==len(rows),
            "sample_shuffle_seed":2024,"pixel_traversal":"original unchanged",
            "comparison":"exact SHA256 of raw uint8 mask including shape, before JPG",
            "by_split":by_split,
            "baseline_order":[r["key"] for r in rows],
            "shuffled_order":[r["key"] for r in shuffled],
            "per_sample":details}
    dump(out/"order_invariance.json",report)
    print(f"Order invariance: {report['identical_count']}/{len(details)} identical; {mismatches} mismatches.",flush=True)
    if not report["passed"]:
        raise RuntimeError("Reviewer #4 order invariance failed; investigate before training.")


def make_split(rows):
    from sklearn.model_selection import train_test_split
    official_train=[r for r in rows if r["split"]=="train"]
    # Preserve original 20% stratified validation, but only inside official train.
    tr,val=train_test_split(official_train,test_size=0.2,
                            stratify=[r["class"] for r in official_train],
                            random_state=2024)
    split={"train":[r["key"] for r in tr],"val":[r["key"] for r in val],
           "test":[r["key"] for r in rows if r["split"]=="test"]}
    assert not (set(split["train"])&set(split["val"]) or
                set(split["train"])&set(split["test"]) or
                set(split["val"])&set(split["test"]))
    return split


def set_seed(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False


def train_original(out,rows,split,args):
    import cv2
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    import pretrainedmodels
    from torch.optim.lr_scheduler import ReduceLROnPlateau
    from sklearn.preprocessing import LabelBinarizer
    from torchvision import transforms
    from torch.utils.data import Dataset,DataLoader
    from tqdm import tqdm

    lookup={r["key"]:r for r in rows}
    lb=LabelBinarizer()
    lb.fit([lookup[k]["class"] for k in split["train"]])
    def encode_labels(labels):
        y=lb.transform(labels)
        # Preserve the original torch.max(target,1)[1] loss and metric.
        # Only expand binary one-column LabelBinarizer into a proper one-hot pair.
        if not args.legacy_labels and y.ndim==2 and y.shape[1]==1:
            y=np.concatenate((1-y,y),axis=1)
        return y
    label_examples=encode_labels(list(lb.classes_))
    encoded_indices=label_examples.argmax(axis=1)
    collapsed=len(set(encoded_indices.tolist()))!=len(lb.classes_)
    print("Class order:",lb.classes_.tolist(),flush=True)
    print("Target labels:",label_examples.tolist(),flush=True)
    print("Original argmax formula targets:",encoded_indices.tolist(),flush=True)
    if collapsed:
        print("WARNING: original metric collapses two classes; legacy score is INVALID as classification accuracy.",flush=True)

    class ImageDataset(Dataset):
        def __init__(self,keys):
            self.items=[lookup[k] for k in keys]
            self.y=encode_labels([r["class"] for r in self.items])
            self.transforms=transforms.Compose([
                transforms.ToPILImage(),transforms.Resize((224,224)),
                transforms.ToTensor(),
                transforms.Normalize([.485,.456,.406],[.229,.224,.225])])

        def __len__(self):
            return len(self.items)

        def __getitem__(self,i):
            row=self.items[i]
            image=cv2.imread(str(image_path(out,row)))
            if image is None:
                raise RuntimeError(f"Unreadable frame {row['key']}")
            image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
            # Third return value is ONLY for auditing predictions, never used in loss.
            true_id=int(np.where(lb.classes_==row["class"])[0][0])
            return self.transforms(image),self.y[i],true_id

    class ResNet34(nn.Module):
        def __init__(self, pretrained):
            # 调用在ImagetNet上预训练的ResNet模型的权重
            super(ResNet34, self).__init__()
            if pretrained is True:
                self.model = pretrainedmodels.__dict__['resnet34'](pretrained='imagenet')
            else:
                self.model = pretrainedmodels.__dict__['resnet34'](pretrained=None)
            # 改变全连接层的输出
            self.l0 = nn.Linear(512, len(lb.classes_))
            # 设置dropout层的参数
            self.dropout = nn.Dropout2d(0.3)
        # 对在ImageNet上训练得到的ResNet模型进行微调
        def forward(self, x):
            # 得到图像数据
            batch, _, _, _ = x.shape
            x = self.model.features(x)
            x = F.adaptive_avg_pool2d(x, 1).reshape(batch, -1)
            # 在全连接层前接入Dropout层
            x = self.dropout(x)
            # 连接全连接层
            l0 = self.l0(x)
            return l0

        # 特征提取核函数
        def extract_features(self, x):
            batch, _, _, _ = x.shape
            x = self.model.features(x)
            x = F.adaptive_avg_pool2d(x, 1).reshape(batch, -1)
            return x

    class EarlyStopping:
        def __init__(self, patience=5, min_delta=0):
            """
            patience: 在验证集损失没有改善时等待的epoch数
            min_delta: 最小变化值，如果变化小于这个值则认为没有改善
            """
            self.patience = patience
            self.min_delta = min_delta
            self.counter = 0
            self.best_loss = None
            self.early_stop = False

        def __call__(self, val_loss):
            if self.best_loss is None:
                self.best_loss = val_loss
            elif self.best_loss - val_loss > self.min_delta:
                # 如果损失有改善，重置计数器
                self.best_loss = val_loss
                self.counter = 0
            elif self.best_loss - val_loss < self.min_delta:
                # 如果损失没有改善，计数器增加
                self.counter += 1
                if self.counter >= self.patience:
                    # 当计数器达到 patience 时，停止训练
                    self.early_stop = True

    device="cuda" if torch.cuda.is_available() else "cpu"
    seed=int(args.seeds)
    set_seed(seed)
    model=ResNet34(pretrained=True).to(device)
    optimizer=optim.Adam(model.parameters(),lr=1e-4)
    # Original scheduler was constructed but never stepped.
    scheduler=ReduceLROnPlateau(optimizer,mode="max",factor=.1,patience=5)
    criterion=nn.CrossEntropyLoss()
    early_stopping=EarlyStopping(patience=5,min_delta=.001)
    loaders={s:DataLoader(ImageDataset(keys),batch_size=args.batch_size,
                          shuffle=s!="test",num_workers=args.workers)
             for s,keys in split.items()}
    protocol={"seed":seed,"epochs":args.epochs,"batch_size":args.batch_size,"lr":1e-4,
              "model":"uploaded pretrainedmodels ResNet34, Dropout2d(0.3)",
              "label_binarizer":label_examples.tolist(),"argmax_targets":encoded_indices.tolist(),
              "legacy_labels_requested":args.legacy_labels,
              "legacy_metric_valid":not collapsed,"classes":lb.classes_.tolist(),
              "split_sizes":{s:len(k) for s,k in split.items()}}
    check_or_write(out/"training_protocol.json",protocol)
    dest=out/f"seed_{seed}"
    dest.mkdir(exist_ok=True)
    history=[]

    def run_epoch(loader,training):
        model.train(training)
        running_loss=0.
        correct=actual_correct=total=0
        confusion=torch.zeros((2,2),dtype=torch.long)
        with torch.set_grad_enabled(training):
            for data in tqdm(loader,desc="train" if training else "eval"):
                inputs,target=data[0].to(device),data[1].to(device)
                if training:
                    optimizer.zero_grad()
                outputs=model(inputs)
                # EXACT original classification loss and target decoding.
                loss=criterion(outputs,torch.max(target,1)[1])
                running_loss+=loss.item()
                _,predicted=torch.max(outputs.data,1)
                total+=target.size(0)
                correct+=(predicted==torch.max(target,1)[1]).sum().item()
                # Audit only: never feeds back into training or model selection.
                truth=data[2].to(device)
                actual_correct+=(predicted==truth).sum().item()
                confusion+=torch.bincount((2*truth+predicted).cpu(),minlength=4).reshape(2,2)
                if training:
                    loss.backward()
                    optimizer.step()
        return {"loss":running_loss/len(loader.dataset),"legacy_argmax_score_pct":100*correct/total,
                "legacy_metric_valid":not collapsed,"actual_folder_accuracy_pct":100*actual_correct/total,
                "samples":total,"confusion_matrix":confusion.tolist()}

    for e in range(args.epochs):
        tr=run_epoch(loaders["train"],True)
        va=run_epoch(loaders["val"],False)
        history.append({"epoch":e+1,"train":tr,"val":va})
        print(f"Epoch {e+1}: {history[-1]}",flush=True)
        early_stopping(va["loss"])
        if early_stopping.early_stop:
            break
    torch.save(model.state_dict(),dest/"last.pt")
    dump(dest/"history.json",history)
    te=run_epoch(loaders["test"],False)
    result={"seed":seed,"evaluated_epoch":len(history),**te,
            "warning":"Legacy argmax score is invalid as classification accuracy because labels collapse." if collapsed else None,
            "accuracy_pct":None if collapsed else te["actual_folder_accuracy_pct"],
            "classes":lb.classes_.tolist()}
    dump(dest/"test_metrics.json",result)
    dump(out/"summary.json",result)
    print("Original argmax score (diagnostic only if invalid): %0.3f %%" % te["legacy_argmax_score_pct"],flush=True)
    print("Actual accuracy against folder labels: %0.3f %%" % te["actual_folder_accuracy_pct"],flush=True)
    print("Actual confusion matrix:",te["confusion_matrix"],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["inspect","prepare","verify","train","all"],nargs="?",default="all")
    parser.add_argument("--data-root",type=Path,default=Path(DEFAULT_ROOT))
    parser.add_argument("--out",type=Path,default=Path("ncars_reviewer4"))
    parser.add_argument("--seeds",default="2024")
    parser.add_argument("--epochs",type=int,default=5)
    parser.add_argument("--batch-size",type=int,default=16)
    parser.add_argument("--workers",type=int,default=0)
    parser.add_argument("--legacy-labels",action="store_true",help="Diagnostic ONLY: reproduce original invalid single-column argmax labels.")
    parser.add_argument("--allow-partial",action="store_true",help="Smoke test only: not official full results")
    args=parser.parse_args()
    if args.epochs<1 or args.batch_size<1: parser.error("Invalid arguments.")
    root=args.data_root.resolve(); out=args.out.resolve(); rows=discover(root,args.allow_partial)
    if args.command=="inspect":
        for split in ("train","test"):
            encoder=IndependentEncoder()
            for label in CLASSES:
                row=next(r for r in rows if r["split"]==split and r["class"]==label)
                mask,cropped=encoder.encode(root/row["key"])
                print(row["key"],"shape",mask.shape,"cropped",cropped,"white",int((mask==255).sum()))
        return
    out.mkdir(parents=True,exist_ok=True)
    check_or_write(out/"encoding_protocol.json",{"root":str(root),"encoder":CONFIG,
        "source":URL,"code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "official_full_expected":not args.allow_partial,"records":rows})
    split=make_split(rows);check_or_write(out/"split.json",split)
    print("Fixed split:",{k:len(v) for k,v in split.items()},flush=True)
    if args.command in ("all","prepare"):prepare(root,out,rows)
    if args.command in ("all","verify"):verify_order(root,out,rows)
    if args.command in ("all","train"):
        if not (out/"encoding_index.json").exists():
            raise RuntimeError("Run prepare first.")
        report_path=out/"order_invariance.json"
        if not report_path.exists():
            raise RuntimeError("Run verify before training.")
        report=json.loads(report_path.read_text(encoding="utf-8"))
        if not report["passed"] or report["samples_checked"]!=len(rows):
            raise RuntimeError("Full order-invariance verification must pass before training.")
        train_original(out,rows,split,args)


if __name__=="__main__":
    main()
