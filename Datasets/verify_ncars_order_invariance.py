"""Verify exact N-CARS representation independence from sample order.

Run from repository root:
    python Datasets/verify_ncars_order_invariance.py --data-root PATH_TO_Prophesee_Dataset_n_cars

The original N-CAR.py is the source of the decoder, parameters and per-sample
encoding logic. This script extracts those statements without executing its
hard-coded directory traversal or writing JPEG files. It compares raw masks,
including their shapes, before JPEG compression. Nothing is retrained.
"""
import argparse
import ast
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pywt


EXPECTED = {
    ("train", "background"): 7482,
    ("train", "car"): 7940,
    ("test", "background"): 4211,
    ("test", "car"): 4396,
}


def sample_paths(root, allow_partial=False):
    records = []
    for split, label in EXPECTED:
        directory = root / ("n-cars_" + split) / label
        if label == "car" and not directory.is_dir():
            directory = directory.with_name("cars")
        for path in sorted(directory.glob("*_td.dat")):
            records.append((path.relative_to(root).as_posix(), split, label))
    counts = Counter((split, label) for _, split, label in records)
    if not records or (not allow_partial and counts != Counter(EXPECTED)):
        raise ValueError(f"Expected official N-CARS counts {EXPECTED}; got {dict(counts)}.")
    return records


def _assigns(node, name):
    return isinstance(node, ast.Assign) and any(
        isinstance(target, ast.Name) and target.id == name for target in node.targets
    )


def load_encoder(source_path):
    """Execute actual sample statements with one persistent namespace per pass.

    Crucially, there is no additional state reset here: the source script's
    own initialization and reset statements are responsible for independence.
    This avoids hiding a missing reset by reinitializing the encoder externally.
    """
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    decoder = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                   and n.name == "load_atis_data")
    main = next(n for n in tree.body if isinstance(n, ast.AsyncFunctionDef)
                and n.name == "my_function")
    outer_loop = next(n for n in main.body if isinstance(n, ast.For))
    setup = main.body[:main.body.index(outer_loop)]
    candidates = [
        n for n in ast.walk(outer_loop) if isinstance(n, ast.For)
        and any(_assigns(child, "td_data") for child in n.body)
        and any(_assigns(child, "frame_path") for child in n.body)
    ]
    if len(candidates) != 1:
        raise ValueError("Could not identify the original N-CARS sample loop.")
    body = candidates[0].body
    start = next(i for i, n in enumerate(body) if _assigns(n, "td_data"))
    stop = next(i for i, n in enumerate(body) if _assigns(n, "frame_path"))
    cleanup = [
        n for n in body[stop:] if isinstance(n, ast.Expr)
        and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute)
        and n.value.func.attr == "clear"
    ]

    def compile_nodes(nodes):
        return compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
                       str(source_path), "exec")

    namespace = {"np": np, "math": math, "pywt": pywt}
    exec(compile_nodes([decoder] + setup), namespace)
    process = compile_nodes(body[start:stop])
    finish = compile_nodes(cleanup)

    def encode(path):
        namespace["file1"] = [str(path)]
        namespace["j"] = 0
        exec(process, namespace)
        mask = namespace["result_img"].astype(np.uint8)
        exec(finish, namespace)
        return mask

    return encode


def mask_digest(mask):
    return hashlib.sha256(np.asarray(mask.shape, dtype="<i8").tobytes()
                          + mask.tobytes(order="C")).hexdigest()


def verify(root, output, seed=2024, allow_partial=False):
    source = Path(__file__).with_name("N-CAR.py")
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    records = sample_paths(root, allow_partial)
    baseline = {}
    encode = load_encoder(source)
    for i, (key, _, _) in enumerate(records, 1):
        baseline[key] = mask_digest(encode(root / key))
        if i % 100 == 0 or i == len(records):
            print(f"Baseline: {i}/{len(records)}", flush=True)

    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    if len(shuffled) > 1 and shuffled == records:
        shuffled.reverse()
    encode = load_encoder(source)
    details = []
    by_split = {split: {"samples_checked": 0, "identical_count": 0, "mismatch_count": 0}
                for split in ("train", "test")}
    for i, (key, split, _) in enumerate(shuffled, 1):
        before = baseline[key]
        after = mask_digest(encode(root / key))
        same = before == after
        details.append({"sample": key, "split": split, "identical": same,
                        "baseline_sha256": before, "shuffled_sha256": after})
        stats = by_split[split]
        stats["samples_checked"] += 1
        stats["identical_count"] += int(same)
        stats["mismatch_count"] += int(not same)
        if i % 100 == 0 or i == len(shuffled):
            print(f"Shuffled: {i}/{len(shuffled)}", flush=True)
    if hashlib.sha256(source.read_bytes()).hexdigest() != source_hash:
        raise RuntimeError("N-CAR.py was modified during verification.")
    mismatch = sum(not d["identical"] for d in details)
    report = {"samples_checked": len(details), "total_samples": len(records),
              "mismatch_count": mismatch, "identical_count": len(details) - mismatch,
              "passed": mismatch == 0, "official_full_dataset": not allow_partial,
              "sample_shuffle_seed": seed, "source_sha256": source_hash,
              "pixel_traversal": "original unchanged",
              "comparison": "exact SHA256 of raw uint8 mask including shape, before JPEG",
              "by_split": by_split,
              "baseline_order": [r[0] for r in records],
              "shuffled_order": [r[0] for r in shuffled], "per_sample": details}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temporary.replace(output)
    print(f"Order invariance: {report['identical_count']}/{len(details)} identical; "
          f"{mismatch} mismatches. Report: {output}", flush=True)
    return report["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("order_invariance.json"))
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--allow-partial", action="store_true",
                        help="Smoke testing only; not a full official evaluation.")
    args = parser.parse_args()
    raise SystemExit(0 if verify(args.data_root, args.output, args.seed, args.allow_partial) else 1)
