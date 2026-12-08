"""Persistent-fault campaigns (per fault, the correct top-1/3 images and the histogram of logit errors)"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import models
from data import test_set
from kansa import DEVICE, Fault, infer
from models import MODELS

HERE = Path(__file__).resolve().parent
CLIPPING = ("unprotected", "constant", "coeff", "spline")
FAULT_BITS = {"phi": 19, "bound_min": 16, "bound_max": 16, "multiplier": 16, "accumulator": 19}


def load(name, method):
    if method == "fat":
        return models.load(name, MODELS[name]["fat"], models.INPUTS / "calibration" / f"{name}_fat.json")
    model = models.load(name)
    if method == "ranger":
        model.ranger = json.loads((models.INPUTS / "ranger.json").read_text())[name]
    else:
        model.clip = method
    return model

def fault_sites(name, target, pes=None, sites=None):
    """(row, col, lane, bit) of every fault"""
    if sites is not None:
        return np.loadtxt(sites, delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    dim = MODELS[name]["array_dim"]
    cells = sorted(np.random.default_rng(42).permutation(dim * dim)[:pes]) if pes else range(dim * dim)
    lanes = range(4) if target == "multiplier" else [0]
    return np.array([(c // dim, c % dim, lane, bit) for c in cells for lane in lanes for bit in range(FAULT_BITS[target])])

def correct(logits, labels):
    order = np.argsort(-logits.astype(np.float32), axis=1, kind="stable")
    return [int((order[:, :k] == labels[:, None]).any(axis=1).sum()) for k in (1, 3)]

def run(model, target, sites, x, labels, out):
    model.fault = None
    clean = infer(model, x)
    result = dict(sites=sites, clean=np.array(correct(clean, labels)), correct=np.zeros((0, 2), np.int64),
                  hist=np.zeros((0, 256), np.int64))
    done = {}
    if out.exists():
        with np.load(out) as saved:
            assert np.array_equal(saved["clean"], result["clean"]), f"{out} holds another campaign, use another --out"
            saved_hists = list(saved["hist"]) or [None] * len(saved["sites"])
            done = {tuple(site): (count, hist) for site, count, hist in zip(saved["sites"], saved["correct"], saved_hists)}
        if not done.keys() <= set(map(tuple, sites)):
            out.replace(out.with_name(out.name + ".bak"))
            print(f"{out.name} held other faults, kept as {out.name}.bak", flush=True)
    counts, hists = [], []
    start = time.time()
    for i, site in enumerate(sites):
        count, hist = done.get(tuple(site), (None, None))
        if count is None:
            row, col, lane, bit = (int(v) for v in site)
            model.fault = Fault(target, row, col, bit, lane)
            logits = infer(model, x)
            count = correct(logits, labels)
            if logits.dtype == np.int8:
                hist = np.bincount(np.abs(logits.astype(np.int16) - clean).ravel(), minlength=256)
        counts.append(count)
        if hist is not None:
            hists.append(hist)
        if (i + 1) % 50 == 0 or i + 1 == len(sites):
            result.update(correct=np.array(counts), hist=np.array(hists))
            np.savez_compressed(out.with_suffix(".tmp.npz"), **result)
            out.with_suffix(".tmp.npz").replace(out)
            print(f"{out.stem}: {i + 1}/{len(sites)} faults, {time.time() - start:.0f} s", flush=True)
    model.fault = None
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=MODELS)
    p.add_argument("--method", nargs="+", choices=CLIPPING + ("fat", "ranger"), default=list(CLIPPING))
    p.add_argument("--target", nargs="+", choices=FAULT_BITS, default=["phi", "bound_min", "bound_max"],
                   help="faulty value: spline output, lower or upper clipping bound, multiplier output, or SLeNet partial sum")
    p.add_argument("--pes", type=int, help="inject into this many PEs only, drawn with seed 42")
    p.add_argument("--sites", type=Path, help="CSV file of row,col,lane,bit faults")
    p.add_argument("--out", type=Path, default=HERE.parent / "out")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    x, labels = test_set(args.model)
    x = x.to(DEVICE)
    for method in args.method:
        model = load(args.model, method)
        clean = correct(infer(model, x), labels)
        print(f"{args.model} {method}: fault-free top-1/3 correct {clean} of {len(labels)}", flush=True)
        for target in args.target:
            if target.startswith("bound") and method not in CLIPPING[1:]:
                continue
            sites = fault_sites(args.model, target, args.pes, args.sites)
            run(model, target, sites, x, labels, args.out / f"{args.model}_{method}_{target}.npz")
