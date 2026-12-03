import numpy as np
import torch

import campaign
import kansa
import models
from data import test_set, train_set


def profile(model, images):
    kan_layer, sums = kansa.kan_layer, {}

    def observe(codes, q, m):
        acc = kansa.matmul(q.table[codes.long()].reshape(len(codes), -1), q.w)
        lo, hi = sums.get(q, (acc.min(), acc.max()))
        sums[q] = torch.minimum(lo, acc.min()), torch.maximum(hi, acc.max())
        return kan_layer(codes, q, m)

    kansa.kan_layer = observe
    kansa.infer(model, images)
    kansa.kan_layer = kan_layer
    return sums

if __name__ == "__main__":
    model = models.load("reskan18")
    for q, (lo, hi) in profile(model, train_set("reskan18", fraction=.2).to(kansa.DEVICE)).items():
        assert lo <= -kansa.MAX_BASIS_SUM * 128 and hi >= kansa.MAX_BASIS_SUM * 127, "bounds would clip fault-free values"
        q.layer_bounds = lo.int(), hi.int()
    x, labels = test_set("reskan18")
    sites = campaign.fault_sites("reskan18", "multiplier", sites=models.INPUTS / "reskan18_multiplier_sites.csv")
    out = campaign.HERE.parent / "out"
    out.mkdir(exist_ok=True)
    for clip in ("unprotected", "spline", "layer_multiplier", "layer_phi"):
        model.clip = clip
        result = campaign.run(model, "multiplier", sites, x.to(kansa.DEVICE), labels, out / f"reskan18_{clip}_multiplier.npz")
        drop = np.maximum(0, 100 * (1 - result["correct"][:, 0] / result["clean"][0]))
        print(f"{clip}: mean relative top-1 drop {drop.mean():.2f}%")
