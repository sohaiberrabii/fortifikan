"""Figs. 4, 5, 13 and 14: B-spline attenuation and the splines of the trained models with their bounds"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
import data
import kansa
import models
import quant
from kan import KANConv2d, KANLinear, bsplines

OUT = Path(__file__).parent / "out"
MODELS = {"kanmlp": "KANMLP", "lekan": "LeKAN", "cnn3": "CNN3", "cnn4": "CNN4", "reskan18": "ResKAN18"}
SMALL = {"font.family": "serif", "font.size": 9, "axes.labelsize": 10, "xtick.labelsize": 8, "ytick.labelsize": 8,
         "legend.fontsize": 8}


def cardinal(x, p=3):
    knots = np.arange(p + 2)
    bases = ((x[:, None] >= knots[:-1]) & (x[:, None] < knots[1:])).astype(float)
    for k in range(1, p + 1):
        bases = (x[:, None] - knots[:-(k + 1)]) / k * bases[:, :-1] + (knots[k + 1:] - x[:, None]) / k * bases[:, 1:]
    return bases[:, 0]

def attenuation():
    x, deltas = np.linspace(0, 4, 10000), np.linspace(0, 6, 500)
    response = [np.abs(cardinal(x) - cardinal(x + d)).mean() for d in deltas]
    with plt.rc_context(SMALL):
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        ax.plot(deltas, deltas, "--", color="#d62728", linewidth=1.2, label="Identity")
        ax.plot(deltas, response, color="#1f77b4", linewidth=1.2, label="Cardinal B-spline P=3")
        ax.set(xlabel=r"Input perturbation $\Delta x$", ylabel=r"Mean output perturbation $|\Delta y|$")
        ax.legend(framealpha=.9, edgecolor="none")
        ax.grid(True, alpha=.15, linewidth=.5)
        fig.tight_layout()
        fig.savefig(OUT / "cardinal_bspline_perturbation.pdf", bbox_inches="tight")

def kan_layers(model):
    return [m for m in model.modules() if isinstance(m, (KANLinear, KANConv2d)) and hasattr(m, "q")]

def phi(module, inputs=slice(None)):
    layer = module.kan_layer if isinstance(module, KANConv2d) else module
    scale = quant.basis_lut(layer.spline_degree)[1] * np.float32(layer.fc.weight.abs().max().item() / 127)
    w = module.q.w.float().reshape(-1, module.q.gp, module.q.w.shape[1])[inputs]
    return torch.einsum("cg,kgn->ckn", module.q.table.float(), w), scale

def spline_ranges():
    ranges = {}
    for name, label in MODELS.items():
        values = []
        for layer in models.build(name, models.MODELS[name]["checkpoint"]).modules():
            if isinstance(layer, KANLinear):
                n = layer.in_features * layer.out_features
                pick = np.random.default_rng(42).choice(n, 50000, replace=False) if n > 50000 else np.arange(n)
                x = torch.linspace(layer.grid[0].item(), layer.grid[-1].item(), 500)
                spline = bsplines(x, layer.grid, layer.spline_degree) @ layer.fc.weight.detach().reshape(n, -1)[pick].T
                values.append((spline.amax(0) - spline.amin(0)).numpy())
        values = np.concatenate(values)
        ranges[label] = values[values > 0]
        print(f"Fig. 14 {label}: median spline range {np.median(ranges[label]):.3g} over {len(values)} sampled splines")
    with plt.rc_context({"font.family": "serif", "font.size": 19, "axes.labelsize": 20, "xtick.labelsize": 18,
                         "ytick.labelsize": 20}):
        fig, ax = plt.subplots(figsize=(8, 3.2))
        parts = ax.violinplot([np.log10(v) for v in ranges.values()], widths=.7, showextrema=False)
        for body in parts["bodies"]:
            body.set(facecolor="#1f77b4", alpha=.7)
        for i, values in enumerate(ranges.values(), 1):
            ax.hlines(np.log10(np.median(values)), i - .2, i + .2, color="black", linewidth=1.5)
        ticks = range(-3, 2)
        ax.set_yticks(ticks, [f"$10^{{{t}}}$" for t in ticks])
        ax.set_xticks(range(1, len(ranges) + 1), ranges.keys())
        ax.set_ylabel("Spline dynamic\nrange", linespacing=.9)
        ax.grid(True, alpha=.15, axis="y")
        fig.tight_layout()
        fig.savefig(OUT / "spline_range_violin.pdf", bbox_inches="tight")

def phi_bounds(name, pairs, path, bit=None):
    module = kan_layers(models.load(name, device="cpu"))[0]
    q, layer = module.q, module.kan_layer if isinstance(module, KANConv2d) else module
    table, scale = phi(module)
    x, grid = q.in_scale * (np.arange(256) - q.in_zp), layer.grid.numpy()
    if bit is not None:
        images = data.test_set(name, 200)[0]
        positions = module.unfold(images[:1]).shape[-1]
        rows = np.random.default_rng(42).choice(len(images) * positions, 20, replace=False)
        inputs = torch.stack([module.unfold(images[r // positions][None])[0, :, r % positions] for r in rows])
        codes = quant.quantize(inputs, q.in_scale, q.in_zp, signed=False)
    with plt.rc_context(SMALL | {"legend.fontsize": 7}):
        fig, axes = plt.subplots(2, 2, figsize=(5.5, 4.8))
        for ax, (i, j) in zip(axes.flat, pairs):
            coeffs = q.w.reshape(-1, q.gp, q.w.shape[1])[i, :, j].int()
            lo, hi = kansa.MAX_BASIS_SUM * min(coeffs.min().item(), 0), kansa.MAX_BASIS_SUM * max(coeffs.max().item(), 0)
            ax.axvline(grid[layer.spline_degree], color="gray", linestyle=":", linewidth=.6, alpha=.5)
            ax.axvline(grid[-layer.spline_degree - 1], color="gray", linestyle=":", linewidth=.6, alpha=.5)
            ax.plot(x, table[:, i, j] * scale, color="#1f77b4", linewidth=1.2, zorder=2)
            ax.axhline(lo * scale, color="#d62728", linestyle="--", linewidth=.9, alpha=.8)
            ax.axhline(hi * scale, color="#d62728", linestyle="--", linewidth=.9, alpha=.8)
            if bit is not None:
                c = codes[:, i].long()
                golden = table[c, i, j].int()
                faulty = kansa.flip(golden, bit, 19)
                clipped = (faulty < lo) | (faulty > hi)
                ax.scatter(x[c], golden * scale, s=8, color="#1f77b4", alpha=.6, zorder=3, edgecolors="none")
                ax.scatter(x[c], faulty * scale, s=20, color="red", marker="x", linewidths=.8, alpha=.8, zorder=4)
                ax.scatter(x[c][clipped], faulty[clipped].clamp(lo, hi) * scale, s=20, color="#2ca02c", marker="^",
                           linewidths=.8, alpha=.8, zorder=5)
            ax.set(xlabel=r"$x$", ylabel=rf"$\Phi_{{{i},{j}}}(x)$")
            ax.grid(True, alpha=.15, linewidth=.5)
        handles = [Line2D([0], [0], color="#1f77b4", linewidth=1.2, label=r"$\Phi_{i,j}(x)$"),
                   Line2D([0], [0], color="#d62728", linestyle="--", linewidth=.9, label="coeff bound")]
        if bit is not None:
            handles += [Line2D([0], [0], marker="o", color="#1f77b4", linestyle="", markersize=3, label="golden"),
                        Line2D([0], [0], marker="x", color="red", linestyle="", markersize=4, label="faulty"),
                        Line2D([0], [0], marker="^", color="#2ca02c", linestyle="", markersize=4, label="clipped")]
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, -.04))
        fig.tight_layout(pad=.8, rect=(0, .06, 1, 1))
        fig.savefig(path, bbox_inches="tight")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    torch.set_grad_enabled(False)
    attenuation()
    phi_bounds("kanmlp", [(69, 49), (513, 28), (339, 54), (67, 44)], OUT / "phi_bounds_kanmlp_layer0.pdf")
    phi_bounds("reskan18", [(110, 19), (54, 3), (62, 3), (70, 59)], OUT / "phi_bounds_reskan18_layer0_fault.pdf", bit=9)
    spline_ranges()
