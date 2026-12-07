"""Tables III, IV and IX, Figs. 11, 12, 15 and 16 and the Sec. V numbers, from per-fault results"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np
from scipy.stats import gaussian_kde


REPO = Path(__file__).resolve().parents[1]
OUT = Path(__file__).parent / "out"
PAPER = Path(__file__).parent / "paper"
MODELS = {"kanmlp": "KANMLP", "lekan": "LeKAN", "cnn3": "CNN3", "cnn4": "CNN4", "reskan18": "ResKAN18"}
PE_AREA_UM2 = {"unprotected": 1779.043241, "constant": 1785.734444, "coeff": 2029.392045, "spline": 2029.392045}
STYLE = {"unprotected": ("Unprotected", "#d62728"), "constant": ("Const. bound", "#ff7f0e"),
         "coeff": ("Coeff. bound", "#1f77b4"), "spline": ("Spl. bound", "#2ca02c"), "fat": ("FAT", "#1f77b4"),
         "ranger": ("Ranger", "#9467bd")}

def load(results, name):
    z = np.load(results / f"{name}.npz" if (results / f"{name}.npz").exists() else PAPER / f"{name}.npz")
    return np.maximum(0, 100 * (z["clean"] - z["correct"]) / z["clean"]), z["hist"]

def faults(results, model, method):
    phi = load(results, f"{model}_{method}_phi")[0]
    if method not in ("constant", "coeff", "spline"):
        return phi, np.full(len(phi), 1 / len(phi))
    q = (PE_AREA_UM2[method] - PE_AREA_UM2["unprotected"]) / PE_AREA_UM2[method]
    bounds = np.concatenate([load(results, f"{model}_{method}_bound_{side}")[0] for side in ("min", "max")])
    return np.concatenate([phi, bounds]), np.r_[np.full(len(phi), (1 - q) / len(phi)), np.full(len(bounds), q / len(bounds))]

def table_iv(results):
    print("Table IV, Max Avg drop (%): unprotected, then PE only and PE + protection for constant, coeff, spline")
    for model, label in MODELS.items():
        u = load(results, f"{model}_unprotected_phi")[0][:, 0]
        row = [u.max(), u.mean()]
        for method in ("constant", "coeff", "spline"):
            phi = load(results, f"{model}_{method}_phi")[0][:, 0]
            drop, w = faults(results, model, method)
            row += [phi.max(), phi.mean(), drop[:, 0].max(), np.average(drop[:, 0], weights=w)]
        print(f"{label:9s}" + "".join(f"{v:7.2f}" for v in row))
    for method in ("unprotected", "spline"):
        drop, w = faults(results, "reskan18", method)
        print(f"ResKAN18 {method}: P(drop >= 80%) = {100 * w[drop[:, 0] >= 80].sum():.2f}%")

def table_ix(results):
    print("Table IX, KAT-T, Max Avg drop (%): bound pairs, unprotected, Spline Min/Max")
    for model, pairs, label in (("kat_tiny_fc1", 1, "First layer of each block"), ("kat_tiny_fc2", 1, "Second layer of each block"),
                                ("kat_tiny", 4, "Both layers")):
        drops = [load(results, f"{model}_{m}_phi")[0][:, 0] for m in ("unprotected", "spline")]
        print(f"{label:27s}{pairs:2d}" + "".join(f"{v:8.2f}" for d in drops for v in (d.max(), d.mean())))

def violins(results, methods, path, height):
    with plt.rc_context({"font.family": "serif", "font.size": 19, "axes.labelsize": 20, "xtick.labelsize": 20,
        "ytick.labelsize": 20, "legend.fontsize": 18}):

        fig, ax = plt.subplots(figsize=(10.5, height))
        labels, top = [], 0
        for i, model in enumerate(MODELS):
            for j, method in enumerate(methods):
                drop, w = faults(results, model, method)
                x, color = i * (len(methods) + 1) + j, STYLE[method][1]
                mean, top3 = np.average(drop, weights=w, axis=0)
                if np.ptp(drop[:, 0]) == 0:
                    ax.hlines(drop[0, 0], x - .3125, x + .3125, color=color, linewidth=2)
                else:
                    y = np.linspace(0, max(.5, drop[:, 0].max()), 256)
                    d = gaussian_kde(drop[:, 0], weights=w)(y)
                    ax.fill_betweenx(y, x - d / d.max() * .3125, x + d / d.max() * .3125, facecolor=color,
                                     edgecolor="black", linewidth=.4, alpha=.7)
                ax.hlines([drop[:, 0].min(), drop[:, 0].max()], x - .205, x + .205, color="black", linewidth=.8, zorder=4)
                ax.hlines(mean, x - .27, x + .27, color="black", linewidth=1.5, zorder=5)
                labels.append((x, mean, f"{mean:.2f} ({top3:.2f})"))
                top = max(top, drop[:, 0].max())
        for x, mean, text in labels:
            ax.text(x + .31, mean + .01 * top, text, fontsize=18, rotation=90, ha="left", va="bottom", zorder=6)
        n = len(methods)
        ax.set_xticks([i * (n + 1) + (n - 1) / 2 for i in range(len(MODELS))], MODELS.values())
        ax.set(xlim=(-.75, (len(MODELS) - 1) * (n + 1) + n - .25), ylabel="Relative accuracy drop (%)")
        ax.set_ylim(bottom=0)
        ax.legend(handles=[Patch(facecolor=STYLE[m][1], alpha=.7, label=STYLE[m][0]) for m in methods],
                  loc="lower left", bbox_to_anchor=(0, 1.01, 1, .08), ncol=n, mode="expand", borderaxespad=0,
                  handlelength=1)
        ax.grid(True, alpha=.15, axis="y")
        fig.tight_layout(rect=(0, 0, 1, .9))
        fig.savefig(path, bbox_inches="tight", pad_inches=.12)

def slenet_lekan(results):
    drops = {"SLeNet": load(results, "slenet_unprotected_accumulator")[0][:, 0],
             "LeKAN": load(results, "lekan_unprotected_phi")[0][:, 0]}
    print("Fig. 12, mean relative top-1 drop: " + ", ".join(f"{k} {v.mean():.2f}%" for k, v in drops.items()))
    with plt.rc_context({"font.family": "serif", "font.size": 19, "axes.labelsize": 20, "xtick.labelsize": 20,
                         "ytick.labelsize": 20}):
        fig, ax = plt.subplots(figsize=(6.7, 3.2))
        span = max(max(v.max() for v in drops.values()) - min(v.min() for v in drops.values()), 1)
        for x, values in zip((0, 1.35), drops.values()):
            body = ax.violinplot(values, positions=[x], widths=.625, showextrema=False)["bodies"][0]
            body.set(facecolor="#d62728", alpha=.7)
            ax.hlines([values.min(), values.max()], x - .205, x + .205, colors="black", linewidth=.8, zorder=4)
            ax.hlines(values.mean(), x - .27, x + .27, colors="black", linewidth=1.5, zorder=5)
            ax.text(x + .31, values.mean() + .01 * span, f"{values.mean():.1f}", fontsize=18, rotation=90,
                    ha="left", va="bottom", zorder=6)
        ax.set_xticks([0, 1.35], drops.keys())
        ax.set_xlim(-.45, 2.1)
        ax.set_ylabel("Relative\naccuracy drop\n(%)", linespacing=.9)
        ax.grid(True, alpha=.15, axis="y")
        fig.tight_layout()
        fig.savefig(OUT / "slenet_lekan_unprotected_violin_drop.pdf", bbox_inches="tight")

def fault_models(results):
    hists = {"FPGA": np.load(REPO / "irradiation/out/fpga_logit_deltas.npz")["histograms"],
             "Phi": load(results, "kanmlp_unprotected_phi")[1], "Multiplier": load(results, "kanmlp_unprotected_multiplier")[1]}
    nonzero = {k: h.sum(0)[1:] for k, h in hists.items()}
    density = {k: np.r_[0, e] / e.sum() for k, e in nonzero.items()}
    print("Table III, absolute logit error: 99th percentile, maximum, KS distance to FPGA")
    for k, p in density.items():
        ks = np.abs(p.cumsum() - density["FPGA"].cumsum()).max()
        print(f"{k:11s}{np.searchsorted(p.cumsum(), .99):5d}{np.flatnonzero(p)[-1]:5d}" + (f"   {ks:.4f}" if ks else ""))
    with plt.rc_context({"font.family": "serif", "font.size": 15, "axes.labelsize": 16, "xtick.labelsize": 15,
                         "ytick.labelsize": 15, "legend.fontsize": 13, "pdf.fonttype": 42}):
        position = None
        for name in ("Phi", "Multiplier"):
            fig, ax = plt.subplots(figsize=(5.5, 2.7))
            ax.bar(range(256), density["FPGA"], width=1, alpha=.6, color="#1f77b4", label=f"FPGA ({len(hists['FPGA'])} events)")
            ax.bar(range(256), density[name], width=1, alpha=.6, color="#d62728", label=f"Simulation ({len(hists[name])} faults)")
            ax.set_yscale("log")
            ax.set(xlabel=r"$|\Delta|$ logit", ylabel="Density", xlim=(-.5, 253), ylim=(1e-9, 20),
                   xticks=range(0, 251, 50), yticks=[1e-9, 1e-6, 1e-3, 1])
            ax.yaxis.set_minor_locator(LogLocator(base=10, subs="auto"))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.legend(loc="upper right")
            if position is None:
                fig.tight_layout()
                position = ax.get_position().bounds
            ax.set_position(position)
            fig.savefig(OUT / f"fault_delta_histogram_{name.lower()}_15x15.pdf")

def compare(results):
    for path in sorted(results.glob("*.npz")):
        new, ref = np.load(path), np.load(PAPER / path.name)
        row = {tuple(site): i for i, site in enumerate(ref["sites"])}
        known = [i for i, site in enumerate(new["sites"]) if tuple(site) in row]
        expected = ref["correct"][[row[tuple(new["sites"][i])] for i in known]]
        same = (new["correct"][known, :expected.shape[1]] == expected).all(axis=1)
        print(f"{path.stem}: {same.sum()} of {len(same)} faults match the reference counts")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=PAPER, help="per-fault results; missing ones are read from results/paper/")
    p.add_argument("--compare", action="store_true", help="count the faults whose results match the reference")
    args = p.parse_args()
    results = args.results
    if args.compare:
        compare(results)
    else:
        OUT.mkdir(exist_ok=True)
        table_iv(results)
        violins(results, ("unprotected", "constant", "coeff", "spline"), OUT / "violin_drop_weighted_full_campaigns.pdf", 5.4)
        violins(results, ("unprotected", "fat", "ranger", "constant", "spline"),
                OUT / "unprotected_fat_ranger_clipping_full_campaigns.pdf", 6.2)
        for model in MODELS:
            print(f"Fig. 16 {MODELS[model]}: " + ", ".join(
                f"{m} {np.average(faults(results, model, m)[0][:, 0], weights=faults(results, model, m)[1]):.2f}%"
                for m in ("unprotected", "fat", "ranger", "constant", "spline")))
        slenet_lekan(results)
        print("Sec. V-C, ResKAN18 multiplier faults, mean relative top-1 drop: " + ", ".join(
            f"{clip} {load(results, f'reskan18_{clip}_multiplier')[0][:, 0].mean():.2f}%"
            for clip in ("unprotected", "layer_multiplier", "layer_phi", "spline")))
        fault_models(results)
        table_ix(results)
