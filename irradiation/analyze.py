"""Figs. 9 and 10 from the raw PARTREC logs, and the FPGA logit errors of Fig. 11 and Table III."""
import csv
import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gamma

RAW = zipfile.ZipFile(Path(__file__).parent / "raw.zip")
OUT = Path(__file__).parent / "out"
CONFIGS = {
    "mnist_kanmlp_kantpu": ("KANMLP\non KAN-SA", "#1f77b4"),
    "mnist_mlp_kantpu":    ("MLP\non KAN-SA", "#d62728"),
    "mnist_mlp_tpu":       ("MLP\non SA", "#2ca02c")
}
CATEGORIES = [
    ("All logits mismatches", "#1f77b4"),
    ("At least one misclassification", "#9467bd"),
    ("Critical (misclassification >5%)", "#ff7f0e"),
    ("Critical (misclassification >10%)", "#d62728")
]


def save(fig, path, **options):
    for suffix in (".pdf", ".png"):
        fig.savefig(path.with_suffix(suffix), dpi=150, **options)

def poisson_95(n): return gamma.ppf(.025, n), gamma.ppf(.975, n + 1)
def read(name): return np.frombuffer(RAW.read(name), dtype=np.int8).reshape(10000, -1)[:, :10].astype(np.int16)

def load(config, sessions):
    golden = read(f"golden/{config}.bin")
    events = []
    for session in sessions:
        folder = f"sessions/{session}/"
        for e in csv.DictReader(RAW.read(folder + "events.csv").decode().splitlines()):
            infrastructure_failure = bool(e["error_msg"])
            if e["event_type"] == "mismatch" and not infrastructure_failure:
                out = read(folder + e["output_file"])
                changed = (out.argmax(1) != golden.argmax(1)).mean()
                events.append((float(e["accuracy_pct"]), [(out != golden).any(), changed > 0, changed > .05, changed > .1],
                    np.bincount(np.abs(out - golden).ravel(), minlength=256)))
    return json.loads(RAW.read(f"sessions/{sessions[0]}/metadata.json"))["baseline_accuracy"], events

def plot_drops(drops):
    with plt.rc_context({"font.family": "serif", "font.size": 19, "axes.labelsize": 20, "xtick.labelsize": 18,
                         "ytick.labelsize": 20}):
        fig, ax = plt.subplots(figsize=(7.2, 3.3))
        parts = ax.violinplot(list(drops.values()), widths=.72, showextrema=True)
        for body, (_, color) in zip(parts["bodies"], CONFIGS.values()):
            body.set(facecolor=color, edgecolor="black", alpha=.7)
        for k in ("cbars", "cmins", "cmaxes"):
            parts[k].set(color="#1f77b4", linewidth=1)
        for i, d in enumerate(drops.values(), 1):
            ax.hlines(d.mean(), i - .18, i + .18, colors="black", linewidth=1.2, zorder=4)
            ax.text(i, d.mean() + 2.5, f"{d.mean():.1f}%", fontsize=18, fontweight="bold", ha="center", va="bottom")
        ax.set_xticks([1, 2, 3], [f"{label}\n($n={len(d)}$)" for (label, _), d in zip(CONFIGS.values(), drops.values())])
        ax.set(xlim=(.45, 3.55), ylim=(-3, 98), yticks=range(0, 81, 20))
        ax.set_ylabel("Relative\naccuracy drop\n(%)", linespacing=.9)
        ax.grid(True, axis="y", alpha=.15)
        fig.tight_layout(pad=.9)
        save(fig, OUT / "fpga_drop_violin.pdf")

def plot_cross_sections(sigma):
    order = ["mnist_mlp_tpu", "mnist_mlp_kantpu", "mnist_kanmlp_kantpu"]
    with plt.rc_context({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavusans",
        "font.size": 16, "pdf.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(7.38, 3.2))
        for i, (label, color) in enumerate(CATEGORIES):
            x = np.arange(3) + (i - 1.5) * .19
            ax.bar(x, [sigma[c][0][i] for c in order], .19, color=color, alpha=.7, edgecolor="black", linewidth=.8,
                label=label, zorder=3)
            ax.errorbar(x, [sigma[c][0][i] for c in order], np.transpose([sigma[c][1][:, i] for c in order]), fmt="none",
                ecolor="black", elinewidth=1, capsize=3, zorder=4)
        ax.set_yscale("log")
        ax.set(ylim=(5e-11, 1e-7), yticks=[1e-10, 1e-9, 1e-8, 1e-7])
        ax.set_xticks(range(3), ["MLP on SA", "MLP on KAN-SA", CONFIGS["mnist_kanmlp_kantpu"][0]])
        ax.tick_params(axis="y", labelsize=17)
        ax.set_ylabel(r"$\sigma[\mathrm{cm}^2]$", fontsize=22)
        ax.yaxis.grid(True, color="gray", alpha=.6, linewidth=.8, zorder=0)
        ax.legend(loc="lower left", bbox_to_anchor=(.12, 1.03), frameon=False, borderaxespad=0)
        save(fig, OUT / "cross_sections.pdf", bbox_inches="tight", pad_inches=.02)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    runs = list(csv.DictReader(RAW.read("partrec_runs.csv").decode().splitlines()))
    drops, sigma = {}, {}
    for config, (label, _) in CONFIGS.items():
        config_runs = [r for r in runs if r["configuration"] == config]
        fluence = sum(float(r["fluence_p_cm2"]) for r in config_runs)
        baseline, events = load(config, [s for r in config_runs for s in r["sessions"].split(";")])
        drops[config] = np.array([max(0., 100 * (baseline - accuracy) / baseline) for accuracy, _, _ in events])
        n = np.sum([flags for _, flags, _ in events], axis=0)
        low, high = poisson_95(n)
        sigma[config] = n / fluence, np.array([n - low, high - n]) / fluence
        print(f"{label.replace(chr(10), ' ')}: {len(events)} events, mean drop {drops[config].mean():.2f}%, "
              f"events per category {n.tolist()}, cross sections (cm2) {', '.join(f'{s:.2e}' for s in sigma[config][0])}")
        if config == "mnist_kanmlp_kantpu":
            np.savez_compressed(OUT / "fpga_logit_deltas.npz", histograms=[h for _, _, h in events])
    flux = sum(float(r["fluence_p_cm2"]) for r in runs) / sum(float(r["beam_seconds"]) for r in runs)
    print(f"average flux {flux:.3g} p/cm2/s")
    plot_drops(drops)
    plot_cross_sections(sigma)
