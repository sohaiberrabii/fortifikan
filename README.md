# FortifiKAN artifact

Code and data for *FortifiKAN: Low-cost Fault Tolerance for Systolic-array KAN Hardware Accelerators through Spline Clipping* (HPCA 2027).

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sohaiberrabii/fortifikan/blob/master/colab.ipynb)

| Path | Contents |
|---|---|
| `sim/` | Bit-exact fault simulator of the KAN-SAs int8 datapath |
| `inputs/` | Inputs of the paper's campaigns: calibration ranges, Ranger ranges, SLeNet parameters, sampled fault sites |
| `results/` | Per-fault results of the paper's campaigns (`paper/`) and `report.py`, which turns them into tables and figures |
| `irradiation/` | Raw PARTREC logs (`raw.zip`), the fluence of each configuration (`fluence.csv`) and `analyze.py` |
| `rtl/` | RTL of the PE variants and of the KAN-SAs array, with tests and synthesis |

## Setup

```
pip install -r requirements.txt
```

Extract the model checkpoints, [`fortifikan_checkpoints.tar.gz`](https://github.com/sohaiberrabii/fortifikan/releases/download/v0.1/fortifikan_checkpoints.tar.gz), at the repository root and check them with `sha256sum -c checkpoints.sha256`. MNIST and CIFAR-10 download on first use. KAT-T reads the 2,000 ImageNet validation images of `inputs/kat_tiny_images.txt` from the folder given by `IMAGENET_VAL`, flat or with one folder per class.

The RTL tests need `pip install -e "rtl[test]"`. Synthesis needs Vivado 2024.2 (FPGA) or Design Compiler with the ST 28 nm FD-SOI libraries (ASIC, not included, set `LIB` to the `.db` file), with `vivado` or `dc_shell` on the `PATH`. Synthesis runs go to `rtl/synth/out/`, and `rtl/synth/reports/` holds ours.

## Simulator

ResKAN18 in int8 on a 16 x 16 KAN-SAs array, with bit 17 of the spline output of PE (6, 3) inverted, without protection and with spline min/max bounds:

```python
import sys; sys.path.insert(0, "sim")
import kansa
import models
from data import test_set

model = models.load("reskan18")
images, labels = test_set("reskan18")
model.fault = kansa.Fault("phi", row=6, col=3, bit=17)
for clip in ("unprotected", "spline"):
    model.clip = clip
    print(clip, (kansa.infer(model, images.to(kansa.DEVICE)).argmax(1) == labels).mean())
```

## Paper results

| Result | Command |
|---|---|
| Figs. 9 and 10 | `python irradiation/analyze.py` |
| Tables III, IV and IX, Figs. 11, 12, 15 and 16, Sec. V-C | `python results/report.py` |
| Figs. 4, 5, 13 and 14 | `python results/splines.py` |
| Table I | `python results/sw_clipping_cost.py` (GPU) |
| Table IV, Fig. 15 | `python sim/campaign.py MODEL` for `kanmlp`, `lekan`, `cnn3`, `cnn4`, `reskan18` |
| Fig. 16 | `python sim/campaign.py MODEL --method fat ranger` |
| Fig. 11, Table III | `python sim/campaign.py kanmlp --method unprotected --target multiplier --sites inputs/kanmlp_multiplier_sites.csv` |
| Fig. 12 | `python sim/campaign.py slenet --method unprotected --target accumulator` |
| Sec. V-C | `python sim/layer_bounds.py` |
| Table IX | `python sim/campaign.py MODEL --method unprotected spline --target phi --sites inputs/kat_tiny_sites.csv` for `kat_tiny_fc1`, `kat_tiny_fc2`, `kat_tiny` |
| Table V | `python rtl/synth/run.py vivado pe constant coeff spline --periods 15 12 10` and `python rtl/synth/run.py vivado pe_pipe constant_pipe coeff_pipe spline_pipe --periods 10` |
| Table VI | `python rtl/synth/run.py dc pe constant coeff spline pe_pipe constant_pipe coeff_pipe spline_pipe --periods 2 0.91 0.9 0.8 0.7 0.6` |
| Table VII | `python rtl/synth/run.py vivado array array_shared array_pipe array_shared_pipe --periods 13 12 11 10` |
| Table VIII | `python rtl/synth/run.py dc array array_shared array_pipe array_shared_pipe --periods 2 1.0 0.9 0.8 0.7` |
| Table X | `python rtl/synth/run.py vivado pe_g24_pipe spline4_g24_pipe --periods 10` and `python rtl/synth/run.py dc pe_g24_pipe spline4_g24_pipe --periods 2` |

Campaigns write to `out/` and resume if interrupted, so give independent runs their own `--out`. `--pes N` limits a campaign to N PEs. `python results/report.py --results out` rebuilds the tables and figures from your campaigns, and `--compare` checks each fault against `results/paper/`.

`kat_tiny_fc1` and `kat_tiny_fc2` inject faults into the first or the second KAN layer of each KAT-T block only and clip with one spline min/max pair, and `kat_tiny` injects into both and clips with four pairs, one per region of each input. KAT-T runs attention and normalization in float32, so its results can differ slightly between GPU models. The paper's KAT-T campaigns ran on several GPUs, which classify 1,416 or 1,421 of the 2,000 images correctly without faults, and `results/paper/` keeps the fault-free count of each fault's GPU. A KAT-T fault takes about 7 s on an A40.
