# FortifiKAN artifact

Code and data for *FortifiKAN: Low-cost Fault Tolerance for Systolic-array KAN Hardware Accelerators through Spline Clipping* (HPCA 2027).

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sohaiberrabii/fortifikan/blob/master/colab.ipynb)

| Path | Contents |
|---|---|
| `sim/` | Bit-exact fault simulator of the KAN-SAs int8 datapath |
| `inputs/` | Inputs of the paper's campaigns: calibration ranges, Ranger ranges, SLeNet parameters, sampled fault sites |
| `results/` | Per-fault results of the paper's campaigns (`paper/`) and `report.py`, which turns them into tables and figures |
| `irradiation/` | Raw PARTREC logs (`raw.zip`) and `analyze.py` |
| `rtl/` | RTL of the PE variants and of the KAN-SAs array, with tests and synthesis |

## Setup

```
pip install -r requirements.txt
```

Extract the model checkpoints, [`fortifikan_checkpoints.tar.gz`](https://github.com/sohaiberrabii/fortifikan/releases/download/v0.1/fortifikan_checkpoints.tar.gz), at the repository root and check them with `sha256sum -c checkpoints.sha256`. MNIST and CIFAR-10 download on first use.

The RTL tests need Verilator 5 and `pip install -e "rtl[test]"`. Synthesis needs Vivado 2024.2 (FPGA) or Design Compiler with the ST 28 nm FD-SOI libraries (ASIC, not included).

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
| Tables III and IV, Figs. 11, 12, 15 and 16, Sec. V-C | `python results/report.py` |
| Table IV, Fig. 15 | `python sim/campaign.py MODEL` for `kanmlp`, `lekan`, `cnn3`, `cnn4`, `reskan18` |
| Fig. 16 | `python sim/campaign.py MODEL --method fat ranger` |
| Fig. 11, Table III | `python sim/campaign.py kanmlp --method unprotected --target multiplier --sites inputs/kanmlp_multiplier_sites.csv` |
| Fig. 12 | `python sim/campaign.py slenet --method unprotected --target accumulator` |
| Sec. V-C | `python sim/layer_bounds.py` |
| Tables V and VI | `rtl/synth/gen_verilog.py`, `rtl/synth/sweep.sh`, `rtl/synth/asic/sweep.sh`; reports in `rtl/synth/results/` |
| Tables VII and VIII | `rtl/synth/kansa/gen_verilog.py`, `rtl/synth/kansa/sweep.sh`; reports in `rtl/synth/kansa/results/` |

Campaigns write to `out/` and resume if interrupted; `--pes N` limits a campaign to N PEs. `python results/report.py --results out` rebuilds the tables and figures from your campaigns, and `--compare` checks each fault against `results/paper/`.
