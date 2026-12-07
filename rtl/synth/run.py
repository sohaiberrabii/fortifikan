"""Synthesis of the PEs (Tables V, VI), 8x8 arrays (Tables VII, VIII) and KAT-T PEs with G = 24 (Table X)
python rtl/synth/run.py vivado|dc DESIGN... --periods NS...
"""
import argparse
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("AMARANTH_USE_YOSYS", "system")
os.environ.setdefault("YOSYS", "yowasp-yosys")

import amaranth as am
from amaranth.back import verilog

from tpu.kansa import KANSA
from tpu.pe import PE
from tpu.pe_bounded import BoundedPE

def pe_args(grid_size):
    return am.signed(8), am.signed(8), am.signed(32), 4, grid_size + 3

ARRAY_ARGS = 8, 8, 5, 3, am.signed(6), am.signed(8), am.signed(8), am.signed(32)
DESIGNS = {
    "pe":                ("PE", lambda: PE(*pe_args(5))),
    "pe_pipe":           ("PEPipe", lambda: PE(*pe_args(5), phi_pipeline=True)),
    "constant":          ("ConstBoundedPE", lambda: BoundedPE(*pe_args(5), "constant")),
    "constant_pipe":     ("ConstBoundedPEPipeMac", lambda: BoundedPE(*pe_args(5), "constant", mac_pipeline=True)),
    "coeff":             ("BoundedPE", lambda: BoundedPE(*pe_args(5), "coeff")),
    "coeff_pipe":        ("BoundedPEPipeMac", lambda: BoundedPE(*pe_args(5), "coeff", mac_pipeline=True)),
    "spline":            ("PreloadedKanBoundedPE", lambda: BoundedPE(*pe_args(5), "spline")),
    "spline_pipe":       ("PreloadedKanBoundedPEPipeMac", lambda: BoundedPE(*pe_args(5), "spline", mac_pipeline=True)),
    "array":             ("KANSA", lambda: KANSA(*ARRAY_ARGS, depth=64)),
    "array_pipe":        ("KANSAPipe", lambda: KANSA(*ARRAY_ARGS, depth=64, pipelined=True)),
    "array_shared":      ("KANSAReduce", lambda: KANSA(*ARRAY_ARGS, depth=64, shared_bounds=True)),
    "array_shared_pipe": ("KANSAReducePipe", lambda: KANSA(*ARRAY_ARGS, depth=64, shared_bounds=True, pipelined=True)),
    "pe_g24_pipe":       ("pe_g24_pipe", lambda: PE(*pe_args(24), phi_pipeline=True)),
    "spline4_g24_pipe":  ("spline4_g24_pipe", lambda: BoundedPE(*pe_args(24), "spline", mac_pipeline=True, regions=4)),
}


def synthesize(tool, name, period, out):
    run = out / tool / f"{name}_{period}ns"
    run.mkdir(parents=True, exist_ok=True)
    src = out / "verilog" / f"{name}.v"
    top = DESIGNS[name][0]
    if tool == "vivado":
        retiming = "0" if name.startswith("array") else "1"
        cmd = ["vivado", "-mode", "batch", "-source", HERE / "build_ooc.tcl", "-tclargs", name, src, top, period, retiming]
        env = os.environ
    else:
        cmd = ["dc_shell", "-f", HERE / "synth.tcl"]
        env = os.environ | {"SRC": str(src), "DESIGN": top, "PERIOD": str(period)}
    with open(run / "log.txt", "w") as log:
        subprocess.run([str(arg) for arg in cmd], cwd=run, env=env, stdout=log, stderr=subprocess.STDOUT)
    return summary(tool, run)

def summary(tool, run):
    try:
        if tool == "vivado":
            util, timing = (run / "post_impl_util.rpt").read_text(), (run / "post_impl_timing.rpt").read_text()
            luts = re.search(r"^\| Slice LUTs\s*\|\s*(\d+)", util, re.M).group(1)
            ffs = re.search(r"^\| Slice Registers\s*\|\s*(\d+)", util, re.M).group(1)
            wns = re.search(r"WNS\(ns\).*?\n.*?\n\s*(-?[\d.]+)", timing, re.S).group(1)
            return f"{luts} LUTs, {ffs} FFs, WNS {wns} ns"
        area = re.search(r"^Total cell area:\s*([\d.]+)", (run / "syn/area.txt").read_text(), re.M).group(1)
        slack = re.search(r"slack \([^)]*\)\s*(-?[\d.]+)", (run / "syn/timing.txt").read_text()).group(1)
        return f"area {area} um2, slack {slack} ns"
    except (OSError, AttributeError):
        return f"failed, see {run / 'log.txt'}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="synthesize PEs and arrays with Vivado (Artix-7) or Design Compiler (ST 28 nm)")
    parser.add_argument("tool", choices=["vivado", "dc"])
    parser.add_argument("designs", nargs="+", choices=DESIGNS)
    parser.add_argument("--periods", nargs="+", type=float, required=True, help="clock periods in ns")
    parser.add_argument("--jobs", type=int, default=8, help="parallel tool runs")
    parser.add_argument("--out", type=Path, default=HERE / "out")
    args = parser.parse_args()
    out = args.out.resolve()
    (out / "verilog").mkdir(parents=True, exist_ok=True)
    for name in args.designs:
        top, build = DESIGNS[name]
        (out / "verilog" / f"{name}.v").write_text(verilog.convert(build(), name=top, emit_src=False))
    runs = [(name, period) for period in args.periods for name in args.designs]
    with ThreadPoolExecutor(args.jobs) as pool:
        for (name, period), result in zip(runs, pool.map(lambda run: synthesize(args.tool, *run, out), runs)):
            print(f"{name} at {period} ns: {result}", flush=True)
