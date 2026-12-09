#!/usr/bin/env python3
"""Run ON THE CLUSTER (needs the cluster TiraLib + Tiramisu). Dumps TiraLib program annotations for the
current (executed) versions of gemver and gramschmidt, plus 2 unchanged kernels used to validate the
local representation pipeline. Output: annotations_benchmarks_changed.zip next to this script, laid out as
<prog>/<prog>_annotations.json (the format programAE_utils.load_annotations_from_zip reads).

Usage (cluster, in the env the relay uses):
  python dump_annotations_cluster.py
"""
import json, os, sys, tempfile, zipfile
TIRALIB = "/scratch/mm12191/Tiralib_PlBnchHrnss_OMP/TiraLib/"
CPPS_ZIP = "/scratch/mm12191/verbose-enigma/data/cppsZip_benchmarksPlBH.zip"
SIZES = ["MINI", "SMALL", "MEDIUM", "LARGE", "XLARGE"]
PROGS = [f"function_{k}_{s}" for k in ("gemver", "gramschmidt") for s in SIZES] + \
        ["function_gemm_MEDIUM", "function_2mm_SMALL"]          # unchanged: validation only

sys.path.insert(1, TIRALIB)
from tiralib.config import BaseConfig
from tiralib.tiramisu import TiramisuProgram
BaseConfig.init(config_yaml=f"{TIRALIB}/config.yaml")

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "annotations_benchmarks_changed.zip")
with zipfile.ZipFile(CPPS_ZIP) as src, zipfile.ZipFile(out, "w") as dst:
    for p in PROGS:
        cpp = src.read(f"{p}/{p}_generator.cpp").decode()
        dst.writestr(f"{p}/{p}_generator.cpp", cpp)       # keep the exact source used
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, f"{p}_generator.cpp")
            open(f, "w").write(cpp)
            prog = TiramisuProgram.from_file(f, load_annotations=True)
        dst.writestr(f"{p}/{p}_annotations.json", json.dumps(prog.annotations))
        print("ok", p, list(prog.annotations["computations"].keys()))
print("wrote", out)
