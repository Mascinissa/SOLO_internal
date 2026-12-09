#!/usr/bin/env python3
"""Dump TiraLib annotations for generator .cpp files into an annotations zip
(<prog>/<prog>_annotations.json), the format the autoencoder scripts read.
Run in tiramisu_env3:  source /opt/conda/bin/activate && conda activate tiramisu_env3
Usage: python dump_annotations_local.py OUT.zip GEN1.cpp [GEN2.cpp ...]   (or a .zip of <prog>/<prog>_generator.cpp)
"""
import json, os, sys, tempfile, zipfile
sys.path.insert(0, "/workspace/TiraLib")
os.environ.setdefault("TMPDIR", "/workspace/tmp")
from tiralib.config import BaseConfig
from tiralib.tiramisu import TiramisuProgram
BaseConfig.init("/workspace/TiraLib/config.yaml")
if os.environ.get("TIRALIB_WS"):                      # separate workspace per parallel shard
    os.makedirs(os.environ["TIRALIB_WS"], exist_ok=True)
    BaseConfig.base_config.workspace = os.environ["TIRALIB_WS"]

out, srcs = sys.argv[1], sys.argv[2:]
items = []  # (prog, cpp_text)
for s in srcs:
    if s.endswith(".zip"):
        with zipfile.ZipFile(s) as z:
            for n in z.namelist():
                if n.endswith("_generator.cpp"):
                    items.append((os.path.basename(n)[:-len("_generator.cpp")], z.read(n).decode()))
    else:
        items.append((os.path.basename(s)[:-len("_generator.cpp")], open(s).read()))
with zipfile.ZipFile(out, "w") as dst:
    for prog, cpp in items:
        p = None
        for attempt in range(2):                       # one retry
            try:
                with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as d:
                    f = os.path.join(d, f"{prog}_generator.cpp"); open(f, "w").write(cpp)
                    p = TiramisuProgram.from_file(f, load_annotations=True)
                break
            except Exception as e:
                print("FAIL" if attempt else "RETRY", prog, type(e).__name__, str(e)[-300:],
                      (getattr(e, "stderr", "") or "")[-1500:], flush=True)
        if p is None:
            continue
        dst.writestr(f"{prog}/{prog}_annotations.json", json.dumps(p.annotations))
        dst.writestr(f"{prog}/{prog}_generator.cpp", cpp)
        print("ok", prog, list(p.annotations["computations"]), flush=True)
