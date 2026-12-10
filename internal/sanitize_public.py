#!/usr/bin/env python3
"""Remove machine-specific paths from the public export (run by make_public.sh on the exported tree, never here).

- results/**/*.json.gz: evaluator comments carry tracebacks with the lab's absolute paths; each such path is replaced
  by <path>/<file name>. Only the "comment" strings change; the scoring never reads them, and the rejection-cause
  classification (paper/feasibility.py) reads the messages, not the paths. make_public.sh re-checks every paper number.
- checkpoints/**/*.pt: the stored training config (paths of the lab's data) is replaced by its machine-independent
  parts (model and training settings); the weights ("model_state") are untouched.
    python internal/sanitize_public.py EXPORTED_TREE
"""
import glob, gzip, json, os, re, sys
import torch

LAB = re.compile(r"(?:/scratch/mm12191|/home/mm12191|/workspace)(?:/[^\s\"'\\:,)]+)+")
scrub = lambda s: LAB.sub(lambda m: "<path>/" + m.group(0).rstrip("/").split("/")[-1], s)


def walk(o):
    if isinstance(o, dict): return {k: walk(v) for k, v in o.items()}
    if isinstance(o, list): return [walk(v) for v in o]
    return scrub(o) if isinstance(o, str) else o


def main(root):
    n = 0
    for f in glob.glob(f"{root}/results/**/*.json.gz", recursive=True):
        d = json.load(gzip.open(f, "rt")); d2 = walk(d)
        if d2 != d:
            with gzip.open(f, "wt") as g: json.dump(d2, g)
            n += 1
    print(f"results: scrubbed {n} files")
    for f in glob.glob(f"{root}/checkpoints/**/*.pt", recursive=True):
        ck = torch.load(f, map_location="cpu", weights_only=False)
        if isinstance(ck, dict) and "config" in ck:
            c = ck["config"]
            ck["config"] = {k: c[k] for k in ("model", "training") if k in c}
            ck["config"] = walk(ck["config"])
            torch.save(ck, f); print(f"checkpoint: kept model/training config only in {os.path.relpath(f, root)}")


if __name__ == "__main__":
    main(sys.argv[1])
