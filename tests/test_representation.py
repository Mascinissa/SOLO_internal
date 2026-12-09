"""The representation pipeline rebuilds the paper's model inputs from LOOPer's own program annotations
(explrZip_benchmarks.zip), for programs whose source did not change (all except gemver / gramschmidt)."""
import os, pickle, zipfile, json, tempfile
import numpy as np, pytest, yaml
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get("SOLO_DATA_ROOT", yaml.safe_load(open(os.path.join(REPO, "configs/data.yaml")))["data_root"])
EXPL = os.path.join(ROOT, "data/explrZip_benchmarks.zip")
REF = os.path.join(ROOT, "data/progRepr_benchmarks_cameraready.pkl")
pytestmark = pytest.mark.skipif(not (os.path.exists(EXPL) and os.path.exists(REF)), reason="internal data_root not available")
PROGS = ["function_gemm_MEDIUM", "function_2mm_SMALL", "function_jacobi2d_LARGE", "function_syr2k_MINI", "function_adi_XLARGE"]

def maxdiff(a, b):
    if isinstance(a, (list, tuple)):
        assert len(a) == len(b); return max((maxdiff(x, y) for x, y in zip(a, b)), default=0.0)
    return float(np.abs(np.asarray(a, float) - np.asarray(b, float)).max()) if np.size(a) else 0.0

def test_rebuild_matches_paper_inputs():
    from solo.representation.build import build
    d = tempfile.mkdtemp(dir=os.path.join(REPO, ".test_tmp") if os.path.isdir(os.path.join(REPO, ".test_tmp")) else None)
    sub = os.path.join(d, "annot_sub.zip")
    with zipfile.ZipFile(EXPL) as z, zipfile.ZipFile(sub, "w") as o:
        for p in PROGS: o.writestr(f"{p}/{p}_explored_schedules.json", z.read(f"{p}/{p}_explored_schedules.json"))
    reprs, mapping = build(sub)
    ref = pickle.load(open(REF, "rb"))
    for p in PROGS:
        assert maxdiff(reprs[p], ref[p]) < 1e-4, p
    ts = json.load(open(os.path.join(ROOT, "data/topScheds_benchmarks_compMap_TlibRunLooperRank_PlB-OMP_autoSkewUnroll_cameraready.json")))
    for p in PROGS:
        assert mapping[p]["new_name_to_orig_name"] == ts["mapping_dict"][p]["new_name_to_orig_name"], p
