"""The stage-2 data builders reproduce the exact training inputs of the paper's runs.

Reference files (the inputs of the paper runs foldin_l1_s0..s6), in the data release under stage2/reference/:
targets.json (anchors), candidates.json (legal candidates), candidates_with_illegal.json (legal + illegal). Needs the
data release (data_root); ~1 min (+ the illegal
step, which scores ~210k candidates with the stage-1 model: ~minutes on GPU, longer on CPU -> marked slow).
Run: pytest tests/test_stage2_data.py [-m slow]"""
import json, os, subprocess, sys, tempfile
import pytest, yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DCFG = yaml.safe_load(open(os.path.join(REPO, "configs/data.yaml")))
ROOT = os.path.join(REPO, os.environ.get("SOLO_DATA_ROOT", DCFG["data_root"]))
P = lambda rel: os.path.join(ROOT, rel)
M = {k: P(v) for k, v in DCFG["stage2_measurements"].items()}
REF = {"anchor_targets": P("stage2/reference/anchor_targets.json"), "legal_set": P("stage2/reference/legal_set.json"),
       "legal_and_rejected_sets": P("stage2/reference/legal_and_rejected_sets.json")}
pytestmark = pytest.mark.skipif(not all(os.path.exists(f) for f in [*M.values(), *REF.values()]),
                                reason="data release (data_root) not available")
OUT = tempfile.mkdtemp(prefix="solo_test_", dir=os.environ.get("SOLO_TMP") or os.makedirs(os.path.join(REPO, ".test_tmp"), exist_ok=True) or os.path.join(REPO, ".test_tmp"))


@pytest.fixture(scope="module", autouse=True)
def _cleanup():
    yield
    import shutil; shutil.rmtree(OUT, ignore_errors=True)

def run(module, *a):
    subprocess.run([sys.executable, "-m", module, *map(str, a)], check=True, cwd=REPO, capture_output=True)

def test_anchor_targets_match_paper():
    out = os.path.join(OUT, "anchor_targets.json")
    run("solo.train.build_anchor_targets", "--top5_runtimes", M["top5_runtimes"], "--untransformed_runtimes", M["untransformed_runtimes"],
        "--expert", P(DCFG["data"]["schedules_json"]), "--out", out)
    a = json.load(open(out))["top_schedules_per_program"]; b = json.load(open(REF["anchor_targets"]))["top_schedules_per_program"]
    assert a == b          # the trainer only reads top_schedules_per_program (anchor = entry [0][0])

def test_legal_set_matches_paper():
    out = os.path.join(OUT, "legal_set.json")
    run("solo.train.build_legal_set", "--top5_runtimes", M["top5_runtimes"], "--untransformed_runtimes", M["untransformed_runtimes"],
        "--expert", P(DCFG["data"]["schedules_json"]), "--vocab", os.path.join(REPO, "checkpoints/stage1/vocab.json"), "--out", out)
    assert json.load(open(out)) == json.load(open(REF["legal_set"]))

@pytest.mark.slow
def test_legal_and_rejected_sets_match_paper():
    cands = os.path.join(OUT, "legal_set.json")
    if not os.path.exists(cands): test_legal_set_matches_paper()
    cfg = os.path.join(OUT, "score.yaml")
    yaml.safe_dump({"model": yaml.safe_load(open(os.path.join(REPO, "configs/model.yaml")))["model"],
                    "data": {"program_representation_pkls": [P(x) for x in DCFG["data"]["program_representation_pkls"]]}}, open(cfg, "w"))
    out = os.path.join(OUT, "legal_and_rejected_sets.json")
    dev = os.environ.get("SOLO_DEVICE", "cuda:0")
    run("solo.train.build_rejected_set", "--legal_set", cands, "--top15_legality", M["top15_legality"], "--top5_runtimes", M["top5_runtimes"],
        "--vocab", os.path.join(REPO, "checkpoints/stage1/vocab.json"), "--model_config", cfg,
        "--stage1_ckpt", os.path.join(REPO, "checkpoints/stage1/best_model.pt"), "--length_exponent", 0.6, "--max_rejected", 8,
        "--device", dev, "--out", out)
    a = json.load(open(out))["programs"]; b = json.load(open(REF["legal_and_rejected_sets"]))["programs"]
    assert set(a) == set(b)
    same = sum(a[p] == b[p] for p in a)
    assert same / len(a) > 0.99, f"{same}/{len(a)} programs identical"   # float-level score ties may reorder a few
