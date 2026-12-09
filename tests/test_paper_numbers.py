"""The paper's camera-ready PolyBench numbers regenerate exactly from the frozen results bundle (results/).
Fast (~1 min, CPU only). If you change the scoring rules on purpose, regenerate tests/expected_paper_numbers.json
and update the paper; otherwise a failure here means the change altered a published number."""
import json, os, subprocess, sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def test_paper_numbers_unchanged():
    subprocess.run([sys.executable, "paper/make_all.py"], cwd=REPO, check=True, capture_output=True)
    got = json.load(open(os.path.join(REPO, "paper/out/numbers.json")))
    exp = json.load(open(os.path.join(REPO, "tests/expected_paper_numbers.json")))
    assert got.keys() == exp.keys()
    for k in exp:
        assert json.dumps(got[k]) == json.dumps(exp[k]), k
