"""The converter turns evaluator outputs into the stage-2 file formats the paper's data uses (tiny synthetic case).
Expert entries: re-timed top-k + untransformed "", minus those > 10% slower than the fastest (original notebook)."""
import json, os, subprocess, sys, tempfile
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def test_convert_formats(tmp_path):
    ok = lambda ts: {"success": True, "execution_times": ts}; bad = {"success": False, "execution_times": None}
    json.dump({"p": {"": ok([2.6, 2.5]), "a": ok([2.4, 2.38]), "b": bad}, "q": {"a": ok([1.0])}}, open(tmp_path / "performance_results_training_BS5.json", "w"))
    json.dump({"p": {"": ok([2.51]), "x": ok([2.2, 2.1]), "y": bad},
               "q": {"": ok([1.05]), "x": ok([1.0]), "z": ok([1.2])}}, open(tmp_path / "performance_results_training_BS6.json", "w"))
    json.dump({"p": {"a": {"is_runnable": True}, "c": {"is_runnable": False}}}, open(tmp_path / "feasibility_results_training_BS15.json", "w"))
    subprocess.run([sys.executable, "-m", "solo.train.measure_candidates", "convert", "--exp_dir", str(tmp_path), "--out", str(tmp_path / "o")],
                   cwd=REPO, check=True, capture_output=True)
    perf = json.load(open(tmp_path / "o/onPolicy_training_perf_measurments_BS5.json"))
    assert perf == {"p": {"expert_top5": {"x": 2.1}, "BS5_predictions": {"": 2.5, "a": 2.38, "b": None}},
                    "q": {"expert_top5": {"": 1.05, "x": 1.0}, "BS5_predictions": {"a": 1.0}}}
    assert json.load(open(tmp_path / "o/onPolicy_training_feasibility_BS15.json")) == {"p": {"a": "Runnable", "c": "invalid/illegal"}}
    assert json.load(open(tmp_path / "o/performance_results_training_BSinit.json"))["p"][""]["execution_times"] == [2.51]
