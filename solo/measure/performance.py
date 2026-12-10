"""Compile and time schedules (paper, §5.1 "Experimental setup"; DEPENDENCIES.md for the toolchain).

Reads RUN/eval_predictions_<set>_BS<k>.json (the candidates of each program) and RUN/config.yaml (tools.* paths, the
source zips, the expert file of the evaluation set), compiles and executes every candidate with TiraLib, and writes
RUN/performance_results_<set>_BS<k>.json: {prog: {schedule: {"success", "execution_times", "harness", "comment"}}}.
Illegal schedules come back with success = false (they are rejected). PolyBench programs (those with an init sidecar)
run under the official PolyBench-OMP harness (5 fresh-process runs, tagged in "harness"). Score the results with
solo.evaluation.metrics (trimmed mean under the harness, else the minimum); the report this writes is a quick summary.

    python -m solo.measure.performance --exp_dir RUN --eval_set polybench --beam_size 1 --local         # this machine
    python -m solo.measure.performance --exp_dir RUN --eval_set polybench --beam_size 1 --num_jobs 30   # Slurm
Optional TiraStore cache (tools.tirastore_*): reuses earlier measurements of the same (program, schedule).
Slurm settings from the environment: SOLO_SLURM_CONSTRAINT, SOLO_SLURM_EXCLUDE, SOLO_SLURM_RESERVATION.
"""
import argparse
import json
import logging
import math
import os
import shlex
import subprocess
import sys
import time
import csv
import yaml
from pathlib import Path
import statistics
from datetime import datetime
try:
    from simple_slurm import Slurm   # only needed for the Slurm launcher (internal); local runs do not use it
except ImportError:
    Slurm = None

from solo.io import get_program_cpp, get_program_init_sidecar, load_json
from solo.schedules import lm_schedule_string_to_tiralib
import traceback
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, for worker relaunch


def init_tiralib(tiralib_path):
    """Initialize tiralib from the given path. Must be called before any tiralib usage."""
    sys.path.insert(1, tiralib_path)
    from tiralib.tiramisu import TiramisuProgram, Schedule, tiramisu_actions
    from tiralib.config import BaseConfig
    BaseConfig.init(config_yaml=f"{tiralib_path}/config.yaml")


def init_tirastore(tirastore_path, tirastore_db_path, source_project):
    """Initialize TiraStore. Returns a TiraStore instance, or None if disabled."""
    if not tirastore_path or not tirastore_db_path:
        return None
    sys.path.insert(1, tirastore_path)
    from tirastore import TiraStore
    return TiraStore(tirastore_db_path, source_project=source_project or "")


TIRASTORE_HIT_MARKERS = {
    "from TiraStore cache",
    "Schedule was illegal (from TiraStore cache)",
}

def summarize_tirastore_stats(aggregated_results):
    """Count TiraStore cache hits vs non-hits across all schedule entries."""
    total = 0
    hits = 0
    for prog_results in aggregated_results.values():
        if not isinstance(prog_results, dict):
            continue
        for sched_result in prog_results.values():
            total += 1
            comment = (sched_result.get('comment') or '') if isinstance(sched_result, dict) else ''
            if comment in TIRASTORE_HIT_MARKERS:
                hits += 1
    return total, hits


def setup_logger(log_file=None):
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", handlers=handlers, force=True)
    return logging.getLogger(__name__)

logger = setup_logger()

# Frozen PolyBench measurement policy (these match TiraLib's defaults but
# are stated explicitly so the eval pipeline pins them independently of
# TiraLib version): OpenMP-backed kernels, cyclic static scheduling,
# threads bound one-per-core. See TiraLib's PolybenchHarness docs for the
# validation numbers behind this choice.
POLYBENCH_HARNESS_OPTIONS = {
    "runtime": "openmp",
    "omp_schedule": "static,1",
    "omp_proc_bind": "close",
}
POLYBENCH_HARNESS_TAG = "polybench:{runtime}:{omp_schedule}:{omp_proc_bind}".format(
    **POLYBENCH_HARNESS_OPTIONS
)


def get_execution_times(prog_name, schedules_string_list, raw_data_zip_files, form="lm", new_name_to_orig_name_mapping_dict=None, tirastore=None):
    from tiralib.tiramisu import TiramisuProgram, Schedule
    from tiralib.tiramisu.harness import PolybenchHarness

    results = dict()
    prog_cpp = get_program_cpp(prog_name, sources=raw_data_zip_files)
    t_prog = None

    # PolyBench programs ship an init sidecar next to their generator in
    # the archive; its presence switches measurement to TiraLib's
    # PolybenchHarness (PolyBench/C methodology: deterministic init,
    # cache flush, one kernel invocation per fresh process, and the
    # POLYBENCH_HARNESS_OPTIONS runtime policy above).
    sidecar_code = get_program_init_sidecar(prog_name, sources=raw_data_zip_files)
    harness_name = POLYBENCH_HARNESS_TAG if sidecar_code is not None else 'default'

    # execution budget
    if sidecar_code is not None:
        # PolyBench protocol: exactly 5 fresh-process measurements (like
        # time_benchmark.sh); each is non-abortable, so a time budget
        # would have no effect anyway.
        min_runs = 5
        max_runs = None
        time_budget = None
    else:
        min_runs = 5
        max_runs = 30
        time_budget = 50000

    assert form in ['lm','tiralib']
    for sched_str in schedules_string_list:
        results[sched_str] = {
            'execution_times': None,
            'success': None,
            'name': t_prog.name if t_prog is not None else prog_name,
            'comment': None,
            'harness': harness_name
        }

        if "MISS" in sched_str:
            results[sched_str]['success'] = False
            results[sched_str]['comment'] = 'Contains <MISS> tokens'
            continue

        # Convert LM -> tiralib form first so we can probe TiraStore before running.
        try:
            if form == 'lm':
                reconstructed_sched_str = lm_schedule_string_to_tiralib(sched_str, new_name_to_orig_name_mapping_dict=new_name_to_orig_name_mapping_dict)
            else:
                reconstructed_sched_str = sched_str
        except Exception as e:
            results[sched_str]['success'] = False
            results[sched_str]['comment'] = 'Schedule Creation Failed \n'+str(e)+'\n'+traceback.format_exc()
            continue

        # TiraStore lookup
        if tirastore is not None:
            try:
                lookup_result = tirastore.lookup(prog_name, prog_cpp, reconstructed_sched_str)
            except Exception:
                lookup_result = None
            if lookup_result is not None:
                if lookup_result.is_legal:
                    results[sched_str]['success'] = True
                    results[sched_str]['execution_times'] = lookup_result.execution_times
                    results[sched_str]['comment'] = 'from TiraStore cache'
                else:
                    results[sched_str]['success'] = False
                    results[sched_str]['execution_times'] = None
                    results[sched_str]['comment'] = 'Schedule was illegal (from TiraStore cache)'
                continue

        try:
            if t_prog is None:
                t_prog = TiramisuProgram.init_server(
                    cpp_code=prog_cpp,
                    load_annotations=True,
                    load_tree=True,
                    reuse_server=True,
                    harness=PolybenchHarness.from_code(
                        sidecar_code, **POLYBENCH_HARNESS_OPTIONS
                    )
                    if sidecar_code is not None
                    else None,
                )
                for s in results:
                    results[s]['name'] = t_prog.name
            t_sched = Schedule(t_prog).from_sched_str(reconstructed_sched_str, t_prog)
        except Exception as e:
            results[sched_str]['success'] = False
            results[sched_str]['comment'] = 'Schedule Creation Failed \n'+str(e)+'\n'+traceback.format_exc()
            continue

        legality_known = False
        is_legal_value = None
        try:
            results[sched_str]['execution_times'] = t_sched.execute(min_runs=min_runs, max_runs=max_runs, time_budget=time_budget)
            if t_sched.legality == False:
                results[sched_str]['success'] = False
                results[sched_str]['execution_times'] = None
                results[sched_str]['comment'] = 'Schedule was illegal. Exec time discarded'
                legality_known = True
                is_legal_value = False
            elif t_sched.legality == True:
                results[sched_str]['success'] = True
                legality_known = True
                is_legal_value = True
            else:
                results[sched_str]['success'] = True
        except Exception as e:
            results[sched_str]['comment']= str(e)+'\n'+traceback.format_exc()
            results[sched_str]['success']=False

        # Record only when legality is explicitly known.
        if tirastore is not None and legality_known:
            try:
                if is_legal_value is True and results[sched_str]['execution_times']:
                    tirastore.record(prog_name, prog_cpp, reconstructed_sched_str, is_legal=True, execution_times=results[sched_str]['execution_times'])
                elif is_legal_value is False:
                    tirastore.record(prog_name, prog_cpp, reconstructed_sched_str, is_legal=False, execution_times=None)
            except Exception as e:
                logger.warning(f"TiraStore record failed for {prog_name}: {e}")

    return results


def worker_process(chunk_file, out_file, tiralib_path, raw_data_zip_files, tirastore_path, tirastore_db_path, tirastore_source_project):
    init_tiralib(tiralib_path)
    tirastore = init_tirastore(tirastore_path, tirastore_db_path, tirastore_source_project)

    with open(chunk_file, "r") as f:
        chunk_data = json.load(f)

    results = {}

    # Evaluate sequentially (No multiprocessing) to ensure stable execution times per node
    for prog_name, prog_data in chunk_data.items():
        scheds = prog_data['top_predictions']
        mapping_dict=prog_data['mapping_dict']['new_name_to_orig_name']
        logger.info(f"Evaluating performance for program: {prog_name} ({len(scheds)} schedules)")
        results[prog_name] = get_execution_times(prog_name, scheds, raw_data_zip_files, form='lm', new_name_to_orig_name_mapping_dict=mapping_dict, tirastore=tirastore)

    with open(out_file, "w") as f:
        json.dump(results, f)


def representative_time(exec_times, harness):
    """Reduce a list of measurements to one representative time.

    Under the PolyBench harness, use PolyBench's time_benchmark.sh
    statistic: sort, drop min and max, mean of the middle runs (with the
    canonical 5 measurements: mean of the middle 3). Otherwise keep the
    historical min. `harness` comes from the per-schedule result field
    written by the workers ('polybench' or the tagged
    'polybench:<runtime>:<schedule>:<bind>' form); results produced
    before that field existed fall back to min.
    """
    if harness and harness.startswith('polybench') and len(exec_times) >= 3:
        middle = sorted(exec_times)[1:-1]
        return sum(middle) / len(middle)
    return min(exec_times)


def evaluate_performance_metrics(performance_results, expert_results, initial_execution_times, beam_size):
    """
    Computes summary metrics for the performance runs compared to the expert and initial execution time.
    """
    def init_stats():
        return {
            "valid_speedups": [],
            "outperforming_count": 0,
            "matching_count": 0,
            "underperforming_count": 0
        }

    stats = {
        "Vs_Expert_No_Fallback": init_stats(),
        "Vs_Expert_Fallback_Invalid": init_stats(),
        "Vs_Expert_Fallback_Invalid_Or_Slower": init_stats(),
        "Vs_Initial_No_Fallback": init_stats(),
        "Vs_Initial_Fallback_Invalid": init_stats(),
        "Vs_Initial_Fallback_Invalid_Or_Slower": init_stats(),
    }
    
    failed_count = 0
    total_evaluated = 0

    benchmark_details = []

    for prog_name, program_perf in performance_results.items():
        if prog_name not in expert_results or prog_name not in initial_execution_times:
            continue
            
        total_evaluated += 1
            
        expert_exec_time = expert_results[prog_name][0][1]
        expert_schedule = expert_results[prog_name][0][0]
        initial_exec_time = initial_execution_times[prog_name]
        
        best_exec_time_pred = float('inf')
        best_sched_str_pred = "N/A"
        
        # Find the best execution time among the evaluated schedules for this program
        for sched_str, result in program_perf.items():
            exec_times = result.get('execution_times')
            if exec_times and isinstance(exec_times, list) and len(exec_times) > 0:
                min_t = representative_time(exec_times, result.get('harness'))

                if min_t == 0 or (initial_exec_time / min_t) > 500:
                    speedup_val = "inf" if min_t == 0 else f"{initial_exec_time / min_t:.2f}"
                    logger.warning(f"Measurement glitch detected! Dropping schedule for program '{prog_name}'. "
                                   f"Speedup: {speedup_val}x (Initial: {initial_exec_time}, Representative: {min_t}). "
                                   f"Schedule: {sched_str}")
                    continue

                if min_t < best_exec_time_pred:
                    best_exec_time_pred = min_t
                    best_sched_str_pred = sched_str
                    
        if best_exec_time_pred == float('inf'):
            failed_count += 1
            
        # Define prediction times based on fallbacks
        t_pred_no_fb = best_exec_time_pred if best_exec_time_pred != float('inf') else None
        t_pred_fb_inv = best_exec_time_pred if best_exec_time_pred != float('inf') else initial_exec_time
        t_pred_fb_inv_slow = best_exec_time_pred if (best_exec_time_pred != float('inf') and best_exec_time_pred <= initial_exec_time) else initial_exec_time
        
        # Helper to compute and record speedups
        def record(stat_key, baseline_time, pred_time):
            if pred_time is not None:
                speedup = baseline_time / pred_time
                s = stats[stat_key]
                s["valid_speedups"].append(speedup)
                if speedup > 1.1:
                    s["outperforming_count"] += 1
                elif 0.9 <= speedup <= 1.1:
                    s["matching_count"] += 1
                else:
                    s["underperforming_count"] += 1
                    
        record("Vs_Expert_No_Fallback", expert_exec_time, t_pred_no_fb)
        record("Vs_Expert_Fallback_Invalid", expert_exec_time, t_pred_fb_inv)
        record("Vs_Expert_Fallback_Invalid_Or_Slower", expert_exec_time, t_pred_fb_inv_slow)
        
        record("Vs_Initial_No_Fallback", initial_exec_time, t_pred_no_fb)
        record("Vs_Initial_Fallback_Invalid", initial_exec_time, t_pred_fb_inv)
        record("Vs_Initial_Fallback_Invalid_Or_Slower", initial_exec_time, t_pred_fb_inv_slow)

        kernel_name = "N/A"
        problem_size = "N/A"
        parts = prog_name.split('_')
        if len(parts) >= 3 and parts[0] == "function":
            kernel_name = "_".join(parts[1:-1])
            problem_size = parts[-1]
            
        top_pred_exec_time_csv = best_exec_time_pred if best_exec_time_pred != float('inf') else "N/A"
        expert_speedup = initial_exec_time / expert_exec_time
        top_pred_speedup_csv = initial_exec_time / t_pred_fb_inv
        top_pred_speedup_vs_expert_csv = expert_exec_time / t_pred_fb_inv
        
        benchmark_details.append({
            "Program Name": prog_name,
            "Kernel Name": kernel_name,
            "Problem Size": problem_size,
            "Initial Execution Time": initial_exec_time,
            "Expert Execution Time": expert_exec_time,
            "Top Prediction Execution Time": top_pred_exec_time_csv,
            "Expert Speedup": expert_speedup,
            "Top Prediction Speedup": top_pred_speedup_csv,
            "Top Prediction Speedup vs Expert": top_pred_speedup_vs_expert_csv,
            "Expert Schedule String": expert_schedule,
            "Top Prediction Schedule String": best_sched_str_pred
        })

    if total_evaluated == 0:
        return {"error": "No valid programs found in both performance results and expert/initial data"}
    
    benchmark_details.sort(key=lambda x: x["Program Name"])
    
    kernel_speedups = {}
    size_speedups = {}
    for row in benchmark_details:
        if row["Kernel Name"] != "N/A":
            kernel_speedups.setdefault(row["Kernel Name"], []).append(row["Top Prediction Speedup vs Expert"])
            size_speedups.setdefault(row["Problem Size"], []).append(row["Top Prediction Speedup vs Expert"])

    benchmark_aggregations = {
        "kernel": {k: statistics.geometric_mean(v) for k, v in kernel_speedups.items() if v},
        "size": {k: statistics.geometric_mean(v) for k, v in size_speedups.items() if v}
    }

    report = {
        "beam_size": beam_size,
        "total_programs_evaluated": total_evaluated,
        "failed_or_illegal_programs_no_fallback": failed_count,
        "metrics": {},
        "benchmark_details": benchmark_details,
        "benchmark_aggregations": benchmark_aggregations
    }
    
    for key, s in stats.items():
        valid_speedups = s["valid_speedups"]
        n = len(valid_speedups)
        if n == 0:
            report["metrics"][key] = {"error": "No valid speedups recorded"}
            continue
            
        geom_mean_speedup = statistics.geometric_mean(valid_speedups)
        median_speedup = statistics.median(valid_speedups)
        
        report["metrics"][key] = {
            "valid_programs": n,
            "speedup_metrics": {
                "geometric_mean": geom_mean_speedup,
                "median": median_speedup,
                "max": max(valid_speedups),
                "min": min(valid_speedups)
            },
            "comparison": {
                "outperforming (>1.1x)": f"{s['outperforming_count']} ({s['outperforming_count']/total_evaluated * 100:.2f}%)",
                "matching (0.9x - 1.1x)": f"{s['matching_count']} ({s['matching_count']/total_evaluated * 100:.2f}%)",
                "underperforming (<0.9x)": f"{s['underperforming_count']} ({s['underperforming_count']/total_evaluated * 100:.2f}%)"
            }
        }
        
    return report

def print_report(report, file=None):
    if file is None:
        file = sys.stdout
        
    print("=" * 72, file=file)
    print(f"Performance Metrics Aggregate Report - Beam Size {report.get('beam_size', 'N/A')}", file=file)
    print("-" * 72, file=file)
    
    err = report.get('error')
    if err:
        print(f"ERROR: {err}", file=file)
        return
        
    print(f"Programs Evaluated:                          {report['total_programs_evaluated']}", file=file)
    print(f"Failed/Illegal Programs (No Fallback):       {report.get('failed_or_illegal_programs_no_fallback', 'N/A')}", file=file)
    
    metrics_dict = report.get("metrics", {})
    
    display_names = {
        "Vs_Expert_No_Fallback": "Speedup vs Expert (No Fallback)",
        "Vs_Expert_Fallback_Invalid": "Speedup vs Expert (Fallback to Initial on Invalid)",
        "Vs_Expert_Fallback_Invalid_Or_Slower": "Speedup vs Expert (Fallback to Initial on Invalid or Slower)",
        "Vs_Initial_No_Fallback": "Speedup vs Initial (No Fallback)",
        "Vs_Initial_Fallback_Invalid": "Speedup vs Initial (Fallback on Invalid)",
        "Vs_Initial_Fallback_Invalid_Or_Slower": "Speedup vs Initial (Fallback on Invalid or Slower)",
    }
    
    for key, display_name in display_names.items():
        if key not in metrics_dict:
            continue
            
        print("-" * 72, file=file)
        print(f"*** {display_name} ***", file=file)
        
        m_data = metrics_dict[key]
        if "error" in m_data:
            print(f"  ERROR: {m_data['error']}", file=file)
            continue
            
        print(f"  Valid Programs Used in Aggregation: {m_data['valid_programs']}", file=file)
        
        metrics = m_data["speedup_metrics"]
        print("  Metrics:", file=file)
        print(f"    Geometric Mean: {metrics['geometric_mean']:.4f}x", file=file)
        print(f"    Median:         {metrics['median']:.4f}x", file=file)
        print(f"    Max:            {metrics['max']:.4f}x", file=file)
        print(f"    Min:            {metrics['min']:.4f}x", file=file)
        
        print("  Distribution:", file=file)
        dist = m_data["comparison"]
        for k, v in dist.items():
            print(f"    {k:28s}: {v}", file=file)
            
    print("=" * 72, file=file)

    benchmark_aggregations = report.get("benchmark_aggregations")
    if benchmark_aggregations and (benchmark_aggregations.get("kernel") or benchmark_aggregations.get("size")):
        print("Benchmarks Breakdown (Speedup vs Expert, Fallback Invalid)", file=file)
        print("-" * 72, file=file)
        print("  By Kernel Name:", file=file)
        for k, v in sorted(benchmark_aggregations["kernel"].items()):
            print(f"    {k:28s}: {v:.4f}x", file=file)
        print("  By Problem Size:", file=file)
        for k, v in sorted(benchmark_aggregations["size"].items()):
            print(f"    {k:28s}: {v:.4f}x", file=file)
        print("=" * 72, file=file)


TERMINAL_STATES = {'COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'NODE_FAIL',
                   'PREEMPTED', 'OUT_OF_MEMORY', 'DEADLINE', 'CANCELLED+'}

def wait_for_available_slots(active_job_ids, max_concurrent, poll_interval=30):
    """Wait until the number of active jobs is less than max_concurrent."""
    if not max_concurrent or max_concurrent <= 0:
        return active_job_ids

    while len(active_job_ids) >= max_concurrent:
        done = set()
        for jid in active_job_ids:
            try:
                result = subprocess.run(
                    ['sacct', '-j', str(jid), '--format=State', '--noheader', '--parsable2'],
                    capture_output=True, text=True, timeout=15
                )
                states = {line.strip() for line in result.stdout.strip().splitlines() if line.strip()}
                if states and states.issubset(TERMINAL_STATES):
                    done.add(jid)
            except Exception as e:
                logger.warning(f"Failed to query job {jid}: {e}")
                
        active_job_ids = [j for j in active_job_ids if j not in done]
        
        if len(active_job_ids) >= max_concurrent:
            logger.info(f"Currently {len(active_job_ids)} jobs running/pending (limit: {max_concurrent}). Waiting...")
            time.sleep(poll_interval)
            
    return active_job_ids


def wait_for_slurm_jobs(job_ids, poll_interval=30):
    """Poll sacct until all jobs reach a terminal state."""
    pending = set(job_ids)
    while pending:
        time.sleep(poll_interval)
        done = set()
        for jid in pending:
            try:
                result = subprocess.run(
                    ['sacct', '-j', str(jid), '--format=State', '--noheader', '--parsable2'],
                    capture_output=True, text=True, timeout=15
                )
                states = {line.strip() for line in result.stdout.strip().splitlines() if line.strip()}
                if states and states.issubset(TERMINAL_STATES):
                    done.add(jid)
                    logger.info(f"Job {jid} finished (states: {states})")
            except Exception as e:
                logger.warning(f"Failed to query job {jid}: {e}")
        pending -= done
        if pending:
            logger.info(f"Still waiting on {len(pending)} job(s): {sorted(pending)}")


def main():
    parser = argparse.ArgumentParser(description="Distributed Performance Evaluation via Slurm sbatch")
    parser.add_argument("--exp_dir", type=str, default=".", help="Experiment directory containing the predictions JSON.")
    parser.add_argument("--beam_size", type=int, default=5, help="Beam size used to locate the correct JSON.")
    parser.add_argument("--eval_set", type=str, default="validation", help="Which dataset to evaluate on")
    parser.add_argument("--num_jobs", type=int, default=10, help="Number of nodes/jobs to distribute over.")
    parser.add_argument("--max_concurrent_jobs", type=int, default=0, help="Maximum number of concurrent Slurm jobs to run. 0 means no limit.")
    parser.add_argument("--use_c2_reservation", action="store_true", help="Use the Slurm reservation named by $SOLO_SLURM_RESERVATION (lab: c2)")
    parser.add_argument("--local", action="store_true",
                        help="Measure in this process, sequentially, instead of submitting Slurm jobs (no cluster needed)")
    # Worker arguments
    parser.add_argument("--worker", action="store_true", help="Launch as a worker node")
    parser.add_argument("--chunk_file", type=str, help="Input chunk JSON (Worker only)")
    parser.add_argument("--out_file", type=str, help="Output JSON (Worker only)")
    parser.add_argument("--tiralib_path", type=str, default=None, help="Path to tiralib (Worker only, passed automatically)")
    parser.add_argument("--raw_data_zip_files", type=str, nargs='+', default=None, help="Raw data zip files (Worker only, passed automatically)")
    parser.add_argument("--tirastore_path", type=str, default=None, help="Path to tirastore library (Worker only, passed automatically)")
    parser.add_argument("--tirastore_db_path", type=str, default=None, help="Path to tirastore DB file (Worker only, passed automatically)")
    parser.add_argument("--tirastore_source_project", type=str, default=None, help="TiraStore source_project tag (Worker only, passed automatically)")

    args = parser.parse_args()

    # Load config
    config_path = os.path.join(args.exp_dir, "config.yaml")
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
    else:
        config = {}

    tiralib_path = args.tiralib_path or config.get('tiralib_path', '')
    if not tiralib_path:
        sys.exit("No TiraLib path: set tools.tiralib_path in configs/data.yaml (copied into the run's config.yaml) "
                 "or pass --tiralib_path. See DEPENDENCIES.md.")
    raw_data_zip_files = args.raw_data_zip_files or config.get('data', {}).get('raw_data_zip_files', [])
    tirastore_path = args.tirastore_path if args.tirastore_path is not None else config.get('tirastore_path', '')
    tirastore_db_path = args.tirastore_db_path if args.tirastore_db_path is not None else config.get('tirastore_db_path', '')
    tirastore_source_project = args.tirastore_source_project if args.tirastore_source_project is not None else config.get('tirastore_source_project', '')

    if args.worker:
        # Node Execution
        worker_process(args.chunk_file, args.out_file, tiralib_path, raw_data_zip_files, tirastore_path, tirastore_db_path, tirastore_source_project)
    else:
        # Manager Execution
        if args.eval_set in ["validation", "training"]:
            schedules_json = config['data']['schedules_json']
        else:
            custom_sets = config["data"].get("custom_eval_sets", {})
            if args.eval_set not in custom_sets:
                raise ValueError(f"Unknown eval_set: {args.eval_set}. Must be 'validation', 'training', or one of {list(custom_sets.keys())}")
            schedules_json = custom_sets[args.eval_set]["schedules_json"]
        
        preds_file = Path(args.exp_dir) / f"eval_predictions_{args.eval_set}_BS{args.beam_size}.json"
        
        if not preds_file.exists():
            logger.error(f"Predictions file not found: {preds_file}")
            return
            
        with open(preds_file, "r") as f:
            full_preds = json.load(f)
            
        programs = list(full_preds.keys())
        total_progs = len(programs)
        
        if total_progs == 0:
            logger.error("No programs found in predictions JSON.")
            return

        num_jobs = min(args.num_jobs, total_progs)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        tmp_dir = Path(args.exp_dir) / f"performance_dist_tmp_{timestamp}_{os.getpid()}"   # pid: avoid same-second collisions
        tmp_dir.mkdir(exist_ok=True)
        
        logger.info(f"Distributing {total_progs} programs across {num_jobs} jobs (approx {math.ceil(total_progs / num_jobs)} per job)...")
        
        job_ids = []
        active_job_ids = []
        out_files = []
        
        for i in range(num_jobs):
            start_idx = i * total_progs // num_jobs
            end_idx = (i + 1) * total_progs // num_jobs
            if start_idx >= end_idx:
                break
                
            chunk_progs = programs[start_idx:end_idx]
            chunk_data = {p: full_preds[p] for p in chunk_progs}
            
            chunk_path = tmp_dir / f"chunk_{i}.json"
            out_path = tmp_dir / f"out_{i}.json"
            
            with open(chunk_path, "w") as f:
                json.dump(chunk_data, f)
                
            out_files.append(out_path)
            
            if args.local:
                logger.info(f"[local] measuring chunk {i} ({len(chunk_progs)} programs) in-process")
                worker_process(str(chunk_path), str(out_path), tiralib_path, raw_data_zip_files,
                               tirastore_path, tirastore_db_path, tirastore_source_project)
                continue

            # Check for available slots before submitting
            if args.max_concurrent_jobs and args.max_concurrent_jobs > 0:
                active_job_ids = wait_for_available_slots(active_job_ids, args.max_concurrent_jobs)
            
            # Build sbatch job via simple_slurm (no persistent process on login node)
            slurm_kwargs = {
                "job_name": f"perfEval_w{i}_bs{args.beam_size}_{args.exp_dir.split('/')[-1]}_{args.eval_set}",
                "nodes": 1,
                "ntasks": 1,
                "cpus_per_task": 28,
                "constraint": os.environ.get("SOLO_SLURM_CONSTRAINT"),   # node features, e.g. the paper machine's
                "exclusive": True,
                "mem": "100G",
                "output": str(tmp_dir / f"worker_{i}.log"),
                "error": str(tmp_dir / f"worker_{i}_err.log"),
                "exclude": os.environ.get("SOLO_SLURM_EXCLUDE"),
                "time": "7-0:00:00",
                "export": "ALL",
            }
            if args.use_c2_reservation:
                slurm_kwargs["reservation"] = os.environ.get("SOLO_SLURM_RESERVATION", "c2")
                
            slurm_kwargs = {k: v for k, v in slurm_kwargs.items() if v is not None}   # unset env -> option omitted
            slurm = Slurm(**slurm_kwargs)
            
            raw_zips_str = " ".join(raw_data_zip_files)
            worker_cmd = (
                f"cd {_REPO} && {sys.executable} -m solo.measure.performance"
                f" --worker"
                f" --chunk_file {chunk_path}"
                f" --out_file {out_path}"
                f" --tiralib_path {tiralib_path}"
                f" --raw_data_zip_files {raw_zips_str}"
                f" --tirastore_path {shlex.quote(tirastore_path)}"
                f" --tirastore_db_path {shlex.quote(tirastore_db_path)}"
                f" --tirastore_source_project {shlex.quote(tirastore_source_project)}"
            )
            
            logger.info(f"Submitting Job {i} for {len(chunk_progs)} programs")
            if args.use_c2_reservation:
                job_id = slurm.sbatch(worker_cmd, sbatch_cmd="sbatch --nice=2000")
            else:
                job_id = slurm.sbatch(worker_cmd)
            logger.info(f"Job {i} submitted with Slurm job ID: {job_id}")
            job_ids.append(job_id)
            if args.max_concurrent_jobs and args.max_concurrent_jobs > 0:
                active_job_ids.append(job_id)
            
        if not args.local:
            logger.info(f"All {len(job_ids)} jobs submitted. Polling for completion...")
            wait_for_slurm_jobs(job_ids)
            
        logger.info("All jobs finished. Aggregating results...")
        
        aggregated_results = {}
        for out_path in out_files:
            if out_path.exists():
                with open(out_path, "r") as f:
                    data = json.load(f)
                    aggregated_results.update(data)
            else:
                logger.error(f"Output file {out_path} missing! A job might have failed.")
                
        # TiraStore cache hit/miss summary
        if tirastore_path and tirastore_db_path:
            total_scheds, ts_hits = summarize_tirastore_stats(aggregated_results)
            ts_misses = total_scheds - ts_hits
            hit_rate = (ts_hits / total_scheds * 100) if total_scheds else 0.0
            logger.info(
                f"TiraStore cache: {ts_hits}/{total_scheds} hits ({hit_rate:.1f}%), "
                f"{ts_misses} misses or skipped"
            )

        final_out_path = Path(args.exp_dir) / f"performance_results_{args.eval_set}_BS{args.beam_size}.json"
        with open(final_out_path, "w") as f:
            json.dump(aggregated_results, f)

        # Run Metric generation
        logger.info("Generating Final Performance Metrics...")
        try:
            json_content = load_json(schedules_json)
            expert_results = json_content.get('top_schedules_per_program', {})
            initial_executions = json_content.get('initial_execution_times', {})
            report = evaluate_performance_metrics(aggregated_results, expert_results, initial_executions, args.beam_size)
            report_out_path = Path(args.exp_dir) / f"performance_report_{args.eval_set}_BS{args.beam_size}.txt"
            with open(report_out_path, "w") as f:
                print_report(report, file=f)
            print_report(report)
            
            # Save CSV if evaluating benchmarks
            if args.eval_set == "polybench" and report.get("benchmark_details"):
                csv_out_path = Path(args.exp_dir) / f"benchmark_details_{args.eval_set}_BS{args.beam_size}.csv"
                details = report["benchmark_details"]
                if details:
                    keys = details[0].keys()
                    with open(csv_out_path, "w", newline='') as f:
                        dict_writer = csv.DictWriter(f, keys)
                        dict_writer.writeheader()
                        dict_writer.writerows(details)
                logger.info(f"Saved benchmark details CSV to {csv_out_path}")
                
        except Exception as e:
            logger.error(f"Failed generating report: {e}\n{traceback.format_exc()}")
            
        logger.info(f"Performance evaluation complete. Raw results saved to {final_out_path}")
        logger.info(f"Aggregate report saved to {Path(args.exp_dir) / f'performance_report_{args.eval_set}_BS{args.beam_size}.txt'}")
        
if __name__ == "__main__":
    main()
