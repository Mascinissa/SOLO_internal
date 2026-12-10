"""Legality check of schedules, without timing (paper, §4.5: the top-15 legality labels; §5.6 analysis of rejected
schedules).

Reads RUN/eval_predictions_<set>_BS<k>.json and RUN/config.yaml like solo.measure.performance, asks TiraLib whether
each schedule is legal and can be applied, and writes RUN/feasibility_results_<set>_BS<k>.json:
{prog: {schedule: {"is_runnable": bool, ...}}}. Cheaper than timing: no compilation or execution.

    python -m solo.measure.feasibility --exp_dir RUN --eval_set polybench --beam_size 15 --local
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
import yaml
from pathlib import Path
import multiprocessing as mp
from datetime import datetime
try:
    from simple_slurm import Slurm   # only needed for the Slurm launcher (internal); local runs do not use it
except ImportError:
    Slurm = None

from solo.io import get_program_cpp
from solo.schedules import lm_schedule_string_to_tiralib, extract_comp_levels_tuples_from_lm_sched
from solo.infer.eval_utils import evaluate_feasibility_metrics, print_feasibility_aggregate_report
import traceback
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, for worker relaunch
import re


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


TIRASTORE_HIT_MARKER = "from TiraStore cache"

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
            if comment == TIRASTORE_HIT_MARKER:
                hits += 1
    return total, hits


def setup_logger(log_file=None):
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", handlers=handlers, force=True)
    return logging.getLogger(__name__)

logger = setup_logger()


def get_feasibility_metrics(prog_name, schedules_string_list, raw_data_zip_files, form="lm", new_name_to_orig_name_mapping_dict=None, tirastore=None):
    from tiralib.tiramisu import TiramisuProgram, Schedule
    results = dict()
    prog_cpp = get_program_cpp(prog_name, sources=raw_data_zip_files)
    t_prog = TiramisuProgram.init_server(cpp_code=prog_cpp, load_annotations=True, load_tree=True, reuse_server=True)

    assert form in ['lm','tiralib']
    for sched_str in schedules_string_list:
        results[sched_str] = {
            'is_syntactically_valid': None, 'is_semantically_valid': None,
            'is_legal': None, 'is_runnable': None,
            'nb_nonexistent_comps': None, 'nb_nonexistent_loops': None,
            'first_invalid_action': None, 'first_illegal_action': None,
            'name': t_prog.name, 'comment': None
        }

        if "MISS" in sched_str:
            results[sched_str]['is_syntactically_valid']=False
            results[sched_str]['comment']='Contains <MISS> tokens'
            continue
        results[sched_str]['is_syntactically_valid']=True

        # Attempt LM -> tiralib conversion separately so we can probe TiraStore
        # before incurring the cost of building the Schedule object.
        tiralib_sched_str = None
        conversion_exc = None
        try:
            if form == 'lm':
                tiralib_sched_str = lm_schedule_string_to_tiralib(sched_str, new_name_to_orig_name_mapping_dict=new_name_to_orig_name_mapping_dict)
            else:
                tiralib_sched_str = sched_str
        except Exception as e:
            conversion_exc = (e, traceback.format_exc())

        # TiraStore lookup (only when we have a valid tiralib-form string)
        if tirastore is not None and tiralib_sched_str is not None:
            try:
                lookup_result = tirastore.lookup(prog_name, prog_cpp, tiralib_sched_str)
            except Exception:
                lookup_result = None
            if lookup_result is not None:
                results[sched_str]['is_semantically_valid'] = True
                results[sched_str]['is_legal'] = lookup_result.is_legal
                results[sched_str]['is_runnable'] = lookup_result.is_legal
                results[sched_str]['comment'] = 'from TiraStore cache'
                continue

        if conversion_exc is not None:
            e, tb = conversion_exc
            results[sched_str]['is_semantically_valid'] = False
            results[sched_str]['comment'] = str(e)+'\n'+tb
            all_sched_comps = set(re.findall(r"(\w+)\.", sched_str))
            prog_comps = set(t_prog.annotations['computations'].keys())
            results[sched_str]['nb_nonexistent_comps'] = len(all_sched_comps - prog_comps)

            sched_comp_levels = extract_comp_levels_tuples_from_lm_sched(sched_str)
            nonexistent_levels_count = 0
            for comp, level in sched_comp_levels:
                if comp not in prog_comps:
                    continue
                if level > t_prog.tree.get_iterator_of_computation(comp).level:
                    nonexistent_levels_count += 1
            results[sched_str]['nb_nonexistent_loops'] = nonexistent_levels_count
            continue

        try:
            t_sched = Schedule(t_prog).from_sched_str(tiralib_sched_str, t_prog)
        except Exception as e:
            results[sched_str]['is_semantically_valid'] = False
            results[sched_str]['comment'] = str(e)+'\n'+traceback.format_exc()
            all_sched_comps = set(re.findall(r"(\w+)\.", sched_str))
            prog_comps = set(t_prog.annotations['computations'].keys())
            results[sched_str]['nb_nonexistent_comps'] = len(all_sched_comps - prog_comps)

            sched_comp_levels = extract_comp_levels_tuples_from_lm_sched(sched_str)
            nonexistent_levels_count = 0
            for comp, level in sched_comp_levels:
                if comp not in prog_comps:
                    continue
                if level > t_prog.tree.get_iterator_of_computation(comp).level:
                    nonexistent_levels_count += 1
            results[sched_str]['nb_nonexistent_loops'] = nonexistent_levels_count
            continue

        results[sched_str]['is_semantically_valid']=True
        legality_known = False
        try:
            results[sched_str]['is_legal'] = t_sched.is_legal()
            legality_known = True
        except Exception as e:
            results[sched_str]['is_legal'] = False
            results[sched_str]['comment'] = str(e)+'\n'+traceback.format_exc()

        results[sched_str]['is_runnable'] = results[sched_str]['is_legal']

        # Record only illegal schedules (legal ones require execution times).
        if tirastore is not None and legality_known and results[sched_str]['is_legal'] is False:
            try:
                tirastore.record(prog_name, prog_cpp, tiralib_sched_str, is_legal=False, execution_times=None)
            except Exception as e:
                logger.warning(f"TiraStore record failed for {prog_name}: {e}")
    return results

# We define the inner map function for multiprocessing at the module level to avoid pickling errors
_chunk_data = None
_raw_data_zip_files = None
_tirastore = None

def _mp_worker_init(chunk_data, raw_data_zip_files, tirastore_path, tirastore_db_path, tirastore_source_project):
    global _chunk_data, _raw_data_zip_files, _tirastore
    _chunk_data = chunk_data
    _raw_data_zip_files = raw_data_zip_files
    _tirastore = init_tirastore(tirastore_path, tirastore_db_path, tirastore_source_project)

def _mp_worker(prog_name):
    scheds = _chunk_data[prog_name]['top_predictions']
    mapping_dict=_chunk_data[prog_name]['mapping_dict']['new_name_to_orig_name']
    return prog_name, get_feasibility_metrics(prog_name, scheds, _raw_data_zip_files, form='lm', new_name_to_orig_name_mapping_dict=mapping_dict, tirastore=_tirastore)

def worker_process(chunk_file, out_file, cpus_per_task, tiralib_path, raw_data_zip_files, tirastore_path, tirastore_db_path, tirastore_source_project):
    init_tiralib(tiralib_path)

    with open(chunk_file, "r") as f:
        chunk_data = json.load(f)

    results = {}

    with mp.Pool(cpus_per_task, initializer=_mp_worker_init, initargs=(chunk_data, raw_data_zip_files, tirastore_path, tirastore_db_path, tirastore_source_project)) as pool:
        # Evaluate nodes in parallel
        it = pool.imap_unordered(_mp_worker, chunk_data.keys(), chunksize=1)
        for prog_name, metrics in it:
            results[prog_name] = metrics

    with open(out_file, "w") as f:
        json.dump(results, f)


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
    parser = argparse.ArgumentParser(description="Distributed Feasibility Evaluation via Slurm sbatch")
    parser.add_argument("--exp_dir", type=str, default=".", help="Experiment directory containing the predictions JSON.")
    parser.add_argument("--beam_size", type=int, default=5, help="Beam size used to locate the correct JSON.")
    parser.add_argument("--eval_set", type=str, default="validation", help="Which dataset to evaluate on")
    parser.add_argument("--num_jobs", type=int, default=10, help="Number of nodes/jobs to distribute over.")
    parser.add_argument("--max_concurrent_jobs", type=int, default=0, help="Maximum number of concurrent Slurm jobs to run. 0 means no limit.")
    # Worker arguments
    parser.add_argument("--worker", action="store_true", help="Launch as a worker node")
    parser.add_argument("--chunk_file", type=str, help="Input chunk JSON (Worker only)")
    parser.add_argument("--out_file", type=str, help="Output JSON (Worker only)")
    parser.add_argument("--cpus_per_task", type=int, default=28, help="CPUs allocated per Node for local multiprocessing.")
    parser.add_argument("--tiralib_path", type=str, default=None, help="Path to tiralib (Worker only, passed automatically)")
    parser.add_argument("--raw_data_zip_files", type=str, nargs='+', default=None, help="Raw data zip files (Worker only, passed automatically)")
    parser.add_argument("--tirastore_path", type=str, default=None, help="Path to tirastore library (Worker only, passed automatically)")
    parser.add_argument("--tirastore_db_path", type=str, default=None, help="Path to tirastore DB file (Worker only, passed automatically)")
    parser.add_argument("--tirastore_source_project", type=str, default=None, help="TiraStore source_project tag (Worker only, passed automatically)")
    parser.add_argument("--use_c2_reservation", action="store_true", help="Use the Slurm reservation named by $SOLO_SLURM_RESERVATION (lab: c2)")
    parser.add_argument("--local", action="store_true",
                        help="Check legality in this process instead of submitting Slurm jobs (no cluster needed)")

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
        worker_process(args.chunk_file, args.out_file, args.cpus_per_task, tiralib_path, raw_data_zip_files, tirastore_path, tirastore_db_path, tirastore_source_project)
    else:
        # Manager Execution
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
        
        # Create a temp dir inside the exp dir for the chunks
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        tmp_dir = Path(args.exp_dir) / f"feasibility_dist_tmp_{timestamp}_{os.getpid()}"   # pid: avoid same-second collisions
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
                logger.info(f"[local] checking chunk {i} ({len(chunk_progs)} programs) in-process")
                worker_process(str(chunk_path), str(out_path), args.cpus_per_task, tiralib_path, raw_data_zip_files,
                               tirastore_path, tirastore_db_path, tirastore_source_project)
                continue

            # Check for available slots before submitting
            if args.max_concurrent_jobs and args.max_concurrent_jobs > 0:
                active_job_ids = wait_for_available_slots(active_job_ids, args.max_concurrent_jobs)
            
            # Build sbatch job via simple_slurm (no persistent process on login node)
            slurm_kwargs = {
                "job_name": f"feasEval_w{i}_bs{args.beam_size}_{args.exp_dir.split('/')[-1]}_{args.eval_set}",
                "nodes": 1,
                "ntasks": 1,
                "cpus_per_task": args.cpus_per_task,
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
                f"cd {_REPO} && {sys.executable} -m solo.measure.feasibility"
                f" --worker"
                f" --chunk_file {chunk_path}"
                f" --out_file {out_path}"
                f" --cpus_per_task {args.cpus_per_task}"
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
        
        # Aggregate results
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

        # Generate and save final report
        final_out_path = Path(args.exp_dir) / f"feasibility_results_{args.eval_set}_BS{args.beam_size}.json"
        with open(final_out_path, "w") as f:
            json.dump(aggregated_results, f)
            
        report = evaluate_feasibility_metrics(aggregated_results, results_dict=full_preds)
        report_out_path = Path(args.exp_dir) / f"feasibility_report_{args.eval_set}_BS{args.beam_size}.txt"
        with open(report_out_path, "w") as f:
            print_feasibility_aggregate_report(report, title=f'Feasibility Aggregate Report ({args.eval_set}) - Beam Size {args.beam_size}', file=f)
        print_feasibility_aggregate_report(report, title=f'Feasibility Aggregate Report ({args.eval_set}) - Beam Size {args.beam_size}')
        logger.info(f"Feasibility evaluation complete. Raw results saved to {final_out_path}")
        logger.info(f"Aggregate report saved to {report_out_path}")
        
if __name__ == "__main__":
    main()
