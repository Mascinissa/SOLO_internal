"""Diagnostic reports for predictions against the expert's schedules (edit distance, per-action accuracy, ...).
Used by solo.infer.predict for eval_report_<set>_BS<k>.txt. Not part of the paper's metrics, which are speedups
over the expert measured by solo.measure and scored by solo.evaluation.metrics.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Any
from tqdm.auto import tqdm
from solo.schedules import *
import re




def print_aggregate_report(
    report: Dict[str, Any],
    *,
    title: str = "Sequence Similarity (1.A) Aggregate",
    float_digits: int = 4,
    file=None,
) -> None:
    """
    Pretty-print the 'aggregate' section returned by evaluate_sequence_similarity().
    """
    agg = report.get("aggregate", {})
    if file is None:
        import sys
        file = sys.stdout

    def f(x: Optional[float]) -> str:
        if x is None:
            return "NA"
        return f"{x:.{float_digits}f}"

    num_programs = agg.get("num_programs", "NA")
    pred_k = agg.get("pred_k", "NA")
    ref_k = agg.get("ref_k", "ALL")
    token_level = agg.get("token_level", "NA")

    exact = agg.get("exact_match_rate", None)
    ned = agg.get("mean_best_normalized_edit_distance", None)
    prefix = agg.get("mean_best_prefix_match_len", None)
    uf1 = agg.get("mean_best_unordered_f1", None)
    uj = agg.get("mean_best_unordered_jaccard", None)

    lines = [
        "=" * 72,
        title,
        "-" * 72,
        f"Programs: {num_programs}",
        f"pred_k:   {pred_k}",
        f"ref_k:    {ref_k}",
        f"tokens:   {token_level}",
        "-" * 72,
        f"Exact match rate (any pred in top-{pred_k} matches any ref): {f(exact)}",
        f"Mean best normalized edit distance (lower is better):        {f(ned)}",
        f"Mean best prefix match length (tokens):                      "
        f"{prefix if prefix is not None else 'NA'}",
        f"Mean best unordered F1 (higher is better):                   {f(uf1)}",
        f"Mean best unordered Jaccard (higher is better):              {f(uj)}",
        "=" * 72,
    ]
    print("\n".join(lines), file=file)


# -----------------------------
# Similarity / distance metrics
# -----------------------------

def levenshtein_distance(a: Sequence[str], b: Sequence[str]) -> int:
    """
    Levenshtein edit distance between two token sequences.
    Uses O(min(len(a),len(b))) memory.
    """
    if a == b:
        return 0
    if len(a) == 0:
        return len(b)
    if len(b) == 0:
        return len(a)

    # Ensure b is the shorter sequence for memory.
    if len(b) > len(a):
        a, b = b, a

    prev = list(range(len(b) + 1))
    for i, ai in enumerate(a, start=1):
        cur = [i]
        for j, bj in enumerate(b, start=1):
            ins = cur[j - 1] + 1
            dele = prev[j] + 1
            sub = prev[j - 1] + (0 if ai == bj else 1)
            cur.append(min(ins, dele, sub))
        prev = cur
    return prev[-1]


def normalized_edit_distance(a: Sequence[str], b: Sequence[str]) -> float:
    """Edit distance normalized by max length (0..1)."""
    denom = max(len(a), len(b))
    if denom == 0:
        return 0.0
    return levenshtein_distance(a, b) / denom


def longest_common_prefix_len(a: Sequence[str], b: Sequence[str]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def multiset_overlap_count(a: Sequence[str], b: Sequence[str]) -> int:
    ca, cb = Counter(a), Counter(b)
    return sum((ca & cb).values())


def unordered_f1(a: Sequence[str], b: Sequence[str]) -> float:
    """
    Order-insensitive F1 based on multiset overlap.
    - precision = overlap / len(a)
    - recall    = overlap / len(b)
    """
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    overlap = multiset_overlap_count(a, b)
    p = overlap / len(a)
    r = overlap / len(b)
    if p + r == 0.0:
        return 0.0
    return 2 * p * r / (p + r)


def unordered_jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    """Order-insensitive Jaccard on multisets."""
    ca, cb = Counter(a), Counter(b)
    inter = sum((ca & cb).values())
    union = sum((ca | cb).values())
    if union == 0:
        return 1.0
    return inter / union


# -----------------------------
# Evaluation utilities
# -----------------------------

@dataclass(frozen=True)
class BestMatch:
    pred_index: int
    ref_index: int
    value: float  # best metric value (or -distance, etc.)


def _best_over_pairs(
    preds_tok: List[List[str]],
    refs_tok: List[List[str]],
    score_fn: Callable[[Sequence[str], Sequence[str]], float],
    maximize: bool = True,
) -> Tuple[float, Optional[BestMatch]]:
    if not preds_tok or not refs_tok:
        # Define behavior for empty candidate sets.
        # If either side is empty, metrics generally degrade; keep it simple.
        return (0.0 if maximize else 1.0), None

    best_val = None
    best_pair = None
    for i, pt in enumerate(preds_tok):
        for j, rt in enumerate(refs_tok):
            v = score_fn(pt, rt)
            if best_val is None:
                best_val, best_pair = v, BestMatch(i, j, v)
            else:
                better = (v > best_val) if maximize else (v < best_val)
                if better:
                    best_val, best_pair = v, BestMatch(i, j, v)

    assert best_val is not None
    return best_val, best_pair


def evaluate_sequence_similarity(
    data: Dict[str, Dict[str, List[str]]],
    pred_k: int = 1,
    ref_k: Optional[int] = None,
    token_level: str = "action",  # "action" or "lex"
) -> Dict[str, Any]:
    """
    Evaluates plan section 1.A Sequence similarity to reference.

    Expected data format:
      {
        program_name: {
          "top_predictions": [schedule_str, ...],
          "top_targets": [expert_schedule_str, ...]
        },
        ...
      }

    Returns:
      {
        "per_program": { program_name: {...metrics...}, ... },
        "aggregate": {...summary...},
      }
    """
    if token_level not in {"action", "lex"}:
        raise ValueError("token_level must be 'action' or 'lex'")

    tok_fn = lm_schedule_string_to_action_split if token_level == "action" else lm_schedule_string_to_semantic_split

    per_program: Dict[str, Dict[str, Any]] = {}
    exact_matches = []
    best_norm_edit = []
    best_prefix = []
    best_unordered_f1 = []
    best_unordered_jacc = []

    for prog, bundle in tqdm(data.items()):
        preds = bundle.get("top_predictions", [])[:pred_k]
        refs_all = bundle.get("top_targets", [])
        refs = refs_all if ref_k is None else refs_all[:ref_k]

        preds_norm = [p.replace(" ", "") for p in preds]
        refs_norm = [r.replace(" ", "") for r in refs]

        preds_tok = [tok_fn(p) for p in preds]
        refs_tok = [tok_fn(r) for r in refs]

        # Exact match (multi-reference; optionally multi-pred via pred_k)
        exact_any = any(p == r for p in preds_norm for r in refs_norm)

        # Best normalized edit distance (min over pairs)
        bnedit, bnedit_pair = _best_over_pairs(
            preds_tok, refs_tok, normalized_edit_distance, maximize=False
        )

        # Best prefix match length (max over pairs)
        bprefix, bprefix_pair = _best_over_pairs(
            preds_tok, refs_tok, lambda a, b: float(longest_common_prefix_len(a, b)), maximize=True
        )

        # Unordered match (order irrelevant): best F1 and best Jaccard (max over pairs)
        buf1, buf1_pair = _best_over_pairs(preds_tok, refs_tok, unordered_f1, maximize=True)
        bujac, bujac_pair = _best_over_pairs(preds_tok, refs_tok, unordered_jaccard, maximize=True)

        per_program[prog] = {
            "exact_match_any": exact_any,
            "best_normalized_edit_distance": float(bnedit),
            "best_prefix_match_len": int(bprefix),
            "best_unordered_f1": float(buf1),
            "best_unordered_jaccard": float(bujac),
            "best_pairs": {
                "norm_edit": None if bnedit_pair is None else bnedit_pair.__dict__,
                "prefix": None if bprefix_pair is None else bprefix_pair.__dict__,
                "unordered_f1": None if buf1_pair is None else buf1_pair.__dict__,
                "unordered_jaccard": None if bujac_pair is None else bujac_pair.__dict__,
            },
            "used_pred_k": pred_k,
            "used_ref_k": (len(refs) if ref_k is None else ref_k),
            "token_level": token_level,
        }

        exact_matches.append(1.0 if exact_any else 0.0)
        best_norm_edit.append(float(bnedit))
        best_prefix.append(int(bprefix))
        best_unordered_f1.append(float(buf1))
        best_unordered_jacc.append(float(bujac))

    n = max(1, len(per_program))
    aggregate = {
        "num_programs": len(per_program),
        "exact_match_rate": sum(exact_matches) / n,
        "mean_best_normalized_edit_distance": sum(best_norm_edit) / n,
        "mean_best_prefix_match_len": sum(best_prefix) / n,
        "mean_best_unordered_f1": sum(best_unordered_f1) / n,
        "mean_best_unordered_jaccard": sum(best_unordered_jacc) / n,
        "pred_k": pred_k,
        "ref_k": ref_k,
        "token_level": token_level,
    }

    return {"per_program": per_program, "aggregate": aggregate}



def evaluate_action_level_accuracy(
    data: Dict[str, Dict[str, List[str]]],
    *,
    pred_k: int = 1,
    ref_k: Optional[int] = None,
    selection_score: str = "op_acc",  # which metric to maximize when picking best (pred,ref) pair
) -> Dict[str, Any]:
    """
    Implements evaluation plan 1.B Action-level accuracy.

    Input format:
      data = {
        program_name: {
          "top_predictions": [schedule_str, ...],
          "top_targets": [schedule_str, ...]
        },
        ...
      }

    The evaluator:
      - tokenizes schedules into action strings by splitting on '+'
      - parses each action into structured fields:
          comp_target, op, loops(list), comp_args(list), int_params(list), float_params(list)
      - aligns predicted/ref schedules by step index (0..max_len-1)
      - reports per-field accuracies and sketch accuracies
      - supports multi-pred and multi-ref by selecting the best matching pair per program

    Returns:
      {"per_program": {...}, "aggregate": {...}, "confusion": {...}}
    """

    import re
    from collections import defaultdict

    # -------------------------
    # Small contained helpers
    # -------------------------

    def _norm(s: str) -> str:
        return "".join(s.split())

    def _actions(schedule: str) -> List[str]:
        s = _norm(schedule)
        if not s:
            return []
        return [p for p in s.split("+") if p]

    # comp00.Tile2D(L0,L1,64,64)
    _ACTION_RE = re.compile(
    r"^(?P<comp>(?:\w+|comp<MISS>|<MISS>))\.(?P<op>(?:[A-Za-z_]\w*|<MISS>))\((?P<args>.*)\)$"
)
    _LOOP_RE = re.compile(r"^(?:L-?\d+|L<MISS>|<MISS>)$")
    _COMP_RE = re.compile(r"^(?:\w+|comp<MISS>|<MISS>)$")
    _INT_RE = re.compile(r"^-?\d+$")

    def _parse_action(action: str) -> Dict[str, Any]:
        a = _norm(action)
        m = _ACTION_RE.match(a)
        if not m:
            return {
                "raw": a,
                "parse_ok": False,
                "comp": None,
                "op": "__PARSE_FAIL__",
                "args": [],
                "loops": [],
                "comp_args": [],
                "int_params": [],
                "float_params": [],
            }

        comp = m.group("comp")
        op = m.group("op")
        arg_str = m.group("args")
        args = [] if arg_str == "" else arg_str.split(",")

        loops: List[str] = []
        comp_args: List[str] = []
        int_params: List[int] = []
        float_params: List[float] = []

        for tok in args:
            tok = tok.strip()
            if _LOOP_RE.match(tok):
                loops.append(tok)
            elif _COMP_RE.match(tok):
                comp_args.append(tok)
            elif _INT_RE.match(tok):
                int_params.append(int(tok))
            else:
                # best-effort float parse
                try:
                    float_params.append(float(tok))
                except Exception:
                    pass

        return {
            "raw": a,
            "parse_ok": True,
            "comp": comp,
            "op": op,
            "args": args,
            "loops": loops,
            "comp_args": comp_args,
            "int_params": int_params,
            "float_params": float_params,
        }

    def _compare_pair(pred_sched: str, ref_sched: str) -> Dict[str, Any]:
        pred_actions = [_parse_action(x) for x in _actions(pred_sched)]
        ref_actions = [_parse_action(x) for x in _actions(ref_sched)]

        Lp, Lr = len(pred_actions), len(ref_actions)
        L = max(Lp, Lr)

        # Counts over aligned steps (missing action => mismatch)
        c = {
            "steps": L,
            "pred_len": Lp,
            "ref_len": Lr,
            "exact_action_match": 0,
            "parse_ok_both": 0,
            "op_match": 0,
            "comp_match": 0,
            "op_comp_match": 0,  # (comp, op) pair
            "loops_match": 0,
            "comp_args_match": 0,
            "int_params_match": 0,
            "float_params_match": 0,
            # conditional (given op match)
            "steps_with_op_match": 0,
            "comp_match_given_op": 0,
            "loops_match_given_op": 0,
            "int_params_match_given_op": 0,
        }

        # sketches
        pred_ops = [a["op"] for a in pred_actions]
        ref_ops = [a["op"] for a in ref_actions]
        pred_opcomp = [(a["comp"], a["op"]) for a in pred_actions]
        ref_opcomp = [(a["comp"], a["op"]) for a in ref_actions]
        c["sketch_exact_match_op_only"] = int(pred_ops == ref_ops)
        c["sketch_exact_match_comp_op"] = int(pred_opcomp == ref_opcomp)

        # Confusion pairs (for aggregate confusion matrices)
        confusion_pairs: List[Tuple[str, str]] = []

        for i in range(L):
            pa = pred_actions[i] if i < Lp else None
            ra = ref_actions[i] if i < Lr else None

            if pa is None:
                confusion_pairs.append(("<MISSING>", ra["op"]))
                continue
            if ra is None:
                confusion_pairs.append((pa["op"], "<MISSING>"))
                continue

            confusion_pairs.append((pa["op"], ra["op"]))

            if pa["raw"] == ra["raw"]:
                c["exact_action_match"] += 1

            if pa["parse_ok"] and ra["parse_ok"]:
                c["parse_ok_both"] += 1

            op_eq = (pa["op"] == ra["op"])
            comp_eq = (pa["comp"] == ra["comp"])
            loops_eq = (pa["loops"] == ra["loops"])
            comp_args_eq = (pa["comp_args"] == ra["comp_args"])
            ints_eq = (pa["int_params"] == ra["int_params"])
            floats_eq = (pa["float_params"] == ra["float_params"])

            if op_eq:
                c["op_match"] += 1
            if comp_eq:
                c["comp_match"] += 1
            if op_eq and comp_eq:
                c["op_comp_match"] += 1
            if loops_eq:
                c["loops_match"] += 1
            if comp_args_eq:
                c["comp_args_match"] += 1
            if ints_eq:
                c["int_params_match"] += 1
            if floats_eq:
                c["float_params_match"] += 1

            if op_eq:
                c["steps_with_op_match"] += 1
                if comp_eq:
                    c["comp_match_given_op"] += 1
                if loops_eq:
                    c["loops_match_given_op"] += 1
                if ints_eq:
                    c["int_params_match_given_op"] += 1

        def safe_div(num: int, den: int) -> float:
            return (num / den) if den else 0.0

        metrics = {
            "steps": c["steps"],
            "pred_len": c["pred_len"],
            "ref_len": c["ref_len"],
            # Sketch (type & order; omitting params)
            "sketch_exact_match_op_only": c["sketch_exact_match_op_only"],
            "sketch_exact_match_comp_op": c["sketch_exact_match_comp_op"],
            # Per-step accuracies
            "exact_action_acc": safe_div(c["exact_action_match"], c["steps"]),
            "op_acc": safe_div(c["op_match"], c["steps"]),
            "comp_acc": safe_div(c["comp_match"], c["steps"]),
            "comp_op_acc": safe_div(c["op_comp_match"], c["steps"]),
            "loops_acc": safe_div(c["loops_match"], c["steps"]),
            "comp_args_acc": safe_div(c["comp_args_match"], c["steps"]),
            "int_params_acc": safe_div(c["int_params_match"], c["steps"]),
            "float_params_acc": safe_div(c["float_params_match"], c["steps"]),
            "parse_ok_both_rate": safe_div(c["parse_ok_both"], c["steps"]),
            # Conditional diagnostics (when op type is correct, are targets/params correct?)
            "comp_acc_given_op": safe_div(c["comp_match_given_op"], c["steps_with_op_match"]),
            "loops_acc_given_op": safe_div(c["loops_match_given_op"], c["steps_with_op_match"]),
            "int_params_acc_given_op": safe_div(c["int_params_match_given_op"], c["steps_with_op_match"]),
        }

        return {"metrics": metrics, "confusion_pairs": confusion_pairs}

    if selection_score not in {
        "exact_action_acc",
        "op_acc",
        "comp_op_acc",
        "loops_acc",
        "int_params_acc",
    }:
        raise ValueError(f"Unsupported selection_score={selection_score}")

    # -------------------------
    # Main loop
    # -------------------------
    per_program: Dict[str, Any] = {}
    confusion = defaultdict(lambda: defaultdict(int))

    # aggregate accumulators (macro-average across programs)
    metric_sums = defaultdict(float)
    metric_keys = None
    nprog = 0

    for prog, bundle in tqdm(data.items()):
        preds = (bundle.get("top_predictions") or [])[:pred_k]
        refs_all = bundle.get("top_targets") or []
        refs = refs_all if ref_k is None else refs_all[:ref_k]

        if not preds or not refs:
            # still record something
            per_program[prog] = {
                "best_pred_index": None,
                "best_ref_index": None,
                "best_metrics": None,
                "note": "missing predictions or targets",
            }
            continue

        best = None  # (score, i, j, metrics, confusion_pairs)

        for i, ps in enumerate(preds):
            for j, rs in enumerate(refs):
                out = _compare_pair(ps, rs)
                m = out["metrics"]
                score = m[selection_score]
                if best is None or score > best[0]:
                    best = (score, i, j, m, out["confusion_pairs"])

        assert best is not None
        score, i, j, m, conf_pairs = best

        # Update confusion with best pair only (simple; avoids double counting)
        for p_op, r_op in conf_pairs:
            confusion[r_op][p_op] += 1  # rows=ref, cols=pred

        per_program[prog] = {
            "best_pred_index": i,
            "best_ref_index": j,
            "selection_score": selection_score,
            "selection_score_value": score,
            "best_metrics": m,
        }

        if metric_keys is None:
            metric_keys = list(m.keys())

        for k in metric_keys:
            metric_sums[k] += float(m[k]) if isinstance(m[k], (int, float)) else 0.0

        nprog += 1

    aggregate = {"num_programs_scored": nprog, "pred_k": pred_k, "ref_k": ref_k, "selection_score": selection_score}
    if nprog and metric_keys is not None:
        for k in metric_keys:
            aggregate[f"mean_{k}"] = metric_sums[k] / nprog

    # Convert confusion to plain dicts
    confusion_out = {ref_op: dict(pred_counts) for ref_op, pred_counts in confusion.items()}

    return {"per_program": per_program, "aggregate": aggregate, "confusion": confusion_out}

def print_action_level_report(
    report: Dict[str, Any],
    *,
    title: str = "Action-level Accuracy (1.B) Aggregate",
    float_digits: int = 4,
    confusion_topk: int = 8,
    include_missing: bool = True,
    file=None,
) -> None:
    """
    Pretty-print ONLY:
      - report["aggregate"]
      - report["confusion"]  (nested dict: confusion[ref_op][pred_op] = count)

    Designed for the output of evaluate_action_level_accuracy().
    """
    if file is None:
        import sys
        file = sys.stdout

    agg = report.get("aggregate", {})
    conf = report.get("confusion", {})

    def f(x: Optional[float]) -> str:
        if x is None:
            return "NA"
        return f"{x:.{float_digits}f}"

    def i(x: Any) -> str:
        return "NA" if x is None else str(x)

    # ---- Aggregate ----
    print("=" * 72, file=file)
    print(title, file=file)
    print("-" * 72, file=file)
    print(f"Programs scored: {i(agg.get('num_programs_scored'))}", file=file)
    print(f"pred_k:          {i(agg.get('pred_k'))}", file=file)
    print(f"ref_k:           {i(agg.get('ref_k'))}", file=file)
    print(f"pair selection:  maximize '{i(agg.get('selection_score'))}'", file=file)
    print("-" * 72, file=file)

    # Show a small, stable set of key metrics if present
    key_metrics = [
        "mean_sketch_exact_match_op_only",
        "mean_sketch_exact_match_comp_op",
        "mean_exact_action_acc",
        "mean_op_acc",
        "mean_comp_op_acc",
        "mean_comp_acc_given_op",
        "mean_loops_acc_given_op",
        "mean_int_params_acc_given_op",
        "mean_parse_ok_both_rate",
        "mean_pred_len",
        "mean_ref_len",
    ]
    for k in key_metrics:
        if k in agg:
            v = agg[k]
            if isinstance(v, float):
                print(f"{k:28s}: {f(v)}", file=file)
            else:
                print(f"{k:28s}: {v}", file=file)

    # If you want to see everything in aggregate, uncomment:
    # print("\nAll aggregate keys:", file=file)
    # for k in sorted(agg.keys()):
    #     if k.startswith("mean_") and k not in key_metrics:
    #         v = agg[k]
    #         print(f"  {k}: {f(v) if isinstance(v, float) else v}", file=file)

    # ---- Confusion matrix summary ----
    print("-" * 72, file=file)
    print("Op confusion (rows = reference op, columns = predicted op).", file=file)
    print(f"Showing top-{confusion_topk} predicted ops per reference op.", file=file)
    if not conf:
        print("No confusion data.", file=file)
        print("=" * 72, file=file)
        return

    # Collect all ops to compute a stable ordering and totals
    ref_ops = sorted(conf.keys())
    ref_totals: List[Tuple[str, int]] = []
    for rop in ref_ops:
        row = conf.get(rop, {})
        total = sum(int(c) for c in row.values())
        ref_totals.append((rop, total))

    # Sort reference ops by total frequency (descending)
    ref_totals.sort(key=lambda x: x[1], reverse=True)

    for rop, total in ref_totals:
        if total == 0:
            continue
        row = conf.get(rop, {})
        # Optionally drop <MISSING> from display
        items = [(pop, int(cnt)) for pop, cnt in row.items()]
        if not include_missing:
            items = [(pop, cnt) for pop, cnt in items if pop != "<MISSING>"]

        items.sort(key=lambda x: x[1], reverse=True)
        top = items[:confusion_topk]

        # Format: ref_op (total=N): pred1 c1 (p1), pred2 c2 (p2), ...
        parts = []
        for pop, cnt in top:
            pct = cnt / total
            parts.append(f"{pop}:{cnt} ({pct:.{max(1, float_digits-2)}f})")
        parts_str = ", ".join(parts)

        print(f"- {rop} (N={total}): {parts_str}", file=file)

    print("=" * 72, file=file)



def evaluate_feasibility_metrics(
    feasibility_dict: Dict[str, Dict[str, Dict[str, Any]]],
    *,
    results_dict: Optional[Dict[str, Dict[str, Any]]] = None,
    # If you have an explicit generation order, pass it here.
    # Otherwise we fall back to dict insertion order (Python preserves it, but it may not match generation).
    schedule_order: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, Any]:
    """
    Compute feasibility metrics (Part 2) for generated schedules.

    Input:
      feasibility_dict[program][schedule_str] = {
        is_syntactically_valid: bool,
        is_semantically_valid: bool,
        is_legal: bool|None,
        is_runnable: bool|None,
        nb_nonexistent_comps: int|None,
        nb_nonexistent_loops: int|None,
        first_invalid_action: int|None,
        first_illegal_action: int|None
      }

    Optional:
      results_dict[program]["top_targets"] = [expert_schedule_str, ...]
      Used for novelty of runnable schedules (exact string novelty and sketch novelty).

    Returns a dict with:
      {
        "per_program": { prog: {...} },
        "aggregate": {...}
      }
    """
    import re
    import statistics

    # -------------------------
    # Helpers (contained here)
    # -------------------------
    def norm(s: str) -> str:
        return "".join(s.split()) if s is not None else ""

    def split_actions(schedule: str) -> List[str]:
        s = norm(schedule)
        if not s:
            return []
        return [p for p in s.split("+") if p]

    _ACTION_RE = re.compile(r"^(?P<comp>\w+)\.(?P<op>[A-Za-z_]\w*)\((?P<args>.*)\)$")
    _INT_RE = re.compile(r"^-?\d+$")
    _FLOAT_RE = re.compile(r"^-?\d+\.\d+([eE]-?\d+)?$")

    def schedule_sketch(schedule: str) -> str:
        """
        Sketch: keep comp + op + all non-numeric args (loops, comp args), drop numeric params.
        Examples:
          comp02.Tile2D(L0,L1,64,64) -> comp02.Tile2D(L0,L1)
          comp01.Unroll(L2,16)       -> comp01.Unroll(L2)
          comp01.Skew(L1,L2,1)       -> comp01.Skew(L1,L2)
        If parsing fails, falls back to dropping numbers anywhere in the action.
        """
        acts = split_actions(schedule)
        out_acts: List[str] = []
        for a in acts:
            m = _ACTION_RE.match(norm(a))
            if not m:
                # fallback: remove numeric literals crudely
                out_acts.append(re.sub(r"-?\d+(\.\d+)?([eE]-?\d+)?", "<NUM>", norm(a)))
                continue
            comp = m.group("comp")
            op = m.group("op")
            arg_str = m.group("args")
            args = [] if arg_str == "" else arg_str.split(",")
            kept = []
            for tok in args:
                tok = tok.strip()
                if _INT_RE.match(tok) or _FLOAT_RE.match(tok):
                    continue
                kept.append(tok)
            out_acts.append(f"{comp}.{op}(" + ",".join(kept) + ")")
        return "+".join(out_acts)

    def safe_bool(x) -> Optional[bool]:
        if x is None:
            return None
        return bool(x)

    def safe_int(x) -> Optional[int]:
        return None if x is None else int(x)

    def mean(xs: List[float]) -> Optional[float]:
        return sum(xs) / len(xs) if xs else None

    def median(xs: List[float]) -> Optional[float]:
        return float(statistics.median(xs)) if xs else None

    def attempts_to_first(predicate: List[bool]) -> Optional[int]:
        """Return 1-based index of first True; None if never."""
        for idx, v in enumerate(predicate, start=1):
            if v:
                return idx
        return None

    # Build novelty sets from results_dict if given
    top_target_strs: Dict[str, set] = {}
    top_target_sketches: Dict[str, set] = {}
    if results_dict is not None:
        for prog, bundle in results_dict.items():
            targets = bundle.get("top_targets", []) or []
            top_target_strs[prog] = {norm(t) for t in targets}
            top_target_sketches[prog] = {schedule_sketch(t) for t in targets}

    # -------------------------
    # Per-program computation
    # -------------------------
    per_program: Dict[str, Any] = {}

    # Aggregate accumulators across all programs
    agg_counts = {
        "num_programs": 0,
        "num_schedules": 0,
        "syntactic_valid": 0,
        "semantic_valid": 0,
        "legal": 0,
        "runnable": 0,
        "nonexistent_comp_schedules": 0,
        "nonexistent_loop_schedules": 0,
        "novel_runnable": 0,
        "novel_runnable_sketch": 0,
    }
    agg_prefix_sem: List[int] = []
    agg_prefix_legal: List[int] = []
    agg_first_invalid: List[int] = []
    agg_first_illegal: List[int] = []
    agg_nonexist_comp_vals: List[int] = []
    agg_nonexist_loop_vals: List[int] = []
    agg_attempts_first_legal: List[int] = []
    agg_attempts_first_runnable: List[int] = []

    for prog, sched_map in feasibility_dict.items():
        agg_counts["num_programs"] += 1

        schedules = list(sched_map.keys())
        # apply explicit order if provided
        if schedule_order is not None and prog in schedule_order:
            order = [s for s in schedule_order[prog] if s in sched_map]
        else:
            order = schedules  # insertion order

        n = len(order)
        agg_counts["num_schedules"] += n

        # funnel counts
        c_total = n
        c_syn = 0
        c_sem = 0
        c_legal = 0
        c_run = 0

        # error/reference stats
        nonexistent_comp_scheds = 0
        nonexistent_loop_scheds = 0
        nonexist_comp_vals: List[int] = []
        nonexist_loop_vals: List[int] = []

        # prefix/prefix-like diagnostics
        first_invalid_vals: List[int] = []
        first_illegal_vals: List[int] = []
        sem_prefix_lens: List[int] = []
        legal_prefix_lens: List[int] = []

        # novelty
        runnable_schedules_norm: List[str] = []
        runnable_sketches: List[str] = []
        novel_runnable = 0
        novel_runnable_sketch = 0

        # attempts-to-first (only meaningful w.r.t. generation order)
        is_legal_list: List[bool] = []
        is_runnable_list: List[bool] = []

        targets_norm = top_target_strs.get(prog, set())
        targets_sketch = top_target_sketches.get(prog, set())

        for sched in order:
            info = sched_map[sched]

            is_syn = safe_bool(info.get("is_syntactically_valid"))
            is_sem = safe_bool(info.get("is_semantically_valid"))
            is_leg = safe_bool(info.get("is_legal"))
            is_run = safe_bool(info.get("is_runnable"))

            # Funnel counts (unconditional counts)
            if is_syn:
                c_syn += 1
            if is_sem:
                c_sem += 1
            if is_leg:
                c_legal += 1
            if is_run:
                c_run += 1

            # For attempts-to-first, treat None as False
            is_legal_list.append(bool(is_leg))
            is_runnable_list.append(bool(is_run))

            # Nonexistent entity stats (if fields are present)
            nnc = info.get("nb_nonexistent_comps")
            nnl = info.get("nb_nonexistent_loops")
            if nnc is not None:
                nnc = int(nnc)
                nonexist_comp_vals.append(nnc)
                if nnc > 0:
                    nonexistent_comp_scheds += 1
            if nnl is not None:
                nnl = int(nnl)
                nonexist_loop_vals.append(nnl)
                if nnl > 0:
                    nonexistent_loop_scheds += 1

            # Prefix lengths
            acts_len = len(split_actions(sched))
            fia = safe_int(info.get("first_invalid_action"))
            fil = safe_int(info.get("first_illegal_action"))

            if fia is not None:
                first_invalid_vals.append(fia)
                sem_prefix_lens.append(max(0, min(fia, acts_len)))
            else:
                # if semantically valid, prefix is full length; otherwise unknown -> skip
                if is_sem is True:
                    sem_prefix_lens.append(acts_len)

            if fil is not None:
                first_illegal_vals.append(fil)
                legal_prefix_lens.append(max(0, min(fil, acts_len)))
            else:
                if is_leg is True:
                    legal_prefix_lens.append(acts_len)

            # Novelty (only for runnable)
            if is_run:
                ns = norm(sched)
                runnable_schedules_norm.append(ns)
                sk = schedule_sketch(sched)
                runnable_sketches.append(sk)

                if results_dict is not None:
                    if ns not in targets_norm:
                        novel_runnable += 1
                    if sk not in targets_sketch:
                        novel_runnable_sketch += 1

        # attempts-to-first metrics
        att_legal = attempts_to_first(is_legal_list)
        att_run = attempts_to_first(is_runnable_list)

        per_program[prog] = {
            "counts": {
                "total": c_total,
                "syntactic_valid": c_syn,
                "semantic_valid": c_sem,
                "legal": c_legal,
                "runnable": c_run,
            },
            "rates": {
                "syntactic_valid_rate": (c_syn / c_total) if c_total else None,
                "semantic_valid_rate": (c_sem / c_total) if c_total else None,
                "legal_rate": (c_legal / c_total) if c_total else None,
                "runnable_rate": (c_run / c_total) if c_total else None,
                # Optional conditional rates (useful funnel view)
                "semantic_given_syntactic": (c_sem / c_syn) if c_syn else None,
                "legal_given_semantic": (c_legal / c_sem) if c_sem else None,
                "runnable_given_legal": (c_run / c_legal) if c_legal else None,
            },
            "entity_reference": {
                "nonexistent_comp_schedule_rate": (nonexistent_comp_scheds / c_total) if c_total else None,
                "nonexistent_loop_schedule_rate": (nonexistent_loop_scheds / c_total) if c_total else None,
                "mean_nb_nonexistent_comps": mean([float(x) for x in nonexist_comp_vals]),
                "mean_nb_nonexistent_loops": mean([float(x) for x in nonexist_loop_vals]),
            },
            "prefix_diagnostics": {
                "mean_semantic_prefix_len": mean([float(x) for x in sem_prefix_lens]),
                "median_semantic_prefix_len": median([float(x) for x in sem_prefix_lens]),
                "mean_legal_prefix_len": mean([float(x) for x in legal_prefix_lens]),
                "median_legal_prefix_len": median([float(x) for x in legal_prefix_lens]),
                "mean_first_invalid_action": mean([float(x) for x in first_invalid_vals]),
                "mean_first_illegal_action": mean([float(x) for x in first_illegal_vals]),
            },
            "attempts_to_first": {
                "attempts_to_first_legal": att_legal,
                "attempts_to_first_runnable": att_run,
                "note": "Uses schedule_order if provided, else dict insertion order.",
            },
        }

        # Novelty per program (also include unique novelty if you care)
        if results_dict is not None:
            per_program[prog]["novelty"] = {
                "novel_runnable_count": novel_runnable,
                "novel_runnable_rate_over_runnable": (novel_runnable / c_run) if c_run else None,
                "novel_runnable_sketch_count": novel_runnable_sketch,
                "novel_runnable_sketch_rate_over_runnable": (novel_runnable_sketch / c_run) if c_run else None,
            }

        # Update aggregates
        agg_counts["syntactic_valid"] += c_syn
        agg_counts["semantic_valid"] += c_sem
        agg_counts["legal"] += c_legal
        agg_counts["runnable"] += c_run
        agg_counts["nonexistent_comp_schedules"] += nonexistent_comp_scheds
        agg_counts["nonexistent_loop_schedules"] += nonexistent_loop_scheds
        agg_counts["novel_runnable"] += novel_runnable
        agg_counts["novel_runnable_sketch"] += novel_runnable_sketch

        agg_prefix_sem.extend(sem_prefix_lens)
        agg_prefix_legal.extend(legal_prefix_lens)
        agg_first_invalid.extend(first_invalid_vals)
        agg_first_illegal.extend(first_illegal_vals)
        agg_nonexist_comp_vals.extend(nonexist_comp_vals)
        agg_nonexist_loop_vals.extend(nonexist_loop_vals)
        if att_legal is not None:
            agg_attempts_first_legal.append(att_legal)
        if att_run is not None:
            agg_attempts_first_runnable.append(att_run)

    # -------------------------
    # Aggregate summary
    # -------------------------
    total = agg_counts["num_schedules"]
    syn = agg_counts["syntactic_valid"]
    sem = agg_counts["semantic_valid"]
    leg = agg_counts["legal"]
    run = agg_counts["runnable"]

    aggregate = {
        "counts": dict(agg_counts),
        "rates": {
            "syntactic_valid_rate": (syn / total) if total else None,
            "semantic_valid_rate": (sem / total) if total else None,
            "legal_rate": (leg / total) if total else None,
            "runnable_rate": (run / total) if total else None,
            "semantic_given_syntactic": (sem / syn) if syn else None,
            "legal_given_semantic": (leg / sem) if sem else None,
            "runnable_given_legal": (run / leg) if leg else None,
            "nonexistent_comp_schedule_rate": (agg_counts["nonexistent_comp_schedules"] / total) if total else None,
            "nonexistent_loop_schedule_rate": (agg_counts["nonexistent_loop_schedules"] / total) if total else None,
        },
        "entity_reference": {
            "mean_nb_nonexistent_comps": mean([float(x) for x in agg_nonexist_comp_vals]),
            "mean_nb_nonexistent_loops": mean([float(x) for x in agg_nonexist_loop_vals]),
        },
        "prefix_diagnostics": {
            "mean_semantic_prefix_len": mean([float(x) for x in agg_prefix_sem]),
            "median_semantic_prefix_len": median([float(x) for x in agg_prefix_sem]),
            "mean_legal_prefix_len": mean([float(x) for x in agg_prefix_legal]),
            "median_legal_prefix_len": median([float(x) for x in agg_prefix_legal]),
            "mean_first_invalid_action": mean([float(x) for x in agg_first_invalid]),
            "mean_first_illegal_action": mean([float(x) for x in agg_first_illegal]),
        },
        "attempts_to_first": {
            "mean_attempts_to_first_legal": mean([float(x) for x in agg_attempts_first_legal]),
            "median_attempts_to_first_legal": median([float(x) for x in agg_attempts_first_legal]),
            "mean_attempts_to_first_runnable": mean([float(x) for x in agg_attempts_first_runnable]),
            "median_attempts_to_first_runnable": median([float(x) for x in agg_attempts_first_runnable]),
            "note": "Uses schedule_order if provided, else dict insertion order.",
        },
        "novelty": {
            "novel_runnable_count": agg_counts["novel_runnable"],
            "novel_runnable_sketch_count": agg_counts["novel_runnable_sketch"],
            "novel_runnable_rate_over_runnable": (agg_counts["novel_runnable"] / run) if run else None,
            "novel_runnable_sketch_rate_over_runnable": (agg_counts["novel_runnable_sketch"] / run) if run else None,
            "note": "Novelty is computed only if results_dict is provided; otherwise counts will be 0.",
        },
    }

    return {"per_program": per_program, "aggregate": aggregate}

def print_feasibility_aggregate_report(
    report: Dict[str, Any],
    *,
    title: str = "Feasibility Metrics (Part 2) Aggregate",
    float_digits: int = 4,
    file=None,
) -> None:
    """
    Pretty-print only the aggregate part of the output from evaluate_feasibility_metrics().
    """
    if file is None:
        import sys
        file = sys.stdout

    agg = report.get("aggregate", {})
    counts = agg.get("counts", {})
    rates = agg.get("rates", {})
    ent = agg.get("entity_reference", {})
    pref = agg.get("prefix_diagnostics", {})
    att = agg.get("attempts_to_first", {})
    nov = agg.get("novelty", {})

    def f(x: Optional[float]) -> str:
        if x is None:
            return "NA"
        return f"{x:.{float_digits}f}"

    def i(x: Any) -> str:
        return "NA" if x is None else str(x)

    def pct(x: Optional[float]) -> str:
        if x is None:
            return "NA"
        return f"{100.0 * x:.{max(1, float_digits-2)}f}%"

    print("=" * 72, file=file)
    print(title, file=file)
    print("-" * 72, file=file)

    print(f"Programs:  {i(counts.get('num_programs'))}", file=file)
    print(f"Schedules: {i(counts.get('num_schedules'))}", file=file)

    print("-" * 72, file=file)
    print("Funnel (counts / rates):", file=file)
    print(f"  syntactically valid: {i(counts.get('syntactic_valid')):>8s}  ({pct(rates.get('syntactic_valid_rate'))})", file=file)
    print(f"  semantically valid:  {i(counts.get('semantic_valid')):>8s}  ({pct(rates.get('semantic_valid_rate'))})", file=file)
    print(f"  legal:               {i(counts.get('legal')):>8s}  ({pct(rates.get('legal_rate'))})", file=file)
    print(f"  runnable:            {i(counts.get('runnable')):>8s}  ({pct(rates.get('runnable_rate'))})", file=file)

    print("Conditional funnel:", file=file)
    print(f"  semantic | syntactic: {pct(rates.get('semantic_given_syntactic'))}", file=file)
    print(f"  legal    | semantic:  {pct(rates.get('legal_given_semantic'))}", file=file)
    print(f"  runnable | legal:     {pct(rates.get('runnable_given_legal'))}", file=file)

    print("-" * 72, file=file)
    print("Entity reference errors:", file=file)
    print(f"  schedules with nonexistent comps: {i(counts.get('nonexistent_comp_schedules')):>8s}  ({pct(rates.get('nonexistent_comp_schedule_rate'))})", file=file)
    print(f"  schedules with nonexistent loops: {i(counts.get('nonexistent_loop_schedules')):>8s}  ({pct(rates.get('nonexistent_loop_schedule_rate'))})", file=file)
    print(f"  mean #nonexistent comps (when available): {f(ent.get('mean_nb_nonexistent_comps'))}", file=file)
    print(f"  mean #nonexistent loops (when available): {f(ent.get('mean_nb_nonexistent_loops'))}", file=file)

    print("-" * 72, file=file)
    print("Prefix diagnostics (action index-based):", file=file)
    print(f"  mean semantic prefix len:   {f(pref.get('mean_semantic_prefix_len'))}", file=file)
    print(f"  median semantic prefix len: {f(pref.get('median_semantic_prefix_len'))}", file=file)
    print(f"  mean legal prefix len:      {f(pref.get('mean_legal_prefix_len'))}", file=file)
    print(f"  median legal prefix len:    {f(pref.get('median_legal_prefix_len'))}", file=file)
    print(f"  mean first invalid action:  {f(pref.get('mean_first_invalid_action'))}", file=file)
    print(f"  mean first illegal action:  {f(pref.get('mean_first_illegal_action'))}", file=file)

    print("-" * 72, file=file)
    print("Attempts to first success (depends on generation order):", file=file)
    print(f"  mean attempts to first legal:     {f(att.get('mean_attempts_to_first_legal'))}", file=file)
    print(f"  median attempts to first legal:   {f(att.get('median_attempts_to_first_legal'))}", file=file)
    print(f"  mean attempts to first runnable:  {f(att.get('mean_attempts_to_first_runnable'))}", file=file)
    print(f"  median attempts to first runnable:{f(att.get('median_attempts_to_first_runnable'))}", file=file)

    # Novelty (if present)
    if nov:
        print("-" * 72, file=file)
        print("Novelty among runnable schedules:", file=file)
        print(f"  novel runnable (exact string): {i(nov.get('novel_runnable_count'))}", file=file)
        print(f"  novel runnable (sketch):       {i(nov.get('novel_runnable_sketch_count'))}", file=file)
        print(f"  novel runnable rate (exact):   {pct(nov.get('novel_runnable_rate_over_runnable'))}", file=file)
        print(f"  novel runnable rate (sketch):  {pct(nov.get('novel_runnable_sketch_rate_over_runnable'))}", file=file)

    print("=" * 72, file=file)


