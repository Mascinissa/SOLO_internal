"""Load the frozen results bundle (results/, see results/README.md) into deployed times per system.

Program set: the 150 PolyBench programs. SOLO cannot represent deriche: on its 5 sizes SOLO deploys the
untransformed program at every budget."""
import gzip, json, os, re
from solo.evaluation.metrics import usable_time, deploy_untimed, deploy_timed
from solo.evaluation.policies import solo_at_m

RESULTS = os.environ.get("SOLO_RESULTS", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"))
SIZES = ["MINI", "SMALL", "MEDIUM", "LARGE", "XLARGE"]

def load(name):
    with gzip.open(os.path.join(RESULTS, name), "rt") as f:
        return json.load(f)

_B = load("polybench_baselines.json.gz")["programs"]
PROGRAMS = sorted(_B)
EXPERT = {p: _B[p]["expert_time"] for p in PROGRAMS}
T0 = {p: _B[p]["t0"] for p in PROGRAMS}
GCC = {p: _B[p]["gcc_O3"] for p in PROGRAMS}
PLUTO = {p: _B[p]["pluto"] for p in PROGRAMS}
DERICHE = {p for p in PROGRAMS if p.startswith("function_deriche_")}
kernel = lambda p: p[len("function_"):].rsplit("_", 1)[0]
size = lambda p: p.rsplit("_", 1)[1]


def single_shot(rec):
    """{prog: (deployed time, rejected?)} for a single-shot prediction file (SOLO@0 seed or stage 1)"""
    out = {}
    for p in PROGRAMS:
        if p in DERICHE or p not in rec["programs"]: out[p] = (T0[p], False); continue
        t = usable_time(rec["programs"][p]["measurement"], T0[p])
        out[p] = (deploy_untimed(t, T0[p]), t is None)
    return out

def solo0(seeds=range(7)):  return {f"s{i}": single_shot(load(f"solo0/seed{i}.json.gz")) for i in seeds}
def stage1():               return single_shot(load("stage1.json.gz"))

_L = None
def _looper():
    global _L
    if _L is None:
        d = load("looper_costmodel_top30.json.gz")["programs"]
        _L = {p: [usable_time(c["measurement"], T0[p]) for c in d[p]] for p in PROGRAMS}
    return _L

def looper_top1():
    out = {}
    for p, ranked in _looper().items():
        if not ranked: out[p] = (T0[p], False); continue            # LOOPer kept the untransformed program
        out[p] = (deploy_untimed(ranked[0], T0[p]), ranked[0] is None)
    return out

def looper_best_of(M):
    return {p: deploy_timed(min([t for t in r[:M] if t is not None], default=None), T0[p]) for p, r in _looper().items()}

_F = {}
def frontier(seed, B=30):
    if seed not in _F: _F[seed] = load(f"frontier/seed{seed}.json.gz")["decodes"]
    return _F[seed][f"BS{B}"]

def solo_at_M(M, seeds=range(5)):
    """FilterM: legality-check the beam-30 list in rank order, time the first M legal, keep the fastest
    (or the untransformed program if all are slower)."""
    out = {}
    for i in seeds:
        F = frontier(i); d = {}
        for p in PROGRAMS:
            if p in DERICHE or p not in F: d[p] = T0[p]; continue
            ranked = [(bool((c["measurement"] or {}).get("success")), usable_time(c["measurement"], T0[p])) for c in F[p]]
            d[p] = solo_at_m(ranked, T0[p], M)
        out[f"s{i}"] = d
    return out
