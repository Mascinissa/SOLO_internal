"""Deployment policies (paper, §4.6): SOLO@0 = single_shot, SOLO@M = solo_at_m, and best_of_k for a timed baseline.

`ranked` is a list of (legal: bool, time: float|None) in the model's rank order (beam order), where time is the
usable representative time (solo.evaluation.metrics.usable_time) and legal is the compiler's verdict.
All return the deployed time; t0 is the untransformed program's time.
"""
from solo.evaluation.metrics import deploy_timed, deploy_untimed


def single_shot(ranked, t0):
    """SOLO@0: deploy the top-ranked candidate without timing it (rejected -> untransformed)."""
    if not ranked: return t0
    legal, t = ranked[0]
    return deploy_untimed(t if legal else None, t0)


def solo_at_m(ranked, t0, M):
    """SOLO@M (paper's policy): legality-check in rank order, time the first M legal candidates, deploy the
    fastest, or the untransformed program if every timed candidate is slower."""
    ts = [t for legal, t in ranked if legal and t is not None][:M]
    return deploy_timed(min(ts) if ts else None, t0)


def best_of_k(ranked, t0, K):
    """Time all of the top-K candidates (no legality filter), deploy the fastest legal one."""
    ts = [t for legal, t in ranked[:K] if legal and t is not None]
    return deploy_timed(min(ts) if ts else None, t0)
