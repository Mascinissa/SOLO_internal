"""Fig 4 classification (reconstructed; the original code was not saved). One class per candidate schedule:
runnable (legal and timed, incl. the empty schedule) | illegal (dependence violation) | semantic (inapplicable:
names/levels that don't exist) | syntactic (<MISS> tokens). Toolchain crashes of legal schedules are counted per CRASH."""
def classify(sched, x, CRASH="runnable"):
    if sched == "": return "runnable"
    if x is None: return "missing"
    if x.get("success") and x.get("execution_times"): return "runnable"
    c = x.get("comment") or ""
    if "MISS" in c or "<MISS>" in sched: return "syntactic"
    if c.startswith("Schedule is not legal") or "illegal schedul" in c: return "illegal"
    if c.startswith("Schedule Creation Failed") and "Command 'export" not in c: return "semantic"
    return CRASH                     # server/compile crash of a schedule TiraLib accepted
ORDER = ["runnable", "illegal", "semantic", "syntactic"]
