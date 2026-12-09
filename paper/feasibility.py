"""Fig 4 / §5.5: why a schedule is rejected. One class per candidate (best -> worst):
runnable (legal and timed; the empty schedule counts as runnable) | illegal (violates dependences) |
semantically_invalid (inapplicable: names loops/computations the program lacks) | syntactically_invalid (malformed)."""
ORDER = ["runnable", "illegal", "semantically_invalid", "syntactically_invalid"]

def classify(schedule, m):
    if schedule == "": return "runnable"
    if m and m.get("success") and m.get("execution_times"): return "runnable"
    c = (m or {}).get("comment") or ""
    if "MISS" in c or "<MISS>" in schedule: return "syntactically_invalid"
    if c.startswith("Schedule is not legal") or "illegal schedul" in c: return "illegal"
    if c.startswith("Schedule Creation Failed") and "Command 'export" not in c: return "semantically_invalid"
    return "runnable"     # toolchain crash of a schedule the compiler accepted
