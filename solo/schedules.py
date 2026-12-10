"""Schedule string formats (paper, §4.3 "Program and schedule representations").

A schedule is a sequence of transformations, written as one string with comp-level names, e.g.
    comp00.Interchange(L0,L1)+comp01.Tile2D(L1,L2,32,64)+comp01.Unroll(L-1,8)
compNN is the program's NN-th computation (the name mapping per program is in the expert files' mapping_dict),
L<i> a loop level, L-1 the innermost. Formats handled here:
  - the model's tokens ("semantic split"): comp00 Interchange L0 L1 comp01 ... <-> the string
  - TiraLib's schedule syntax with the real computation names <-> the string (for compiling and timing)
The empty string is the empty schedule (no transformation).
"""
import re
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Any
from tqdm.auto import tqdm


def lm_schedule_string_to_semantic_split(schedule_str):
    return schedule_str.replace(',', " ").replace('+', " ").replace('(', " ").replace(')', " ").replace('.', " ").replace("  "," ").strip().split(" ")
def lm_schedule_string_to_action_split(schedule_str):
    return schedule_str.replace('+', " ").replace("  "," ").strip().split(" ")
def action_split_to_lm_schedule_string(tokens):
    return '+'.join(tokens)
def sematic_split_to_lm_schedule_string(tokens, miss="<MISS>"):
    """
    Convert a model output like:
      ["comp00","Interchange","L0","L1","comp00","Parallelize","L0","comp00","Unroll","L2","8"]
    into a lm schedule string:
      "comp00.Interchange(L0,L1)+comp00.Parallelize(L0)+comp00.Unroll(L2,8)"

    Robustness goals:
      - Never crash on malformed sequences.
      - If comp/op/loop/param is missing => fill with `miss` (or "compMISS" for missing comp).
      - If extra tokens/params are present => ignore them (they will be skipped).
      - If an op appears without a preceding comp => use compMISS.
      - If a new action starts while still expecting args => pad remaining args with MISS.
    """
    import re

    if tokens is None or len(tokens)<2:
        return ""

    # Coerce everything to strings (avoid crashes if tokens contain ints, None, etc.)
    toks = [("" if t is None else str(t)) for t in tokens]




    # Canonical op names + expected argument "types"
    # Types: "loop", "int", "comp"
    op_specs = {
        "parallelize": ("Parallelize", ["loop"]),
        "reverse":     ("Reverse",     ["loop"]),
        "unroll":      ("Unroll",      ["loop", "int"]),
        "interchange": ("Interchange", ["loop", "loop"]),
        "tile2d":      ("Tile2D",      ["loop", "loop", "int", "int"]),
        "tile3d":      ("Tile3D",      ["loop", "loop", "loop", "int", "int", "int"]),
        "skew":        ("Skew",        ["loop", "loop", "int", "int"]),
        "fuse":        ("Fuse",        ["comp", "loop"]),
        # add more ops here if needed (e.g., Vectorize, Split, etc.)
    }

    # comp_re = re.compile(r"^comp\d+$", re.IGNORECASE)
    loop_re = re.compile(r"^[lL]-?\d+$")          # accepts L0, L1, L-1, etc.
    int_re  = re.compile(r"^-?\d+$")              # integer params like 16, 64, -1
    def is_loop(t): return bool(loop_re.match(t))
    def is_int(t):  return bool(int_re.match(t))
    def is_comp(t): return bool(not is_loop(t) and not is_int(t) and t not in op_specs.keys() and '<' not in t) # it is a comp if it is not a loop, not an int, not an op, and does not contain '<' (special tokens)


    def op_canon_and_spec(tok):
        if tok is None:
            return None
        key = tok.lower()
        return op_specs.get(key, None)  # (CanonicalName, [arg_types]) or None

    def format_action(comp, op, args):
        # Always emit something parseable-looking for offline eval.
        arg_str = ",".join(args)
        return f"{comp}.{op}({arg_str})"

    actions = []
    i = 0
    n = len(toks)

    while i < n:
        t = toks[i]

        start_with_comp = is_comp(t)
        start_with_op = (op_canon_and_spec(t) is not None)

        if not start_with_comp and not start_with_op:
            i += 1
            continue

        # Determine comp
        if start_with_comp:
            comp = t  # keep original casing as emitted
            i += 1
        else:
            comp = "comp" + miss  # op without comp
            # do not consume t here; t is the op token

        # Determine op
        op = miss
        spec = []
        if i < n and op_canon_and_spec(toks[i]) is not None:
            op, spec = op_canon_and_spec(toks[i])
            i += 1
        elif not start_with_comp and start_with_op:
            # We started with an op at toks[i] (t), consume it
            op, spec = op_canon_and_spec(t)
            i += 1
        else:
            # Missing op after comp -> keep op=MISS, spec=[]
            pass

        # Read args according to spec, padding with MISS if needed.
        args = []
        for arg_type in spec:
            if i >= n:
                args.append(miss)
                continue

            nxt = toks[i]

            # If we see a likely start of a new action, don't consume it; pad current arg.
            # BUT: allow compXX if the expected arg is a comp target (e.g., Fuse(..., compYY)).
            if (op_canon_and_spec(nxt) is not None) or (is_comp(nxt) and arg_type != "comp"):
                args.append(miss)
                continue

            # Consume token as candidate arg
            i += 1

            if arg_type == "loop":
                args.append(nxt if is_loop(nxt) else miss)
            elif arg_type == "int":
                args.append(nxt if is_int(nxt) else miss)
            elif arg_type == "comp":
                args.append(nxt if is_comp(nxt) else "comp" + miss)
            else:
                # Unknown arg type: accept raw token
                args.append(nxt if nxt else miss)

        actions.append(format_action(comp, op, args))

        # Ignore stray extra tokens until we reach the next comp/op start
        # (the outer loop already skips non-comp/non-op tokens)

    return "+".join(actions)


def lm_schedule_string_to_tiralib(lm_sched_str, new_name_to_orig_name_mapping_dict=None):
    #assume the schedule is well formed, no <MISS> token or anything.
    #assumes fusion format to be comp.Fuse(comp, LX)
    if lm_sched_str=='':
        return ''
    
    if new_name_to_orig_name_mapping_dict is not None:
        def mapping_func(x):
            if x in new_name_to_orig_name_mapping_dict:
                return new_name_to_orig_name_mapping_dict[x] if type(new_name_to_orig_name_mapping_dict[x]) is str else new_name_to_orig_name_mapping_dict[x][0] # name_level mapping maps to str while block_level maps to list. In the later case we take the first comp
            else:
                raise ValueError(f"{x} from {lm_sched_str} not found in new_name_to_orig_name_mapping_dict {new_name_to_orig_name_mapping_dict}")
    else:
        mapping_func = lambda x: x
    lm_sched_str = lm_sched_str.replace(' ','')
    lm_sched_str_actions = lm_sched_str.split('+')
    tiralib_sched_str_actions = []
    for action in lm_sched_str_actions:
        target_comp = re.findall(r'(\w+)\.', action)
        assert len(target_comp:=re.findall(r'(\w+)\.', action))==1
        target_comp = target_comp[0]
        if action.startswith(f'{target_comp}.Fuse'):
            assert len(comp := re.findall(r'Fuse\((\w+),L\d+',action))==1
            comp = comp[0]
            assert len(loop := re.findall(r'Fuse\(\w+,(L\d+)\)',action))==1
            loop = loop[0]
            tiralib_sched_str_actions.append(f"F({loop},comps=['{mapping_func(target_comp)}','{mapping_func(comp)}'])")
        elif action.startswith(f'{target_comp}.Reverse'):
            assert len(loop := re.findall(r'Reverse\((L\d+)\)',action))==1
            loop = loop[0]
            tiralib_sched_str_actions.append(f"R({loop},comps=['{mapping_func(target_comp)}'])")
        elif action.startswith(f'{target_comp}.Interchange'):
            assert len(loops := re.findall(r'Interchange\((L\d+),(L\d+)\)',action))==1, action
            loop1,loop2 = loops[0]
            tiralib_sched_str_actions.append(f"I({loop1},{loop2},comps=['{mapping_func(target_comp)}'])")
        elif action.startswith(f'{target_comp}.Tile2D'):
            assert len(loops_params := re.findall(r'Tile2D\((L\d+),(L\d+),(\d+),(\d+)\)',action))==1
            loop1,loop2,fact1,fact2 = loops_params[0]
            tiralib_sched_str_actions.append(f"T2({loop1},{loop2},{fact1},{fact2},comps=['{mapping_func(target_comp)}'])")
        elif action.startswith(f'{target_comp}.Tile3D'):
            assert len(loops_params := re.findall(r'Tile3D\((L\d+),(L\d+),(L\d+),(\d+),(\d+),(\d+)\)',action))==1
            loop1,loop2,loop3,fact1,fact2,fact3 = loops_params[0]
            tiralib_sched_str_actions.append(f"T3({loop1},{loop2},{loop3},{fact1},{fact2},{fact3},comps=['{mapping_func(target_comp)}'])")
        elif action.startswith(f'{target_comp}.Parallelize'):
            assert len(loop := re.findall(r'Parallelize\((L\d+)\)',action))==1
            loop = loop[0]
            tiralib_sched_str_actions.append(f"P({loop},comps=['{mapping_func(target_comp)}'])")
        elif action.startswith(f'{target_comp}.Skew'):
            assert len(loops_params := re.findall(r'Skew\((L\d+),(L\d+),(-?\d+),(-?\d+)\)',action))==1
            loop1,loop2,fact1,fact2 = loops_params[0]
            tiralib_sched_str_actions.append(f"S({loop1},{loop2},{fact1},{fact2},comps=['{mapping_func(target_comp)}'])")
        elif action.startswith(f'{target_comp}.Unroll'):
            assert len(loops_params := re.findall(r'Unroll\((L-?\d+),(\d+)\)',action))==1
            loop1,fact1 = loops_params[0]
            tiralib_sched_str_actions.append(f"U({loop1},{fact1},comps=['{mapping_func(target_comp)}'])")
        else:
            raise Exception(f'Unknow trasformation encountered in {action}')
            pass
    return '|'.join(tiralib_sched_str_actions)





def trim_comps_tiralib_sched_str(s: str) -> str:
    # Used for testing only, not used anywhere else
    def repl(match):
        func = match.group("func")
        comps = match.group("comps")

        # Split comps, strip quotes/spaces
        items = [c.strip() for c in comps.split(",") if c.strip()]

        if not items:
            return match.group(0)

        # Keep 2 for F, otherwise keep 1
        keep = 2 if func == "F" else 1
        new_comps = ", ".join(items[:keep])

        return f"{func}({match.group('args')},comps=[{new_comps}])"

    pattern = re.compile(
        r"(?P<func>[A-Z][A-Za-z0-9]*)\("
        r"(?P<args>[^)]*?)"
        r",\s*comps=\[(?P<comps>[^\]]*)\]\)"
    )

    return pattern.sub(repl, s)

def tiralib_sched_str_to_lm_sched_str(sched_str, orig_name_to_new_name_mapping_dict=None):
    if orig_name_to_new_name_mapping_dict is None:
        mapping_func = lambda x: x
    else:
        mapping_func = lambda x: orig_name_to_new_name_mapping_dict[x]
    sched_str = sched_str.replace(" ","")
    comp_groups_strings = re.findall(r"comps=\[([\w\d',]+)\]",sched_str)
    comp_groups = [r.replace("'","").split(',') for r in comp_groups_strings]
    fusion_actions = re.findall(r"F\([^\)]+\)", sched_str)
    for fusion_action in fusion_actions:
        fusion_tuples = re.findall(r"comps=\['?(\w+)'?,'?(\w+)'?\]", fusion_action)
        assert len(fusion_tuples)==1
        comp1,comp2= fusion_tuples[0]
        sched_str = re.sub(rf"F\((L\d+),comps=\[[^\]]+\]\)", rf"{mapping_func(comp1)}.F({mapping_func(comp2)},\1)", sched_str)
    for i,comp_group in enumerate(comp_groups):
        first_comp = comp_group[0]
        sched_str = re.sub(rf"([ISRPTU][23]?\([L\d,-]+),comps=\[{comp_groups_strings[i]}\]\)", rf"{mapping_func(first_comp)}.\1)", sched_str)

    sched_str = sched_str.replace("F(", "Fuse(")\
                         .replace("S(", "Skew(")\
                         .replace("I(", "Interchange(")\
                         .replace("R(", "Reverse(")\
                         .replace("P(", "Parallelize(")\
                         .replace("T2(", "Tile2D(")\
                         .replace("T3(", "Tile3D(")\
                         .replace("U(", "Unroll(")
    sched_str = sched_str.replace("|","+")
    return sched_str

def extract_comp_levels_tuples_from_tlib_sched(s):
    out = []
    for token in s.split('|'):
        levels = re.findall(r'\bL(-?\d+)\b', token)
        m = re.search(r'comps\s*=\s*\[([^\]]*)\]', token)
        if not levels or not m:
            continue
        comps = [c.strip().strip("'\"") for c in m.group(1).split(',') if c.strip()]
        out.extend((c, int(l)) for c in comps for l in levels)
    return out

def extract_comp_levels_tuples_from_lm_sched(s):
    out = []
    for token in s.split('+'):
        levels = re.findall(r'\bL(-?\d+)\b', token)
        comp = re.search(r'(\w+)\.', token)
        if not levels or not comp:
            continue
        out.extend((comp.group(1), int(l)) for l in levels)
    return out