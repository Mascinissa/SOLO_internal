"""Program -> model input. Turns Tiramisu programs into the representation SOLO reads, plus the comp-level name
mapping (compNN <-> computation name) that the model's schedules use.

    python -m solo.representation.build --annotations annots.zip --out representations.pkl --mapping mapping.json
    python -m solo.representation.build --generators gens.zip --out representations.pkl --mapping mapping.json   # extracts annotations first (TiraLib)

Pipeline (the one that built the paper's inputs):
  1. annotations  TiraLib/Tiramisu program annotation of each generator (loops, computations, accesses, expressions)
  2. computations each computation's expression tree -> token sequence -> computation autoencoder -> one vector
  3. program      loop tree + computation vectors -> the per-node vector sequence the model reads

IMPORTANT (see docs/PITFALLS.md): the computation encoding uses the annotation field
`simplified_expression_representation`, which Tiramisu computes at extraction time. A different Tiramisu build can
order operands differently ((a+b)+c vs a+(b+c)) and so give a different model input for the SAME program. Extract
annotations with the pinned Tiramisu build (README) or reuse the annotations shipped with the data.
"""
import argparse, json, os, pickle, tempfile, zipfile

import torch

from solo.representation.computation import get_expressions_list
from solo.representation.computation_model import comp_autoencoder_mean, batch_expression_sequences
from solo.representation.program import load_annotations_from_zip, get_programs_representation_list, get_absolute_order

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AE_CKPT = os.path.join(REPO, "checkpoints/autoencoder/computation_ae.pt")
AE_CFG = dict(in_dim=64, hidden_dim=60, num_heads=4, num_layers=4)


def comp_name_mapping(annot):
    """compNN <-> computation name, ordered by absolute order in the program (as in the expert lists and the model)"""
    names = sorted(annot["computations"], key=lambda c: get_absolute_order(c, annot))
    n2o = {f"comp{i:02d}": c for i, c in enumerate(names)}
    return {"new_name_to_orig_name": n2o, "orig_name_to_new_name": {v: k for k, v in n2o.items()}}


def computation_embeddings(programs, device="cpu", batch_size=1024, ckpt=AE_CKPT):
    expressions = get_expressions_list(programs)                    # {(prog, comp): token sequence}
    model = comp_autoencoder_mean(AE_CFG["in_dim"], AE_CFG["hidden_dim"], AE_CFG["num_heads"], AE_CFG["num_layers"], device=device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True)); model.to(device).eval()
    maxlen = model.pe.pos_embedding.shape[0]                        # as in the original pipeline: skip over-long expressions
    keep = {k: v for k, v in expressions.items() if len(v) <= maxlen}
    for k in set(expressions) - set(keep): print(f"warning: skipping computation {k}: expression longer than {maxlen}")
    batches, masks, origins = batch_expression_sequences(list(keep.values()), list(keep.keys()), batch_size, device=device)
    emb = {}
    with torch.no_grad():
        for x, m, o in zip(batches, masks, origins):
            z = model.get_mean_encoded_seq_batched(x.to(device), m.to(device)).squeeze(0).cpu()
            for i, (prog, comp) in enumerate(o):
                emb.setdefault(prog, {})[comp] = z[i].tolist()
    return emb


def extract_annotations(generators_zip, out_zip):
    """run TiraLib on each <prog>/<prog>_generator.cpp; needs TiraLib + Tiramisu (pinned versions, see README)"""
    from tiralib.config import BaseConfig
    from tiralib.tiramisu import TiramisuProgram
    if not getattr(BaseConfig, "base_config", None):
        BaseConfig.init(os.environ.get("TIRALIB_CONFIG", "config.yaml"))
    with zipfile.ZipFile(generators_zip) as src, zipfile.ZipFile(out_zip, "w") as dst:
        for n in sorted(x for x in src.namelist() if x.endswith("_generator.cpp")):
            prog = os.path.basename(n)[: -len("_generator.cpp")]
            with tempfile.TemporaryDirectory() as d:
                f = os.path.join(d, f"{prog}_generator.cpp"); open(f, "wb").write(src.read(n))
                p = TiramisuProgram.from_file(f, load_annotations=True)
            dst.writestr(f"{prog}/{prog}_annotations.json", json.dumps(p.annotations))
            print("annotated", prog, flush=True)


def build(annotations_zip, device="cpu"):
    programs = load_annotations_from_zip(annotations_zip)
    reprs = get_programs_representation_list(programs, computation_embeddings(programs, device))
    mapping = {p: comp_name_mapping(a.get("program_annotation", a)) for p, a in programs.items()}
    return reprs, mapping


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--annotations", help="zip of <prog>/<prog>_annotations.json (or LOOPer _explored_schedules.json)")
    g.add_argument("--generators", help="zip of <prog>/<prog>_generator.cpp (annotations are extracted with TiraLib)")
    ap.add_argument("--out", required=True); ap.add_argument("--mapping", required=True)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    ann = a.annotations
    if a.generators:
        ann = a.out + ".annotations.zip"; extract_annotations(a.generators, ann)
    reprs, mapping = build(ann, a.device)
    pickle.dump(reprs, open(a.out, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    json.dump(mapping, open(a.mapping, "w"), indent=1)
    print(f"{len(reprs)} programs -> {a.out}; mapping -> {a.mapping}")
