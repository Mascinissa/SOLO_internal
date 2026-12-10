"""Assemble the data release (the `data_root` of configs/data.yaml) from the research workspace.

    python internal/make_data_release.py --src <research workspace>/verbose-enigma --out solo-data
    python internal/make_data_release.py ... --archive      # also write solo-data-<part>.tar.gz files for upload

Files keep their content; only names change (MANIFEST.tsv maps each one to its original name and md5). The program
sources are slimmed: of LOOPer's exploration zips (16 GB) only the generator .cpp files are kept, which is all the
measurement code reads. The full traces are LOOPerSet.
"""
import argparse, hashlib, os, shutil, tarfile, zipfile

REPR = "autoEncoders/program_autoencoder/experiments/baseline_pretrain_1.5m_20260418_111226"
COPY = {  # release path: original path (relative to --src)
    "representations/train_42k.pkl": f"{REPR}/progRepr_1000000-1011600-42k.pkl",
    "representations/train_108k.pkl": f"{REPR}/progRepr_1012000-1136591-108k.pkl",
    "representations/synthetic_heldout.pkl": f"{REPR}/progRepr_perfSet2k_1136919-1139519_2k.pkl",
    "representations/polybench.pkl": "data/progRepr_benchmarks_cameraready.pkl",
    "splits.json": "data/splitFile_1000000-1136591.json",
    "expert/training.json": "data/topScheds_1000000-1136591_compMap_autoSkewUnroll.json",
    "expert/synthetic_heldout.json": "data/topScheds_perfSet2k_1136919-1139519_compMap_TiralibRun-TiralibRank_autoSkewUnroll.json",
    "expert/polybench.json": "data/topScheds_benchmarks_compMap_TlibRunLooperRank_PlB-OMP_autoSkewUnroll_cameraready.json",
    "stage2/top5_runtimes.json": "data/onPolicy_training_perf_measurments_BS5.json",
    "stage2/untransformed_runtimes.json": "data/performance_results_training_BSinit.json",
    "stage2/top15_legality.json": "data/onPolicy_training_feasibility_BS15.json",
    "stage2/reference/anchor_targets.json": "data/relabel_runtime_v1.json",
    "stage2/reference/legal_set.json": "data/calib_v1.json",
    "stage2/reference/legal_and_rejected_sets.json": "data/calib_v1_legality_hardSFT.json",
    "sources/polybench.zip": "data/cppsZip_benchmarksPlBH.zip",
    "polybench_looper.zip": "data/explrZip_benchmarks.zip",
}
SLIM = {  # release zip: LOOPer exploration zips whose generator .cpp files it keeps
    "sources/training_generators.zip": ["data/explrZip_1000000-1011600-42k.zip", "data/explrZip_1012000-1136591-108k.zip"],
    "sources/synthetic_heldout_generators.zip": ["data/explrZip_perfSet2k_1136919-1139519_2k.zip"],
}
# archives for upload (GitHub release assets: < 2 GB each)
PARTS = {"core": ["representations", "splits.json", "expert", "stage2", "MANIFEST.tsv", "README.md"],
         "sources": ["sources", "polybench_looper.zip"]}
README = """# SOLO data release
Set `data_root` in configs/data.yaml to this directory. MANIFEST.tsv: release name, original name, md5.
- representations/  model inputs (program representation per program)
- splits.json        training / validation split of the synthetic programs
- expert/            LOOPer's execution-guided schedules (+ times, comp-name mapping) per program: the expert
- stage2/            the stage-1 model's own candidates, measured: top5_runtimes (model's top 5 + expert's top 5),
                     top15_legality (model's top 15), untransformed_runtimes (t0)
  reference/         the paper's stage-2 training files: anchor_targets, legal_set, legal_and_rejected_sets
                     (the tests check the builders against them)
- sources/           program sources to compile and time (training / synthetic held-out generators; PolyBench as executed)
- polybench_looper.zip  LOOPer's annotations and search log for PolyBench
"""


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="the research workspace's verbose-enigma/ (internal/README.md)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--archive", action="store_true")
    a = ap.parse_args()
    rows = []
    for dst, src in COPY.items():
        d = os.path.join(a.out, dst); os.makedirs(os.path.dirname(d), exist_ok=True)
        if not os.path.exists(d): shutil.copyfile(os.path.join(a.src, src), d)
        rows.append((dst, src, md5(d))); print("ok", dst)
    for dst, srcs in SLIM.items():
        d = os.path.join(a.out, dst)
        if not os.path.exists(d):
            with zipfile.ZipFile(d + ".tmp", "w", zipfile.ZIP_DEFLATED) as o:
                for s in srcs:
                    with zipfile.ZipFile(os.path.join(a.src, s)) as z:
                        for n in z.namelist():
                            if n.endswith("_generator.cpp"): o.writestr(n, z.read(n))
            os.replace(d + ".tmp", d)
        rows.append((dst, " + ".join(f"{s} (generators only)" for s in srcs), md5(d))); print("ok", dst)
    with open(os.path.join(a.out, "MANIFEST.tsv"), "w") as f:
        f.write("release_path\toriginal_path\tmd5\n"); f.writelines("\t".join(r) + "\n" for r in rows)
    with open(os.path.join(a.out, "README.md"), "w") as f: f.write(README)
    if a.archive:
        for part, items in PARTS.items():
            t = os.path.join(os.path.dirname(os.path.abspath(a.out)), f"solo-data-{part}.tar.gz")
            with tarfile.open(t, "w:gz") as tf:
                for i in items: tf.add(os.path.join(a.out, i), arcname=os.path.join("solo-data", i))
            print(f"wrote {t} ({os.path.getsize(t) >> 20} MB)")


if __name__ == "__main__":
    main()
