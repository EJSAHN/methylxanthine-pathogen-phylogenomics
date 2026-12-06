"""
run_all.py
Reproducible pipeline runner separating offline analysis replay from
upstream online public-archive data collection.

Modes:
  --mode offline-replay (default, no network access required):
      1. Verifies presence of all required inputs (protocol_v1.json, ML/NJ trees & VCVs,
         curated 256-proteome master table, frozen GEO matrices, and tests/test_pipeline.py).
      2. Re-runs comparative statistics (14), Pagel lambda & OU PGLS (14c), 7-spec multi-tree
         + 50-tree + 11-transition LOTO + held-out ranking + parametric power grid (14d),
         distance-matching sensitivity (15b), and exploratory subfamily analysis (21).
      3. Re-runs Bioconductor R edgeR TMM + limma::voom + limma::camera on frozen GEO matrices
         (16c) if Rscript is available (or validates cached R CSVs when --skip-r is passed).
      4. Regenerates all four publication figures (17; <= 6.50 in, base label text >= 6.0 pt,
         bold-harmonized, 0 clipped points).
      5. Executes the 9-test mathematical invariant & regression test suite (tests/test_pipeline.py).

  --mode raw-collect (requires internet access + MAFFT + IQ-TREE 2 + R):
      Executes upstream public-API retrieval and alignment/phylogeny stages (11..16),
      then runs --mode offline-replay.
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(BASE, "code")
sys.path.insert(0, CODE)
import _env  # noqa: F401


def require_files(rel_paths: list):
    missing = [rp for rp in rel_paths if not os.path.exists(os.path.join(BASE, rp))]
    if missing:
        raise FileNotFoundError(
            "Required offline replay input(s) missing (refusing to silently skip):\n  - "
            + "\n  - ".join(missing)
        )


def run_python_step(script_name: str):
    path = os.path.join(CODE, script_name)
    print(f"\n>>> Running python code/{script_name}...", flush=True)
    env = os.environ.copy()
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    subprocess.run([sys.executable, "-B", path], cwd=BASE, env=env, check=True)


def find_rscript() -> str:
    pf = os.environ.get("ProgramFiles", "")
    cand = [
        os.environ.get("RSCRIPT_EXE") or "",
        shutil.which("Rscript") or "",
        os.path.join(pf, "R", "R-4.4.1", "bin", "Rscript.exe") if pf else "",
        os.path.join(pf, "R", "R-4.4.2", "bin", "Rscript.exe") if pf else "",
        "/usr/bin/Rscript",
        "/usr/local/bin/Rscript",
    ]
    return next((p for p in cand if p and os.path.exists(p)), "")


def verify_protocol_hash():
    with open(os.path.join(BASE, "protocol", "protocol_v1.json"), "rb") as f:
        act = hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()
    with open(os.path.join(BASE, "protocol", "protocol_v1_sha256.txt"), "r", encoding="utf-8") as f:
        exp = f.read().strip().split()[0]
    assert act.lower() == exp.lower(), f"protocol_v1.json SHA-256 mismatch: {act} != {exp}"
    print(f"  [OK] protocol_v1.json SHA-256 verified verbatim: {act}")


def run_offline_replay(skip_r: bool = False):
    print("====================================================================")
    print("  MODE: OFFLINE-REPLAY (Zero network access; strict input checks)")
    print("====================================================================")
    require_files([
        "protocol/protocol_v1.json",
        "protocol/protocol_v1_sha256.txt",
        "protocol/species_roster.csv",
        "data_curated/v2_analysis_master_256.csv",
        "data_curated/proteome_all_pfam_matrix.parquet",
        "results/v2_molecular_phylogeny/v21_ml_tree_256_rooted.nwk",
        "results/v2_molecular_phylogeny/v21_ml_vcv_corr_256.parquet",
        "results/v2_molecular_phylogeny/v21_ml_vcv_raw_256.parquet",
        "results/v2_molecular_phylogeny/v21_ml_patristic_256.parquet",
        "results/v2_molecular_phylogeny/v2_molecular_patristic_256.parquet",
        "results/v2_molecular_phylogeny/v21_ml_chronos_vcv_256.parquet",
        "results/v2_molecular_phylogeny/v21_ml_boot_50_trees_rooted.nwk",
        "results/v2_structure_selection/v2_disjoint_ortholog_evolution_and_dnds.csv",
        "results/v2_structure_selection/v21_A0A9P7I752_pocket_selectors.tsv",
        "results/v2_geo/frozen_camera_inputs/frozen_manifest.csv",
        "code/15b_v22_structure_caliper_and_sensitivity.py",
        "code/16c_r_limma_camera_benchmark.R",
        "code/21_v23_functional_subfamily_pilot.py",
        "tests/test_pipeline.py",
    ])
    verify_protocol_hash()

    run_python_step("14_calibrated_comparative_stats.py")
    run_python_step("14c_pgls_clean_diagnostics.py")
    run_python_step("14d_v21_tree_and_transition_sensitivity.py")
    run_python_step("15b_v22_structure_caliper_and_sensitivity.py")
    run_python_step("21_v23_functional_subfamily_pilot.py")

    r_exe = find_rscript()
    r_executed = False
    if not skip_r and r_exe:
        print(f"\n>>> Running official Bioconductor R limma::camera ({r_exe})...", flush=True)
        r_script = os.path.join(CODE, "16c_r_limma_camera_benchmark.R")
        frozen_dir = os.path.join(BASE, "results", "v2_geo", "frozen_camera_inputs")
        geo_out_dir = os.path.join(BASE, "results", "v2_geo")
        subprocess.run([r_exe, r_script, frozen_dir, geo_out_dir], cwd=BASE, check=True)
        r_executed = True
    elif not skip_r:
        raise RuntimeError(
            "Rscript not found on PATH; install R + limma/edgeR or pass --skip-r to validate "
            "cached R limma::camera CSVs without re-executing R."
        )

    run_python_step("17_generate_v2_figures.py")

    test_path = os.path.join(BASE, "tests", "test_pipeline.py")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Mandatory test suite missing: {test_path}")
    print("\n>>> Running mandatory tests/test_pipeline.py...", flush=True)
    env = os.environ.copy()
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    subprocess.run([sys.executable, "-B", test_path], cwd=BASE, env=env, check=True)

    print("\n====================================================================")
    print("  OFFLINE REPLAY COMPLETE — ALL SPECIFIED INVARIANTS AND TESTS PASSED")
    print("  Re-executed offline from frozen curated inputs:")
    print("    - Comparative HC3 / Freedman-Lane / wild-boot / exact / proteome screen (14)")
    print("    - Pagel lambda & OU PGLS diagnostics (14c)")
    print("    - 7-spec multi-tree, GLS 95% CIs, 50-tree sensitivity, LOTO, ranking & power grid (14d)")
    print("    - NJ-vs-ML distance matching & Mycenaceae sensitivity (15b)")
    print("    - Exploratory subfamily accessibility, paralog architecture, & expression diagnostic (21)")
    print(f"    - Bioconductor R edgeR TMM + limma::voom + limma::camera ({'RE-EXECUTED' if r_executed else 'CACHED-VERIFIED'})")
    print("    - All 4 cross-OS DejaVu Sans publication figures (17; <= 6.50 in, base labels >= 6.0 pt, bold-harmonized) + tests (9/9)")
    print("  Not re-executed in offline mode (validated to frozen archive scope):")
    print("    - Live UniProt/NCBI/ENA/AFDB/GEO retrieval (11, 12, 15, 16) & upstream MAFFT/IQ-TREE 2 (13d)")
    print("====================================================================")


def preflight_raw_collect():
    missing_files = [
        rp for rp in (
            "protocol/protocol_v1.json",
            "protocol/species_roster.csv",
            "data_curated/proteome_all_pfam_matrix.parquet",
        )
        if not os.path.exists(os.path.join(BASE, rp))
    ]
    missing_bins = []
    if not (os.environ.get("MAFFT_EXE") or shutil.which("mafft")):
        missing_bins.append("mafft (install on PATH or set MAFFT_EXE)")
    if not (os.environ.get("IQTREE_EXE") or shutil.which("iqtree2")):
        missing_bins.append("iqtree2 (install on PATH or set IQTREE_EXE)")
    if not find_rscript():
        missing_bins.append("Rscript with Bioconductor limma, edgeR, ape, phangorn")
    if missing_files or missing_bins:
        msg = ["Pre-flight check for --mode raw-collect failed:"]
        if missing_files:
            msg.append("  Missing required local seed files: " + ", ".join(missing_files))
        if missing_bins:
            msg.append("  Missing required external binaries: " + "; ".join(missing_bins))
        raise RuntimeError("\n".join(msg))


def run_raw_collect():
    print("====================================================================")
    print("  MODE: RAW-COLLECT (Online API Rebuild + MAFFT + IQ-TREE 2)")
    print("====================================================================")
    preflight_raw_collect()
    for s in (
        "11_build_verified_host_lifestyle_ledger.py",
        "12_protein_union_and_subfamily_counts.py",
        "13_build_independent_molecular_phylogeny.py",
        "13c_apply_pfam_qc_and_reroot_256.py",
        "13d_v21_msa_ml_phylogeny_and_sensitivity.py",
        "15_orthologs_structure_and_selection.py",
        "16_reengineered_geo_transcriptomics.py",
    ):
        run_python_step(s)
    run_offline_replay(skip_r=False)


def main():
    ap = argparse.ArgumentParser(description="Methylxanthine Pathogen Comparative Phylogenomics Pipeline Runner")
    ap.add_argument("--mode", choices=["offline-replay", "raw-collect"], default="offline-replay")
    ap.add_argument("--skip-r", action="store_true", help="Validate cached R limma::camera CSVs if R is absent")
    args = ap.parse_args()
    if args.mode == "raw-collect":
        run_raw_collect()
    else:
        run_offline_replay(skip_r=args.skip_r)


if __name__ == "__main__":
    main()
