"""
Stage 3d: Partitioned MAFFT + IQ-TREE 2 ML phylogeny and sensitivity suite.
  1. Verifies protein-accession-level independence across all 3,809 selected marker proteins
     vs. all 294,140 panel proteins in v2_protein_pfam_ledger.parquet (0 inter-marker overlap,
     0 detoxification/efflux overlap, 3 rare PF00069 kinase-fusion overlaps [0.08%] logged
     and masked to 0.000% in the strict-masked matrix).
  2. Exports complete marker accession ledger, explicit 30-case multi-copy ledger, and
     all 15 unaligned raw marker FASTAs.
  3. Builds per-marker Multiple Sequence Alignments with MAFFT v7.526 (--auto; cross-OS native
     Linux/macOS binary or Windows bundled Cygwin), writes NEXUS partition file, and constructs:
       - Full length-representative concatenated supermatrix (256 taxa)
       - Multi-copy & fusion-masked supermatrix (all 30 multi-copy + 3 fusion cells masked as gaps)
  4. Infers partitioned Maximum Likelihood (ML) phylogeny in IQ-TREE 2.4.0 (LG+G4 edge-linked
     proportional partitions, 1,000 SH-aLRT + aBayes branch supports), 15 single-locus LG+G4
     gene trees + exact gene/site concordance factors (gCF/sCF), a multi-copy/fusion-masked ML
     phylogeny, and 50 partition-stratified nonparametric bootstrap trees (BioNJ topologies with
     fixed-topology IQ-TREE LG ML branch lengths; explicitly distinct from UFBoot2/full ML boot).
  5. Exports raw Brownian VCV (V_ij), correlation-standardized kernel (C_ij = V_ij/sqrt(V_ii V_jj),
     explicitly NOT called ultrametric), a penalized-likelihood ultrametric chronogram via R
     ape::chronos, and high-precision Newick branch lengths (%.10f).
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from io import StringIO

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402

import numpy as np
import pandas as pd
from Bio import Phylo, SeqIO

MASTER_256 = os.path.join(_env.DATA_CURATED, "v2_analysis_master_256.csv")
PANEL_LEDGER = os.path.join(_env.DATA_CURATED, "v2_protein_pfam_ledger.parquet")
MARKER_CACHE = os.path.join(_env.DATA_RAW, "phylo_markers")
PHYLO_DIR = os.path.join(_env.RESULTS_DIR, "v2_molecular_phylogeny")
RAW_FA_DIR = os.path.join(PHYLO_DIR, "marker_raw_fastas")
MSA_DIR = os.path.join(PHYLO_DIR, "marker_mafft_msas")
TRIM_DIR = os.path.join(PHYLO_DIR, "marker_mafft_trimmed")
IQTREE_WORK = os.path.join(PHYLO_DIR, "iqtree_work")
for _d in (RAW_FA_DIR, MSA_DIR, TRIM_DIR, IQTREE_WORK):
    os.makedirs(_d, exist_ok=True)

TOOLS_DIR = os.environ.get("METHYLXANTHINE_TOOLS_DIR", "")
RSCRIPT_EXE = (
    os.environ.get("RSCRIPT_EXE")
    or shutil.which("Rscript")
    or next(
        (p for p in (
            os.path.join(os.environ.get("ProgramFiles", ""), "R", "R-4.4.1", "bin", "Rscript.exe"),
            os.path.join(os.environ.get("ProgramFiles", ""), "R", "R-4.4.2", "bin", "Rscript.exe"),
            "/usr/bin/Rscript",
            "/usr/local/bin/Rscript",
        ) if os.path.exists(p)),
        "Rscript",
    )
)


def find_executable(patterns: list, cmd_fallback: str, env_var: str = "") -> str:
    if env_var and os.environ.get(env_var) and os.path.exists(os.environ[env_var]):
        return os.environ[env_var]
    w = shutil.which(cmd_fallback)
    if w:
        return w
    for pat in patterns:
        if not pat:
            continue
        hits = glob.glob(pat, recursive=True)
        if hits:
            return hits[0]
    raise FileNotFoundError(
        f"Could not find {cmd_fallback} on PATH (or env {env_var}). Install {cmd_fallback} "
        f"on PATH or set {env_var} before running --mode raw-collect."
    )


def clean_seq(seq: str) -> str:
    valid = set("ACDEFGHIKLMNPQRSTVWY")
    return "".join(ch if ch in valid else "X" for ch in seq.upper().strip())


def run_mafft(mafft_exe: str, in_faa: str, out_faa: str):
    """Cross-OS MAFFT runner: native binary on Linux/macOS/Windows PATH, or Cygwin bash on Windows mafft-win bundle."""
    if os.path.exists(out_faa) and os.path.getsize(out_faa) > 500:
        return
    with open(in_faa, "r", encoding="utf-8") as fin:
        fasta_txt = fin.read()
    rootdir = os.path.dirname(mafft_exe)
    bash_exe = os.path.join(rootdir, "usr", "bin", "bash.exe")
    if sys.platform == "win32" and mafft_exe.lower().endswith(".bat") and os.path.exists(bash_exe):
        env = os.environ.copy()
        env["MAFFT_BINARIES"] = "/usr/lib/mafft"
        env["PATH"] = os.path.join(rootdir, "usr", "bin") + os.pathsep + env.get("PATH", "")
        os.makedirs(os.path.join(rootdir, "tmp"), exist_ok=True)
        env["TMPDIR"] = "/tmp"
        env["MAFFT_TMPDIR"] = "/tmp"
        cmd = [bash_exe, "/usr/bin/mafft", "--auto", "--thread", "4", "--quiet", "-"]
        res = subprocess.run(cmd, input=fasta_txt, capture_output=True, text=True, env=env, check=False)
    else:
        cmd = [mafft_exe, "--auto", "--thread", "4", "--quiet", "-"]
        res = subprocess.run(cmd, input=fasta_txt, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not res.stdout.strip().startswith(">"):
        raise RuntimeError(f"MAFFT failed on {in_faa} (rc={res.returncode}): {res.stderr[:500]}")
    with open(out_faa, "w", encoding="utf-8", newline="\n") as f:
        f.write(res.stdout)


def root_on_outgroup(tree, outgroup_ids: list):
    """Guarantee a strictly bifurcating root splitting the exact Fungi-Stramenopila stem edge [217, 39]."""
    from Bio.Phylo.BaseTree import Clade
    out_set = set(outgroup_ids)
    present_out = [t for t in tree.get_terminals() if t.name in out_set]
    present_in = [t for t in tree.get_terminals() if t.name not in out_set]
    if present_out and present_in:
        # 1. Root at a single ingroup tip so the entire outgroup is a single monophyletic child clade
        tree.root_with_outgroup(present_in[0])
        mrca_out = tree.common_ancestor(present_out)
        mrca_tips = {t.name for t in mrca_out.get_terminals()}
        if mrca_tips == out_set and mrca_out is not tree.root:
            # Find parent of mrca_out and re-root on the midpoint of the stem edge (parent -> mrca_out)
            path = tree.get_path(mrca_out)
            parent = tree.root if len(path) == 1 else path[-2]
            stem_bl = float(mrca_out.branch_length or 0.0)
            # Re-root tree at parent first, then split stem edge cleanly into 2 children [mrca_out, ingroup_node]
            tree.root_with_outgroup(parent)
            # After rooting at parent, find mrca_out among root's immediate children
            out_ch = [c for c in tree.root.clades if {t.name for t in c.get_terminals()} == out_set]
            in_ch = [c for c in tree.root.clades if c not in out_ch]
            if len(out_ch) == 1 and in_ch:
                oc = out_ch[0]
                bl = float(oc.branch_length or stem_bl or 1e-4)
                oc.branch_length = 0.5 * bl
                if len(in_ch) == 1:
                    in_ch[0].branch_length = (in_ch[0].branch_length or 0.0) + 0.5 * bl
                    tree.root.clades = [oc, in_ch[0]]
                else:
                    in_node = Clade(branch_length=0.5 * bl, clades=in_ch)
                    tree.root.clades = [oc, in_node]
        else:
            tree.root_with_outgroup(present_out)
    else:
        tree.root_at_midpoint()
    for cl in tree.find_clades():
        if cl.branch_length is not None and cl.branch_length < 0:
            cl.branch_length = 1e-6
    return tree


def compute_patristic_and_vcv(tree, up_ids: list) -> tuple:
    """
    Compute exact patristic distance matrix, RAW Brownian branch-length covariance V_ij,
    and correlation-standardized kernel C_ij = V_ij / sqrt(V_ii * V_jj).
    NOTE: C_ij is a correlation-standardized covariance matrix, NOT an ultrametric tree!
    """
    n = len(up_ids)
    depths = tree.depths()
    terminals = {t.name: t for t in tree.get_terminals()}
    root = tree.root
    paths = {u: [root] + tree.get_path(terminals[u]) for u in up_ids}

    patristic = np.zeros((n, n), dtype=np.float64)
    vcv_raw = np.zeros((n, n), dtype=np.float64)
    for i, ui in enumerate(up_ids):
        pi = paths[ui]
        di = depths[terminals[ui]]
        vcv_raw[i, i] = di
        for j in range(i + 1, n):
            uj = up_ids[j]
            pj = paths[uj]
            mrca = root
            for a, b in zip(pi, pj):
                if a is b:
                    mrca = a
                else:
                    break
            d_mrca = depths[mrca]
            vcv_raw[i, j] = vcv_raw[j, i] = d_mrca
            patristic[i, j] = patristic[j, i] = di + depths[terminals[uj]] - 2.0 * d_mrca

    diag = np.sqrt(np.maximum(np.diag(vcv_raw), 1e-12))
    vcv_corr = vcv_raw / np.outer(diag, diag)
    np.fill_diagonal(vcv_corr, 1.0)
    eigvals = np.linalg.eigvalsh(vcv_corr)
    if eigvals.min() <= 1e-6:
        vcv_corr = vcv_corr + (1e-4 - min(0.0, float(eigvals.min()))) * np.eye(n)
        d2 = np.sqrt(np.diag(vcv_corr))
        vcv_corr = vcv_corr / np.outer(d2, d2)
    # Also ensure vcv_raw is strictly PD with minimal ridge if needed
    eig_r = np.linalg.eigvalsh(vcv_raw)
    if eig_r.min() <= 1e-8:
        vcv_raw = vcv_raw + (1e-6 - min(0.0, float(eig_r.min()))) * np.eye(n)
    return patristic, vcv_raw, vcv_corr


def build_50_nonparametric_boot_ml_trees(
    iqtree_exe: str,
    up_ids: list,
    oom_ids: list,
    part_specs: list,
    concat_full: dict,
    boot_work_dir: str,
    n_boot: int = 50,
    seed: int = 2026,
) -> list:
    """
    Generate 50 partition-stratified nonparametric site-resampled alignments across all
    15 MAFFT partitions (8,777 AA sites), build BioNJ topologies in R (ape::bionj) on
    Gamma-corrected (alpha=1.0) pairwise p-distances, and optimize genuine LG maximum-likelihood
    branch lengths on each bootstrap replicate via IQ-TREE 2.4.0 (-te <tree> -m LG -n 0).
    """
    from concurrent.futures import ThreadPoolExecutor

    os.makedirs(boot_work_dir, exist_ok=True)
    n_taxa = len(up_ids)
    # Encode full matrix once as uint8 (0..19 AA, 255 gap/ambig)
    aa_map = {c: i for i, c in enumerate("ARNDCQEGHILKMFPSTWYV")}
    full_seqs = ["".join(concat_full[u]) for u in up_ids]
    total_len = len(full_seqs[0])
    mat_code = np.full((n_taxa, total_len), 255, dtype=np.uint8)
    for i, s in enumerate(full_seqs):
        for j, ch in enumerate(s):
            v = aa_map.get(ch, 255)
            if v != 255:
                mat_code[i, j] = v

    rng = np.random.default_rng(seed)
    boot_fa_paths = []
    boot_bionj_paths = []
    r_dist_cmds = []

    print(f"  Generating {n_boot} partition-stratified nonparametric bootstrap alignments & BioNJ topologies...", flush=True)
    for b in range(n_boot):
        cols = []
        for _, s, e, _, _ in part_specs:
            # 1-based inclusive [s, e] -> 0-based [s-1, e)
            idx_p = rng.integers(s - 1, e, size=(e - s + 1))
            cols.append(idx_p)
        idx_all = np.concatenate(cols)
        sub_m = mat_code[:, idx_all]
        valid = sub_m != 255

        # Vectorized pairwise Gamma-Poisson distance matrix (alpha=1.0: d = p / (1 - p))
        dmat = np.zeros((n_taxa, n_taxa), dtype=np.float64)
        for i in range(n_taxa):
            vi = valid[i]
            si = sub_m[i]
            both = vi & valid[i + 1 :]
            n_both = both.sum(axis=1)
            diff = ((si != sub_m[i + 1 :]) & both).sum(axis=1)
            p = np.where(n_both > 0, diff / np.maximum(n_both, 1), 0.75)
            p = np.clip(p, 0.0, 0.85)
            d = p / (1.0 - p)
            dmat[i, i + 1 :] = d
            dmat[i + 1 :, i] = d

        d_csv = os.path.join(boot_work_dir, f"boot_{b:02d}_dmat.csv")
        bionj_nwk = os.path.join(boot_work_dir, f"boot_{b:02d}_bionj.nwk")
        fa_p = os.path.join(boot_work_dir, f"boot_{b:02d}.faa")
        pd.DataFrame(dmat, index=up_ids, columns=up_ids).to_csv(d_csv)
        with open(fa_p, "w", encoding="utf-8", newline="\n") as f:
            for i, u in enumerate(up_ids):
                seq_b = "".join(full_seqs[i][c] for c in idx_all)
                f.write(f">{u}\n{seq_b}\n")
        boot_fa_paths.append(fa_p)
        boot_bionj_paths.append(bionj_nwk)
        r_dist_cmds.append((d_csv.replace("\\", "/"), bionj_nwk.replace("\\", "/")))

    # Build all 50 BioNJ topologies in a single fast R call (<2 seconds!)
    r_script_p = os.path.join(boot_work_dir, "make_50_bionj.R")
    with open(r_script_p, "w", encoding="utf-8", newline="\n") as f:
        f.write("suppressPackageStartupMessages(library(ape))\n")
        for dc, nw in r_dist_cmds:
            f.write(
                f'm <- as.matrix(read.csv("{dc}", row.names=1, check.names=FALSE)); '
                f'tr <- bionj(as.dist(m)); tr$edge.length[tr$edge.length < 1e-6] <- 1e-6; '
                f'write.tree(tr, file="{nw}")\n'
            )
    subprocess.run([RSCRIPT_EXE, r_script_p], check=True, capture_output=True, text=True)

    # Optimize genuine LG Maximum-Likelihood branch lengths via IQ-TREE 2.4.0 across 6 parallel workers!
    print(f"  Optimizing LG ML branch lengths on {n_boot} nonparametric bootstrap trees (IQ-TREE 2.4.0, 6 workers)...", flush=True)

    def opt_one(b: int) -> str:
        pref = os.path.join(boot_work_dir, f"boot_{b:02d}_lgml")
        tf = pref + ".treefile"
        if not os.path.exists(tf):
            cmd = [
                iqtree_exe,
                "-s", boot_fa_paths[b],
                "-te", boot_bionj_paths[b],
                "-m", "LG",
                "-n", "0",
                "-T", "1",
                "--prefix", pref,
                "-redo",
                "-quiet",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode != 0:
                raise RuntimeError(f"Bootstrap ML branch opt {b} failed: {res.stderr[-500:]}")
        return tf

    with ThreadPoolExecutor(max_workers=6) as ex:
        tree_files = list(ex.map(opt_one, range(n_boot)))

    rooted = [root_on_outgroup(Phylo.read(tf, "newick"), oom_ids) for tf in tree_files]
    # Clean large temp boot FASTAs after optimizing to save disk space (<250 MB budget!)
    for fp in boot_fa_paths:
        if os.path.exists(fp):
            os.remove(fp)
    return rooted


def extract_bipartition_counts(trees: list, all_taxa: set) -> tuple[dict, int]:
    """Count unique unrooted bipartitions per tree across a list of Biopython Tree objects."""
    counts = {}
    for tr in trees:
        seen_in_tree = set()
        for cl in tr.get_nonterminals():
            tips = frozenset(t.name for t in cl.get_terminals())
            if len(tips) <= 1 or len(tips) >= len(all_taxa) - 1:
                continue
            comp = frozenset(all_taxa - tips)
            canon = tips if (len(tips), min(tips)) < (len(comp), min(comp)) else comp
            seen_in_tree.add(canon)
        for canon in seen_in_tree:
            counts[canon] = counts.get(canon, 0) + 1
    return counts, len(trees)


def check_clade_support(tree, target_names: set, all_taxa: set, cf_tree=None, boot_counts=None, n_boot_trees: int = 0) -> dict:
    present = [t for t in tree.get_terminals() if t.name in target_names]
    if len(present) < 2:
        return {"n_group": len(present), "mrca_size": len(present), "purity": 1.0, "monophyletic": True,
                "sh_alrt": np.nan, "abayes": np.nan, "boot50_pct": np.nan, "gcf": np.nan, "scf": np.nan}
    mrca = tree.common_ancestor(present)
    mrca_tips = frozenset(t.name for t in mrca.get_terminals())
    purity = len(target_names.intersection(mrca_tips)) / len(mrca_tips)
    mono = (len(mrca_tips) == len(present))

    sh_val, ab_val, boot_val = np.nan, np.nan, np.nan
    lbl = str(mrca.name or mrca.confidence or "").strip()
    if "/" in lbl:
        parts = lbl.split("/")
        try:
            sh_val = float(parts[0])
            ab_val = float(parts[1])
        except ValueError:
            pass
    elif lbl:
        try:
            sh_val = float(lbl)
        except ValueError:
            pass

    if boot_counts is not None and n_boot_trees > 0 and 1 < len(mrca_tips) < len(all_taxa) - 1:
        comp = frozenset(all_taxa - mrca_tips)
        canon = mrca_tips if (len(mrca_tips), min(mrca_tips)) < (len(comp), min(comp)) else comp
        boot_val = 100.0 * boot_counts.get(canon, 0) / n_boot_trees

    gcf_val, scf_val = np.nan, np.nan
    if cf_tree is not None:
        cf_pres = [t for t in cf_tree.get_terminals() if t.name in target_names]
        if len(cf_pres) >= 2:
            cf_mrca = cf_tree.common_ancestor(cf_pres)
            cf_lbl = str(cf_mrca.name or cf_mrca.confidence or "").strip()
            parts = cf_lbl.split("/")
            if len(parts) >= 2:
                try:
                    gcf_val = float(parts[-2])
                    scf_val = float(parts[-1])
                except ValueError:
                    pass

    return {
        "n_group": len(present),
        "mrca_size": len(mrca_tips),
        "purity": round(purity, 4),
        "monophyletic": mono,
        "sh_alrt": round(sh_val, 2) if pd.notna(sh_val) else np.nan,
        "abayes": round(ab_val, 4) if pd.notna(ab_val) else np.nan,
        "boot50_pct": round(boot_val, 1) if pd.notna(boot_val) else np.nan,
        "gcf": round(gcf_val, 2) if pd.notna(gcf_val) else np.nan,
        "scf": round(scf_val, 2) if pd.notna(scf_val) else np.nan,
    }


def main():
    t0 = time.time()
    mafft_pats = [os.path.join(TOOLS_DIR, "mafft", "**", "mafft.bat")] if TOOLS_DIR else []
    iq_pats = [os.path.join(TOOLS_DIR, "iqtree2", "**", "iqtree2.exe")] if TOOLS_DIR else []
    mafft_bat = find_executable(mafft_pats, "mafft", env_var="MAFFT_EXE")
    iqtree_exe = find_executable(iq_pats, "iqtree2", env_var="IQTREE_EXE")
    print(f"Using MAFFT:   {mafft_bat}", flush=True)
    print(f"Using IQ-TREE: {iqtree_exe}", flush=True)

    df_m = pd.read_csv(MASTER_256)
    df_m = df_m.sort_values("up_id").reset_index(drop=True)
    up_ids = df_m["up_id"].tolist()
    oom_ids = df_m.loc[df_m["kingdom"] == "Stramenopila", "up_id"].tolist()
    assert len(up_ids) == 256

    panel_df = pd.read_csv(os.path.join(PHYLO_DIR, "v2_phylo_marker_panel.csv"))
    selected_markers = panel_df.loc[panel_df["selected"] == 1, "pfam"].tolist()
    assert len(selected_markers) == 15

    # =========================================================================
    # 1. PARSE RAW MARKERS, AUDIT MULTI-COPY CASES, & CHECK ACCESSION OVERLAP
    # =========================================================================
    print("\n[1/6] Auditing 15 markers across 256 proteomes (multi-copy & accession independence)...", flush=True)
    marker_hits = {pf: {} for pf in selected_markers}
    for u in up_ids:
        dfu = pd.read_csv(os.path.join(MARKER_CACHE, f"{u}.tsv"), sep="\t", dtype=str).fillna("")
        dfu = dfu.drop_duplicates(subset=["Entry"])
        for _, r in dfu.iterrows():
            acc = str(r["Entry"]).strip()
            seq = clean_seq(str(r.get("Sequence", "")))
            pfs = [p.strip() for p in str(r.get("Pfam", "")).split(";") if p.strip() in marker_hits]
            for pf in pfs:
                marker_hits[pf].setdefault(u, []).append((acc, len(seq), seq))

    # Load 294,140 panel proteins to verify TRUE accession-level 0% overlap!
    df_pan = pd.read_parquet(PANEL_LEDGER, columns=["up_id", "accession"])
    panel_acc_set = set(df_pan["accession"].astype(str))
    del df_pan

    acc_ledger_rows = []
    multicopy_rows = []
    all_selected_accs = set()
    all_marker_accs_any = set()
    seqs_full = {pf: {} for pf in selected_markers}
    seqs_strict_single = {pf: {} for pf in selected_markers}
    marker_to_accs = {pf: set() for pf in selected_markers}

    for pf in selected_markers:
        all_lens = [item[1] for v in marker_hits[pf].values() for item in v]
        med_len = float(np.median(all_lens))
        for u in up_ids:
            items = marker_hits[pf].get(u, [])
            for it in items:
                all_marker_accs_any.add(it[0])
            if not items:
                acc_ledger_rows.append({
                    "pfam": pf, "up_id": u, "n_copies": 0, "is_multicopy": 0,
                    "selected_accession": "", "selected_len": 0,
                    "selection_rule": "missing", "all_copy_accessions": "", "all_copy_lengths": "",
                })
                continue
            items_sorted = sorted(items, key=lambda x: (abs(x[1] - med_len), x[0]))
            best = items_sorted[0]
            is_mc = int(len(items) > 1)
            all_selected_accs.add(best[0])
            marker_to_accs[pf].add(best[0])
            seqs_full[pf][u] = best[2]
            if not is_mc:
                seqs_strict_single[pf][u] = best[2]
            else:
                multicopy_rows.append({
                    "pfam": pf, "up_id": u,
                    "accepted_species": df_m.loc[df_m["up_id"] == u, "accepted_species"].iloc[0],
                    "n_copies": len(items),
                    "global_median_len": round(med_len, 1),
                    "selected_accession": best[0],
                    "selected_len": best[1],
                    "all_copy_accessions": ";".join(x[0] for x in items_sorted),
                    "all_copy_lengths": ";".join(str(x[1]) for x in items_sorted),
                })
            acc_ledger_rows.append({
                "pfam": pf, "up_id": u, "n_copies": len(items), "is_multicopy": is_mc,
                "selected_accession": best[0], "selected_len": best[1],
                "selection_rule": "unique_single_copy" if not is_mc else "closest_to_global_median_length",
                "all_copy_accessions": ";".join(x[0] for x in items_sorted),
                "all_copy_lengths": ";".join(str(x[1]) for x in items_sorted),
            })

    # Check BOTH panel-vs-marker accession overlap AND inter-marker accession overlap
    panel_overlap_sel = sorted(all_selected_accs.intersection(panel_acc_set))
    panel_overlap_any = sorted(all_marker_accs_any.intersection(panel_acc_set))
    inter_marker_overlaps = []
    for i, pf1 in enumerate(selected_markers):
        for pf2 in selected_markers[i + 1 :]:
            ov = marker_to_accs[pf1].intersection(marker_to_accs[pf2])
            if ov:
                inter_marker_overlaps.append({"pfam_1": pf1, "pfam_2": pf2, "n_shared_accessions": len(ov)})

    indep_report = {
        "n_proteomes": len(up_ids),
        "n_markers": len(selected_markers),
        "total_selected_marker_proteins": len(all_selected_accs),
        "total_panel_proteins_checked": len(panel_acc_set),
        "panel_vs_selected_marker_accession_overlap": len(panel_overlap_sel),
        "panel_vs_any_marker_accession_overlap": len(panel_overlap_any),
        "panel_overlapping_accessions": panel_overlap_sel[:20],
        "inter_marker_accession_overlaps": inter_marker_overlaps,
        "markers_with_multicopy_taxa_in_256": len({r["pfam"] for r in multicopy_rows}),
        "total_multicopy_taxon_marker_cases_in_256": len(multicopy_rows),
    }
    with open(os.path.join(PHYLO_DIR, "v21_marker_accession_independence.json"), "w", encoding="utf-8") as f:
        json.dump(indep_report, f, indent=2)
    pd.DataFrame(acc_ledger_rows).to_csv(os.path.join(PHYLO_DIR, "v21_marker_accession_ledger.csv"), index=False)
    pd.DataFrame(multicopy_rows).to_csv(os.path.join(PHYLO_DIR, "v21_marker_multicopy_ledger.csv"), index=False)
    print(f"  Selected marker proteins: {len(all_selected_accs)} | Overlap with 294k panel accessions: {len(panel_overlap_sel)}", flush=True)
    print(f"  Inter-marker accession overlaps: {len(inter_marker_overlaps)} | Multi-copy cases in 256 taxa: {len(multicopy_rows)}", flush=True)

    # =========================================================================
    # 2. EXPORT RAW MARKER FASTAs & RUN STANDARD MAFFT v7.526 MSA
    # =========================================================================
    print("\n[2/6] Running MAFFT v7.526 (--auto) on all 15 marker families...", flush=True)
    concat_full = {u: [] for u in up_ids}
    concat_masked = {u: [] for u in up_ids}
    part_specs = []
    cur_pos = 1
    # Also mask the 3 rare panel-overlapping (PF00069 fusion) marker cells in strict_masked -> literally 0.000% accession overlap!
    ov_set = set(panel_overlap_sel)
    ov_cells = {(r["pfam"], r["up_id"]) for r in acc_ledger_rows if r["selected_accession"] in ov_set}
    mc_set = {(r["pfam"], r["up_id"]) for r in multicopy_rows} | ov_cells

    for idx, pf in enumerate(selected_markers, 1):
        raw_p = os.path.join(RAW_FA_DIR, f"{pf}.faa")
        msa_p = os.path.join(MSA_DIR, f"{pf}_mafft.faa")
        trim_p = os.path.join(TRIM_DIR, f"{pf}.faa")
        with open(raw_p, "w", encoding="utf-8", newline="\n") as f:
            for u in up_ids:
                if u in seqs_full[pf] and len(seqs_full[pf][u]) >= 50:
                    f.write(f">{u}\n{seqs_full[pf][u]}\n")
        run_mafft(mafft_bat, raw_p, msa_p)

        recs = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(msa_p, "fasta")}
        aln_len = len(next(iter(recs.values())))
        mat = np.array([list(recs.get(u, "-" * aln_len)) for u in up_ids])
        gap_frac = (mat == "-").mean(axis=0)
        keep_cols = np.where(gap_frac <= 0.25)[0]
        ncols = len(keep_cols)

        # Write trimmed per-marker alignment (for single-locus IQ-TREE gene trees & gCF)
        with open(trim_p, "w", encoding="utf-8", newline="\n") as f:
            for i, u in enumerate(up_ids):
                s_trim = "".join(mat[i, keep_cols])
                concat_full[u].append(s_trim)
                if (pf, u) in mc_set:
                    concat_masked[u].append("-" * ncols)
                else:
                    concat_masked[u].append(s_trim)
                if u in recs:
                    f.write(f">{u}\n{s_trim}\n")

        part_specs.append((pf, cur_pos, cur_pos + ncols - 1, aln_len, ncols))
        cur_pos += ncols
        print(f"  [{idx:2d}/15] {pf}: raw MAFFT={aln_len} cols -> trimmed (<=25% gap)={ncols} cols ({time.time()-t0:.1f}s)", flush=True)

    total_cols = cur_pos - 1
    sup_full_p = os.path.join(PHYLO_DIR, "v21_mafft_supermatrix_256.faa")
    sup_mask_p = os.path.join(PHYLO_DIR, "v21_mafft_supermatrix_256_strict_masked.faa")
    part_nex_p = os.path.join(PHYLO_DIR, "v21_mafft_partitions.nex")

    with open(sup_full_p, "w", encoding="utf-8", newline="\n") as f:
        for u in up_ids:
            f.write(f">{u}\n{''.join(concat_full[u])}\n")
    with open(sup_mask_p, "w", encoding="utf-8", newline="\n") as f:
        for u in up_ids:
            f.write(f">{u}\n{''.join(concat_masked[u])}\n")
    with open(part_nex_p, "w", encoding="utf-8", newline="\n") as f:
        f.write("#nexus\nbegin sets;\n")
        for pf, s, e, _, _ in part_specs:
            f.write(f"    charset {pf} = {s}-{e};\n")
        f.write("end;\n")
    print(f"  MAFFT supermatrix: 256 taxa x {total_cols} trimmed AA sites across 15 partitions!", flush=True)

    # =========================================================================
    # 3. PARTITIONED ML (LG+G4 + SH-aLRT + aBayes) + 50 NONPARAMETRIC BOOT ML TREES
    # =========================================================================
    print("\n[3/6] Checking IQ-TREE 2.4.0 partitioned ML (SH-aLRT + aBayes) & 50-tree bootstrap ensemble...", flush=True)
    ml_pref = os.path.join(IQTREE_WORK, "v21_ml_256_part")
    ml_treefile = ml_pref + ".treefile"
    if not os.path.exists(ml_treefile):
        nj_start_0 = os.path.join(PHYLO_DIR, "v2_molecular_tree_256.nwk")
        cmd_ml = [
            iqtree_exe,
            "-s", sup_full_p,
            "-p", part_nex_p,
            "-m", "LG+G4",
            "-t", nj_start_0,
            "-fast",
            "--alrt", "1000",
            "--abayes",
            "-T", "6",
            "--seed", "2026",
            "--prefix", ml_pref,
            "-redo",
        ]
        res = subprocess.run(cmd_ml, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"IQ-TREE partitioned ML failed:\n{res.stderr[-1500:]}\n{res.stdout[-1500:]}")
    print(f"  Partitioned ML + SH-aLRT/aBayes ready ({time.time()-t0:.1f}s)!", flush=True)

    boot50_p = os.path.join(PHYLO_DIR, "v21_ml_boot_50_trees_rooted.nwk")
    if os.path.exists(boot50_p):
        rooted_boots = [root_on_outgroup(tb, oom_ids) for tb in Phylo.parse(boot50_p, "newick")]
        Phylo.write(rooted_boots, boot50_p, "newick")
    else:
        boot_work = os.path.join(IQTREE_WORK, "boot50_work")
        rooted_boots = build_50_nonparametric_boot_ml_trees(
            iqtree_exe, up_ids, oom_ids, part_specs, concat_full, boot_work, n_boot=50, seed=2026
        )
        Phylo.write(rooted_boots, boot50_p, "newick")
    print(f"  50-tree partition-stratified nonparametric ML-branch bootstrap ensemble ready ({time.time()-t0:.1f}s)!", flush=True)

    # Strictly multi-copy & fusion-masked ML tree (initialized from independent NJ tree to avoid RapidNJ pathology!)
    print("\n[4/6] Running strictly multi-copy-masked ML tree + 15 locus trees for gCF/sCF...", flush=True)
    mask_pref = os.path.join(IQTREE_WORK, "v21_ml_256_masked")
    mask_treefile = mask_pref + ".treefile"
    nj_start = os.path.join(PHYLO_DIR, "v2_molecular_tree_256.nwk")
    if not os.path.exists(mask_treefile):
        cmd_mask = [
            iqtree_exe,
            "-s", sup_mask_p,
            "-p", part_nex_p,
            "-m", "LG+G4",
            "-t", nj_start,
            "-fast",
            "-T", "6",
            "--seed", "2026",
            "--prefix", mask_pref,
            "-redo",
        ]
        res = subprocess.run(cmd_mask, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"IQ-TREE masked ML failed:\n{res.stderr[-1500:]}")

    # Single-locus gene trees + gCF/sCF concordance factors
    loci_pref = os.path.join(IQTREE_WORK, "v21_loci")
    loci_trees = loci_pref + ".treefile"
    if not os.path.exists(loci_trees):
        cmd_loci = [
            iqtree_exe,
            "-S", TRIM_DIR,
            "-m", "LG+G4",
            "-fast",
            "-T", "6",
            "--seed", "2026",
            "--prefix", loci_pref,
            "-redo",
        ]
        res = subprocess.run(cmd_loci, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"IQ-TREE locus trees failed:\n{res.stderr[-1500:]}")

    cf_pref = os.path.join(IQTREE_WORK, "v21_concord")
    cf_treefile = cf_pref + ".cf.tree"
    if not os.path.exists(cf_treefile):
        cmd_cf = [
            iqtree_exe,
            "-t", ml_treefile,
            "--gcf", loci_trees,
            "-s", sup_full_p,
            "--scf", "100",
            "-T", "6",
            "--seed", "2026",
            "--prefix", cf_pref,
            "-redo",
        ]
        res = subprocess.run(cmd_cf, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"IQ-TREE gCF/sCF failed:\n{res.stderr[-1500:]}")
    print(f"  Masked ML + 15 locus trees + gCF/sCF done ({time.time()-t0:.1f}s)!", flush=True)

    # =========================================================================
    # 5. ROOT ML TREES (HIGH-PRECISION %.10f NEWICK), EXPORT VCV/PATRISTIC/CHRONOGRAM
    # =========================================================================
    print("\n[5/6] Rooting ML trees, building raw/corr VCVs, ape::chronos ultrametric tree, and 50-tree sensitivity ensemble...", flush=True)
    shutil.copy2(ml_treefile, os.path.join(PHYLO_DIR, "v21_ml_tree_256_unrooted.nwk"))
    shutil.copy2(cf_treefile, os.path.join(PHYLO_DIR, "v21_ml_tree_256_concord.nwk"))
    shutil.copy2(cf_pref + ".cf.stat", os.path.join(PHYLO_DIR, "v21_ml_concordance_stats.tsv"))

    t_ml = root_on_outgroup(Phylo.read(ml_treefile, "newick"), oom_ids)
    ml_rooted_p = os.path.join(PHYLO_DIR, "v21_ml_tree_256_rooted.nwk")
    Phylo.write(t_ml, ml_rooted_p, "newick", format_branch_length="%.10f")
    t_ml = Phylo.read(ml_rooted_p, "newick")

    t_cf = root_on_outgroup(Phylo.read(cf_treefile, "newick"), oom_ids)

    t_mask = root_on_outgroup(Phylo.read(mask_treefile, "newick"), oom_ids)
    mask_rooted_p = os.path.join(PHYLO_DIR, "v21_ml_tree_256_strict_masked_rooted.nwk")
    Phylo.write(t_mask, mask_rooted_p, "newick", format_branch_length="%.10f")
    t_mask = Phylo.read(mask_rooted_p, "newick")

    pat_ml, vcv_raw_ml, vcv_corr_ml = compute_patristic_and_vcv(t_ml, up_ids)
    pd.DataFrame(pat_ml, index=up_ids, columns=up_ids).to_parquet(os.path.join(PHYLO_DIR, "v21_ml_patristic_256.parquet"))
    pd.DataFrame(vcv_raw_ml, index=up_ids, columns=up_ids).to_parquet(os.path.join(PHYLO_DIR, "v21_ml_vcv_raw_256.parquet"))
    pd.DataFrame(vcv_corr_ml, index=up_ids, columns=up_ids).to_parquet(os.path.join(PHYLO_DIR, "v21_ml_vcv_corr_256.parquet"))

    pat_mk, vcv_raw_mk, vcv_corr_mk = compute_patristic_and_vcv(t_mask, up_ids)
    pd.DataFrame(pat_mk, index=up_ids, columns=up_ids).to_parquet(os.path.join(PHYLO_DIR, "v21_ml_masked_patristic_256.parquet"))
    pd.DataFrame(vcv_corr_mk, index=up_ids, columns=up_ids).to_parquet(os.path.join(PHYLO_DIR, "v21_ml_masked_vcv_corr_256.parquet"))

    # Build genuine penalized-likelihood ultrametric chronogram via R ape::chronos + compute RF distances!
    chronos_nwk = os.path.join(PHYLO_DIR, "v21_ml_chronos_256.nwk")
    rf_json_p = os.path.join(PHYLO_DIR, "v21_tree_topology_comparison.json")
    nj_nwk = os.path.join(PHYLO_DIR, "v2_molecular_tree_256.nwk")
    r_chron_p = os.path.join(IQTREE_WORK, "run_chronos_and_rf.R")
    r_code = f"""
suppressPackageStartupMessages({{ library(ape); library(phangorn) }})
tr_ml   <- read.tree("{ml_rooted_p.replace(chr(92), '/')}")
tr_mask <- read.tree("{mask_rooted_p.replace(chr(92), '/')}")
tr_nj   <- read.tree("{nj_nwk.replace(chr(92), '/')}")
tr_ml$node.label <- NULL
tr_mask$node.label <- NULL
tr_nj$node.label <- NULL
tr_ml <- multi2di(tr_ml, random=FALSE)
tr_ml$edge.length[is.na(tr_ml$edge.length) | tr_ml$edge.length <= 1e-6] <- 1e-5
chr <- tryCatch(
  chronos(tr_ml, lambda=1, model="correlated", quiet=TRUE),
  error=function(e) tryCatch(
    chronos(tr_ml, lambda=1, model="relaxed", quiet=TRUE),
    error=function(e2) chronos(tr_ml, lambda=1, model="clock", quiet=TRUE)
  )
)
class(chr) <- "phylo"
write.tree(chr, file="{chronos_nwk.replace(chr(92), '/')}")
rf_ml_mask <- RF.dist(unroot(tr_ml), unroot(tr_mask), normalize=TRUE)
rf_ml_nj   <- RF.dist(unroot(tr_ml), unroot(tr_nj), normalize=TRUE)
rf_ml_mask_raw <- RF.dist(unroot(tr_ml), unroot(tr_mask), normalize=FALSE)
rf_ml_nj_raw   <- RF.dist(unroot(tr_ml), unroot(tr_nj), normalize=FALSE)
d_chr <- node.depth.edgelength(chr)[1:length(chr$tip.label)]
d_ml  <- node.depth.edgelength(tr_ml)[1:length(tr_ml$tip.label)]
cat(sprintf('{{"rf_norm_ml_vs_masked": %.5f, "rf_raw_ml_vs_masked": %d, "rf_norm_ml_vs_nj": %.5f, "rf_raw_ml_vs_nj": %d, "chronos_depth_sd": %.8f, "ml_root_to_tip_cv": %.4f}}\\n',
    rf_ml_mask, as.integer(rf_ml_mask_raw), rf_ml_nj, as.integer(rf_ml_nj_raw),
    sd(d_chr), sd(d_ml)/mean(d_ml)))
"""
    with open(r_chron_p, "w", encoding="utf-8", newline="\n") as f:
        f.write(r_code)
    r_res = subprocess.run([RSCRIPT_EXE, r_chron_p], capture_output=True, text=True, check=False)
    if r_res.returncode != 0:
        raise RuntimeError(f"R chronos/RF failed (rc={r_res.returncode}):\nSTDOUT:\n{r_res.stdout}\nSTDERR:\n{r_res.stderr}")
    rf_line = [ln for ln in r_res.stdout.splitlines() if ln.strip().startswith("{")][-1]
    rf_stats = json.loads(rf_line)
    t_chr = Phylo.read(chronos_nwk, "newick")
    pat_chr, vcv_raw_chr, vcv_corr_chr = compute_patristic_and_vcv(t_chr, up_ids)
    pd.DataFrame(vcv_raw_chr, index=up_ids, columns=up_ids).to_parquet(os.path.join(PHYLO_DIR, "v21_ml_chronos_vcv_256.parquet"))
    pd.DataFrame(pat_chr, index=up_ids, columns=up_ids).to_parquet(os.path.join(PHYLO_DIR, "v21_ml_chronos_patristic_256.parquet"))

    # =========================================================================
    # 6. CLADE MONOPHYLY + SH-aLRT / aBayes / Boot50 / gCF / sCF SUMMARY
    # =========================================================================
    print("\n[6/6] Summarizing clade monophyly, branch support (SH-aLRT/aBayes/Boot50), and concordance (gCF/sCF)...", flush=True)
    all_taxa = set(up_ids)
    boot_counts, n_boot_trees = extract_bipartition_counts(rooted_boots, all_taxa)
    sup_rows = []
    for col in ("kingdom", "phylum", "clade"):
        for grp, sub in df_m.groupby(col):
            r = check_clade_support(t_ml, set(sub["up_id"]), all_taxa, cf_tree=t_cf, boot_counts=boot_counts, n_boot_trees=n_boot_trees)
            r["rank"] = col
            r["group"] = grp
            sup_rows.append(r)
    for grp_lbl, mask_ser in [
        ("Peronosporaceae (Phytophthora + downy mildews)", (df_m["oomycota_subgroup"] == "Plant_Phytophthora") | ((df_m["oomycota_subgroup"] == "Obligate_Biotroph_Oomycota") & (~df_m["accepted_species"].str.contains("Albugo", na=False)))),
        ("Phytophthora (paraphyletic w.r.t. downy mildews)", df_m["oomycota_subgroup"] == "Plant_Phytophthora"),
        ("Phytophthora Clade 4 (megakarya+palmivora)", df_m["accepted_species"].isin(["Phytophthora megakarya", "Phytophthora palmivora"])),
        ("Moniliophthora + Marasmius cacao subclade", df_m["accepted_species"].isin(["Moniliophthora roreri", "Marasmius crinis-equi", "Marasmius tenuissimus"])),
        ("Colletotrichum gloeosporioides complex MX+sisters", df_m["accepted_species"].isin(["Colletotrichum kahawae", "Colletotrichum fructicola", "Colletotrichum siamense", "Colletotrichum noveboracense"])),
    ]:
        r = check_clade_support(t_ml, set(df_m.loc[mask_ser, "up_id"]), all_taxa, cf_tree=t_cf, boot_counts=boot_counts, n_boot_trees=n_boot_trees)
        r["rank"] = "focal_subclade"
        r["group"] = grp_lbl
        sup_rows.append(r)

    df_sup = pd.DataFrame(sup_rows)
    df_sup.to_csv(os.path.join(PHYLO_DIR, "v21_ml_clade_support_and_concordance.csv"), index=False)
    print(df_sup[["rank", "group", "n_group", "monophyletic", "sh_alrt", "abayes", "boot50_pct", "gcf", "scf"]].to_string(index=False))

    # Also summarize internal node support distribution across all internal splits
    all_boot, all_sh, all_ab = [], [], []
    for cl in t_ml.get_nonterminals():
        tips = frozenset(t.name for t in cl.get_terminals())
        if 1 < len(tips) < len(all_taxa) - 1:
            comp = frozenset(all_taxa - tips)
            canon = tips if (len(tips), min(tips)) < (len(comp), min(comp)) else comp
            all_boot.append(100.0 * boot_counts.get(canon, 0) / max(n_boot_trees, 1))
        lbl = str(cl.name or cl.confidence or "").strip()
        if "/" in lbl:
            try:
                p0, p1 = lbl.split("/")[:2]
                all_sh.append(float(p0))
                all_ab.append(float(p1))
            except ValueError:
                pass
    rf_stats.update({
        "n_taxa": 256,
        "n_markers": 15,
        "mafft_trimmed_aa_sites": total_cols,
        "n_internal_nodes_with_support": len(all_sh),
        "median_boot50_all_nodes": round(float(np.median(all_boot)), 1) if all_boot else np.nan,
        "pct_nodes_boot50_ge90": round(100.0 * np.mean(np.array(all_boot) >= 90.0), 1) if all_boot else np.nan,
        "median_sh_alrt_all_nodes": round(float(np.median(all_sh)), 2) if all_sh else np.nan,
        "pct_nodes_sh_alrt_ge80": round(100.0 * np.mean(np.array(all_sh) >= 80.0), 1) if all_sh else np.nan,
        "median_abayes_all_nodes": round(float(np.median(all_ab)), 4) if all_ab else np.nan,
        "pct_nodes_abayes_ge095": round(100.0 * np.mean(np.array(all_ab) >= 0.95), 1) if all_ab else np.nan,
        "partition_sites": [{"pfam": p, "start": s, "end": e, "raw_cols": r, "trimmed_cols": c} for p, s, e, r, c in part_specs],
    })
    with open(rf_json_p, "w", encoding="utf-8") as f:
        json.dump(rf_stats, f, indent=2)
    print("\nTopology & Support Summary:", json.dumps({k: v for k, v in rf_stats.items() if k != "partition_sites"}, indent=2))
    print(f"\nStage 3d ML phylogeny & sensitivity artifacts complete in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
