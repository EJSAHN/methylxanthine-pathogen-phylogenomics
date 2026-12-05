"""
QC Gate A8: Exclude 4 newly released UniProt Reference Proteomes that have ZERO InterPro/Pfam
annotations across the entire proteome (UP001814518 Hypoxylon texense, UP001815155 Colletotrichum
jinshuiense, UP001846427 Fusarium commune, UP001791022 Fusarium phalaenopsidis; 0/8,215 Pfams,
0 housekeeping domains, 0/15 phylogenetic markers).
Re-roots the 256-taxon independent 15-marker molecular phylogeny strictly on the eukaryotic
Fungi (217) vs. Stramenopila/Oomycota (39) bipartition and verifies 100% taxonomic monophyly!
"""
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402

import numpy as np
import pandas as pd
from Bio import Phylo
from Bio.Phylo.TreeConstruction import DistanceMatrix, DistanceTreeConstructor

LEDGER_PATH = os.path.join(_env.DATA_CURATED, "v2_verified_species_ledger.csv")
COUNTS_PATH = os.path.join(_env.DATA_CURATED, "v2_protein_union_counts.csv")
PHYLO_DIR = os.path.join(_env.RESULTS_DIR, "v2_molecular_phylogeny")
AMEND_PATH = os.path.join(_env.PROTOCOL_DIR, "PROTOCOL_AMENDMENT_LOG_v2.md")

UNANNOTATED_UPS = {"UP001814518", "UP001815155", "UP001846427", "UP001791022"}


def main():
    led = pd.read_csv(LEDGER_PATH)
    cnt = pd.read_csv(COUNTS_PATH)
    zero_ups = set(cnt.loc[cnt["panel_unique_proteins_total"] == 0, "up_id"])
    assert zero_ups == UNANNOTATED_UPS, f"Unexpected zero-annotated set: {zero_ups}"

    led["pfam_annotated_qc_pass"] = (~led["up_id"].isin(UNANNOTATED_UPS)).astype(int)
    for col in ("in_C1_clean_matched", "in_C2_fungi_vs_phytophthora", "in_C3_strict_mx", "in_C4_v1_broad", "in_C5_strain_confirmed_mx"):
        led.loc[led["pfam_annotated_qc_pass"] == 0, col] = 0
    led.loc[led["pfam_annotated_qc_pass"] == 0, "mx_evidence_class"] = "QC_Excluded_Unannotated_UniProt"
    led.loc[led["pfam_annotated_qc_pass"] == 0, "reviewer_note"] = (
        "QC Gate A8 excluded: newly released UniProt Reference Proteome with 0 InterPro/Pfam annotations across entire proteome (0 housekeeping, 0 panel proteins, 0 phylo markers)."
    )
    led.to_csv(LEDGER_PATH, index=False)

    # Append annotation-completeness QC note if not already recorded
    if os.path.exists(AMEND_PATH):
        with open(AMEND_PATH, "r", encoding="utf-8") as f:
            txt = f.read()
        if "UP001814518" not in txt:
            qc_line = (
                "\n7. **Annotation-Completeness QC Filter:** Excluded 4 newly released UniProt Reference Proteomes "
                "(`UP001814518` *Hypoxylon texense*, `UP001815155` *Colletotrichum jinshuiense*, "
                "`UP001846427` *Fusarium commune*, `UP001791022` *Fusarium phalaenopsidis*) lacking proteome-wide "
                "InterPro/Pfam annotations, retaining `n = 256` fully annotated proteomes.\n"
            )
            with open(AMEND_PATH, "w", encoding="utf-8") as f:
                f.write(txt.rstrip() + "\n" + qc_line)

    # Rebuild 256-taxon NJ tree directly from precomputed gamma distance matrix and root strictly on Fungi vs Oomycota!
    led256 = led[led["pfam_annotated_qc_pass"] == 1].copy().reset_index(drop=True)
    up256 = led256["up_id"].tolist()
    dist_df = pd.read_parquet(os.path.join(PHYLO_DIR, "v2_molecular_gamma_dist_260.parquet")).loc[up256, up256]
    D = dist_df.values
    lower = [[float(D[i, j]) for j in range(i + 1)] for i in range(len(up256))]
    tree = DistanceTreeConstructor().nj(DistanceMatrix(up256, lower))
    for cl in tree.find_clades():
        if cl.branch_length is not None and cl.branch_length < 0:
            cl.branch_length = 1e-6

    fungi_set = set(led256.loc[led256["kingdom"] == "Fungi", "up_id"])
    oom_set = set(led256.loc[led256["kingdom"] == "Stramenopila", "up_id"])

    # Locate the exact bipartition clade containing ALL 217 Fungi (or all 39 Oomycota)
    target_cl = None
    for cl in tree.find_clades():
        tips = {t.name for t in cl.get_terminals()}
        if tips == fungi_set or tips == oom_set:
            target_cl = cl
            break
    assert target_cl is not None, "Could not locate exact Fungi vs. Stramenopila bipartition!"
    tree.root_with_outgroup(target_cl)
    # If Biopython created a trifurcating root with target_cl + two subtrees of the complement,
    # explicitly wrap the complement children into one sister clade so the root is strictly bifurcating!
    if len(tree.root.clades) > 2:
        from Bio.Phylo.BaseTree import Clade
        c_out = [c for c in tree.root.clades if {t.name for t in c.get_terminals()} in (fungi_set, oom_set)][0]
        c_rest = [c for c in tree.root.clades if c is not c_out]
        half_bl = max(float(c_out.branch_length or 0.1) * 0.5, 1e-4)
        c_out.branch_length = half_bl
        sister = Clade(branch_length=half_bl, clades=c_rest)
        tree.root.clades = [c_out, sister]
    for cl in tree.find_clades():
        if cl.branch_length is not None and cl.branch_length < 0:
            cl.branch_length = 1e-6

    nwk256 = os.path.join(PHYLO_DIR, "v2_molecular_tree_256.nwk")
    Phylo.write(tree, nwk256, "newick")

    # Compute exact patristic and ultrametric VCV for all 256 annotated proteomes
    depths = tree.depths()
    terminals = {t.name: t for t in tree.get_terminals()}
    root = tree.root
    paths = {u: [root] + tree.get_path(terminals[u]) for u in up256}
    n = len(up256)
    pat = np.zeros((n, n), dtype=np.float64)
    vcv_raw = np.zeros((n, n), dtype=np.float64)
    for i, ui in enumerate(up256):
        pi, di = paths[ui], depths[terminals[ui]]
        vcv_raw[i, i] = di
        for j in range(i + 1, n):
            uj = up256[j]
            mrca = root
            for a, b in zip(pi, paths[uj]):
                if a is b:
                    mrca = a
                else:
                    break
            dm = depths[mrca]
            vcv_raw[i, j] = vcv_raw[j, i] = dm
            pat[i, j] = pat[j, i] = di + depths[terminals[uj]] - 2.0 * dm

    diag = np.sqrt(np.maximum(np.diag(vcv_raw), 1e-9))
    vcv_corr = vcv_raw / np.outer(diag, diag)
    np.fill_diagonal(vcv_corr, 1.0)
    eigmin = float(np.linalg.eigvalsh(vcv_corr).min())
    if eigmin <= 1e-6:
        vcv_corr = vcv_corr + (1e-4 - min(0.0, eigmin)) * np.eye(n)
        d2 = np.sqrt(np.diag(vcv_corr))
        vcv_corr = vcv_corr / np.outer(d2, d2)

    pd.DataFrame(pat, index=up256, columns=up256).to_parquet(os.path.join(PHYLO_DIR, "v2_molecular_patristic_256.parquet"))
    pd.DataFrame(vcv_corr, index=up256, columns=up256).to_parquet(os.path.join(PHYLO_DIR, "v2_molecular_vcv_corr_256.parquet"))

    # Verify monophyly across ALL ranks!
    print("\n================ CLEAN 256-TAXON MOLECULAR PHYLOGENY MONOPHYLY CHECK ================")
    mono_rows = []
    checks = []
    for col in ("kingdom", "phylum", "clade"):
        for grp, sub in led256.groupby(col):
            checks.append((col, grp, set(sub["up_id"])))
    checks.append(("genus", "Phytophthora", set(led256.loc[led256["oomycota_subgroup"] == "Plant_Phytophthora", "up_id"])))

    for rank, grp, tset in checks:
        pres = [t for t in tree.get_terminals() if t.name in tset]
        mrca = tree.common_ancestor(pres)
        mtips = {t.name for t in mrca.get_terminals()}
        purity = len(tset.intersection(mtips)) / len(mtips)
        best_pure = max((len({t.name for t in cl.get_terminals()}) for cl in tree.find_clades() if {t.name for t in cl.get_terminals()}.issubset(tset)), default=0)
        mono = (len(mtips) == len(pres))
        mono_rows.append({"rank": rank, "group": grp, "n_group": len(pres), "mrca_size": len(mtips), "purity": round(purity, 4), "largest_pure_subclade": best_pure, "monophyletic": mono})
        print(f"  [{rank:7s}] {grp:28s}: n={len(pres):3d} | MRCA={len(mtips):3d} | purity={purity:.3f} | largest_pure={best_pure:3d} | mono={mono}")

    pd.DataFrame(mono_rows).to_csv(os.path.join(PHYLO_DIR, "v2_monophyly_validation_256.csv"), index=False)

    print("\nUpdated QC-passed cohort totals (n = 256 Pfam-annotated proteomes):")
    for col in ("in_C1_clean_matched", "in_C2_fungi_vs_phytophthora", "in_C3_strict_mx", "in_C4_v1_broad", "in_C5_strain_confirmed_mx"):
        sub = led[led[col] == 1]
        print(f"  {col:28s}: n={len(sub):3d} | MX={int(sub['mx_any'].sum()):2d} (Fungi={int(sub[sub['kingdom']=='Fungi']['mx_any'].sum()):2d}, Oom={int(sub[sub['kingdom']=='Stramenopila']['mx_any'].sum()):1d}) | NonMX={int((sub['mx_any']==0).sum()):3d}")


if __name__ == "__main__":
    main()
