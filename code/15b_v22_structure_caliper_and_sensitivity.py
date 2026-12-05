"""
Stage 5b: Offline NJ-vs-ML control caliper audit and Mycenaceae exclusion sensitivity.
Recomputes offline from frozen ortholog CSVs and NJ/ML patristic matrices:
  1. v22_control_caliper_nj_vs_ml.csv (pair-level NJ vs. ML caliper audit across all 11 matched pairs)
  2. v22_structure_mycenaceae_sensitivity.csv (Mycenaceae both-arms-excluded sensitivity across
     all 3 families and all 4 endpoints: AA ratio, direct pocket omega, pocket/scaffold omega ratio,
     and delta aromaticity)
  3. Synchronizes v21_control_matching_balance.csv (adding initial NJ matching provenance, NJ vs. ML
     caliper counts, and SMD) and v2_mx_vs_ctrl_pair_comparison.csv (adding mwu_p_mx_vs_ctrl_pocket_omega).
"""
import importlib.util
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402

import numpy as np
import pandas as pd
from scipy import stats

OUT_DIR = os.path.join(_env.RESULTS_DIR, "v2_structure_selection")


def main():
    spec = importlib.util.spec_from_file_location("s15", os.path.join(_env.CODE_DIR, "15_orthologs_structure_and_selection.py"))
    s15 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s15)

    df_pairs = pd.read_csv(os.path.join(OUT_DIR, "v2_disjoint_ortholog_evolution_and_dnds.csv"))
    df_bal = pd.read_csv(os.path.join(OUT_DIR, "v21_control_matching_balance.csv"))
    df_comp = pd.read_csv(os.path.join(OUT_DIR, "v2_mx_vs_ctrl_pair_comparison.csv"))

    # Add direct pocket_omega between-group MWU alongside pocket/scaffold omega ratio
    p_dir_map = {}
    p_rat_map = {}
    for fk in ("UOX", "ABCG_Snq2", "CYP53A1"):
        mx_u = df_pairs[(df_pairs["family"] == fk) & (df_pairs["pair_type"] == "MX_vs_NonMX") & (df_pairs["cds_unsaturated_valid"] == 1)]
        ct_u = df_pairs[(df_pairs["family"] == fk) & (df_pairs["pair_type"] == "CTRL_NonMX_vs_NonMX") & (df_pairs["cds_unsaturated_valid"] == 1)]
        p_dir_map[fk] = float(stats.mannwhitneyu(mx_u["pocket_omega"].dropna(), ct_u["pocket_omega"].dropna()).pvalue) if (len(mx_u) >= 3 and len(ct_u) >= 3) else np.nan
        mr = mx_u["omega_pocket_to_scaffold_ratio"].dropna()
        cr = ct_u["omega_pocket_to_scaffold_ratio"].dropna()
        p_rat_map[fk] = float(stats.mannwhitneyu(mr, cr).pvalue) if (len(mr) >= 3 and len(cr) >= 3) else np.nan

    df_comp["mwu_p_mx_vs_ctrl_pocket_omega"] = df_comp["family"].map(p_dir_map)
    df_comp["mwu_p_mx_vs_ctrl_omega_ratio"] = df_comp["family"].map(p_rat_map)
    df_comp.to_csv(os.path.join(OUT_DIR, "v2_mx_vs_ctrl_pair_comparison.csv"), index=False)

    s15.export_v22_caliper_and_mycenaceae_sensitivity(df_pairs, df_bal)
    df_bal.to_csv(os.path.join(OUT_DIR, "v21_control_matching_balance.csv"), index=False)

    print("=== v22_control_caliper_nj_vs_ml.csv ===")
    print(pd.read_csv(os.path.join(OUT_DIR, "v22_control_caliper_nj_vs_ml.csv")).to_string(index=False))
    print("\n=== v22_structure_mycenaceae_sensitivity.csv ===")
    print(pd.read_csv(os.path.join(OUT_DIR, "v22_structure_mycenaceae_sensitivity.csv")).to_string(index=False))
    print("\n=== Updated v2_mx_vs_ctrl_pair_comparison.csv ===")
    print(df_comp.to_string(index=False))


if __name__ == "__main__":
    main()
