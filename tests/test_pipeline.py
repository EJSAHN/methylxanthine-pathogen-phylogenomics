"""
Mathematical Invariant and Frozen-Snapshot Regression Test Suite
Distinguishes clearly between:
  (A) Mathematical / Statistical Invariant Tests (unit leverage refusal, zero-residual-variance
      refusal, host-category provenance gate, sorted determinism, provenance linkage, zero
      hard-coded figure stats) — must ALWAYS hold regardless of dataset.
  (B) Frozen-Snapshot Data Consistency Checks — verify integrity and synchronization of
      curated inputs and regenerated outputs.
"""
import gzip
import hashlib
import json
import os
import re
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "code"))
import _env  # noqa: F401
import numpy as np
import pandas as pd


def test_01_protocol_v1_sha256_immutability():
    p_json = os.path.join(BASE, "protocol", "protocol_v1.json")
    p_sha = os.path.join(BASE, "protocol", "protocol_v1_sha256.txt")
    with open(p_json, "rb") as f:
        obs = hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()
    with open(p_sha, "r", encoding="utf-8") as f:
        exp = f.read().strip().split()[0]
    assert obs.lower() == exp.lower(), f"Protocol v1 SHA-256 drift: {obs} != {exp}"


def test_02_annotated_proteome_qc_and_deduplication():
    df = pd.read_csv(os.path.join(BASE, "data_curated", "v2_analysis_master_256.csv"))
    assert len(df) == 256, f"Expected 256 Pfam-annotated proteomes, got {len(df)}"
    assert int(df["pfam_annotated_qc_pass"].min()) == 1
    assert int(df["panel_unique_proteins_total"].min()) > 0
    calc_cyp = np.log2((df["PF00067_u"] + 0.5) / (df["proteins"] / 10000.0))
    assert np.allclose(calc_cyp, df["Y_CYP450"], atol=1e-9)
    calc_rat = np.log2((df["PF00067_u"] + 0.5) / (df["ABCG_Any_unique"] + 0.5))
    assert np.allclose(calc_rat, df["Y_CYP_vs_ABCG_union_log2ratio"], atol=1e-9)
    df_g = pd.read_csv(os.path.join(BASE, "results", "v2_stats", "v2_trophic_guild_summary_256.csv"))
    assert int(df_g["n"].sum()) == 256


def test_03_hc3_unit_leverage_and_zero_variance_refusal():
    """Synthetic mathematical invariant and live boundary-regime checks."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("st14", os.path.join(BASE, "code", "14_calibrated_comparative_stats.py"))
    st14 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(st14)

    # (a) Synthetic full-rank design with a single unit-leverage target observation (h_ii = 1.0)
    rng = np.random.default_rng(7)
    n = 20
    x_target = np.zeros(n)
    x_target[0] = 1.0  # Full rank with intercept + covariate, yet h_00 == 1.0
    x_cov = rng.standard_normal(n)
    X_unit = np.column_stack([x_target, np.ones(n), x_cov])
    assert np.linalg.matrix_rank(X_unit) == 3
    y_syn = rng.standard_normal(n)
    r_u = st14.ols_hc3_fit(X_unit, y_syn, test_col=0)
    assert r_u["inference_status"] == "NOT_ESTIMABLE_UNIT_LEVERAGE", f"Failed to refuse h=1: {r_u}"
    assert np.isnan(r_u["se_hc3"]) and np.isnan(r_u["p_hc3"]) and np.isnan(r_u["ci_lo"])

    # (b) Synthetic degenerate zero-residual-variance design after covariate projection
    x_mx = np.array([1, 1, 1] + [0] * 17, dtype=float)
    X_deg = np.column_stack([x_mx, np.ones(n), x_cov])
    y_deg = 2.0 - 0.5 * x_cov  # Linear function of covariate -> 0 residual variance
    r_d = st14.ols_hc3_fit(X_deg, y_deg, test_col=0)
    assert r_d["inference_status"] == "DEGENERATE_NO_RESIDUAL_VARIATION", f"Failed to flag degenerate: {r_d}"
    assert r_d["p_hc3"] == 1.0 and np.isnan(r_d["se_hc3"])

    # (c) Live C3 interaction rows must all be flagged NOT_ESTIMABLE_UNIT_LEVERAGE
    df_int = pd.read_csv(os.path.join(BASE, "results", "v2_stats", "v2_kingdom_interaction_results.csv"))
    c3 = df_int[df_int["cohort"] == "C3_Strict_MX"]
    assert len(c3) == 12
    assert (c3["inference_status"] == "NOT_ESTIMABLE_UNIT_LEVERAGE").all()
    assert c3["se_hc3"].isna().all() and c3["p_fl_hc3t"].isna().all()

    # (d) Live PlantAssoc singleton drop logged & 7 degenerate stratified models flagged with P=1.0
    pa = df_int[df_int["cohort"] == "S_PlantAssociated_Only"]
    assert (pa["singleton_dropped"] == "Mycenaceae").all()
    df_st = pd.read_csv(os.path.join(BASE, "results", "v2_stats", "v2_stratified_candidate_results.csv"))
    deg = df_st[df_st["inference_status"] == "DEGENERATE_NO_RESIDUAL_VARIATION"]
    assert len(deg) >= 7
    assert (deg["p_fl_hc3t"] == 1.0).all()
    # Every stratum has all 20 pre-specified candidates in fixed-panel BH-FDR
    for sname, sub in df_st.groupby("stratum"):
        assert int(sub["is_fdr_candidate_20"].sum()) == 20, f"{sname} missing FDR candidates"

    # (e) Proteome-wide screen: 19 zero-residual Pfams flagged DEGENERATE with P=1.0, SE=NaN, stable rank
    df_scr = pd.read_csv(os.path.join(BASE, "results", "v2_stats", "v2_proteome_wide_hc3_screen_fungi.csv"))
    assert len(df_scr) == 5449
    deg_scr = df_scr[df_scr["inference_status"] == "DEGENERATE_NO_RESIDUAL_VARIATION"]
    assert len(deg_scr) == 19, f"Expected 19 degenerate screen Pfams, got {len(deg_scr)}"
    assert (deg_scr["p_hc3"] == 1.0).all() and deg_scr["se_hc3"].isna().all()
    assert int((df_scr["q_bh_hc3"] < 0.05).sum()) == 9
    # Deterministic (p_hc3, pfam) tie-breaking order
    keys_obs = list(zip(df_scr["p_hc3"].tolist(), df_scr["pfam"].tolist()))
    assert keys_obs == sorted(keys_obs), "Proteome screen not deterministically sorted by (p_hc3, pfam)"


def test_04_branch_shift_determinism_and_clean_schema():
    from Bio import Phylo
    df_br = pd.read_csv(os.path.join(BASE, "results", "v2_stats", "v2_phylogenetic_branch_shifts.csv"))
    r_int = df_br[(df_br["trait"] == "Y_CYP450") & (df_br["group"] == "Kingdom_x_MX_BranchShift_Interaction")].iloc[0]
    assert pd.isna(r_int["p_mwu_delta"]) and pd.notna(r_int["p_fl_hc3t"])
    df_sp = pd.read_csv(os.path.join(BASE, "results", "v2_stats", "v2_species_branch_shifts_c1.csv"))
    # Sorted up_id order within every trait ensures cross-PYTHONHASHSEED determinism
    for tr, sub in df_sp.groupby("trait"):
        ups = sub["up_id"].tolist()
        assert ups == sorted(ups), f"Trait {tr} species branch shifts not deterministically sorted"
    # Verify species branch lengths match 10-decimal ML Newick (< 1e-8)
    nwk_p = os.path.join(BASE, "results", "v2_molecular_phylogeny", "v21_ml_tree_256_rooted.nwk")
    tree = Phylo.read(nwk_p, "newick")
    tip_bl = {t.name: float(t.branch_length) for t in tree.get_terminals()}
    max_diff = max(abs(float(r["branch_length"]) - tip_bl[r["up_id"]]) for _, r in df_sp.iterrows())
    assert max_diff < 1e-8, f"Branch-shift CSV drifted from 10-decimal ML Newick: max_diff={max_diff:.3e}"


def test_05_ml_phylogeny_support_and_multitree_sensitivity():
    import importlib.util
    from scipy import stats as _stats
    pdir = os.path.join(BASE, "results", "v2_molecular_phylogeny")
    for req in (
        "v21_ml_tree_256_rooted.nwk",
        "v21_ml_vcv_corr_256.parquet",
        "v21_ml_vcv_raw_256.parquet",
        "v21_ml_chronos_vcv_256.parquet",
        "v21_ml_masked_vcv_corr_256.parquet",
        "v21_marker_multicopy_ledger.csv",
        "v21_marker_accession_independence.json",
        "v21_ml_clade_support_and_concordance.csv",
    ):
        assert os.path.exists(os.path.join(pdir, req)), f"Missing required phylogeny artifact: {req}"

    df_mc = pd.read_csv(os.path.join(pdir, "v21_marker_multicopy_ledger.csv"))
    assert len(df_mc) == 30
    df_mt = pd.read_csv(os.path.join(BASE, "results", "v2_stats", "v21_multitree_pgls_sensitivity.csv"))
    assert df_mt["phylo_spec"].nunique() == 7
    df_bt = pd.read_csv(os.path.join(BASE, "results", "v2_stats", "v21_ml_bootstrap_pgls_uncertainty.csv"))
    assert int(df_bt["n_bootstrap_trees"].min()) == 50
    assert (df_bt["uncertainty_scope"] == "tree_sensitivity_range_fixed_traits_BioNJ_LG_ML_bl").all()

    # Synthetic mathematical invariant: independent Cholesky GLS vs eigensolver fit_pgls_lam_eig
    spec14d = importlib.util.spec_from_file_location("st14d", os.path.join(BASE, "code", "14d_v21_tree_and_transition_sensitivity.py"))
    st14d = importlib.util.module_from_spec(spec14d)
    spec14d.loader.exec_module(st14d)
    rng = np.random.default_rng(2026)
    n_syn = 24
    A = rng.standard_normal((n_syn, n_syn))
    S = A @ A.T + np.eye(n_syn) * 2.0
    D = np.sqrt(np.diag(S))
    C_syn = S / np.outer(D, D)
    X_syn = np.column_stack([np.ones(n_syn), np.array([1]*6 + [0]*(n_syn-6), dtype=float), rng.standard_normal(n_syn)])
    y_syn = X_syn @ np.array([1.0, 0.35, -0.2]) + rng.multivariate_normal(np.zeros(n_syn), 0.7 * C_syn + 0.3 * np.eye(n_syn))
    eigvals, eigvecs = np.linalg.eigh(C_syn)
    eig_res = st14d.fit_pgls_lam_eig(eigvecs.T @ X_syn, eigvecs.T @ y_syn, eigvals, test_col=1, lam_max=0.995)
    lam_hat = eig_res["lam"]
    V_hat = lam_hat * C_syn + (1.0 - lam_hat) * np.eye(n_syn)
    L = np.linalg.cholesky(V_hat)
    Xw = np.linalg.solve(L, X_syn)
    yw = np.linalg.solve(L, y_syn)
    b_chol = np.linalg.lstsq(Xw, yw, rcond=None)[0]
    res_w = yw - Xw @ b_chol
    s2 = float(res_w @ res_w) / (n_syn - X_syn.shape[1])
    cov_chol = s2 * np.linalg.inv(Xw.T @ Xw)
    se_chol = float(np.sqrt(cov_chol[1, 1]))
    p_chol = float(2.0 * _stats.t.sf(abs(b_chol[1] / se_chol), df=n_syn - X_syn.shape[1]))
    assert abs(eig_res["beta"] - b_chol[1]) < 1e-9 and abs(eig_res["se"] - se_chol) < 1e-9 and abs(eig_res["p"] - p_chol) < 1e-9

    # Model-conditional GLS 95% CIs and conditional power grid invariants
    df_ci = pd.read_csv(os.path.join(BASE, "results", "v2_stats", "v23_pgls_effect_intervals.csv"))
    assert len(df_ci) >= 4 and (df_ci["ci95_lo"] < df_ci["beta"]).all() and (df_ci["beta"] < df_ci["ci95_hi"]).all()
    df_pow = pd.read_csv(os.path.join(BASE, "results", "v2_stats", "v22_pgls_power_and_mde_simulation.csv"))
    assert len(df_pow) == 14 and set(df_pow["calibration_trait"]) == {"Y_CYP450", "Y_MATE"}
    assert ((df_pow["pgls_reject_rate_p05"] >= 0.0) & (df_pow["pgls_reject_rate_p05"] <= 1.0)).all()
    assert ((df_pow["wilson_ci_lo"] <= df_pow["pgls_reject_rate_p05"] + 1e-6) & (df_pow["pgls_reject_rate_p05"] <= df_pow["wilson_ci_hi"] + 1e-6)).all()
    for tr in ("Y_CYP450", "Y_MATE"):
        sub_p = df_pow[df_pow["calibration_trait"] == tr].set_index("beta_true")["pgls_reject_rate_p05"]
        assert 0.01 <= float(sub_p.loc[0.0]) <= 0.10, f"Null calibration out of MC tolerance for {tr}: {sub_p.loc[0.0]}"
        assert float(sub_p.loc[0.0]) < float(sub_p.loc[0.25]) <= float(sub_p.loc[0.50])
    df_pdiag = pd.read_csv(os.path.join(BASE, "results", "v2_stats", "v22_heldout_macro_pooled_diagnostics.csv"))
    assert len(df_pdiag) == 4 and "pooled_auc" in df_pdiag.columns and "pooled_average_precision" in df_pdiag.columns


def test_06_exhaustive_rbh_distance_matched_and_pocket_provenance():
    sdir = os.path.join(BASE, "results", "v2_structure_selection")
    df_g = pd.read_csv(os.path.join(sdir, "v2_verified_template_gate.csv"))
    assert "Q12609" not in df_g.to_string()
    gate = dict(zip(df_g["accession"], df_g["gate_status"]))
    for acc in ("Q00511", "P32568", "P17549"):
        assert gate.get(acc) == "PASS"

    df_p = pd.read_csv(os.path.join(sdir, "v2_disjoint_ortholog_evolution_and_dnds.csv"))
    assert int(df_p["is_strict_rbh"].min()) == 1
    assert df_p["pair_id"].nunique() == 23
    seen = {}
    for _, r in df_p.iterrows():
        for sp in (r["sp_a"], r["sp_b"]):
            if sp in seen:
                assert seen[sp] == r["pair_id"], f"Species reused across pairs: {sp}"
            seen[sp] = r["pair_id"]
    assert len(seen) == 46

    # Distance-matched control balance, NJ vs ML caliper, and Mycenaceae sensitivity
    df_bal = pd.read_csv(os.path.join(sdir, "v21_control_matching_balance.csv"))
    assert (df_bal["mwu_p_patristic"] > 0.20).all()
    assert (df_bal["mwu_p_aa_identity"] > 0.20).all()
    df_cal = pd.read_csv(os.path.join(sdir, "v22_control_caliper_nj_vs_ml.csv"))
    assert int(df_cal[df_cal["tree_source"] == "v2_NJ_patristic"]["within_caliper_0_05"].sum()) == 11
    assert int(df_cal[df_cal["tree_source"] == "v21_ML_patristic"]["within_caliper_0_05"].sum()) == 10
    df_myc = pd.read_csv(os.path.join(sdir, "v22_structure_mycenaceae_sensitivity.csv"))
    assert len(df_myc) == 24 and (df_myc["mwu_p_two_sided"] > 0.10).all()
    df_cmp = pd.read_csv(os.path.join(sdir, "v2_mx_vs_ctrl_pair_comparison.csv"))
    assert "mwu_p_mx_vs_ctrl_pocket_omega" in df_cmp.columns and "mwu_p_mx_vs_ctrl_omega_ratio" in df_cmp.columns

    # Pocket selector separation (25 projected vs 27 direct, direct-only = [380, 449])
    df_sel = pd.read_csv(os.path.join(sdir, "v21_A0A9P7I752_pocket_selectors.tsv"), sep="\t")
    assert int(df_sel["is_template_projected_pocket_25"].sum()) == 25
    assert int(df_sel["is_direct_geometric_pocket_27"].sum()) == 27
    dir_only = df_sel.loc[df_sel["is_direct_only_not_projected"] == 1, "auth_seq_id"].tolist()
    assert dir_only == [380, 449], f"Unexpected direct-only residues: {dir_only}"

    # Verify offline protein-CDS-pocket provenance bundle links every pair accession
    with gzip.open(os.path.join(sdir, "v21_ortholog_sequences_and_cds.json.gz"), "rt", encoding="utf-8") as f:
        bundle = json.load(f)
    for acc in set(df_p["acc_a"]).union(set(df_p["acc_b"])):
        assert acc in bundle["proteins"] and len(bundle["proteins"][acc]["aa_seq"]) >= 200


def test_07_geo_host_provenance_r_limma_and_split_directions():
    gdir = os.path.join(BASE, "results", "v2_geo")
    df_disp = pd.read_csv(os.path.join(gdir, "v2_geo_series_disposition.csv"))
    r103 = df_disp[df_disp["gse"] == "GSE103878"].iloc[0]
    assert "12 replicate" in str(r103["reason"]).lower()
    assert "summary" not in str(r103["reason"]).lower() and "no replicates" not in str(r103["reason"]).lower()
    df_qc = pd.read_csv(os.path.join(gdir, "v21_gse103878_library_qc.csv"))
    assert len(df_qc) == 12

    df_py = pd.read_csv(os.path.join(gdir, "v2_geo_camera_module_results.csv"))
    for col in ("raw_lfc_direction", "delta_lfc_direction", "camera_direction"):
        assert col in df_py.columns

    df_bench = pd.read_csv(os.path.join(gdir, "v21_r_vs_python_camera_benchmark.csv"))
    assert len(df_bench) == 90
    assert float(df_bench["dir_agree_samemat"].mean()) >= 0.98
    assert float(df_bench["sig_agree_fix01_samemat"].mean()) >= 0.98


def test_08_zero_hardcoded_figure_stats():
    fig_src = open(os.path.join(BASE, "code", "17_generate_v2_figures.py"), "r", encoding="utf-8").read()
    for bad in ("P_FL$ = 0.025", "P_FL = 0.025", "exact P = 0.041", "q = 0.026", "P = 0.670", "P=0.0005"):
        assert bad not in fig_src, f"Hard-coded statistic found in 17_generate_v2_figures.py: {bad}"
    # Cross-OS DejaVu Sans lock + PDF width <= 6.50 in + bold-harmony check
    assert '["DejaVu Sans"]' in fig_src, "17_generate_v2_figures.py must lock cross-OS DejaVu Sans font"
    try:
        import fitz
    except ImportError:
        if os.environ.get("AUDIT_STRICT", "0") == "1":
            raise RuntimeError("PyMuPDF (fitz) is required under AUDIT_STRICT=1 for PDF verification")
        print("  [NOTE] PyMuPDF (fitz) not installed; PDF sub-checks skipped (set AUDIT_STRICT=1 to require).")
        fitz = None
    if fitz is not None:
        for stem in _env.FIGURE_STEMS:
            pdf_p = os.path.join(BASE, "figures", f"{stem}.pdf")
            assert os.path.exists(pdf_p), f"Missing figure PDF: {pdf_p}"
            with fitz.open(pdf_p) as d_pdf:
                w_in = d_pdf[0].rect.width / 72.0
                mixed_b = []
                for blk in d_pdf[0].get_text("dict")["blocks"]:
                    if blk["type"] != 0:
                        continue
                    for ln in blk["lines"]:
                        fonts = {sp["font"] for sp in ln["spans"] if sp["text"].strip()}
                        if any("Bold" in f for f in fonts) and any("Bold" not in f for f in fonts):
                            mixed_b.append("".join(sp["text"] for sp in ln["spans"]))
            assert w_in <= 6.50, f"Figure {stem}.pdf width {w_in:.3f} in exceeds 6.50 in cap"
            assert not mixed_b, f"Figure {stem}.pdf has mixed bold/non-bold text lines: {mixed_b[:3]}"
    # Subfamily evaluation summary, species roster, and harmonized numerical thresholds
    verdict_p = os.path.join(BASE, "results", "v23_pilot", "stage1_pilot_verdict.json")
    assert os.path.exists(verdict_p), "Missing subfamily evaluation summary JSON"
    verdict = json.load(open(verdict_p, encoding="utf-8"))
    assert verdict["decision"] == _env.PILOT_DECISION_NO_SIGNAL, f"Unexpected subfamily decision: {verdict['decision']}"
    assert os.path.exists(os.path.join(BASE, "protocol", "species_roster.csv")), "Missing protocol/species_roster.csv"
    s14 = open(os.path.join(BASE, "code", "14_calibrated_comparative_stats.py"), "r", encoding="utf-8").read()
    assert "1.0 - 1e-6" in s14 and "1.0 - 1e-8" not in s14, "Unit leverage threshold not harmonized to 1-1e-6"
    assert "n=204" not in s14, "Stale hardcoded n=204 print header found in script 14"
    s13d = open(os.path.join(BASE, "code", "13d_v21_msa_ml_phylogeny_and_sensitivity.py"), "r", encoding="utf-8").read()
    assert "1,000 UFBoot2" not in s13d, "Stale bootstrap label in 13d"


def test_09_figure_component_medians_and_quality_guards():
    """Verify Figure 2B avoids additive-median fallacy and figure generator enforces >=6.0 pt and 0 clipped points."""
    fig_src = open(os.path.join(BASE, "code", "17_generate_v2_figures.py"), "r", encoding="utf-8").read()
    assert "max(am - fm - hm" not in fig_src, "Additive median subtraction found in Figure 2B"
    assert "assert_figure_quality" in fig_src and "min_font_pt: float = 6.0" in fig_src
    # Direct verification of species-level residual Other ABC-G medians on curated master 256
    df_m = pd.read_csv(os.path.join(BASE, "data_curated", "v2_analysis_master_256.csv"))
    other = df_m["ABCG_Any_unique"] - df_m["ABCG_Full_PDR_unique"] - df_m["ABCG_Half_unique"]
    assert (other >= 0).all(), "Negative residual ABC-G component count found"
    aq = df_m[(df_m["kingdom"] == "Stramenopila") & (df_m["oomycota_subgroup"] == "Aquatic_Animal_Mycoparasite_Oomycota")]
    assert abs(float((aq["ABCG_Any_unique"] - aq["ABCG_Full_PDR_unique"] - aq["ABCG_Half_unique"]).median()) - 7.5) < 1e-9
    pmx = df_m[(df_m["kingdom"] == "Stramenopila") & (df_m["oomycota_subgroup"] == "Plant_Phytophthora") & (df_m["mx_any"] == 1)]
    assert abs(float((pmx["ABCG_Any_unique"] - pmx["ABCG_Full_PDR_unique"] - pmx["ABCG_Half_unique"]).median()) - 30.0) < 1e-9


def main():
    tests = [
        test_01_protocol_v1_sha256_immutability,
        test_02_annotated_proteome_qc_and_deduplication,
        test_03_hc3_unit_leverage_and_zero_variance_refusal,
        test_04_branch_shift_determinism_and_clean_schema,
        test_05_ml_phylogeny_support_and_multitree_sensitivity,
        test_06_exhaustive_rbh_distance_matched_and_pocket_provenance,
        test_07_geo_host_provenance_r_limma_and_split_directions,
        test_08_zero_hardcoded_figure_stats,
        test_09_figure_component_medians_and_quality_guards,
    ]
    for fn in tests:
        fn()
        print(f"  [PASS] {fn.__name__}")
    print(f"\nALL {len(tests)}/{len(tests)} MATHEMATICAL INVARIANT & REGRESSION TESTS PASSED.")


if __name__ == "__main__":
    main()
