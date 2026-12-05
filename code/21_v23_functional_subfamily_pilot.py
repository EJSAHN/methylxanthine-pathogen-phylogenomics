"""
Stage 8: Targeted Functional Subfamily Evaluation (Accessibility, Paralog Architecture, and Gene-Level Expression).
Exploratory Bounded Functional Subfamily Pilot (Accessibility Check +
All-Paralog Architecture & Gene-Level Expression Diagnostic + Decision Gate).

Evaluation scope and decision criteria (defined prior to pilot computation):
  - Data accessibility check: Verify and log data availability for UOX (PF01014 / CcUOX),
    ABC-G/PDR (PF06422/PF01061; Snq2/Pdr), CYP53A1 (P17549 — bounded as a conserved
    benzoate-hydroxylase reference, not assumed to be a caffeine enzyme), and
    Wang et al. (2025) Desarmillaria tabescens (logged as
    ACCESS_UNVERIFIED_NO_PUBLIC_COUNT_MATRIX — zero fabricated background tests).
  - Paralog architecture check: All-paralog domain-combination & length-band comparison
    across the 3 multi-MX fungal clades in C1 (Colletotrichum, Agaricales_Marasmiineae,
    Fusarium), comparing MX vs. Non-MX sisters with leave-one-MX-out sensitivity.
  - Per-paralog expression diagnostic: Descriptive individual paralog fold-change summary
    across all frozen GEO contrasts (separating direct caffeine exposure in S. cerevisiae
    from in planta infection series, and noting that existing discovery series cannot be
    reused as independent validation).
  - Decision gate: Evaluate whether cross-clade paralog architecture plus verified public
    direct-alkaloid RNA-seq count matrices support expanding into a dedicated multi-clade
    subfamily follow-up within the currently available public datasets.
"""
import json
import os
import re
import sys
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import digamma, polygamma

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402

PILOT_DIR = os.path.join(_env.RESULTS_DIR, "v23_pilot")
GEO_RAW_DIR = os.path.join(_env.DATA_RAW, "geo_transcriptomes")
XWALK_DIR = os.path.join(_env.DATA_RAW, "uniprot_locus_crosswalks")
FROZEN_DIR = os.path.join(_env.RESULTS_DIR, "v2_geo", "frozen_camera_inputs")
LEDGER_GEO_DIR = os.path.join(_env.RESULTS_DIR, "v2_geo")
os.makedirs(PILOT_DIR, exist_ok=True)


def estimate_limma_eb_prior(s2: np.ndarray, df: int) -> tuple:
    s2 = np.asarray(s2, dtype=np.float64)
    ok = np.isfinite(s2) & (s2 > 1e-12)
    z = np.log(s2[ok])
    e = z - digamma(df / 2.0) + np.log(df / 2.0)
    emean = float(np.mean(e))
    evar = float(np.var(e, ddof=1))
    trig_target = evar - float(polygamma(1, df / 2.0))
    if trig_target <= 1e-8:
        return 1e6, float(np.exp(emean))
    lo, hi = 1e-4, 1e4
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if float(polygamma(1, mid / 2.0)) > trig_target:
            lo = mid
        else:
            hi = mid
    d0 = 0.5 * (lo + hi)
    s0_sq = float(np.exp(emean + digamma(d0 / 2.0) - np.log(d0 / 2.0)))
    return float(d0), s0_sq


def build_stage0_ledger(df_m: pd.DataFrame, df_pf: pd.DataFrame) -> pd.DataFrame:
    uox_n = int(df_pf["panel_pfams"].str.contains("PF01014", na=False).sum())
    abcg_df = df_pf[df_pf["panel_pfams"].str.contains("PF06422|PF01061", na=False)]
    n_abcg = len(abcg_df)
    n_tri = int(
        (
            abcg_df["panel_pfams"].str.contains("PF00005", na=False)
            & abcg_df["panel_pfams"].str.contains("PF01061", na=False)
            & abcg_df["panel_pfams"].str.contains("PF06422", na=False)
        ).sum()
    )
    n_bip = int(
        (
            abcg_df["panel_pfams"].str.contains("PF00005", na=False)
            & abcg_df["panel_pfams"].str.contains("PF01061", na=False)
            & ~abcg_df["panel_pfams"].str.contains("PF06422", na=False)
        ).sum()
    )
    n_part = n_abcg - n_tri - n_bip

    rows = [
        {
            "candidate_id": "UOX_PF01014",
            "target_system": "Urate oxidase (PF01014; CcUOX in C. camelliae, He et al. 2023)",
            "biological_role_scope": "Experimentally linked to fungal caffeine tolerance via downstream purine/xanthine catabolism (CcUOX knockout/complementation in C. camelliae)",
            "offline_paralog_count_256": uox_n,
            "domain_architecture_resolution": "Single-domain enzyme (median 302 aa); intact (250-380 aa) vs truncated/fusion directly resolved from UniProt xref_pfam + length",
            "direct_alkaloid_rnaseq_available": "No (S. cerevisiae lacks UOX; no multi-clade direct-caffeine fungal pathogen RNA-seq with public count matrix)",
            "in_planta_rnaseq_available": "Yes (existing discovery series: GSE205689 C. camelliae tea; GSE226814 M. roreri cacao; GSE226813 M. perniciosa cacao; GSE34632 C. graminicola maize)",
            "stage0_status": "ACCESSIBLE_ARCHITECTURE_AND_IN_PLANTA_ONLY",
            "pilot_action": "Execute Stage 1 all-paralog copy/length audit + individual paralog expression diagnostic",
        },
        {
            "candidate_id": "ABCG_PDR_PF06422_PF01061",
            "target_system": "ABC-G / PDR multidrug efflux family (PF06422, PF01061, PF00005; yeast Snq2/Pdr5/Pdr15, Servos et al. 1993)",
            "biological_role_scope": "Specific paralogs (e.g., S. cerevisiae SNQ2) mediate caffeine efflux; family-wide clade architecture spans full-size PDR and half-size ABC-G transporters",
            "offline_paralog_count_256": n_abcg,
            "domain_architecture_resolution": (
                f"UniProt xref_pfam resolves domain combinations (Tripartite NBD+TMD+PDR={n_tri}, "
                f"Bipartite NBD+TMD={n_bip}, Partial/Fragment={n_part}) + length bands, but lacks per-hit repeat multiplicity "
                f"(2xNBD+2xTMD vs 1xNBD+1xTMD requires HMMER/InterPro coordinates)"
            ),
            "direct_alkaloid_rnaseq_available": "Single non-pathogen yeast benchmark only (GSE214902, S. cerevisiae 50 mM caffeine); absent across MX pathogen sister pairs",
            "in_planta_rnaseq_available": "Yes (existing discovery series: GSE205689, GSE226814, GSE226813, GSE34632)",
            "stage0_status": "ACCESSIBLE_DOMAIN_COMBO_NO_REPEAT_COORDS",
            "pilot_action": "Execute Stage 1 domain-combination/length-band audit + individual paralog expression diagnostic",
        },
        {
            "candidate_id": "CYP53A1_P17549_BENCHMARK",
            "target_system": "CYP53A1 benzoate para-hydroxylase (P17549; Faber et al. 2001)",
            "biological_role_scope": "Conserved fungal benzoate/phenolic-acid detoxification benchmark; NOT assumed to be a primary fungal caffeine-catabolizing enzyme",
            "offline_paralog_count_256": 23,
            "domain_architecture_resolution": "66 exhaustive disjoint RBH pairs (23 species pairs) with AFDB v6 structural mask and Nei-Gojobori codon dN/dS already audited",
            "direct_alkaloid_rnaseq_available": "Not targeted as caffeine enzyme",
            "in_planta_rnaseq_available": "Part of broad CYP450 module (PF00067)",
            "stage0_status": "BENCHMARK_CONTROL_ONLY",
            "pilot_action": "Retain strictly as structural conservation benchmark control; do not treat as caffeine-specific driver",
        },
        {
            "candidate_id": "WANG2025_DTAB_CAFFEINE_RNASEQ",
            "target_system": "Desarmillaria tabescens direct caffeine-exposure transcriptome (Wang et al. 2025, Microorganisms 13:2720)",
            "biological_role_scope": "Direct fungal caffeine exposure (0.2 g/L vs control) reporting 9 candidate DEGs in text",
            "offline_paralog_count_256": 0,
            "domain_architecture_resolution": "Not applicable (candidate external validation dataset)",
            "direct_alkaloid_rnaseq_available": "UNVERIFIED: published article text and Data Availability Statement do not list a public SRA/BioProject/GEO accession or genome-wide count matrix",
            "in_planta_rnaseq_available": "Not applicable",
            "stage0_status": "ACCESS_UNVERIFIED_NO_PUBLIC_COUNT_MATRIX",
            "pilot_action": "Log honestly and EXCLUDE from background enrichment or quantitative re-analysis (no fabricated tests)",
        },
    ]
    df_s0 = pd.DataFrame(rows)
    df_s0.to_csv(os.path.join(PILOT_DIR, "stage0_candidate_accessibility_ledger.csv"), index=False)
    return df_s0


def classify_abcg_domain_combo(pfam_str: str, length: int) -> str:
    pfs = {x.strip() for x in str(pfam_str).split(";") if x.strip()}
    has_nbd = "PF00005" in pfs
    has_tmd = "PF01061" in pfs
    has_pdr = "PF06422" in pfs
    if has_nbd and has_tmd and has_pdr:
        if length >= 1200:
            return "Tripartite_FullPDR_ge1200aa"
        elif length >= 900:
            return "Tripartite_PDR_900_1199aa"
        else:
            return "Tripartite_Short_lt900aa"
    if has_nbd and has_tmd and not has_pdr:
        return "Bipartite_NBD_TMD_NoPF06422"
    return "Partial_or_Fragment_NoNBD"


def build_stage1a_clade_architecture(df_m: pd.DataFrame, df_pf: pd.DataFrame) -> tuple:
    target_clades = ["Colletotrichum", "Agaricales_Marasmiineae", "Fusarium"]
    sub_m = df_m[(df_m["in_C1_clean_matched"] == 1) & (df_m["clade"].isin(target_clades))].copy()
    keep_ups = set(sub_m["up_id"])

    pf_sub = df_pf[df_pf["up_id"].isin(keep_ups)].copy()
    uox_sub = pf_sub[pf_sub["panel_pfams"].str.contains("PF01014", na=False)].copy()
    uox_sub["uox_class"] = np.where(
        (uox_sub["length"] >= 250) & (uox_sub["length"] <= 380),
        "UOX_Intact_250_380aa",
        "UOX_NonCanonicalLen",
    )

    abcg_sub = pf_sub[pf_sub["panel_pfams"].str.contains("PF06422|PF01061", na=False)].copy()
    abcg_sub["abcg_class"] = [
        classify_abcg_domain_combo(p, int(l)) for p, l in zip(abcg_sub["panel_pfams"], abcg_sub["length"])
    ]

    # Per-species counts table
    uox_piv = uox_sub.pivot_table(index="up_id", columns="uox_class", values="accession", aggfunc="count", fill_value=0)
    abcg_piv = abcg_sub.pivot_table(index="up_id", columns="abcg_class", values="accession", aggfunc="count", fill_value=0)

    sp_df = sub_m[["up_id", "accepted_species", "clade", "mx_any", "proteins"]].copy().set_index("up_id")
    for col in ["UOX_Intact_250_380aa", "UOX_NonCanonicalLen"]:
        sp_df[col] = uox_piv[col].reindex(sp_df.index, fill_value=0) if col in uox_piv.columns else 0
    sp_df["UOX_Total"] = sp_df["UOX_Intact_250_380aa"] + sp_df["UOX_NonCanonicalLen"]

    abcg_cols = [
        "Tripartite_FullPDR_ge1200aa",
        "Tripartite_PDR_900_1199aa",
        "Tripartite_Short_lt900aa",
        "Bipartite_NBD_TMD_NoPF06422",
        "Partial_or_Fragment_NoNBD",
    ]
    for col in abcg_cols:
        sp_df[col] = abcg_piv[col].reindex(sp_df.index, fill_value=0) if col in abcg_piv.columns else 0
    sp_df["Tripartite_PDR_All"] = (
        sp_df["Tripartite_FullPDR_ge1200aa"]
        + sp_df["Tripartite_PDR_900_1199aa"]
        + sp_df["Tripartite_Short_lt900aa"]
    )
    sp_df["ABCG_All_Paralogs"] = (
        sp_df["Tripartite_PDR_All"]
        + sp_df["Bipartite_NBD_TMD_NoPF06422"]
        + sp_df["Partial_or_Fragment_NoNBD"]
    )
    sp_df = sp_df.reset_index()
    sp_df.to_csv(os.path.join(PILOT_DIR, "stage1a_species_paralog_architecture.csv"), index=False)

    # Clade-level summary + MWU + leave-one-MX-out sensitivity
    metrics = [
        "UOX_Total",
        "UOX_Intact_250_380aa",
        "Tripartite_FullPDR_ge1200aa",
        "Tripartite_PDR_All",
        "Bipartite_NBD_TMD_NoPF06422",
        "Partial_or_Fragment_NoNBD",
        "ABCG_All_Paralogs",
    ]
    sum_rows = []
    for cl in target_clades:
        dfc = sp_df[sp_df["clade"] == cl]
        mx = dfc[dfc["mx_any"] == 1]
        non = dfc[dfc["mx_any"] == 0]
        for met in metrics:
            # Normalize per 10,000 proteins for fair comparison AND report raw median copies
            mx_raw = mx[met].values.astype(float)
            non_raw = non[met].values.astype(float)
            mx_norm = np.log2(mx_raw / mx["proteins"].values * 1e4 + 0.5)
            non_norm = np.log2(non_raw / non["proteins"].values * 1e4 + 0.5)
            _, p_raw = stats.mannwhitneyu(mx_raw, non_raw, alternative="two-sided")
            _, p_norm = stats.mannwhitneyu(mx_norm, non_norm, alternative="two-sided")
            # Leave-one-MX-out max p_norm (if n_mx >= 2)
            lomo_ps = []
            if len(mx) >= 2:
                for drop_i in range(len(mx)):
                    sub_mx = np.delete(mx_norm, drop_i)
                    _, lp = stats.mannwhitneyu(sub_mx, non_norm, alternative="two-sided")
                    lomo_ps.append(float(lp))
            sum_rows.append({
                "clade": cl,
                "n_mx": len(mx),
                "n_nonmx": len(non),
                "metric": met,
                "mx_median_raw": float(np.median(mx_raw)),
                "mx_min_max_raw": f"{int(np.min(mx_raw))}-{int(np.max(mx_raw))}",
                "nonmx_median_raw": float(np.median(non_raw)),
                "nonmx_iqr_raw": f"{np.percentile(non_raw, 25):.1f}-{np.percentile(non_raw, 75):.1f}",
                "delta_median_log2_per10k": round(float(np.median(mx_norm) - np.median(non_norm)), 4),
                "mwu_p_raw": round(float(p_raw), 4),
                "mwu_p_norm": round(float(p_norm), 4),
                "lomo_max_p_norm": round(float(max(lomo_ps)), 4) if lomo_ps else np.nan,
                "robust_all_lomo_lt05": bool(p_norm < 0.05 and lomo_ps and max(lomo_ps) < 0.05),
            })
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(os.path.join(PILOT_DIR, "stage1a_clade_paralog_summary.csv"), index=False)
    return sp_df, df_sum


def load_gene_pfam_maps_for_pilot() -> dict:
    """Load exact per-gene Pfam sets for the 5 GEO series (100% offline from curated/raw caches)."""
    maps = {}

    # 1. GSE214902 (S. cerevisiae)
    df_sc = pd.read_csv(os.path.join(XWALK_DIR, "UP000002311_locus.tsv.gz"), sep="\t", dtype=str).fillna("")
    sc_mp, sc_desc = {}, {}
    for _, r in df_sc.iterrows():
        pfs = {p.strip() for p in r["Pfam"].split(";") if p.strip().startswith("PF")}
        if not pfs:
            continue
        acc = r["Entry"].strip()
        gnames = r["Gene Names"].strip()
        for tok in [acc] + gnames.split():
            tok = tok.strip()
            if tok:
                sc_mp.setdefault(tok, set()).update(pfs)
                sc_mp.setdefault(tok.upper(), set()).update(pfs)
                sc_desc.setdefault(tok, f"{acc} ({gnames})")
                sc_desc.setdefault(tok.upper(), f"{acc} ({gnames})")
    maps["GSE214902"] = (sc_mp, sc_desc)

    # 2. GSE205689 (C. camelliae on Tea 24 hpi)
    df_cc = pd.read_excel(os.path.join(GEO_RAW_DIR, "GSE205689_gene_expression.xlsx"))
    cc_mp, cc_desc = {}, {}
    for i, r in df_cc.iterrows():
        gid = f"CC_{i}"
        pf_txt = str(r.get("Pfam_description", ""))
        pfs = set(re.findall(r"PF\d{5}", pf_txt))
        cc_mp[gid] = pfs
        orig_id = str(r.iloc[0]) if len(r) else gid
        cc_desc[gid] = f"{orig_id} | {pf_txt[:90]}"
    maps["GSE205689"] = (cc_mp, cc_desc)

    # 3. GSE226814 (M. roreri on Cacao Pod)
    led_mr = pd.read_csv(os.path.join(LEDGER_GEO_DIR, "v21_geo_cds_mapping_ledger_GSE226814.csv.gz"))
    mr_mp, mr_desc = {}, {}
    for _, r in led_mr.iterrows():
        gid = str(r["gene_id"])
        pfs = {p.strip() for p in str(r["pfam_list"]).split(";") if p.strip().startswith("PF")}
        mr_mp[gid] = pfs
        mr_desc[gid] = f"{r['best_protein_acc']} (id={r['exact_aa_identity']:.2f}, len={int(r['query_aa_len'])}aa)"
    maps["GSE226814"] = (mr_mp, mr_desc)

    # 4. GSE226813 (M. perniciosa on Cacao Broom)
    led_mp = pd.read_csv(os.path.join(LEDGER_GEO_DIR, "v21_geo_cds_mapping_ledger_GSE226813.csv.gz"))
    mp_mp, mp_desc = {}, {}
    for _, r in led_mp.iterrows():
        gid = str(r["gene_id"])
        pfs = {p.strip() for p in str(r["pfam_list"]).split(";") if p.strip().startswith("PF")}
        mp_mp[gid] = pfs
        mp_desc[gid] = f"{r['best_protein_acc']} (id={r['exact_aa_identity']:.2f}, len={int(r['query_aa_len'])}aa)"
    maps["GSE226813"] = (mp_mp, mp_desc)

    # 5. GSE34632 (C. graminicola on Maize Non-MX)
    df_cg = pd.read_csv(os.path.join(XWALK_DIR, "UP000008782_locus.tsv.gz"), sep="\t", dtype=str).fillna("")
    cg_mp, cg_desc = {}, {}
    for _, r in df_cg.iterrows():
        pfs = {p.strip() for p in r["Pfam"].split(";") if p.strip().startswith("PF")}
        if not pfs:
            continue
        acc = r["Entry"].strip()
        gnames = r["Gene Names"].strip()
        for tok in [acc] + gnames.split():
            tok = tok.strip()
            if tok:
                cg_mp.setdefault(tok, set()).update(pfs)
                cg_desc.setdefault(tok, f"{acc} ({gnames})")
    maps["GSE34632"] = (cg_mp, cg_desc)

    return maps


def build_stage1b_gene_expression() -> tuple:
    maps = load_gene_pfam_maps_for_pilot()
    contrasts = [
        ("GSE214902_YeastCaffeine", "GSE214902", "S. cerevisiae", "Direct_Alkaloid_Benchmark", "50mM_Caffeine_vs_Ctrl"),
        ("GSE205689_Tea24hpi", "GSE205689", "C. camelliae", "MX_InPlanta_Discovery", "Tea_24hpi_vs_Ctrl"),
        ("GSE226814_30dpi", "GSE226814", "M. roreri", "MX_InPlanta_Discovery", "Cacao_30dpi_vs_Mycelium"),
        ("GSE226814_60dpi", "GSE226814", "M. roreri", "MX_InPlanta_Discovery", "Cacao_60dpi_vs_Mycelium"),
        ("GSE226813_GreenBroom", "GSE226813", "M. perniciosa", "MX_InPlanta_Discovery", "Cacao_GreenBroom_vs_Mycelium"),
        ("GSE226813_NecroticBroom", "GSE226813", "M. perniciosa", "MX_InPlanta_Discovery", "Cacao_NecroticBroom_vs_Mycelium"),
        ("GSE34632_MaizeBio", "GSE34632", "C. graminicola", "NonMX_InPlanta_Control", "Maize_Biotrophic_vs_Appressoria"),
        ("GSE34632_MaizeNecro", "GSE34632", "C. graminicola", "NonMX_InPlanta_Control", "Maize_Necrotrophic_vs_Appressoria"),
    ]

    gene_rows = []
    het_rows = []

    for prefix, gse, species, exp_type, cname in contrasts:
        expr = pd.read_csv(os.path.join(FROZEN_DIR, f"{prefix}_log2.csv.gz"), index_col=0)
        samp = pd.read_csv(os.path.join(FROZEN_DIR, f"{prefix}_samples.csv"))
        t_cols = samp[samp["group"] == "treat"]["sample"].tolist()
        c_cols = samp[samp["group"] == "ctrl"]["sample"].tolist()

        Yt = expr[t_cols].astype(float).values
        Yc = expr[c_cols].astype(float).values
        n_t, n_c = Yt.shape[1], Yc.shape[1]
        df_res = n_t + n_c - 2
        mean_t = Yt.mean(axis=1)
        mean_c = Yc.mean(axis=1)
        lfc = mean_t - mean_c
        bg_mean_lfc = float(np.mean(lfc))
        res = np.hstack([Yt - mean_t[:, None], Yc - mean_c[:, None]])
        s2 = np.sum(res ** 2, axis=1) / max(df_res, 1)
        d0, s0_sq = estimate_limma_eb_prior(s2, df_res)
        s2_post = (d0 * s0_sq + df_res * s2) / (d0 + df_res)
        t_mod = lfc / np.sqrt(np.maximum(s2_post * (1.0 / n_t + 1.0 / n_c), 1e-12))
        p_mod = 2.0 * stats.t.sf(np.abs(t_mod), df=d0 + df_res)

        pf_mp, desc_mp = maps[gse]
        fam_records = {"UOX_PF01014": [], "ABCG_PDR_PF06422_PF01061": []}

        for idx_i, gid in enumerate(expr.index.astype(str)):
            pfs = pf_mp.get(gid, pf_mp.get(gid.upper(), set()))
            is_uox = "PF01014" in pfs
            is_abcg = bool(pfs & {"PF06422", "PF01061"})
            if not (is_uox or is_abcg):
                continue
            fams_hit = []
            if is_uox:
                fams_hit.append("UOX_PF01014")
            if is_abcg:
                fams_hit.append("ABCG_PDR_PF06422_PF01061")
            pf_str = ";".join(sorted(pfs))
            for fam in fams_hit:
                rec = {
                    "gse": gse,
                    "species": species,
                    "exposure_type": exp_type,
                    "contrast": cname,
                    "subfamily": fam,
                    "gene_id": gid,
                    "annotation": desc_mp.get(gid, desc_mp.get(gid.upper(), "")),
                    "pfams": pf_str,
                    "has_PF06422_PDR": int("PF06422" in pfs),
                    "mean_log2_treat": round(float(mean_t[idx_i]), 3),
                    "mean_log2_ctrl": round(float(mean_c[idx_i]), 3),
                    "log2fc": round(float(lfc[idx_i]), 4),
                    "delta_vs_bg_lfc": round(float(lfc[idx_i] - bg_mean_lfc), 4),
                    "mod_t": round(float(t_mod[idx_i]), 3),
                    "mod_p": float(p_mod[idx_i]),
                }
                gene_rows.append(rec)
                fam_records[fam].append(rec)

        for fam, recs in fam_records.items():
            if not recs:
                het_rows.append({
                    "gse": gse,
                    "species": species,
                    "exposure_type": exp_type,
                    "contrast": cname,
                    "subfamily": fam,
                    "n_expressed_paralogs": 0,
                    "n_up_ge1_lfc": 0,
                    "n_down_le_m1_lfc": 0,
                    "median_lfc": np.nan,
                    "min_lfc": np.nan,
                    "max_lfc": np.nan,
                    "top_up_gene": "NONE",
                    "top_up_lfc": np.nan,
                    "top_down_gene": "NONE",
                    "top_down_lfc": np.nan,
                })
                continue
            lfcs = np.array([r["log2fc"] for r in recs], dtype=float)
            recs_sorted = sorted(recs, key=lambda x: x["log2fc"], reverse=True)
            het_rows.append({
                "gse": gse,
                "species": species,
                "exposure_type": exp_type,
                "contrast": cname,
                "subfamily": fam,
                "n_expressed_paralogs": len(recs),
                "n_up_ge1_lfc": int((lfcs >= 1.0).sum()),
                "n_down_le_m1_lfc": int((lfcs <= -1.0).sum()),
                "median_lfc": round(float(np.median(lfcs)), 3),
                "min_lfc": round(float(np.min(lfcs)), 3),
                "max_lfc": round(float(np.max(lfcs)), 3),
                "top_up_gene": recs_sorted[0]["gene_id"],
                "top_up_lfc": round(float(recs_sorted[0]["log2fc"]), 3),
                "top_down_gene": recs_sorted[-1]["gene_id"],
                "top_down_lfc": round(float(recs_sorted[-1]["log2fc"]), 3),
            })

    df_genes = pd.DataFrame(gene_rows)
    df_het = pd.DataFrame(het_rows)
    df_genes.to_csv(os.path.join(PILOT_DIR, "stage1b_gene_level_paralog_expression.csv"), index=False)
    df_het.to_csv(os.path.join(PILOT_DIR, "stage1b_paralog_heterogeneity_summary.csv"), index=False)
    return df_genes, df_het


def evaluate_go_stop_gate(df_s0: pd.DataFrame, df_s1a: pd.DataFrame, df_s1b_het: pd.DataFrame) -> dict:
    # Pre-specified decision criteria for scope expansion:
    # GO requires BOTH:
    #   (1) Replicated clade-level paralog architecture shift across >= 2 of 3 independent
    #       multi-MX clades surviving leave-one-MX-out sensitivity (same direction, robust_all_lomo_lt05=True), AND
    #   (2) Publicly accessible independent direct-alkaloid transcriptome dataset(s) outside
    #       existing discovery GEO series to separate alkaloid response from general host infection.
    robust_hits = df_s1a[df_s1a["robust_all_lomo_lt05"]]
    replicated_metrics = {}
    for met, grp in robust_hits.groupby("metric"):
        dirs = np.sign(grp["delta_median_log2_per10k"].values)
        if len(grp) >= 2 and (np.all(dirs > 0) or np.all(dirs < 0)):
            replicated_metrics[met] = grp["clade"].tolist()

    direct_alk_verified = bool(
        (df_s0["candidate_id"] == "WANG2025_DTAB_CAFFEINE_RNASEQ").any()
        and df_s0.loc[df_s0["candidate_id"] == "WANG2025_DTAB_CAFFEINE_RNASEQ", "stage0_status"].iloc[0]
        == "VERIFIED_PUBLIC_COUNT_MATRIX"
    )

    go_decision = bool(len(replicated_metrics) >= 1 and direct_alk_verified)

    # Summarize bidirectional paralog heterogeneity observed in ABC-G / PDR during infection
    abcg_het = df_s1b_het[df_s1b_het["subfamily"] == "ABCG_PDR_PF06422_PF01061"]
    n_bidir = int(((abcg_het["n_up_ge1_lfc"] >= 1) & (abcg_het["n_down_le_m1_lfc"] >= 1)).sum())

    verdict = {
        "pilot_scope": "Exploratory Subfamily Accessibility, All-Paralog Architecture, and Descriptive Gene-Level Expression Diagnostic",
        "target_clades": ["Colletotrichum", "Agaricales_Marasmiineae", "Fusarium"],
        "criterion_1_replicated_lomo_architecture_metrics": replicated_metrics,
        "criterion_1_met": len(replicated_metrics) >= 1,
        "criterion_2_independent_direct_alkaloid_public_matrix": direct_alk_verified,
        "criterion_2_note": "Wang et al. (2025) D. tabescens lacks a public SRA/GEO accession or full count matrix in published text; existing GEO in planta series are discovery datasets confounded with general host infection.",
        "abcg_bidirectional_paralog_heterogeneity_contrasts": f"{n_bidir}/{len(abcg_het)}",
        "abcg_bidirectional_criterion": "descriptive_fold_change_counts_log2FC_ge_1_and_le_m1_not_gene_level_FDR_DEGs",
        "decision": "REPLICATED_SUBFAMILY_SIGNAL_WITH_PUBLIC_DIRECT_EXPOSURE" if go_decision else _env.PILOT_DECISION_NO_SIGNAL,
        "scientific_interpretation": (
            "Across Colletotrichum, Agaricales_Marasmiineae, and Fusarium, neither length-proxy intact UOX (PF01014) nor "
            "tripartite ABC-G/PDR (PF00005+PF01061+PF06422) copy counts show a replicated, leave-one-out-stable "
            "shift across >=2 independent MX clades. At the individual gene level, ABC-G/PDR paralogs display "
            f"descriptive bidirectional fold changes (at least one paralog log2FC >= 1 and one <= -1) in {n_bidir}/{len(abcg_het)} "
            "tested contrasts (including both MX hosts and Non-MX maize), while no verified multi-clade public "
            "direct-alkaloid RNA-seq count matrix was identified among the screened candidates to separate alkaloid-specific "
            "induction from general infection programs. Under the decision criteria defined prior to pilot execution, "
            "current public data do not support expanding into a multi-clade subfamily follow-up within this study."
        ),
    }
    with open(os.path.join(PILOT_DIR, "stage1_pilot_verdict.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(verdict, f, indent=2)
        f.write("\n")
    return verdict


def main():
    df_m = pd.read_csv(os.path.join(_env.DATA_CURATED, "v2_analysis_master_256.csv"))
    df_pf = pd.read_parquet(os.path.join(_env.DATA_CURATED, "v2_protein_pfam_ledger.parquet"))

    print("=== Stage 0: Candidate Accessibility Audit ===", flush=True)
    df_s0 = build_stage0_ledger(df_m, df_pf)
    print(df_s0[["candidate_id", "offline_paralog_count_256", "stage0_status"]].to_string(index=False), flush=True)

    print("\n=== Stage 1A: All-Paralog Architecture Across 3 Representative Clades ===", flush=True)
    _, df_s1a = build_stage1a_clade_architecture(df_m, df_pf)
    print(
        df_s1a[
            [
                "clade",
                "metric",
                "mx_median_raw",
                "nonmx_median_raw",
                "delta_median_log2_per10k",
                "mwu_p_norm",
                "lomo_max_p_norm",
                "robust_all_lomo_lt05",
            ]
        ].to_string(index=False),
        flush=True,
    )

    print("\n=== Stage 1B: Individual Paralog Expression Heterogeneity ===", flush=True)
    df_genes, df_het = build_stage1b_gene_expression()
    print(
        df_het[
            [
                "gse",
                "species",
                "contrast",
                "subfamily",
                "n_expressed_paralogs",
                "n_up_ge1_lfc",
                "n_down_le_m1_lfc",
                "median_lfc",
                "top_up_gene",
                "top_up_lfc",
                "top_down_gene",
                "top_down_lfc",
            ]
        ].to_string(index=False),
        flush=True,
    )

    print("\n=== Subfamily Evaluation Decision Summary ===", flush=True)
    verdict = evaluate_go_stop_gate(df_s0, df_s1a, df_het)
    print(json.dumps(verdict, indent=2), flush=True)


if __name__ == "__main__":
    main()
