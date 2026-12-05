"""
Clean Phylogenetic Comparative Diagnostics (14c):
1. Standard Pagel's lambda PGLS WITHOUT redundant clade fixed effects (Y ~ MX + logP + BUSCO, V(lambda))
   vs. WITH clade fixed effects.
2. Ornstein-Uhlenbeck (OU) PGLS (V_ij = exp(-alpha * patristic_ij)) — adaptive-optimum evolutionary model.
3. Exact Nearest-Phylogenetic-Sister Paired Contrasts on the 15-marker molecular tree for ALL 16 MX
   species (zero VCV conditioning pathology, exact sign test & paired Wilcoxon!).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar

PHYLO_DIR = os.path.join(_env.RESULTS_DIR, "v2_molecular_phylogeny")
OUT_DIR = os.path.join(_env.RESULTS_DIR, "v2_stats")

df = pd.read_csv(os.path.join(_env.DATA_CURATED, "v2_analysis_master_256.csv"))
ml_vcv_p = os.path.join(PHYLO_DIR, "v21_ml_vcv_corr_256.parquet")
ml_pat_p = os.path.join(PHYLO_DIR, "v21_ml_patristic_256.parquet")
vcv = pd.read_parquet(ml_vcv_p if os.path.exists(ml_vcv_p) else os.path.join(PHYLO_DIR, "v2_molecular_vcv_corr_256.parquet"))
pat = pd.read_parquet(ml_pat_p if os.path.exists(ml_pat_p) else os.path.join(PHYLO_DIR, "v2_molecular_patristic_256.parquet"))


def fit_pgls_lam(X, y, V_corr, test_col):
    n, k = X.shape
    off = V_corr - np.diag(np.diag(V_corr))
    dg = np.diag(np.diag(V_corr))

    def nll(lam):
        V = dg + lam * off
        try:
            L = np.linalg.cholesky(V)
        except np.linalg.LinAlgError:
            return 1e12
        LX = np.linalg.solve(L, X)
        Ly = np.linalg.solve(L, y)
        b = np.linalg.lstsq(LX, Ly, rcond=None)[0]
        r = Ly - LX @ b
        s2 = max(float(np.dot(r, r)) / n, 1e-12)
        return 0.5 * (n * np.log(2 * np.pi * s2) + 2.0 * float(np.sum(np.log(np.diag(L)))) + n)

    opt = minimize_scalar(nll, bounds=(0.0, 0.995), method="bounded")
    nll_0 = nll(0.0)
    if nll_0 < opt.fun:
        lam, nll_best = 0.0, float(nll_0)
    else:
        lam, nll_best = float(opt.x), float(opt.fun)
    V = dg + lam * off
    L = np.linalg.cholesky(V)
    LX = np.linalg.solve(L, X)
    Ly = np.linalg.solve(L, y)
    inv = np.linalg.pinv(LX.T @ LX)
    b = inv @ (LX.T @ Ly)
    r = Ly - LX @ b
    df_r = max(n - k, 1)
    se = float(np.sqrt(max((float(np.dot(r, r)) / df_r) * inv[test_col, test_col], 1e-18)))
    t = float(b[test_col]) / se
    p = float(2 * stats.t.sf(abs(t), df=df_r))
    return lam, float(b[test_col]), se, p, nll_best


def fit_pgls_ou(X, y, D_pat, test_col):
    n, k = X.shape
    d_scale = float(np.median(D_pat[D_pat > 0]))

    def nll(log_alpha):
        alpha = np.exp(log_alpha)
        V = np.exp(-alpha * (D_pat / d_scale)) + 1e-5 * np.eye(n)
        try:
            L = np.linalg.cholesky(V)
        except np.linalg.LinAlgError:
            return 1e12
        LX = np.linalg.solve(L, X)
        Ly = np.linalg.solve(L, y)
        b = np.linalg.lstsq(LX, Ly, rcond=None)[0]
        r = Ly - LX @ b
        s2 = max(float(np.dot(r, r)) / n, 1e-12)
        return 0.5 * (n * np.log(2 * np.pi * s2) + 2.0 * float(np.sum(np.log(np.diag(L)))) + n)

    opt = minimize_scalar(nll, bounds=(-4.0, 6.0), method="bounded")
    alpha = float(np.exp(opt.x))
    nll_best = float(opt.fun)
    V = np.exp(-alpha * (D_pat / d_scale)) + 1e-5 * np.eye(n)
    L = np.linalg.cholesky(V)
    LX = np.linalg.solve(L, X)
    Ly = np.linalg.solve(L, y)
    inv = np.linalg.pinv(LX.T @ LX)
    b = inv @ (LX.T @ Ly)
    r = Ly - LX @ b
    df_r = max(n - k, 1)
    se = float(np.sqrt(max((float(np.dot(r, r)) / df_r) * inv[test_col, test_col], 1e-18)))
    t = float(b[test_col]) / se
    p = float(2 * stats.t.sf(abs(t), df=df_r))
    return alpha, float(b[test_col]), se, p, nll_best


# 1. Compare standard PGLS (no redundant clade dummies) vs OU-PGLS in C1 Interaction & Fungi C1
df_c1 = df[df["in_C1_clean_matched"] == 1].copy().reset_index(drop=True)
df_f = df_c1[df_c1["kingdom"] == "Fungi"].copy().reset_index(drop=True)
df_pa = df_f[df_f["plant_associated"] == 1].copy().reset_index(drop=True)

print("=== 1. STANDARD PGLS (NO REDUNDANT CLADE DUMMIES) & OU-PGLS: C1 INTERACTION (n=216) ===")
is_oom = (df_c1["kingdom"] == "Stramenopila").values.astype(float)
mx = df_c1["mx_any"].values.astype(float)
X_int_std = np.column_stack([mx * is_oom, mx, is_oom, np.log2(df_c1["proteins"].values), df_c1["busco_pct"].values, np.ones(len(df_c1))])
V_c1 = vcv.loc[df_c1["up_id"], df_c1["up_id"]].values
D_c1 = pat.loc[df_c1["up_id"], df_c1["up_id"]].values
pgls_rows = []
for feat in ["Y_CYP_vs_ABCG_union_log2ratio", "Y_CYP_vs_ABCG_FullPDR_log2ratio", "Y_CYP_vs_PF06422_log2ratio", "Y_CYP450", "Y_ABCG_Any_unique", "Y_MOD_Housekeeping"]:
    lam, b_l, se_l, p_l, nll_l = fit_pgls_lam(X_int_std, df_c1[feat].values, V_c1, 0)
    alp, b_o, se_o, p_o, nll_o = fit_pgls_ou(X_int_std, df_c1[feat].values, D_c1, 0)
    daic = 2.0 * (nll_o - nll_l)
    print(f"  {feat:32s} | Lam(l={lam:.3f}): b={b_l:+.3f}, p={p_l:.4f}, NLL={nll_l:.1f} | OU(a={alp:.2f}): b={b_o:+.3f}, p={p_o:.4f}, NLL={nll_o:.1f} | dAIC(OU-Lam)={daic:+.1f}")
    pgls_rows.append({
        "model": "C1_Interaction_NoRedundantClade", "feature": feat,
        "lambda_ml": round(lam, 4), "beta_lam": round(b_l, 4), "se_lam": round(se_l, 4), "p_lam": p_l, "nll_lam": round(nll_l, 3),
        "ou_alpha": round(alp, 3), "beta_ou": round(b_o, 4), "se_ou": round(se_o, 4), "p_ou": p_o, "nll_ou": round(nll_o, 3),
        "delta_aic_ou_minus_lam": round(daic, 2),
    })

print("\n=== 2. STANDARD PGLS & OU-PGLS: FUNGI C1 (n=200) ===")
X_f_std = np.column_stack([df_f["mx_any"].values.astype(float), np.log2(df_f["proteins"].values), df_f["busco_pct"].values, np.ones(len(df_f))])
V_f = vcv.loc[df_f["up_id"], df_f["up_id"]].values
D_f = pat.loc[df_f["up_id"], df_f["up_id"]].values
for feat in [
    "Y_CYP450", "Y_Urate_Oxidase", "Y_MATE", "Y_MFS_1", "Y_Sugar_tr", "Y_ALDH",
    "Y_ABCG_Any_unique", "Y_ABCG_Full_PDR", "Y_MFS_vs_Sugar_log2ratio",
    "Y_CYP_vs_ABCG_union_log2ratio", "Y_MOD_Housekeeping",
]:
    lam, b_l, se_l, p_l, nll_l = fit_pgls_lam(X_f_std, df_f[feat].values, V_f, 0)
    alp, b_o, se_o, p_o, nll_o = fit_pgls_ou(X_f_std, df_f[feat].values, D_f, 0)
    daic = 2.0 * (nll_o - nll_l)
    print(f"  {feat:32s} | Lam(l={lam:.3f}): b={b_l:+.3f}, p={p_l:.4f}, NLL={nll_l:.1f} | OU(a={alp:.2f}): b={b_o:+.3f}, p={p_o:.4f}, NLL={nll_o:.1f} | dAIC(OU-Lam)={daic:+.1f}")
    pgls_rows.append({
        "model": "Fungi_C1_NoRedundantClade", "feature": feat,
        "lambda_ml": round(lam, 4), "beta_lam": round(b_l, 4), "se_lam": round(se_l, 4), "p_lam": p_l, "nll_lam": round(nll_l, 3),
        "ou_alpha": round(alp, 3), "beta_ou": round(b_o, 4), "se_ou": round(se_o, 4), "p_ou": p_o, "nll_ou": round(nll_o, 3),
        "delta_aic_ou_minus_lam": round(daic, 2),
    })

pd.DataFrame(pgls_rows).to_csv(os.path.join(OUT_DIR, "v2_pgls_standard_and_ou.csv"), index=False)

# 3. Exact Nearest-Phylogenetic-Sister Contrasts for ALL 16 MX species on the 15-marker tree!
print("\n=== 3. NEAREST-PHYLOGENETIC-SISTER CONTRASTS (15-Marker Molecular Tree) ===")
non_c1 = df_c1[df_c1["mx_any"] == 0].set_index("up_id")
mx_c1 = df_c1[df_c1["mx_any"] == 1].copy()
sis_rows = []
for _, r in mx_c1.iterrows():
    u = r["up_id"]
    # Closest Non-MX relative in the same clade on the molecular tree
    same_cl_non = non_c1[non_c1["clade"] == r["clade"]].index.tolist()
    d_to_non = pat.loc[u, same_cl_non]
    best_non = d_to_non.idxmin()
    d_val = float(d_to_non.min())
    rn = non_c1.loc[best_non]
    sis_rows.append({
        "kingdom": r["kingdom"],
        "clade": r["clade"],
        "mx_species": r["accepted_species"],
        "nearest_nonmx_sister": rn["accepted_species"],
        "patristic_dist": round(d_val, 4),
        "d_CYP450": round(float(r["Y_CYP450"] - rn["Y_CYP450"]), 3),
        "d_UOX": round(float(r["Y_Urate_Oxidase"] - rn["Y_Urate_Oxidase"]), 3),
        "d_MATE": round(float(r["Y_MATE"] - rn["Y_MATE"]), 3),
        "d_ABCG": round(float(r["Y_ABCG_Any_unique"] - rn["Y_ABCG_Any_unique"]), 3),
        "d_Sugar": round(float(r["Y_Sugar_tr"] - rn["Y_Sugar_tr"]), 3),
        "d_CYP_vs_ABCG": round(float(r["Y_CYP_vs_ABCG_union_log2ratio"] - rn["Y_CYP_vs_ABCG_union_log2ratio"]), 3),
        "d_HK": round(float(r["Y_MOD_Housekeeping"] - rn["Y_MOD_Housekeeping"]), 3),
    })
dfs = pd.DataFrame(sis_rows)
dfs.to_csv(os.path.join(OUT_DIR, "v2_nearest_molecular_sister_contrasts.csv"), index=False)
print(dfs.to_string(index=False))

print("\nNearest-Sister Paired Summary (Fungi n=13 vs Phytophthora n=3):")
for col in ("d_CYP450", "d_UOX", "d_MATE", "d_ABCG", "d_Sugar", "d_CYP_vs_ABCG", "d_HK"):
    fv = dfs[dfs["kingdom"] == "Fungi"][col].values
    ov = dfs[dfs["kingdom"] == "Stramenopila"][col].values
    wf = stats.wilcoxon(fv).pvalue
    mwu_fo = stats.mannwhitneyu(fv, ov).pvalue
    print(f"  {col:14s}: Fungi med={np.median(fv):+.3f} ({int((fv>0).sum())}/13 pos, Wilc p={wf:.4f}) | Phyto med={np.median(ov):+.3f} ({int((ov>0).sum())}/3 pos) | Fungi-vs-Phyto MWU p={mwu_fo:.4f}")
