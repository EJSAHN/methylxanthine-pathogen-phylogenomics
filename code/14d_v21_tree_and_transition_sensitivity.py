"""
Stage 4d: Multi-tree PGLS sensitivity, transition LOTO, cross-clade ranking, and conditional power grid.
  1. Multi-Tree & Multi-Covariance PGLS Sensitivity across 7 phylogenetic specifications:
       - 5 ML-tree-based Pagel's lambda covariance specifications:
         (a) ML correlation kernel (lambda_max = 0.995)
         (b) ML correlation kernel (lambda_max = 0.9999)
         (c) ML raw Brownian branch-length VCV (V_ij)
         (d) ML penalized-likelihood ultrametric chronogram (ape::chronos)
         (e) Multi-copy/fusion-masked partitioned ML (correlation kernel)
       - 1 ML Ornstein-Uhlenbeck (OU) patristic covariance model
       - 1 v2 Neighbor-Joining (NJ) Pagel's lambda comparator
  2. 50-Tree Nonparametric Resampled Tree-Sensitivity Range (BioNJ topologies from
     partition-stratified site resampling with fixed-topology IQ-TREE LG ML branch lengths;
     explicitly distinguished from full partitioned ML bootstrap / UFBoot2 and from full beta CIs).
  3. Independent Putative Host-Transition Unit & Leave-One-Transition-Out (LOTO) Sensitivity
     (11 putative transition clusters: 9 fungal, 2 oomycete).
  4. Exploratory Held-Out-Clade Cross-Clade Ranking Validation (macro + pooled ROC-AUC,
     precision-recall average precision, class-balanced vs. prior-corrected Brier diagnostics).
  5. Design-Calibrated ML Pagel's lambda PGLS Power & Minimum-Detectable-Effect (MDE) Simulation
     on the exact 200-species (13 MX) fungal ML covariance, re-estimating ML lambda inside every
     Monte Carlo replicate.
"""
import os
import sys
import json
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar, minimize
from Bio import Phylo

warnings.filterwarnings("ignore", category=RuntimeWarning)

PHYLO_DIR = os.path.join(_env.RESULTS_DIR, "v2_molecular_phylogeny")
OUT_DIR = os.path.join(_env.RESULTS_DIR, "v2_stats")
MASTER_256 = os.path.join(_env.DATA_CURATED, "v2_analysis_master_256.csv")


def compute_vcv_corr_from_tree(tree, up_ids: list) -> np.ndarray:
    n = len(up_ids)
    depths = tree.depths()
    terms = {t.name: t for t in tree.get_terminals()}
    root = tree.root
    paths = {u: [root] + tree.get_path(terms[u]) for u in up_ids}
    vraw = np.zeros((n, n), dtype=np.float64)
    for i, ui in enumerate(up_ids):
        pi = paths[ui]
        vraw[i, i] = depths[terms[ui]]
        for j in range(i + 1, n):
            pj = paths[up_ids[j]]
            mrca = root
            for a, b in zip(pi, pj):
                if a is b:
                    mrca = a
                else:
                    break
            vraw[i, j] = vraw[j, i] = depths[mrca]
    d = np.sqrt(np.maximum(np.diag(vraw), 1e-12))
    vc = vraw / np.outer(d, d)
    np.fill_diagonal(vc, 1.0)
    ev = np.linalg.eigvalsh(vc)
    if ev.min() <= 1e-6:
        vc = vc + (1e-4 - min(0.0, float(ev.min()))) * np.eye(n)
        d2 = np.sqrt(np.diag(vc))
        vc = vc / np.outer(d2, d2)
    return vc


def fit_pgls_lam(X: np.ndarray, y: np.ndarray, V: np.ndarray, test_col: int, lam_max: float = 0.995) -> dict:
    n, k = X.shape
    dg = np.diag(np.diag(V))
    off = V - dg

    def nll(lam):
        M = dg + lam * off
        try:
            L = np.linalg.cholesky(M)
        except np.linalg.LinAlgError:
            return 1e12
        LX = np.linalg.solve(L, X)
        Ly = np.linalg.solve(L, y)
        b = np.linalg.lstsq(LX, Ly, rcond=None)[0]
        r = Ly - LX @ b
        s2 = max(float(np.dot(r, r)) / n, 1e-12)
        return 0.5 * (n * np.log(2 * np.pi * s2) + 2.0 * float(np.sum(np.log(np.diag(L)))) + n)

    opt = minimize_scalar(nll, bounds=(0.0, lam_max), method="bounded")
    nll0 = nll(0.0)
    lam, nll_b = (0.0, float(nll0)) if nll0 < opt.fun else (float(opt.x), float(opt.fun))
    M = dg + lam * off
    L = np.linalg.cholesky(M)
    LX = np.linalg.solve(L, X)
    Ly = np.linalg.solve(L, y)
    inv = np.linalg.pinv(LX.T @ LX)
    b = inv @ (LX.T @ Ly)
    r = Ly - LX @ b
    df_r = max(n - k, 1)
    se = float(np.sqrt(max((float(np.dot(r, r)) / df_r) * inv[test_col, test_col], 1e-18)))
    t = float(b[test_col]) / se
    p = float(2.0 * stats.t.sf(abs(t), df=df_r))
    return {"param": round(lam, 5), "beta": float(b[test_col]), "se": se, "p": p, "nll": round(nll_b, 3)}


def fit_pgls_ou(X: np.ndarray, y: np.ndarray, D_pat: np.ndarray, test_col: int) -> dict:
    n, k = X.shape
    d_scale = float(np.median(D_pat[D_pat > 0]))

    def nll(log_a):
        a = np.exp(log_a)
        M = np.exp(-a * (D_pat / d_scale)) + 1e-5 * np.eye(n)
        try:
            L = np.linalg.cholesky(M)
        except np.linalg.LinAlgError:
            return 1e12
        LX = np.linalg.solve(L, X)
        Ly = np.linalg.solve(L, y)
        b = np.linalg.lstsq(LX, Ly, rcond=None)[0]
        r = Ly - LX @ b
        s2 = max(float(np.dot(r, r)) / n, 1e-12)
        return 0.5 * (n * np.log(2 * np.pi * s2) + 2.0 * float(np.sum(np.log(np.diag(L)))) + n)

    opt = minimize_scalar(nll, bounds=(-6.0, 5.0), method="bounded")
    a = float(np.exp(opt.x))
    M = np.exp(-a * (D_pat / d_scale)) + 1e-5 * np.eye(n)
    L = np.linalg.cholesky(M)
    LX = np.linalg.solve(L, X)
    Ly = np.linalg.solve(L, y)
    inv = np.linalg.pinv(LX.T @ LX)
    b = inv @ (LX.T @ Ly)
    r = Ly - LX @ b
    df_r = max(n - k, 1)
    se = float(np.sqrt(max((float(np.dot(r, r)) / df_r) * inv[test_col, test_col], 1e-18)))
    t = float(b[test_col]) / se
    p = float(2.0 * stats.t.sf(abs(t), df=df_r))
    return {"param": round(a, 4), "beta": float(b[test_col]), "se": se, "p": p, "nll": round(float(opt.fun), 3)}


def build_X_fungi(dsub: pd.DataFrame) -> np.ndarray:
    return np.column_stack([
        np.ones(len(dsub)),
        dsub["mx_any"].values.astype(float),
        np.log2(dsub["proteins"].values.astype(float)),
        dsub["busco_pct"].values.astype(float),
    ])


def build_X_inter(dsub: pd.DataFrame) -> np.ndarray:
    mx = dsub["mx_any"].values.astype(float)
    oom = (dsub["kingdom"] == "Stramenopila").values.astype(float)
    return np.column_stack([
        np.ones(len(dsub)),
        mx * oom,
        mx,
        oom,
        np.log2(dsub["proteins"].values.astype(float)),
        dsub["busco_pct"].values.astype(float),
    ])


def assign_transition_cluster(r) -> str:
    """Group the 16 MX species into 11 putative independent host-transition units on the ML tree."""
    if r["mx_any"] == 0:
        return "NonMX"
    sp = r["accepted_species"]
    if sp in ("Colletotrichum kahawae", "Colletotrichum fructicola", "Colletotrichum siamense"):
        return "T01_Colletotrichum_gloeosporioides_complex"
    if sp == "Colletotrichum costaricense":
        return "T02_Colletotrichum_acutatum_complex"
    if sp == "Fusarium xylarioides":
        return "T03_Fusarium_FFSC"
    if sp == "Fusarium coffeatum":
        return "T04_Fusarium_FIESC"
    if sp == "Pestalotiopsis fici":
        return "T05_Amphisphaeriales"
    if sp == "Lasiodiplodia theobromae":
        return "T06_Botryosphaeriales"
    if sp in ("Moniliophthora roreri", "Marasmius crinis-equi", "Marasmius tenuissimus"):
        return "T07_Marasmiineae_cacao_subclade"
    if sp == "Mycena citricolor":
        return "T08_Mycenaceae"
    if sp == "Ceratobasidium theobromae":
        return "T09_Cantharellales"
    if sp in ("Phytophthora megakarya", "Phytophthora palmivora"):
        return "T10_Phytophthora_Clade4"
    if sp == "Phytophthora citrophthora":
        return "T11_Phytophthora_Clade2"
    return f"T_other_{sp}"


def roc_auc_exact(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    cmp = (pos[:, None] > neg[None, :]).astype(float) + 0.5 * (pos[:, None] == neg[None, :]).astype(float)
    return float(cmp.mean())


def average_precision_exact(y_true: np.ndarray, scores: np.ndarray) -> float:
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0:
        return np.nan
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted == 1)
    prec = tp / np.arange(1, len(y_sorted) + 1)
    return float(np.sum(prec[y_sorted == 1]) / n_pos)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1.0 + (z * z) / n
    cen = (p + (z * z) / (2.0 * n)) / den
    rad = (z * np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / den
    return (max(0.0, cen - rad), min(1.0, cen + rad))


def fit_pgls_lam_eig(X_rot: np.ndarray, y_rot: np.ndarray, eigvals: np.ndarray, test_col: int, lam_max: float = 0.995) -> dict:
    """
    Exact spectral-accelerated ML Pagel's lambda PGLS for unit-diagonal correlation kernel V = Q diag(d) Q^T.
    M(lam) = (1 - lam) I + lam V = Q diag((1 - lam) + lam * d) Q^T. Exact to ~1e-15 vs Cholesky!
    """
    n, k = X_rot.shape
    df_r = max(n - k, 1)

    def nll(lam):
        w = (1.0 - lam) + lam * eigvals
        if np.any(w <= 1e-12):
            return 1e12
        inv_w = 1.0 / w
        Xw = X_rot * inv_w[:, None]
        XtWX = X_rot.T @ Xw
        XtWy = Xw.T @ y_rot
        try:
            b = np.linalg.solve(XtWX, XtWy)
        except np.linalg.LinAlgError:
            b = np.linalg.pinv(XtWX) @ XtWy
        r = y_rot - X_rot @ b
        s2 = max(float(np.sum((r * r) * inv_w)) / n, 1e-12)
        return 0.5 * (n * np.log(2.0 * np.pi * s2) + float(np.sum(np.log(w))) + n)

    opt = minimize_scalar(nll, bounds=(0.0, lam_max), method="bounded")
    nll0 = nll(0.0)
    lam = 0.0 if nll0 < opt.fun else float(opt.x)
    w = (1.0 - lam) + lam * eigvals
    inv_w = 1.0 / w
    Xw = X_rot * inv_w[:, None]
    inv = np.linalg.pinv(X_rot.T @ Xw)
    b = inv @ (Xw.T @ y_rot)
    r = y_rot - X_rot @ b
    s2_unb = float(np.sum((r * r) * inv_w)) / df_r
    se = float(np.sqrt(max(s2_unb * inv[test_col, test_col], 1e-18)))
    t_val = float(b[test_col]) / se
    p_val = float(2.0 * stats.t.sf(abs(t_val), df=df_r))
    t_crit = float(stats.t.ppf(0.975, df=df_r))
    return {
        "lam": lam, "beta": float(b[test_col]), "se": se, "p": p_val,
        "ci_lo": float(b[test_col]) - t_crit * se, "ci_hi": float(b[test_col]) + t_crit * se,
        "sigma2_ml": float(np.sum((r * r) * inv_w)) / n,
    }


def fit_l2_logistic(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, l2: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """
    Class-balanced L2-regularized logistic regression (zero sklearn dependency).
    Returns:
      - p_bal: class-balanced sigmoid ranking score (NOT calibrated natural-prevalence probability)
      - p_prior: training-fold-only prior-odds-adjusted probability (diagnostic only)
    """
    mu = X_tr.mean(axis=0)
    sd = np.where(X_tr.std(axis=0) > 1e-8, X_tr.std(axis=0), 1.0)
    Z_tr = np.column_stack([np.ones(len(X_tr)), (X_tr - mu) / sd])
    Z_te = np.column_stack([np.ones(len(X_te)), (X_te - mu) / sd])

    def loss_grad(w):
        z = np.clip(Z_tr @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        n1 = max(float(y_tr.sum()), 1.0)
        n0 = max(float((1 - y_tr).sum()), 1.0)
        sw = np.where(y_tr == 1, 0.5 / n1, 0.5 / n0)
        loss = -float(np.sum(sw * (y_tr * np.log(np.clip(p, 1e-12, 1.0)) + (1 - y_tr) * np.log(np.clip(1 - p, 1e-12, 1.0)))))
        pen = 0.5 * l2 * float(np.dot(w[1:], w[1:])) / len(X_tr)
        grad = (Z_tr.T @ (sw * (p - y_tr)))
        grad[1:] += (l2 / len(X_tr)) * w[1:]
        return loss + pen, grad

    res = minimize(loss_grad, np.zeros(Z_tr.shape[1]), jac=True, method="BFGS")
    lin_te = np.clip(Z_te @ res.x, -30.0, 30.0)
    p_bal = 1.0 / (1.0 + np.exp(-lin_te))
    pi_tr = float(np.clip(np.mean(y_tr), 1e-6, 1.0 - 1e-6))
    prior_shift = float(np.log(pi_tr / (1.0 - pi_tr)))
    p_prior = 1.0 / (1.0 + np.exp(-np.clip(lin_te + prior_shift, -30.0, 30.0)))
    return p_bal, p_prior


def main():
    df = pd.read_csv(MASTER_256)
    df["transition_unit"] = df.apply(assign_transition_cluster, axis=1)

    # Load all phylogenetic covariance matrices
    vcv_ml_corr = pd.read_parquet(os.path.join(PHYLO_DIR, "v21_ml_vcv_corr_256.parquet"))
    vcv_ml_raw  = pd.read_parquet(os.path.join(PHYLO_DIR, "v21_ml_vcv_raw_256.parquet"))
    vcv_chr     = pd.read_parquet(os.path.join(PHYLO_DIR, "v21_ml_chronos_vcv_256.parquet"))
    vcv_mask    = pd.read_parquet(os.path.join(PHYLO_DIR, "v21_ml_masked_vcv_corr_256.parquet"))
    pat_ml      = pd.read_parquet(os.path.join(PHYLO_DIR, "v21_ml_patristic_256.parquet"))
    vcv_nj_corr = pd.read_parquet(os.path.join(PHYLO_DIR, "v2_molecular_vcv_corr_256.parquet"))

    df_c1 = df[df["in_C1_clean_matched"] == 1].copy().reset_index(drop=True)
    df_f  = df_c1[df_c1["kingdom"] == "Fungi"].copy().reset_index(drop=True)
    df_p  = df[(df["oomycota_subgroup"] == "Plant_Phytophthora") & (df["mx_status_v1"] != "Ctrl_Nicotine")].copy().reset_index(drop=True)

    # =========================================================================
    # 1. MULTI-TREE & MULTI-COVARIANCE PGLS SENSITIVITY MATRIX (7 SPECS!)
    # =========================================================================
    print("=== 1. MULTI-TREE & MULTI-COVARIANCE PGLS SENSITIVITY (7 PHYLOGENETIC SPECS) ===", flush=True)
    mt_rows = []
    specs_run = [
        ("Fungi_C1_n200", df_f, build_X_fungi(df_f), 1, [
            "Y_CYP450", "Y_Urate_Oxidase", "Y_MATE", "Y_MFS_1", "Y_Sugar_tr",
            "Y_ALDH", "Y_ABCG_Any_unique", "Y_ABCG_Full_PDR", "Y_MOD_Housekeeping",
        ]),
        ("C1_Interaction_n216", df_c1, build_X_inter(df_c1), 1, [
            "Y_CYP_vs_ABCG_union_log2ratio", "Y_CYP_vs_ABCG_FullPDR_log2ratio",
            "Y_CYP450", "Y_ABCG_Any_unique", "Y_MOD_Housekeeping",
        ]),
        ("Plant_Phytophthora_n16", df_p, build_X_fungi(df_p), 1, [
            "Y_CYP450", "Y_ABCG_Any_unique", "Y_ABCG_Full_PDR", "Y_CYP_vs_ABCG_union_log2ratio",
        ]),
    ]
    for grp_lbl, dsub, Xmat, tcol, feats in specs_run:
        ups = dsub["up_id"].tolist()
        mats = [
            ("ML_CorrKernel_lam995",      "lam", vcv_ml_corr.loc[ups, ups].values, 0.995),
            ("ML_CorrKernel_lam9999",     "lam", vcv_ml_corr.loc[ups, ups].values, 0.9999),
            ("ML_RawBrownianVCV_lam995",  "lam", vcv_ml_raw.loc[ups, ups].values,  0.995),
            ("ML_ChronosUltrametric_lam", "lam", vcv_chr.loc[ups, ups].values,     0.995),
            ("ML_StrictMasked_lam995",    "lam", vcv_mask.loc[ups, ups].values,    0.995),
            ("ML_OU_Patristic",           "ou",  pat_ml.loc[ups, ups].values,      0.995),
            ("v2_NJ_CorrKernel_lam995",   "lam", vcv_nj_corr.loc[ups, ups].values, 0.995),
        ]
        for feat in feats:
            y = dsub[feat].values.astype(float)
            for sname, kind, mat, lmax in mats:
                r = fit_pgls_lam(Xmat, y, mat, tcol, lam_max=lmax) if kind == "lam" else fit_pgls_ou(Xmat, y, mat, tcol)
                mt_rows.append({
                    "dataset": grp_lbl, "feature": feat, "phylo_spec": sname, "model_kind": kind,
                    "n": len(dsub), "param_est": r["param"],
                    "beta": round(r["beta"], 4), "se": round(r["se"], 4),
                    "p": r["p"], "nll": r["nll"],
                })
    df_mt = pd.DataFrame(mt_rows)
    df_mt.to_csv(os.path.join(OUT_DIR, "v21_multitree_pgls_sensitivity.csv"), index=False)
    for ds in ("Fungi_C1_n200", "Plant_Phytophthora_n16", "C1_Interaction_n216"):
        sub = df_mt[(df_mt["dataset"] == ds) & (df_mt["feature"].isin(["Y_CYP450", "Y_Urate_Oxidase", "Y_MATE", "Y_CYP_vs_ABCG_union_log2ratio"]))]
        print(f"\n--- {ds} ---")
        print(sub.pivot(index="feature", columns="phylo_spec", values="p").round(4).to_string())

    # =========================================================================
    # 2. 50-TREE NONPARAMETRIC ML-BRANCH BOOTSTRAP ENSEMBLE PGLS UNCERTAINTY
    # =========================================================================
    print("\n=== 2. 50-TREE NONPARAMETRIC ML-BRANCH BOOTSTRAP ENSEMBLE PGLS UNCERTAINTY ===", flush=True)
    boot_trees = list(Phylo.parse(os.path.join(PHYLO_DIR, "v21_ml_boot_50_trees_rooted.nwk"), "newick"))
    f_ups = df_f["up_id"].tolist()
    p_ups = df_p["up_id"].tolist()
    Xf = build_X_fungi(df_f)
    Xp = build_X_fungi(df_p)

    boot_targets = [
        ("Fungi_C1_n200", df_f, f_ups, Xf, "Y_CYP450"),
        ("Fungi_C1_n200", df_f, f_ups, Xf, "Y_Urate_Oxidase"),
        ("Fungi_C1_n200", df_f, f_ups, Xf, "Y_MATE"),
        ("Fungi_C1_n200", df_f, f_ups, Xf, "Y_Sugar_tr"),
        ("Plant_Phytophthora_n16", df_p, p_ups, Xp, "Y_CYP450"),
    ]
    boot_collect = {(ds, ft): {"betas": [], "ps": [], "lams": []} for ds, _, _, _, ft in boot_targets}
    for ti, bt in enumerate(boot_trees):
        vc_f = compute_vcv_corr_from_tree(bt, f_ups)
        vc_p = compute_vcv_corr_from_tree(bt, p_ups)
        for ds, dsub, _, Xmat, ft in boot_targets:
            vc = vc_f if ds == "Fungi_C1_n200" else vc_p
            r = fit_pgls_lam(Xmat, dsub[ft].values.astype(float), vc, 1, lam_max=0.995)
            boot_collect[(ds, ft)]["betas"].append(r["beta"])
            boot_collect[(ds, ft)]["ps"].append(r["p"])
            boot_collect[(ds, ft)]["lams"].append(r["param"])

    boot_rows = []
    for (ds, ft), vals in boot_collect.items():
        bs = np.array(vals["betas"])
        ps = np.array(vals["ps"])
        ls = np.array(vals["lams"])
        boot_rows.append({
            "dataset": ds, "feature": ft, "n_bootstrap_trees": len(boot_trees),
            "uncertainty_scope": "tree_sensitivity_range_fixed_traits_BioNJ_LG_ML_bl",
            "beta_median": round(float(np.median(bs)), 4),
            "beta_p025": round(float(np.quantile(bs, 0.025)), 4),
            "beta_p975": round(float(np.quantile(bs, 0.975)), 4),
            "p_median": round(float(np.median(ps)), 4),
            "p_min": round(float(np.min(ps)), 4),
            "p_max": round(float(np.max(ps)), 4),
            "pct_trees_p_lt_05": round(100.0 * float(np.mean(ps < 0.05)), 1),
            "pct_trees_same_sign": round(100.0 * float(np.mean(np.sign(bs) == np.sign(np.median(bs)))), 1),
            "lambda_median": round(float(np.median(ls)), 4),
        })
    df_boot = pd.DataFrame(boot_rows)
    df_boot.to_csv(os.path.join(OUT_DIR, "v21_ml_bootstrap_pgls_uncertainty.csv"), index=False)
    print(df_boot.to_string(index=False))

    # =========================================================================
    # 3. INDEPENDENT PUTATIVE HOST-TRANSITION LEAVE-ONE-TRANSITION-OUT (LOTO)
    # =========================================================================
    print("\n=== 3. LEAVE-ONE-HOST-TRANSITION-OUT (LOTO, 11 PUTATIVE TRANSITIONS) ===", flush=True)
    loto_rows = []
    f_trans = sorted([t for t in df_f["transition_unit"].unique() if t != "NonMX"])
    for drop_t in f_trans:
        sub = df_f[df_f["transition_unit"] != drop_t].copy().reset_index(drop=True)
        ups = sub["up_id"].tolist()
        X_s = build_X_fungi(sub)
        V_s = vcv_ml_corr.loc[ups, ups].values
        D_s = pat_ml.loc[ups, ups].values
        for ft in ("Y_CYP450", "Y_Urate_Oxidase", "Y_MATE"):
            rl = fit_pgls_lam(X_s, sub[ft].values.astype(float), V_s, 1)
            ro = fit_pgls_ou(X_s, sub[ft].values.astype(float), D_s, 1)
            loto_rows.append({
                "scope": "Fungi_C1", "dropped_transition": drop_t,
                "n_mx_remaining": int(sub["mx_any"].sum()), "feature": ft,
                "beta_ml_lam": round(rl["beta"], 4), "p_ml_lam": round(rl["p"], 4),
                "beta_ml_ou": round(ro["beta"], 4), "p_ml_ou": round(ro["p"], 4),
            })
    # Also Oomycota transitions (T10 Clade 4 vs T11 Clade 2) in Plant Phytophthora
    o_trans = sorted([t for t in df_p["transition_unit"].unique() if t != "NonMX"])
    for drop_t in o_trans:
        sub = df_p[df_p["transition_unit"] != drop_t].copy().reset_index(drop=True)
        ups = sub["up_id"].tolist()
        X_s = build_X_fungi(sub)
        V_s = vcv_ml_corr.loc[ups, ups].values
        rl = fit_pgls_lam(X_s, sub["Y_CYP450"].values.astype(float), V_s, 1)
        loto_rows.append({
            "scope": "Plant_Phytophthora", "dropped_transition": drop_t,
            "n_mx_remaining": int(sub["mx_any"].sum()), "feature": "Y_CYP450",
            "beta_ml_lam": round(rl["beta"], 4), "p_ml_lam": round(rl["p"], 4),
            "beta_ml_ou": np.nan, "p_ml_ou": np.nan,
        })
    df_loto = pd.DataFrame(loto_rows)
    df_loto.to_csv(os.path.join(OUT_DIR, "v21_host_transition_loto.csv"), index=False)
    print(df_loto[df_loto["feature"].isin(["Y_CYP450", "Y_MATE"])].to_string(index=False))

    # =========================================================================
    # 4. EXPLORATORY HELD-OUT-CLADE RANKING VALIDATION (MACRO + POOLED + PR/BRIER)
    # =========================================================================
    print("\n=== 4. EXPLORATORY HELD-OUT-CLADE CROSS-CLADE RANKING VALIDATION (Fungi C1, 7 Clades) ===", flush=True)
    df_f["log2_prot"] = np.log2(df_f["proteins"].values.astype(float))
    model_defs = {
        "M0_Baseline_Size_BUSCO_Ecology": ["log2_prot", "busco_pct", "plant_associated"],
        "M1_Baseline_Plus_SugarCtrl": ["log2_prot", "busco_pct", "plant_associated", "Y_Sugar_tr"],
        "M2_Baseline_Plus_DetoxEfflux": ["log2_prot", "busco_pct", "plant_associated", "Y_CYP450", "Y_Urate_Oxidase", "Y_MATE", "Y_ALDH", "Y_MFS_1", "Y_ABCG_Any_unique"],
        "M3_Baseline_Plus_MATE_Only": ["log2_prot", "busco_pct", "plant_associated", "Y_MATE"],
    }
    pred_rows = []
    pooled_store = {m: {"y": [], "p_bal": [], "p_prior": [], "p_prev": []} for m in model_defs}
    for cl in sorted(df_f["clade"].unique()):
        te = df_f[df_f["clade"] == cl]
        tr = df_f[df_f["clade"] != cl]
        y_te = te["mx_any"].values.astype(int)
        y_tr = tr["mx_any"].values.astype(int)
        if y_te.sum() == 0 or (1 - y_te).sum() == 0:
            continue
        prev_tr = float(np.mean(y_tr))
        for mname, cols in model_defs.items():
            p_bal, p_prior = fit_l2_logistic(tr[cols].values.astype(float), y_tr, te[cols].values.astype(float), l2=2.0)
            auc = roc_auc_exact(y_te, p_bal)
            ap = average_precision_exact(y_te, p_bal)
            brier_bal = float(np.mean((p_bal - y_te) ** 2))
            brier_prior = float(np.mean((p_prior - y_te) ** 2))
            pooled_store[mname]["y"].append(y_te)
            pooled_store[mname]["p_bal"].append(p_bal)
            pooled_store[mname]["p_prior"].append(p_prior)
            pooled_store[mname]["p_prev"].append(np.full(len(y_te), prev_tr))
            pred_rows.append({
                "heldout_clade": cl, "n_te": len(te), "n_mx_te": int(y_te.sum()),
                "model": mname, "roc_auc": round(auc, 4),
                "average_precision": round(ap, 4),
                "brier_score": round(brier_bal, 4),
                "brier_prior_corrected": round(brier_prior, 4),
            })
    df_pred = pd.DataFrame(pred_rows)
    df_pred.to_csv(os.path.join(OUT_DIR, "v21_heldout_clade_prediction.csv"), index=False)

    diag_rows = []
    for mname in model_defs:
        y_all = np.concatenate(pooled_store[mname]["y"])
        pb_all = np.concatenate(pooled_store[mname]["p_bal"])
        pp_all = np.concatenate(pooled_store[mname]["p_prior"])
        pv_all = np.concatenate(pooled_store[mname]["p_prev"])
        sub_m = df_pred[df_pred["model"] == mname]
        diag_rows.append({
            "model": mname,
            "n": int(len(y_all)),
            "n_positive": int(y_all.sum()),
            "macro_auc": round(float(sub_m["roc_auc"].mean()), 4),
            "pooled_auc": round(roc_auc_exact(y_all, pb_all), 4),
            "pooled_average_precision": round(average_precision_exact(y_all, pb_all), 4),
            "macro_brier_class_balanced": round(float(sub_m["brier_score"].mean()), 4),
            "pooled_brier_class_balanced": round(float(np.mean((pb_all - y_all) ** 2)), 4),
            "pooled_brier_prior_corrected": round(float(np.mean((pp_all - y_all) ** 2)), 4),
            "pooled_brier_train_prevalence_only": round(float(np.mean((pv_all - y_all) ** 2)), 4),
            "interpretation_scope": "exploratory_cross_clade_ranking_class_balanced_not_calibrated_risk",
        })
    df_pdiag = pd.DataFrame(diag_rows)
    df_pdiag.to_csv(os.path.join(OUT_DIR, "v22_heldout_macro_pooled_diagnostics.csv"), index=False)
    print(df_pred.pivot(index="heldout_clade", columns="model", values="roc_auc").round(3).to_string())
    print("\nMacro vs. Pooled Held-Out Ranking & Calibration Diagnostics:")
    print(df_pdiag.to_string(index=False))

    # =========================================================================
    # 5. CONDITIONAL ML LAMBDA-PGLS EFFECT INTERVALS & POWER GRID (AMENDMENTS A17, A23)
    #    (a) v23_pgls_effect_intervals.csv: model-conditional 95% CIs & fold-change intervals
    #    (b) v22_pgls_power_and_mde_simulation.csv: plug-in Gaussian ML covariance power grid
    #        for CYP450 and MATE common MX slopes (nominal alpha=0.05, N=500/cell, lambda re-estimated)
    # =========================================================================
    print("\n=== 5. CONDITIONAL ML LAMBDA-PGLS EFFECT INTERVALS & POWER GRID (n=200, 13 MX, N=500/cell) ===", flush=True)
    V_f = vcv_ml_corr.loc[f_ups, f_ups].values.astype(np.float64)
    eigvals, eigvecs = np.linalg.eigh(V_f)
    eigvals = np.maximum(eigvals, 1e-8)
    Xf_rot = eigvecs.T @ Xf
    mx_vec = Xf[:, 1]

    # 5a. Export exact model-conditional ML lambda-PGLS 95% CIs & fold-change intervals for all 9 fungal focal traits
    ci_rows = []
    for ft in (
        "Y_CYP450", "Y_MATE", "Y_Urate_Oxidase", "Y_ALDH", "Y_MFS_1",
        "Y_ABCG_Any_unique", "Y_ABCG_Full_PDR", "Y_Sugar_tr", "Y_MOD_Housekeeping",
    ):
        y_obs_ft = df_f[ft].values.astype(np.float64)
        res_ft = fit_pgls_lam_eig(Xf_rot, eigvecs.T @ y_obs_ft, eigvals, test_col=1, lam_max=0.995)
        ci_rows.append({
            "dataset": "Fungi_C1_n200",
            "feature": ft,
            "phylo_spec": "ML_CorrKernel_lam995",
            "n": len(df_f),
            "n_mx": int(df_f["mx_any"].sum()),
            "lambda_hat": round(res_ft["lam"], 4),
            "beta": round(res_ft["beta"], 4),
            "se": round(res_ft["se"], 4),
            "ci95_lo": round(res_ft["ci_lo"], 4),
            "ci95_hi": round(res_ft["ci_hi"], 4),
            "fold_change_est": round(2.0 ** res_ft["beta"], 3),
            "fold_change_ci95_lo": round(2.0 ** res_ft["ci_lo"], 3),
            "fold_change_ci95_hi": round(2.0 ** res_ft["ci_hi"], 3),
            "p_two_sided": round(res_ft["p"], 4),
            "interval_scope": "model_conditional_nominal_t_CI_ML_correlation_lambda_PGLS",
        })
    df_ci = pd.DataFrame(ci_rows)
    df_ci.to_csv(os.path.join(OUT_DIR, "v23_pgls_effect_intervals.csv"), index=False)
    print("\nModel-conditional ML lambda-PGLS 95% CIs & fold-change intervals (Fungi C1, n=200):")
    print(df_ci[["feature", "lambda_hat", "beta", "ci95_lo", "ci95_hi", "fold_change_ci95_lo", "fold_change_ci95_hi", "p_two_sided"]].to_string(index=False))

    rng = np.random.default_rng(20261204)
    n_sim = 500
    beta_grid = [0.00, 0.10, 0.25, 0.35, 0.50, 0.75, 1.00]

    # Also precompute clade-FE HC3 projector on same Fungi C1 design for Type I error contrast at beta=0
    cl_dummies = pd.get_dummies(df_f["clade"], drop_first=True, dtype=float).values
    X_clfe = np.column_stack([np.ones(len(df_f)), mx_vec, np.log2(df_f["proteins"].values.astype(float)), df_f["busco_pct"].values.astype(float), cl_dummies])
    XtX_fe_inv = np.linalg.pinv(X_clfe.T @ X_clfe)
    A_fe = XtX_fe_inv @ X_clfe.T
    c_fe = A_fe[1, :]
    h_fe = np.sum((X_clfe @ XtX_fe_inv) * X_clfe, axis=1)
    c_hc3_fe_sq = (c_fe / (1.0 - h_fe)) ** 2
    M_fe = np.eye(len(df_f)) - X_clfe @ A_fe
    df_fe = len(df_f) - X_clfe.shape[1]

    pow_rows = []
    for cal_trait in ("Y_CYP450", "Y_MATE"):
        y_obs = df_f[cal_trait].values.astype(np.float64)
        emp = fit_pgls_lam_eig(Xf_rot, eigvecs.T @ y_obs, eigvals, test_col=1, lam_max=0.995)
        lam_true = float(emp["lam"])
        s2_true = float(emp["sigma2_ml"])
        sd_rot = np.sqrt(s2_true * ((1.0 - lam_true) + lam_true * eigvals))
        for b_true in beta_grid:
            p_hits = 0
            cov_hits = 0
            sign_hits = 0
            fe_hits = 0
            b_hats = []
            l_hats = []
            se_hats = []
            for _ in range(n_sim):
                eps_rot = rng.standard_normal(len(df_f)) * sd_rot
                y_sim = b_true * mx_vec + (eigvecs @ eps_rot)
                fit = fit_pgls_lam_eig(Xf_rot, eigvecs.T @ y_sim, eigvals, test_col=1, lam_max=0.995)
                if fit["p"] < 0.05:
                    p_hits += 1
                if fit["ci_lo"] <= b_true <= fit["ci_hi"]:
                    cov_hits += 1
                if b_true > 0 and fit["beta"] > 0:
                    sign_hits += 1
                b_hats.append(fit["beta"])
                l_hats.append(fit["lam"])
                se_hats.append(fit["se"])
                if b_true == 0.0:
                    b_fe = float(c_fe @ y_sim)
                    r_fe = M_fe @ y_sim
                    se_fe = float(np.sqrt(max(float(c_hc3_fe_sq @ (r_fe ** 2)), 1e-18)))
                    p_fe = float(2.0 * stats.t.sf(abs(b_fe / se_fe), df=df_fe))
                    if p_fe < 0.05:
                        fe_hits += 1
            w_lo, w_hi = wilson_ci(p_hits, n_sim)
            pow_rows.append({
                "calibration_trait": cal_trait,
                "beta_true": b_true,
                "fold_change_2_pow_beta": round(2.0 ** b_true, 3),
                "n_sim": n_sim,
                "true_lambda": round(lam_true, 4),
                "true_sigma2": round(s2_true, 4),
                "pgls_reject_rate_p05": round(p_hits / n_sim, 4),
                "wilson_ci_lo": round(w_lo, 4),
                "wilson_ci_hi": round(w_hi, 4),
                "ci95_coverage": round(cov_hits / n_sim, 4),
                "sign_recovery_pct": round(100.0 * sign_hits / n_sim, 1) if b_true > 0 else np.nan,
                "median_beta_hat": round(float(np.median(b_hats)), 4),
                "median_lambda_hat": round(float(np.median(l_hats)), 4),
                "mean_se_hat": round(float(np.mean(se_hats)), 4),
                "clade_fe_hc3_type1_at_null": round(fe_hits / n_sim, 4) if b_true == 0.0 else np.nan,
            })
    df_pow = pd.DataFrame(pow_rows)
    df_pow.to_csv(os.path.join(OUT_DIR, "v22_pgls_power_and_mde_simulation.csv"), index=False)
    print(df_pow.to_string(index=False))


if __name__ == "__main__":
    main()
