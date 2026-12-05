"""
Stage 4 (v2 Re-Engineering): Null-Calibrated Freedman-Lane Residual Permutation,
Independent Molecular-Phylogeny PGLS, Phylogenetic Branch-Shift Analysis, and
HC3 Unbiased Proteome-Wide Screen.

Implements null-calibrated comparative regressions, PGLS, branch-shift tests, and proteome-wide screening:
1. Heteroskedastic & Homoskedastic Null Calibration Simulation (1,000 replicates) comparing:
   - HC3 asymptotic Wald t
   - v1-style FWL label permutation (raw beta)
   - Genuine Freedman-Lane reduced-model residual permutation (studentized HC3 t & raw beta)
   - Rademacher Wild Bootstrap on reduced-model residuals (studentized HC3 t)
2. Rank-clean Eq. (2) Kingdom x Host interaction (NO redundant kingdom main effect absorbed
   into clade fixed effects), reporting beta, 95% HC3 CI, F, incremental Delta R^2, R^2_total,
   partial eta^2, Freedman-Lane Monte Carlo permutation P (10,000 draws; never called "exact"),
   and Wild Bootstrap P.
3. Exact combinatorial enumeration in Plant Phytophthora (C(16,3) = 560 exact combinations) and
   all non-biotroph plant Oomycota (C(18,3) = 816 exact combinations).
4. Stratified within-kingdom, within-phylum, and 5 nested cohort analyses (C1-C5) + ecological
   plant-pathogen-only fungal control, BUSCO>=80%, synonym-drop, LOCO jackknife, and NB-GLM
   on strictly deduplicated unique-protein counts (Stage 2).
5. Full disclosure of Sugar_tr (PF00083) and MFS_1/Sugar_tr ratio alongside all candidate
   detoxification/efflux modules with full BH-FDR q-values.
6. Independent Molecular-Phylogeny Pagel's lambda PGLS (using Stage 3 15-marker single-copy
   molecular VCV) + ML Brownian ancestral-state / terminal-branch evolutionary shift test.
7. HC3-consistent unbiased proteome-wide Pfam screen with BH-FDR q-values.
"""
import os
import sys
import json
import itertools
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar
import statsmodels.api as sm
from Bio import Phylo

warnings.filterwarnings("ignore", category=RuntimeWarning)

LEDGER_PATH = os.path.join(_env.DATA_CURATED, "v2_verified_species_ledger.csv")
COUNTS_PATH = os.path.join(_env.DATA_CURATED, "v2_protein_union_counts.csv")
PFAM_MAT_PATH = os.path.join(_env.DATA_CURATED, "proteome_all_pfam_matrix.parquet")
PHYLO_DIR = os.path.join(_env.RESULTS_DIR, "v2_molecular_phylogeny")
OUT_DIR = os.path.join(_env.RESULTS_DIR, "v2_stats")
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 20261204
B_PERM = 10000
N_SIM_NULL = 1000


def log2_per10k(counts: np.ndarray, proteins: np.ndarray) -> np.ndarray:
    return np.log2((counts.astype(np.float64) + 0.5) / (proteins.astype(np.float64) / 10000.0))


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    if n == 0:
        return np.array([])
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple:
    """Exact Wilson 95% binomial confidence interval for simulation rejection rates."""
    if n <= 0:
        return np.nan, np.nan
    p = k / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2.0 * n)) / den
    rad = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return round(float(max(0.0, cen - rad)), 4), round(float(min(1.0, cen + rad)), 4)


def drop_zero_info_singleton_clades(df_sub: pd.DataFrame, mode: str) -> tuple:
    """
    Automatically identify and drop zero-information singleton
    nuisance clades (n_clade == 1 whose observation has target-coefficient weight == 0, e.g.
    Mycenaceae in Plant-Associated-Only), WITHOUT dropping unit-leverage target observations
    like P. megakarya in C3 (which has target weight == 1 and MUST be flagged NOT_ESTIMABLE)!
    """
    df_cur = df_sub.reset_index(drop=True).copy()
    dropped = []
    while True:
        vc = df_cur["clade"].value_counts()
        singles = sorted(vc[vc == 1].index.tolist())
        if not singles:
            break
        if mode == "interaction":
            X_tmp, _, tc_tmp, _ = build_design_interaction(df_cur)
        else:
            X_tmp, _, tc_tmp, _ = build_design_main(df_cur)
        XtX_inv = np.linalg.pinv(X_tmp.T @ X_tmp)
        c_vec = (XtX_inv @ X_tmp.T)[tc_tmp, :]
        to_drop = []
        for cl in singles:
            idx = int(np.where((df_cur["clade"] == cl).values)[0][0])
            if abs(float(c_vec[idx])) < 1e-10:
                to_drop.append(cl)
        if not to_drop:
            break
        dropped.extend(to_drop)
        df_cur = df_cur[~df_cur["clade"].isin(to_drop)].reset_index(drop=True)
    return df_cur, ";".join(dropped)


def ols_hc3_fit(X: np.ndarray, y: np.ndarray, test_col: int) -> dict:
    """
    Fast vectorized OLS + HC3 standard error for a single target column.
    Finite-sample guards:
      - NEVER clips hat diagonal h_ii to 0.999!
      - Explicitly flags DEGENERATE_NO_RESIDUAL_VARIATION when covariate-projected SSE <= 1e-18.
      - Explicitly flags NOT_ESTIMABLE_UNIT_LEVERAGE when max(h_ii) >= 1 - 1e-6 (e.g. C3 P. megakarya).
    """
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    yhat = X @ beta
    resid = y - yhat
    sse = float(np.sum(resid ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - sse / sst if sst > 1e-12 else 0.0
    df_res = max(n - k, 1)

    XH = X @ XtX_inv
    h = np.sum(XH * X, axis=1)
    max_h = float(np.max(h))
    b_val = float(beta[test_col])

    # 1. Degenerate zero residual variance after covariate projection (7 Oomycota/Phytophthora models)
    if sse <= 1e-18:
        return {
            "inference_status": "DEGENERATE_NO_RESIDUAL_VARIATION",
            "max_leverage": max_h,
            "beta": 0.0,
            "se_hc3": np.nan,
            "t_hc3": np.nan,
            "f_hc3": np.nan,
            "p_hc3": 1.0,
            "ci_lo": np.nan,
            "ci_hi": np.nan,
            "df_res": df_res,
            "r2": r2,
            "sse": sse,
            "yhat": yhat,
            "resid": resid,
            "XtX_inv": XtX_inv,
            "h_exact": h,
        }

    # 2. Unit leverage refusal (h_ii >= 1 - 1e-6, harmonized with Methods) — NEVER clip h_ii!
    if max_h >= 1.0 - 1e-6:
        return {
            "inference_status": "NOT_ESTIMABLE_UNIT_LEVERAGE",
            "max_leverage": max_h,
            "beta": b_val,
            "se_hc3": np.nan,
            "t_hc3": np.nan,
            "f_hc3": np.nan,
            "p_hc3": np.nan,
            "ci_lo": np.nan,
            "ci_hi": np.nan,
            "df_res": df_res,
            "r2": r2,
            "sse": sse,
            "yhat": yhat,
            "resid": resid,
            "XtX_inv": XtX_inv,
            "h_exact": h,
        }

    # 3. Valid HC3 sandwich with EXACT unclipped (1 - h_ii)!
    w = (resid / (1.0 - h)) ** 2
    meat = (X.T * w) @ X
    cov_hc3 = XtX_inv @ meat @ XtX_inv
    se = float(np.sqrt(max(cov_hc3[test_col, test_col], 1e-18)))
    t_val = b_val / se
    p_val = float(2.0 * stats.t.sf(abs(t_val), df=df_res))
    t_crit = float(stats.t.ppf(0.975, df=df_res))
    return {
        "inference_status": "VALID",
        "max_leverage": max_h,
        "beta": b_val,
        "se_hc3": se,
        "t_hc3": t_val,
        "f_hc3": t_val ** 2,
        "p_hc3": p_val,
        "ci_lo": b_val - t_crit * se,
        "ci_hi": b_val + t_crit * se,
        "df_res": df_res,
        "r2": r2,
        "sse": sse,
        "yhat": yhat,
        "resid": resid,
        "XtX_inv": XtX_inv,
        "h_exact": h,
    }


def freedman_lane_and_wild_test(
    X_full: np.ndarray,
    X_red: np.ndarray,
    y: np.ndarray,
    test_col: int,
    clade_indices: list,
    B: int = B_PERM,
    seed: int = SEED,
) -> dict:
    """
    Genuine Freedman-Lane reduced-model residual permutation (studentized HC3 t & raw beta)
    AND Rademacher Wild Bootstrap (studentized HC3 t) preserving reduced-model fitted values.
    Refuses HC3 inference cleanly on unit-leverage or zero-residual-variance designs!
    """
    full = ols_hc3_fit(X_full, y, test_col)
    n, k = X_full.shape

    XtX_r_inv = np.linalg.pinv(X_red.T @ X_red)
    beta_r = XtX_r_inv @ (X_red.T @ y)
    yhat_r = X_red @ beta_r
    e_r = y - yhat_r
    sse_r = float(np.sum(e_r ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    r2_r = 1.0 - sse_r / sst if sst > 1e-12 else 0.0
    delta_r2 = full["r2"] - r2_r
    partial_eta2 = max(sse_r - full["sse"], 0.0) / max(sse_r, 1e-12)

    # Guard 1: Zero residual variance after covariate projection
    if sse_r <= 1e-18 or full["inference_status"] == "DEGENERATE_NO_RESIDUAL_VARIATION":
        return {
            "inference_status": "DEGENERATE_NO_RESIDUAL_VARIATION",
            "max_leverage": full["max_leverage"],
            "n": n, "df_res": full["df_res"], "beta": 0.0,
            "se_hc3": np.nan, "ci_lo": np.nan, "ci_hi": np.nan,
            "t_hc3": np.nan, "f_hc3": np.nan,
            "r2_total": full["r2"], "r2_reduced": r2_r, "delta_r2": 0.0, "partial_eta2": 0.0,
            "p_hc3": 1.0, "p_fl_hc3t": 1.0, "p_fl_beta": 1.0, "p_wild_hc3t": 1.0, "B": 0,
        }

    # Guard 2: Unit leverage (e.g. C3 interaction where P. megakarya has h_ii = 1.0)
    if full["inference_status"] == "NOT_ESTIMABLE_UNIT_LEVERAGE":
        return {
            "inference_status": "NOT_ESTIMABLE_UNIT_LEVERAGE",
            "max_leverage": full["max_leverage"],
            "n": n, "df_res": full["df_res"], "beta": full["beta"],
            "se_hc3": np.nan, "ci_lo": np.nan, "ci_hi": np.nan,
            "t_hc3": np.nan, "f_hc3": np.nan,
            "r2_total": full["r2"], "r2_reduced": r2_r, "delta_r2": delta_r2, "partial_eta2": partial_eta2,
            "p_hc3": np.nan, "p_fl_hc3t": np.nan, "p_fl_beta": np.nan, "p_wild_hc3t": np.nan, "B": 0,
        }

    A = full["XtX_inv"] @ X_full.T
    c_vec = A[test_col, :]
    c_hc3_sq = (c_vec / (1.0 - full["h_exact"])) ** 2
    M_full = np.eye(n) - X_full @ A

    b_check = float(c_vec @ y)
    e_check = M_full @ y
    se_check = float(np.sqrt(max(float(c_hc3_sq @ (e_check ** 2)), 1e-18)))
    assert abs(b_check - full["beta"]) < 1e-9, f"beta mismatch: {b_check} vs {full['beta']}"
    assert abs(se_check - full["se_hc3"]) < 1e-9, f"se mismatch: {se_check} vs {full['se_hc3']}"

    obs_abs_b = abs(full["beta"])
    obs_abs_t = abs(full["t_hc3"])

    rng = np.random.default_rng(seed)
    cnt_fl_t = 0
    cnt_fl_b = 0
    cnt_wild_t = 0
    h_r = np.sum((X_red @ XtX_r_inv) * X_red, axis=1)
    assert float(np.max(h_r)) < 1.0 - 1e-6, "Reduced model has unit leverage!"
    e_r_wild_base = e_r / np.sqrt(1.0 - h_r)

    chunk = 1000
    n_done = 0
    while n_done < B:
        m = min(chunk, B - n_done)
        E_perm = np.empty((n, m), dtype=np.float64)
        for idxs in clade_indices:
            vals = e_r[idxs]
            sz = len(idxs)
            if sz <= 1:
                E_perm[idxs, :] = vals[:, None]
            else:
                for col_i in range(m):
                    E_perm[idxs, col_i] = vals[rng.permutation(sz)]

        b_fl = c_vec @ E_perm
        res_fl = M_full @ E_perm
        se_fl = np.sqrt(np.maximum(c_hc3_sq @ (res_fl ** 2), 1e-18))
        t_fl = b_fl / se_fl
        cnt_fl_t += int(np.sum(np.abs(t_fl) >= obs_abs_t - 1e-12))
        cnt_fl_b += int(np.sum(np.abs(b_fl) >= obs_abs_b - 1e-12))

        signs = rng.choice(np.array([-1.0, 1.0]), size=(n, m))
        E_wild = e_r_wild_base[:, None] * signs
        b_w = c_vec @ E_wild
        res_w = M_full @ E_wild
        se_w = np.sqrt(np.maximum(c_hc3_sq @ (res_w ** 2), 1e-18))
        t_w = b_w / se_w
        cnt_wild_t += int(np.sum(np.abs(t_w) >= obs_abs_t - 1e-12))

        n_done += m

    p_fl_t = (cnt_fl_t + 1.0) / (B + 1.0)
    p_fl_b = (cnt_fl_b + 1.0) / (B + 1.0)
    p_wild_t = (cnt_wild_t + 1.0) / (B + 1.0)

    return {
        "inference_status": "VALID",
        "max_leverage": full["max_leverage"],
        "n": n,
        "df_res": full["df_res"],
        "beta": full["beta"],
        "se_hc3": full["se_hc3"],
        "ci_lo": full["ci_lo"],
        "ci_hi": full["ci_hi"],
        "t_hc3": full["t_hc3"],
        "f_hc3": full["f_hc3"],
        "r2_total": full["r2"],
        "r2_reduced": r2_r,
        "delta_r2": delta_r2,
        "partial_eta2": partial_eta2,
        "p_hc3": full["p_hc3"],
        "p_fl_hc3t": p_fl_t,
        "p_fl_beta": p_fl_b,
        "p_wild_hc3t": p_wild_t,
        "B": B,
    }


def exact_single_clade_enumeration(df_sub: pd.DataFrame, y_col: str) -> dict:
    """
    Truly EXACT combinatorial enumeration over all C(n, k) host-label assignments
    in a single clade (e.g., Phytophthora C(16,3)=560; Plant Oomycota C(18,3)=816).
    Explicitly flags DEGENERATE_NO_RESIDUAL_VARIATION (P = 1.0) when covariate-projected SSE <= 1e-18.
    """
    y = df_sub[y_col].values.astype(np.float64)
    mx = df_sub["mx_any"].values.astype(np.float64)
    logp = np.log2(df_sub["proteins"].values.astype(np.float64))
    busco = df_sub["busco_pct"].values.astype(np.float64)
    n = len(df_sub)
    k = int(mx.sum())

    X_obs = np.column_stack([np.ones(n), mx, logp, busco])
    obs = ols_hc3_fit(X_obs, y, test_col=1)
    X_red = np.column_stack([np.ones(n), logp, busco])
    Xr_inv = np.linalg.pinv(X_red.T @ X_red)
    sse_r = float(np.sum((y - X_red @ (Xr_inv @ (X_red.T @ y))) ** 2))
    r2_r = 1.0 - sse_r / max(float(np.sum((y - y.mean()) ** 2)), 1e-12)

    all_combos = list(itertools.combinations(range(n), k))
    n_comb = len(all_combos)
    if sse_r <= 1e-18 or obs["inference_status"] == "DEGENERATE_NO_RESIDUAL_VARIATION":
        return {
            "inference_status": "DEGENERATE_NO_RESIDUAL_VARIATION",
            "n": n, "k_mx": k, "n_exact_combinations": n_comb,
            "beta": 0.0, "se_hc3": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "t_hc3": np.nan,
            "r2_total": obs["r2"], "delta_r2": 0.0, "p_hc3": 1.0,
            "p_exact_enum_hc3t": 1.0, "p_exact_enum_beta": 1.0,
        }

    ge_b = 0
    ge_t = 0
    obs_abs_b = abs(obs["beta"])
    obs_abs_t = abs(obs["t_hc3"])
    for comb in all_combos:
        mx_c = np.zeros(n, dtype=np.float64)
        mx_c[list(comb)] = 1.0
        Xc = np.column_stack([np.ones(n), mx_c, logp, busco])
        fc = ols_hc3_fit(Xc, y, test_col=1)
        if abs(fc["beta"]) >= obs_abs_b - 1e-12:
            ge_b += 1
        if pd.notna(fc["t_hc3"]) and abs(fc["t_hc3"]) >= obs_abs_t - 1e-12:
            ge_t += 1

    return {
        "inference_status": obs["inference_status"],
        "n": n,
        "k_mx": k,
        "n_exact_combinations": n_comb,
        "beta": obs["beta"],
        "se_hc3": obs["se_hc3"],
        "ci_lo": obs["ci_lo"],
        "ci_hi": obs["ci_hi"],
        "t_hc3": obs["t_hc3"],
        "r2_total": obs["r2"],
        "delta_r2": obs["r2"] - r2_r,
        "p_hc3": obs["p_hc3"],
        "p_exact_enum_hc3t": ge_t / n_comb,
        "p_exact_enum_beta": ge_b / n_comb,
    }


def build_design_main(df_sub: pd.DataFrame) -> tuple:
    """Rank-clean clade fixed-effects + MX + log2(proteins) + busco_pct."""
    clades = sorted(df_sub["clade"].unique())
    cols = [df_sub["mx_any"].values.astype(np.float64),
            np.log2(df_sub["proteins"].values.astype(np.float64)),
            df_sub["busco_pct"].values.astype(np.float64)]
    for cl in clades:
        cols.append((df_sub["clade"] == cl).values.astype(np.float64))
    X_full = np.column_stack(cols)
    X_red = X_full[:, 1:]  # Drop mx_any
    clade_indices = [np.where((df_sub["clade"] == cl).values)[0] for cl in clades]
    return X_full, X_red, 0, clade_indices


def build_design_interaction(df_sub: pd.DataFrame) -> tuple:
    """
    Rank-clean Eq. (2): Clade intercepts (absorbing kingdom main effect) + common MX
    + (MX x Oomycota) interaction + log2(proteins) + busco_pct.
    """
    clades = sorted(df_sub["clade"].unique())
    mx = df_sub["mx_any"].values.astype(np.float64)
    is_oom = (df_sub["kingdom"] == "Stramenopila").values.astype(np.float64)
    inter = mx * is_oom
    logp = np.log2(df_sub["proteins"].values.astype(np.float64))
    busco = df_sub["busco_pct"].values.astype(np.float64)
    cols = [inter, mx, logp, busco]
    for cl in clades:
        cols.append((df_sub["clade"] == cl).values.astype(np.float64))
    X_full = np.column_stack(cols)
    X_red = X_full[:, 1:]  # Keeps common MX main effect under H0: beta_interaction == 0!
    clade_indices = [np.where((df_sub["clade"] == cl).values)[0] for cl in clades]
    return X_full, X_red, 0, clade_indices


def run_null_calibration_simulation(df_c1: pd.DataFrame, df_fungi: pd.DataFrame) -> pd.DataFrame:
    """
    1,000-replicate null calibration benchmark (BEFORE selecting candidate inference rule).
    Tests Type I error at alpha=0.05 & 0.01 under both Homoskedastic Gaussian and
    Heteroskedastic Heavy-Tailed (clade/treatment variance-imbalanced t_5) null models!
    """
    rng = np.random.default_rng(SEED + 101)
    sim_rows = []

    scenarios = [
        ("C1_Interaction_KingdomXMX", df_c1, "interaction"),
        ("Fungi_MainEffect_MX", df_fungi, "main"),
    ]
    for sc_name, df_s, kind in scenarios:
        if kind == "interaction":
            X_full, X_red, tcol, c_idx = build_design_interaction(df_s)
        else:
            X_full, X_red, tcol, c_idx = build_design_main(df_s)
        n = len(df_s)
        mx_vec = df_s["mx_any"].values.astype(np.float64)
        # Empirically motivated clade-level heteroskedastic SDs (higher variance in smaller clades / Non-MX)
        cl_sizes = df_s.groupby("clade")["up_id"].transform("count").values.astype(np.float64)
        sd_het = np.where(mx_vec == 1, 0.55, 1.35) * (1.0 + 4.0 / np.sqrt(cl_sizes))

        # Precompute matrices for speed
        A = np.linalg.pinv(X_full.T @ X_full) @ X_full.T
        c_vec = A[tcol, :]
        h_clip = np.clip(np.sum((X_full @ np.linalg.pinv(X_full.T @ X_full)) * X_full, axis=1), 0.0, 0.999)
        c_hc3_sq = (c_vec / (1.0 - h_clip)) ** 2
        M_full = np.eye(n) - X_full @ A
        Xr_inv = np.linalg.pinv(X_red.T @ X_red)
        M_red = np.eye(n) - X_red @ (Xr_inv @ X_red.T)
        h_r = np.clip(np.sum((X_red @ Xr_inv) * X_red, axis=1), 0.0, 0.999)
        # Also prepare FWL label-permutation design for Fungi main effect
        B_inner = 299

        for err_type in ("Homoskedastic_Normal", "Heteroskedastic_t5_Imbalanced"):
            p_hc3_arr = np.empty(N_SIM_NULL)
            p_flt_arr = np.empty(N_SIM_NULL)
            p_flb_arr = np.empty(N_SIM_NULL)
            p_wild_arr = np.empty(N_SIM_NULL)
            p_lab_b_arr = np.empty(N_SIM_NULL)

            for r in range(N_SIM_NULL):
                if err_type == "Homoskedastic_Normal":
                    eps = rng.standard_normal(n)
                else:
                    eps = rng.standard_t(df=5, size=n) * sd_het
                # Null y has real reduced-model structure (clade + covariates + common MX for interaction)
                beta_true_r = np.zeros(X_red.shape[1])
                beta_true_r[0] = 0.25  # non-zero nuisance effect
                y = X_red @ beta_true_r + eps

                # Observed
                b_obs = float(c_vec @ y)
                res_obs = M_full @ y
                se_obs = float(np.sqrt(max(float(c_hc3_sq @ (res_obs ** 2)), 1e-18)))
                t_obs = b_obs / se_obs
                p_hc3_arr[r] = float(2.0 * stats.t.sf(abs(t_obs), df=n - X_full.shape[1]))

                e_r = M_red @ y
                # Freedman-Lane permutations
                E_p = np.empty((n, B_inner))
                for idxs in c_idx:
                    vals = e_r[idxs]
                    sz = len(idxs)
                    if sz <= 1:
                        E_p[idxs, :] = vals[:, None]
                    else:
                        for j in range(B_inner):
                            E_p[idxs, j] = vals[rng.permutation(sz)]
                b_fl = c_vec @ E_p
                res_fl = M_full @ E_p
                t_fl = b_fl / np.sqrt(np.maximum(c_hc3_sq @ (res_fl ** 2), 1e-18))
                p_flt_arr[r] = (np.sum(np.abs(t_fl) >= abs(t_obs)) + 1.0) / (B_inner + 1.0)
                p_flb_arr[r] = (np.sum(np.abs(b_fl) >= abs(b_obs)) + 1.0) / (B_inner + 1.0)

                # Wild bootstrap (HC3 t)
                ew_base = e_r / np.sqrt(1.0 - h_r)
                E_w = ew_base[:, None] * rng.choice(np.array([-1.0, 1.0]), size=(n, B_inner))
                b_w = c_vec @ E_w
                res_w = M_full @ E_w
                t_w = b_w / np.sqrt(np.maximum(c_hc3_sq @ (res_w ** 2), 1e-18))
                p_wild_arr[r] = (np.sum(np.abs(t_w) >= abs(t_obs)) + 1.0) / (B_inner + 1.0)

                # v1-style FWL raw-beta label permutation (permuting residualized x inside clades)
                x_res = M_red @ X_full[:, tcol]
                Xp_l = np.empty((n, B_inner))
                for idxs in c_idx:
                    vals = x_res[idxs]
                    sz = len(idxs)
                    for j in range(B_inner):
                        Xp_l[idxs, j] = vals[rng.permutation(sz)]
                # FWL slope = (x_perm' e_r) / (x_perm' x_perm)
                b_lab = (e_r @ Xp_l) / np.maximum(np.sum(Xp_l ** 2, axis=0), 1e-12)
                p_lab_b_arr[r] = (np.sum(np.abs(b_lab) >= abs(b_obs)) + 1.0) / (B_inner + 1.0)

            for m_name, parr in [
                ("OLS_HC3_Asymptotic", p_hc3_arr),
                ("FreedmanLane_ResidPerm_HC3t", p_flt_arr),
                ("FreedmanLane_ResidPerm_rawBeta", p_flb_arr),
                ("WildBootstrap_Rademacher_HC3t", p_wild_arr),
                ("v1_FWL_LabelPerm_rawBeta", p_lab_b_arr),
            ]:
                k05 = int(np.sum(parr < 0.05))
                k01 = int(np.sum(parr < 0.01))
                lo05, hi05 = wilson_ci(k05, N_SIM_NULL)
                lo01, hi01 = wilson_ci(k01, N_SIM_NULL)
                sim_rows.append({
                    "scenario": sc_name,
                    "error_regime": err_type,
                    "method": m_name,
                    "n_sim": N_SIM_NULL,
                    "type1_alpha05": round(k05 / N_SIM_NULL, 4),
                    "type1_alpha05_ci_lo": lo05,
                    "type1_alpha05_ci_hi": hi05,
                    "type1_alpha01": round(k01 / N_SIM_NULL, 4),
                    "type1_alpha01_ci_lo": lo01,
                    "type1_alpha01_ci_hi": hi01,
                    "ks_uniform_stat": round(float(stats.kstest(parr, "uniform").statistic), 4),
                })

    return pd.DataFrame(sim_rows)


def fit_pgls_pagel_lambda(X: np.ndarray, y: np.ndarray, V_corr: np.ndarray, test_col: int) -> dict:
    """Profile Maximum-Likelihood Pagel's lambda PGLS using exact independent molecular VCV."""
    n, k = X.shape
    off_diag = V_corr - np.diag(np.diag(V_corr))
    diag_mat = np.diag(np.diag(V_corr))

    def neg_log_lik(lam: float) -> float:
        V = diag_mat + lam * off_diag
        try:
            L = np.linalg.cholesky(V)
        except np.linalg.LinAlgError:
            return 1e12
        Linv_X = np.linalg.solve(L, X)
        Linv_y = np.linalg.solve(L, y)
        beta = np.linalg.lstsq(Linv_X, Linv_y, rcond=None)[0]
        res = Linv_y - Linv_X @ beta
        sigma2 = max(float(np.dot(res, res)) / n, 1e-12)
        logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
        return 0.5 * (n * np.log(2.0 * np.pi * sigma2) + logdet + n)

    opt = minimize_scalar(neg_log_lik, bounds=(0.0, 0.9999), method="bounded")
    lam_hat = float(opt.x)
    # Also check boundary lam=0 and lam=0.9999
    if neg_log_lik(0.0) < opt.fun:
        lam_hat = 0.0

    V = diag_mat + lam_hat * off_diag
    L = np.linalg.cholesky(V)
    Linv_X = np.linalg.solve(L, X)
    Linv_y = np.linalg.solve(L, y)
    XtVinvX_inv = np.linalg.pinv(Linv_X.T @ Linv_X)
    beta = XtVinvX_inv @ (Linv_X.T @ Linv_y)
    res = Linv_y - Linv_X @ beta
    df_res = max(n - k, 1)
    s2 = float(np.dot(res, res)) / df_res
    cov = s2 * XtVinvX_inv
    se = float(np.sqrt(max(cov[test_col, test_col], 1e-18)))
    b_val = float(beta[test_col])
    t_val = b_val / se
    p_val = float(2.0 * stats.t.sf(abs(t_val), df=df_res))
    t_crit = float(stats.t.ppf(0.975, df=df_res))
    return {
        "lambda_ml": round(lam_hat, 4),
        "beta_pgls": b_val,
        "se_pgls": se,
        "ci_lo_pgls": b_val - t_crit * se,
        "ci_hi_pgls": b_val + t_crit * se,
        "t_pgls": t_val,
        "p_pgls": p_val,
        "n": n,
    }


def phylogenetic_branch_shift_analysis(tree, df_all: pd.DataFrame, trait_cols: list) -> pd.DataFrame:
    """
    ML Brownian ancestral-state reconstruction (Felsenstein pruning /
    squared-change parsimony weighted by inverse branch lengths) on the rooted independent
    molecular tree -> measures terminal-branch evolutionary shift (tip - reconstructed parent)
    and rate-standardized shift (Delta / sqrt(branch_length)) on MX-host vs. Non-MX branches!
    """
    # Map tips and internal nodes
    all_nodes = list(tree.find_clades(order="postorder"))
    node_id = {nd: i for i, nd in enumerate(all_nodes)}
    # Build parent map
    parent_of = {}
    for nd in all_nodes:
        for ch in nd.clades:
            parent_of[ch] = nd

    tip_map = {nd.name: nd for nd in tree.get_terminals()}
    df_idx = df_all.set_index("up_id")
    # Restrict analysis to C1_clean_matched tips for clean hypothesis test, while pruning on full tree
    c1_set = set(df_all.loc[df_all["in_C1_clean_matched"] == 1, "up_id"])

    rows = []
    species_shift_rows = []
    for trait in trait_cols:
        # Exact ML Brownian ancestral state reconstruction via Felsenstein two-pass pruning (PIC)
        # Pass 1 (postorder): compute provisional mean m[u] and effective variance v[u]
        m = {}
        v = {}
        for nd in all_nodes:
            bl = max(float(nd.branch_length or 1e-4), 1e-4)
            if nd.is_terminal():
                m[nd] = float(df_idx.loc[nd.name, trait])
                v[nd] = 0.0
            else:
                num = 0.0
                den = 0.0
                for ch in nd.clades:
                    bl_c = max(float(ch.branch_length or 1e-4), 1e-4)
                    w = 1.0 / (bl_c + v[ch])
                    num += w * m[ch]
                    den += w
                m[nd] = num / den
                v[nd] = 1.0 / den

        # Pass 2 (preorder): exact marginal ML ancestral state at every internal node
        # Under BM, exact ML state of node u given ALL tips is weighted average of its
        # children AND its parent (re-rooting at u) — solved directly via linear system
        # of weighted neighbor averages!
        internal = [nd for nd in all_nodes if not nd.is_terminal()]
        int_idx = {nd: i for i, nd in enumerate(internal)}
        ni = len(internal)
        A_sys = np.zeros((ni, ni), dtype=np.float64)
        b_sys = np.zeros(ni, dtype=np.float64)
        for i, nd in enumerate(internal):
            neighbors = list(nd.clades)
            if nd in parent_of:
                neighbors.append(parent_of[nd])
            diag_sum = 0.0
            for nb in neighbors:
                # Edge length between nd and nb
                bl_e = max(float(nb.branch_length if nb in nd.clades else nd.branch_length or 1e-4), 1e-4)
                w = 1.0 / bl_e
                diag_sum += w
                if nb.is_terminal():
                    b_sys[i] += w * float(df_idx.loc[nb.name, trait])
                else:
                    A_sys[i, int_idx[nb]] -= w
            A_sys[i, i] = diag_sum
        anc_vals = np.linalg.solve(A_sys, b_sys)
        anc_map = {nd: float(anc_vals[i]) for i, nd in enumerate(internal)}

        # Compute terminal branch shifts for C1_clean_matched tips (STRICTLY sorted() for cross-PYTHONHASHSEED determinism!)
        branch_recs = []
        for up_id in sorted(c1_set):
            nd = tip_map[up_id]
            par = parent_of[nd]
            bl = max(float(nd.branch_length or 1e-4), 1e-4)
            y_tip = float(df_idx.loc[up_id, trait])
            y_par = anc_map[par]
            delta = y_tip - y_par
            rate_z = delta / np.sqrt(bl)
            branch_recs.append({
                "up_id": up_id,
                "accepted_species": df_idx.loc[up_id, "accepted_species"],
                "kingdom": df_idx.loc[up_id, "kingdom"],
                "clade": df_idx.loc[up_id, "clade"],
                "mx_any": int(df_idx.loc[up_id, "mx_any"]),
                "tip_val": y_tip,
                "anc_parent_val": y_par,
                "delta": delta,
                "rate_z": rate_z,
                "branch_length": bl,
            })
        dfb = pd.DataFrame(branch_recs)
        for rec_sp in branch_recs:
            species_shift_rows.append({"trait": trait, **rec_sp})
        for grp_name, sub in [
            ("Fungi", dfb[dfb["kingdom"] == "Fungi"]),
            ("Plant_Phytophthora", dfb[dfb["kingdom"] == "Stramenopila"]),
        ]:
            mx_d = sub.loc[sub["mx_any"] == 1, "delta"].values
            non_d = sub.loc[sub["mx_any"] == 0, "delta"].values
            mx_r = sub.loc[sub["mx_any"] == 1, "rate_z"].values
            non_r = sub.loc[sub["mx_any"] == 0, "rate_z"].values
            u_d, p_d = stats.mannwhitneyu(mx_d, non_d, alternative="two-sided")
            u_r, p_r = stats.mannwhitneyu(mx_r, non_r, alternative="two-sided")
            rows.append({
                "trait": trait,
                "group": grp_name,
                "test_type": "MWU_WithinKingdom_BranchShift",
                "n_mx": len(mx_d),
                "n_nonmx": len(non_d),
                "mx_median_branch_delta": round(float(np.median(mx_d)), 4),
                "nonmx_median_branch_delta": round(float(np.median(non_d)), 4),
                "diff_median_delta": round(float(np.median(mx_d) - np.median(non_d)), 4),
                "p_mwu_delta": float(p_d),
                "mx_median_rate_z": round(float(np.median(mx_r)), 4),
                "nonmx_median_rate_z": round(float(np.median(non_r)), 4),
                "p_mwu_rate_z": float(p_r),
                "beta_interaction": np.nan,
                "se_hc3": np.nan,
                "t_hc3": np.nan,
                "p_fl_hc3t": np.nan,
                "p_wild_hc3t": np.nan,
                "p_hc3": np.nan,
            })

        # Also test Kingdom x MX interaction directly on branch shifts!
        # (Positive fungal branch shift minus negative Phytophthora branch shift)
        f_mx = dfb[(dfb["kingdom"] == "Fungi") & (dfb["mx_any"] == 1)]["delta"].values
        f_non = dfb[(dfb["kingdom"] == "Fungi") & (dfb["mx_any"] == 0)]["delta"].values
        o_mx = dfb[(dfb["kingdom"] == "Stramenopila") & (dfb["mx_any"] == 1)]["delta"].values
        o_non = dfb[(dfb["kingdom"] == "Stramenopila") & (dfb["mx_any"] == 0)]["delta"].values
        # OLS interaction on branch deltas (explicit dedicated columns — ZERO column overloading!)
        df_b2 = dfb.copy()
        df_b2["proteins"] = df_idx.loc[df_b2["up_id"], "proteins"].values
        df_b2["busco_pct"] = df_idx.loc[df_b2["up_id"], "busco_pct"].values
        X_f, X_r, tc, ci = build_design_interaction(df_b2)
        res_int = freedman_lane_and_wild_test(X_f, X_r, df_b2["delta"].values, tc, ci, B=5000, seed=SEED + 77)
        rows.append({
            "trait": trait,
            "group": "Kingdom_x_MX_BranchShift_Interaction",
            "test_type": "FreedmanLane_HC3t_Interaction",
            "n_mx": len(f_mx) + len(o_mx),
            "n_nonmx": len(f_non) + len(o_non),
            "mx_median_branch_delta": np.nan,
            "nonmx_median_branch_delta": np.nan,
            "diff_median_delta": np.nan,
            "p_mwu_delta": np.nan,
            "mx_median_rate_z": np.nan,
            "nonmx_median_rate_z": np.nan,
            "p_mwu_rate_z": np.nan,
            "beta_interaction": round(float(res_int["beta"]), 4),
            "se_hc3": round(float(res_int["se_hc3"]), 4),
            "t_hc3": round(float(res_int["t_hc3"]), 4),
            "p_fl_hc3t": float(res_int["p_fl_hc3t"]),
            "p_wild_hc3t": float(res_int["p_wild_hc3t"]),
            "p_hc3": float(res_int["p_hc3"]),
        })
    return pd.DataFrame(rows), pd.DataFrame(species_shift_rows)


def main():
    led = pd.read_csv(LEDGER_PATH)
    cnt = pd.read_csv(COUNTS_PATH)
    df = led.merge(
        cnt.drop(columns=[c for c in cnt.columns if c in led.columns and c != "up_id"]),
        on="up_id",
        how="inner",
    )
    assert len(df) == 260
    # QC Gate A8: exclude the 4 newly released UniProt proteomes with 0 InterPro/Pfam annotations
    df = df[df["pfam_annotated_qc_pass"] == 1].copy().reset_index(drop=True)
    assert len(df) == 256, f"Expected 256 Pfam-annotated proteomes, got {len(df)}"

    # Precompute log2-per-10k normalized metrics for all key unique-protein modules & families
    count_targets = {
        # Candidate detoxification & efflux families (strictly deduplicated!)
        "CYP450": "PF00067_u",
        "CYP450_Full300": "CYP450_Full300_unique",
        "CPR_Flavodoxin": "PF00258_u",
        "CPR_NAD": "PF00175_u",
        "FMO": "PF00743_u",
        "FAD_Monoox": "PF01494_u",
        "Rieske": "PF00355_u",
        "ALDH": "PF00171_u",
        "GST_unique": "GST_unique",
        "FGH_Esterase": "PF00756_u",
        "XDH_unique": "XDH_unique",
        "Urate_Oxidase": "PF01014_u",
        "Allantoicase": "PF03561_u",
        "Urease": "PF00449_u",
        "Xan_Ur_Permease": "PF00860_u",
        "Purine_Cyt_Perm": "PF02133_u",
        "ABC_tran": "PF00005_u",
        "ABCG_Any_unique": "ABCG_Any_unique",
        "ABCG_Full_PDR": "ABCG_Full_PDR_unique",
        "ABCG_Half": "ABCG_Half_unique",
        "ABC_G_PF06422": "PF06422_u",
        "ABC_G_PF01061": "PF01061_u",
        "ABCB_MDR": "ABCB_MDR_unique",
        "MFS_1": "PF07690_u",
        "MFS_1_only": "MFS_1_only_unique",
        "MATE": "PF01554_u",
        # Module unions (strictly deduplicated)
        "MOD_Phase1_Oxidation": "MOD_Phase1_Oxidation_union",
        "MOD_Formaldehyde_GSH": "MOD_Phase1_Formaldehyde_GSH_union",
        "MOD_Purine_Catabolism": "MOD_Purine_Catabolism_union",
        "MOD_Purine_Transport": "MOD_Purine_Transport_union",
        "MOD_Efflux_ABC": "MOD_Efflux_ABC_union",
        "MOD_Efflux_MFS_MATE": "MOD_Efflux_MFS_MATE_union",
        # Negative controls (explicitly disclosed!)
        "Sugar_tr": "PF00083_u",
        "GH5_Cellulase": "PF00150_u",
        "GH28_Pectinase": "PF00295_u",
        "Cutinase": "PF01083_u",
        "Pkinase": "PF00069_u",
        "Zn2Cys6_TF": "PF00172_u",
        "Chitin_synth_2": "PF03142_u",
        "MOD_Housekeeping": "MOD_Control_Housekeeping_union",
        "MOD_Virulence_Nutrient": "MOD_Control_Virulence_Nutrient_union",
    }

    for short, raw_col in count_targets.items():
        df[f"Y_{short}"] = log2_per10k(df[raw_col].values, df["proteins"].values)

    # Ratios are already log2 ratios on deduplicated counts
    ratio_targets = [
        "CYP_vs_ABCG_union_log2ratio",
        "CYP_vs_ABCG_FullPDR_log2ratio",
        "CYP_vs_PF06422_log2ratio",
        "CYP_vs_PF01061_log2ratio",
        "CYP300_vs_ABCG_union_log2ratio",
        "MFS_vs_Sugar_log2ratio",
        "MFSonly_vs_Sugar_log2ratio",
    ]
    for rcol in ratio_targets:
        df[f"Y_{rcol}"] = df[rcol].astype(np.float64)

    # Save enriched analysis table for full clean-room reproducibility
    df.to_csv(os.path.join(_env.DATA_CURATED, "v2_analysis_master_256.csv"), index=False)

    # =========================================================================
    # STEP 1: NULL CALIBRATION SIMULATION (1,000 REPLICATES)
    # =========================================================================
    print("Running 1,000-replicate null calibration simulation...", flush=True)
    df_c1 = df[df["in_C1_clean_matched"] == 1].copy().reset_index(drop=True)
    df_c1_fungi = df_c1[df_c1["kingdom"] == "Fungi"].copy().reset_index(drop=True)
    sim_df = run_null_calibration_simulation(df_c1, df_c1_fungi)
    sim_df.to_csv(os.path.join(OUT_DIR, "v2_null_calibration_simulation.csv"), index=False)
    print("\n================ NULL CALIBRATION SIMULATION (Nominal alpha=0.05, 0.01) ================")
    print(sim_df.to_string(index=False))

    # =========================================================================
    # STEP 2: PRIMARY KINGDOM x HOST INTERACTION ACROSS COHORTS & RATIO DEFINITIONS
    # =========================================================================
    print("\nRunning primary Kingdom x Host interaction tests (Freedman-Lane B=10,000 + Wild Bootstrap)...", flush=True)
    cohorts = {
        "C1_Clean_PlantMatched": df[df["in_C1_clean_matched"] == 1].copy(),
        "C2_Fungi_vs_Phytophthora": df[df["in_C2_fungi_vs_phytophthora"] == 1].copy(),
        "C3_Strict_MX": df[df["in_C3_strict_mx"] == 1].copy(),
        "C4_v1_Broad": df[df["in_C4_v1_broad"] == 1].copy(),
        "C5_StrainConfirmed_MX": df[df["in_C5_strain_confirmed_mx"] == 1].copy(),
        "S_BUSCO80": df[(df["in_C1_clean_matched"] == 1) & (df["busco_pct"] >= 80.0)].copy(),
        "S_Drop_Thanatephorus": df[(df["in_C1_clean_matched"] == 1) & (df["species_complex_duplicate_flag"] == 0)].copy(),
        "S_PlantAssociated_Only": df[(df["in_C1_clean_matched"] == 1) & (df["plant_associated"] == 1)].copy(),
    }

    ml_vcv_p = os.path.join(PHYLO_DIR, "v21_ml_vcv_corr_256.parquet")
    nj_vcv_p = os.path.join(PHYLO_DIR, "v2_molecular_vcv_corr_256.parquet")
    vcv_mol = pd.read_parquet(ml_vcv_p if os.path.exists(ml_vcv_p) else nj_vcv_p)
    primary_tree_label = "IQ-TREE2_ML_256" if os.path.exists(ml_vcv_p) else "NJ_256"
    print(f"Primary phylogenetic covariance matrix: {primary_tree_label}", flush=True)

    inter_outcomes = [
        "Y_CYP_vs_ABCG_union_log2ratio",
        "Y_CYP_vs_ABCG_FullPDR_log2ratio",
        "Y_CYP_vs_PF06422_log2ratio",
        "Y_CYP_vs_PF01061_log2ratio",
        "Y_CYP300_vs_ABCG_union_log2ratio",
        "Y_CYP450",
        "Y_ABCG_Any_unique",
        "Y_ABCG_Full_PDR",
        "Y_MFS_1",
        "Y_Sugar_tr",
        "Y_MFS_vs_Sugar_log2ratio",
        "Y_MOD_Housekeeping",
    ]
    inter_rows = []
    for cname, dsub in cohorts.items():
        dsub_clean, dropped_s = drop_zero_info_singleton_clades(dsub, mode="interaction")
        X_f, X_r, tc, ci = build_design_interaction(dsub_clean)
        V_sub = vcv_mol.loc[dsub_clean["up_id"], dsub_clean["up_id"]].values
        for ycol in inter_outcomes:
            res = freedman_lane_and_wild_test(X_f, X_r, dsub_clean[ycol].values, tc, ci, B=B_PERM, seed=SEED)
            pgls = fit_pgls_pagel_lambda(X_f, dsub_clean[ycol].values, V_sub, tc)
            res.update({
                "cohort": cname,
                "outcome": ycol.replace("Y_", ""),
                "n_raw": len(dsub),
                "singleton_dropped": dropped_s,
                "n_fungi": int((dsub_clean["kingdom"] == "Fungi").sum()),
                "n_oomycota": int((dsub_clean["kingdom"] == "Stramenopila").sum()),
                "n_mx_fungi": int(((dsub_clean["kingdom"] == "Fungi") & (dsub_clean["mx_any"] == 1)).sum()),
                "n_mx_oomycota": int(((dsub_clean["kingdom"] == "Stramenopila") & (dsub_clean["mx_any"] == 1)).sum()),
                "pgls_lambda": pgls["lambda_ml"],
                "pgls_beta": pgls["beta_pgls"],
                "pgls_se": pgls["se_pgls"],
                "pgls_p": pgls["p_pgls"],
            })
            inter_rows.append(res)

    df_inter = pd.DataFrame(inter_rows)
    # Exploratory multiplicity diagnostic across the 12 interaction outcomes within each valid cohort
    df_inter["q_bh_exploratory_12outcomes"] = np.nan
    for cname in df_inter["cohort"].unique():
        m_c = (df_inter["cohort"] == cname) & df_inter["p_fl_hc3t"].notna()
        if m_c.sum() > 0:
            df_inter.loc[m_c, "q_bh_exploratory_12outcomes"] = bh_fdr(df_inter.loc[m_c, "p_fl_hc3t"].values)
    df_inter.to_csv(os.path.join(OUT_DIR, "v2_kingdom_interaction_results.csv"), index=False)

    print("\n================ PRIMARY KINGDOM x HOST INTERACTION: CYP_vs_ABCG_union_log2ratio ================")
    show_cols = ["cohort", "n", "beta", "ci_lo", "ci_hi", "f_hc3", "delta_r2", "p_hc3", "p_fl_hc3t", "p_fl_beta", "p_wild_hc3t", "pgls_lambda", "pgls_p"]
    print(df_inter[df_inter["outcome"] == "CYP_vs_ABCG_union_log2ratio"][show_cols].to_string(index=False))

    print("\n================ C1 INTERACTION ACROSS ALL RATIO & COMPONENT OUTCOMES ================")
    print(df_inter[df_inter["cohort"] == "C1_Clean_PlantMatched"][["outcome", "beta", "se_hc3", "delta_r2", "p_hc3", "p_fl_hc3t", "p_wild_hc3t", "pgls_p"]].to_string(index=False))

    # =========================================================================
    # STEP 3: STRATIFIED WITHIN-KINGDOM & PHYLUM CANDIDATE TESTS + FULL BH-FDR
    # =========================================================================
    print("\nRunning stratified candidate family/module tests + BH-FDR...", flush=True)
    # Pre-specified 20 deduplicated candidate detoxification/efflux families for family-level FDR
    fdr_candidate_families = [
        "CYP450", "CPR_Flavodoxin", "CPR_NAD", "FMO", "FAD_Monoox", "Rieske",
        "ALDH", "GST_unique", "FGH_Esterase",
        "XDH_unique", "Urate_Oxidase", "Allantoicase", "Urease",
        "Xan_Ur_Permease", "Purine_Cyt_Perm",
        "ABC_tran", "ABCG_Any_unique", "ABCB_MDR", "MFS_1", "MATE",
    ]
    extra_arch_and_controls = [
        "CYP450_Full300", "ABCG_Full_PDR", "ABCG_Half", "ABC_G_PF06422", "ABC_G_PF01061", "MFS_1_only",
        "MOD_Phase1_Oxidation", "MOD_Formaldehyde_GSH", "MOD_Purine_Catabolism",
        "MOD_Purine_Transport", "MOD_Efflux_ABC", "MOD_Efflux_MFS_MATE",
        "Sugar_tr", "GH5_Cellulase", "GH28_Pectinase", "Cutinase", "Pkinase", "Zn2Cys6_TF", "Chitin_synth_2",
        "MOD_Housekeeping", "MOD_Virulence_Nutrient",
        "CYP_vs_ABCG_union_log2ratio", "CYP_vs_ABCG_FullPDR_log2ratio",
        "MFS_vs_Sugar_log2ratio", "MFSonly_vs_Sugar_log2ratio",
    ]
    all_tested = fdr_candidate_families + extra_arch_and_controls

    strata = {
        "Fungi_C1_Clean": df[(df["in_C1_clean_matched"] == 1) & (df["kingdom"] == "Fungi")].copy(),
        "Fungi_C2_All": df[(df["in_C2_fungi_vs_phytophthora"] == 1) & (df["kingdom"] == "Fungi")].copy(),
        "Fungi_PlantAssoc_Only": df[(df["in_C1_clean_matched"] == 1) & (df["kingdom"] == "Fungi") & (df["plant_associated"] == 1)].copy(),
        "Fungi_Strict_MX": df[(df["in_C3_strict_mx"] == 1) & (df["kingdom"] == "Fungi")].copy(),
        "Fungi_StrainConfirmed": df[(df["in_C5_strain_confirmed_mx"] == 1) & (df["kingdom"] == "Fungi")].copy(),
        "Ascomycota_C1": df[(df["in_C1_clean_matched"] == 1) & (df["phylum"] == "Ascomycota")].copy(),
        "Basidiomycota_C1": df[(df["in_C1_clean_matched"] == 1) & (df["phylum"] == "Basidiomycota")].copy(),
        "Plant_Phytophthora_16": df[(df["oomycota_subgroup"] == "Plant_Phytophthora") & (df["mx_status_v1"] != "Ctrl_Nicotine")].copy(),
        "Plant_Oomycota_NonBiotroph_18": df[(df["oomycota_subgroup"].isin(["Plant_Phytophthora", "Plant_Pythiales_Aphanomyces"])) & (df["mx_status_v1"] != "Ctrl_Nicotine")].copy(),
    }

    strat_rows = []
    for sname, dsub in strata.items():
        dsub_clean, dropped_s = drop_zero_info_singleton_clades(dsub, mode="main")
        X_f, X_r, tc, ci = build_design_main(dsub_clean)
        V_sub = vcv_mol.loc[dsub_clean["up_id"], dsub_clean["up_id"]].values
        is_exact_oom = sname in ("Plant_Phytophthora_16", "Plant_Oomycota_NonBiotroph_18")
        for feat in all_tested:
            ycol = f"Y_{feat}"
            # Retain degenerate zero-residual features with conservative P=1.0 inside fixed-20 BH-FDR
            res = freedman_lane_and_wild_test(X_f, X_r, dsub_clean[ycol].values, tc, ci, B=B_PERM, seed=SEED + 3)
            if res["inference_status"] == "DEGENERATE_NO_RESIDUAL_VARIATION":
                pgls = {"lambda_ml": np.nan, "beta_pgls": 0.0, "p_pgls": 1.0}
            else:
                pgls = fit_pgls_pagel_lambda(X_f, dsub_clean[ycol].values, V_sub, tc)
            row = {
                "stratum": sname,
                "feature": feat,
                "inference_status": res["inference_status"],
                "max_leverage": round(float(res["max_leverage"]), 6),
                "singleton_dropped": dropped_s,
                "is_fdr_candidate_20": int(feat in fdr_candidate_families),
                "n": len(dsub_clean),
                "n_raw": len(dsub),
                "n_mx": int(dsub_clean["mx_any"].sum()),
                "mx_median_raw": float(dsub_clean.loc[dsub_clean["mx_any"] == 1, count_targets[feat]].median()) if feat in count_targets else float(dsub_clean.loc[dsub_clean["mx_any"] == 1, feat].median()),
                "nonmx_median_raw": float(dsub_clean.loc[dsub_clean["mx_any"] == 0, count_targets[feat]].median()) if feat in count_targets else float(dsub_clean.loc[dsub_clean["mx_any"] == 0, feat].median()),
                "beta": res["beta"],
                "se_hc3": res["se_hc3"],
                "ci_lo": res["ci_lo"],
                "ci_hi": res["ci_hi"],
                "t_hc3": res["t_hc3"],
                "delta_r2": res["delta_r2"],
                "p_hc3": res["p_hc3"],
                "p_fl_hc3t": res["p_fl_hc3t"],
                "p_fl_beta": res["p_fl_beta"],
                "p_wild_hc3t": res["p_wild_hc3t"],
                "pgls_lambda": pgls["lambda_ml"],
                "pgls_beta": pgls["beta_pgls"],
                "pgls_p": pgls["p_pgls"],
                "p_exact_enum_hc3t": np.nan,
                "p_exact_enum_beta": np.nan,
                "n_exact_combos": np.nan,
            }
            if is_exact_oom:
                ex = exact_single_clade_enumeration(dsub_clean, ycol)
                row["p_exact_enum_hc3t"] = ex["p_exact_enum_hc3t"]
                row["p_exact_enum_beta"] = ex["p_exact_enum_beta"]
                row["n_exact_combos"] = ex["n_exact_combinations"]
            strat_rows.append(row)

    df_strat = pd.DataFrame(strat_rows)
    # Compute BH-FDR q-values strictly within each stratum across the 20 pre-specified candidate families!
    df_strat["q_bh_fl_hc3t"] = np.nan
    df_strat["q_bh_wild_hc3t"] = np.nan
    df_strat["q_bh_hc3"] = np.nan
    df_strat["q_bh_exact_hc3t"] = np.nan
    for sname in df_strat["stratum"].unique():
        mask = (df_strat["stratum"] == sname) & (df_strat["is_fdr_candidate_20"] == 1)
        if mask.sum() > 0:
            df_strat.loc[mask, "q_bh_fl_hc3t"] = bh_fdr(df_strat.loc[mask, "p_fl_hc3t"].values)
            df_strat.loc[mask, "q_bh_wild_hc3t"] = bh_fdr(df_strat.loc[mask, "p_wild_hc3t"].values)
            df_strat.loc[mask, "q_bh_hc3"] = bh_fdr(df_strat.loc[mask, "p_hc3"].values)
            if df_strat.loc[mask, "p_exact_enum_hc3t"].notna().all():
                df_strat.loc[mask, "q_bh_exact_hc3t"] = bh_fdr(df_strat.loc[mask, "p_exact_enum_hc3t"].values)

    df_strat.to_csv(os.path.join(OUT_DIR, "v2_stratified_candidate_results.csv"), index=False)

    key_show = [
        "CYP450", "CYP450_Full300", "ALDH", "GST_unique", "Urate_Oxidase", "Urease",
        "ABCG_Any_unique", "ABCG_Full_PDR", "MFS_1", "MFS_1_only", "MATE",
        "Sugar_tr", "MFS_vs_Sugar_log2ratio", "MFSonly_vs_Sugar_log2ratio",
        "CYP_vs_ABCG_union_log2ratio", "MOD_Housekeeping",
    ]
    sub_f = df_strat[(df_strat["stratum"] == "Fungi_C1_Clean") & (df_strat["feature"].isin(key_show))]
    n_fungi_c1 = int(sub_f["n"].iloc[0])
    print(f"\n================ FUNGI (C1 Clean, n={n_fungi_c1}) KEY CANDIDATES + CONTROLS + BH-FDR ================")
    print(sub_f[["feature", "beta", "ci_lo", "ci_hi", "p_fl_hc3t", "q_bh_fl_hc3t", "p_wild_hc3t", "pgls_p"]].to_string(index=False))

    print("\n================ PLANT PHYTOPHTHORA (n=16, Exact 560-Combo Enumeration) ================")
    sub_p = df_strat[(df_strat["stratum"] == "Plant_Phytophthora_16") & (df_strat["feature"].isin(key_show))]
    print(sub_p[["feature", "beta", "ci_lo", "ci_hi", "p_exact_enum_hc3t", "q_bh_exact_hc3t", "p_fl_hc3t", "pgls_p"]].to_string(index=False))

    # =========================================================================
    # STEP 4: LEAVE-ONE-CLADE-OUT (LOCO) JACKKNIFE ON C1 INTERACTION & FUNGI
    # =========================================================================
    loco_rows = []
    for drop_cl in sorted(df_c1["clade"].unique()):
        d_loco = df_c1[df_c1["clade"] != drop_cl].copy().reset_index(drop=True)
        # Interaction only defined when Oomycota remains in cohort
        if drop_cl != "Oomycota":
            Xf, Xr, tc, ci = build_design_interaction(d_loco)
            ri = freedman_lane_and_wild_test(Xf, Xr, d_loco["Y_CYP_vs_ABCG_union_log2ratio"].values, tc, ci, B=5000, seed=SEED + 11)
            loco_rows.append({
                "dropped_clade": drop_cl,
                "test": "Kingdom_x_MX_CYP_vs_ABCG",
                "n": len(d_loco),
                "beta": ri["beta"],
                "se_hc3": ri["se_hc3"],
                "p_hc3": ri["p_hc3"],
                "p_fl_hc3t": ri["p_fl_hc3t"],
                "p_wild_hc3t": ri["p_wild_hc3t"],
            })
        # Also Fungal CYP450 LOCO
        d_floco = d_loco[d_loco["kingdom"] == "Fungi"].copy().reset_index(drop=True)
        Xf2, Xr2, tc2, ci2 = build_design_main(d_floco)
        rf = freedman_lane_and_wild_test(Xf2, Xr2, d_floco["Y_CYP450"].values, tc2, ci2, B=5000, seed=SEED + 12)
        loco_rows.append({
            "dropped_clade": drop_cl,
            "test": "Fungi_CYP450_Main",
            "n": len(d_floco),
            "beta": rf["beta"],
            "se_hc3": rf["se_hc3"],
            "p_hc3": rf["p_hc3"],
            "p_fl_hc3t": rf["p_fl_hc3t"],
            "p_wild_hc3t": rf["p_wild_hc3t"],
        })
    df_loco = pd.DataFrame(loco_rows)
    df_loco.to_csv(os.path.join(OUT_DIR, "v2_loco_jackknife.csv"), index=False)

    # =========================================================================
    # STEP 5: NEGATIVE-BINOMIAL GLM ON RAW UNIQUE-PROTEIN COUNTS
    # =========================================================================
    nb_rows = []
    for sname, dsub in [("Fungi_C1_Clean", df_c1_fungi), ("Plant_Phytophthora_16", strata["Plant_Phytophthora_16"])]:
        for feat in ("CYP450", "ABCG_Any_unique", "ABCG_Full_PDR", "ALDH", "Urate_Oxidase", "MFS_1", "Sugar_tr", "MATE"):
            raw_c = count_targets[feat]
            y_int = dsub[raw_c].values.astype(np.float64)
            offset = np.log(dsub["proteins"].values.astype(np.float64) / 10000.0)
            clades = sorted(dsub["clade"].unique())
            X_cols = [dsub["mx_any"].values.astype(np.float64), dsub["busco_pct"].values.astype(np.float64)]
            for cl in clades:
                X_cols.append((dsub["clade"] == cl).values.astype(np.float64))
            X_nb = np.column_stack(X_cols)
            try:
                glm = sm.GLM(y_int, X_nb, family=sm.families.NegativeBinomial(alpha=0.15), offset=offset)
                fit = glm.fit(cov_type="HC3", maxiter=100)
                nb_rows.append({
                    "stratum": sname,
                    "feature": feat,
                    "log_irr_mx": float(fit.params[0]),
                    "irr_mx": float(np.exp(fit.params[0])),
                    "se_hc3": float(fit.bse[0]),
                    "p_nb_hc3": float(fit.pvalues[0]),
                })
            except Exception as exc:
                nb_rows.append({"stratum": sname, "feature": feat, "log_irr_mx": np.nan, "irr_mx": np.nan, "se_hc3": np.nan, "p_nb_hc3": np.nan})
    df_nb = pd.DataFrame(nb_rows)
    df_nb.to_csv(os.path.join(OUT_DIR, "v2_nb_glm_sensitivity.csv"), index=False)

    # =========================================================================
    # STEP 6: PHYLOGENETIC ANCESTRAL-STATE BRANCH SHIFT ANALYSIS
    # =========================================================================
    print("\nRunning ML Brownian ancestral-state terminal-branch shift analysis...", flush=True)
    ml_tree_p = os.path.join(PHYLO_DIR, "v21_ml_tree_256_rooted.nwk")
    nj_tree_p = os.path.join(PHYLO_DIR, "v2_molecular_tree_256.nwk")
    tree = Phylo.read(ml_tree_p if os.path.exists(ml_tree_p) else nj_tree_p, "newick")
    br_traits = [
        "Y_CYP_vs_ABCG_union_log2ratio",
        "Y_CYP_vs_ABCG_FullPDR_log2ratio",
        "Y_CYP450",
        "Y_ABCG_Any_unique",
        "Y_ABCG_Full_PDR",
        "Y_MFS_1",
        "Y_Sugar_tr",
        "Y_MOD_Housekeeping",
    ]
    df_branch, df_sp_branch = phylogenetic_branch_shift_analysis(tree, df, br_traits)
    df_branch.to_csv(os.path.join(OUT_DIR, "v2_phylogenetic_branch_shifts.csv"), index=False)
    df_sp_branch.to_csv(os.path.join(OUT_DIR, "v2_species_branch_shifts_c1.csv"), index=False)
    print("\n================ PHYLOGENETIC TERMINAL-BRANCH EVOLUTIONARY SHIFTS ================")
    print(df_branch[df_branch["trait"].isin(["Y_CYP_vs_ABCG_union_log2ratio", "Y_CYP450", "Y_ABCG_Any_unique", "Y_MOD_Housekeeping"])].to_string(index=False))

    # =========================================================================
    # STEP 7: TROPHIC GUILD BENCHMARK (CLEANLY SEPARATING AQUATIC/ANIMAL OOMYCOTA!)
    # =========================================================================
    # Explicitly separates ALL 260 proteomes into clean mutually exclusive biological guilds
    def assign_guild_table(r):
        if r["mx_status_v1"] == "Ctrl_Nicotine":
            return f"Ctrl_Nicotine ({r['kingdom']})"
        if r["clade"] == "Pucciniales_BiotrophBench":
            return "Fungi: Obligate Biotroph (Pucciniales)"
        if r["kingdom"] == "Stramenopila":
            if r["oomycota_subgroup"] == "Plant_Phytophthora" and r["mx_any"] == 1:
                return "Oomycota: MX Plant Hemibiotroph (Phytophthora)"
            if r["oomycota_subgroup"] == "Plant_Phytophthora":
                return "Oomycota: Non-MX Plant Hemibiotroph (Phytophthora)"
            if r["oomycota_subgroup"] == "Plant_Pythiales_Aphanomyces":
                return "Oomycota: Non-MX Plant Necrotroph/Root (Pythiales/Aph.)"
            if r["oomycota_subgroup"] == "Obligate_Biotroph_Oomycota":
                return "Oomycota: Obligate Biotroph (Downy Mildew / Albugo)"
            return "Oomycota: Aquatic / Animal / Mycoparasite (Non-Plant)"
        # Fungi non-biotroph
        if r["accepted_species"] == "Ceratobasidium theobromae":
            return "Fungi: MX Fastidious Xylem Biotroph (C. theobromae)"
        if r["mx_any"] == 1:
            return "Fungi: MX Hemibiotroph / Necrotroph / Endophyte"
        if r["ambiguous_boundary"] == 1:
            return "Fungi: Ambiguous Host-Boundary Complex"
        if r["plant_associated"] == 1:
            return "Fungi: Non-MX Plant Pathogen / Symbiont"
        return "Fungi: Non-MX Wood / Litter Saprotroph"

    df["table2_guild"] = df.apply(assign_guild_table, axis=1)
    guild_rows = []
    for gname, g in df.groupby("table2_guild", sort=True):
        guild_rows.append({
            "guild": gname,
            "n": len(g),
            "median_proteins": int(g["proteins"].median()),
            "median_CYP450": round(float(g["PF00067_u"].median()), 1),
            "iqr_CYP450": f"{g['PF00067_u'].quantile(0.25):.1f}-{g['PF00067_u'].quantile(0.75):.1f}",
            "median_ABCG_Any": round(float(g["ABCG_Any_unique"].median()), 1),
            "median_ABCG_FullPDR": round(float(g["ABCG_Full_PDR_unique"].median()), 1),
            "median_MFS_1": round(float(g["PF07690_u"].median()), 1),
            "median_Sugar_tr": round(float(g["PF00083_u"].median()), 1),
            "median_UOX": round(float(g["PF01014_u"].median()), 1),
            "median_CYP_vs_ABCG_log2": round(float(g["CYP_vs_ABCG_union_log2ratio"].median()), 3),
        })
    df_guild = pd.DataFrame(guild_rows)
    assert df_guild["n"].sum() == 256, f"Guild table sum != 256: {df_guild['n'].sum()}"
    df_guild.to_csv(os.path.join(OUT_DIR, "v2_trophic_guild_summary_256.csv"), index=False)
    print("\n================ VERIFIED TROPHIC GUILD TABLE (Sum = 256 Pfam-Annotated Proteomes EXACT) ================")
    print(df_guild.to_string(index=False))

    # =========================================================================
    # STEP 8: RE-ENGINEERED HC3 UNBIASED PROTEOME-WIDE PFAM SCREEN + BH-FDR
    # (Unclipped leverage guard 1-1e-6, zero-residual detection
    #  SSE <= 1e-18 -> DEGENERATE_NO_RESIDUAL_VARIATION with conservative P=1.0
    #  inside fixed 5,449-domain BH-FDR, and stable (p_hc3, pfam) tie-breaking!)
    # =========================================================================
    print(f"\nRunning HC3-consistent unbiased proteome-wide Pfam screen (Fungi C1, n={len(df_c1_fungi)})...", flush=True)
    pmat = pd.read_parquet(PFAM_MAT_PATH)
    if "up_id" in pmat.columns:
        pmat = pmat.set_index("up_id")
    pmat_f = pmat.loc[df_c1_fungi["up_id"]]
    prots_f = df_c1_fungi["proteins"].values.astype(np.float64)
    Xf_sc, Xr_sc, tc_sc, _ = build_design_main(df_c1_fungi)

    # Precompute UNCLIPPED OLS+HC3 projection once for ultra-fast scan of all ~5,449 Pfams
    n_f, k_f = Xf_sc.shape
    XtX_inv = np.linalg.pinv(Xf_sc.T @ Xf_sc)
    A_sc = XtX_inv @ Xf_sc.T
    c_sc = A_sc[tc_sc, :]
    h_sc = np.sum((Xf_sc @ XtX_inv) * Xf_sc, axis=1)
    max_h_sc = float(np.max(h_sc))
    unit_lev_sc = max_h_sc >= (1.0 - 1e-6)
    c_hc3_sq_sc = None if unit_lev_sc else (c_sc / (1.0 - h_sc)) ** 2
    M_sc = np.eye(n_f) - Xf_sc @ A_sc
    df_res_sc = n_f - k_f

    screen_rows = []
    mx_mask_f = (df_c1_fungi["mx_any"] == 1).values
    for pf in pmat_f.columns:
        vals = pmat_f[pf].values.astype(np.float64)
        if np.mean(vals > 0) < 0.20 or np.std(vals) < 1e-9:
            continue
        y_pf = log2_per10k(vals, prots_f)
        b = float(c_sc @ y_pf)
        res = M_sc @ y_pf
        sse = float(np.dot(res, res))
        if sse <= 1e-18:
            status = "DEGENERATE_NO_RESIDUAL_VARIATION"
            b_out, se_out, t_out, p_out = 0.0, np.nan, np.nan, 1.0
        elif unit_lev_sc:
            status = "NOT_ESTIMABLE_UNIT_LEVERAGE"
            b_out, se_out, t_out, p_out = b, np.nan, np.nan, np.nan
        else:
            status = "VALID"
            se_out = float(np.sqrt(max(float(c_hc3_sq_sc @ (res ** 2)), 1e-18)))
            t_out = b / se_out
            p_out = float(2.0 * stats.t.sf(abs(t_out), df=df_res_sc))
            b_out = b
        screen_rows.append({
            "pfam": pf,
            "inference_status": status,
            "sse": sse,
            "beta_hc3": b_out,
            "se_hc3": se_out,
            "t_hc3": t_out,
            "p_hc3": p_out,
            "mx_median": float(np.median(vals[mx_mask_f])),
            "nonmx_median": float(np.median(vals[~mx_mask_f])),
            "prevalence_pct": round(100.0 * float(np.mean(vals > 0)), 1),
        })
    df_scr = pd.DataFrame(screen_rows)
    df_scr["q_bh_hc3"] = bh_fdr(df_scr["p_hc3"].values)
    df_scr = df_scr.sort_values(["p_hc3", "pfam"], ascending=[True, True], kind="mergesort").reset_index(drop=True)
    df_scr["rank_p"] = np.arange(1, len(df_scr) + 1)
    df_scr.to_csv(os.path.join(OUT_DIR, "v2_proteome_wide_hc3_screen_fungi.csv"), index=False)

    n_fdr05 = int((df_scr["q_bh_hc3"] < 0.05).sum())
    n_fdr10 = int((df_scr["q_bh_hc3"] < 0.10).sum())
    n_deg_sc = int((df_scr["inference_status"] == "DEGENERATE_NO_RESIDUAL_VARIATION").sum())
    print(f"Tested {len(df_scr)} Pfams with unclipped HC3 SEs | Degenerate zero-residual (P=1.0): {n_deg_sc} | FDR q < 0.05: {n_fdr05} | FDR q < 0.10: {n_fdr10}")
    print("Top 15 proteome-wide HC3 hits:")
    print(df_scr.head(15).to_string(index=False))
    if "PF07519" in df_scr["pfam"].values:
        print("\nTannase (PF07519) in HC3 proteome-wide screen:")
        print(df_scr[df_scr["pfam"] == "PF07519"].to_string(index=False))

    print(f"\nAll Stage 4 calibrated statistics written -> {OUT_DIR}")


if __name__ == "__main__":
    main()
