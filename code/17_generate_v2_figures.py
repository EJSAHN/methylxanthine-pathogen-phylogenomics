"""
Generate four publication-grade vector PDF (<= 6.50 in, base label text >= 6.0 pt)
and 300 DPI PNG figures directly from saved CSV outputs.
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.collections import PathCollection
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.text import Text

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "mathtext.default": "regular",
    "font.size": 7.5,
    "axes.titlesize": 8.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.4,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

STATS_DIR = os.path.join(_env.RESULTS_DIR, "v2_stats")
STRUCT_DIR = os.path.join(_env.RESULTS_DIR, "v2_structure_selection")
GEO_DIR = os.path.join(_env.RESULTS_DIR, "v2_geo")
FIG_DIR = _env.FIGURES_DIR
os.makedirs(FIG_DIR, exist_ok=True)

C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_TEAL = "#009E73"
C_AMBER = "#E69F00"
C_PURP = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#666666"
C_DARK = "#222222"


def assert_figure_quality(fig, stem: str, min_font_pt: float = 6.0):
    """Verify before saving that every visible base Text artist is >= 6.0 pt and no scatter points are clipped."""
    fig.canvas.draw()
    small_texts = []
    for t in fig.findobj(Text):
        s = t.get_text().strip()
        if not s or not t.get_visible():
            continue
        fs = float(t.get_fontsize())
        if fs < min_font_pt - 1e-6:
            small_texts.append((fs, s[:40]))
    assert not small_texts, f"{stem}: base text below {min_font_pt} pt found: {small_texts[:10]}"

    clipped = []
    for ai, ax in enumerate(fig.axes):
        if ax.get_label() == "<colorbar>":
            continue
        xlo, xhi = ax.get_xlim()
        ylo, yhi = ax.get_ylim()
        x_min_lim, x_max_lim = min(xlo, xhi), max(xlo, xhi)
        y_min_lim, y_max_lim = min(ylo, yhi), max(ylo, yhi)
        for coll in ax.collections:
            if not isinstance(coll, PathCollection):
                continue
            offs = coll.get_offsets()
            if offs is None or len(offs) == 0:
                continue
            arr = np.asarray(offs, dtype=float)
            valid = np.isfinite(arr[:, 0]) & np.isfinite(arr[:, 1])
            arr = arr[valid]
            if len(arr) == 0:
                continue
            out_x = (arr[:, 0] < x_min_lim - 1e-9) | (arr[:, 0] > x_max_lim + 1e-9)
            out_y = (arr[:, 1] < y_min_lim - 1e-9) | (arr[:, 1] > y_max_lim + 1e-9)
            n_out = int((out_x | out_y).sum())
            if n_out > 0:
                bad_pts = arr[out_x | out_y][:3].tolist()
                clipped.append(
                    f"ax{ai} ({ax.get_title() or 'untitled'}): {n_out} pts outside "
                    f"x=[{x_min_lim:.3f},{x_max_lim:.3f}], y=[{y_min_lim:.3f},{y_max_lim:.3f}], e.g. {bad_pts}"
                )
    assert not clipped, f"{stem}: clipped scatter points detected: {clipped}"


def save_fig(fig, stem: str, max_width_in: float = 6.50, min_font_pt: float = 6.0):
    assert_figure_quality(fig, stem, min_font_pt=min_font_pt)
    pdf_p = os.path.join(FIG_DIR, f"{stem}.pdf")
    png_p = os.path.join(FIG_DIR, f"{stem}.png")
    fig.savefig(pdf_p, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    dim_note = ""
    try:
        import fitz
        with fitz.open(pdf_p) as doc_p:
            rect = doc_p[0].rect
            w_in, h_in = rect.width / 72.0, rect.height / 72.0
            mixed_bold = []
            for blk in doc_p[0].get_text("dict")["blocks"]:
                if blk["type"] != 0:
                    continue
                for ln in blk["lines"]:
                    spans = [(sp["text"], sp["font"]) for sp in ln["spans"] if sp["text"].strip()]
                    if not spans:
                        continue
                    fonts = {sp[1] for sp in spans}
                    if any("Bold" in f for f in fonts) and any("Bold" not in f for f in fonts):
                        mixed_bold.append(("".join(sp[0] for sp in spans), sorted(fonts)))
        dim_note = f" ({w_in:.3f} x {h_in:.3f} in)"
        assert w_in <= max_width_in, (
            f"Figure {stem}.pdf width {w_in:.3f} in exceeds {max_width_in:.2f} in cross-OS cap"
        )
        assert not mixed_bold, f"Figure {stem}.pdf has mixed bold/non-bold spans: {mixed_bold[:5]}"
    except ImportError:
        if os.environ.get("AUDIT_STRICT", "0") == "1":
            raise RuntimeError("PyMuPDF (fitz) is required for PDF width and font-weight verification.")
        dim_note = " [WIDTH CHECK SKIPPED: PyMuPDF not installed]"
    print(f"Saved {stem}.pdf{dim_note} & .png (base labels >= {min_font_pt:.1f} pt, 0 clipped, bold-harmonized)", flush=True)


def map_guild(r):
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
    if r["accepted_species"] == "Ceratobasidium theobromae":
        return "Fungi: MX Fastidious Xylem Biotroph (C. theobromae)"
    if r["mx_any"] == 1:
        return "Fungi: MX Hemibiotroph / Necrotroph / Endophyte"
    if r["ambiguous_boundary"] == 1:
        return "Fungi: Ambiguous Host-Boundary Complex"
    if r["plant_associated"] == 1:
        return "Fungi: Non-MX Plant Pathogen / Symbiont"
    return "Fungi: Non-MX Wood / Litter Saprotroph"


# =============================================================================
# FIGURE 1: Clade-FE vs. ML Phylogenetic Control & Observed Kingdom Phase Space
# =============================================================================
def build_figure_1():
    df_m = pd.read_csv(os.path.join(_env.DATA_CURATED, "v2_analysis_master_256.csv"))
    df_st = pd.read_csv(os.path.join(STATS_DIR, "v2_stratified_candidate_results.csv"))
    df_ou = pd.read_csv(os.path.join(STATS_DIR, "v2_pgls_standard_and_ou.csv"))
    df_g = pd.read_csv(os.path.join(STATS_DIR, "v2_trophic_guild_summary_256.csv")).set_index("guild")

    f_c1 = df_st[df_st["stratum"] == "Fungi_C1_Clean"].set_index("feature")
    f_ou = df_ou[df_ou["model"] == "Fungi_C1_NoRedundantClade"].set_index("feature")
    n_fc1 = int(f_c1.loc["CYP450", "n"])

    feat_order = [
        ("MATE", "MATE efflux (PF01554)", "Y_MATE", True),
        ("Urate_Oxidase", "Urate oxidase (PF01014)", "Y_Urate_Oxidase", True),
        ("CYP450", "Cytochrome P450 (PF00067)", "Y_CYP450", True),
        ("ALDH", "Aldehyde DH (PF00171)", "Y_ALDH", True),
        ("MFS_1", "MFS efflux (PF07690)", "Y_MFS_1", True),
        ("Sugar_tr", "Sugar MFS ctrl (PF00083)", "Y_Sugar_tr", False),
        ("ABCG_Any_unique", "ABC-G union (dedup.)", "Y_ABCG_Any_unique", True),
        ("ABCG_Full_PDR", "PDR-like proxy (≥900 aa)", "Y_ABCG_Full_PDR", False),
        ("MOD_Housekeeping", "Housekeeping ctrl (8)", "Y_MOD_Housekeeping", False),
    ]

    fig = plt.figure(figsize=(6.10, 7.25))
    gs = gridspec.GridSpec(2, 1, height_ratios=[0.96, 1.18], hspace=0.30)

    # Panel A: Fungi Clade-FE vs ML PGLS
    ax1 = fig.add_subplot(gs[0, 0])
    y_pos = np.arange(len(feat_order))[::-1]
    ax1.axvline(0.0, color="#888888", lw=0.85, ls="--", zorder=1)

    for yi, (fkey, label, oukey, is_fdr) in zip(y_pos, feat_order):
        r = f_c1.loc[fkey]
        b, lo, hi = float(r["beta"]), float(r["ci_lo"]), float(r["ci_hi"])
        p_fl = float(r["p_fl_hc3t"])
        q_bh = float(r["q_bh_fl_hc3t"]) if pd.notna(r["q_bh_fl_hc3t"]) else np.nan
        col = C_AMBER if fkey == "Sugar_tr" else (C_GRAY if fkey == "MOD_Housekeeping" else C_BLUE)

        ax1.errorbar(b, yi + 0.21, xerr=[[b - lo], [hi - b]], fmt="o", color=col,
                     ecolor=col, elinewidth=1.15, capsize=2.2, markersize=4.4, zorder=4)
        if is_fdr and pd.notna(q_bh):
            if q_bh < 0.05:
                ax1.text(hi + 0.025, yi + 0.21, rf"$\mathbfit{{q}}$={q_bh:.3f}*", va="center", ha="left", fontsize=6.4, fontweight="bold", color=col)
            elif p_fl < 0.05:
                ax1.text(hi + 0.025, yi + 0.21, rf"$\it{{q}}$={q_bh:.2f}", va="center", ha="left", fontsize=6.2, color=col)
        elif p_fl < 0.05:
            ax1.text(hi + 0.025, yi + 0.21, rf"$\mathbfit{{P}}$={p_fl:.3f} (ctrl)", va="center", ha="left", fontsize=6.4, fontweight="bold", color=col)

        if oukey and oukey in f_ou.index:
            ro = f_ou.loc[oukey]
            bl, sel, pl = float(ro["beta_lam"]), float(ro["se_lam"]), float(ro["p_lam"])
            bo, seo, po = float(ro["beta_ou"]), float(ro["se_ou"]), float(ro["p_ou"])
            daic = float(ro["delta_aic_ou_minus_lam"])
            ax1.errorbar(bl, yi - 0.02, xerr=[[1.96 * sel], [1.96 * sel]], fmt="^", color=C_TEAL,
                         mfc="white" if pl >= 0.05 else C_TEAL, ecolor=C_TEAL, elinewidth=1.0,
                         capsize=2.0, markersize=4.0, zorder=5)
            ax1.errorbar(bo, yi - 0.25, xerr=[[1.96 * seo], [1.96 * seo]], fmt="s", color=C_VERM,
                         mfc="white" if po >= 0.05 else C_VERM, ecolor=C_VERM, elinewidth=1.0,
                         capsize=2.0, markersize=3.7, zorder=5)
            if fkey == "MATE":
                ax1.text(max(bl + 1.96 * sel, bo + 1.96 * seo) + 0.025, yi - 0.14,
                         rf"λ $\it{{P}}$={pl:.2f} (ΔAIC={daic:.1f}); OU $\it{{P}}$={po:.4f}",
                         va="center", ha="left", fontsize=6.1, color=C_DARK)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([x[1] for x in feat_order], fontsize=6.7)
    ax1.set_xlim(-0.34, 1.06)
    ax1.set_ylim(-0.60, len(feat_order) - 0.30)
    ax1.set_xlabel(r"MX vs. Non-MX $\log_2$ effect size (95% CI)", fontsize=7.4)
    ax1.set_title(rf"A  Fungi (Primary, $\mathbfit{{n}}$ = {n_fc1}): Clade-FE vs. ML Phylogenetic Control", loc="left", fontsize=8.0, pad=26)
    leg_a = [
        Line2D([0], [0], marker="o", color=C_BLUE, lw=1.1, ms=4.2, label=r"Clade-FE (*$\it{q}$ < 0.05)"),
        Line2D([0], [0], marker="o", color=C_AMBER, lw=1.1, ms=4.2, label="Sugar transporter control"),
        Line2D([0], [0], marker="^", color=C_TEAL, mfc="white", lw=1.0, ms=4.0, label="ML λ-PGLS (better AIC)"),
        Line2D([0], [0], marker="s", color=C_VERM, mfc=C_VERM, lw=1.0, ms=3.7, label=r"ML OU-PGLS (filled $\it{P}$ < 0.05)"),
    ]
    ax1.legend(handles=leg_a, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2,
               frameon=True, framealpha=0.95, edgecolor="#DDDDDD", fontsize=6.2,
               columnspacing=0.9, handletextpad=0.4, borderpad=0.3)

    # Panel B: Full 256-proteome kingdom phase space
    ax2 = fig.add_subplot(gs[1, 0])
    df_m["g_lbl"] = df_m.apply(map_guild, axis=1)
    guild_styles = [
        ("Fungi: Non-MX Plant Pathogen / Symbiont", "#9ECAE1", "o", 18, 0.55, "Fungi Non-MX plant"),
        ("Fungi: Non-MX Wood / Litter Saprotroph", "#BDD7E7", "^", 16, 0.52, "Fungi Non-MX saprotroph"),
        ("Fungi: Ambiguous Host-Boundary Complex", "#C6DBEF", "o", 16, 0.48, "Fungi ambiguous complex"),
        ("Fungi: Obligate Biotroph (Pucciniales)", "#999999", "D", 23, 0.80, "Fungi obligate rusts"),
        ("Fungi: MX Hemibiotroph / Necrotroph / Endophyte", C_BLUE, "o", 42, 0.95, "Fungi MX hemibiotroph/endo."),
        ("Fungi: MX Fastidious Xylem Biotroph (C. theobromae)", C_BLUE, "s", 46, 0.98, r"Fungi MX $\it{C.\ theobromae}$"),
        ("Oomycota: Non-MX Plant Hemibiotroph (Phytophthora)", "#FDBE85", "o", 26, 0.82, r"$\it{Phytophthora}$ Non-MX"),
        ("Oomycota: Non-MX Plant Necrotroph/Root (Pythiales/Aph.)", "#FDD0A2", "v", 25, 0.82, "Oomycota Pythiales/Aph."),
        ("Oomycota: Aquatic / Animal / Mycoparasite (Non-Plant)", "#CC79A7", "P", 25, 0.74, "Oomycota aquatic/animal"),
        ("Oomycota: Obligate Biotroph (Downy Mildew / Albugo)", "#636363", "D", 23, 0.80, "Oomycota obligate biotroph"),
        ("Oomycota: MX Plant Hemibiotroph (Phytophthora)", C_VERM, "o", 50, 0.98, r"$\it{Phytophthora}$ MX cacao"),
    ]
    xr = np.linspace(0.0, 6.4, 60)
    ax2.plot(xr, xr, ls=":", color="#AAAAAA", lw=0.9, zorder=1)
    ax2.text(0.45, 0.95, "1:1 parity", rotation=30, fontsize=6.4, color="#666666")

    for gkey, col, mk, sz, alp, lbl_base in guild_styles:
        sub = df_m[df_m["g_lbl"] == gkey]
        if sub.empty:
            continue
        ec = "#111111" if ("MX " in gkey) else "none"
        lw = 0.7 if ("MX " in gkey) else 0.0
        z = 6 if ("MX " in gkey) else 3
        ax2.scatter(sub["Y_ABCG_Any_unique"], sub["Y_CYP450"], c=col, marker=mk, s=sz,
                    alpha=alp, edgecolors=ec, linewidths=lw, label=rf"{lbl_base} ($\it{{n}}$={len(sub)})", zorder=z)

    nic = df_m[df_m["mx_status_v1"] == "Ctrl_Nicotine"]
    ax2.scatter(nic["Y_ABCG_Any_unique"], nic["Y_CYP450"], c=C_TEAL, marker="*", s=76,
                edgecolors="#111111", linewidths=0.5, label=rf"Nicotine ctrl ($\it{{n}}$={len(nic)})", zorder=7)

    f_lo = float(df_g.loc["Fungi: Non-MX Plant Pathogen / Symbiont", "median_CYP_vs_ABCG_log2"])
    f_hi = float(df_g.loc["Fungi: MX Hemibiotroph / Necrotroph / Endophyte", "median_CYP_vs_ABCG_log2"])
    p_hi = float(df_g.loc["Oomycota: Non-MX Plant Hemibiotroph (Phytophthora)", "median_CYP_vs_ABCG_log2"])
    p_lo = float(df_g.loc["Oomycota: MX Plant Hemibiotroph (Phytophthora)", "median_CYP_vs_ABCG_log2"])

    # Place both regime callout boxes in dedicated upper white space (y = 8.4..9.75)
    ax2.annotate(
        f"Fungi: CYP450-rich\n(CYP/ABC-G +{f_lo:.1f} to +{f_hi:.1f} " + r"$\mathbf{log_2}$)",
        xy=(2.75, 7.62), xytext=(-0.15, 9.62),
        fontsize=6.3, color=C_BLUE, fontweight="bold", ha="left", va="top",
        bbox=dict(boxstyle="round,pad=0.24", fc="#F0F7FC", ec=C_BLUE, lw=0.6),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.85, connectionstyle="arc3,rad=-0.10"),
    )
    ax2.annotate(
        r"Plant $\mathbfit{Phytophthora}$: ABC-G-rich" + f"\n({p_hi:.1f} to {p_lo:.1f} " + r"$\mathbf{log_2}$)",
        xy=(5.55, 4.35), xytext=(4.32, 9.62),
        fontsize=6.3, color=C_VERM, fontweight="bold", ha="left", va="top",
        bbox=dict(boxstyle="round,pad=0.24", fc="#FFF5EE", ec=C_VERM, lw=0.6),
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.85),
    )

    ax2.set_xlabel(r"Deduplicated ABC-G proteins ($\log_2$ per 10,000)", fontsize=7.4)
    ax2.set_ylabel(r"CYP450 unique proteins ($\log_2$ per 10,000)", fontsize=7.4)
    ax2.set_xlim(-0.35, 6.55)
    ax2.set_ylim(-0.40, 9.90)
    ax2.set_yticks([0, 2, 4, 6, 8])
    ax2.set_title(rf"B  Kingdom Phase Space Across All $\mathbfit{{n}}$ = {len(df_m)} Pfam-Annotated Proteomes", loc="left", fontsize=8.0, pad=7)

    handles_b, labels_b = ax2.get_legend_handles_labels()
    ax2.legend(handles_b, labels_b, loc="upper center", bbox_to_anchor=(0.48, -0.17),
               ncol=3, frameon=True, framealpha=0.96, edgecolor="#DDDDDD", fontsize=6.1,
               columnspacing=0.8, handletextpad=0.35, labelspacing=0.28, borderpad=0.32)

    save_fig(fig, _env.FIGURE_STEMS[0])


# =============================================================================
# FIGURE 2: Interaction Sensitivity, True ABC-G Component Medians, Shifts & Screen
# =============================================================================
def build_figure_2():
    df_int = pd.read_csv(os.path.join(STATS_DIR, "v2_kingdom_interaction_results.csv"))
    df_st = pd.read_csv(os.path.join(STATS_DIR, "v2_stratified_candidate_results.csv"))
    df_br = pd.read_csv(os.path.join(STATS_DIR, "v2_phylogenetic_branch_shifts.csv"))
    df_m = pd.read_csv(os.path.join(_env.DATA_CURATED, "v2_analysis_master_256.csv"))
    df_scr = pd.read_csv(os.path.join(STATS_DIR, "v2_proteome_wide_hc3_screen_fungi.csv"))

    fig = plt.figure(figsize=(5.95, 6.95))
    gs = gridspec.GridSpec(2, 2, hspace=0.48, wspace=0.40)

    # Panel A: Multi-cohort Kingdom x Host Interaction Forest Plot
    ax1 = fig.add_subplot(gs[0, 0])
    specs = [
        ("C1_Clean_PlantMatched", "CYP_vs_ABCG_union_log2ratio", "Primary: CYP/ABC-G", C_BLUE),
        ("C1_Clean_PlantMatched", "CYP_vs_ABCG_FullPDR_log2ratio", "Primary: CYP/PDR-like", C_BLUE),
        ("C1_Clean_PlantMatched", "CYP_vs_PF06422_log2ratio", "Primary: CYP/PF06422", C_BLUE),
        ("C1_Clean_PlantMatched", "CYP450", "Primary: CYP450", C_BLUE),
        ("S_PlantAssociated_Only", "CYP_vs_ABCG_union_log2ratio", "Plant-only", C_VERM),
        ("C5_StrainConfirmed_MX", "CYP_vs_ABCG_union_log2ratio", "Strain-MX", C_VERM),
        ("S_BUSCO80", "CYP_vs_ABCG_union_log2ratio", "BUSCO ≥ 80%", C_VERM),
        ("C4_v1_Broad", "CYP_vs_ABCG_union_log2ratio", "Broad Oomycota", C_VERM),
        ("C1_Clean_PlantMatched", "MOD_Housekeeping", "Housekeeping ctrl", C_GRAY),
    ]
    yp = np.arange(len(specs))[::-1]
    ax1.axvline(0.0, color="#888888", lw=0.8, ls="--")
    y_lbls = []
    for yi, (coh, out, lbl, col) in zip(yp, specs):
        r = df_int[(df_int["cohort"] == coh) & (df_int["outcome"] == out)].iloc[0]
        b, lo, hi, pfl = float(r["beta"]), float(r["ci_lo"]), float(r["ci_hi"]), float(r["p_fl_hc3t"])
        n_eff = int(r["n"])
        y_lbls.append(f"{lbl} ({n_eff})" if lbl in ("Primary: CYP/ABC-G", "Plant-only", "Strain-MX", "BUSCO ≥ 80%", "Broad Oomycota") else lbl)
        ax1.errorbar(b, yi, xerr=[[b - lo], [hi - b]], fmt="o", color=col, ecolor=col,
                     elinewidth=1.15, capsize=2.2, markersize=4.2)
        p_sym = r"$\mathbfit{P}$" if pfl < 0.05 else r"$\it{P}$"
        p_txt = f"{p_sym}={pfl:.3f}" if pfl >= 0.001 else f"{p_sym}<0.001"
        ax1.text(max(hi, 0.0) + 0.06, yi, p_txt, va="center", ha="left", fontsize=6.1,
                 fontweight="bold" if pfl < 0.05 else "normal", color=col)
    ax1.set_yticks(yp)
    ax1.set_yticklabels(y_lbls, fontsize=6.3)
    ax1.set_xlim(-1.90, 0.96)
    ax1.set_xlabel("Kingdom × MX β (95% HC3 CI)", fontsize=7.0)
    ax1.set_title("A  Kingdom × Host Interaction", loc="left", fontsize=7.8, pad=26)
    ax1.legend(handles=[
        Line2D([0], [0], marker="o", color=C_BLUE, lw=1.0, ms=4.0, label="Primary"),
        Line2D([0], [0], marker="o", color=C_VERM, lw=1.0, ms=4.0, label="Sensitivity"),
        Line2D([0], [0], marker="o", color=C_GRAY, lw=1.0, ms=4.0, label="Control"),
    ], loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncol=3, frameon=True,
       framealpha=0.95, edgecolor="#DDDDDD", fontsize=6.0, columnspacing=0.45, handletextpad=0.25, borderpad=0.22)

    # Panel B: Species-level ABC-G component medians and union median diamond
    ax2 = fig.add_subplot(gs[0, 1])
    df_m["g2"] = df_m.apply(map_guild, axis=1)
    guild_keep = [
        ("Fungi: MX Hemibiotroph / Necrotroph / Endophyte", "Fungi MX"),
        ("Fungi: Non-MX Plant Pathogen / Symbiont", "Fungi plant"),
        ("Fungi: Non-MX Wood / Litter Saprotroph", "Fungi saprotroph"),
        ("Fungi: Obligate Biotroph (Pucciniales)", "Fungi rust"),
        ("Oomycota: MX Plant Hemibiotroph (Phytophthora)", r"$\it{Phytoph.}$ MX"),
        ("Oomycota: Non-MX Plant Hemibiotroph (Phytophthora)", r"$\it{Phytoph.}$ Non-MX"),
        ("Oomycota: Aquatic / Animal / Mycoparasite (Non-Plant)", "Oom. non-plant"),
        ("Oomycota: Obligate Biotroph (Downy Mildew / Albugo)", "Oom. biotroph"),
    ]
    xp = np.arange(len(guild_keep))
    full_meds, half_meds, oth_meds, tot_meds, x_lbls = [], [], [], [], []
    for gk, glbl in guild_keep:
        sub = df_m[df_m["g2"] == gk]
        fm = float(sub["ABCG_Full_PDR_unique"].median())
        hm = float(sub["ABCG_Half_unique"].median())
        om = float((sub["ABCG_Any_unique"] - sub["ABCG_Full_PDR_unique"] - sub["ABCG_Half_unique"]).median())
        am = float(sub["ABCG_Any_unique"].median())
        full_meds.append(fm)
        half_meds.append(hm)
        oth_meds.append(om)
        tot_meds.append(am)
        x_lbls.append(f"{glbl} ({len(sub)})")

    w_bar = 0.26
    ax2.bar(xp - w_bar, full_meds, width=w_bar, color=C_BLUE, label="PDR-like (≥900 aa)")
    ax2.bar(xp, half_meds, width=w_bar, color=C_VERM, label="Half (450–899 aa)")
    ax2.bar(xp + w_bar, oth_meds, width=w_bar, color=C_AMBER, label="Other ABC-G")
    ax2.scatter(xp, tot_meds, marker="D", s=26, color=C_DARK, edgecolors="white", lw=0.5,
                zorder=6, label="Total union median")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(x_lbls, rotation=34, ha="right", fontsize=6.1)
    ax2.set_xlim(-0.55, len(guild_keep) - 0.45)
    ax2.set_ylim(0, 102)
    ax2.set_ylabel("Median unique ABC-G proteins", fontsize=7.0)
    ax2.set_title("B  ABC-G Component & Union Medians", loc="left", fontsize=7.8, pad=26)
    ax2.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncol=2, frameon=True,
               framealpha=0.95, edgecolor="#DDDDDD", fontsize=6.0,
               columnspacing=0.6, handletextpad=0.30, labelspacing=0.20, borderpad=0.22)

    # Panel C: Opposing clade-centered CYP450 abundance
    ax3 = fig.add_subplot(gs[1, 0])
    df_c1 = df_m[df_m["in_C1_clean_matched"] == 1].copy()
    cl_med = df_c1[df_c1["mx_any"] == 0].groupby("clade")["Y_CYP450"].median()
    df_c1["cyp_rel"] = df_c1["Y_CYP450"] - df_c1["clade"].map(cl_med)

    g_fn = df_c1[(df_c1["kingdom"] == "Fungi") & (df_c1["mx_any"] == 0)]["cyp_rel"].values
    g_fm = df_c1[(df_c1["kingdom"] == "Fungi") & (df_c1["mx_any"] == 1)]["cyp_rel"].values
    g_pn = df_c1[(df_c1["kingdom"] == "Stramenopila") & (df_c1["mx_any"] == 0)]["cyp_rel"].values
    g_pm = df_c1[(df_c1["kingdom"] == "Stramenopila") & (df_c1["mx_any"] == 1)]["cyp_rel"].values
    groups_c = [
        (rf"Fungi" + "\nNon-MX\n" + rf"($\it{{n}}$={len(g_fn)})", g_fn, "#A6CEE3"),
        (rf"Fungi" + "\nMX\n" + rf"($\it{{n}}$={len(g_fm)})", g_fm, C_BLUE),
        (r"$\it{Phytoph.}$" + "\nNon-MX\n" + rf"($\it{{n}}$={len(g_pn)})", g_pn, "#FDBE85"),
        (r"$\it{Phytoph.}$" + "\nMX cacao\n" + rf"($\it{{n}}$={len(g_pm)})", g_pm, C_VERM),
    ]
    ax3.axhline(0.0, color="#888888", lw=0.8, ls="--")
    rng = np.random.default_rng(42)
    for i, (glbl, vals, col) in enumerate(groups_c):
        ax3.boxplot([vals], positions=[i], widths=0.45, patch_artist=True, showfliers=False,
                    boxprops=dict(facecolor=col, alpha=0.55, edgecolor="#333333", lw=0.7),
                    medianprops=dict(color="#111111", lw=1.3),
                    whiskerprops=dict(color="#444444", lw=0.7),
                    capprops=dict(color="#444444", lw=0.7))
        jit = rng.uniform(-0.14, 0.14, size=len(vals))
        ax3.scatter(np.full(len(vals), i) + jit, vals, c=col, edgecolors="#222222",
                    linewidths=0.35, s=14 if len(vals) > 20 else 28, alpha=0.85, zorder=5)

    r_fcyp = df_st[(df_st["stratum"] == "Fungi_C1_Clean") & (df_st["feature"] == "CYP450")].iloc[0]
    r_pcyp = df_st[(df_st["stratum"] == "Plant_Phytophthora_16") & (df_st["feature"] == "CYP450")].iloc[0]
    r_br   = df_br[(df_br["trait"] == "Y_CYP450") & (df_br["group"] == "Kingdom_x_MX_BranchShift_Interaction")].iloc[0]

    ax3.set_xticks(range(4))
    ax3.set_xticklabels([g[0] for g in groups_c], fontsize=6.3)
    ax3.set_xlim(-0.55, 3.55)
    ax3.set_ylabel(r"Clade-centered CYP450 ($\log_2$/10k)", fontsize=7.0)
    ax3.set_ylim(-2.65, 2.30)
    ax3.text(0.50, 2.22, f"Fungi Clade-FE:\nβ={r_fcyp['beta']:+.2f} (" + rf"$\mathbfit{{q}}$={r_fcyp['q_bh_fl_hc3t']:.3f})",
             ha="center", va="top", fontsize=6.0, color=C_BLUE, fontweight="bold")
    ax3.text(2.50, 2.22, r"$\mathbfit{Phytophthora}$:" + f"\nβ={r_pcyp['beta']:+.2f} (" + rf"$\mathbfit{{P}}$={r_pcyp['p_exact_enum_hc3t']:.3f}," + "\n" + rf"$\mathbfit{{q}}$={r_pcyp['q_bh_exact_hc3t']:.2f})",
             ha="center", va="top", fontsize=6.0, color=C_VERM, fontweight="bold")
    ax3.text(1.50, -2.55,
             "Tip-shift int.: β" + f"={r_br['beta_interaction']:+.2f}, " + r"$\it{P}_{\mathrm{FL}}$" + f"={r_br['p_fl_hc3t']:.3f}",
             ha="center", va="bottom", fontsize=6.0, color=C_DARK,
             bbox=dict(boxstyle="round,pad=0.20", fc="#F5F5F5", ec="#CCCCCC", lw=0.5))
    ax3.set_title("C  Opposing CYP450 Abundance", loc="left", fontsize=7.8, pad=6)

    # Panel D: Proteome-wide HC3 screen
    ax4 = fig.add_subplot(gs[1, 1])
    df_scr["neglog10p"] = -np.log10(np.clip(df_scr["p_hc3"].values, 1e-12, 1.0))
    fdr05 = df_scr["q_bh_hc3"] < 0.05
    fdr10 = (df_scr["q_bh_hc3"] >= 0.05) & (df_scr["q_bh_hc3"] < 0.10)
    bg = df_scr["q_bh_hc3"] >= 0.10

    ax4.scatter(df_scr.loc[bg, "beta_hc3"], df_scr.loc[bg, "neglog10p"], c="#CCCCCC", s=6, alpha=0.45, rasterized=True, label=rf"$\it{{q}}$ ≥ 0.10 ($\it{{n}}$={int(bg.sum()):,d})")
    ax4.scatter(df_scr.loc[fdr10, "beta_hc3"], df_scr.loc[fdr10, "neglog10p"], c=C_AMBER, s=16, alpha=0.85, edgecolors="#333333", lw=0.35, label=rf"0.05 ≤ $\it{{q}}$ < 0.10 ($\it{{n}}$={int(fdr10.sum())})")
    ax4.scatter(df_scr.loc[fdr05, "beta_hc3"], df_scr.loc[fdr05, "neglog10p"], c=C_VERM, s=24, alpha=0.95, edgecolors="#111111", lw=0.45, label=rf"$\it{{q}}$ < 0.05 ($\it{{n}}$={int(fdr05.sum())})")

    tan_q = float(df_scr.loc[df_scr["pfam"] == "PF07519", "q_bh_hc3"].iloc[0])
    annot_map = {
        "PF21399": ("PF21399", (0.28, -1.25), "left"),
        "PF08022": ("PF08022", (0.24, 1.35), "left"),
        "PF07287": ("PF07287", (0.22, 0.85), "left"),
        "PF01177": ("PF01177", (-1.15, 0.90), "left"),
        "PF07519": ("Tannase\n(" + rf"$\it{{q}}$={tan_q:.2f})", (0.48, 0.72), "left"),
        "PF00067": ("CYP450", (-1.05, -0.80), "left"),
        "PF01554": ("MATE", (0.45, -1.05), "left"),
        "PF00083": ("Sugar ctrl", (-1.15, 1.20), "left"),
    }
    for pf, (txt, (dx, dy), ha_mode) in annot_map.items():
        sub = df_scr[df_scr["pfam"] == pf]
        if sub.empty:
            continue
        x0, y0 = float(sub["beta_hc3"].iloc[0]), float(sub["neglog10p"].iloc[0])
        if pf in ("PF00067", "PF01554", "PF00083", "PF07519"):
            ax4.scatter([x0], [y0], c=C_BLUE, s=24, marker="D", edgecolors="#111111", lw=0.45, zorder=6)
        ax4.annotate(txt, xy=(x0, y0), xytext=(x0 + dx, y0 + dy), ha=ha_mode,
                     fontsize=6.0, color=C_DARK,
                     arrowprops=dict(arrowstyle="-", color="#555555", lw=0.45))

    p_cut = float(df_scr.loc[fdr05, "p_hc3"].max()) if fdr05.any() else 1e-4
    ax4.axhline(-np.log10(p_cut), color=C_VERM, ls=":", lw=0.75)
    ax4.axvline(0.0, color="#888888", ls="--", lw=0.6)
    ax4.set_xlim(-1.45, 2.08)
    ax4.set_ylim(-0.35, 10.8)
    ax4.set_xlabel("HC3 effect size β (Fungi)", fontsize=7.0)
    ax4.set_ylabel(r"$-\log_{10}(\it{P}_{\mathrm{HC3}})$", fontsize=7.0)
    ax4.set_title(f"D  HC3 Proteome Screen ({len(df_scr):,d} Pfams)", loc="left", fontsize=7.8, pad=6)
    ax4.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor="#DDDDDD", fontsize=6.0,
               handletextpad=0.3, borderpad=0.25)

    save_fig(fig, _env.FIGURE_STEMS[1])


# =============================================================================
# FIGURE 3: Distance-Matched Exhaustive RBH Pairs — 3D Masks & Codon dN/dS
# =============================================================================
def build_figure_3():
    df_p = pd.read_csv(os.path.join(STRUCT_DIR, "v2_disjoint_ortholog_evolution_and_dnds.csv"))
    df_sum = pd.read_csv(os.path.join(STRUCT_DIR, "v2_structure_selection_summary.csv")).set_index(["family", "pair_type"])
    df_cmp = pd.read_csv(os.path.join(STRUCT_DIR, "v2_mx_vs_ctrl_pair_comparison.csv")).set_index("family")

    fig = plt.figure(figsize=(6.70, 6.40))
    gs = gridspec.GridSpec(2, 2, hspace=0.44, wspace=0.38)
    fams = [("CYP53A1", "CYP53A1\n(P17549)"), ("ABCG_Snq2", "ABC-G Snq2\n(P32568)"), ("UOX", "Urate Oxidase\n(Q00511)")]
    fam_short = {"CYP53A1": "CYP53A1", "ABCG_Snq2": "ABC-G", "UOX": "UOX"}
    rng = np.random.default_rng(101)

    # Panel A: Pocket/Scaffold AA Ratio
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axhline(1.0, color="#888888", lw=0.8, ls="--")
    for fi, (fk, _) in enumerate(fams):
        for pt, off, col in [("MX_vs_NonMX", -0.18, C_BLUE), ("CTRL_NonMX_vs_NonMX", 0.18, C_GRAY)]:
            vals = df_p[(df_p["family"] == fk) & (df_p["pair_type"] == pt)]["pocket_to_scaffold_aa_ratio"].dropna().values
            pos = fi + off
            ax1.boxplot([vals], positions=[pos], widths=0.28, patch_artist=True, showfliers=False,
                        boxprops=dict(facecolor=col, alpha=0.45, edgecolor="#222222", lw=0.65),
                        medianprops=dict(color="#111111", lw=1.3),
                        whiskerprops=dict(color="#444444", lw=0.65),
                        capprops=dict(color="#444444", lw=0.65))
            jit = rng.uniform(-0.07, 0.07, size=len(vals))
            ax1.scatter(np.full(len(vals), pos) + jit, vals, c=col, edgecolors="#111111",
                        lw=0.35, s=18, alpha=0.85, zorder=5)

    c_mx = df_sum.loc[("CYP53A1", "MX_vs_NonMX")]
    c_ct = df_sum.loc[("CYP53A1", "CTRL_NonMX_vs_NonMX")]
    ax1.set_xticks(range(3))
    ax1.set_xticklabels([f[1] for f in fams], fontsize=6.4)
    ax1.set_xlim(-0.55, 2.55)
    ax1.set_ylabel("Mask / scaffold AA ratio", fontsize=7.2)
    ax1.set_ylim(-0.25, 6.75)
    ax1.text(0.02, 0.98,
             f"CYP53A1: {int(c_mx['n_pocket_lt_scaffold_aa'])}/{int(c_mx['n_disjoint_pairs'])} MX, "
             f"{int(c_ct['n_pocket_lt_scaffold_aa'])}/{int(c_ct['n_disjoint_pairs'])} Ctrl\n"
             + r"MX vs Ctrl $\mathbfit{P}$: "
             + f"{df_cmp.loc['CYP53A1', 'mwu_p_mx_vs_ctrl_aa_ratio']:.2f} / "
             f"{df_cmp.loc['ABCG_Snq2', 'mwu_p_mx_vs_ctrl_aa_ratio']:.2f} / "
             f"{df_cmp.loc['UOX', 'mwu_p_mx_vs_ctrl_aa_ratio']:.2f}",
             transform=ax1.transAxes, ha="left", va="top", fontsize=6.0, color=C_BLUE, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.20", fc="#F5F9FD", ec="#CCCCCC", lw=0.45))
    ax1.legend(handles=[
        Patch(fc=C_BLUE, alpha=0.6, ec="#222222", label="MX vs. Non-MX (11–12)"),
        Patch(fc=C_GRAY, alpha=0.6, ec="#222222", label="Matched Ctrl (9–11)"),
    ], loc="center left", bbox_to_anchor=(0.01, 0.67), frameon=True, framealpha=0.94, edgecolor="#DDDDDD", fontsize=6.0)
    ax1.set_title(f"A  3D Mask Conservation ({len(df_p)} Pairs)", loc="left", fontsize=7.8, pad=6)

    # Panel B: Codon Nei-Gojobori dN/dS
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axhline(1.0, color="#CC3333", lw=0.8, ls=":")
    ax2.axvline(1.5, color="#E0E0E0", lw=0.6, ls="--", zorder=1)
    ax2.axvline(3.5, color="#E0E0E0", lw=0.6, ls="--", zorder=1)
    u_df = df_p[df_p["cds_unsaturated_valid"] == 1].copy()
    x_idx, xt, xl = 0, [], []
    for fk, _ in fams:
        for pt, pt_short, col in [("MX_vs_NonMX", "MX", C_BLUE), ("CTRL_NonMX_vs_NonMX", "Ctrl", C_GRAY)]:
            sub = u_df[(u_df["family"] == fk) & (u_df["pair_type"] == pt)]
            for _, rr in sub.iterrows():
                ax2.plot([x_idx - 0.16, x_idx + 0.16], [rr["scaffold_omega"], rr["pocket_omega"]], color=col, alpha=0.45, lw=0.75)
            ax2.scatter(np.full(len(sub), x_idx - 0.16), sub["scaffold_omega"], c="white", edgecolors=col, lw=0.9, s=20, zorder=5)
            ax2.scatter(np.full(len(sub), x_idx + 0.16), sub["pocket_omega"], c=col, edgecolors="#111111", lw=0.4, s=22, zorder=6)
            xt.append(x_idx)
            xl.append(f"{pt_short}\n({len(sub)})")
            x_idx += 1

    cyp_u_tot = int(c_mx["n_cds_unsat_pairs"] + c_ct["n_cds_unsat_pairs"])
    cyp_u_lt  = int(c_mx["n_omega_pocket_lt_scaffold"] + c_ct["n_omega_pocket_lt_scaffold"])
    ax2.set_xticks(xt)
    ax2.set_xticklabels(xl, fontsize=6.0)
    for g_mid, g_lbl in [(0.5, "CYP53A1"), (2.5, "ABC-G"), (4.5, "UOX")]:
        ax2.text(g_mid, -0.175, g_lbl, transform=ax2.get_xaxis_transform(),
                 ha="center", va="top", fontsize=6.3, color="#111111")
    ax2.set_xlim(-0.55, 5.55)
    ax2.set_ylabel(r"Codon $\it{dN}/\it{dS}$ (ω, Nei–Gojobori)", fontsize=7.2)
    ax2.set_ylim(-0.05, 1.12)
    ax2.text(0.03, 0.78,
             f"CYP53A1: {cyp_u_lt}/{cyp_u_tot} pairs\n" + r"ω${}_{\mathbf{mask}}$ < ω${}_{\mathbf{scaf}}$"
             + f" (med. {c_mx['median_pocket_omega']:.3f})\n"
             + rf"MX $\mathbfit{{P}}$={c_mx['wilcoxon_p_omega_pocket_vs_scaffold']:.3f}, Ctrl $\mathbfit{{P}}$={c_ct['wilcoxon_p_omega_pocket_vs_scaffold']:.3f}",
             transform=ax2.transAxes, ha="left", va="top", fontsize=6.0, color=C_BLUE, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.22", fc="#F5F9FD", ec="#CCCCCC", lw=0.45))
    ax2.legend(handles=[
        Line2D([0], [0], marker="o", color="none", mfc="white", mec=C_BLUE, ms=4.5, label="Scaffold ω"),
        Line2D([0], [0], marker="o", color="none", mfc=C_BLUE, mec="#111111", ms=4.5, label="3D Mask ω"),
    ], loc="upper right", frameon=True, framealpha=0.94, edgecolor="#DDDDDD", fontsize=6.0, handletextpad=0.3)
    ax2.set_title(rf"B  Codon $\mathbfit{{dN}}$/$\mathbfit{{dS}}$ ({len(u_df)} Unsaturated CDS)", loc="left", fontsize=7.8, pad=6)

    # Panel C: Pocket Aromaticity Shift
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.axhline(0.0, color="#888888", lw=0.8, ls="--")
    for fi, (fk, _) in enumerate(fams):
        for pt, off, col in [("MX_vs_NonMX", -0.18, C_BLUE), ("CTRL_NonMX_vs_NonMX", 0.18, C_GRAY)]:
            vals = df_p[(df_p["family"] == fk) & (df_p["pair_type"] == pt)]["delta_aromatic_pct"].dropna().values
            pos = fi + off
            jit = rng.uniform(-0.07, 0.07, size=len(vals))
            ax3.scatter(np.full(len(vals), pos) + jit, vals, c=col, edgecolors="#111111", lw=0.35, s=22, alpha=0.85, zorder=5)
            ax3.hlines(np.median(vals), pos - 0.13, pos + 0.13, colors="#111111", lw=1.6, zorder=6)
    n_nz_arom = int((df_p["delta_aromatic_pct"] != 0.0).sum())
    p_ar_min = float(df_cmp["mwu_p_mx_vs_ctrl_arom"].min())
    p_ar_max = float(df_cmp["mwu_p_mx_vs_ctrl_arom"].max())
    ax3.set_xticks(range(3))
    ax3.set_xticklabels([f[1] for f in fams], fontsize=6.4)
    ax3.set_xlim(-0.55, 2.55)
    ax3.set_ylabel("Δ mask aromaticity (%, A − B)", fontsize=7.2)
    ax3.set_ylim(-6.0, 7.2)
    ax3.text(0.50, 0.96, f"Median Δ = 0.0% ({n_nz_arom}/{len(df_p)} non-zero)\n" + rf"MX vs. Ctrl Mann–Whitney $\it{{P}}$ = {p_ar_min:.2f}–{p_ar_max:.2f}",
             transform=ax3.transAxes, ha="center", va="top", fontsize=6.0, color=C_DARK,
             bbox=dict(boxstyle="round,pad=0.22", fc="#F6F6F6", ec="#CCCCCC", lw=0.5))
    ax3.set_title("C  Mask Aromaticity Shift", loc="left", fontsize=7.8, pad=6)

    # Panel D: Direct AFDB Fold Conservation
    ax4 = fig.add_subplot(gs[1, 1])
    sub3d = df_p[df_p["has_both_direct_afdb"] == 1].copy()
    fam_cols = {"CYP53A1": C_BLUE, "UOX": C_TEAL}
    for fk in ("CYP53A1", "UOX"):
        s_mx = sub3d[(sub3d["family"] == fk) & (sub3d["pair_type"] == "MX_vs_NonMX")]
        s_ct = sub3d[(sub3d["family"] == fk) & (sub3d["pair_type"] == "CTRL_NonMX_vs_NonMX")]
        ax4.scatter(s_mx["pair_seq_identity"] * 100.0, s_mx["tm_score"], c=fam_cols[fk], marker="o",
                    s=30, edgecolors="#111111", lw=0.45, alpha=0.90, label=rf"{fk} MX ($\it{{n}}$={len(s_mx)})")
        ax4.scatter(s_ct["pair_seq_identity"] * 100.0, s_ct["tm_score"], c=fam_cols[fk], marker="^",
                    s=26, edgecolors="#111111", lw=0.35, alpha=0.58, label=rf"{fk} Ctrl ($\it{{n}}$={len(s_ct)})")
    ax4.axhline(0.90, color="#AAAAAA", lw=0.7, ls=":")
    ax4.set_xlabel("Ortholog sequence identity (%)", fontsize=7.2)
    ax4.set_ylabel("Kabsch TM-like score", fontsize=7.2)
    ax4.set_xlim(70, 102.5)
    ax4.set_ylim(0.840, 1.022)
    ax4.text(0.03, 0.56, rf"$\it{{n}}$ = {len(sub3d)} direct AFDB pairs" + f"\nMed. TM-like = {sub3d['tm_score'].median():.3f}\n(Snq2 ≥1.4k aa: no AFDB)",
             transform=ax4.transAxes, ha="left", va="center", fontsize=6.0, color=C_DARK,
             bbox=dict(boxstyle="round,pad=0.22", fc="#F6F6F6", ec="#CCCCCC", lw=0.5))
    ax4.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#DDDDDD", fontsize=6.0,
               ncol=2, columnspacing=0.6, handletextpad=0.25, borderpad=0.25)
    ax4.set_title("D  Direct AFDB Fold Conservation", loc="left", fontsize=7.8, pad=6)

    save_fig(fig, _env.FIGURE_STEMS[2])


# =============================================================================
# FIGURE 4: Official Bioconductor R edgeR TMM + limma::voom + limma::camera
# =============================================================================
def build_figure_4():
    df_r = pd.read_csv(os.path.join(GEO_DIR, "v21_r_limma_camera_results.csv"))

    contrast_order = [
        ("GSE214902", "Caffeine50mM_vs_Control", r"$\it{S.\ cerevisiae}$ [T1] 50 mM Caffeine"),
        ("GSE205689", "Tea_24hpi_vs_Control", r"$\it{C.\ camelliae}$ [T2] Tea 24 hpi (MX)"),
        ("GSE226814", "CacaoPod_BiotrophicMalform_vs_Mycelium", r"$\it{M.\ roreri}$ [T1] Cacao Biotrophic (MX)"),
        ("GSE226814", "CacaoPod_30dpi_vs_Mycelium", r"$\it{M.\ roreri}$ [T1] Cacao 30 dpi (MX)"),
        ("GSE226814", "CacaoPod_60dpi_vs_Mycelium", r"$\it{M.\ roreri}$ [T1] Cacao 60 dpi (MX)"),
        ("GSE226813", "CacaoGreenBroom_vs_Mycelium", r"$\it{M.\ perniciosa}$ [T1] Green Broom (MX)"),
        ("GSE226813", "CacaoNecroticBroom_vs_Mycelium", r"$\it{M.\ perniciosa}$ [T1] Necrotic (MX)"),
        ("GSE34632", "Maize_Biotrophic_vs_Appressoria", r"$\it{C.\ graminicola}$ [T2] Maize Biot. (Non-MX)"),
        ("GSE34632", "Maize_Necrotrophic_vs_Appressoria", r"$\it{C.\ graminicola}$ [T2] Maize Necr. (Non-MX)"),
        ("GSE199297", "Potato_3dpi_vs_2dpi", r"$\it{P.\ infestans}$ [T2] Potato 3v2 dpi (Non-MX)"),
    ]
    mod_order = [
        ("CYP450", "CYP\n450"),
        ("Formaldehyde_GSH", "HCHO/\nGSH"),
        ("Purine_Catabolism", "Purine\nCatab."),
        ("Efflux_ABCG_PDR", "ABC-G\nPDR"),
        ("Efflux_MFS_MATE", "MFS /\nMATE"),
        ("Control_Sugar_MFS", "Sugar\n(Ctrl)"),
        ("Control_Housekeeping", "House-\nkeep."),
    ]

    n_r, n_c = len(contrast_order), len(mod_order)
    mat_raw = np.full((n_r, n_c), np.nan)
    mat_dbg = np.full((n_r, n_c), np.nan)
    mat_qfix = np.full((n_r, n_c), np.nan)
    mat_pest = np.full((n_r, n_c), np.nan)

    for i, (gse, con, _) in enumerate(contrast_order):
        for j, (mod, _) in enumerate(mod_order):
            sub = df_r[(df_r["gse"] == gse) & (df_r["contrast"] == con) & (df_r["module"] == mod)]
            if not sub.empty:
                r = sub.iloc[0]
                mat_raw[i, j] = float(r["mean_lfc_voom"])
                mat_dbg[i, j] = float(r["delta_vs_bg_voom"])
                mat_qfix[i, j] = float(r["r_q_fix01_within"])
                mat_pest[i, j] = float(r["r_p_est"])

    fig = plt.figure(figsize=(4.45, 7.15))
    gs = gridspec.GridSpec(2, 1, hspace=0.42)

    for panel_idx, (mat, title, cbar_lbl, show_sig) in enumerate([
        (mat_raw, r"A  Mean $\mathbf{log_2}$FC (edgeR TMM-voom / Pre-Normalized)", r"Mean $\log_2$ fold change", False),
        (mat_dbg, r"B  Δ$\mathbf{log_2}$FC vs. Background (R limma::camera)", r"$\Delta \log_2$FC vs. background", True),
    ]):
        ax = fig.add_subplot(gs[panel_idx, 0])
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-1.8, vmax=1.8, aspect="auto")

        for i in range(n_r):
            for j in range(n_c):
                val = mat[i, j]
                if np.isnan(val):
                    continue
                txt_col = "white" if abs(val) >= 1.05 else "#111111"
                sign_str = f"{val:+.2f}"
                tag = ""
                if show_sig:
                    if mat_qfix[i, j] < 0.05:
                        tag = "*"
                    elif mat_pest[i, j] < 0.05:
                        tag = "†"
                ax.text(j, i, f"{sign_str}{tag}", ha="center", va="center",
                        fontsize=6.2, fontweight="bold" if tag == "*" else "normal", color=txt_col)

        for hline in (0.5, 6.5):
            ax.axhline(hline, color="#111111", lw=1.35)
        ax.axvline(4.5, color="#333333", lw=0.95, ls="--")

        ax.set_xticks(range(n_c))
        ax.set_xticklabels([m[1] for m in mod_order], fontsize=6.4)
        ax.set_yticks(range(n_r))
        ax.set_yticklabels([c[2] for c in contrast_order], fontsize=6.2)
        ax.set_title(title, loc="left", fontsize=7.6, fontweight="bold", pad=6)

        cbar = fig.colorbar(im, ax=ax, orientation="vertical", fraction=0.036, pad=0.025)
        cbar.set_label(cbar_lbl, fontsize=6.4)
        cbar.ax.tick_params(labelsize=6.1)

    fig.text(
        0.38, 0.015,
        r"Bioconductor R limma::camera: bold * = primary FDR $\it{q}_{\mathrm{BH}}$ < 0.05 ($\rho$ = 0.01);"
        "\n" + r"† = exploratory nominal $\it{P}$ < 0.05 (est. $\bar{\rho}$, $\it{q}$ > 0.10)."
        "\n[T1] edgeR TMM + limma::voom raw counts; [T2] pre-normalized FPKM/counts.",
        ha="center", va="top", fontsize=6.1, color="#333333",
    )

    save_fig(fig, _env.FIGURE_STEMS[3])


def main():
    build_figure_1()
    build_figure_2()
    build_figure_3()
    build_figure_4()
    print("All 4 cross-OS DejaVu Sans figures generated cleanly (<= 6.50 in, base labels >= 6.0 pt, 0 clipped points).")


if __name__ == "__main__":
    main()
