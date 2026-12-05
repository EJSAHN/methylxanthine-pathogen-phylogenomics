#!/usr/bin/env Rscript
# Bioconductor edgeR (TMM) + limma::voom + limma::camera competitive gene-set testing
# Runs on frozen expression matrices & Pfam gene-set indices exported by 16_reengineered_geo_transcriptomics.py:
#   1. Tier 1 (RawCounts_Replicates): TMM normalization on ALL pathogen genes -> limma::voom -> limma::camera
#      (both primary inter.gene.cor = 0.01 and exploratory inter.gene.cor = NA).
#   2. Tier 2 (Normalized FPKM / Pre-Normalized Counts): limma::camera on log2(expr + 1) matrix.
#   3. Exact same-matrix benchmark: limma::camera on identical log2(CPM+1) matrix vs. Python CAMERA.

suppressPackageStartupMessages({
  library(edgeR)
  library(limma)
})

args <- commandArgs(trailingOnly = TRUE)
frozen_dir <- if (length(args) >= 1) args[1] else file.path("results", "v2_geo", "frozen_camera_inputs")
out_dir    <- if (length(args) >= 2) args[2] else file.path("results", "v2_geo")

man <- read.csv(file.path(frozen_dir, "frozen_manifest.csv"), stringsAsFactors = FALSE)
py_res <- read.csv(file.path(out_dir, "v2_geo_camera_module_results.csv"), stringsAsFactors = FALSE)

run_one_camera <- function(y_obj, index_list, design, mode_label) {
  c_fix <- camera(y_obj, index = index_list, design = design, contrast = 2, inter.gene.cor = 0.01, sort = FALSE)
  c_est <- camera(y_obj, index = index_list, design = design, contrast = 2, inter.gene.cor = NA,   sort = FALSE)
  # Ensure identical module row alignment
  mods <- rownames(c_fix)
  c_est <- c_est[mods, , drop = FALSE]
  df <- data.frame(
    module = mods,
    n_genes_r = as.integer(c_fix$NGenes),
    r_camera_mode = mode_label,
    r_dir_fix01 = toupper(as.character(c_fix$Direction)),
    r_p_fix01   = as.numeric(c_fix$PValue),
    r_q_fix01_within = p.adjust(as.numeric(c_fix$PValue), method = "BH"),
    r_dir_est   = toupper(as.character(c_est$Direction)),
    r_cor_est   = if ("Correlation" %in% colnames(c_est)) as.numeric(c_est$Correlation) else NA_real_,
    r_p_est     = as.numeric(c_est$PValue),
    r_q_est_within = p.adjust(as.numeric(c_est$PValue), method = "BH"),
    stringsAsFactors = FALSE
  )
  return(df)
}

all_r_primary <- list()
all_r_samemat <- list()
all_r_strict  <- list()

for (i in seq_len(nrow(man))) {
  row <- man[i, ]
  samp <- read.csv(file.path(frozen_dir, row$samples_file), stringsAsFactors = FALSE)
  gs   <- read.csv(gzfile(file.path(frozen_dir, row$genesets_file)), stringsAsFactors = FALSE)
  l2df <- read.csv(gzfile(file.path(frozen_dir, row$log2_file)), check.names = FALSE, row.names = 1)
  l2mat <- as.matrix(l2df[, samp$sample, drop = FALSE])
  storage.mode(l2mat) <- "numeric"

  grp <- factor(samp$group, levels = c("ctrl", "treat"))
  design <- model.matrix(~ grp)

  # Build gene-set index on log2 matrix genes
  idx_l2 <- list()
  for (m in unique(gs$module)) {
    g_m <- intersect(gs$gene_id[gs$module == m], rownames(l2mat))
    if (length(g_m) >= 3) idx_l2[[m]] <- match(g_m, rownames(l2mat))
  }

  # 1. Exact same-matrix limma::camera on log2(CPM+1) or log2(FPKM+1)
  res_l2 <- run_one_camera(l2mat, idx_l2, design, "R_limma_camera_log2mat")

  # Compute exact mean LFC & delta vs background on the same matrix for full transparency
  treat_cols <- samp$sample[samp$group == "treat"]
  ctrl_cols  <- samp$sample[samp$group == "ctrl"]
  lfc_vec <- rowMeans(l2mat[, treat_cols, drop = FALSE]) - rowMeans(l2mat[, ctrl_cols, drop = FALSE])
  bg_mean <- mean(lfc_vec)
  res_l2$mean_lfc_log2mat <- sapply(res_l2$module, function(m) round(mean(lfc_vec[idx_l2[[m]]]), 4))
  res_l2$delta_vs_bg_log2mat <- sapply(res_l2$module, function(m) round(mean(lfc_vec[idx_l2[[m]]]) - bg_mean, 4))
  res_l2$raw_lfc_direction <- ifelse(res_l2$mean_lfc_log2mat > 0, "UP", "DOWN")
  res_l2$delta_lfc_direction <- ifelse(res_l2$delta_vs_bg_log2mat > 0, "UP", "DOWN")

  # 2. For Tier 1 raw counts: run OFFICIAL edgeR TMM (full pathogen library sizes!) + limma::voom + limma::camera!
  if (row$is_raw_counts == 1 && nzchar(row$raw_file)) {
    rdf <- read.csv(gzfile(file.path(frozen_dir, row$raw_file)), check.names = FALSE, row.names = 1)
    rmat <- as.matrix(rdf[, samp$sample, drop = FALSE])
    storage.mode(rmat) <- "numeric"
    rmat[is.na(rmat)] <- 0
    # TMM normalization on ALL pathogen genes BEFORE Pfam subsetting!
    dge <- DGEList(counts = rmat)
    dge <- calcNormFactors(dge, method = "TMM")
    keep_voom <- (rdf$has_pfam == 1) & (rdf$passes_cpm_filter == 1)
    # Keep library sizes from full pathogen transcriptome!
    dge_sub <- dge[keep_voom, , keep.lib.sizes = TRUE]
    v <- voom(dge_sub, design = design, plot = FALSE)

    idx_v <- list()
    for (m in unique(gs$module)) {
      g_m <- intersect(gs$gene_id[gs$module == m], rownames(v$E))
      if (length(g_m) >= 3) idx_v[[m]] <- match(g_m, rownames(v$E))
    }
    res_prim <- run_one_camera(v, idx_v, design, "R_edgeR_TMM_voom_camera")
    lfc_v <- rowMeans(v$E[, treat_cols, drop = FALSE]) - rowMeans(v$E[, ctrl_cols, drop = FALSE])
    bg_v  <- mean(lfc_v)
    res_prim$mean_lfc_voom <- sapply(res_prim$module, function(m) round(mean(lfc_v[idx_v[[m]]]), 4))
    res_prim$delta_vs_bg_voom <- sapply(res_prim$module, function(m) round(mean(lfc_v[idx_v[[m]]]) - bg_v, 4))
    res_prim$raw_lfc_direction <- ifelse(res_prim$mean_lfc_voom > 0, "UP", "DOWN")
    res_prim$delta_lfc_direction <- ifelse(res_prim$delta_vs_bg_voom > 0, "UP", "DOWN")
    res_prim$G_tested_r <- nrow(v$E)
  } else {
    res_prim <- res_l2
    res_prim$mean_lfc_voom <- res_l2$mean_lfc_log2mat
    res_prim$delta_vs_bg_voom <- res_l2$delta_vs_bg_log2mat
    res_prim$G_tested_r <- nrow(l2mat)
  }

  for (col_m in c("tag", "gse", "superseries", "species", "host_actual", "host_category", "contrast", "data_tier", "mapping_mode")) {
    res_prim[[col_m]] <- row[[col_m]]
    res_l2[[col_m]]   <- row[[col_m]]
  }
  res_l2$G_tested_r <- nrow(l2mat)
  keep_prim_cols <- c(
    "tag", "gse", "superseries", "species", "host_actual", "host_category", "contrast",
    "data_tier", "mapping_mode", "r_camera_mode", "G_tested_r", "module", "n_genes_r",
    "mean_lfc_voom", "delta_vs_bg_voom", "raw_lfc_direction", "delta_lfc_direction",
    "r_dir_fix01", "r_p_fix01", "r_q_fix01_within",
    "r_dir_est", "r_cor_est", "r_p_est", "r_q_est_within"
  )
  res_prim <- res_prim[, keep_prim_cols]

  if (row$mapping_mode == "standard") {
    all_r_primary[[length(all_r_primary) + 1]] <- res_prim
    all_r_samemat[[length(all_r_samemat) + 1]] <- res_l2
  } else {
    all_r_strict[[length(all_r_strict) + 1]] <- res_prim
  }
}

df_prim <- do.call(rbind, all_r_primary)
df_prim$r_q_fix01_global <- p.adjust(df_prim$r_p_fix01, method = "BH")
df_prim$r_q_est_global   <- p.adjust(df_prim$r_p_est,   method = "BH")
write.csv(df_prim, file.path(out_dir, "v21_r_limma_camera_results.csv"), row.names = FALSE)

df_same <- do.call(rbind, all_r_samemat)
df_same$r_q_fix01_global <- p.adjust(df_same$r_p_fix01, method = "BH")
df_same$r_q_est_global   <- p.adjust(df_same$r_p_est,   method = "BH")

if (length(all_r_strict) > 0) {
  df_str <- do.call(rbind, all_r_strict)
  df_str$r_q_fix01_global <- p.adjust(df_str$r_p_fix01, method = "BH")
  write.csv(df_str, file.path(out_dir, "v21_r_limma_camera_strict_mapping.csv"), row.names = FALSE)
}

# Benchmark R limma::camera (same log2 matrix AND TMM+voom) directly against Python CAMERA!
bench <- merge(
  py_res[, c("gse", "contrast", "module", "data_tier", "mean_lfc", "delta_vs_bg",
             "raw_lfc_direction", "delta_lfc_direction", "camera_direction",
             "inter_gene_cor_rho", "p_camera_fix01", "q_camera_fix01_within", "p_camera_est", "q_camera_est_within")],
  df_same[, c("gse", "contrast", "module", "r_dir_fix01", "r_p_fix01", "r_q_fix01_within", "r_cor_est", "r_p_est", "r_q_est_within")],
  by = c("gse", "contrast", "module")
)
bench <- merge(
  bench,
  df_prim[, c("gse", "contrast", "module", "r_camera_mode", "mean_lfc_voom", "delta_vs_bg_voom",
              "r_dir_fix01", "r_p_fix01", "r_q_fix01_within", "r_cor_est", "r_p_est", "r_q_est_within")],
  by = c("gse", "contrast", "module"),
  suffixes = c("_samemat", "_voom_primary")
)
bench$dir_agree_samemat <- as.integer(bench$camera_direction == bench$r_dir_fix01_samemat)
bench$sig_agree_fix01_samemat <- as.integer((bench$q_camera_fix01_within < 0.05) == (bench$r_q_fix01_within_samemat < 0.05))
bench$sig_agree_fix01_voom <- as.integer((bench$q_camera_fix01_within < 0.05) == (bench$r_q_fix01_within_voom_primary < 0.05))
bench$abs_diff_p_fix01_samemat <- abs(bench$p_camera_fix01 - bench$r_p_fix01_samemat)
bench$abs_diff_p_est_samemat   <- abs(bench$p_camera_est   - bench$r_p_est_samemat)
write.csv(bench, file.path(out_dir, "v21_r_vs_python_camera_benchmark.csv"), row.names = FALSE)

cat(sprintf("=== OFFICIAL R limma::camera (%s) vs PYTHON CAMERA BENCHMARK (n=%d module tests) ===\n",
            as.character(packageVersion("limma")), nrow(bench)))
cat(sprintf("  Same-matrix direction agreement:     %d/%d (%.1f%%)\n",
            sum(bench$dir_agree_samemat), nrow(bench), 100 * mean(bench$dir_agree_samemat)))
cat(sprintf("  Same-matrix FDR<0.05 agreement:      %d/%d (%.1f%%)\n",
            sum(bench$sig_agree_fix01_samemat), nrow(bench), 100 * mean(bench$sig_agree_fix01_samemat)))
cat(sprintf("  TMM+voom primary FDR<0.05 agreement: %d/%d (%.1f%%)\n",
            sum(bench$sig_agree_fix01_voom), nrow(bench), 100 * mean(bench$sig_agree_fix01_voom)))
cat(sprintf("  Same-matrix Spearman r(P_fix01):     %.5f | r(P_est): %.5f\n",
            cor(bench$p_camera_fix01, bench$r_p_fix01_samemat, method = "spearman"),
            cor(bench$p_camera_est, bench$r_p_est_samemat, method = "spearman")))
cat(sprintf("  Max |P_py - P_R| (same-matrix fix01): %.5f | est: %.5f\n",
            max(bench$abs_diff_p_fix01_samemat), max(bench$abs_diff_p_est_samemat)))

cat("\n--- Official R limma::camera Primary Results (q_fix01_within < 0.05 OR p_est < 0.05) ---\n")
sig <- df_prim[(df_prim$r_q_fix01_within < 0.05) | (df_prim$r_p_est < 0.05),
               c("gse", "contrast", "data_tier", "module", "mean_lfc_voom", "delta_vs_bg_voom",
                 "r_dir_fix01", "r_p_fix01", "r_q_fix01_within", "r_cor_est", "r_p_est", "r_q_est_within")]
print(sig, row.names = FALSE)
