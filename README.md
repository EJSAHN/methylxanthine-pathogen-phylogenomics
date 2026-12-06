# Comparative Phylogenomics of Fungal and Oomycete Pathogens on Methylxanthine-Producing Crops

Reproducible analysis pipeline and curated datasets for:
**Phylogenetic Context Shapes Detoxification-Repertoire Associations in Fungal and Oomycete Pathogens of Methylxanthine-Producing Crops**

## Quick Offline Replay (Cross-OS, No Network Access Required)

```bash
pip install -r requirements.txt
# Optional R/Bioconductor packages for re-running limma::camera from frozen GEO matrices:
# Rscript -e 'BiocManager::install(c("limma", "edgeR"))'
python -B run_all.py --mode offline-replay
# If R is unavailable on your machine, pass --skip-r to validate cached R outputs:
# python -B run_all.py --mode offline-replay --skip-r
```

### Execution Modes
- `--mode offline-replay` (default, cross-OS Linux/macOS/Windows, offline): Re-executes comparative statistics (`code/14_calibrated_comparative_stats.py`), Pagel's lambda & OU PGLS (`code/14c_pgls_clean_diagnostics.py`), 7-specification multi-tree PGLS, model-conditional GLS 95% CIs, 50-tree sensitivity, 11-transition LOTO, held-out-clade ranking, and parametric power grid (`code/14d_v21_tree_and_transition_sensitivity.py`), NJ-vs-ML distance-matching sensitivity (`code/15b_v22_structure_caliper_and_sensitivity.py`), exploratory subfamily evaluation (`code/21_v23_functional_subfamily_pilot.py`), Bioconductor R `edgeR/limma::camera` (`code/16c_r_limma_camera_benchmark.R`), all four cross-OS `DejaVu Sans` figures (`code/17_generate_v2_figures.py`; enforcing `<= 6.50 in` width, `>= 6.0 pt` base label text [mathtext sub/superscripts render naturally smaller], bold-harmonized PDF typography, and no clipped scatter points), and the 9-test invariant regression suite (`tests/test_pipeline.py`).
- `--mode raw-collect` (online upstream rebuild; requires internet access, MAFFT 7.526, IQ-TREE 2.4.0, and R `ape`/`phangorn`/`limma`/`edgeR`): Queries live UniProt, NCBI, ENA, AFDB, and GEO APIs.

## Repository Structure
- `protocol/`: Frozen `protocol_v1.json` (+ SHA-256) and `species_roster.csv`.
- `data_curated/`: Verified 260-proteome metadata, 294,140-protein Pfam table, deduplicated counts, and 256-proteome master table.
- `data_raw/`: Compact upstream annotation tables for offline subfamily replay (`GSE205689_gene_expression.xlsx` metadata-cleaned with provenance JSON confirming cell-by-cell value identity).
- `results/v2_molecular_phylogeny/`: MAFFT 8,777-site supermatrix, nexus partitions, partitioned ML trees, `ape::chronos` chronogram, 50 sensitivity trees, and VCV/patristic parquets.
- `results/v2_stats/`: Calibrated regressions, PGLS sensitivity tables, GLS 95% CIs, parametric power grid, branch shifts, and LF-canonical tree-sync manifest.
- `results/v2_structure_selection/`: 66 RBH ortholog comparisons, NJ-vs-ML matching check, Mycenaceae sensitivity, 3-radius sensitivity, and translation-verified CDS bundle.
- `results/v2_geo/`: Bioconductor R `limma::camera` tables, mapping provenance tables, `GSE103878` 12-library QC, and `frozen_camera_inputs/`.
- `results/v23_pilot/`: Exploratory subfamily accessibility, clade paralog architecture, and descriptive per-paralog expression tables.
- `tests/test_pipeline.py`: 9-test mathematical invariant and regression test suite.
- `SHA256SUMS.txt` & `environment_lock.txt`: Cryptographic checksums and software versions.

*Data-dictionary note:* For backward compatibility with archived result tables and checksum manifests, machine filenames and directory prefixes (`v2_`, `v21_`, `v22_`, `v23_pilot`) are preserved unchanged.
