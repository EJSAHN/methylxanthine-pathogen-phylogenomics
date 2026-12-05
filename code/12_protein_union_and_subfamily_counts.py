"""
Stage 2 (v2 Re-Engineering): Per-Protein Pfam Architecture & Unique-Protein Union Counts (n = 260).

Computes deduplicated unique-protein module counts across multi-domain families (
dual-domain ABC-G PF06422+PF01061 overlap, and MFS_1/Sugar_tr overlap):
1. Streams exact per-protein (Entry, Length, Pfam) records for all 38 pre-specified panel Pfams
   across all 260 UniProt Reference Proteomes via UniProtKB /uniprotkb/stream (cached locally).
2. Computes 100% deduplicated unique-protein counts per Pfam and per functional module union.
3. Explicitly quantifies double-counting eliminated compared with naive domain-sum aggregation.
4. Classifies architecture-verified transporter subfamilies:
   - ABCG_Any_unique: unique proteins with PF06422 OR PF01061
   - ABCG_Full_PDR_unique: PF00005 AND (PF06422 OR PF01061) AND length >= 900 aa
   - ABCG_Half_unique: PF00005 AND (PF06422 OR PF01061) AND 450 <= length < 900 aa
   - ABCG_DualDomain_PF06422_PF01061: proteins carrying BOTH PF06422 and PF01061
   - ABCB_MDR_unique: PF00005 AND PF00664 AND length >= 450 aa
   - CYP450_Full_unique: PF00067 AND length >= 300 aa
   - MFS_1_only_unique: PF07690 AND NOT PF00083 (separating MFS_1/Sugar_tr co-annotated proteins)
5. Saves:
   - data_curated/v2_protein_pfam_ledger.parquet
   - data_curated/v2_protein_union_counts.csv
   - results/v2_double_counting_audit.csv
"""
import os
import sys
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402

import numpy as np
import pandas as pd

PROTOCOL_PATH = os.path.join(_env.PROTOCOL_DIR, "protocol_v1.json")
LEDGER_PATH = os.path.join(_env.DATA_CURATED, "v2_verified_species_ledger.csv")
CACHE_DIR = os.path.join(_env.DATA_RAW, "uniprot_panel_proteins")
os.makedirs(CACHE_DIR, exist_ok=True)

OUT_PARQUET = os.path.join(_env.DATA_CURATED, "v2_protein_pfam_ledger.parquet")
OUT_COUNTS = os.path.join(_env.DATA_CURATED, "v2_protein_union_counts.csv")
OUT_AUDIT = os.path.join(_env.RESULTS_DIR, "v2_double_counting_audit.csv")

UNIPROT_STREAM_URL = "https://rest.uniprot.org/uniprotkb/stream"


def fetch_proteome_panel_proteins(up_id: str, pfam_list: list) -> tuple:
    """Download and cache per-protein (Entry, Length, Pfam) TSV for panel Pfams in one proteome."""
    cache_path = os.path.join(CACHE_DIR, f"{up_id}.tsv")
    if os.path.exists(cache_path) and os.path.getsize(cache_path) > 10:
        with open(cache_path, "r", encoding="utf-8") as f:
            first_line = f.readline().strip()
        if first_line.startswith("Entry\t"):
            return up_id, "cached", cache_path

    or_clause = " OR ".join(f"xref:pfam-{pf}" for pf in pfam_list)
    query = f"(proteome:{up_id}) AND ({or_clause})"
    params = {
        "query": query,
        "format": "tsv",
        "fields": "accession,length,xref_pfam",
    }

    last_err = None
    for attempt in range(5):
        try:
            r = requests.get(UNIPROT_STREAM_URL, params=params, timeout=90)
            if r.status_code == 200:
                text = r.text
                if text.startswith("Entry\t"):
                    tmp_path = cache_path + ".tmp"
                    with open(tmp_path, "w", encoding="utf-8") as f:
                        f.write(text)
                    os.replace(tmp_path, cache_path)
                    return up_id, "fetched", cache_path
                else:
                    last_err = f"Unexpected TSV header: {text[:80]!r}"
            elif r.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP {r.status_code}"
                time.sleep(2.0 * (attempt + 1))
            else:
                last_err = f"HTTP {r.status_code}: {r.text[:120]}"
                time.sleep(1.5)
        except Exception as exc:
            last_err = str(exc)
            time.sleep(2.0 * (attempt + 1))
    return up_id, f"FAILED:{last_err}", cache_path


def parse_pfam_set(pfam_str: str) -> set:
    if not isinstance(pfam_str, str) or not pfam_str.strip():
        return set()
    return {tok.strip() for tok in pfam_str.split(";") if tok.strip().startswith("PF")}


def main():
    with open(PROTOCOL_PATH, "r", encoding="utf-8") as f:
        proto = json.load(f)
    pfam_panel = proto["pfam_panel"]
    pfam_ids = sorted(pfam_panel.keys())
    assert len(pfam_ids) == 38, f"Expected 38 panel Pfams, got {len(pfam_ids)}"

    led = pd.read_csv(LEDGER_PATH)
    up_ids = led["up_id"].tolist()
    print(f"Target proteomes: {len(up_ids)} | Panel Pfams: {len(pfam_ids)}", flush=True)

    # Step 1: Parallel fetch with polite concurrency (6 threads)
    failed = []
    cached_n = 0
    fetched_n = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(fetch_proteome_panel_proteins, u, pfam_ids): u for u in up_ids}
        done = 0
        for fut in as_completed(futs):
            uid, status, _ = fut.result()
            done += 1
            if status == "cached":
                cached_n += 1
            elif status == "fetched":
                fetched_n += 1
            else:
                failed.append((uid, status))
            if done % 40 == 0 or done == len(up_ids):
                print(
                    f"  Progress: {done}/{len(up_ids)} (fetched={fetched_n}, cached={cached_n}, "
                    f"failed={len(failed)}, elapsed={time.time()-t0:.1f}s)",
                    flush=True,
                )

    if failed:
        print(f"Retrying {len(failed)} failed proteomes sequentially...", flush=True)
        still_failed = []
        for uid, _ in failed:
            time.sleep(1.5)
            _, st, _ = fetch_proteome_panel_proteins(uid, pfam_ids)
            if st not in ("cached", "fetched"):
                still_failed.append((uid, st))
        if still_failed:
            raise RuntimeError(f"Failed to fetch {len(still_failed)} proteomes: {still_failed[:10]}")

    # Step 2: Parse all 260 per-protein TSVs and compute unique-protein union & architectural counts
    module_pfams = {}
    for pf, meta in pfam_panel.items():
        module_pfams.setdefault(meta["module"], set()).add(pf)

    protein_rows = []
    summary_rows = []
    audit_rows = []

    for _, row in led.iterrows():
        up_id = row["up_id"]
        tsv_path = os.path.join(CACHE_DIR, f"{up_id}.tsv")
        dfp = pd.read_csv(tsv_path, sep="\t", dtype=str)
        # Deduplicate by Entry just in case
        dfp = dfp.drop_duplicates(subset=["Entry"]).copy()
        dfp["Length"] = pd.to_numeric(dfp["Length"], errors="coerce").fillna(0).astype(int)
        pf_sets = [parse_pfam_set(s) for s in dfp["Pfam"].fillna("")]
        dfp["pfam_set"] = pf_sets

        # Store compact protein-level ledger rows
        for acc, length, pset in zip(dfp["Entry"], dfp["Length"], pf_sets):
            panel_hits = sorted(pset.intersection(pfam_ids))
            if panel_hits:
                protein_rows.append((up_id, acc, int(length), ";".join(panel_hits)))

        rec = {
            "up_id": up_id,
            "accepted_species": row["accepted_species"],
            "clade": row["clade"],
            "phylum": row["phylum"],
            "kingdom": row["kingdom"],
            "proteins": int(row["proteins"]),
            "busco_pct": float(row["busco_pct"]),
            "mx_any": int(row["mx_any"]),
            "mx_strict": int(row["mx_strict"]),
            "mx_evidence_class": row["mx_evidence_class"],
            "oomycota_subgroup": row["oomycota_subgroup"],
            "panel_unique_proteins_total": len(dfp),
        }

        # Individual Pfam unique-protein counts
        pf_counts = {}
        for pf in pfam_ids:
            cnt = sum(1 for pset in pf_sets if pf in pset)
            pf_counts[pf] = cnt
            rec[f"{pf}_u"] = cnt

        # Module unique-protein UNION vs naive sum (exact double-count audit)
        for mod_name, mod_set in sorted(module_pfams.items()):
            union_cnt = sum(1 for pset in pf_sets if pset.intersection(mod_set))
            naive_sum = sum(pf_counts[pf] for pf in mod_set)
            rec[f"MOD_{mod_name}_union"] = union_cnt
            rec[f"MOD_{mod_name}_naivesum"] = naive_sum
            audit_rows.append({
                "up_id": up_id,
                "kingdom": row["kingdom"],
                "clade": row["clade"],
                "module": mod_name,
                "naive_domain_sum": naive_sum,
                "unique_protein_union": union_cnt,
                "double_counted_proteins": naive_sum - union_cnt,
                "inflation_pct": (100.0 * (naive_sum - union_cnt) / union_cnt) if union_cnt > 0 else 0.0,
            })

        # Architecture-verified subfamily counts (ZERO double counting!)
        lengths = dfp["Length"].values
        abcg_any = 0
        abcg_full_pdr = 0
        abcg_half = 0
        abcg_dual_pf = 0
        abcg_pf06422_only = 0
        abcg_pf01061_only = 0
        abcb_mdr = 0
        cyp_full300 = 0
        mfs_only = 0
        mfs_sugar_both = 0
        sugar_only = 0
        gst_union = 0
        xdh_union = 0

        for length, pset in zip(lengths, pf_sets):
            has_abc_tran = "PF00005" in pset
            has_6422 = "PF06422" in pset
            has_1061 = "PF01061" in pset
            if has_6422 or has_1061:
                abcg_any += 1
                if has_6422 and has_1061:
                    abcg_dual_pf += 1
                elif has_6422:
                    abcg_pf06422_only += 1
                else:
                    abcg_pf01061_only += 1
                if has_abc_tran and length >= 900:
                    abcg_full_pdr += 1
                elif has_abc_tran and 450 <= length < 900:
                    abcg_half += 1
            if has_abc_tran and ("PF00664" in pset) and length >= 450:
                abcb_mdr += 1
            if ("PF00067" in pset) and length >= 300:
                cyp_full300 += 1
            has_mfs = "PF07690" in pset
            has_sug = "PF00083" in pset
            if has_mfs and has_sug:
                mfs_sugar_both += 1
            elif has_mfs:
                mfs_only += 1
            elif has_sug:
                sugar_only += 1
            if ("PF00043" in pset) or ("PF02798" in pset):
                gst_union += 1
            if ("PF02738" in pset) or ("PF01315" in pset):
                xdh_union += 1

        rec["ABCG_Any_unique"] = abcg_any
        rec["ABCG_Full_PDR_unique"] = abcg_full_pdr
        rec["ABCG_Half_unique"] = abcg_half
        rec["ABCG_DualDomain_PF06422_PF01061"] = abcg_dual_pf
        rec["ABCG_PF06422_only"] = abcg_pf06422_only
        rec["ABCG_PF01061_only"] = abcg_pf01061_only
        rec["ABCB_MDR_unique"] = abcb_mdr
        rec["CYP450_Full300_unique"] = cyp_full300
        rec["MFS_1_only_unique"] = mfs_only
        rec["MFS_Sugar_dual_unique"] = mfs_sugar_both
        rec["Sugar_tr_only_unique"] = sugar_only
        rec["GST_unique"] = gst_union
        rec["XDH_unique"] = xdh_union

        # Composite log2 ratios on strictly deduplicated protein counts
        cyp_u = pf_counts["PF00067"]
        pf6422_u = pf_counts["PF06422"]
        pf1061_u = pf_counts["PF01061"]
        mfs_u = pf_counts["PF07690"]
        sug_u = pf_counts["PF00083"]

        rec["CYP_vs_ABCG_union_log2ratio"] = float(np.log2((cyp_u + 0.5) / (abcg_any + 0.5)))
        rec["CYP_vs_ABCG_FullPDR_log2ratio"] = float(np.log2((cyp_u + 0.5) / (abcg_full_pdr + 0.5)))
        rec["CYP_vs_PF06422_log2ratio"] = float(np.log2((cyp_u + 0.5) / (pf6422_u + 0.5)))
        rec["CYP_vs_PF01061_log2ratio"] = float(np.log2((cyp_u + 0.5) / (pf1061_u + 0.5)))
        rec["CYP300_vs_ABCG_union_log2ratio"] = float(np.log2((cyp_full300 + 0.5) / (abcg_any + 0.5)))
        rec["MFS_vs_Sugar_log2ratio"] = float(np.log2((mfs_u + 0.5) / (sug_u + 0.5)))
        rec["MFSonly_vs_Sugar_log2ratio"] = float(np.log2((mfs_only + 0.5) / (sug_u + 0.5)))

        summary_rows.append(rec)

    df_prot = pd.DataFrame(protein_rows, columns=["up_id", "accession", "length", "panel_pfams"])
    df_prot.to_parquet(OUT_PARQUET, index=False)

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(OUT_COUNTS, index=False)

    df_aud = pd.DataFrame(audit_rows)
    df_aud.to_csv(OUT_AUDIT, index=False)

    print(f"\nSaved {len(df_prot):,} unique panel proteins -> {OUT_PARQUET}")
    print(f"Saved {len(df_sum)} proteome summary rows -> {OUT_COUNTS}")

    print("\n================ DOUBLE-COUNTING ELIMINATION AUDIT (v1 Naive Sum vs. v2 Unique Union) ================")
    aud_grp = df_aud.groupby(["kingdom", "module"]).agg(
        median_naive=("naive_domain_sum", "median"),
        median_union=("unique_protein_union", "median"),
        median_inflation_pct=("inflation_pct", "median"),
        max_inflation_pct=("inflation_pct", "max"),
    ).reset_index()
    print(aud_grp.to_string(index=False))

    print("\n================ ARCHITECTURE-VERIFIED ABC-G & MFS/SUGAR SUMMARY ================")
    for kg, g in df_sum.groupby("kingdom"):
        print(
            f"  {kg:12s} (n={len(g):3d}): "
            f"ABCG_Any med={g['ABCG_Any_unique'].median():.1f} | "
            f"Dual(PF06422+PF01061) med={g['ABCG_DualDomain_PF06422_PF01061'].median():.1f} | "
            f"Full_PDR(>=900aa) med={g['ABCG_Full_PDR_unique'].median():.1f} | "
            f"Half(450-899aa) med={g['ABCG_Half_unique'].median():.1f} | "
            f"MFS_Sugar_dual med={g['MFS_Sugar_dual_unique'].median():.1f}"
        )


if __name__ == "__main__":
    main()
