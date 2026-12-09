"""
Step 2 of ML. The four ML methods on the 12,287 Drug x Outcome pairs.

1. Look-alikes      nearest neighbours, cosine similarity, 15 per pair (ML guide 3.8), for
                    each of the 5 filters (any pair, other drugs only, same side
                    effect, same class, other classes). Column "mode" says which filter.
2. Odd ones out     Isolation Forest, 500 trees, seed 42
3. Map              UMAP, 25 neighbours, min_dist 0.1, seed 42
4. Groups           HDBSCAN two ways:
                      main    on the 8 numbers, min group 30, min_samples 10
                      check   on the 2-D map, min group 400
Then: describe each group by its median numbers,
and compare the "odd ones out" ranking with a plain ROR ranking.

Run:  python ml/step2_signal_ml.py
Saves outputs/ml/signal_ml.parquet, signal_neighbours.parquet, cluster_profiles.parquet,
      map_cluster_profiles.parquet, anomaly_vs_ror_case_studies.parquet
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from common import (FEATURES, SHORT, NEIGHBOUR_MODES, load_signals, matrix, nearest_neighbours,
                    filtered_neighbours, anomaly_scores, umap_map, hdbscan_groups, save)

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 60)

df = load_signals()
X = matrix(df)
print(f"{len(df):,} pairs x {X.shape[1]} numbers")

# 1. Look-alikes
print("\n1. Look-alikes (15 nearest, cosine), for each filter of PDF 18.2")
K = 15
drugs, pts, classes = (df[c].to_numpy() for c in ("canonical_drug", "pt", "drug_class"))
tables = []
for mode, label in NEIGHBOUR_MODES.items():
    rows = filtered_neighbours(X, drugs, pts, classes, mode, k=K)
    t = pd.DataFrame(rows, columns=["row", "nrow", "rank", "similarity"])
    counts = t.groupby("row").size().reindex(range(len(df)), fill_value=0)
    print(f"  {label:<32} pairs with a full 15: {(counts == K).mean():6.1%} | with none: {(counts == 0).mean():6.1%}")
    tables.append(pd.DataFrame({
        "mode": mode,
        "canonical_drug": drugs[t["row"]], "pt": pts[t["row"]], "rank": t["rank"].to_numpy(),
        "neighbour_drug": drugs[t["nrow"]], "neighbour_pt": pts[t["nrow"]],
        "neighbour_class": classes[t["nrow"]], "similarity": t["similarity"].to_numpy()}))
neighbours = pd.concat(tables, ignore_index=True)

# Self-check: the unfiltered list should match scikit-learn's own nearest-neighbour search.
idx, _ = nearest_neighbours(X, k=K, metric="cosine")
mine = pd.DataFrame(filtered_neighbours(X, drugs, pts, classes, "any", k=K),
                    columns=["row", "nrow", "rank", "similarity"]).groupby("row")["nrow"].apply(set)
same = np.mean([mine[i] == set(idx[i]) for i in range(len(df))])
print(f"  Check: unfiltered look-alikes identical to scikit-learn's for {same:.1%} of pairs")

for drug, pt in [("lisinopril", "ANGIOEDEMA"), ("simvastatin", "RHABDOMYOLYSIS"),
                 ("levofloxacin", "TENDON RUPTURE")]:
    print(f"\n  {drug} -> {pt}:")
    for mode in ("any", "same_pt", "other_class"):
        show = neighbours[(neighbours["mode"] == mode) & (neighbours.canonical_drug == drug)
                          & (neighbours.pt == pt)].head(5 if mode == "any" else 3)
        print(f"    [{NEIGHBOUR_MODES[mode]}]")
        for r in show.itertuples():
            print(f"      {r.rank:>2}. {r.neighbour_drug} -> {r.neighbour_pt.lower()}  ({r.similarity:.2f})")

# 2. Odd ones out
print("\n2. Odd ones out (Isolation Forest)")
df["anomaly_raw"], df["anomaly_pct"] = anomaly_scores(X)

# 3. Map
print("3. Map (UMAP) - takes a minute")
xy = umap_map(X)
df["umap_1"], df["umap_2"] = xy[:, 0], xy[:, 1]

# 4. Groups
print("4. Groups (HDBSCAN)")
df["cluster"], df["cluster_probability"] = hdbscan_groups(X, min_cluster_size=30, min_samples=10)
df["cluster_on_map"], _ = hdbscan_groups(xy, min_cluster_size=400, min_samples=10)
for col, label in [("cluster", "on the 8 numbers (main, PDF)"), ("cluster_on_map", "on the 2-D map (ML guide)")]:
    n = df[col].max() + 1
    print(f"  {label}: {n} groups, {100 * (df[col] == -1).mean():.1f}% noise")

# Describe each main group by the median of its 8 numbers (0-100 scores are easier to read:
# 50 = a typical pair, 90 = higher than 90% of pairs). Also its biggest drugs / body systems.
score_cols = [c + "_score" for c in FEATURES]
profiles = (df.groupby("cluster")
              .agg(pairs=("pair", "size"),
                   median_reports=("n_reports", "median"),
                   median_ror=("ror_global", "median"),
                   **{SHORT[c]: (c + "_score", "median") for c in FEATURES}))
tops = df.groupby("cluster").agg(
    top_classes=("drug_class", lambda s: ", ".join(f"{k} {v:.0%}" for k, v in s.value_counts(normalize=True).head(2).items())),
    top_body_systems=("soc", lambda s: ", ".join(f"{str(k)[:30]} {v:.0%}" for k, v in s.value_counts(normalize=True).head(2).items())),
    examples=("pair", lambda s: "; ".join(s.sample(min(3, len(s)), random_state=0).str.lower())),
)
profiles = profiles.join(tops).reset_index()
print("\n  Group profiles, groups on the 8 numbers (median 0-100 score of each number; -1 = noise):")
print(profiles.drop(columns=["examples"]).round(1).to_string(index=False))

# The same description for the groups found on the 2-D map.
map_profiles = (df.groupby("cluster_on_map")
                  .agg(pairs=("pair", "size"),
                       median_reports=("n_reports", "median"),
                       median_ror=("ror_global", "median"),
                       pct_signals=("ror_global_low", lambda s: 100 * (s > 1).mean()),
                       **{SHORT[c]: (c + "_score", "median") for c in FEATURES})
                  .reset_index())
print("\n  Group profiles, groups on the 2-D map (pct_signals = % with lower CI above 1):")
print(map_profiles.round(1).to_string(index=False))

# Compare the odd-ones-out ranking with a plain ROR ranking (the project's main question).
print("\n5. Odd ones out vs plain ROR ranking")
df["ror_pct"] = df["ror_global"].rank(pct=True) * 100
rho = spearmanr(df["anomaly_pct"], df["ror_pct"]).statistic
rho_abs = spearmanr(df["anomaly_pct"], np.abs(np.log(df["ror_global"]))).statistic
top_anom = df["anomaly_pct"] >= 95
top_ror = df["ror_pct"] >= 95
overlap = (top_anom & top_ror).sum() / top_anom.sum()
print(f"  Rank agreement with ROR: {rho:+.2f} (with distance of ROR from 1: {rho_abs:+.2f})")
print(f"  Of the top 5% most unusual pairs, {overlap:.0%} are also in the top 5% by ROR")

# Case studies: very unusual (top 5%) but only a moderate ROR (between 2 and 5), signal, 20+ reports.
case = df[top_anom & df["ror_global"].between(2, 5) & (df["ror_global_low"] > 1) & (df["n_reports"] >= 20)]
case = case.sort_values("anomaly_pct", ascending=False)
print(f"\n  {len(case)} pairs are very unusual but have only a moderate ROR (2-5). Top 10:")
cols = ["canonical_drug", "pt", "n_reports", "ror_global", "anomaly_pct"] + [c + "_score" for c in FEATURES]
show = case[cols].head(10).rename(columns={c + "_score": SHORT[c] for c in FEATURES})
print(show.round(1).to_string(index=False))

# Save
print()
keep = ["canonical_drug", "drug_class", "pt", "soc", "n_reports", "ror_global", "ror_global_low",
        "anomaly_raw", "anomaly_pct", "ror_pct", "umap_1", "umap_2", "cluster", "cluster_probability",
        "cluster_on_map"]
save(df[keep], "signal_ml")
save(neighbours, "signal_neighbours")
save(profiles, "cluster_profiles")
save(map_profiles, "map_cluster_profiles")
save(case[["canonical_drug", "drug_class", "pt", "soc", "n_reports", "ror_global", "anomaly_pct"]
          + [c + "_score" for c in FEATURES]], "anomaly_vs_ror_case_studies")
