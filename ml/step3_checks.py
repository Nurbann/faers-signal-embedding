"""
Step 3 of ML. Checking the ML results.

A. Are there real groups at all?   k-means silhouette (vs made-up data with 3 real groups),
                                   Gaussian mixture BIC for 1-12 groups
B. Is the map trustworthy/stable?  UMAP trustworthiness for 3 seeds and 9 settings
                                   (n_neighbors 15/25/50 x min_dist 0/0.1/0.3),
                                   plus cosine instead of euclidean distance
C. Are the groups stable?          ARI between the map groups from different seeds, and on
                                   random 80% subsets
D. Are the odd-ones-out stable?    rank agreement of anomaly scores across seeds and 80% subsets
E. Are the look-alikes stable?     share of the 15 look-alikes that stay the same with
                                   euclidean instead of cosine, or with one number hidden
F. Ablation, models A-D (PDF 21.3) Does adding dimensions change what the ML finds, compared
                                   with strength (S) alone?

Note on "perturbation": the PDF suggests resampling reports, which means rebuilding every
feature from the pipeline. Here we resample pairs instead (quicker, standard for checking
that a clustering doesn't hinge on a few points). Report-level bootstrap is a later step.

Run:  python ml/step3_checks.py
Saves outputs/ml/check_*.parquet
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.manifold import trustworthiness
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture

sys.path.insert(0, str(Path(__file__).parent))
from common import (FEATURES, MODELS, SEED, load_signals, matrix, nearest_neighbours,
                    anomaly_scores, umap_map, hdbscan_groups, save)

pd.set_option("display.width", 200)
rng = np.random.default_rng(SEED)
df = load_signals()
X = matrix(df)
n = len(X)
# trustworthiness is slow on all 12k
TRUST_SAMPLE = rng.choice(n, size=3000, replace=False)


def ari_on_shared(a, b):
    """Agreement of two groupings (1 = identical, 0 = no better than chance), using only
    points that are in a group (not noise) in both."""
    both = (a != -1) & (b != -1)
    return adjusted_rand_score(a[both], b[both]) if both.sum() > 1 else np.nan


def trust(xy):
    """How well the 2-D map keeps each pair's real neighbours (1 = perfectly, ~0.5 = random)."""
    return trustworthiness(X[TRUST_SAMPLE], xy[TRUST_SAMPLE], n_neighbors=15)


# A. Real groups?
print("\nA. ARE THERE REAL GROUPS?")
toy, _ = make_blobs(n_samples=3000, centers=3, cluster_std=0.6, random_state=1)
rows = []
for k in (3, 5, 8):
    s_toy = silhouette_score(toy, KMeans(k, n_init=10, random_state=0).fit_predict(toy))
    s_sig = silhouette_score(X, KMeans(k, n_init=10, random_state=0).fit_predict(X),
                             sample_size=5000, random_state=0)
    rows.append(("kmeans_silhouette", k, s_toy, s_sig))
    print(f"  k = {k}: silhouette made-up data {s_toy:.2f} | our 8 numbers {s_sig:.2f}  "
          "(near 1 = clear groups, near 0 = one smooth spread)")
bics = []
for g in range(1, 13):
    bic = GaussianMixture(g, random_state=0, n_init=2).fit(X).bic(X)
    bics.append(bic)
    rows.append(("gmm_bic", g, np.nan, bic))
best = int(np.argmin(bics)) + 1
print(f"  Gaussian mixture: best number of groups by BIC = {best} of 1-12 "
      f"({'at or near the top of the range: no clear small number of groups' if best >= 10 else 'a clear number of groups'})")
save(pd.DataFrame(rows, columns=["check", "k", "made_up_data", "our_data"]), "check_real_groups")

# B + C. Map trustworthiness and group stability
print("\nB. MAP: trustworthiness for different seeds and settings (takes a while)")
maps, map_groups, rows = {}, {}, []
for seed in (SEED, 1, 2):
    xy = umap_map(X, seed=seed)
    maps[seed] = xy
    map_groups[seed], _ = hdbscan_groups(xy, min_cluster_size=400, min_samples=10)
    rows.append(("seed", seed, 25, 0.1, trust(xy), map_groups[seed].max() + 1,
                 100 * (map_groups[seed] == -1).mean()))
    print(f"  seed {seed:>2}: trustworthiness {rows[-1][4]:.3f}, {rows[-1][5]} map groups, {rows[-1][6]:.1f}% noise")
for nn_ in (15, 25, 50):
    for md in (0.0, 0.1, 0.3):
        xy = maps[SEED] if (nn_, md) == (25, 0.1) else umap_map(X, n_neighbors=nn_, min_dist=md)
        rows.append(("setting", SEED, nn_, md, trust(xy), np.nan, np.nan))
        print(f"  n_neighbors {nn_:>2}, min_dist {md}: trustworthiness {rows[-1][4]:.3f}")
# PDF 15.2 also asks for cosine instead of euclidean distance (cosine looks only at the
# pattern of the 8 numbers, not their size). Trustworthiness is measured both ways: with
# euclidean (same yardstick as above) and with cosine (the map's own idea of "near").
xy_cos = umap_map(X, metric="cosine")
g_cos, _ = hdbscan_groups(xy_cos, min_cluster_size=400, min_samples=10)
t_cos = trustworthiness(X[TRUST_SAMPLE], xy_cos[TRUST_SAMPLE], n_neighbors=15, metric="cosine")
rows.append(("metric cosine (trust measured euclidean)", SEED, 25, 0.1, trust(xy_cos),
             g_cos.max() + 1, 100 * (g_cos == -1).mean()))
rows.append(("metric cosine (trust measured cosine)", SEED, 25, 0.1, t_cos, np.nan, np.nan))
t_euc_cos = trustworthiness(X[TRUST_SAMPLE], maps[SEED][TRUST_SAMPLE], n_neighbors=15, metric="cosine")
rows.append(("metric euclidean (trust measured cosine)", SEED, 25, 0.1, t_euc_cos, np.nan, np.nan))
print(f"  cosine map: trustworthiness {rows[-3][4]:.3f} (euclidean yardstick), {t_cos:.3f} "
      f"(cosine yardstick; the euclidean map scores {t_euc_cos:.3f} on it); "
      f"{rows[-3][5]} map groups, {rows[-3][6]:.1f}% noise")
save(pd.DataFrame(rows, columns=["check", "seed", "n_neighbors", "min_dist", "trustworthiness",
                                 "groups", "pct_noise"]), "check_map")

print("\nC. GROUP STABILITY (ARI: 1 = same groups, 0 = chance)")
rows = []
for seed in (1, 2):
    a = ari_on_shared(map_groups[SEED], map_groups[seed])
    rows.append(("map groups, other UMAP seed", seed, a))
    print(f"  map groups, seed 42 vs seed {seed}: ARI {a:.2f}")
full8, _ = hdbscan_groups(X, 30, 10)
for rep in range(5):
    keep = np.sort(rng.choice(n, size=int(0.8 * n), replace=False))
    sub_map, _ = hdbscan_groups(maps[SEED][keep], 400, 10)
    sub8, _ = hdbscan_groups(X[keep], 30, 10)
    rows.append(("map groups, 80% subset", rep, ari_on_shared(map_groups[SEED][keep], sub_map)))
    rows.append(("8-number groups, 80% subset", rep, ari_on_shared(full8[keep], sub8)))
res = pd.DataFrame(rows, columns=["check", "rep", "ari"])
print(res.groupby("check")["ari"].agg(["mean", "min", "max"]).round(2).to_string())
save(res, "check_group_stability")

# D. Anomaly stability
print("\nD. ODD-ONES-OUT STABILITY (rank agreement, 1 = identical ranking)")
_, base = anomaly_scores(X, seed=SEED)
rows = []
for seed in range(1, 5):
    _, other = anomaly_scores(X, seed=seed)
    rows.append(("other seed", seed, spearmanr(base, other).statistic,
                 ((base >= 95) & (other >= 95)).sum() / (base >= 95).sum()))
from sklearn.ensemble import IsolationForest
for rep in range(3):
    keep = rng.choice(n, size=int(0.8 * n), replace=False)
    iso = IsolationForest(n_estimators=500, random_state=SEED, n_jobs=-1).fit(X[keep])
    other = pd.Series(-iso.decision_function(X)).rank(pct=True).to_numpy() * 100
    rows.append(("fit on 80% subset", rep, spearmanr(base, other).statistic,
                 ((base >= 95) & (other >= 95)).sum() / (base >= 95).sum()))
res = pd.DataFrame(rows, columns=["check", "rep", "rank_agreement", "top5pct_overlap"])
print(res.groupby("check")[["rank_agreement", "top5pct_overlap"]].mean().round(2).to_string())
save(res, "check_anomaly_stability")

# E. Look-alike stability
# Removing random pairs is NOT a real test for look-alikes: a look-alike that is still there
# always stays in the top 15 (removing others can only move it up), so it would show 100%.
# A real test of the PDF's kind (resampling reports) needs the pipeline re-run; that's a
# later step. Here we test how much the look-alikes depend on our choices instead:
#  - cosine vs euclidean distance
#  - hiding one of the 8 numbers at a time (shows which numbers drive the look-alikes)
print("\nE. LOOK-ALIKE STABILITY (share of the 15 look-alikes that stay the same)")
K = 15
full_idx, _ = nearest_neighbours(X, k=K)


def overlap(a, b):
    return float(np.mean([len(set(x) & set(y)) / K for x, y in zip(a, b)]))


rows = []
euc_idx, _ = nearest_neighbours(X, k=K, metric="euclidean")
rows.append(("euclidean instead of cosine", overlap(full_idx, euc_idx)))
for col in FEATURES:
    idx_wo, _ = nearest_neighbours(matrix(df, [c for c in FEATURES if c != col]), k=K)
    rows.append((f"without {col}", overlap(full_idx, idx_wo)))
res = pd.DataFrame(rows, columns=["change", "share_same"])
print(res.round(2).to_string(index=False))
print("  (low share when a number is hidden = that number matters a lot for the look-alikes)")
save(res, "check_neighbour_stability")

# F. Ablation
# For every model we measure:
#  - look-alikes: share that are the same side effect in another drug / the same body system /
#    the same drug. Euclidean distance is used for all four models, because cosine similarity
#    in 1 dimension (model A) can only say "same sign or not". Model D with cosine is added.
#  - odd ones out: how closely the anomaly ranking follows ROR, and overlap of the top 5%.
#  - groups: how many groups HDBSCAN finds on the model's numbers, and % noise.
print("\nF. ABLATION (models A-D, PDF 21.3)")
drug = df["canonical_drug"].to_numpy(); pt = df["pt"].to_numpy()
soc = df["soc"].fillna("unknown").to_numpy(); cls = df["drug_class"].to_numpy()
ror_pct = df["ror_global"].rank(pct=True).to_numpy() * 100


def coherence(idx):
    return {
        "same_side_effect_other_drug": (pt[idx] == pt[:, None]).mean(),
        "same_body_system": (soc[idx] == soc[:, None]).mean(),
        "same_drug": (drug[idx] == drug[:, None]).mean(),
        "same_class": (cls[idx] == cls[:, None]).mean(),
    }


rand_idx = rng.integers(0, n, size=(n, K))
rows = [{"model": "random look-alikes (chance level)", **coherence(rand_idx)}]
for name, cols in list(MODELS.items()) + [("D: all 8 (cosine)", FEATURES)]:
    Xm = matrix(df, cols)
    metric = "cosine" if "cosine" in name else "euclidean"
    idx, _ = nearest_neighbours(Xm, k=K, metric=metric)
    row = {"model": name, **coherence(idx)}
    if "cosine" not in name:
        _, a = anomaly_scores(Xm)
        row["anomaly_vs_ror_rank_agreement"] = spearmanr(a, ror_pct).statistic
        row["top5pct_anomalies_also_top5pct_ror"] = ((a >= 95) & (ror_pct >= 95)).sum() / (a >= 95).sum()
        g, _ = hdbscan_groups(Xm, 30, 10)
        row["groups"] = g.max() + 1
        row["pct_noise"] = 100 * (g == -1).mean()
    rows.append(row)
abl = pd.DataFrame(rows)
print(abl.round(3).to_string(index=False))
save(abl, "check_ablation")
