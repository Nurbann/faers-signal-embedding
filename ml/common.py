"""
Shared helper functions for the ML scripts.

Every ML step uses these functions, so all steps work the same way and the checks in
step 3 (ablation, stability) can re-run the same code with different settings.

Input:  handoff/signal_embeddings.parquet (made by export_handoff.py)
        handoff/embedding_audit.parquet
        handoff/signal_features.parquet
Output: everything goes to outputs/ml/
"""

from pathlib import Path

import numpy as np
import pandas as pd

REPO_PATH = Path(__file__).parent.parent
HANDOFF_PATH = REPO_PATH / "handoff"
OUTPUT_PATH = REPO_PATH / "outputs" / "ml"

# fixed random seed, so every run gives the same answer (PDF: random_state=42)
SEED = 42

# The 8 dimensions
FEATURES = [
    "signal_strength",            # S
    "comparator_robustness",      # R
    "persistence",                # P
    "trend",                      # T
    "volatility",                 # V
    "demographic_heterogeneity",  # H
    "class_anomaly",              # C
    "uncertainty",                # U
]
SHORT = dict(zip(FEATURES, "SRPTVHCU"))

# Ablation models: which dimensions each model is allowed to see.
MODELS = {
    "A: S only":            ["signal_strength"],
    "B: S + temporal":      ["signal_strength", "persistence", "trend", "volatility"],
    "C: S + R + C":         ["signal_strength", "comparator_robustness", "class_anomaly"],
    "D: all 8":             FEATURES,
}


def load_signals():
    """One row per Drug x Outcome pair that has all 8 dimensions (12,287 pairs), with the raw,
    scaled and 0-100 columns, plus the plain ROR numbers so the ML can be compared with ROR."""
    path = HANDOFF_PATH / "signal_embeddings.parquet"
    if not path.exists():
        raise SystemExit("handoff/signal_embeddings.parquet not found - run "
                         "python run_pipeline.py and python export_handoff.py first.")
    df = pd.read_parquet(path)
    audit = pd.read_parquet(HANDOFF_PATH / "embedding_audit.parquet",
                            columns=["canonical_drug", "pt", "ror_global", "ror_global_low"])
    df = df.merge(audit, on=["canonical_drug", "pt"], how="left", validate="one_to_one")
    df["pair"] = df["canonical_drug"] + " -> " + df["pt"]
    return df.sort_values(["canonical_drug", "pt"]).reset_index(drop=True)


def matrix(df, cols=FEATURES):
    """The robust-scaled numbers the ML uses ((x - median) / IQR, made in section 14).
    RobustScaler scales each column on its own, so a subset of columns (for the ablation)
    is scaled exactly the same as in the full model."""
    return df[[c + "_scaled" for c in cols]].to_numpy(dtype=float)



# The four ML methods. 
# Each takes the matrix X (one row per pair) and returns plain arrays.

def nearest_neighbours(X, k=15, metric="cosine"):
    """Look-alikes (PDF section 18): for every pair, the k most similar other pairs.
    Returns (idx, similarity): idx[i] = row numbers of i's neighbours, nearest first.
    For cosine, similarity = 1 - distance (1 = same direction). For euclidean it's -distance."""
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k + 1, metric=metric).fit(X)
    dist, idx = nn.kneighbors(X)
    # Remove each pair itself. Usually it's in column 0, but if two pairs have identical
    # numbers the order of ties is arbitrary, so remove it by value, not by position.
    out_idx = np.empty((len(X), k), dtype=int)
    out_dist = np.empty((len(X), k))
    for i in range(len(X)):
        keep = idx[i] != i
        out_idx[i] = idx[i][keep][:k]
        out_dist[i] = dist[i][keep][:k]
    sim = 1 - out_dist if metric == "cosine" else -out_dist
    return out_idx, sim


# Look-alike filters
NEIGHBOUR_MODES = {
    "any":         "any pair (unrestricted)",
    "other_drug":  "other drugs only",
    "same_pt":     "same side effect, other drugs",
    "same_class":  "same drug class only",
    "other_class": "other drug classes only",
}


def filtered_neighbours(X, drug, pt, cls, mode, k=15, chunk=1000):
    """Look-alikes with a filter (PDF section 18.2), by cosine similarity, exact (every pair is
    compared with every other pair). drug, pt, cls: one value per row of X.
    Returns a list of (row, neighbour_row, rank, similarity). Some filters leave fewer than k
    candidates (e.g. a side effect reported with only 2 of our drugs), so a pair can get
    fewer than k look-alikes, or none."""
    if mode not in NEIGHBOUR_MODES:
        raise ValueError(f"unknown mode {mode}")
    norm = np.linalg.norm(X, axis=1, keepdims=True)
    # unit length, so U @ U.T = cosine similarity
    U = X / np.where(norm == 0, 1, norm)
    out = []
    for start in range(0, len(X), chunk):
        rows = np.arange(start, min(start + chunk, len(X)))
        sim = U[rows] @ U.T
        allowed = np.ones(sim.shape, dtype=bool)
        # never the pair itself
        allowed[np.arange(len(rows)), rows] = False
        if mode in ("other_drug", "same_pt"):
            allowed &= drug[rows, None] != drug[None, :]
        if mode == "same_pt":
            allowed &= pt[rows, None] == pt[None, :]
        if mode == "same_class":
            allowed &= cls[rows, None] == cls[None, :]
        if mode == "other_class":
            allowed &= cls[rows, None] != cls[None, :]
        sim = np.where(allowed, sim, -np.inf)
        # the k best, unordered
        top = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        for j, i in enumerate(rows):
            # drop "not allowed"
            cand = top[j][np.isfinite(sim[j, top[j]])]
            # best first; ties by row
            cand = cand[np.lexsort((cand, -sim[j, cand]))]
            out.extend((i, c, r, sim[j, c]) for r, c in enumerate(cand, start=1))
    return out


def anomaly_scores(X, seed=SEED, n_trees=500):
    """Odd ones out (PDF section 17): Isolation Forest. Returns (raw, percentile).
    raw: bigger = more unusual (= -decision_function). percentile: 0-100, e.g. 97 = more
    unusual than 97% of pairs."""
    from sklearn.ensemble import IsolationForest
    iso = IsolationForest(n_estimators=n_trees, contamination="auto", random_state=seed, n_jobs=-1)
    iso.fit(X)
    raw = -iso.decision_function(X)
    pct = pd.Series(raw).rank(pct=True).to_numpy() * 100
    return raw, pct


def umap_map(X, n_neighbors=25, min_dist=0.1, metric="euclidean", seed=SEED):
    """The 2-D map (PDF section 15). For pictures only, never for deciding anything.

    Reproducibility: UMAP's own neighbour search is approximate (pynndescent), and in testing
    it gave different maps from run to run even with a fixed seed. So the neighbours are
    found EXACTLY with scikit-learn (always the same answer, and quick for our data sizes)
    and handed to UMAP. compatibility_layout=True fixes UMAP's layout method to the current
    (0.5.x) one, so a future umap-learn default change can't silently change the map."""
    import umap
    from sklearn.neighbors import NearestNeighbors
    dist, idx = NearestNeighbors(n_neighbors=n_neighbors, metric=metric,
                                 algorithm="brute").fit(X).kneighbors(X)
    reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, n_components=2,
                        metric=metric, random_state=seed, precomputed_knn=(idx, dist, None),
                        compatibility_layout=True)
    return reducer.fit_transform(X)


def hdbscan_groups(X, min_cluster_size=30, min_samples=10):
    """Groups (PDF section 16): HDBSCAN. Returns (labels, probabilities). -1 = noise
    (belongs to no group)."""
    from sklearn.cluster import HDBSCAN
    # copy=True: HDBSCAN works on its own copy, so it can never change X, which later steps reuse.
    model = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples,
                    cluster_selection_method="eom", copy=True)
    labels = model.fit_predict(X)
    return labels, model.probabilities_


def save(df, name):
    """Save a table to outputs/ml/<name>.parquet and say so."""
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_PATH / f"{name}.parquet"
    df.to_parquet(path, index=False)
    print(f"  saved {path.relative_to(REPO_PATH)} ({len(df):,} rows)")
