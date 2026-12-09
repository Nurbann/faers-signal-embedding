"""
Step 4 of ML. Side-effect families and drug groups.

These two levels use ALL 55 drugs (not just the 29 in the 8-number table), because they only
need the ROR against the curated universe from section 8.

Building the profiles:
- Start from signal_features, curated_universe comparator.
- A pair counts if it is reported disproportionately (lower 95% CI of ROR above 1).
- Value = ln(ROR), with ROR capped at 1,000 so a few huge RORs don't swamp the rest.
  Pairs that don't count get 0.
- Each profile is divided by its length, so we compare the pattern, not the size.

Side-effect families: each side effect = a row of 55 numbers (one per drug), 5+ reports per
  pair. UMAP (30 neighbours, cosine) -> HDBSCAN on the map (min group 25, min_samples 5).
Drug groups: each drug = a row of numbers (one per side effect), 10+ reports per pair, only
  side effects that 2+ drugs share. Hierarchical clustering, average linkage, cosine,
  cut into 12 groups.

Checks:
- Not chance: is a family's side effects led by the same drug class more often than when
  the class labels are shuffled (500 shuffles)? Is a drug's most similar drug in its own
  class more often than with shuffled labels?
- Stable: re-run the families with 3 other random seeds and compare (ARI).

Run:  python ml/step4_events_and_drugs.py
Saves outputs/ml/event_families.parquet, drug_groups.parquet, drug_similarity.parquet,
      check_events_and_drugs.parquet, plus check_shuffles.parquet and drug_tree.parquet
      (used only by the charts)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).parent))
from common import HANDOFF_PATH, SEED, umap_map, hdbscan_groups, save

N_SHUFFLES = 500
rng = np.random.default_rng(SEED)

sf = pd.read_parquet(HANDOFF_PATH / "signal_features.parquet")
sf = sf[sf["comparator"] == "curated_universe"].copy()
drug_class = sf.drop_duplicates("canonical_drug").set_index("canonical_drug")["drug_class"]
pt_soc = sf.drop_duplicates("pt").set_index("pt")["soc"]
sf["v"] = np.where(sf["ror_low"] > 1, np.log(sf["ror"].clip(upper=1000)), 0.0)


def profiles(min_reports, index, columns):
    """Rows = index, columns = columns, values = ln(ROR) if disproportionate else 0,
    then each row divided by its length. Rows that are all 0 are dropped."""
    m = sf[sf["a"] >= min_reports].pivot_table(index=index, columns=columns, values="v",
                                               fill_value=0, aggfunc="max")
    m = m.loc[(m > 0).any(axis=1)].sort_index()
    X = m.to_numpy()
    return m, X / np.linalg.norm(X, axis=1, keepdims=True)


def ari_on_shared(a, b):
    both = (a != -1) & (b != -1)
    return adjusted_rand_score(a[both], b[both])


checks = []

# Side-effect families
print("SIDE-EFFECT FAMILIES")
M, X = profiles(5, "pt", "canonical_drug")
xy = umap_map(X, n_neighbors=30, min_dist=0.1, metric="cosine", seed=SEED)
family, _ = hdbscan_groups(xy, min_cluster_size=25, min_samples=5)
print(f"  {M.shape[0]:,} side effects x {M.shape[1]} drugs -> {family.max() + 1} families, "
      f"{(family == -1).mean():.1%} in no family")
checks += [("event families", "families", family.max() + 1), ("event families", "pct_no_family", 100 * (family == -1).mean())]

# Which drug "leads" each side effect (biggest value) and its class.
lead_drug = M.columns.to_numpy()[M.to_numpy().argmax(axis=1)]
lead_class = drug_class.reindex(lead_drug).to_numpy()


def share_led_by_family_class(labels, classes):
    """Share of side effects (in a family) whose leading class is their family's most
    common leading class."""
    t = pd.DataFrame({"f": labels, "c": classes})
    t = t[t["f"] != -1]
    top = t.groupby("f")["c"].agg(lambda s: s.value_counts().index[0])
    return (t["c"] == t["f"].map(top)).mean()


observed = share_led_by_family_class(family, lead_class)
shuffled = [share_led_by_family_class(family, rng.permutation(lead_class)) for _ in range(N_SHUFFLES)]
print(f"  Not chance: side effects led by their family's main class {observed:.0%} | "
      f"shuffled {np.mean(shuffled):.0%} (highest of {N_SHUFFLES}: {np.max(shuffled):.0%})")
shuffle_rows = [("event families", i, v) for i, v in enumerate(shuffled)]   # kept for the chart
checks += [("event families", "same_class_observed", observed),
           ("event families", "same_class_shuffled_mean", float(np.mean(shuffled))),
           ("event families", "same_class_shuffled_max", float(np.max(shuffled)))]

for seed in (1, 2, 3):
    other, _ = hdbscan_groups(umap_map(X, n_neighbors=30, min_dist=0.1, metric="cosine", seed=seed), 25, 5)
    a = ari_on_shared(family, other)
    checks.append(("event families", f"ari_vs_seed_{seed}", a))
    print(f"  Stable: seed {SEED} vs seed {seed}: ARI {a:.2f}")

events = pd.DataFrame({"pt": M.index, "soc": pt_soc.reindex(M.index).to_numpy(), "family": family,
                       "umap_1": xy[:, 0], "umap_2": xy[:, 1], "leading_drug": lead_drug,
                       "leading_class": lead_class,
                       "drugs_reporting_it": (M.to_numpy() > 0).sum(axis=1)})
# Short description of each family: its main drugs and example side effects.
fam_desc = (events[events.family != -1].groupby("family")
            .agg(size=("pt", "size"),
                 main_drugs=("leading_drug", lambda s: ", ".join(s.value_counts().index[:3])),
                 examples=("pt", lambda s: ", ".join(s.str.lower().head(4)))))
events = events.merge(fam_desc[["main_drugs"]].rename(columns={"main_drugs": "family_main_drugs"}),
                      left_on="family", right_index=True, how="left")
for pt in ["TOE AMPUTATION", "TENDON RUPTURE", "ANGIOEDEMA", "RHABDOMYOLYSIS", "DIABETIC KETOACIDOSIS"]:
    if pt in set(events.pt):
        f = events.loc[events.pt == pt, "family"].iloc[0]
        if f == -1:
            print(f"  {pt.lower()}: in no family")
        else:
            same = events[events.family == f]
            print(f"  {pt.lower()}: family {f} ({len(same)} side effects, led by {fam_desc.loc[f, 'main_drugs']}), "
                  f"e.g. {', '.join(same.pt.str.lower().head(5))}")
save(events, "event_families")

# Drug groups
print("\nDRUG GROUPS")
D, XD = profiles(10, "canonical_drug", "pt")
D = D.loc[:, (D > 0).sum(axis=0) >= 2]                        # side effects shared by 2+ drugs
XD = D.to_numpy(); XD = XD / np.linalg.norm(XD, axis=1, keepdims=True)
drugs = D.index.to_numpy()
cls = drug_class.reindex(drugs).to_numpy()
tree = linkage(XD, method="average", metric="cosine")
group = fcluster(tree, t=12, criterion="maxclust")
S = XD @ XD.T                                                  # cosine similarity of every drug pair
np.fill_diagonal(S, -1)
nearest = S.argmax(axis=1)
observed = np.mean(cls == cls[nearest])
shuffled = [np.mean(c == c[nearest]) for c in (rng.permutation(cls) for _ in range(N_SHUFFLES))]
shuffle_rows += [("drug groups", i, v) for i, v in enumerate(shuffled)]
ari_class = adjusted_rand_score(cls, group)
print(f"  {D.shape[0]} drugs x {D.shape[1]:,} side effects -> 12 groups")
print(f"  Not chance: nearest drug in the same class {observed:.0%} ({int((cls == cls[nearest]).sum())} of "
      f"{len(drugs)}) | shuffled {np.mean(shuffled):.0%}")
print(f"  Agreement of the 12 groups with drug class: ARI {ari_class:.2f}")
checks += [("drug groups", "nearest_same_class_observed", observed),
           ("drug groups", "nearest_same_class_shuffled_mean", float(np.mean(shuffled))),
           ("drug groups", "ari_groups_vs_class", ari_class)]

tree_position = np.empty(len(drugs), dtype=int)
tree_position[leaves_list(tree)] = np.arange(len(drugs))     # left-to-right place in the tree
groups = pd.DataFrame({"canonical_drug": drugs, "drug_class": cls, "group": group,
                       "tree_index": np.arange(len(drugs)), "tree_position": tree_position,
                       "most_similar_drug": drugs[nearest],
                       "similarity": S[np.arange(len(drugs)), nearest]}).sort_values(["group", "drug_class"])
print("\n  The 12 groups:")
for g, rows in groups.groupby("group"):
    print(f"   {g:>2} ({len(rows)} drugs): " + ", ".join(f"{d} ({c})" for d, c in zip(rows.canonical_drug, rows.drug_class)))
sizes = groups["group"].value_counts()
print(f"  Biggest group: {sizes.max()} of {len(groups)} drugs")
checks.append(("drug groups", "biggest_group_drugs", int(sizes.max())))
print("\n  Drugs whose most similar drug is in another class:")
odd = groups[groups.drug_class != drug_class.reindex(groups.most_similar_drug).to_numpy()]
print("   " + "; ".join(f"{r.canonical_drug} -> {r.most_similar_drug} ({r.similarity:.2f})" for r in odd.itertuples()))

np.fill_diagonal(S, 1)
sim_long = (pd.DataFrame(S, index=drugs, columns=drugs).stack().rename("similarity")
            .rename_axis(["drug", "other_drug"]).reset_index())
save(groups, "drug_groups")
save(sim_long, "drug_similarity")
save(pd.DataFrame(checks, columns=["level", "check", "value"]), "check_events_and_drugs")
# For the charts: every shuffle result, and the drug tree itself (scipy linkage format: each row
# joins two branches, at a height = average cosine distance; a number below 55 is the drug with
# that tree_index in drug_groups).
save(pd.DataFrame(shuffle_rows, columns=["level", "shuffle", "value"]), "check_shuffles")
save(pd.DataFrame(tree, columns=["branch_a", "branch_b", "height", "drugs_below"]), "drug_tree")
