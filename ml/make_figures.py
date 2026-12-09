"""
ML figures
draws the charts for the paper from the saved ML results.

Reads only outputs/ml/*.parquet (made by steps 1-4). It does no new calculations, 
so every chart shows exactly the numbers in the logs and in docs/methods_log.md.

Run:  python ml/make_figures.py      (a few seconds; ml/run_ml.py runs it last)
Saves outputs/figures/fig01_...png to fig09_...png, plus captions.txt (one caption per chart).

Colours: blue and orange from a colour-blind-checked palette (checked with the dataviz
validator: the two are clearly different for all common types of colour blindness). Grey is
used for "everything else". Orange marks always have a text label too, because orange is a
little faint on white.
"""

import sys
import textwrap
from pathlib import Path

import matplotlib
# draw to files only, no windows
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, PercentFormatter
from scipy.cluster.hierarchy import dendrogram

sys.path.insert(0, str(Path(__file__).parent))
from common import OUTPUT_PATH, REPO_PATH

FIG_PATH = REPO_PATH / "outputs" / "figures"

BLUE, ORANGE = "#257de0", "#f47230"
GREY, GREY_LIGHT = "#bdbdbd", "#e4e4e4"
TEXT, TEXT_2 = "#191919", "#666666"
# One-hue blue ramp, light -> dark, for "how much" (e.g. the unusual score).
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelcolor": TEXT_2, "axes.edgecolor": GREY, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
    "axes.grid": False, "grid.color": "#ececec", "grid.linewidth": 0.8,
    "legend.frameon": False, "figure.facecolor": "white", "savefig.facecolor": "white",
})

captions = []


def load(name):
    path = OUTPUT_PATH / f"{name}.parquet"
    if not path.exists():
        raise SystemExit(f"{path} not found - run python ml/run_ml.py first.")
    return pd.read_parquet(path)


def header(fig, title, subtitle):
    fig.text(0.01, 0.995, title, ha="left", va="top", fontsize=12, fontweight="bold")
    fig.text(0.01, 0.955, subtitle, ha="left", va="top", fontsize=9, color=TEXT_2)


def plain_map(ax):
    """UMAP axes have no meaning, so hide ticks and numbers."""
    ax.set_xticks([]); ax.set_yticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GREY_LIGHT)


def finish(fig, name, caption):
    FIG_PATH.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH / f"{name}.png", dpi=200, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    captions.append(f"{name}.png\n  {caption}\n")
    print(f"  saved outputs/figures/{name}.png")


def landmark(ax, x, y, label, offset=(15, 15)):
    """An orange point with a white ring and a text label (orange always gets a label).
    offset = where the label goes, in points from the dot (so labels can be kept apart)."""
    ax.scatter([x], [y], s=60, color=ORANGE, edgecolor="white", linewidth=1.5, zorder=5)
    ax.annotate(label, (x, y), xytext=offset, textcoords="offset points", fontsize=8, zorder=6,
                ha="right" if offset[0] < 0 else "left",
                arrowprops=dict(arrowstyle="-", color=TEXT_2, lw=0.6))


signals = load("signal_ml")
n_pairs = len(signals)
# Three well-known signals, with label positions chosen so the labels don't overlap.
FAMOUS = [("lisinopril", "ANGIOEDEMA", (-25, 30)), ("simvastatin", "RHABDOMYOLYSIS", (-5, 75)),
          ("levofloxacin", "TENDON RUPTURE", (-5, 120))]


# 1. Signal map, one panel per drug family
classes = signals["drug_class"].value_counts()
fig, axes = plt.subplots(2, 3, figsize=(12, 7.6))
axes = axes.ravel()
x, y = signals["umap_1"].to_numpy(), signals["umap_2"].to_numpy()
ax = axes[0]
ax.scatter(x, y, s=2, color=GREY, alpha=0.5, linewidths=0)
for drug, pt, offset in FAMOUS:
    row = signals[(signals.canonical_drug == drug) & (signals.pt == pt)]
    if len(row):
        landmark(ax, row.umap_1.iloc[0], row.umap_2.iloc[0], f"{drug} + {pt.lower()}", offset)
ax.set_title(f"All {n_pairs:,} pairs, with 3 well-known signals")
plain_map(ax)
for ax, (cls, n) in zip(axes[1:], classes.items()):
    mask = (signals["drug_class"] == cls).to_numpy()
    ax.scatter(x[~mask], y[~mask], s=2, color=GREY_LIGHT, linewidths=0)
    ax.scatter(x[mask], y[mask], s=2, color=BLUE, alpha=0.7, linewidths=0)
    ax.set_title(f"{cls} ({n:,} pairs)")
    plain_map(ax)
for ax in axes[1 + len(classes):]:
    ax.axis("off")
header(fig, "The signal map: similar pairs sit close together",
       "Each dot is one drug + side effect pair, placed by its 8 numbers (UMAP). Blue = the drug family "
       "named in the panel. The axes have no meaning.")
fig.tight_layout(rect=(0, 0, 1, 0.93))
finish(fig, "fig01_signal_map_by_family",
       f"UMAP map of the {n_pairs:,} pairs with all 8 numbers (25 neighbours, min_dist 0.1, seed 42). "
       "Panel 1 marks three well-known signals; the other panels highlight one drug family each. "
       "Families spread over the whole map: the map sorts pairs by how the signal behaves, not by drug.")


# 2. Signal map coloured by unusual score, and the map groups
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.4))
order = signals["anomaly_pct"].argsort().to_numpy()             # most unusual drawn on top
pts = ax1.scatter(x[order], y[order], c=signals["anomaly_pct"].to_numpy()[order], cmap=SEQUENTIAL,
                  vmin=0, vmax=100, s=3, linewidths=0)
bar = fig.colorbar(pts, ax=ax1, fraction=0.04, pad=0.02)
bar.set_label("Unusual score (0-100)"); bar.outline.set_visible(False)
ax1.set_title("Coloured by how unusual each pair is (Isolation Forest)")
plain_map(ax1)
g = signals["cluster_on_map"].to_numpy()
noise = g == -1
ax2.scatter(x[noise], y[noise], s=2, color=GREY_LIGHT, linewidths=0,
            label=f"In no group: {noise.sum():,} pairs ({noise.mean():.0%})")
for k, colour in zip(sorted(set(g[~noise])), [BLUE, ORANGE, "#00b894"]):
    m = g == k
    med_ror = signals.loc[m, "ror_global"].median()
    ax2.scatter(x[m], y[m], s=3, color=colour, linewidths=0,
                label=f"Group {k}: {m.sum():,} pairs, median ROR {med_ror:.1f}")
ax2.legend(loc="upper left", bbox_to_anchor=(0, -0.01), markerscale=4, fontsize=8)
ax2.set_title("Groups found on the map (HDBSCAN, smallest group 400)")
plain_map(ax2)
header(fig, "Where the unusual pairs are, and the map's groups",
       "Left: darker = more unusual. Right: the groups change a lot with the random seed, "
       "so they are areas of the map, not real types of signal.")
fig.tight_layout(rect=(0, 0, 1, 0.9))
finish(fig, "fig02_signal_map_unusual_and_groups",
       "Left: the map coloured by the Isolation Forest percentile (500 trees, seed 42). Right: HDBSCAN "
       "on the map (min_cluster_size 400, min_samples 10), the ML guide's setting. Map groups are not "
       "stable across UMAP seeds (see methods log), so they are used for navigation only.")


# 3. Unusual score vs ROR (the research question)
cases = load("anomaly_vs_ror_case_studies")
is_case = signals.set_index(["canonical_drug", "pt"]).index.isin(
    cases.set_index(["canonical_drug", "pt"]).index)
ror_cut = signals.loc[signals["ror_pct"] >= 95, "ror_global"].min()
top_anom = signals["anomaly_pct"] >= 95
top_ror = signals["ror_pct"] >= 95
overlap = (top_anom & top_ror).sum() / top_anom.sum()
fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(signals["ror_global"], signals["anomaly_pct"], s=3, color=GREY, alpha=0.45, linewidths=0)
ax.scatter(signals.loc[is_case, "ror_global"], signals.loc[is_case, "anomaly_pct"], s=16, color=ORANGE,
           edgecolor="white", linewidth=0.5, zorder=4,
           label=f"{is_case.sum()} case studies: very unusual, ROR only 2-5, 20+ reports")
ax.axhline(95, color=TEXT_2, lw=0.8, ls="--")
ax.axvline(ror_cut, color=TEXT_2, lw=0.8, ls="--")
ax.text(signals["ror_global"].min(), 96, "  top 5% most unusual",
        fontsize=8, color=TEXT_2, va="bottom")
ax.text(ror_cut, 2, f" top 5% by ROR\n (ROR above {ror_cut:.0f})", fontsize=8, color=TEXT_2, va="bottom")
ax.set_xscale("log")
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
ax.set_xlabel("ROR against the curated universe (log scale)")
ax.set_ylabel("Unusual score (0-100)")
ax.legend(loc="lower right", fontsize=8)
ax.grid(True, axis="both")
ax.set_title(f"Only {overlap:.0%} of the 5% most unusual pairs are also in the top 5% by ROR",
             fontsize=11)
fig.tight_layout()
finish(fig, "fig03_unusual_vs_ror",
       f"Each dot is a pair: its ROR (x, log scale) and its Isolation Forest percentile (y). Dashed lines "
       f"mark the top 5% of each. Only {overlap:.0%} of the top-5% unusual pairs are also top 5% by ROR, "
       "so the 8 numbers flag pairs a plain ROR ranking would not. Orange: the case-study pairs.")


# 4. Ablation
abl = load("check_ablation")
chance = abl[abl["model"].str.startswith("random")].iloc[0]
models = abl[abl["model"].str[:2].isin(["A:", "B:", "C:", "D:"]) & ~abl["model"].str.contains("cosine")]
short = {"A": "A\nS only", "B": "B\n+ time", "C": "C\n+ context", "D": "D\nall 8"}
names = [short[m[0]] for m in models["model"]]
panels = [("same_class", "Look-alike is from the\nsame drug family", True),
          ("same_body_system", "Look-alike has the\nsame body system", True),
          ("same_side_effect_other_drug", "Look-alike is the same side\neffect in another drug", True),
          ("top5pct_anomalies_also_top5pct_ror", "Top-5% unusual pairs also\ntop 5% by ROR (lower = more new)", False)]
fig, axes = plt.subplots(1, 4, figsize=(13, 4.2))
for ax, (col, title, has_chance) in zip(axes, panels):
    vals = models[col].to_numpy()
    bars = ax.bar(names, vals, color=BLUE, width=0.6)
    top = max(vals.max(), chance[col] if has_chance else 0)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + top * 0.02, f"{v:.1%}" if v < 0.1 else f"{v:.0%}",
                ha="center", va="bottom", fontsize=8)
    if has_chance:
        ax.axhline(chance[col], color=TEXT_2, lw=0.9, ls="--")
        ax.text(3.45, chance[col], f"chance\n{chance[col]:.1%}", fontsize=7.5, color=TEXT_2,
                va="center", ha="left")
    ax.set_ylim(0, top * 1.18)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1 if top < 0.1 else 0))
    ax.set_title(title, fontsize=9)
    ax.tick_params(axis="x", length=0)
header(fig, "Ablation: what each extra set of numbers adds",
       "A = strength only. B = + time (P, T, V). C = + context (R, C). D = all 8. Look-alikes: euclidean, "
       "15 per pair. The ML never sees drug family or body system, so matching them is a fair test.")
fig.tight_layout(rect=(0, 0, 1, 0.86))
finish(fig, "fig04_ablation",
       "Ablation models A-D (spec 21.3). First three panels: share of look-alikes (k = 15, euclidean) that "
       "share the drug family / body system / side effect; dashed = random look-alikes. Last panel: overlap "
       "of the top-5% Isolation Forest pairs with the top 5% by ROR (lower = the model finds more that ROR misses).")


# 5. No natural groups
real = load("check_real_groups")
sil = real[real["check"] == "kmeans_silhouette"]
bic = real[real["check"] == "gmm_bic"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
ax1.plot(sil["k"], sil["made_up_data"], color=ORANGE, lw=2, marker="o", ms=6)
ax1.plot(sil["k"], sil["our_data"], color=BLUE, lw=2, marker="o", ms=6)
ax1.text(sil["k"].iloc[0] + 0.15, sil["made_up_data"].iloc[0], "made-up data with 3 real groups",
         fontsize=8, va="bottom")
ax1.text(sil["k"].iloc[0] + 0.15, sil["our_data"].iloc[0] + 0.02, "our 8 numbers", fontsize=8, va="bottom")
ax1.set_ylim(0, 1); ax1.set_xticks(sil["k"])
ax1.set_xlabel("Number of groups asked for (k-means)"); ax1.set_ylabel("Silhouette (1 = clear groups)")
ax1.set_title("Silhouette: our data has no clear groups")
ax1.grid(True, axis="y")
best = int(bic.loc[bic["our_data"].idxmin(), "k"])
ax2.plot(bic["k"], bic["our_data"], color=BLUE, lw=2, marker="o", ms=5)
ax2.scatter([best], [bic["our_data"].min()], s=70, facecolor="none", edgecolor=TEXT, lw=1.2, zorder=5)
ax2.annotate(f"best: {best} groups", (best, bic["our_data"].min()), xytext=(best - 4, bic["our_data"].min()),
             fontsize=8, va="center", arrowprops=dict(arrowstyle="-", color=TEXT_2, lw=0.6))
ax2.set_xticks(bic["k"]); ax2.set_xlabel("Number of groups (Gaussian mixture)")
ax2.set_ylabel("BIC (lower = better fit)")
ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:,.0f}k"))
ax2.set_title("Gaussian mixture keeps improving: no natural number")
ax2.grid(True, axis="y")
fig.tight_layout()
finish(fig, "fig05_no_natural_groups",
       "Left: k-means silhouette for our 12,287 pairs (blue) vs made-up data with 3 real groups (orange, "
       "sklearn make_blobs). Right: Gaussian mixture BIC for 1-12 groups; the best is near the top of the "
       "range. Both say the 8 numbers form one smooth spread, as the ML guide found.")


# 6. Map quality
mp = load("check_map")
grid = mp[mp["check"] == "setting"].pivot(index="n_neighbors", columns="min_dist", values="trustworthiness")
seeds = mp[mp["check"] == "seed"]["trustworthiness"]
cos = mp[mp["check"] == "metric cosine (trust measured cosine)"]["trustworthiness"]
fig, ax = plt.subplots(figsize=(6.2, 4.6))
im = ax.imshow(grid.to_numpy(), cmap=SEQUENTIAL, vmin=0.85, vmax=0.95)
for i in range(grid.shape[0]):
    for j in range(grid.shape[1]):
        v = grid.iloc[i, j]
        ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=10,
                color="white" if v >= 0.905 else TEXT)
i0, j0 = list(grid.index).index(25), list(grid.columns).index(0.1)
ax.add_patch(plt.Rectangle((j0 - 0.5, i0 - 0.5), 1, 1, fill=False, edgecolor=ORANGE, lw=2.5))
ax.set_xticks(range(grid.shape[1]), [str(c) for c in grid.columns])
ax.set_yticks(range(grid.shape[0]), [str(r) for r in grid.index])
ax.set_xlabel("min_dist"); ax.set_ylabel("n_neighbors")
for s in ax.spines.values():
    s.set_visible(False)
bar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03); bar.outline.set_visible(False)
ax.set_title("Map quality (trustworthiness) for 9 settings\norange box = main setting (spec)", fontsize=10)
note = (f"1 = keeps every pair's real neighbours, about 0.5 = random. Other seeds: "
        f"{seeds.min():.3f}-{seeds.max():.3f}. Cosine map: {cos.iloc[0]:.3f} (cosine yardstick).")
fig.text(0.01, -0.02, note, fontsize=8, color=TEXT_2, ha="left", wrap=True)
fig.tight_layout()
finish(fig, "fig06_map_quality",
       "UMAP trustworthiness (15 neighbours, 3,000-pair sample) for n_neighbors 15/25/50 and min_dist "
       "0/0.1/0.3 (spec 15.2). All settings keep about 90% of local neighbourhoods; the map is not fragile.")


# 7. Side-effect families
# Families are tight clumps on this map, so panels 2-6 zoom in on one family each.
ev = load("event_families")
ex, ey = ev["umap_1"].to_numpy(), ev["umap_2"].to_numpy()
fam = ev["family"].to_numpy()
EVENTS = ["TOE AMPUTATION", "DIABETIC KETOACIDOSIS", "RHABDOMYOLYSIS", "TENDON RUPTURE", "ANGIOEDEMA"]
fig, axes = plt.subplots(2, 3, figsize=(12.5, 8.4))
axes = axes.ravel()
ax = axes[0]
ax.scatter(ex[fam == -1], ey[fam == -1], s=2, color=GREY_LIGHT, linewidths=0, label="in no family")
ax.scatter(ex[fam != -1], ey[fam != -1], s=2, color=GREY, linewidths=0, label="in a family")
ax.set_title(f"All {len(ev):,} side effects: {fam.max() + 1} families, {(fam == -1).mean():.0%} in none")
ax.legend(loc="lower left", markerscale=4, fontsize=8)
plain_map(ax)
for ax, pt in zip(axes[1:], EVENTS):
    row = ev[ev["pt"] == pt]
    plain_map(ax)
    if row.empty:
        ax.set_title(f"{pt.lower()}: not in the data"); continue
    px, py, f = row["umap_1"].iloc[0], row["umap_2"].iloc[0], row["family"].iloc[0]
    m = (fam == f) if f != -1 else (ev["pt"] == pt).to_numpy()
    half = max(np.ptp(ex[m]), np.ptp(ey[m])) / 2 * 1.6 + 0.4            # zoom to the family
    cx, cy = (ex[m].min() + ex[m].max()) / 2, (ey[m].min() + ey[m].max()) / 2
    ax.set_xlim(cx - half, cx + half); ax.set_ylim(cy - half, cy + half)
    ax.scatter(ex[~m], ey[~m], s=8, color=GREY_LIGHT, linewidths=0)
    ax.scatter(ex[m], ey[m], s=14, color=BLUE, linewidths=0)
    ax.scatter([px], [py], s=70, color=ORANGE, edgecolor="white", linewidth=1.5, zorder=5)
    if f != -1:
        title = (f"{pt.lower()}: family of {m.sum()} side effects, mostly reported with "
                 f"{row['family_main_drugs'].iloc[0]}")
        # The 4 family members closest to it on the map, as examples.
        others = np.flatnonzero(m & (ev["pt"] != pt).to_numpy())
        near = others[np.argsort(np.hypot(ex[others] - px, ey[others] - py), kind="stable")[:4]]
        ax.text(0.02, 0.02, textwrap.fill("near it: " + "; ".join(ev["pt"].iloc[near].str.lower()), 55),
                transform=ax.transAxes, fontsize=7, color=TEXT_2, va="bottom")
    else:
        title = f"{pt.lower()}: in no family"
    ax.set_title(textwrap.fill(title, 48), fontsize=9)
    ax.text(px, py, "  " + pt.lower(), fontsize=8, va="center", zorder=6)
header(fig, "Side-effect families: side effects reported with the same drugs",
       "Each dot is a side effect, placed by which of the 55 drugs it is reported more often with. Panel 1: the "
       "whole map. Panels 2-6: zoomed in on one family (blue); orange = the named side effect.")
fig.tight_layout(rect=(0, 0, 1, 0.92))
finish(fig, "fig07_side_effect_families",
       "Event level (ML guide): each side effect's profile = ln(ROR, capped at 1,000) for each of 55 drugs "
       "where the lower CI is above 1, else 0. UMAP (cosine, 30 neighbours) + HDBSCAN (25/5). Five "
       "well-known side effects and their families are shown; each zoomed panel lists 4 family members near it.")


# 8. Drug similarity with the family tree
groups = load("drug_groups").sort_values("tree_index")
tree = load("drug_tree")[["branch_a", "branch_b", "height", "drugs_below"]].to_numpy()
order = groups.sort_values("tree_position")
names = order["canonical_drug"].tolist()
sim = (load("drug_similarity").pivot(index="drug", columns="other_drug", values="similarity")
       .loc[names, names].to_numpy().copy())
np.fill_diagonal(sim, np.nan)                                   # a drug vs itself is always 1
n = len(names)
fig = plt.figure(figsize=(11, 12.5))
gs = fig.add_gridspec(2, 1, height_ratios=[1, 6], hspace=0.01)
ax_t = fig.add_subplot(gs[0])
dendrogram(tree, ax=ax_t, color_threshold=0, above_threshold_color=TEXT_2, no_labels=True)
ax_t.set_xlim(0, 10 * n); ax_t.axis("off")
ax_h = fig.add_subplot(gs[1])
vmax = np.nanquantile(sim, 0.99)
im = ax_h.imshow(sim, cmap=SEQUENTIAL, vmin=0, vmax=vmax, extent=(0, n, n, 0), aspect="auto",
                 interpolation="nearest")
grp = order["group"].to_numpy()
for b in np.flatnonzero(grp[1:] != grp[:-1]) + 1:               # white lines between the 12 groups
    ax_h.axhline(b, color="white", lw=1.5); ax_h.axvline(b, color="white", lw=1.5)
ax_h.set_xticks(np.arange(n) + 0.5, names, rotation=90, fontsize=6.5)
ax_h.set_yticks(np.arange(n) + 0.5, [f"{d}  ({c})" for d, c in zip(names, order["drug_class"])], fontsize=6.5)
ax_h.tick_params(length=0)
for s in ax_h.spines.values():
    s.set_visible(False)
cax = ax_h.inset_axes([1.01, 0.6, 0.015, 0.4])
bar = fig.colorbar(im, cax=cax); bar.outline.set_visible(False)
bar.set_label("Similarity of reporting profiles (cosine)", fontsize=8)
fig.text(0.01, 0.905, "Drugs with similar side-effect reporting, ordered by the family tree",
         fontsize=12, fontweight="bold")
fig.text(0.01, 0.893, "Darker = more similar. White lines split the tree into 12 groups. The drug "
         "family (in brackets) was not used to build the tree.", fontsize=9, color=TEXT_2)
finish(fig, "fig08_drug_similarity_tree",
       "Drug level (ML guide): each drug's profile = ln(ROR) over 4,704 side effects shared by 2+ drugs. "
       "Average-linkage hierarchical clustering (cosine), cut into 12 groups. Diagonal left blank.")


# 9. Shuffle tests
sh = load("check_shuffles")
chk = load("check_events_and_drugs").set_index(["level", "check"])["value"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
tests = [("event families", "same_class_observed",
          "Side effects in a family led by\nthe family's main drug class"),
         ("drug groups", "nearest_same_class_observed",
          "Drugs whose most similar drug\nis in their own class")]
for ax, (level, key, title) in zip(axes, tests):
    vals = sh.loc[sh["level"] == level, "value"].to_numpy()
    obs = chk[(level, key)]
    # Fixed 1%-wide bars: the shuffles are so close together that automatic bars are invisible.
    ax.hist(vals, bins=np.arange(0, 1.0001, 0.01), color=GREY, edgecolor="white", linewidth=0.5)
    top = ax.get_ylim()[1]
    ax.set_ylim(0, top * 1.25)
    ax.axvline(obs, color=BLUE, lw=2.5)
    ax.text(obs + (-0.015 if obs > 0.6 else 0.015), top * 1.1, f"our result: {obs:.0%}", fontsize=9,
            ha="right" if obs > 0.6 else "left", va="center")
    ax.text(vals.max() + 0.02, top * 0.75, f"{len(vals)} random shuffles:\naverage {vals.mean():.0%}\n"
            f"highest {vals.max():.0%}", fontsize=8, color=TEXT_2, ha="left", va="center")
    ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_title(title, fontsize=9.5)
header(fig, "Not chance: real results vs shuffled drug-class labels",
       "Grey = what we get when the drug-class labels are shuffled at random (500 times). Blue = our result.")
fig.tight_layout(rect=(0, 0, 1, 0.84))
finish(fig, "fig09_shuffle_tests",
       "Label-shuffle tests (ML guide). Left: share of side effects (in a family) whose leading drug class "
       "is the family's most common one. Right: share of the 55 drugs whose most similar drug is in the same "
       "class. Grey: 500 shuffles of the class labels.")

(FIG_PATH / "captions.txt").write_text(
    "Figure captions (made by ml/make_figures.py)\n\n" + "\n".join(captions), encoding="utf-8")
print(f"\n{len(captions)} figures and captions.txt saved to outputs/figures/")
