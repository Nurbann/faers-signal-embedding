import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path

import custom_comparator   # live pairwise comparison against any drug (custom_comparator.py)

# Folders are found relative to this file, so the app works whichever folder the
# terminal is in (like REPO_PATH in the pipeline scripts).
REPO_PATH = Path(__file__).parent
DATABASE_PATH = REPO_PATH / "data" / "faers.duckdb"   # for custom comparators and the under 21 / 21-64 groups

# setup page configuration
st.set_page_config(page_title="FAERS Signal Embedding Platform", layout="wide")

@st.cache_data
def load_handoff_data():
    """load all precomputed handoff tables exported from the pipeline."""
    base_path = REPO_PATH / "handoff"
    
    # signal_embeddings.csv: stores embeddings, 8D scores, and primary lookup keys
    embeddings = pd.read_csv(base_path / "signal_embeddings.csv") if (base_path / "signal_embeddings.csv").exists() else None
    # signal_features_annual.csv: stores yearly ROR calculations across comparators
    annual = pd.read_csv(base_path / "signal_features_annual.csv") if (base_path / "signal_features_annual.csv").exists() else None
    # signal_features.csv: stores global summary metrics for the curated universe
    features = pd.read_csv(base_path / "signal_features.csv") if (base_path / "signal_features.csv").exists() else None
    
    return embeddings, annual, features

embeddings_df, annual_df, features_df = load_handoff_data()

if embeddings_df is None or annual_df is None or features_df is None:
    st.error("Could not find required tables in the `handoff/` folder.")
    st.info("Make sure you have run `py run_pipeline.py` and `py export_handoff.py` successfully.")
    st.stop()

# ==================== SIDEBAR CONTROLS ====================
st.sidebar.header("Signal selection")

# extract medication list from signal_embeddings.csv for filtering
drugs = sorted(embeddings_df["canonical_drug"].dropna().unique())
selected_drug = st.sidebar.selectbox("Medication", options=drugs)

# filter available MedDRA preferred term events for the selected drug
drug_subset = embeddings_df[embeddings_df["canonical_drug"] == selected_drug]
events = sorted(drug_subset["pt"].dropna().unique())
selected_event = st.sidebar.selectbox("Adverse event (MedDRA PT)", options=events)

st.sidebar.markdown("---")
min_reports_slider = st.sidebar.slider(
    "Minimum reports/year to plot a point",
    min_value=1, max_value=50, value=3, step=1
)

st.sidebar.markdown("---")
st.sidebar.header("Pairwise comparator")

# The pipeline precomputes ONE pairwise comparator per drug: the pairwise_comparator in
# reference/medications.csv (pipeline/section7_comparators.py). Its rows in the handoff
# tables are labelled comparator = "pairwise", and it's the one the embedding's robustness
# score (R) uses. Any other drug picked here is calculated live from data/faers.duckdb by
# custom_comparator.py, with the same rules as sections 8 and 9.
@st.cache_data
def load_medications():
    meds = pd.read_csv(REPO_PATH / "reference" / "medications.csv")
    return dict(zip(meds["medication"], meds["pairwise_comparator"]))

medications = load_medications()
default_pairwise = medications.get(selected_drug)
pairwise_options = sorted(d for d in medications if d != selected_drug)
selected_pairwise = st.sidebar.selectbox(
    "Compare directly against",
    options=pairwise_options,
    index=pairwise_options.index(default_pairwise) if default_pairwise in pairwise_options else 0,
    format_func=lambda d: f"{d} (default)" if d == default_pairwise else d,
)
is_custom = selected_pairwise != default_pairwise

if not is_custom:
    st.sidebar.caption("Default from reference/medications.csv: precomputed by the pipeline "
                       "and used for the embedding's robustness score.")
elif DATABASE_PATH.exists():
    st.sidebar.caption(f"Custom comparison, calculated from data/faers.duckdb. For exploring only: "
                       f"the embedding still uses {default_pairwise}.")
else:
    st.sidebar.warning("Custom comparators are calculated from data/faers.duckdb, which wasn't found. "
                       "Run `python run_pipeline.py` first.")

# Cached so switching back and forth doesn't recalculate.
@st.cache_data(show_spinner="Calculating the custom comparison...")
def custom_pairwise(drug, pt, comparator):
    return (custom_comparator.pooled(DATABASE_PATH, drug, pt, comparator),
            custom_comparator.annual(DATABASE_PATH, drug, pt, comparator))

# ==================== MAIN PAGE HEADER & SUMMARY ====================
st.title("FAERS Signal Embedding Platform")
st.markdown(
    "Multi-context disproportionality signal explorer across curated universe, class, and pairwise comparators."
)

st.markdown("### Signal profile")
st.markdown(f"## {selected_drug} $\\rightarrow$ {selected_event}")

# pull curated universe summary metrics from signal_features.csv
feat_row = features_df[
    (features_df["canonical_drug"] == selected_drug) & 
    (features_df["pt"] == selected_event) & 
    (features_df["comparator"] == "curated_universe")
]

col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)
if not feat_row.empty:
    r_feat = feat_row.iloc[0]
    col_m1.metric("ROR (curated universe)", f"{r_feat.get('ror', 0):.2f}" if pd.notna(r_feat.get('ror')) else "n/a")
    col_m2.metric("PRR (curated universe)", f"{r_feat.get('prr', 0):.2f}" if pd.notna(r_feat.get('prr')) else "n/a")
    col_m3.metric("Reporting fraction", f"{r_feat.get('rf', 0):.3f}" if pd.notna(r_feat.get('rf')) else "n/a")
    # signal_features has no n_reports column: the pair's report count is cell a of the 2x2 table
    col_m4.metric("Reports (this pair)", f"{int(r_feat.get('a', 0)):,}" if pd.notna(r_feat.get('a')) else "n/a")
    sig_val = "YES" if r_feat.get('is_signal') == True else "NO"
    col_m5.metric("Signal (lower CI > 1)", sig_val)
else:
    col_m1.metric("ROR (curated universe)", "n/a")
    col_m2.metric("PRR (curated universe)", "n/a")
    col_m3.metric("Reporting fraction", "n/a")
    col_m4.metric("Reports (this pair)", "n/a")
    col_m5.metric("Signal (lower CI > 1)", "n/a")

st.markdown("---")

# ==================== ROR ACROSS YEARS LINE GRAPH ====================
st.header("ROR across years")

# filter annual records from signal_features_annual.csv using report count 'a'
pair_annual_subset = annual_df[
    (annual_df["canonical_drug"] == selected_drug) &
    (annual_df["pt"] == selected_event)
]

# Pairwise numbers: precomputed rows for the default comparator, live ones for any other drug.
if is_custom:
    pair_annual_subset = pair_annual_subset[pair_annual_subset["comparator"] != "pairwise"]
    if DATABASE_PATH.exists():
        pairwise_pooled, pairwise_annual = custom_pairwise(selected_drug, selected_event, selected_pairwise)
        if not pairwise_annual.empty:
            pair_annual_subset = pd.concat(
                [pair_annual_subset, pairwise_annual.assign(comparator="pairwise")], ignore_index=True)
    else:
        pairwise_pooled = None
else:
    match = features_df[(features_df["canonical_drug"] == selected_drug) &
                        (features_df["pt"] == selected_event) &
                        (features_df["comparator"] == "pairwise")]
    pairwise_pooled = match if not match.empty else None

chart_data = pair_annual_subset[pair_annual_subset["a"] >= min_reports_slider]

# ---- click a point -> zoom to that year and show its breakdown ----
# The clicked year is kept in session_state for this drug + event, so it survives the chart
# being redrawn (zoomed). "Show all years" clears it and gives the chart a fresh key, which
# also clears Plotly's own selection.
st.session_state.setdefault("annual_chart_nonce", 0)
annual_chart_key = f"annual_chart_{selected_drug}_{selected_event}_{st.session_state.annual_chart_nonce}"
_chart_state = st.session_state.get(annual_chart_key)
_points = (_chart_state or {}).get("selection", {}).get("points", []) if _chart_state else []
if _points:
    st.session_state.detail_year = (selected_drug, selected_event, int(round(_points[0]["x"])))
_detail = st.session_state.get("detail_year")
detail_year = _detail[2] if _detail and _detail[:2] == (selected_drug, selected_event) else None

def _clear_detail_year():
    st.session_state.detail_year = None
    st.session_state.annual_chart_nonce += 1

fig_annual = go.Figure()

comparators_to_plot = [
    ("curated_universe", "Curated universe", "#1f77b4", "solid"),
    ("same_class", "Same therapeutic class", "#ff7f0e", "dash"),
    # the comparator column holds "pairwise", not the comparator drug's name
    ("pairwise", f"Pairwise vs {selected_pairwise}" + (" (custom)" if is_custom else ""), "#2ca02c", "dot")
]

for comp_key, comp_label, comp_color, comp_dash in comparators_to_plot:
    comp_data = chart_data[chart_data["comparator"] == comp_key].sort_values("year")
    if not comp_data.empty:
        fig_annual.add_trace(go.Scatter(
            x=comp_data["year"],
            y=comp_data["ror"],
            mode="lines+markers",
            name=comp_label,
            line=dict(color=comp_color, dash=comp_dash, width=2),
            error_y=dict(
                type="data",
                symmetric=False,
                array=comp_data["ror_high"] - comp_data["ror"],
                arrayminus=comp_data["ror"] - comp_data["ror_low"],
                visible=True,
                color=comp_color
            ),
            marker=dict(size=9),
            hovertemplate="Year: %{x}<br>ROR: %{y:.2f}<br><i>Click for this year's breakdown</i><extra></extra>"
        ))

fig_annual.add_hline(y=1.0, line_dash="dash", line_color="gray", annotation_text="ROR = 1", annotation_position="top right")

if detail_year is not None:
    # highlight the clicked year and zoom to three years either side
    fig_annual.add_vrect(x0=detail_year - 0.5, x1=detail_year + 0.5, fillcolor="#ffd166", opacity=0.25, line_width=0, layer="below")
    fig_annual.update_xaxes(range=[detail_year - 3.5, detail_year + 3.5], dtick=1)

fig_annual.update_layout(
    xaxis_title="Year",
    yaxis_title="Reporting Odds Ratio",
    yaxis_type="log",
    height=500,
    template="plotly_dark",
    margin=dict(l=50, r=30, t=30, b=40),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
)

st.plotly_chart(fig_annual, use_container_width=True, key=annual_chart_key,
                on_select="rerun", selection_mode="points")
if detail_year is None:
    st.caption("Click a point to zoom in on that year and see who the reports came from.")

# ---- the clicked year's breakdown ----
@st.cache_data(show_spinner="Loading the year's reports...")
def load_year_profile(drug, pt, year):
    return custom_comparator.year_profile(DATABASE_PATH, drug, pt, year)

if detail_year is not None:
    head_col, button_col = st.columns([4, 1])
    head_col.subheader(f"{detail_year}: {selected_drug} → {selected_event}")
    button_col.button("Show all years", on_click=_clear_detail_year, use_container_width=True)

    year_rows = chart_data[chart_data["year"] == detail_year]
    if not DATABASE_PATH.exists():
        st.info("The year breakdown reads individual reports from data/faers.duckdb, which wasn't found. "
                "Run `python run_pipeline.py` first.")
    else:
        try:
            prof = load_year_profile(selected_drug, selected_event, detail_year)
        except Exception as err:
            prof = None
            st.warning(f"Couldn't read this year's reports from data/faers.duckdb: {err}")
        if prof is not None:
            total = prof[prof["dimension"] == "Total"].iloc[0]
            n_event, n_drug = int(total["n_event"]), int(total["n_drug"])

            m = st.columns(2 + len(year_rows))
            m[0].metric("Reports with this event", f"{n_event:,}")
            m[1].metric("Share of the drug's reports", f"{100 * n_event / n_drug:.1f}%" if n_drug else "n/a",
                        help=f"{n_event:,} of the {n_drug:,} reports naming {selected_drug} as a suspect drug in {detail_year}.")
            labels = {"curated_universe": "ROR vs universe", "same_class": "ROR vs class",
                      "pairwise": f"ROR vs {selected_pairwise}"}
            for col, r in zip(m[2:], year_rows.sort_values("comparator", key=lambda s: s.map(
                    {"curated_universe": 0, "same_class": 1, "pairwise": 2})).itertuples()):
                col.metric(labels.get(r.comparator, r.comparator), f"{r.ror:.2f}",
                           help=f"95% CI {r.ror_low:.2f}–{r.ror_high:.2f}")
            if n_event < 10:
                st.warning(f"Only {n_event} reports this year, so the percentages below can swing a lot.")

            prof = prof.assign(
                pct_event=100 * prof["n_event"] / max(n_event, 1),           # share of this event's reports
                pct_drug=100 * prof["n_drug"] / max(n_drug, 1),              # share of all the drug's reports
                rate=(100 * prof["n_event"] / prof["n_drug"].where(prof["n_drug"] > 0)),  # % of the group's reports with the event
            )

            def breakdown_chart(dim, title):
                d = prof[prof["dimension"] == dim]
                fig = go.Figure()
                fig.add_trace(go.Bar(y=d["group"], x=d["pct_event"], orientation="h", name=f"Reports with {selected_event.lower()}",
                                     marker_color="#ef553b", text=[f"{v:.0f}%" for v in d["pct_event"]], textposition="outside",
                                     customdata=d[["n_event"]], hovertemplate="%{y}: %{x:.1f}% (%{customdata[0]:,} reports)<extra></extra>"))
                fig.add_trace(go.Bar(y=d["group"], x=d["pct_drug"], orientation="h", name=f"All {selected_drug} reports",
                                     marker_color="#7f8c9a", text=[f"{v:.0f}%" for v in d["pct_drug"]], textposition="outside",
                                     customdata=d[["n_drug"]], hovertemplate="%{y}: %{x:.1f}% (%{customdata[0]:,} reports)<extra></extra>"))
                height = 110 + 52 * len(d)
                plot_px = height - 40 - 70                                   # minus top and bottom margins
                fig.update_layout(title=title, barmode="group", template="plotly_dark", height=height,
                                  xaxis=dict(ticksuffix="%", range=[0, min(100, max(d["pct_event"].max(), d["pct_drug"].max()) * 1.25 + 5)]),
                                  yaxis=dict(autorange="reversed"), margin=dict(l=10, r=10, t=40, b=70),
                                  legend=dict(orientation="h", yanchor="top", y=-38 / plot_px, x=0))  # 38 px below the axis
                return fig

            c1, c2 = st.columns(2)
            c1.plotly_chart(breakdown_chart("Sex", "Sex"), use_container_width=True)
            c2.plotly_chart(breakdown_chart("Age", "Age group"), use_container_width=True)
            c3, c4 = st.columns(2)
            c3.plotly_chart(breakdown_chart("Outcome", "Seriousness (a report can be in several)"), use_container_width=True)
            c4.plotly_chart(breakdown_chart("Reporter", "Who reported it"), use_container_width=True)
            st.caption(
                f"Red: how the {n_event:,} reports with {selected_event.lower()} in {detail_year} split up. Grey: the same "
                f"split for all {n_drug:,} {selected_drug} reports that year, for comparison. A red bar much longer than its "
                "grey one means that group is over-represented among this event's reports. Unknown = sex or age not reported. "
                "These are reports, not patients or rates of harm."
            )
            with st.expander("Show the numbers"):
                tbl = prof[prof["dimension"] != "Total"].rename(columns={
                    "dimension": "Breakdown", "group": "Group", "n_event": f"Reports with {selected_event.lower()}",
                    "pct_event": "% of those", "n_drug": f"All {selected_drug} reports", "pct_drug": "% of all",
                    "rate": "% of the group's reports with the event"})
                st.dataframe(tbl.round(1), hide_index=True, use_container_width=True)

# All years together for the pairwise comparator, so a custom choice has a summary number too.
if pairwise_pooled is not None:
    p = pairwise_pooled.iloc[0]
    st.caption(
        f"All years, pairwise vs {selected_pairwise}{' (custom)' if is_custom else ''}: "
        f"ROR {p['ror']:.2f} (95% CI {p['ror_low']:.2f}–{p['ror_high']:.2f}), "
        f"a = {int(p['a']):,}, b = {int(p['b']):,}, c = {int(p['c']):,}, d = {int(p['d']):,}"
        f"{', zero cell corrected' if bool(p['continuity_applied']) else ''}. "
        f"Signal (lower CI > 1): {'yes' if bool(p['is_signal']) else 'no'}."
    )
elif is_custom and DATABASE_PATH.exists():
    st.caption(f"{selected_pairwise} has no reports outside {selected_drug}'s own reports, so there is nothing to compare against.")

# ==================== ROR BY PATIENT GROUP (SEX / AGE) ====================
# The same ROR calculated with only one group's reports (PDF section 10), shown for all three
# comparators side by side: same rows, same ROR scale, so a row can be read straight across.
# Each panel's dashed line and shaded band are that comparator's all-patients ROR (the
# baseline). Age bands are under 21, 21-64 and 65+. With data/faers.duckdb the groups are
# calculated by custom_comparator.subgroups() (checked to match signal_features_strata
# exactly). Without it, the precomputed handoff table signal_features_strata.csv is used,
# which only has the pipeline's under 65 / 65+ split.
st.subheader("ROR by patient group")

GROUP_LABELS = {"male": "Male", "female": "Female", "under_21": "Under 21", "21_to_64": "21–64",
                "65_plus": "65 and over", "under_65": "Under 65"}
# same colours as the ROR-across-years chart, so each panel matches its line there
SUBGROUP_PANELS = [
    ("curated_universe", "Curated universe", "#1f77b4"),
    ("same_class", "Same therapeutic class", "#ff7f0e"),
    ("pairwise", f"Pairwise vs {selected_pairwise}" + (" (custom)" if is_custom else ""), "#2ca02c"),
]

@st.cache_data(show_spinner="Calculating patient groups...")
def live_subgroups(drug, pt, comparator, pairwise_drug):
    if comparator == "curated_universe":
        refs = None
    elif comparator == "same_class":
        refs = custom_comparator.reference_drugs_for(DATABASE_PATH, drug, "same_class")
        if not refs:
            return pd.DataFrame()
    else:
        refs = [pairwise_drug]
    return custom_comparator.subgroups(DATABASE_PATH, drug, pt, refs)

@st.cache_data
def load_strata():
    path = REPO_PATH / "handoff" / "signal_features_strata.csv"
    return pd.read_csv(path) if path.exists() else None

def patient_groups_for(comp):
    """(groups, baseline, why_empty) for one comparator."""
    if DATABASE_PATH.exists():
        try:
            live = live_subgroups(selected_drug, selected_event, comp, selected_pairwise)
        except Exception as err:                   # e.g. the database is locked by run_pipeline.py
            return pd.DataFrame(), None, f"Couldn't read data/faers.duckdb: {err}"
        if live.empty:
            return pd.DataFrame(), None, ("No same-class comparator: the drug is alone in its class."
                                          if comp == "same_class" else "Nothing to compare against.")
        return live[live["stratum"] != "all"], live[live["stratum"] == "all"].iloc[0], ""
    if comp == "pairwise" and is_custom:
        return pd.DataFrame(), None, "A custom pairwise comparator needs data/faers.duckdb."
    strata_df = load_strata()
    b = features_df[(features_df["canonical_drug"] == selected_drug) & (features_df["pt"] == selected_event) &
                    (features_df["comparator"] == comp)]
    if strata_df is None or b.empty:
        return pd.DataFrame(), None, ("No same-class comparator: the drug is alone in its class."
                                      if comp == "same_class" else "No results for this comparator.")
    g = strata_df[(strata_df["canonical_drug"] == selected_drug) & (strata_df["pt"] == selected_event) &
                  (strata_df["comparator"] == comp)].copy()
    g["too_few"] = False
    order = ["male", "female", "under_65", "65_plus"]
    g = g.set_index("stratum").reindex([s for s in order if s in set(g["stratum"])]).reset_index()
    return g, b.iloc[0], ""

panel_data = {comp: patient_groups_for(comp) for comp, _, _ in SUBGROUP_PANELS}

# Rows shared by all panels. A group's report count (a) doesn't depend on the comparator, so
# its label is the same in every panel.
row_labels, row_of = [], {}
for comp, _, _ in SUBGROUP_PANELS:
    for g in panel_data[comp][0].itertuples():
        if g.stratum in row_of:
            continue
        name = GROUP_LABELS.get(g.stratum, g.stratum)
        row_of[g.stratum] = f"{name} (too few reports)" if g.too_few else f"{name} · {int(g.a):,} reports"
        row_labels.append(row_of[g.stratum])

if not row_labels:
    st.info("No patient-group results for this pair.")
else:
    titles = []
    for comp, label, _ in SUBGROUP_PANELS:
        base = panel_data[comp][1]
        titles.append(f"<b>{label}</b><br>all patients: {base['ror']:.2f} ({base['ror_low']:.2f}–{base['ror_high']:.2f})"
                      if base is not None else f"<b>{label}</b>")
    fig_groups = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.025, subplot_titles=titles)

    # one ROR scale for all three panels: every group's CI, every baseline band and ROR = 1
    lows, highs = [1.0], [1.0]
    for groups, base, _ in panel_data.values():
        if base is not None:
            lows.append(base["ror_low"]); highs.append(base["ror_high"])
        if not groups.empty:
            shown = groups[~groups["too_few"]]
            lows += shown["ror_low"].dropna().tolist(); highs += shown["ror_high"].dropna().tolist()
    x_range = [np.log10(min(lows)) - 0.08, np.log10(max(highs)) + 0.08]

    for col, (comp, label, color) in enumerate(SUBGROUP_PANELS, start=1):
        groups, base, why_empty = panel_data[comp]
        xref = "x" if col == 1 else f"x{col}"
        fig_groups.add_vline(x=1.0, line_dash="dot", line_color="gray", row=1, col=col, exclude_empty_subplots=False)
        if base is None:
            fig_groups.add_annotation(x=0.5, y=0.5, xref=f"{xref} domain", yref="y domain", text=why_empty,
                                      showarrow=False, font=dict(color="gray", size=12), width=220)
            continue
        # exclude_empty_subplots=False: the points are added after these lines, and Plotly
        # otherwise skips lines on a panel that has no points yet
        fig_groups.add_vrect(x0=base["ror_low"], x1=base["ror_high"], fillcolor=color, opacity=0.13, line_width=0,
                             layer="below", row=1, col=col, exclude_empty_subplots=False)
        fig_groups.add_vline(x=base["ror"], line_dash="dash", line_color=color, line_width=2, row=1, col=col,
                             exclude_empty_subplots=False)
        for g in groups.itertuples():
            if g.too_few:
                continue
            name = GROUP_LABELS.get(g.stratum, g.stratum)
            fig_groups.add_trace(go.Scatter(
                x=[g.ror], y=[row_of[g.stratum]], mode="markers", showlegend=False,
                marker=dict(size=11, color=color, symbol="square"),
                error_x=dict(type="data", symmetric=False, array=[g.ror_high - g.ror], arrayminus=[g.ror - g.ror_low],
                             color=color, thickness=2, width=6),
                hovertemplate=(f"<b>{name}</b> · {label}<br>ROR %{{x:.2f}} (95% CI {g.ror_low:.2f}–{g.ror_high:.2f})"
                               f"<br>all patients: {base['ror']:.2f}"
                               f"<br>a = {int(g.a):,}, b = {int(g.b):,}, c = {int(g.c):,}, d = {int(g.d):,}"
                               f"<br>Signal (lower CI > 1): {'yes' if g.is_signal else 'no'}<extra></extra>"),
            ), row=1, col=col)

    # ticks at 1, 2, 5 x 10^k inside the range, so the narrow panels stay readable
    tick_vals = [m * 10.0 ** k for k in range(-3, 6) for m in (1, 2, 5)
                 if x_range[0] <= np.log10(m * 10.0 ** k) <= x_range[1]]
    fig_groups.update_xaxes(type="log", range=x_range, title_text="ROR (log scale)",
                            tickvals=tick_vals, ticktext=[f"{v:g}" for v in tick_vals])
    fig_groups.update_yaxes(categoryorder="array", categoryarray=row_labels[::-1], type="category")  # first group on top
    fig_groups.update_layout(height=150 + 48 * len(row_labels), template="plotly_dark",
                             margin=dict(l=10, r=10, t=70, b=40))
    st.plotly_chart(fig_groups, use_container_width=True)

    source_note = ("" if DATABASE_PATH.exists() else
                   " Without data/faers.duckdb the precomputed groups are shown (under 65 / 65+); "
                   "the under 21 and 21–64 groups need the database.")
    st.caption(
        "Each row is the ROR calculated with only that group's reports, all years together, against each comparator. "
        "In each panel the dashed line and shaded band are the all-patients ROR and its 95% CI (the baseline), and "
        "the dotted line is ROR = 1. All three panels use the same scale, so you can read a row straight across. "
        "Reports with unknown sex or age count only towards the baseline. Groups with fewer than 3 reports for this "
        "pair are not estimated (PDF section 10). Differences show how reporting differs between groups, not "
        "differences in risk." + source_note
    )
    with st.expander("Show the patient-group numbers"):
        tables = []
        for comp, label, _ in SUBGROUP_PANELS:
            groups, base, _ = panel_data[comp]
            if base is None:
                continue
            both = pd.concat([pd.DataFrame([base]).assign(stratum="all"), groups], ignore_index=True)
            tables.append(both.assign(comparator=label,
                                      group=both["stratum"].map(lambda s: "All patients" if s == "all" else GROUP_LABELS.get(s, s))))
        if tables:
            st.dataframe(pd.concat(tables, ignore_index=True)[["comparator", "group", "a", "b", "c", "d", "ror", "ror_low", "ror_high", "is_signal"]]
                         .round({"ror": 2, "ror_low": 2, "ror_high": 2}), hide_index=True, use_container_width=True)

st.markdown("---")

# ==================== 8D SIGNAL FINGERPRINT ====================
st.header("Signal fingerprint (eight-dimensional embedding)")

# query signal_embeddings.csv to retrieve dimension scores for the selected pair
pair_row = drug_subset[drug_subset["pt"] == selected_event]

if pair_row.empty:
    st.warning("No embedding data found for this specific drug-event pair.")
else:
    row = pair_row.iloc[0]
    
    dims = {
        "Persistence (P)": ("persistence_score", "persistence"),
        "Robustness (R)": ("comparator_robustness_score", "comparator_robustness"),
        "Strength (S)": ("signal_strength_score", "signal_strength"),
        "Uncertainty (U)": ("uncertainty_score", "uncertainty"),
        "Class anomaly (C)": ("class_anomaly_score", "class_anomaly"),
        "Heterogeneity (H)": ("demographic_heterogeneity_score", "demographic_heterogeneity"),
        "Volatility (V)": ("volatility_score", "volatility"),
        "Trend (T)": ("trend_score", "trend"),
    }

    categories = list(dims.keys())
    scores = [row.get(score_col, 0) if pd.notna(row.get(score_col)) else 0 for score_col, _ in dims.values()]
    
    scores_closed = scores + [scores[0]]
    categories_closed = categories + [categories[0]]

    col_chart, col_metrics = st.columns([2, 1])

    with col_chart:
        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=scores_closed,
            theta=categories_closed,
            fill='toself',
            name=f"{selected_drug} - {selected_event}",
            line=dict(color="#1f77b4", width=2),
            fillcolor="rgba(31, 119, 180, 0.25)"
        ))
        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 100], tickfont=dict(size=10))
            ),
            showlegend=False,
            height=500,
            template="plotly_dark",
            margin=dict(l=40, r=40, t=20, b=20)
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    with col_metrics:
        st.subheader("Dimension Values")
        sub_cols = st.columns(2)
        idx = 0
        for label, (_, raw_col) in dims.items():
            raw_val = row.get(raw_col)
            val_display = f"{raw_val:.2f}" if pd.notna(raw_val) else "n/a"
            with sub_cols[idx % 2]:
                st.metric(label=label, value=val_display)
            idx += 1

    st.caption("Each axis is the empirical percentile (0-100) of that dimension across all eligible Drug x Outcome pairs. Missing dimensions plot at 0.")