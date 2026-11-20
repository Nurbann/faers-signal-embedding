import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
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
    base_path = Path("handoff")
    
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

# use the comprehensive drug list for the pairwise selector (matching the medication side panel style)
pairwise_options = sorted(embeddings_df["canonical_drug"].dropna().unique())

selected_pairwise = st.sidebar.selectbox(
    "Compare directly against",
    options=pairwise_options if pairwise_options else ["None available"]
)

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
    col_m4.metric("Reports (this pair)", f"{int(r_feat.get('n_reports', 0)):,}" if pd.notna(r_feat.get('n_reports')) else "n/a")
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
chart_data = pair_annual_subset[pair_annual_subset["a"] >= min_reports_slider]

fig_annual = go.Figure()

comparators_to_plot = [
    ("curated_universe", "Curated universe", "#1f77b4", "solid"),
    ("same_class", "Same therapeutic class", "#ff7f0e", "dash"),
    (selected_pairwise, f"Pairwise vs {selected_pairwise}", "#2ca02c", "dot")
]

for comp_key, comp_label, comp_color, comp_dash in comparators_to_plot:
    if not comp_key or comp_key == "None available":
        continue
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
            hovertemplate="Year: %{x}<br>ROR: %{y:.2f}<extra></extra>"
        ))

fig_annual.add_hline(y=1.0, line_dash="dash", line_color="gray", annotation_text="ROR = 1", annotation_position="top right")

fig_annual.update_layout(
    xaxis_title="Year",
    yaxis_title="Reporting Odds Ratio",
    yaxis_type="log",
    height=500,
    template="plotly_dark",
    margin=dict(l=50, r=30, t=30, b=40),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
)

st.plotly_chart(fig_annual, use_container_width=True)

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
