import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path

# Setup page configuration
st.set_page_config(page_title="FAERS Warfarin Explorer", layout="wide")
st.title("FAERS Warfarin — Interactive Reaction Explorer")

@st.cache_data
def load_data():
    """Loads and caches the FAERS data so it only runs once per session."""
    csv_file = Path("FAERS_warfarin_2004-2025_filtered_drug_rows.csv")
    if not csv_file.exists():
        st.error(f"Could not find {csv_file.resolve()}. Put the CSV in the same folder as this script.")
        st.stop()
        
    df = pd.read_csv(csv_file, low_memory=False)
    
    # Filter usable rows
    data = df[["Safetyreport ID", "Reactions", "report_year"]].copy()
    data = data.dropna(subset=["Safetyreport ID", "Reactions", "report_year"])
    
    # Split combined reaction strings into individual event terms
    data["Reaction"] = data["Reactions"].astype(str).str.split(r"\s*/\s*", regex=True)
    events = data.explode("Reaction", ignore_index=True)
    events["Reaction"] = events["Reaction"].astype(str).str.strip().str.upper()
    events = events[events["Reaction"].ne("")]
    
    # Remove duplicate report-event combinations
    events = events.drop_duplicates(subset=["Safetyreport ID", "Reaction"])
    
    # Get top 15 reactions
    top_n = 15
    top = (
        events.groupby("Reaction")["Safetyreport ID"]
        .nunique()
        .sort_values(ascending=False)
        .head(top_n)
        .sort_values()
    )
    
    return df, events, top

# Load cached data
df, events, top = load_data()
years = sorted(events["report_year"].astype(int).unique())
reactions_list = top.sort_values(ascending=False).index.tolist()

# Streamlit native dropdown UI
selected_reaction = st.selectbox(
    "Select an Adverse-Event Term to View Annual Trends:", 
    options=reactions_list,
    index=0
)

# Calculate annual counts specifically for the selected reaction
selected_events = events[events["Reaction"] == selected_reaction]
counts = (
    selected_events.groupby("report_year")["Safetyreport ID"]
    .nunique()
    .reindex(years, fill_value=0)
)

# Build the interactive Plotly figure
fig = make_subplots(
    rows=2, cols=1,
    vertical_spacing=0.14,
    subplot_titles=(
        f"Top {len(top)} reported adverse-event terms",
        f"Annual reports: {selected_reaction}",
    ),
)

# Top reactions bar chart (highlights the currently selected reaction)
fig.add_trace(
    go.Bar(
        x=top.values,
        y=top.index,
        orientation="h",
        name="Unique reports",
        marker_color=["#1f77b4" if r == selected_reaction else "#d3d3d3" for r in top.index],
        hovertemplate="%{y}<br>Reports: %{x:,}<extra></extra>",
    ),
    row=1, col=1,
)

# Annual trend line chart (only plots the selected reaction)
fig.add_trace(
    go.Scatter(
        x=years,
        y=counts.values,
        mode="lines+markers",
        name=selected_reaction,
        line=dict(color="#1f77b4"),
        hovertemplate="Year: %{x}<br>Reports: %{y:,}<extra></extra>",
    ),
    row=2, col=1,
)

fig.update_layout(
    height=800,
    margin=dict(l=140, r=40, t=60, b=50),
    hovermode="x unified",
    template="plotly_white",
    showlegend=False
)

fig.update_xaxes(title_text="Unique reports", row=1, col=1)
fig.update_yaxes(title_text="Adverse-event term", row=1, col=1)
fig.update_xaxes(title_text="Year", row=2, col=1)
fig.update_yaxes(title_text="Unique reports", row=2, col=1)

# Render figure in the Streamlit UI
st.plotly_chart(fig, use_container_width=True)

# Replace terminal print statements with Streamlit metric cards
st.markdown("---")
cols = st.columns(3)
cols[0].metric("Rows Loaded", f"{len(df):,}")
cols[1].metric("Unique Reports", f"{df['Safetyreport ID'].nunique():,}")
cols[2].metric("Unique Reaction Terms", f"{events['Reaction'].nunique():,}")