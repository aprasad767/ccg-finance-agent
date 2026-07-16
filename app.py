"""
app.py — Intel CCG Finance Agent: Streamlit UI.

Interactive front end over the deterministic Pandas calculation engine in
engine.py: SKU-level data browsing, Price-Volume-Mix bridges, and What-If
gross-margin scenario modeling.

Run locally:
    streamlit run app.py

Deploy: push this repo to GitHub and connect it at share.streamlit.io
(entry point: app.py). See README.md for details.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import engine

# ---------------------------------------------------------------------------
# Palette — validated categorical / diverging colors (see dataviz skill).
# Diverging blue<->red for increase/decrease (waterfalls); categorical
# blue/green for the two-series Baseline vs Scenario comparison.
# ---------------------------------------------------------------------------
BLUE = "#2a78d6"
GREEN = "#008300"
RED = "#e34948"
GRAY_NEUTRAL = "#898781"
GRIDLINE = "#e1e0d9"
SURFACE = "#fcfcfb"

st.set_page_config(page_title="Intel CCG Finance Agent", layout="wide")


@st.cache_data
def get_data() -> pd.DataFrame:
    return engine.load_data()


def fmt_usd(x) -> str:
    return "—" if pd.isna(x) else f"${x:,.0f}"


def fmt_pct(x) -> str:
    return "—" if pd.isna(x) else f"{x:,.1f}%"


def money_cols(df: pd.DataFrame) -> dict:
    return {c: fmt_usd for c in df.columns if any(
        k in c for k in ("Revenue", "COGS", "Gross_Margin", "Price", "Cost", "Effect")
    ) and "Pct" not in c}


def waterfall_chart(labels: list[str], values: list[float], title: str, y_title: str) -> go.Figure:
    measures = ["absolute"] + ["relative"] * (len(labels) - 2) + ["total"]
    fig = go.Figure(go.Waterfall(
        orientation="v",
        measure=measures,
        x=labels,
        y=values,
        increasing={"marker": {"color": BLUE}},
        decreasing={"marker": {"color": RED}},
        totals={"marker": {"color": GRAY_NEUTRAL}},
        connector={"line": {"color": GRIDLINE, "width": 1}},
        text=[fmt_usd(v) for v in values],
        textposition="outside",
        hovertemplate="%{x}<br>%{text}<extra></extra>",
    ))
    fig.update_layout(
        title=title,
        yaxis_title=y_title,
        showlegend=False,
        plot_bgcolor=SURFACE,
        paper_bgcolor=SURFACE,
        margin=dict(t=50, b=30),
    )
    fig.update_yaxes(gridcolor=GRIDLINE, zerolinecolor=GRIDLINE)
    return fig


def dumbbell_chart(data: pd.DataFrame, category_col: str, before_col: str, after_col: str,
                    title: str, x_title: str) -> go.Figure:
    data = data.sort_values(before_col)
    fig = go.Figure()
    for _, row in data.iterrows():
        fig.add_shape(
            type="line",
            x0=row[before_col], x1=row[after_col],
            y0=row[category_col], y1=row[category_col],
            line=dict(color=GRIDLINE, width=3),
            layer="below",
        )
    fig.add_trace(go.Scatter(
        x=data[before_col], y=data[category_col], mode="markers", name="Baseline",
        marker=dict(color=BLUE, size=12),
        hovertemplate="%{y}<br>Baseline: %{x:$,.0f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=data[after_col], y=data[category_col], mode="markers", name="Scenario",
        marker=dict(color=GREEN, size=12),
        hovertemplate="%{y}<br>Scenario: %{x:$,.0f}<extra></extra>",
    ))
    fig.update_layout(
        title=title,
        xaxis_title=x_title,
        plot_bgcolor=SURFACE,
        paper_bgcolor=SURFACE,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=60),
    )
    fig.update_xaxes(gridcolor=GRIDLINE, zerolinecolor=GRIDLINE)
    return fig


def revenue_bar_chart(data: pd.DataFrame, category_col: str, value_col: str, title: str) -> go.Figure:
    data = data.sort_values(value_col, ascending=True)
    fig = go.Figure(go.Bar(
        x=data[value_col], y=data[category_col], orientation="h",
        marker=dict(color=BLUE),
        hovertemplate="%{y}<br>%{x:$,.0f}<extra></extra>",
    ))
    fig.update_layout(
        title=title,
        plot_bgcolor=SURFACE,
        paper_bgcolor=SURFACE,
        margin=dict(t=50),
        showlegend=False,
    )
    fig.update_xaxes(gridcolor=GRIDLINE, zerolinecolor=GRIDLINE)
    return fig


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

df = get_data()
periods = engine.list_periods(df)
segments = sorted(df["Segment"].unique().tolist())
skus = engine.list_skus(df)

st.title("Intel CCG Finance Agent")
st.caption(
    "SKU-level product data, Price-Volume-Mix bridges, and What-If gross "
    "margin scenarios — deterministic Pandas calculations over database.csv."
)

tab_data, tab_pvm, tab_whatif = st.tabs(["SKU Data", "PVM Bridge", "What-If Scenario"])

# --- SKU Data --------------------------------------------------------------
with tab_data:
    st.subheader("SKU Data")
    c1, c2, c3 = st.columns(3)
    f_period = c1.selectbox("Period", ["All"] + periods, key="data_period")
    f_segment = c2.selectbox("Segment", ["All"] + segments, key="data_segment")
    f_sku = c3.selectbox("SKU", ["All"] + skus, key="data_sku")

    scope = engine.get_sku_data(
        period=None if f_period == "All" else f_period,
        segment=None if f_segment == "All" else f_segment,
        sku=None if f_sku == "All" else f_sku,
        df=df,
    )

    total_revenue = scope["Revenue"].sum()
    total_cogs = scope["COGS"].sum()
    total_gm = scope["Gross_Margin"].sum()
    gm_pct = (total_gm / total_revenue * 100.0) if total_revenue else float("nan")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Revenue", fmt_usd(total_revenue))
    k2.metric("COGS", fmt_usd(total_cogs))
    k3.metric("Gross Margin", fmt_usd(total_gm))
    k4.metric("Gross Margin %", fmt_pct(gm_pct))

    if not scope.empty:
        by_sku = scope.groupby("SKU", as_index=False)["Revenue"].sum()
        st.plotly_chart(
            revenue_bar_chart(by_sku, "SKU", "Revenue", "Revenue by SKU"),
            use_container_width=True,
        )

    st.dataframe(scope.style.format(money_cols(scope)), use_container_width=True)
    st.download_button(
        "Download CSV", scope.to_csv(index=False), file_name="sku_data.csv",
        mime="text/csv", disabled=scope.empty,
    )

# --- PVM Bridge --------------------------------------------------------------
with tab_pvm:
    st.subheader("Price-Volume-Mix Bridge")
    c1, c2, c3 = st.columns(3)
    from_idx = 0
    to_idx = len(periods) - 1 if len(periods) > 1 else 0
    period_from = c1.selectbox("From period", periods, index=from_idx, key="pvm_from")
    period_to = c2.selectbox("To period", periods, index=to_idx, key="pvm_to")
    group_by = c3.radio("Group by", ["SKU", "Segment"], horizontal=True, key="pvm_group")

    if period_from == period_to:
        st.warning("Choose two different periods to compute a bridge.")
    else:
        bridge = engine.calculate_pvm(period_from, period_to, group_by=group_by, df=df)
        total_row = bridge[bridge[group_by] == "TOTAL"].iloc[0]

        rev_fig = waterfall_chart(
            [f"{period_from} Revenue", "Price", "Volume", "Mix", f"{period_to} Revenue"],
            [total_row["Revenue_Prior"], total_row["Price_Effect"], total_row["Volume_Effect"],
             total_row["Mix_Effect"], total_row["Revenue_Current"]],
            "Revenue Bridge", "Revenue ($)",
        )
        gm_fig = waterfall_chart(
            [f"{period_from} Gross Margin", "Price", "Volume", "Mix", "Cost", f"{period_to} Gross Margin"],
            [total_row["Gross_Margin_Prior"], total_row["Price_Effect"], total_row["Volume_Effect_GM"],
             total_row["Mix_Effect_GM"], total_row["Cost_Effect"], total_row["Gross_Margin_Current"]],
            "Gross Margin Bridge", "Gross Margin ($)",
        )

        cc1, cc2 = st.columns(2)
        cc1.plotly_chart(rev_fig, use_container_width=True)
        cc2.plotly_chart(gm_fig, use_container_width=True)
        st.caption(
            "Revenue bridge: Price + Volume + Mix effects reconcile exactly to the revenue "
            "change. Gross margin bridge: Price + Volume (GM) + Mix (GM) + Cost effects "
            "reconcile exactly to the gross-margin change — volume/mix are valued at prior "
            "unit margin here rather than prior price."
        )

        st.dataframe(bridge.style.format(money_cols(bridge)), use_container_width=True)
        st.download_button(
            "Download CSV", bridge.to_csv(index=False),
            file_name=f"pvm_{period_from}_to_{period_to}_{group_by}.csv", mime="text/csv",
        )

# --- What-If Scenario --------------------------------------------------------
with tab_whatif:
    st.subheader("What-If Gross Margin Scenario")
    c1, c2, c3 = st.columns(3)
    wi_period = c1.selectbox("Period", periods, index=len(periods) - 1, key="wi_period")
    wi_segment = c2.selectbox("Segment", ["All"] + segments, key="wi_segment")
    wi_sku = c3.selectbox("SKU", ["All"] + skus, key="wi_sku")

    s1, s2, s3 = st.columns(3)
    price_pct = s1.slider("Price change %", -50.0, 50.0, 0.0, 0.5, key="wi_price")
    volume_pct = s2.slider("Volume change %", -50.0, 50.0, 0.0, 0.5, key="wi_volume")
    cogs_pct = s3.slider("Unit cost change %", -50.0, 50.0, 0.0, 0.5, key="wi_cogs")

    try:
        scenario = engine.what_if_scenario(
            wi_period,
            price_change_pct=price_pct,
            volume_change_pct=volume_pct,
            cogs_change_pct=cogs_pct,
            segment=None if wi_segment == "All" else wi_segment,
            sku=None if wi_sku == "All" else wi_sku,
            df=df,
        )
    except ValueError as exc:
        st.error(str(exc))
    else:
        total_row = scenario[scenario["SKU"] == "TOTAL"].iloc[0]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Revenue", fmt_usd(total_row["Revenue_Scenario"]),
                   fmt_usd(total_row["Revenue_Scenario"] - total_row["Revenue_Baseline"]))
        k2.metric("Gross Margin", fmt_usd(total_row["Gross_Margin_Scenario"]),
                   fmt_usd(total_row["Gross_Margin_Delta"]))
        k3.metric("Gross Margin %", fmt_pct(total_row["Gross_Margin_Pct_Scenario"]),
                   fmt_pct(total_row["Gross_Margin_Pct_Scenario"] - total_row["Gross_Margin_Pct_Baseline"]))
        k4.metric("COGS", fmt_usd(total_row["COGS_Scenario"]),
                   fmt_usd(total_row["COGS_Scenario"] - total_row["COGS_Baseline"]), delta_color="inverse")

        detail = scenario[scenario["SKU"] != "TOTAL"]
        if not detail.empty:
            st.plotly_chart(
                dumbbell_chart(detail, "SKU", "Gross_Margin_Baseline", "Gross_Margin_Scenario",
                               "Gross Margin: Baseline vs Scenario", "Gross Margin ($)"),
                use_container_width=True,
            )

        st.dataframe(scenario.style.format(money_cols(scenario) | {
            c: fmt_pct for c in scenario.columns if "Pct" in c
        }), use_container_width=True)
        st.download_button(
            "Download CSV", scenario.to_csv(index=False),
            file_name=f"whatif_{wi_period}.csv", mime="text/csv",
        )
