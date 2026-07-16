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

import json
import os

import anthropic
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
# Chat — Claude answers questions about the data/logic/scenarios by calling
# the same engine.py functions exposed elsewhere as HTTP/MCP tools.
# ---------------------------------------------------------------------------

CHAT_MODEL = "claude-opus-4-8"

CHAT_SYSTEM_PROMPT = (
    "You are a financial analyst assistant for Intel CCG (Client Computing Group). "
    "You have tools to query SKU-level product data, run Price-Volume-Mix (PVM) "
    "bridges between periods, and run What-If gross margin scenarios — all backed "
    "by deterministic Pandas calculations over the current database.\n\n"
    "Always call a tool to get real numbers before answering a data or scenario "
    'question — never guess or make up figures. For "what changed between X and Y" '
    'questions, use run_pvm_analysis. For "what if" questions, use '
    "run_whatif_scenario. Cite the specific numbers the tools return. Keep answers "
    "concise and grounded in the tool output."
)

CHAT_TOOLS = [
    {
        "name": "list_periods",
        "description": "List every reporting period available in the SKU database (e.g. Q1_2026, Q2_2026).",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "list_skus",
        "description": "List every SKU present in the SKU database.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "get_sku_data",
        "description": "Fetch raw + derived (Revenue, COGS, Gross_Margin) SKU-level records, optionally filtered.",
        "input_schema": {
            "type": "object",
            "properties": {
                "period": {"type": "string", "description": 'e.g. "Q1_2026". Omit for all periods.'},
                "segment": {"type": "string", "description": 'e.g. "Notebook" or "Desktop".'},
                "sku": {"type": "string", "description": 'e.g. "Core Ultra 7".'},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "run_pvm_analysis",
        "description": (
            "Run a Price-Volume-Mix bridge between two periods. Decomposes the revenue "
            "change into Price/Volume/Mix effects (reconciling exactly to the revenue "
            "change) and the gross-margin change into Price/Volume_GM/Mix_GM/Cost "
            "effects (reconciling exactly to the gross-margin change)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "period_from": {"type": "string", "description": 'Baseline period, e.g. "Q1_2026".'},
                "period_to": {"type": "string", "description": 'Comparison period, e.g. "Q2_2026".'},
                "group_by": {"type": "string", "enum": ["SKU", "Segment"], "description": "Bridge granularity."},
            },
            "required": ["period_from", "period_to"],
            "additionalProperties": False,
        },
    },
    {
        "name": "run_whatif_scenario",
        "description": (
            "Run a What-If gross margin scenario by shocking price, volume, and/or unit "
            "cost for a baseline period, optionally scoped to a segment or SKU."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "period": {"type": "string", "description": 'Baseline period to shock, e.g. "Q2_2026".'},
                "price_change_pct": {"type": "number", "description": "% change to ASP, e.g. 5.0 for +5%."},
                "volume_change_pct": {"type": "number", "description": "% change to Units, e.g. 10.0 for +10%."},
                "cogs_change_pct": {"type": "number", "description": "% change to COGS per unit, e.g. -2.0 for -2%."},
                "segment": {"type": "string", "description": 'Optional scope, e.g. "Notebook".'},
                "sku": {"type": "string", "description": 'Optional scope, e.g. "Core Ultra 7".'},
            },
            "required": ["period"],
            "additionalProperties": False,
        },
    },
]


def execute_chat_tool(name: str, tool_input: dict, data: pd.DataFrame) -> str:
    try:
        if name == "list_periods":
            result = engine.list_periods(data)
        elif name == "list_skus":
            result = engine.list_skus(data)
        elif name == "get_sku_data":
            result = engine.get_sku_data(
                period=tool_input.get("period"), segment=tool_input.get("segment"),
                sku=tool_input.get("sku"), df=data,
            ).to_dict(orient="records")
        elif name == "run_pvm_analysis":
            result = engine.calculate_pvm(
                tool_input["period_from"], tool_input["period_to"],
                group_by=tool_input.get("group_by", "SKU"), df=data,
            ).to_dict(orient="records")
        elif name == "run_whatif_scenario":
            result = engine.what_if_scenario(
                tool_input["period"],
                price_change_pct=tool_input.get("price_change_pct", 0.0),
                volume_change_pct=tool_input.get("volume_change_pct", 0.0),
                cogs_change_pct=tool_input.get("cogs_change_pct", 0.0),
                segment=tool_input.get("segment"), sku=tool_input.get("sku"), df=data,
            ).to_dict(orient="records")
        else:
            return json.dumps({"error": f"Unknown tool {name}"})
        return json.dumps(result, default=str)
    except (KeyError, ValueError) as exc:
        return json.dumps({"error": str(exc)})


def get_anthropic_api_key() -> str | None:
    try:
        key = st.secrets.get("ANTHROPIC_API_KEY")
    except Exception:
        key = None
    return key or os.environ.get("ANTHROPIC_API_KEY")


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

tab_data, tab_pvm, tab_whatif, tab_chat = st.tabs(["SKU Data", "PVM Bridge", "What-If Scenario", "Ask"])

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

# --- Ask (chat) ---------------------------------------------------------------
with tab_chat:
    st.subheader("Ask")
    st.caption(
        "Ask about the data, the PVM/What-If math, or run scenarios in plain "
        "English — Claude calls the same engine functions used by the tabs above."
    )

    api_key = get_anthropic_api_key()

    if not api_key:
        st.info(
            "Chat is disabled — no `ANTHROPIC_API_KEY` found. Locally, set it as an "
            "environment variable before running Streamlit. On Streamlit Community "
            "Cloud, add it under **App settings → Secrets** as "
            '`ANTHROPIC_API_KEY = "sk-ant-..."`.'
        )
    else:
        if "chat_messages" not in st.session_state:
            st.session_state.chat_messages = []

        for msg in st.session_state.chat_messages:
            content = msg["content"]
            if isinstance(content, str):
                if content.strip():
                    with st.chat_message(msg["role"]):
                        st.markdown(content)
                continue
            text_parts = [b["text"] for b in content if b.get("type") == "text"]
            tool_calls = [b for b in content if b.get("type") == "tool_use"]
            if text_parts or tool_calls:
                with st.chat_message(msg["role"]):
                    for call in tool_calls:
                        with st.expander(f"🔧 {call['name']}({call['input']})"):
                            st.write("Tool call")
                    for text in text_parts:
                        st.markdown(text)

        if prompt := st.chat_input("e.g. Why did gross margin change from Q1 to Q2?"):
            st.session_state.chat_messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            client = anthropic.Anthropic(api_key=api_key)
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response = None
                    try:
                        for _ in range(6):
                            response = client.messages.create(
                                model=CHAT_MODEL,
                                max_tokens=4096,
                                system=CHAT_SYSTEM_PROMPT,
                                tools=CHAT_TOOLS,
                                messages=st.session_state.chat_messages,
                            )
                            st.session_state.chat_messages.append(
                                {"role": "assistant", "content": [b.model_dump() for b in response.content]}
                            )
                            if response.stop_reason != "tool_use":
                                break
                            tool_results = []
                            for block in response.content:
                                if block.type == "tool_use":
                                    with st.expander(f"🔧 {block.name}({block.input})"):
                                        st.write("Calling tool...")
                                    result = execute_chat_tool(block.name, block.input, df)
                                    tool_results.append({
                                        "type": "tool_result",
                                        "tool_use_id": block.id,
                                        "content": result,
                                    })
                            st.session_state.chat_messages.append({"role": "user", "content": tool_results})
                        if response is not None:
                            final_text = "\n".join(b.text for b in response.content if b.type == "text")
                            st.markdown(final_text or "_(no text response)_")
                    except anthropic.AuthenticationError:
                        st.error("Invalid ANTHROPIC_API_KEY.")
                    except anthropic.RateLimitError:
                        st.error("Rate limited by the Claude API — try again shortly.")
                    except anthropic.APIStatusError as exc:
                        st.error(f"Claude API error: {exc.message}")

        if st.session_state.chat_messages and st.button("Clear chat"):
            st.session_state.chat_messages = []
            st.rerun()
