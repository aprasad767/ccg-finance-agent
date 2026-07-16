"""
engine.py — Intel CCG Finance sandbox: deterministic Pandas calculation engine.

Two families of analysis, both pure functions of the input DataFrame (no
randomness, no hidden state) so results are reproducible and auditable:

1. PVM (Price-Volume-Mix) bridge — decomposes the revenue and gross-margin
   change between two periods into Price, Volume, Mix, and Cost effects.
2. What-If gross margin scenarios — applies hypothetical % shocks to price,
   volume, and/or unit cost for a given period/scope and reports the
   resulting revenue, COGS, gross margin, and margin %.

Data contract (database.csv):
    Period, Segment, SKU, Units, ASP, COGS_Per_Unit

    Period          e.g. "Q1_2026", "Q2_2026"
    Segment         product line, e.g. "Notebook", "Desktop"
    SKU             product name, e.g. "Core Ultra 7"
    Units           unit volume sold in the period
    ASP             average selling price per unit
    COGS_Per_Unit   cost of goods sold per unit
"""

from __future__ import annotations

import os
from typing import Optional

import pandas as pd

DEFAULT_DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "database.csv")

REQUIRED_COLUMNS = ["Period", "Segment", "SKU", "Units", "ASP", "COGS_Per_Unit"]


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------

def load_data(csv_path: str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load and lightly validate the SKU database.

    Adds derived Revenue / COGS / Gross_Margin columns so downstream
    functions never have to recompute them (and always compute them the
    same way).
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Data file not found: {csv_path}")

    df = pd.read_csv(csv_path)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"database.csv is missing required columns: {missing}")

    df["Units"] = df["Units"].astype(float)
    df["ASP"] = df["ASP"].astype(float)
    df["COGS_Per_Unit"] = df["COGS_Per_Unit"].astype(float)

    df["Revenue"] = df["Units"] * df["ASP"]
    df["COGS"] = df["Units"] * df["COGS_Per_Unit"]
    df["Gross_Margin"] = df["Revenue"] - df["COGS"]

    return df


def list_periods(df: Optional[pd.DataFrame] = None) -> list:
    df = df if df is not None else load_data()
    return sorted(df["Period"].unique().tolist())


def list_skus(df: Optional[pd.DataFrame] = None) -> list:
    df = df if df is not None else load_data()
    return sorted(df["SKU"].unique().tolist())


def get_sku_data(period: Optional[str] = None, segment: Optional[str] = None,
                  sku: Optional[str] = None, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Filtered view of the raw + derived SKU data."""
    df = df if df is not None else load_data()
    if period is not None:
        df = df[df["Period"] == period]
    if segment is not None:
        df = df[df["Segment"].str.lower() == segment.lower()]
    if sku is not None:
        df = df[df["SKU"].str.lower() == sku.lower()]
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------
# PVM (Price-Volume-Mix) bridge
# --------------------------------------------------------------------------

def _pvm_bridge(g0: pd.DataFrame, g1: pd.DataFrame, group_cols: list) -> pd.DataFrame:
    """Core PVM math shared by revenue and gross-margin bridges.

    Standard FP&A decomposition per group i, valuing volume/mix effects at
    the *prior*-period rate and the price/cost effects at *current*-period
    volume:

        Price Effect_i  = (P1_i - P0_i) * Q1_i
        Volume Effect_i = (Q1_total - Q0_total) * (Q0_i / Q0_total) * P0_i
        Mix Effect_i    = (Q1_i - Q0_i - Volume-driven units_i) * P0_i

    Price_Effect + Volume_Effect + Mix_Effect sum exactly to (Revenue1_i -
    Revenue0_i) per group, and to the total revenue variance across groups.

    Gross margin needs its own volume/mix terms: valuing volume/mix at the
    prior *unit margin* (P0 - C0) rather than prior price, since volume and
    mix changes flow through to margin dollars at the margin rate, not the
    revenue rate. Price_Effect + Volume_Effect_GM + Mix_Effect_GM +
    Cost_Effect sum exactly to (GrossMargin1_i - GrossMargin0_i).
    """
    merged = pd.merge(
        g0, g1, on=group_cols, how="outer", suffixes=("_0", "_1")
    ).fillna(0.0)

    q0_total = merged["Units_0"].sum()
    q1_total = merged["Units_1"].sum()
    total_volume_change = q1_total - q0_total

    out = merged[group_cols].copy()
    out["Units_Prior"] = merged["Units_0"]
    out["Units_Current"] = merged["Units_1"]
    out["Price_Prior"] = merged["ASP_0"]
    out["Price_Current"] = merged["ASP_1"]
    out["Cost_Prior"] = merged["COGS_Per_Unit_0"]
    out["Cost_Current"] = merged["COGS_Per_Unit_1"]

    # Prior-period mix share (guard divide-by-zero for a brand-new group),
    # and the unit count attributable to volume — independent of which rate
    # (price or margin) it gets valued at below.
    prior_mix_share = merged["Units_0"] / q0_total if q0_total else 0.0
    volume_driven_units = total_volume_change * prior_mix_share

    out["Price_Effect"] = (merged["ASP_1"] - merged["ASP_0"]) * merged["Units_1"]
    out["Volume_Effect"] = volume_driven_units * merged["ASP_0"]
    out["Mix_Effect"] = ((merged["Units_1"] - merged["Units_0"]) - volume_driven_units) * merged["ASP_0"]

    # Cost (COGS-per-unit) effect on gross margin, mirroring Price_Effect
    # but with a sign flip (higher unit cost erodes margin).
    out["Cost_Effect"] = -(merged["COGS_Per_Unit_1"] - merged["COGS_Per_Unit_0"]) * merged["Units_1"]

    # Margin-rate volume/mix effects (for the gross-margin bridge only) —
    # same units as above, valued at prior *unit margin* instead of price.
    prior_unit_margin = merged["ASP_0"] - merged["COGS_Per_Unit_0"]
    out["Volume_Effect_GM"] = volume_driven_units * prior_unit_margin
    out["Mix_Effect_GM"] = ((merged["Units_1"] - merged["Units_0"]) - volume_driven_units) * prior_unit_margin

    out["Revenue_Prior"] = merged["Units_0"] * merged["ASP_0"]
    out["Revenue_Current"] = merged["Units_1"] * merged["ASP_1"]
    out["Revenue_Variance"] = out["Revenue_Current"] - out["Revenue_Prior"]

    out["Gross_Margin_Prior"] = out["Revenue_Prior"] - merged["Units_0"] * merged["COGS_Per_Unit_0"]
    out["Gross_Margin_Current"] = out["Revenue_Current"] - merged["Units_1"] * merged["COGS_Per_Unit_1"]
    out["Gross_Margin_Variance"] = out["Gross_Margin_Current"] - out["Gross_Margin_Prior"]

    return out


def calculate_pvm(period_from: str, period_to: str, group_by: str = "SKU",
                   df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Price-Volume-Mix bridge between two periods.

    Args:
        period_from: prior period label, e.g. "Q1_2026"
        period_to:   current period label, e.g. "Q2_2026"
        group_by:    "SKU" or "Segment" — granularity of the bridge rows
        df:          optional pre-loaded DataFrame (defaults to database.csv)

    Returns:
        One row per group with Price_Effect, Volume_Effect, Mix_Effect,
        Cost_Effect, Volume_Effect_GM, Mix_Effect_GM, and the
        Revenue/Gross_Margin bridge totals.

        Price_Effect + Volume_Effect + Mix_Effect always reconciles exactly
        to Revenue_Variance (revenue bridge, effects valued at prior price).

        Price_Effect + Volume_Effect_GM + Mix_Effect_GM + Cost_Effect always
        reconciles exactly to Gross_Margin_Variance (margin bridge, volume/
        mix effects valued at prior unit margin instead of prior price).
    """
    df = df if df is not None else load_data()
    group_cols = [group_by]

    g0 = df[df["Period"] == period_from].groupby(group_cols, as_index=False).agg(
        Units=("Units", "sum"),
        ASP=("Revenue", "sum"),
    )
    # Recompute weighted-average ASP and COGS/unit at group level (needed
    # when group_by aggregates multiple SKUs, e.g. by Segment).
    g0["ASP"] = df[df["Period"] == period_from].groupby(group_cols)["Revenue"].sum().values / g0["Units"].replace(0, pd.NA)
    g0["ASP"] = g0["ASP"].fillna(0.0)
    g0["COGS_Per_Unit"] = (
        df[df["Period"] == period_from].groupby(group_cols)["COGS"].sum().values
        / df[df["Period"] == period_from].groupby(group_cols)["Units"].sum().values
    )

    g1 = df[df["Period"] == period_to].groupby(group_cols, as_index=False).agg(Units=("Units", "sum"))
    g1["ASP"] = df[df["Period"] == period_to].groupby(group_cols)["Revenue"].sum().values / g1["Units"].replace(0, pd.NA)
    g1["ASP"] = g1["ASP"].fillna(0.0)
    g1["COGS_Per_Unit"] = (
        df[df["Period"] == period_to].groupby(group_cols)["COGS"].sum().values
        / df[df["Period"] == period_to].groupby(group_cols)["Units"].sum().values
    )

    bridge = _pvm_bridge(g0, g1, group_cols)

    totals = pd.DataFrame([{
        group_by: "TOTAL",
        "Units_Prior": bridge["Units_Prior"].sum(),
        "Units_Current": bridge["Units_Current"].sum(),
        "Price_Prior": pd.NA,
        "Price_Current": pd.NA,
        "Cost_Prior": pd.NA,
        "Cost_Current": pd.NA,
        "Price_Effect": bridge["Price_Effect"].sum(),
        "Volume_Effect": bridge["Volume_Effect"].sum(),
        "Mix_Effect": bridge["Mix_Effect"].sum(),
        "Cost_Effect": bridge["Cost_Effect"].sum(),
        "Volume_Effect_GM": bridge["Volume_Effect_GM"].sum(),
        "Mix_Effect_GM": bridge["Mix_Effect_GM"].sum(),
        "Revenue_Prior": bridge["Revenue_Prior"].sum(),
        "Revenue_Current": bridge["Revenue_Current"].sum(),
        "Revenue_Variance": bridge["Revenue_Variance"].sum(),
        "Gross_Margin_Prior": bridge["Gross_Margin_Prior"].sum(),
        "Gross_Margin_Current": bridge["Gross_Margin_Current"].sum(),
        "Gross_Margin_Variance": bridge["Gross_Margin_Variance"].sum(),
    }])

    result = pd.concat([bridge, totals], ignore_index=True)
    return result.round(2)


# --------------------------------------------------------------------------
# What-If gross margin scenarios
# --------------------------------------------------------------------------

def what_if_scenario(period: str,
                      price_change_pct: float = 0.0,
                      volume_change_pct: float = 0.0,
                      cogs_change_pct: float = 0.0,
                      segment: Optional[str] = None,
                      sku: Optional[str] = None,
                      df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Apply hypothetical % shocks to price / volume / unit cost.

    Args:
        period:            baseline period to shock, e.g. "Q2_2026"
        price_change_pct:  e.g. 5.0 for +5%, -3.0 for -3%
        volume_change_pct: e.g. 10.0 for +10%
        cogs_change_pct:   e.g. -2.0 for a 2% reduction in unit cost
        segment / sku:     optionally scope the scenario to one segment or SKU
                            (default: whole portfolio for the period)

    Returns:
        Per-SKU rows plus a TOTAL row with Baseline vs Scenario revenue,
        COGS, gross margin, and gross margin %.
    """
    df = df if df is not None else load_data()
    scope = get_sku_data(period=period, segment=segment, sku=sku, df=df)
    if scope.empty:
        raise ValueError(f"No data found for period={period!r}, segment={segment!r}, sku={sku!r}")

    price_mult = 1.0 + (price_change_pct / 100.0)
    volume_mult = 1.0 + (volume_change_pct / 100.0)
    cogs_mult = 1.0 + (cogs_change_pct / 100.0)

    out = scope[["Period", "Segment", "SKU"]].copy()
    out["Units_Baseline"] = scope["Units"]
    out["ASP_Baseline"] = scope["ASP"]
    out["COGS_Per_Unit_Baseline"] = scope["COGS_Per_Unit"]
    out["Revenue_Baseline"] = scope["Revenue"]
    out["COGS_Baseline"] = scope["COGS"]
    out["Gross_Margin_Baseline"] = scope["Gross_Margin"]

    out["Units_Scenario"] = scope["Units"] * volume_mult
    out["ASP_Scenario"] = scope["ASP"] * price_mult
    out["COGS_Per_Unit_Scenario"] = scope["COGS_Per_Unit"] * cogs_mult
    out["Revenue_Scenario"] = out["Units_Scenario"] * out["ASP_Scenario"]
    out["COGS_Scenario"] = out["Units_Scenario"] * out["COGS_Per_Unit_Scenario"]
    out["Gross_Margin_Scenario"] = out["Revenue_Scenario"] - out["COGS_Scenario"]

    out["Gross_Margin_Pct_Baseline"] = (out["Gross_Margin_Baseline"] / out["Revenue_Baseline"] * 100.0)
    out["Gross_Margin_Pct_Scenario"] = (out["Gross_Margin_Scenario"] / out["Revenue_Scenario"] * 100.0)
    out["Gross_Margin_Delta"] = out["Gross_Margin_Scenario"] - out["Gross_Margin_Baseline"]

    totals = pd.DataFrame([{
        "Period": period,
        "Segment": segment or "ALL",
        "SKU": "TOTAL",
        "Units_Baseline": out["Units_Baseline"].sum(),
        "ASP_Baseline": pd.NA,
        "COGS_Per_Unit_Baseline": pd.NA,
        "Revenue_Baseline": out["Revenue_Baseline"].sum(),
        "COGS_Baseline": out["COGS_Baseline"].sum(),
        "Gross_Margin_Baseline": out["Gross_Margin_Baseline"].sum(),
        "Units_Scenario": out["Units_Scenario"].sum(),
        "ASP_Scenario": pd.NA,
        "COGS_Per_Unit_Scenario": pd.NA,
        "Revenue_Scenario": out["Revenue_Scenario"].sum(),
        "COGS_Scenario": out["COGS_Scenario"].sum(),
        "Gross_Margin_Scenario": out["Gross_Margin_Scenario"].sum(),
        "Gross_Margin_Pct_Baseline": out["Gross_Margin_Baseline"].sum() / out["Revenue_Baseline"].sum() * 100.0,
        "Gross_Margin_Pct_Scenario": out["Gross_Margin_Scenario"].sum() / out["Revenue_Scenario"].sum() * 100.0,
        "Gross_Margin_Delta": out["Gross_Margin_Scenario"].sum() - out["Gross_Margin_Baseline"].sum(),
    }])

    result = pd.concat([out, totals], ignore_index=True)
    return result.round(2)


if __name__ == "__main__":
    # Quick manual sanity check when run directly: python engine.py
    data = load_data()
    print("Loaded periods:", list_periods(data))
    print("Loaded SKUs:", list_skus(data))

    print("\n--- PVM bridge: Q1_2026 -> Q2_2026 (by SKU) ---")
    print(calculate_pvm("Q1_2026", "Q2_2026", group_by="SKU", df=data).to_string(index=False))

    print("\n--- What-If: Q2_2026, price +5%, volume +10%, cogs -2% ---")
    print(what_if_scenario("Q2_2026", price_change_pct=5.0, volume_change_pct=10.0,
                            cogs_change_pct=-2.0, df=data).to_string(index=False))
