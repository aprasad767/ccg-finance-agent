"""
server.py — Intel CCG Finance sandbox MCP server.

Wraps the deterministic Pandas calculations in engine.py as discoverable
tools over the Model Context Protocol (MCP), using the FastMCP interface
shipped with the official `mcp` Python SDK (mcp.server.fastmcp).

Run directly for local stdio testing:
    python server.py

Or point an MCP-compatible client (Claude Desktop, Claude Code, etc.) at
this script as a stdio server.
"""

from __future__ import annotations

from typing import Optional

from mcp.server.fastmcp import FastMCP

import engine

mcp = FastMCP(
    "Intel CCG Finance Agent",
    instructions=(
        "Tools for Intel CCG (Client Computing Group) finance analysis: "
        "SKU-level product data, Price-Volume-Mix (PVM) bridges between "
        "periods, and What-If gross margin scenario modeling. All "
        "calculations are deterministic Pandas operations over "
        "database.csv (Q1_2026 and Q2_2026 mock SKU data)."
    ),
)


@mcp.tool()
def list_periods() -> list[str]:
    """List every reporting period available in the SKU database (e.g. Q1_2026, Q2_2026)."""
    return engine.list_periods()


@mcp.tool()
def list_skus() -> list[str]:
    """List every SKU present in the SKU database."""
    return engine.list_skus()


@mcp.tool()
def get_sku_data(period: Optional[str] = None, segment: Optional[str] = None,
                  sku: Optional[str] = None) -> list[dict]:
    """Fetch raw + derived (Revenue, COGS, Gross_Margin) SKU-level records.

    Args:
        period: Optional filter, e.g. "Q1_2026" or "Q2_2026". Omit for all periods.
        segment: Optional filter, e.g. "Notebook" or "Desktop". Case-insensitive.
        sku: Optional filter, e.g. "Core Ultra 7". Case-insensitive.

    Returns:
        A list of row dicts with Period, Segment, SKU, Units, ASP,
        COGS_Per_Unit, Revenue, COGS, and Gross_Margin.
    """
    df = engine.get_sku_data(period=period, segment=segment, sku=sku)
    return df.to_dict(orient="records")


@mcp.tool()
def run_pvm_analysis(period_from: str, period_to: str, group_by: str = "SKU") -> list[dict]:
    """Run a Price-Volume-Mix (PVM) bridge between two periods.

    Decomposes the change from `period_from` to `period_to` into two
    reconciling bridges:
      - Revenue bridge: Price_Effect + Volume_Effect + Mix_Effect always
        reconciles exactly to Revenue_Variance (effects valued at prior price).
      - Gross margin bridge: Price_Effect + Volume_Effect_GM + Mix_Effect_GM +
        Cost_Effect always reconciles exactly to Gross_Margin_Variance
        (volume/mix effects valued at prior unit margin instead of price).
    Both reconcile per row and in the totals row across the whole portfolio.

    Args:
        period_from: Baseline/prior period, e.g. "Q1_2026".
        period_to: Comparison/current period, e.g. "Q2_2026".
        group_by: Bridge granularity — "SKU" (default) or "Segment".

    Returns:
        A list of row dicts, one per group plus a final "TOTAL" row, each
        with Units/Price/Cost prior vs current, the six effects
        (Price_Effect, Volume_Effect, Mix_Effect, Cost_Effect,
        Volume_Effect_GM, Mix_Effect_GM), and the Revenue/Gross_Margin
        bridge totals.
    """
    result = engine.calculate_pvm(period_from, period_to, group_by=group_by)
    return result.to_dict(orient="records")


@mcp.tool()
def run_whatif_scenario(period: str,
                         price_change_pct: float = 0.0,
                         volume_change_pct: float = 0.0,
                         cogs_change_pct: float = 0.0,
                         segment: Optional[str] = None,
                         sku: Optional[str] = None) -> list[dict]:
    """Run a What-If gross margin scenario by shocking price, volume, and/or unit cost.

    Applies percentage changes to a baseline period (optionally scoped to
    one segment or SKU) and reports baseline vs scenario revenue, COGS,
    gross margin, and gross margin %.

    Args:
        period: Baseline period to shock, e.g. "Q2_2026".
        price_change_pct: % change to ASP, e.g. 5.0 for +5%, -3.0 for -3%.
        volume_change_pct: % change to Units, e.g. 10.0 for +10%.
        cogs_change_pct: % change to COGS per unit, e.g. -2.0 for a 2% cost reduction.
        segment: Optional scope filter, e.g. "Notebook". Omit for whole portfolio.
        sku: Optional scope filter, e.g. "Core Ultra 7". Omit for whole portfolio/segment.

    Returns:
        A list of row dicts, one per SKU in scope plus a final "TOTAL" row,
        each with baseline vs scenario Units/ASP/COGS-per-unit, Revenue,
        COGS, Gross_Margin, Gross_Margin_Pct, and Gross_Margin_Delta.
    """
    result = engine.what_if_scenario(
        period,
        price_change_pct=price_change_pct,
        volume_change_pct=volume_change_pct,
        cogs_change_pct=cogs_change_pct,
        segment=segment,
        sku=sku,
    )
    return result.to_dict(orient="records")


if __name__ == "__main__":
    mcp.run()
