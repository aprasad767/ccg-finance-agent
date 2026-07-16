"""
main.py — Intel CCG Finance sandbox HTTP API.

Wraps the deterministic Pandas calculations in engine.py as HTTP endpoints
using FastAPI. All calculations are deterministic operations over
database.csv (Q1_2026 and Q2_2026 mock SKU data).

Run directly for local testing:
    uvicorn main:app --reload
"""

from __future__ import annotations

from typing import Optional

from fastapi import FastAPI, HTTPException, Query

import engine

app = FastAPI(
    title="Intel CCG Finance Agent",
    description=(
        "HTTP API for Intel CCG (Client Computing Group) finance analysis: "
        "SKU-level product data, Price-Volume-Mix (PVM) bridges between "
        "periods, and What-If gross margin scenario modeling."
    ),
)


@app.get("/periods")
def list_periods() -> list[str]:
    """List every reporting period available in the SKU database (e.g. Q1_2026, Q2_2026)."""
    return engine.list_periods()


@app.get("/skus")
def list_skus() -> list[str]:
    """List every SKU present in the SKU database."""
    return engine.list_skus()


@app.get("/sku-data")
def get_sku_data(
    period: Optional[str] = Query(None, description='e.g. "Q1_2026" or "Q2_2026"'),
    segment: Optional[str] = Query(None, description='e.g. "Notebook" or "Desktop"'),
    sku: Optional[str] = Query(None, description='e.g. "Core Ultra 7"'),
) -> list[dict]:
    """Fetch raw + derived (Revenue, COGS, Gross_Margin) SKU-level records."""
    df = engine.get_sku_data(period=period, segment=segment, sku=sku)
    return df.to_dict(orient="records")


@app.get("/pvm")
def run_pvm_analysis(
    period_from: str = Query(..., description='Baseline/prior period, e.g. "Q1_2026"'),
    period_to: str = Query(..., description='Comparison/current period, e.g. "Q2_2026"'),
    group_by: str = Query("SKU", description='Bridge granularity — "SKU" or "Segment"'),
) -> list[dict]:
    """Run a Price-Volume-Mix (PVM) bridge between two periods.

    Decomposes the change from `period_from` to `period_to` into two
    reconciling bridges: a revenue bridge (Price_Effect + Volume_Effect +
    Mix_Effect = Revenue_Variance) and a gross-margin bridge (Price_Effect +
    Volume_Effect_GM + Mix_Effect_GM + Cost_Effect = Gross_Margin_Variance).
    """
    try:
        result = engine.calculate_pvm(period_from, period_to, group_by=group_by)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return result.to_dict(orient="records")


@app.get("/what-if")
def run_whatif_scenario(
    period: str = Query(..., description='Baseline period to shock, e.g. "Q2_2026"'),
    price_change_pct: float = Query(0.0, description="% change to ASP, e.g. 5.0 for +5%"),
    volume_change_pct: float = Query(0.0, description="% change to Units, e.g. 10.0 for +10%"),
    cogs_change_pct: float = Query(0.0, description="% change to COGS per unit, e.g. -2.0 for -2%"),
    segment: Optional[str] = Query(None, description='Optional scope filter, e.g. "Notebook"'),
    sku: Optional[str] = Query(None, description='Optional scope filter, e.g. "Core Ultra 7"'),
) -> list[dict]:
    """Run a What-If gross margin scenario by shocking price, volume, and/or unit cost.

    Applies percentage changes to a baseline period (optionally scoped to
    one segment or SKU) and reports baseline vs scenario revenue, COGS,
    gross margin, and gross margin %.
    """
    try:
        result = engine.what_if_scenario(
            period,
            price_change_pct=price_change_pct,
            volume_change_pct=volume_change_pct,
            cogs_change_pct=cogs_change_pct,
            segment=segment,
            sku=sku,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return result.to_dict(orient="records")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
