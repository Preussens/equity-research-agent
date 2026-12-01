"""
src/analytics/compute.py

Pure pandas computation of FinancialMetrics from raw yfinance data.

This is the analytical core that virattt does NOT have.
virattt passes raw JSON to an LLM and asks it to reason about numbers.
We compute all ratios deterministically here; the LLM only synthesizes
pre-verified numbers into narrative.

This node:
  - Has no LLM calls
  - Is fully unit-testable with mock financial data
  - Produces exact numerical outputs that can be asserted in tests
  - Flags data quality issues explicitly rather than silently passing bad data
"""

from __future__ import annotations

import math
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _safe_div(numerator: Optional[float], denominator: Optional[float]) -> Optional[float]:
    """Return None instead of raising on division by zero or None inputs."""
    if numerator is None or denominator is None:
        return None
    if denominator == 0:
        return None
    return numerator / denominator


def _pct(value: Optional[float]) -> Optional[float]:
    """Convert a ratio to a percentage, rounded to 4 decimal places."""
    if value is None:
        return None
    return round(value, 4)


def _cagr(start: float, end: float, years: float) -> Optional[float]:
    """Compound annual growth rate. Returns None if inputs are invalid."""
    if start is None or end is None or years <= 0:
        return None
    if start <= 0:
        return None
    try:
        return round((end / start) ** (1 / years) - 1, 4)
    except Exception:
        return None


def _extract_series(records: list[dict], field: str) -> list[Optional[float]]:
    """
    Extract a time series for a named field from yfinance records.
    Records are ordered newest-first (yfinance default after our transpose).
    Returns list ordered newest-first; None for missing values.
    """
    result = []
    for row in records:
        val = row.get(field)
        if val is None:
            result.append(None)
        else:
            try:
                f = float(val)
                # yfinance pads missing years with NaN — treat as missing
                result.append(None if math.isnan(f) else f)
            except (TypeError, ValueError):
                result.append(None)
    return result


def _first_series(records: list[dict], *fields: str) -> list[Optional[float]]:
    """Return the series for the first field name present (yfinance renames line items)."""
    for field in fields:
        series = _extract_series(records, field)
        if any(v is not None for v in series):
            return series
    return []


def _margin_trend(margins: list[Optional[float]]) -> str:
    """
    Classify trend over available margin history.
    Returns "improving", "stable", or "deteriorating".
    Uses simple linear trend: compare first half mean to second half mean.
    """
    valid = [m for m in margins if m is not None]
    if len(valid) < 2:
        return "insufficient_data"
    mid = len(valid) // 2
    recent_mean = sum(valid[:mid]) / max(mid, 1)
    older_mean = sum(valid[mid:]) / max(len(valid) - mid, 1)
    delta = recent_mean - older_mean
    if delta > 0.01:
        return "improving"
    elif delta < -0.01:
        return "deteriorating"
    else:
        return "stable"


# ---------------------------------------------------------------------------
# Main computation function
# ---------------------------------------------------------------------------

def compute_financial_metrics(raw_financials: dict[str, Any]) -> dict:
    """
    Compute FinancialMetrics from raw yfinance data.

    Input:  raw_financials dict from src/tools/market_data.fetch_raw_financials()
            Keys: "info", "income_stmt", "balance_sheet", "cash_flow"

    Output: dict matching FinancialMetrics TypedDict

    All division-by-zero and None cases are handled gracefully.
    Data quality issues are flagged in data_quality_flags rather than
    raising exceptions — the pipeline continues with partial data.
    """
    info = raw_financials.get("info", {})
    income = raw_financials.get("income_stmt", [])
    balance = raw_financials.get("balance_sheet", [])
    cashflow = raw_financials.get("cash_flow", [])

    flags: list[str] = []

    # ------------------------------------------------------------------
    # Valuation ratios
    # Prefer yfinance .info pre-computed values; fall back to manual calc
    # ------------------------------------------------------------------
    pe_ratio = info.get("trailingPE") or info.get("forwardPE")
    pb_ratio = info.get("priceToBook")
    ev_ebitda = info.get("enterpriseToEbitda")
    ps_ratio = (
        info.get("priceToSalesTrailing12Months")
        or info.get("priceToSalesTrailingTwelveMonths")
    )

    if ev_ebitda is None:
        flags.append("missing_ev_ebitda")

    # ------------------------------------------------------------------
    # Profitability ratios
    # ------------------------------------------------------------------
    gross_margin = info.get("grossMargins")
    operating_margin = info.get("operatingMargins")
    net_margin = info.get("profitMargins")
    roe = info.get("returnOnEquity")
    roa = info.get("returnOnAssets")

    # ROIC: not directly in yfinance .info, compute manually
    roic = None
    if income and balance:
        # NOPAT = Operating Income * (1 - tax rate)
        op_income_series = _extract_series(income, "Operating Income")
        tax_rate = info.get("effectiveTaxRate") or 0.21  # US default
        invested_cap_series = _first_series(
            balance, "Stockholders Equity", "Total Stockholder Equity"
        )
        debt_series = _extract_series(balance, "Long Term Debt")

        if op_income_series and invested_cap_series:
            op = op_income_series[0]
            equity = invested_cap_series[0]
            debt = (debt_series[0] if debt_series else None) or 0
            if op and equity:
                nopat = op * (1 - tax_rate)
                invested_capital = equity + debt
                roic = _pct(_safe_div(nopat, invested_capital))

    # ------------------------------------------------------------------
    # Growth rates (CAGR)
    # ------------------------------------------------------------------
    revenue_cagr_3y = None
    earnings_cagr_3y = None
    gross_margin_trend_val = "insufficient_data"

    if income and len(income) >= 2:
        rev_series = _extract_series(income, "Total Revenue")
        eps_series = _extract_series(income, "Net Income")
        gm_series = []

        cogs_series = _extract_series(income, "Cost Of Revenue")
        for rev, cogs in zip(rev_series, cogs_series):
            if rev and cogs is not None:
                gm_series.append((rev - cogs) / rev)
            else:
                gm_series.append(None)

        years_available = len([r for r in rev_series if r is not None])
        if years_available >= 2:
            # oldest to newest. Span at most 3 years ending at the newest
            # period (yfinance may return 4-5 annual periods).
            rev_valid = [r for r in reversed(rev_series) if r is not None]
            if len(rev_valid) >= 2:
                years = min(3, len(rev_valid) - 1)
                revenue_cagr_3y = _cagr(rev_valid[-(years + 1)], rev_valid[-1], years)

            eps_valid = [e for e in reversed(eps_series) if e is not None]
            if len(eps_valid) >= 2:
                years = min(3, len(eps_valid) - 1)
                start = eps_valid[-(years + 1)]
                if start > 0:
                    earnings_cagr_3y = _cagr(start, eps_valid[-1], years)

            gross_margin_trend_val = _margin_trend(gm_series)
        else:
            flags.append("only_1y_income_history")
    else:
        flags.append("missing_income_statement")

    # ------------------------------------------------------------------
    # Solvency
    # ------------------------------------------------------------------
    debt_to_equity = info.get("debtToEquity")
    if debt_to_equity is not None:
        debt_to_equity = round(debt_to_equity / 100, 4)  # yfinance returns as percentage

    current_ratio = info.get("currentRatio")
    interest_coverage = None

    if income:
        op_income_series = _extract_series(income, "Operating Income")
        interest_series = _extract_series(income, "Interest Expense")
        if op_income_series and interest_series:
            op = op_income_series[0]
            interest = interest_series[0]
            # Sign convention varies across yfinance versions (now positive)
            if op is not None and interest:
                interest_coverage = _safe_div(op, abs(interest))

    # ------------------------------------------------------------------
    # Cash flow quality
    # ------------------------------------------------------------------
    fcf_yield = None
    capex_to_revenue = None

    if cashflow and income:
        fcf_series = _extract_series(cashflow, "Free Cash Flow")
        capex_series = _extract_series(cashflow, "Capital Expenditure")
        rev_series = _extract_series(income, "Total Revenue")
        market_cap = info.get("marketCap")

        if fcf_series and fcf_series[0] and market_cap:
            fcf_yield = _pct(_safe_div(fcf_series[0], market_cap))

        if capex_series and capex_series[0] and rev_series and rev_series[0]:
            capex_to_revenue = _pct(_safe_div(abs(capex_series[0]), rev_series[0]))

    # ------------------------------------------------------------------
    # Final data quality check
    # ------------------------------------------------------------------
    if pe_ratio is None and pb_ratio is None:
        flags.append("no_valuation_ratios")
    if gross_margin is None and net_margin is None:
        flags.append("no_margin_data")
    if fcf_yield is None:
        flags.append("no_fcf_data")

    return {
        # Valuation
        "pe_ratio": _pct(pe_ratio),
        "pb_ratio": _pct(pb_ratio),
        "ev_ebitda": _pct(ev_ebitda),
        "ps_ratio": _pct(ps_ratio),
        # Profitability
        "gross_margin": _pct(gross_margin),
        "operating_margin": _pct(operating_margin),
        "net_margin": _pct(net_margin),
        "roe": _pct(roe),
        "roa": _pct(roa),
        "roic": roic,
        # Growth
        "revenue_cagr_3y": revenue_cagr_3y,
        "earnings_cagr_3y": earnings_cagr_3y,
        "gross_margin_trend": gross_margin_trend_val,
        # Solvency
        "debt_to_equity": debt_to_equity,
        "current_ratio": _pct(current_ratio),
        "interest_coverage": _pct(interest_coverage),
        # Cash flow
        "fcf_yield": fcf_yield,
        "capex_to_revenue": capex_to_revenue,
        # Quality
        "data_quality_flags": flags,
    }
