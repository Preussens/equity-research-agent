"""
tests/test_analytics.py

Unit tests for src/analytics/compute.py.

These tests prove you understand the separation-of-concerns design:
  - The analytics node is fully testable without any LLM calls
  - All numerical outputs can be asserted exactly
  - Data quality flags are checked explicitly

Run with:
    pytest tests/test_analytics.py -v
"""

import pytest
from src.analytics.compute import compute_financial_metrics, _cagr, _safe_div


# ---------------------------------------------------------------------------
# Helper: minimal mock raw_financials
# ---------------------------------------------------------------------------

def make_mock_raw_financials(
    pe_ratio=20.0,
    revenue_2020=8_000_000_000,
    revenue_2021=9_000_000_000,
    revenue_2022=10_000_000_000,
    revenue_2023=11_000_000_000,
    net_income_2023=2_000_000_000,
    total_equity=15_000_000_000,
    total_debt=3_000_000_000,
    market_cap=50_000_000_000,
    operating_margin=0.22,
    gross_margin=0.45,
    net_margin=0.18,
    roe=0.15,
    roa=0.08,
    current_ratio=2.1,
    debt_to_equity=2000,  # yfinance returns as percentage (20.0 → 2000)
    free_cash_flow=1_800_000_000,
    capex=-500_000_000,
):
    """
    Build a mock raw_financials dict that mimics yfinance output structure.
    Default values represent a healthy mid-cap tech company.
    """
    info = {
        "trailingPE": pe_ratio,
        "priceToBook": 3.5,
        "enterpriseToEbitda": 14.0,
        "priceToSalesTrailingTwelveMonths": 5.2,
        "grossMargins": gross_margin,
        "operatingMargins": operating_margin,
        "profitMargins": net_margin,
        "returnOnEquity": roe,
        "returnOnAssets": roa,
        "currentRatio": current_ratio,
        "debtToEquity": debt_to_equity,
        "marketCap": market_cap,
        "effectiveTaxRate": 0.21,
        "currency": "USD",
    }

    # income_stmt rows: newest first (yfinance convention after our transpose)
    income_stmt = [
        {
            "index": "2023-12-31",
            "Total Revenue": revenue_2023,
            "Net Income": net_income_2023,
            "Operating Income": revenue_2023 * operating_margin,
            "Cost Of Revenue": revenue_2023 * (1 - gross_margin),
            "Interest Expense": -100_000_000,
        },
        {
            "index": "2022-12-31",
            "Total Revenue": revenue_2022,
            "Net Income": revenue_2022 * 0.17,
            "Operating Income": revenue_2022 * 0.21,
            "Cost Of Revenue": revenue_2022 * (1 - gross_margin),
        },
        {
            "index": "2021-12-31",
            "Total Revenue": revenue_2021,
            "Net Income": revenue_2021 * 0.16,
            "Operating Income": revenue_2021 * 0.20,
            "Cost Of Revenue": revenue_2021 * (1 - (gross_margin - 0.02)),
        },
        {
            "index": "2020-12-31",
            "Total Revenue": revenue_2020,
            "Net Income": revenue_2020 * 0.14,
            "Operating Income": revenue_2020 * 0.18,
            "Cost Of Revenue": revenue_2020 * (1 - (gross_margin - 0.04)),
        },
    ]

    balance_sheet = [
        {
            "index": "2023-12-31",
            "Total Stockholder Equity": total_equity,
            "Long Term Debt": total_debt,
        },
    ]

    cash_flow = [
        {
            "index": "2023-12-31",
            "Free Cash Flow": free_cash_flow,
            "Capital Expenditure": capex,
        },
    ]

    return {
        "info": info,
        "income_stmt": income_stmt,
        "balance_sheet": balance_sheet,
        "cash_flow": cash_flow,
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestBasicMetrics:
    """Test that commonly available metrics are computed correctly."""

    def test_valuation_ratios_from_info(self):
        raw = make_mock_raw_financials(pe_ratio=20.0)
        metrics = compute_financial_metrics(raw)
        assert metrics["pe_ratio"] == pytest.approx(20.0, rel=0.01)
        assert metrics["pb_ratio"] == pytest.approx(3.5, rel=0.01)
        assert metrics["ev_ebitda"] == pytest.approx(14.0, rel=0.01)

    def test_profitability_ratios(self):
        raw = make_mock_raw_financials(gross_margin=0.45, net_margin=0.18, roe=0.15)
        metrics = compute_financial_metrics(raw)
        assert metrics["gross_margin"] == pytest.approx(0.45, rel=0.01)
        assert metrics["net_margin"] == pytest.approx(0.18, rel=0.01)
        assert metrics["roe"] == pytest.approx(0.15, rel=0.01)

    def test_solvency_debt_to_equity_normalised(self):
        # yfinance returns debt_to_equity as percentage (2000 = 20.0x)
        raw = make_mock_raw_financials(debt_to_equity=2000)
        metrics = compute_financial_metrics(raw)
        # Should be normalised to ratio: 2000 / 100 = 20.0
        assert metrics["debt_to_equity"] == pytest.approx(20.0, rel=0.01)

    def test_fcf_yield(self):
        raw = make_mock_raw_financials(
            free_cash_flow=2_000_000_000,
            market_cap=20_000_000_000
        )
        metrics = compute_financial_metrics(raw)
        # FCF yield = 2B / 20B = 0.10 = 10%
        assert metrics["fcf_yield"] == pytest.approx(0.10, rel=0.01)


class TestCAGRComputation:
    """Test compound annual growth rate calculations."""

    def test_revenue_cagr_positive_growth(self):
        # Revenue: 8B (2020), 9B (2021), 10B (2022), 11B (2023) — 3Y from 2020 to 2023
        raw = make_mock_raw_financials(
            revenue_2020=8_000_000_000,
            revenue_2023=11_000_000_000,
        )
        metrics = compute_financial_metrics(raw)
        # CAGR over 3 years: (11/8)^(1/3) - 1 ≈ 11.2%
        assert metrics["revenue_cagr_3y"] is not None
        assert metrics["revenue_cagr_3y"] == pytest.approx(0.1117, rel=0.05)

    def test_cagr_helper_known_values(self):
        # 100 → 200 over 10 years = 7.18% CAGR
        result = _cagr(100, 200, 10)
        assert result == pytest.approx(0.0718, rel=0.01)

    def test_cagr_negative_start_returns_none(self):
        # Can't compute CAGR with negative start value
        assert _cagr(-100, 200, 3) is None

    def test_cagr_zero_years_returns_none(self):
        assert _cagr(100, 200, 0) is None


class TestMarginTrend:
    """Test gross margin trend classification."""

    def test_improving_margins(self):
        # Older = 40%, newer = 43% → improving
        raw = make_mock_raw_financials(
            revenue_2020=8_000_000_000,
            revenue_2021=9_000_000_000,
            revenue_2022=10_000_000_000,
            revenue_2023=11_000_000_000,
        )
        # Override income_stmt to make margins improve clearly
        raw["income_stmt"] = [
            {"Total Revenue": 110, "Cost Of Revenue": 63, "index": "2023"},  # margin 42.7%
            {"Total Revenue": 100, "Cost Of Revenue": 59, "index": "2022"},  # margin 41.0%
            {"Total Revenue": 90, "Cost Of Revenue": 55, "index": "2021"},   # margin 38.9%
            {"Total Revenue": 80, "Cost Of Revenue": 50, "index": "2020"},   # margin 37.5%
        ]
        metrics = compute_financial_metrics(raw)
        assert metrics["gross_margin_trend"] == "improving"


class TestDataQualityFlags:
    """Test that missing data is flagged, not silently ignored."""

    def test_missing_income_statement_flagged(self):
        raw = make_mock_raw_financials()
        raw["income_stmt"] = []  # Simulate missing data
        metrics = compute_financial_metrics(raw)
        assert "missing_income_statement" in metrics["data_quality_flags"]

    def test_missing_ebitda_flagged(self):
        raw = make_mock_raw_financials()
        raw["info"]["enterpriseToEbitda"] = None
        metrics = compute_financial_metrics(raw)
        assert "missing_ev_ebitda" in metrics["data_quality_flags"]

    def test_empty_raw_financials(self):
        """Pipeline should not crash on completely empty data."""
        metrics = compute_financial_metrics({"info": {}, "income_stmt": [], "balance_sheet": [], "cash_flow": []})
        assert metrics["data_quality_flags"]  # Should have at least some flags
        assert metrics["pe_ratio"] is None


class TestSafeDivision:
    """Test division helper used throughout compute.py."""

    def test_normal_division(self):
        assert _safe_div(10, 2) == pytest.approx(5.0)

    def test_division_by_zero_returns_none(self):
        assert _safe_div(10, 0) is None

    def test_none_numerator_returns_none(self):
        assert _safe_div(None, 5) is None

    def test_none_denominator_returns_none(self):
        assert _safe_div(5, None) is None
