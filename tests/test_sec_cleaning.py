"""
SEC filing HTML -> text must keep every number intact. No network calls.
"""

from src.rag.sec_fetcher import _clean_html


def test_decimals_in_table_cells_survive():
    html = (
        "<table><tr><td>Products</td><td>39.3</td><td>%</td><td>36.8</td><td>%</td>"
        "<td>37.2</td><td>%</td></tr></table>"
    )
    text = _clean_html(html)
    assert "39.3" in text and "36.8" in text and "37.2" in text
    assert "39. 2" not in text


def test_short_prose_with_decimals_survives():
    assert "$85.8 billion" in _clean_html("<p>repurchased 297 million shares for $85.8 billion.</p>")


def test_entities_decoded():
    assert _clean_html("<p>the Company&#8217;s products &amp; services</p>") == "the Company’s products & services"


def test_hidden_xbrl_header_removed():
    html = (
        "<div style='display:none'><ix:header><ix:hidden>aapl-20260926 false 2026 FY"
        "</ix:hidden></ix:header></div><p>Total net sales</p>"
    )
    assert _clean_html(html) == "Total net sales"
