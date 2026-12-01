"""
The eval's matching rules must ignore layout differences but never hide lost content.
"""

from eval.filing_text import normalise


def test_layout_differences_are_ignored():
    assert normalise("Total net sales $ 478,834 15 %") == normalise("total net sales $478,834 15%")
    assert normalise("Greater China 82,378 28 % 64,377 (4) %") == normalise("greater china 82,378 28% 64,377 (4)%")
    assert normalise("the Company&#8217;s") == normalise("the company's")


def test_corrupted_numbers_still_differ():
    # The pipeline's cleaner turns "39.3% 36.8% 37.2%" into "39. 2 %"
    assert normalise("products 39.3%") not in normalise("Products 39. 2 %")
