"""
Tests for Sina Finance relevance filtering — no network calls (urlopen is mocked).
"""

import io
import json

from src.ingestion import multilingual


def _fake_sina(items):
    payload = json.dumps({"result": {"data": items}}).encode("utf-8")

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    return lambda req, timeout=10: _Resp(payload)


def test_unrelated_news_is_not_used_as_filler(monkeypatch):
    monkeypatch.setattr(
        multilingual.urllib.request, "urlopen",
        _fake_sina([{"title": "房地产板块大涨", "intro": "", "ctime": "1764547200"}]),
    )
    assert multilingual.fetch_mandarin_news("AAPL", "Apple Inc.", "2026-12-01") == []


def test_only_related_news_is_returned(monkeypatch):
    monkeypatch.setattr(
        multilingual.urllib.request, "urlopen",
        _fake_sina([
            {"title": "Apple 发布新款iPhone", "intro": "", "ctime": "1764547200"},
            {"title": "房地产板块大涨", "intro": "", "ctime": "1764547200"},
            {"title": "美股收盘", "intro": "AAPL 上涨2%", "ctime": "1764547200"},
        ]),
    )
    result = multilingual.fetch_mandarin_news("AAPL", "Apple Inc.", "2026-12-01")
    assert [r["title"] for r in result] == ["Apple 发布新款iPhone", "美股收盘"]
