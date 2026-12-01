# src/rag/sec_fetcher.py

"""
Downloads SEC filings (10-K, 10-Q) from the SEC EDGAR full-text API.

Why EDGAR directly (not a paid service):
  - Free, no API key required
  - Covers all US-listed companies
  - 10-K = annual report (most important for fundamental analysis)
  - 10-Q = quarterly report (more recent, less comprehensive)

What this file does NOT do:
  - Parse tables or financial statements (yfinance handles numbers)
  - Store anything (that's retriever.py)
  - This is pure fetch + clean text extraction
"""

from __future__ import annotations

import html as html_lib
import re
import time
from typing import Optional
import urllib.request
import json


# SEC requires a user-agent header identifying your app
SEC_HEADERS = {
    "User-Agent": "equity-research-agent contact@example.com",
    "Accept-Encoding": "gzip, deflate",
    "Host": "data.sec.gov",
}

# Bump when _clean_html changes, so indexes built with older cleaning are rebuilt
CLEANER_VERSION = 2

EDGAR_SEARCH_URL = "https://efts.sec.gov/LATEST/search-index?q={query}&dateRange=custom&startdt={start}&enddt={end}&forms={form}"
EDGAR_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
EDGAR_FILING_URL = "https://www.sec.gov/Archives/edgar/full-index/"


def get_cik(ticker: str) -> Optional[str]:
    """
    Look up the SEC CIK number for a ticker symbol.
    Uses SEC's official company_tickers.json — most reliable method.
    Returns zero-padded 10-digit string or None if not found.
    """
    try:
        url = "https://www.sec.gov/files/company_tickers.json"
        req = urllib.request.Request(url, headers={
            "User-Agent": "equity-research-agent contact@example.com"
        })
        with urllib.request.urlopen(req, timeout=10) as resp:
            tickers_data = json.loads(resp.read().decode())

        for entry in tickers_data.values():
            if entry.get("ticker", "").upper() == ticker.upper():
                cik = str(entry["cik_str"]).zfill(10)
                return cik

    except Exception as e:
        print(f"[sec_fetcher] CIK lookup failed: {e}")

    return None


def get_recent_filings(
    cik: str,
    form_type: str = "10-K",
    count: int = 1,
    as_of: Optional[str] = None,
) -> list[dict]:
    """
    Get metadata for the most recent filings of a given type.
    Returns list of dicts with accession_number, filing_date, document_url.

    as_of (YYYY-MM-DD): only consider filings made on or before this date,
    so a backdated analysis never sees a filing from its future.
    """
    try:
        url = EDGAR_SUBMISSIONS_URL.format(cik=cik)
        req = urllib.request.Request(url, headers={
            "User-Agent": "equity-research-agent contact@example.com"
        })
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())

        filings = data.get("filings", {}).get("recent", {})
        forms = filings.get("form", [])
        dates = filings.get("filingDate", [])
        accessions = filings.get("accessionNumber", [])

        results = []
        for i, form in enumerate(forms):
            if as_of and dates[i] > as_of:  # ISO dates compare correctly as strings
                continue
            if form == form_type and len(results) < count:
                acc = accessions[i].replace("-", "")
                results.append({
                    "form_type": form,
                    "filing_date": dates[i],
                    "accession_number": accessions[i],
                    "index_url": (
                        f"https://www.sec.gov/Archives/edgar/full-index/"
                        f"{acc[:4]}/{acc[4:6]}/{acc[6:8]}/{accessions[i]}-index.htm"
                    ),
                    "cik": cik,
                })
        return results

    except Exception as e:
        print(f"[sec_fetcher] Failed to get filings for CIK {cik}: {e}")
        return []


def fetch_filing_text(cik: str, accession_number: str) -> Optional[str]:
    """
    Downloads the primary document of a filing and extracts plain text.
    Strategy:
      1. Fetch the filing index HTML page
      2. Find the main 10-K .htm document (strip /ix?doc= XBRL wrapper)
      3. Download and clean the HTML
    """
    html = fetch_filing_html(cik, accession_number)
    return _clean_html(html) if html else None


def fetch_filing_html(cik: str, accession_number: str) -> Optional[str]:
    """Download the primary document of a filing as raw HTML (steps 1-2 above)."""
    try:
        acc_clean = accession_number.replace("-", "")
        cik_int = int(cik)

        # Step 1 — fetch the index page
        index_url = (
            f"https://www.sec.gov/Archives/edgar/data/"
            f"{cik_int}/{acc_clean}/{accession_number}-index.htm"
        )

        req = urllib.request.Request(index_url, headers={
            "User-Agent": "equity-research-agent contact@example.com"
        })
        with urllib.request.urlopen(req, timeout=15) as resp:
            index_html = resp.read().decode("utf-8", errors="ignore")

        # Step 2 — find the primary document
        # EDGAR wraps inline XBRL docs as /ix?doc=/Archives/...
        # We strip the wrapper to get the raw document path
        primary_doc = None

        # Look for inline XBRL wrapped main doc first
        ix_match = re.search(
            r'/ix\?doc=(/Archives/edgar/data/[^\'"]+\.htm)', index_html
        )
        if ix_match:
            primary_doc = ix_match.group(1)  # e.g. /Archives/edgar/data/320193/.../aapl-xxx.htm

        # Fallback: look for direct .htm links that aren't exhibits
        if not primary_doc:
            links = re.findall(
                r'href="(/Archives/edgar/data/[^\'"]+\.htm)"', index_html
            )
            # Filter out exhibit files
            non_exhibit = [
                l for l in links
                if "exhibit" not in l.lower() and "ex" not in l.lower().split("/")[-1][:4]
            ]
            if non_exhibit:
                primary_doc = non_exhibit[0]

        if not primary_doc:
            print(f"[sec_fetcher] Could not find primary document in index")
            return None

        # Step 3 — download the document
        doc_url = f"https://www.sec.gov{primary_doc}"
        print(f"[sec_fetcher] Downloading: {doc_url[-60:]}")

        time.sleep(0.2)  # Be polite to SEC servers

        req = urllib.request.Request(doc_url, headers={
            "User-Agent": "equity-research-agent contact@example.com"
        })
        with urllib.request.urlopen(req, timeout=60) as resp:
            html = resp.read().decode("utf-8", errors="ignore")

        return html

    except Exception as e:
        print(f"[sec_fetcher] Failed to fetch filing: {e}")
        return None


def _clean_html(raw_html: str) -> str:
    """
    Convert SEC filing HTML to plain text without losing content.

    Removes only non-content: script/style blocks and the hidden inline-XBRL
    header (machine-readable tags, not prose). Table cells are kept, so
    financial tables survive as "Total net sales $ 478,834 15 % ...".

    Deliberately does NOT split on "." or drop short fragments: that used to
    break decimals ("39.3%" -> "39") and splice numbers from different
    columns into wrong values.
    """
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw_html,
                  flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<ix:header>.*?</ix:header>", " ", text,
                  flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html_lib.unescape(text).replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip()


def get_latest_filing(
    ticker: str,
    form_type: str = "10-K",
    as_of: Optional[str] = None,
) -> Optional[dict]:
    """
    Metadata only (no document download) for the most recent filing of
    form_type made on or before as_of. Cheap enough to call on every run.
    Returns None if the ticker isn't SEC-registered or EDGAR is unreachable.
    """
    cik = get_cik(ticker)
    if not cik:
        return None
    filings = get_recent_filings(cik, form_type=form_type, count=1, as_of=as_of)
    return filings[0] if filings else None


def fetch_sec_text(ticker: str, form_type: str = "10-K") -> Optional[str]:
    """
    Main entry point. Fetches the most recent 10-K or 10-Q for a ticker.
    Returns cleaned plain text or None if fetch fails.

    Used by data_agent.py to populate raw_sec_text in state.
    """
    print(f"[sec_fetcher] Looking up CIK for {ticker}...")
    cik = get_cik(ticker)
    if not cik:
        print(f"[sec_fetcher] CIK not found for {ticker} — skipping SEC fetch")
        return None

    print(f"[sec_fetcher] CIK: {cik} — fetching recent {form_type}...")
    filings = get_recent_filings(cik, form_type=form_type, count=1)
    if not filings:
        print(f"[sec_fetcher] No {form_type} filings found for {ticker}")
        return None

    filing = filings[0]
    print(f"[sec_fetcher] Found {form_type} filed {filing['filing_date']} — downloading...")

    text = fetch_filing_text(cik, filing["accession_number"])
    if text:
        print(f"[sec_fetcher] Fetched {len(text):,} characters of filing text")
    else:
        print(f"[sec_fetcher] Failed to extract text from filing")

    return text