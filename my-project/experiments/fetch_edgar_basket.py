#!/usr/bin/env python3
"""Fetch and trim a basket of 10-K filings from EDGAR.

Downloads each company's most recent 10-K(s), strips HTML, extracts only the
sections that matter for the graph (Items 1, 1A, 3, 7), and writes
TICKER_10k_YYYY.txt files whose names feed the --edgar-scope regexes
(company scope group = ticker, claim label = 'TICKER FYYYYY').

Section extraction uses a longest-slice heuristic: every "Item N" occurrence
(TOC rows, cross-references, real headings) is a candidate start, the section
runs to the next item occurrence, and the longest candidate wins — the real
heading is the one followed by the actual section body.

Usage:
    python3 fetch_edgar_basket.py                 # Stage A: latest FY, all 12
    python3 fetch_edgar_basket.py --years 2       # Stage B: two most recent
    python3 fetch_edgar_basket.py --tickers SWKS  # subset
"""

import argparse
import html as html_lib
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

# SEC asks automated clients to identify themselves with a contact address:
#   export SEC_USER_AGENT="Your Name you@example.com"
USER_AGENT = os.environ.get("SEC_USER_AGENT", "").strip()
BASKET = [
    "AAPL", "SWKS", "QRVO", "CRUS", "QCOM", "AVGO",
    "ADI", "TXN", "NXPI", "MCHP", "ON", "SYNA",
    # Expansion to ~1M-token corpus (hand-picked semis).
    # INTC/DIOD dropped: their 10-K markup defeats the longest-slice
    # heading heuristic (body headings not at line starts / mis-placed).
    "MU", "AMD", "NVDA", "MRVL", "MPWR",
    "LSCC", "POWI", "SLAB", "ALGM",
]
TARGET_ITEMS = ["1", "1A", "3", "7"]
# Canonical 10-K item order, used to find where a target section ends.
ITEM_ORDER = [
    "1", "1A", "1B", "1C", "2", "3", "4", "4A", "5", "6", "7", "7A",
    "8", "9", "9A", "9B", "9C", "10", "11", "12", "13", "14", "15", "16",
]
MIN_SECTION_CHARS = {"1": 4000, "1A": 4000, "3": 200, "7": 4000}
# A target item's heading must be followed by its canonical 10-K title —
# this rejects lookalike headings elsewhere in the filing (e.g. an F-pages
# "Item 1. Financial Statements" beating the real "Item 1. Business").
TITLE_WORDS = {
    "1": "business",
    "1A": "risk factors",
    "3": "legal proceedings",
    "7": "management",
}
ITEM_RE = re.compile(r"\bITEM\s+(\d{1,2}[ABC]?)\b\s*[.:–—-]?", re.IGNORECASE)
REQUEST_DELAY_S = 0.3

EXPERIMENTS_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = EXPERIMENTS_DIR / "edgar_basket" / "input"
HTML_CACHE = EXPERIMENTS_DIR / "edgar_basket" / "edgar_html_cache"


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req) as resp:
        data = resp.read()
    time.sleep(REQUEST_DELAY_S)
    return data


def fetch_cached(url: str, cache_name: str) -> str:
    HTML_CACHE.mkdir(parents=True, exist_ok=True)
    cache_file = HTML_CACHE / cache_name
    if cache_file.exists():
        return cache_file.read_text(encoding="utf-8", errors="ignore")
    text = fetch(url).decode("utf-8", errors="ignore")
    cache_file.write_text(text, encoding="utf-8")
    return text


def load_ciks(tickers: list[str]) -> dict[str, tuple[int, str]]:
    """Return ticker -> (CIK, canonical filer entity name)."""
    data = json.loads(fetch("https://www.sec.gov/files/company_tickers.json"))
    by_ticker = {
        v["ticker"]: (v["cik_str"], _canonical_name(v["title"])) for v in data.values()
    }
    missing = [t for t in tickers if t not in by_ticker]
    if missing:
        sys.exit(f"error: tickers not found on EDGAR: {missing}")
    return {t: by_ticker[t] for t in tickers}


def _canonical_name(edgar_title: str) -> str:
    """EDGAR company title -> canonical entity name matching the prompt's
    no-legal-suffix convention (APPLE INC -> APPLE)."""
    name = edgar_title.upper()
    name = re.sub(r"/[A-Z]{2}/?$", "", name).strip()  # state suffix: /DE
    name = re.sub(
        r"[,.]?\s*(INC|INCORPORATED|CORP|CORPORATION|CO|COMPANY|LTD|LIMITED|PLC|N\.?V)[.]?$",
        "",
        name,
    ).strip().rstrip(",.")
    return re.sub(r"\s+", " ", name)


def recent_10ks(cik: int, years: int) -> list[dict]:
    """Return up to `years` most recent 10-K filings, newest first."""
    subs = json.loads(fetch(f"https://data.sec.gov/submissions/CIK{cik:010d}.json"))
    r = subs["filings"]["recent"]
    out = []
    # no strict= : this script runs under the system python3 (may be 3.9)
    for form, acc, doc, report_date in zip(  # noqa: B905
        r["form"],
        r["accessionNumber"],
        r["primaryDocument"],
        r["reportDate"],
    ):
        if form != "10-K":
            continue
        out.append({
            "accession": acc.replace("-", ""),
            "document": doc,
            "fiscal_year": report_date[:4],
        })
        if len(out) == years:
            break
    return out


def strip_html(raw: str) -> str:
    # Drop non-content containers, then tags; keep block boundaries as newlines.
    text = re.sub(r"(?is)<(script|style|head)[^>]*>.*?</\1>", " ", raw)
    text = re.sub(r"(?i)<(/?)(p|div|tr|table|br|h\d|li)[^>]*>", "\n", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html_lib.unescape(text)
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def extract_sections(text: str, ticker: str) -> tuple[str, list[str]]:
    """Return (trimmed document, warnings) with only the target items."""
    # Real headings (and TOC rows) start at a line break; inline occurrences
    # are cross-references ('...see "Item 1A. Risk Factors" in this Annual
    # Report...') and must not start or terminate a section. TOC rows survive
    # this filter but produce tiny slices, which longest-slice discards.
    occurrences = [
        (m.start(), m.end(), m.group(1).upper())
        for m in ITEM_RE.finditer(text)
        if m.start() == 0 or text[m.start() - 1] == "\n"
    ]

    def has_title(end: int, item: str) -> bool:
        following = text[end : end + 80].lstrip(" .:–—-\n").lower()
        return following.startswith(TITLE_WORDS[item])
    warnings: list[str] = []
    pieces: list[str] = []
    for item in TARGET_ITEMS:
        later_items = ITEM_ORDER[ITEM_ORDER.index(item) + 1 :]
        best: tuple[int, int] | None = None  # (start, end)
        for i, (pos, match_end, key) in enumerate(occurrences):
            if key != item or not has_title(match_end, item):
                continue
            # Section ends at the next occurrence of a LATER canonical item;
            # a repeat of the same item or an earlier one (a cross-reference
            # back, or a TOC row) does not terminate the body.
            end = len(text)
            for pos2, _, key2 in occurrences[i + 1 :]:
                if key2 in later_items:
                    end = pos2
                    break
            if best is None or (end - pos) > (best[1] - best[0]):
                best = (pos, end)
        if best is None:
            warnings.append(f"{ticker}: Item {item} not found")
            continue
        section = text[best[0] : best[1]].strip()
        if len(section) < MIN_SECTION_CHARS[item]:
            # Item 3 is often just an incorporation-by-reference pointer;
            # that's informational. A short 1/1A/7 means extraction failed.
            level = "note" if item == "3" else "WARN"
            warnings.append(
                f"[{level}] {ticker}: Item {item} short ({len(section)} chars)"
            )
        pieces.append(section)
    return "\n\n\n".join(pieces), warnings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", type=int, default=1,
                        help="how many most-recent 10-Ks per company (default 1)")
    parser.add_argument("--tickers", nargs="+", default=BASKET,
                        help=f"tickers to fetch (default: {' '.join(BASKET)})")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help=f"output dir (default {DEFAULT_OUT})")
    parser.add_argument("--dry-run", action="store_true",
                        help="extract and report, but write nothing")
    args = parser.parse_args()
    if not USER_AGENT:
        sys.exit(
            "Set SEC_USER_AGENT to a name and contact address before fetching "
            "from EDGAR, e.g. export SEC_USER_AGENT='Your Name you@example.com'"
        )

    ciks = load_ciks([t.upper() for t in args.tickers])
    if not args.dry_run:
        args.out.mkdir(parents=True, exist_ok=True)

    total_tokens = 0
    all_warnings: list[str] = []
    filer_names: dict[str, str] = {}
    print(f"{'file':<22} {'raw chars':>10} {'trimmed':>10} {'~tokens':>8}")
    for ticker, (cik, canonical) in ciks.items():
        for filing in recent_10ks(cik, args.years):
            url = (
                f"https://www.sec.gov/Archives/edgar/data/{cik}/"
                f"{filing['accession']}/{filing['document']}"
            )
            raw = fetch_cached(url, f"{ticker}_{filing['fiscal_year']}.htm")
            text = strip_html(raw)
            trimmed, warnings = extract_sections(text, ticker)
            all_warnings.extend(warnings)
            name = f"{ticker}_10k_{filing['fiscal_year']}.txt"
            filer_names[name] = canonical
            tokens = len(trimmed) // 4  # rough estimate
            total_tokens += tokens
            print(f"{name:<22} {len(text):>10,} {len(trimmed):>10,} {tokens:>8,}")
            if not args.dry_run:
                (args.out / name).write_text(trimmed, encoding="utf-8")

    if not args.dry_run:
        alias_path = args.out.parent / "filer_names.json"
        alias_path.write_text(
            json.dumps(filer_names, indent=2, sort_keys=True), encoding="utf-8"
        )
        print(f"\nfiler alias map -> {alias_path}")

    print(f"\ntotal ~{total_tokens:,} tokens across the basket")
    if all_warnings:
        print("\nWARNINGS:")
        for w in all_warnings:
            print(f"  - {w}")
    if any(w.startswith("[WARN]") or "not found" in w for w in all_warnings):
        sys.exit(1)


if __name__ == "__main__":
    main()
