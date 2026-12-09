"""Load and cache public SEC 10-K filings as section-addressable documents."""
from __future__ import annotations

import hashlib
import json
import re
import time
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import requests
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from graphRAG.config import DATA_DIR, env, settings_yaml

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)


@dataclass(frozen=True)
class SourceDocument:
    doc_id: str
    ticker: str
    company_name: str
    form: str
    accession_number: str
    filing_date: date
    fiscal_year: int
    source_url: str
    raw_path: Path
    document_hash: str
    text: str


class _SecClient:
    def __init__(self) -> None:
        self.config = settings_yaml().get("sec", {})
        identity = env().sec_user_agent.strip()
        if not identity or "your name" in identity.lower() or "@" not in identity:
            raise RuntimeError(
                "Set SEC_USER_AGENT in .env to 'AppName/1.0 (your_email@domain.com)' before downloading filings"
            )

        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": identity,
                "Accept-Encoding": "gzip, deflate",
                "Accept": "application/json, text/html, */*",
            }
        )
        rate = max(float(self.config.get("requests_per_second", 5)), 0.1)
        self.interval = 1.0 / min(rate, 8.0)
        self.last_request = 0.0
        self.retries = max(int(self.config.get("retry_attempts", 3)), 1)
        self.backoff = float(self.config.get("retry_backoff_seconds", 2))
        self.timeout = int(self.config.get("request_timeout_seconds", 30))

    def get(self, url: str) -> requests.Response:
        for attempt in range(self.retries):
            wait = self.interval - (time.monotonic() - self.last_request)
            if wait > 0:
                time.sleep(wait)
            self.last_request = time.monotonic()
            try:
                response = self.session.get(url, timeout=self.timeout)
                if response.status_code == 429 or response.status_code >= 500:
                    if attempt + 1 < self.retries:
                        retry_after = response.headers.get("Retry-After")
                        delay = (
                            float(retry_after)
                            if retry_after and retry_after.isdigit()
                            else self.backoff * (2**attempt)
                        )
                        time.sleep(delay)
                        continue
                response.raise_for_status()
                return response
            except requests.RequestException:
                if attempt + 1 >= self.retries:
                    raise
                time.sleep(self.backoff * (2**attempt))
        raise RuntimeError(f"SEC request failed after {self.retries} attempts: {url}")


def _filing_text(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "ix:header", "ix:hidden"]):
        tag.decompose()
    lines = [
        re.sub(r"\s+", " ", line).strip() for line in soup.get_text("\n").splitlines()
    ]
    return "\n".join(line for line in lines if line)


def _parse_iso_date(raw_value: str | None, fallback: date | None = None) -> date:
    if raw_value and len(raw_value.strip()) >= 10:
        return date.fromisoformat(raw_value.strip()[:10])
    if fallback is not None:
        return fallback
    raise ValueError(f"Invalid or missing ISO date: {raw_value!r}")


def load_sec_10k_documents(
    tickers: list[str] | None = None,
    filings_per_company: int | None = None,
) -> Iterator[SourceDocument]:
    """Yield recent 10-Ks for configured companies; downloaded filing HTML is cached locally."""
    sec = _SecClient()
    settings = settings_yaml()
    universe = settings.get("universe", [])
    if tickers:
        wanted = {ticker.upper() for ticker in tickers}
        companies = [row for row in universe if row["ticker"].upper() in wanted]
        missing = wanted - {row["ticker"].upper() for row in companies}
        if missing:
            raise ValueError(
                f"Tickers are not in config/settings.yaml universe: {sorted(missing)}"
            )
    else:
        companies = universe

    default_limit = int(settings.get("sec", {}).get("filings_per_company", 1))
    limit = filings_per_company if filings_per_company is not None else default_limit
    raw_root = DATA_DIR / "raw" / "sec"
    raw_root.mkdir(parents=True, exist_ok=True)

    ticker_file = raw_root / "company_tickers.json"
    if ticker_file.exists():
        ticker_rows = json.loads(ticker_file.read_text(encoding="utf-8"))
    else:
        response = sec.get("https://www.sec.gov/files/company_tickers.json")
        ticker_file.write_bytes(response.content)
        ticker_rows = response.json()
    cik_by_ticker = {
        row["ticker"].upper(): str(row["cik_str"]).zfill(10)
        for row in ticker_rows.values()
    }

    forms = set(settings.get("sec", {}).get("forms", ["10-K"]))
    for company in companies:
        ticker = company["ticker"].upper()
        if ticker not in cik_by_ticker:
            raise ValueError(f"SEC ticker mapping did not include {ticker}")
        cik = cik_by_ticker[ticker]
        submissions = sec.get(f"https://data.sec.gov/submissions/CIK{cik}.json").json()
        recent = submissions.get("filings", {}).get("recent", {})
        rows = zip(
            recent.get("form", []),
            recent.get("filingDate", []),
            recent.get("reportDate", []),
            recent.get("accessionNumber", []),
            recent.get("primaryDocument", []),
        )
        selected = [row for row in rows if row[0] in forms][:limit]

        for form, filing_date, report_date, accession, primary_doc in selected:
            accession_path = accession.replace("-", "")
            url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession_path}/{primary_doc}"
            safe_accession = re.sub(r"[^A-Za-z0-9_-]", "_", accession)
            cache_path = raw_root / ticker / f"{safe_accession}.html"
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            if cache_path.exists() and sec.config.get("download_cache_enabled", True):
                raw = cache_path.read_bytes()
            else:
                response = sec.get(url)
                raw = response.content
                cache_path.write_bytes(raw)

            content_hash = hashlib.sha256(raw).hexdigest()
            text = _filing_text(raw.decode("utf-8", errors="replace"))
            parsed_filing_date = _parse_iso_date(filing_date)
            parsed_report_date = _parse_iso_date(
                report_date, fallback=parsed_filing_date
            )
            yield SourceDocument(
                doc_id=f"sec:{ticker}:{accession}",
                ticker=ticker,
                company_name=company["name"],
                form=form,
                accession_number=accession,
                filing_date=parsed_filing_date,
                fiscal_year=parsed_report_date.year,
                source_url=url,
                raw_path=cache_path,
                document_hash=content_hash,
                text=text,
            )


def load_local_text(
    path: str | Path, *, ticker: str, fiscal_year: int
) -> SourceDocument:
    """Load a local UTF-8 text/HTML file for development or a hand-curated sample."""
    source = Path(path)
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if source.suffix.lower() in {".html", ".htm"}:
        text = _filing_text(raw.decode("utf-8", errors="replace"))
    else:
        text = raw.decode("utf-8", errors="replace")
    return SourceDocument(
        doc_id=f"local:{ticker.upper()}:{source.stem}:{digest[:12]}",
        ticker=ticker.upper(),
        company_name=ticker.upper(),
        form="LOCAL",
        accession_number=source.stem,
        filing_date=date(fiscal_year, 1, 1),
        fiscal_year=fiscal_year,
        source_url=source.resolve().as_uri(),
        raw_path=source,
        document_hash=digest,
        text=text,
    )
