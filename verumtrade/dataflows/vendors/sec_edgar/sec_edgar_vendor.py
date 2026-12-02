"""
SEC EDGAR real-time filing monitor.

Free, no API key. Only requirement: set User-Agent header to
identify yourself (SEC policy, not authentication).
Headers: {"User-Agent": "YourApp/1.0 (your-email@example.com)"}
Rate limit: 10 requests/second (generous).
"""

import json
import requests
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional

from verumtrade.research.sec_client import sec_user_agent


def _sec_headers() -> Dict[str, str]:
    return {"User-Agent": sec_user_agent(), "Accept": "application/json"}

# --- Filing types that generate tradeable catalysts ---
CATALYST_FORM_TYPES = {
    "8-K": "material_event",     # Earnings, M&A, guidance, exec changes
    "4": "insider_trade",         # Insider buys/sells (within 2 business days)
    "SC 13D": "activist_position", # >5% stake with activist intent
    "SC 13G": "passive_stake",    # >5% passive stake
    "S-3": "shelf_offering",      # Potential dilution signal
}

# --- 8-K item codes that map to specific catalyst types ---
ITEM_CATALYST_MAP = {
    "2.02": "earnings_release",         # Results of Operations
    "1.01": "material_agreement",       # Entry into Material Agreement (M&A, partnerships)
    "1.02": "contract_termination",     # Termination of Material Agreement
    "2.01": "acquisition_disposition",  # Completion of Acquisition or Disposition
    "2.05": "restructuring",            # Costs from Exit Activities
    "2.06": "asset_impairment",         # Material Impairments
    "3.01": "delisting_notice",         # Notice of Delisting
    "5.02": "executive_change",         # Departure/Appointment of Officers
    "7.01": "regulation_fd",            # Reg FD Disclosure (guidance, presentations)
    "8.01": "other_material_event",     # Other Events (catch-all for important items)
}


def fetch_recent_filings(
    ticker: Optional[str] = None,
    curr_date: Optional[str] = None,
    form_types: Optional[List[str] | str] = None,
    lookback_days: int = 45,
    lookback_hours: Optional[int] = None,
    limit: int = 50,
) -> str:
    """
    Fetch recent SEC filings as a JSON list.

    With a ticker, filings come from the issuer's own submissions feed (resolved by
    CIK), limited to those accepted on or before ``curr_date``. EDGAR full-text
    search is used only for the global (no ticker) scan, because it matches any
    filing that merely mentions the ticker string.
    """
    if form_types is None:
        form_types = ["10-Q", "10-K", "8-K"]
    elif isinstance(form_types, str):
        form_types = [form_types]

    if curr_date:
        try:
            end_dt = datetime.strptime(str(curr_date)[:10], "%Y-%m-%d")
        except Exception:
            end_dt = datetime.utcnow()
    else:
        end_dt = datetime.utcnow()
    if lookback_hours is not None:
        start_dt = end_dt - timedelta(hours=int(lookback_hours))
    else:
        start_dt = end_dt - timedelta(days=int(lookback_days))

    if ticker:
        return json.dumps(
            _issuer_filings(ticker, end_dt, start_dt, form_types, limit),
            ensure_ascii=False,
        )

    results = []
    for form_type in form_types:
        url = (
            f"https://efts.sec.gov/LATEST/search-index"
            f"?forms={form_type}"
            f"&dateRange=custom"
            f"&startdt={start_dt.strftime('%Y-%m-%d')}"
            f"&enddt={end_dt.strftime('%Y-%m-%d')}"
        )
        try:
            resp = requests.get(url, headers=_sec_headers(), timeout=10)
            resp.raise_for_status()
            data = resp.json()
            for hit in data.get("hits", {}).get("hits", [])[:limit]:
                source = hit.get("_source", {})
                results.append({
                    "form_type": form_type,
                    "catalyst_category": CATALYST_FORM_TYPES.get(form_type, "unknown"),
                    "company_name": source.get("display_names", [""])[0] if source.get("display_names") else "",
                    "ticker": _resolve_ticker_from_cik(source.get("entity_id")),
                    "filed_at": source.get("file_date"),
                    "filing_date": source.get("file_date"),
                    "description": source.get("display_description", ""),
                    "url": f"https://www.sec.gov/Archives/edgar/data/{source.get('entity_id')}/{source.get('adsh', '').replace('-', '')}/" if source.get('entity_id') and source.get('adsh') else "",
                })
        except Exception as e:
            continue

    return json.dumps(results, ensure_ascii=False)


def _issuer_filings(
    ticker: str,
    end_dt: datetime,
    start_dt: datetime,
    form_types: List[str],
    limit: int,
) -> List[Dict[str, Any]]:
    from verumtrade.research.sec_client import get_sec_client

    client = get_sec_client()
    filings = client.list_filings(
        ticker,
        as_of=end_dt.strftime("%Y-%m-%d"),
        form_types=form_types,
        limit=limit,
    )
    start = start_dt.strftime("%Y-%m-%d")
    results = []
    for filing in filings:
        if filing["filing_date"] < start:
            continue
        results.append({
            "accession_number": filing["accession_number"],
            "cik": filing["cik"],
            "form_type": filing["form_type"],
            "catalyst_category": CATALYST_FORM_TYPES.get(filing["form_type"], "unknown"),
            "company_name": filing["company_name"],
            "ticker": filing["ticker"],
            "filing_date": filing["filing_date"],
            "filed_at": filing["filing_date"],
            "accepted_at": filing.get("accepted_at", ""),
            "report_date": filing.get("report_date") or None,
            "items": filing.get("items", ""),
            "description": filing.get("description", ""),
            "primary_document_url": filing.get("primary_document_url", ""),
            "url": filing.get("primary_document_url", ""),
        })
    return results


def fetch_company_filings(
    cik: str,
    form_types: Optional[List[str]] = None,
    limit: int = 10,
) -> List[Dict[str, Any]]:
    """Fetch recent filings for a specific company by CIK."""
    cik_padded = str(cik).zfill(10)
    url = f"https://data.sec.gov/submissions/CIK{cik_padded}.json"
    
    try:
        resp = requests.get(url, headers=_sec_headers(), timeout=10)
        resp.raise_for_status()
        data = resp.json()

        recent = data.get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        dates = recent.get("filingDate", [])
        descriptions = recent.get("primaryDocDescription", [])
        accessions = recent.get("accessionNumber", [])

        results = []
        for i, form in enumerate(forms[:50]):
            if form_types and form not in form_types:
                continue
            results.append({
                "form_type": form,
                "filed_at": dates[i] if i < len(dates) else "",
                "description": descriptions[i] if i < len(descriptions) else "",
                "accession": accessions[i] if i < len(accessions) else "",
                "ticker": data.get("tickers", [""])[0] if data.get("tickers") else "",
                "company_name": data.get("name", ""),
            })
            if len(results) >= limit:
                break

        return results
    except Exception:
        return []


def _resolve_ticker_from_cik(cik: str) -> str:
    """Look up ticker from CIK using SEC's cached company_tickers.json."""
    if not cik:
        return ""
    try:
        from verumtrade.research.sec_client import get_sec_client

        return get_sec_client().ticker_for_cik(str(cik))
    except Exception:
        return ""


_ITEM_LABELS = {
    "1.01": "Material agreement",
    "1.02": "Agreement terminated",
    "1.03": "Bankruptcy or receivership",
    "1.05": "Material cybersecurity incident",
    "2.01": "Acquisition/disposition completed",
    "2.02": "Results of operations (earnings)",
    "2.03": "New financial obligation",
    "2.04": "Obligation accelerated",
    "2.05": "Exit/restructuring costs",
    "2.06": "Material impairment",
    "3.01": "Delisting notice",
    "3.02": "Unregistered equity sale",
    "3.03": "Change to security holders' rights",
    "4.01": "Auditor change",
    "4.02": "Non-reliance on prior financials",
    "5.01": "Change in control",
    "5.02": "Officer/director change",
    "5.03": "Charter/bylaw amendment",
    "5.07": "Shareholder vote results",
    "5.08": "Shareholder nomination deadline",
    "7.01": "Reg FD disclosure",
    "8.01": "Other material event",
    "9.01": "Financial statements and exhibits",
}

ITEM_LABELS = _ITEM_LABELS  # public name for callers outside this module


def parse_8k_items(raw_items: Any = None, *texts: Any) -> List[str]:
    """8-K Item numbers ("5.07", ...) from the EDGAR ``items`` field, else from filing text.

    ``raw_items`` is EDGAR's comma-separated string (or a list). When it is empty, Item numbers
    written in the given texts ("Item 5.07", "Items 5.03 and 9.01") are used instead.
    """
    import re

    if isinstance(raw_items, (list, tuple)):
        candidates = [str(code).strip() for code in raw_items]
    else:
        candidates = [code.strip() for code in str(raw_items or "").split(",")]
    codes = [code for code in candidates if re.fullmatch(r"\d{1,2}\.\d{2}", code)]
    if not codes:
        text = " ".join(str(t or "") for t in texts)
        for match in re.finditer(r"\bItems?\s+((?:\d{1,2}\.\d{2}\b(?:\s*(?:,|and|&)\s*)?)+)", text, re.I):
            codes.extend(re.findall(r"\d{1,2}\.\d{2}", match.group(1)))
    return list(dict.fromkeys(codes))


def get_company_news_sec(ticker: str, start_date: str, end_date: str, limit: int = 20) -> str:
    """Company-issued news: the issuer's 8-K filings, timed by SEC acceptance.

    Point-in-time: a filing is visible only if SEC accepted it on or before the
    end date's decision cutoff (default 18:30 ET), to the second.
    """
    from verumtrade.dataflows.vendors.shared.point_in_time import (
        decision_cutoff_utc,
        fmt_et,
        start_of_day_utc,
        to_utc,
        visible,
    )
    from verumtrade.research.sec_client import get_sec_client

    cutoff = decision_cutoff_utc(end_date)
    start = start_of_day_utc(start_date, end=cutoff)
    filings = get_sec_client().list_filings(
        ticker, as_of=str(end_date or "")[:10] or None, form_types=["8-K", "8-K/A"], limit=max(int(limit) * 2, 20)
    )
    rows = []
    for filing in filings:
        accepted = to_utc(filing.get("accepted_at"))
        if not visible(accepted, cutoff) or accepted < start:
            continue
        items = [code.strip() for code in str(filing.get("items") or "").split(",") if code.strip()]
        labels = [f"{code} {_ITEM_LABELS[code]}" for code in items if code in _ITEM_LABELS]
        rows.append((accepted, filing, labels or items))
    if not rows:
        return ""
    lines = [
        f"## {ticker} company-issued news: SEC 8-K filings ({start_date} to {end_date}, known by {fmt_et(cutoff)}):\n",
        "_Source: SEC EDGAR. Times are SEC acceptance times._\n",
    ]
    for accepted, filing, labels in rows[: max(1, int(limit))]:
        lines.append(f"### {filing.get('form_type')}: {'; '.join(labels) or filing.get('description') or 'filing'}")
        lines.append(f"*SEC EDGAR | accepted {fmt_et(accepted)}*")
        if filing.get("primary_document_url"):
            lines.append(str(filing["primary_document_url"]))
        lines.append("")
    return "\n".join(lines)
