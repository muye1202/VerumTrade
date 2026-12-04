import os
import time
import requests
import pandas as pd
import json
from datetime import datetime
from io import StringIO

from verumtrade.dataflows.vendors.shared.redaction import redact_secrets, redacted_exception

API_BASE_URL = "https://www.alphavantage.co/query"

# The free Alpha Vantage tier enforces a per-second burst limit; the pipeline fires several
# fundamentals/news calls in quick succession, tripping it transiently. Back off and retry a few
# times so a burst limit degrades to a short wait instead of a hard failure. A genuine daily-cap
# or invalid-key error shares the same message, so retries simply exhaust quickly in those cases.
_RATE_LIMIT_MAX_RETRIES = 4
_RATE_LIMIT_BASE_SLEEP_S = 1.5

def get_api_key() -> str:
    """Retrieve the API key for Alpha Vantage from environment variables."""
    api_key = os.getenv("ALPHA_VANTAGE_API_KEY") or os.getenv("ALPHAVANTAGE_API_KEY")
    if not api_key:
        raise ValueError(
            "ALPHA_VANTAGE_API_KEY environment variable is not set "
            "(legacy alias ALPHAVANTAGE_API_KEY is also supported)."
        )
    return api_key

def format_datetime_for_api(date_input) -> str:
    """Convert various date formats to YYYYMMDDTHHMM format required by Alpha Vantage API."""
    if isinstance(date_input, str):
        # If already in correct format, return as-is
        if len(date_input) == 13 and 'T' in date_input:
            return date_input
        # Try to parse common date formats
        try:
            dt = datetime.strptime(date_input, "%Y-%m-%d")
            return dt.strftime("%Y%m%dT0000")
        except ValueError:
            try:
                dt = datetime.strptime(date_input, "%Y-%m-%d %H:%M")
                return dt.strftime("%Y%m%dT%H%M")
            except ValueError:
                raise ValueError(f"Unsupported date format: {date_input}")
    elif isinstance(date_input, datetime):
        return date_input.strftime("%Y%m%dT%H%M")
    else:
        raise ValueError(f"Date must be string or datetime object, got {type(date_input)}")

class AlphaVantageRateLimitError(Exception):
    """Exception raised when Alpha Vantage API rate limit is exceeded."""
    pass


class AlphaVantageNoticeError(ValueError):
    """Alpha Vantage answered with only a notice (premium endpoint, bad symbol), no data."""


_NOTICE_KEYS = {"Information", "Note", "Error Message"}

def _make_api_request(function_name: str, params: dict) -> dict | str:
    """Helper function to make API requests and handle responses.
    
    Raises:
        AlphaVantageRateLimitError: When API rate limit is exceeded
    """
    # Create a copy of params to avoid modifying the original
    api_params = params.copy()
    api_params.update({
        "function": function_name,
        "apikey": get_api_key(),
        "source": "verumtrade",
    })
    
    # Handle entitlement parameter if present in params or global variable
    current_entitlement = globals().get('_current_entitlement')
    entitlement = api_params.get("entitlement") or current_entitlement
    
    if entitlement:
        api_params["entitlement"] = entitlement
    elif "entitlement" in api_params:
        # Remove entitlement if it's None or empty
        api_params.pop("entitlement", None)
    
    for attempt in range(_RATE_LIMIT_MAX_RETRIES):
        try:
            response = requests.get(API_BASE_URL, params=api_params)
            response.raise_for_status()
        except requests.RequestException as exc:
            # requests puts the full URL, apikey included, in the message: mask it, drop the chain.
            raise redacted_exception(exc) from None

        response_text = response.text

        # Check if response is JSON (error responses are typically JSON)
        try:
            response_json = json.loads(response_text)
            # Check for rate limit error
            if "Information" in response_json:
                info_message = response_json["Information"]
                if "rate limit" in info_message.lower() or "api key" in info_message.lower():
                    # Retry only the transient per-second burst limit; back off so spacing clears it.
                    if "rate limit" in info_message.lower() and attempt < _RATE_LIMIT_MAX_RETRIES - 1:
                        time.sleep(_RATE_LIMIT_BASE_SLEEP_S * (attempt + 1))
                        continue
                    raise AlphaVantageRateLimitError(
                        f"Alpha Vantage rate limit exceeded: {redact_secrets(info_message)}"
                    )
            # A reply that is only a notice is not data: raise so the router records an error
            # and tries the next vendor instead of passing the notice on as a result.
            if isinstance(response_json, dict) and response_json and set(response_json) <= _NOTICE_KEYS:
                notice = " ".join(str(v) for v in response_json.values())
                raise AlphaVantageNoticeError(
                    f"Alpha Vantage {function_name} returned a notice, not data: {redact_secrets(notice)[:200]}"
                )
        except json.JSONDecodeError:
            # Response is not JSON (likely CSV data), which is normal
            pass

        return response_text



def _filter_csv_by_date_range(csv_data: str, start_date: str, end_date: str) -> str:
    """
    Filter CSV data to include only rows within the specified date range.

    Args:
        csv_data: CSV string from Alpha Vantage API
        start_date: Start date in yyyy-mm-dd format
        end_date: End date in yyyy-mm-dd format

    Returns:
        Filtered CSV string
    """
    if not csv_data or csv_data.strip() == "":
        return csv_data

    try:
        # Parse CSV data
        df = pd.read_csv(StringIO(csv_data))

        # Assume the first column is the date column (timestamp)
        date_col = df.columns[0]
        df[date_col] = pd.to_datetime(df[date_col])

        # Filter by date range
        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)

        filtered_df = df[(df[date_col] >= start_dt) & (df[date_col] <= end_dt)]

        # Convert back to CSV string
        return filtered_df.to_csv(index=False)

    except Exception as e:
        # If filtering fails, return original data with a warning
        print(f"Warning: Failed to filter CSV data by date range: {e}")
        return csv_data
