import re

import pandas as pd
import yfinance as yf
from stockstats import wrap
from typing import Annotated
import os
from ...config import get_config, DATA_DIR


_SMA_NAME = re.compile(r"^close_(\d+)_sma$")


def short_history_notes(df, indicator: str) -> dict:
    """Row label -> note for SMA rows that have fewer closes behind them than the window.

    stockstats averages whatever exists, so a 140-session IPO got a "200 SMA". Those rows
    are not that indicator; report them as N/A with the reason instead.
    """
    m = _SMA_NAME.match(str(indicator))
    if not m or "close" not in df.columns:
        return {}
    window = int(m.group(1))
    sessions = pd.to_numeric(df["close"], errors="coerce").notna().cumsum()
    return {
        idx: f"N/A: only {int(n)} sessions of history (needs {window})"
        for idx, n in sessions.items()
        if n < window
    }


class StockstatsUtils:
    @staticmethod
    def get_stock_stats(
        symbol: Annotated[str, "ticker symbol for the company"],
        indicator: Annotated[
            str, "quantitative indicators based off of the stock data for the company"
        ],
        curr_date: Annotated[
            str, "curr date for retrieving stock price data, YYYY-mm-dd"
        ],
    ):
        # Get config and set up data directory path
        config = get_config()
        vendor = config["data_vendors"]["technical_indicators"]
        online = vendor != "local"

        df = None
        data = None

        if not online:
            try:
                data = pd.read_csv(
                    os.path.join(
                        DATA_DIR,
                        f"{symbol}-YFin-data-2015-01-01-2025-03-25.csv",
                    )
                )
                df = wrap(data)
            except FileNotFoundError:
                raise Exception("Stockstats fail: Yahoo Finance data not fetched yet!")
        else:
            curr_dt = pd.to_datetime(curr_date)
            start_dt = curr_dt - pd.DateOffset(years=15)
            start_date = start_dt.strftime("%Y-%m-%d")
            end_date = curr_dt.strftime("%Y-%m-%d")

            # Get config and ensure cache directory exists
            os.makedirs(config["data_cache_dir"], exist_ok=True)

            # "AlpacaSplitAdj": older "Alpaca" cache files hold raw (unadjusted) bars; never reuse them.
            configured_cache_prefix = "YFin" if vendor != "alpaca" else "AlpacaSplitAdj"
            data_file = os.path.join(
                config["data_cache_dir"],
                f"{symbol}-{configured_cache_prefix}-data-{start_date}-{end_date}.csv",
            )

            if os.path.exists(data_file):
                data = pd.read_csv(data_file)
                data["Date"] = pd.to_datetime(data["Date"])
            else:
                if vendor == "alpaca":
                    from ..alpaca.alpaca import AlpacaConnectionError, fetch_stock_bars_df_alpaca

                    try:
                        bars_df = fetch_stock_bars_df_alpaca(symbol, start_date, end_date)
                    except AlpacaConnectionError as e:
                        print(
                            f"WARNING: Alpaca indicator data unavailable ({e}); falling back to yfinance. "
                            "If you set APCA_API_BASE_URL for trading, also set APCA_API_DATA_URL=https://data.alpaca.markets for market data."
                        )
                        bars_df = None

                    if bars_df is None or getattr(bars_df, "empty", False):
                        data = yf.download(
                            symbol,
                            start=start_date,
                            end=(curr_dt + pd.DateOffset(days=1)).strftime("%Y-%m-%d"),
                            multi_level_index=False,
                            progress=False,
                            auto_adjust=True,
                        )
                        data = data.reset_index()
                        data_file = os.path.join(
                            config["data_cache_dir"],
                            f"{symbol}-YFin-data-{start_date}-{end_date}.csv",
                        )
                    else:
                        data = bars_df.reset_index()
                        data["Date"] = pd.to_datetime(data["Date"])
                else:
                    data = yf.download(
                        symbol,
                        start=start_date,
                        end=(curr_dt + pd.DateOffset(days=1)).strftime("%Y-%m-%d"),
                        multi_level_index=False,
                        progress=False,
                        auto_adjust=True,
                    )
                    data = data.reset_index()

                data.to_csv(data_file, index=False)

            df = wrap(data)
            df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")
            curr_date = curr_dt.strftime("%Y-%m-%d")

        df[indicator]  # trigger stockstats to calculate the indicator
        notes = short_history_notes(df, indicator)
        matching_rows = df[df["Date"].str.startswith(curr_date)]

        if not matching_rows.empty:
            if matching_rows.index[0] in notes:
                return notes[matching_rows.index[0]]
            indicator_value = matching_rows[indicator].values[0]
            return indicator_value
        else:
            return "N/A: Not a trading day (weekend or holiday)"
