"""Frozen-data backtest for the single-ticker analysis pipeline.

Download once (``fetch``), replay point-in-time with the network blocked (``replay``), run
arms x tickers x dates x repeats (``runner``), score against frozen future prices (``scoring``)
and compare arms with paired statistics (``compare``). See ``verumtrade/backtest/README.md``.
"""
