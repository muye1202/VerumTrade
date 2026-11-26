# Backtest

Compares pipeline versions ("arms") on identical stored data. Research tooling, not investment advice.

```
python -m verumtrade.backtest plan        # tickers, dates, arms, and why
python -m verumtrade.backtest fetch       # download once; run again to resume
python -m verumtrade.backtest verify      # hashes, coverage, vendor cross-checks
python -m verumtrade.backtest estimate --pilot --repeats 2
python -m verumtrade.backtest run --name pilot --pilot --repeats 2            # dry run: prints the estimate
python -m verumtrade.backtest run --name smoke --pilot --repeats 1 --llm stub # free, offline
python -m verumtrade.backtest run --name pilot --pilot --repeats 2 --confirm-paid --max-usd 10
python -m verumtrade.backtest score --name pilot
```

Compare another checkout of the pipeline: `--arms current,current@fix --code-dir current@fix=PATH`.
Arms must have the same inputs for a run set; changed code, data, settings or harness need a new `--name`.

## Where things live

`<main checkout>/eval_data/backtest` (git-ignored), or `VERUMTRADE_BACKTEST_DIR`.
`store/` holds raw blobs and `manifest.jsonl`; `runs/<name>/<arm>/<ticker>/<date>/r<n>/` holds results,
full state, the access log and every attempt. Failed runs stay in the results.

## Point-in-time rules

The decision is made at 18:30 ET on the as-of date; the first tradable price is the next open.

| Data | Rule |
|---|---|
| Prices | rows up to as-of; later splits undone; dividends applied only if ex-date has passed. Crypto, FX, futures and rates stop a day earlier (their bar is still open) |
| Indicators | computed locally from as-of Twelve Data bars (`verify` compares them with the vendor's values) |
| News | publish time up to the decision time |
| Filings | EDGAR acceptance time up to the decision time |
| XBRL, statements, company overview | filed date up to as-of; statements are rebuilt from XBRL because yfinance's carry no filing dates |
| FINRA short volume | served the day after |
| Insider trades | four-day reporting lag |
| Short interest | FINRA settlements, served 8 sessions after settlement (published on about the 7th business day), restated for later splits; a revised settlement shows its revised value. "% of float" divides by the 10-K cover's public float, or by shares outstanding when that is missing |
| Off-exchange weekly volume | rows published, and last corrected, before as-of. No agent reads it today |
| Rating actions | Yahoo upgrade/downgrade time stamps up to the decision time. No agent reads them today |
| Intraday bars, VWAP | Twelve Data one-minute regular-session bars; VWAP is approximated from typical prices. Minutes holding a running total (over 15x the local median) are replaced by that median and each session is scaled to its official volume |
| Consensus | DoltHub weekly EPS and revenue snapshots dated before as-of, put in the run's private estimate store as a live collector would have |
| Options | DoltHub chain of the prior session (a day's chain is published overnight): ATM IV, implied move, skew. Alpaca per-contract daily bars dated up to as-of (standard contracts within 60 days and +/-30% of spot, expiring before any later split): call/put volume, put/call ratio, premium traded, and unusual volume against each contract's own 20-session average. Open interest (Alpaca only has today's) and trade direction are reported as unknown |
| Earnings dates | 8-K item 2.02 dates within 21 days, no estimates or actuals. The realized date stands in for the announced one: a small, disclosed hindsight |

Excluded because no free history exists: options volume/open interest, general news, news sentiment, Alpha
Vantage statements, EDGAR full-text search, Yahoo earnings counts, social posts. These appear to agents as
unavailable.

Where replay differs from the live pipeline on purpose: the options tools answer with prices and IV instead of
put/call volume, for every arm. Arms run from code older than the FINRA decimal-volume and BarSet fixes get no
short volume or VWAP, exactly as they would live.

Not fixable from stored data: a vendor may edit or delete an article or filing row after publication.

## Replay

Pipeline code runs unmodified in a fresh process per run. `requests` and `yfinance` are answered from the
store; every other host except the LLM endpoint is refused and logged. Data that live runs could fetch but
the store lacks raises `BACKTEST_CACHE_MISS`, is counted per arm, and is never fetched. The clock used by
`verumtrade` modules is frozen. Each run gets its own thesis store, caches, memory and results directory,
and no vendor or broker credentials. Only `propagate` is called; the execution path is never reached.
Native code that opens its own sockets (for example gRPC in the Google SDK) is outside the Python guard,
so Google models should not be used here without an OS-level firewall.

## Scoring

Rules, including same-bar ambiguity, are in `scoring.py`'s docstring. Each run is scored three ways:
pessimistic (primary), optimistic, and with unverifiable event conditions assumed true. Scenario forecasts
are scored with unconditional proxies; event forecasts are only counted, because nobody has adjudicated them.

`compare.py` pairs arms by ticker/date, averages repeats (they measure model noise, not extra evidence) and
resamples whole dates. With four dates the smallest possible sign-flip p-value is 0.125, so no result from
this plan can be proof; reports say so. Dates labelled `may_leak` precede the model build, whose training
cutoff is unpublished, and `clean_dates_only` excludes them.
