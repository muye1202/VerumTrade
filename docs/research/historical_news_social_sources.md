# Historical (point-in-time) news & social data for the VerumTrade backtest

*Research note, 2026-11-25. Not investment advice. Nothing here was wired into the pipeline.*

**Scope.** The frozen-store backtest replays 8 tickers (SNDK, MU, NVDA, NFLX, PNC, CVX, LLY, WMT) at 4 dates in 2026,
with a decision time of **18:30 ET**. Four gaps could not be filled from free history: general news, news sentiment,
social posts, and options OI. This note covers the first three: which sources can be frozen once, with a credible
"known at" time for every item.

**Method.** Vendor terms, limits and pricing come from vendor pages and docs, plus web search where a page could not
be read (those cases are marked *unverified*). GitHub numbers came from the unauthenticated GitHub REST/Search API on
2026-11-25. Live probes were tiny no-key HTTP requests with a generic User-Agent. The total download was under 300 KB.

---

## TL;DR: recommended stack

| Need | Top choice | Fallback | Why |
|---|---|---|---|
| **Ticker news headlines + metadata** | **GDELT DOC 2.0 API** (free, no key; `artlist` per company name, 15-min `seendate`) | **SEC EDGAR 8-K** (exact `acceptanceDateTime`) for company-issued news. **Massive/Polygon `/v2/reference/news`** (`published_utc`, ticker-tagged) if a free key's history covers 2026 *(verify)* | GDELT is the only free, keyless, historical, timestamped, queryable news index that we confirmed works for 2026-03 |
| **News sentiment / tone** | **GDELT DOC `timelinetone`** (hourly average tone per query), plus our own LLM/FinBERT scoring of frozen headlines | Alpha Vantage `NEWS_SENTIMENT` (already a vendor in the repo. Docs now tag it **Premium** and say it is *"Powered by data from the GDELT Project"*. 25 req/day free) | Scoring frozen headlines ourselves is reproducible and avoids vendor-revised scores |
| **Social posts (history)** | **Arctic Shift** (Reddit archive): API for small pulls, monthly Academic-Torrents dumps (through **2026-10**) for bulk. `created_utc` + `retrieved_on` | **Bluesky** `app.bsky.feed.searchPosts` (keyless at `api.bsky.app`, `since`/`until`, server `indexedAt`) | The only free historical social sources we confirmed working with timestamps. Reddit's own API has no historical search |
| **Avoid for backtest** | X/Twitter (paid; full archive needs an upgrade or Enterprise), StockTwits (terms ban automated extraction, and dev access is unclear), twscrape/snscrape (private API or dead), Google News RSS (date-only times, ToS), Pushshift (moderators only) | | |

**Bottom line:** freeze **GDELT DOC (news + tone) + SEC 8-K (company releases) + Arctic Shift (Reddit)**, with
Bluesky as a small supplementary social feed. Tell agents social is "unavailable" for StockTwits and X.

---

## 1. Live probe results (2026-11-25, no keys)

| Probe | Result | Timestamp field(s) returned | Notes |
|---|---|---|---|
| GDELT DOC `mode=artlist`, `query=Micron sourcelang:english`, 2026-03-24 → 03-26 | **200**, 10 articles (fool.com, finance.yahoo.com, benzinga.com, financialcontent…) | `seendate` e.g. `20260325T173000Z` | The first request returned **429** with *"limit requests to one every 5 seconds"*. A retry after 30 s worked. `seendate` is GDELT's crawl time, rounded to 15 min, not the publisher's time |
| GDELT DOC `mode=timelinetone`, `query=Micron`, 03-20 → 03-26 | **200**, hourly CSV `Date,Series,Value` (e.g. `2026-03-20 11:00:00,Average Tone,1.7048`) | hourly bucket | Usable as an hourly "news tone" series |
| GDELT GKG raw 15-min file `20260325183000.gkg.csv.zip` | 301 → https (file exists) | `DATE` = 15-min batch | Bulk path. Each day is 96 files. Not downloaded |
| Arctic Shift `/api/posts/search?subreddit=wallstreetbets&title=Micron&after=2026-03-24&before=2026-03-27` | **200**, 1 post (`"Micron / Turboquant"`) | `created_utc=1774536998`, `retrieved_on=1774537020` (22 s later) | Comment search (`r/stocks`, `body=Micron`) also returned 3 comments with both fields. A broader `query=MU` call returned `"Timeout. Maybe slow down a bit"` (422), so keep queries narrow |
| Arctic Shift dumps index (`download_links.md`) | monthly torrents listed through **2026-10** | n/a | Covers all 4 backtest dates |
| SEC `data.sec.gov/submissions/CIK0000723125.json` (MU) | **200**, 165 KB | `acceptanceDateTime` e.g. `2026-03-25T12:26:22Z` (8-K items 8.01, 9.01) | SEC asks for a UA with a contact email. I used a placeholder (see Risks) |
| Bluesky `api.bsky.app/xrpc/app.bsky.feed.searchPosts?q=$MU&since=…&until=…` | **200** without auth | `record.createdAt` (client-set) and `indexedAt` (server) | `public.api.bsky.app` returned **403**. A `$MU` search is **noisy** (it matched unrelated "MU" posts) |
| CC-NEWS `crawl-data/CC-NEWS/2026/03/warc.paths.gz` | **200**, 394 WARC files for March 2026 (14 for 03-25) | WARC-Date (fetch time) | Data is there, but each WARC is large (~1 GB class). A full scan is needed, because there is no ticker index |
| Google News RSS `q=Micron after:2026-03-24 before:2026-03-26` | **200**, items returned | `pubDate` = `Wed, 25 Mar 2026 07:00:00 GMT` | Historical items carry **date-only** times (midnight Pacific), which is unusable for an 18:30 cutoff |
| Wayback CDX `url=finance.yahoo.com/quote/MU/…` 2026-03-24 → 26 | **200**, `[]` (no captures) | n/a | Coverage is spotty. Use it to verify a URL's existence time, not to discover news |
| StockTwits `api.stocktwits.com/api/2/streams/symbol/MU.json` | **200** without auth, current stream | `created_at`, cursor `max` | Works technically, but terms (rev. 2026-07-10) prohibit automated or scraping access without authorization. **Not used further** |

Raw probe outputs are in the session scratchpad and are not committed.

---

## 2. Source comparison

Legend: **PIT** = point-in-time quality of the timestamp. ✅ system-recorded and trustworthy. ⚠️ publisher-reported or coarse. ❌ unusable.
**Access** = API (official) / Bulk (official dumps) / Scrape.

### 2a. News

| Source | History depth | Limits / cost | Ticker / entity filter | Timestamp (PIT) | Access | Licence / terms notes |
|---|---|---|---|---|---|---|
| **GDELT DOC 2.0 API** | Launched with a rolling 3-month window and later extended (`timespan=1y`, absolute `startdatetime`/`enddatetime`). **2026-03 verified** | Free, no key. ~1 req / 5 s (enforced with 429). `maxrecords` ≤ 250 per call | Keyword/phrase (company name), `domain:`, `sourcelang:`, `theme:`. No ticker field, so we must map ticker → name query | `seendate` (crawl, 15-min) ✅ as *known-at* | API | GDELT publishes its data for free use with citation (see gdeltproject.org/about). Article **content** stays the publishers' copyright, so store URL, title and metadata only |
| **GDELT GKG 2.1 / Events (raw files)** | 2015 → now, 15-min batches | Free HTTP download. ~96 zip files a day, each MB-scale | `V2Organizations`, `V2Themes`, tone, per URL | Batch `DATE` ✅ | Bulk | Same as above. BigQuery is an alternative but needs a Google Cloud account (out of scope: no sign-ups) |
| **SEC EDGAR 8-K / EX-99.1** | 1994 → now | Free. ≤ 10 req/s. Must declare a UA with contact | Exact (CIK ↔ ticker map from `company_tickers.json`) | `acceptanceDateTime` to the second ✅✅ (the best PIT of any source) | API / Bulk | US-government public data. Covers **company-issued** news only (earnings 2.02, M&A, exec changes), not third-party coverage |
| **Alpha Vantage NEWS_SENTIMENT** | "live and historical". Free-tier depth *unverified* | Free 25 req/day. Docs now tag the endpoint **Premium** | `tickers=` ✅, `topics=` | `time_published` ⚠️ (vendor-reported) | API (key) | AV says it is powered by GDELT. Sentiment scores are vendor-computed and may be revised |
| **Finnhub company-news** | Third parties say "1 year" on free. The backtest session observed current headlines only | Free 60 calls/min | `symbol=` ✅ | `datetime` ⚠️ | API (key) | Our existing vendor. Its free history did not cover the backtest window in practice |
| **Massive (ex-Polygon) `/v2/reference/news`** | Multi-year on paid plans. Free (Basic, 5 calls/min) history depth **unverified** | Free Basic 5/min. Starter ~$29/mo | `ticker=` ✅, with per-article `insights` sentiment | `published_utc` ⚠️ | API (key) | The Benzinga v1 news endpoint was sunset. Use the v2 reference news endpoint. A good paid fallback |
| **Tiingo News** | Free: **no news history**. Power $30/mo: 3 months. Enterprise: 1995+ | 50 req/h, 1k/day free | `tickers=` ✅ | `publishedDate` + `crawlDate` ✅ | API (key) | Internal/personal use on free and Power plans. Not useful for free history |
| **Marketaux** | Free-tier history depth unclear | 100 req/day, **3 articles/request** | `symbols=` ✅, entity sentiment | `published_at` ⚠️ | API (key) | Too small a quota to freeze 8 tickers × 4 dates × N days |
| **Common Crawl CC-NEWS** | 2016-08 → now (394 WARCs in 2026-03) | Free (S3/HTTPS). Data volume is large | None. You must extract (news-please / trafilatura) and NER-match yourself | WARC-Date (fetch) ✅ as known-at. Extracted `date_publish` ⚠️ | Bulk | Common Crawl ToU allows research use. Article content is publishers' copyright. Heavy |
| **Wayback CDX API** | 1996 → now | Free. Polite rate. No key | URL / prefix only | Capture `timestamp` ✅ (proves "existed by") | API | Archive.org ToU. Coverage of finance pages is spotty (probe returned `[]`) |
| **Google News RSS** | Search operators reach back years | No official limit. Unofficial use | Keyword | `pubDate` **date-only** for old items ❌ | **Scrape-like** | Google ToS restrict automated querying. RSS is meant for feed readers. **Risky; don't use for the store** |

### 2b. Social

| Source | History depth | Limits / cost | Ticker filter | Timestamp (PIT) | Access | Terms notes |
|---|---|---|---|---|---|---|
| **Arctic Shift (Reddit archive)** | 2005 → 2026-10 (dumps). API ≈ near-real-time | Free. Dynamic rate limit (honour `X-RateLimit-Reset`). Use dumps for bulk | `subreddit`, `title`/`body`/`query` full-text, `author` | `created_utc` ✅ (Reddit server). `retrieved_on` ✅ (archive capture) | API + Bulk (torrent) | Third-party archive of Reddit content. Reddit's User Agreement and Data API terms still govern the content. Fine for internal research; **don't redistribute** raw posts. Scores were captured at `retrieved_on` and are not PIT-consistent |
| **Reddit official Data API (PRAW)** | Listings cap at ~1,000 items. **No historical search by date** | Free 100 QPM (OAuth). Self-service keys ended 2025-11, so new apps need approval (reported) | subreddit search | `created_utc` ✅ | API (app approval = account) | Commercial use needs an agreement. Useless for 2026 backfill. Only useful for *forward* collection |
| **Pushshift** | n/a | **Moderators only** since 2023 | | | | Not available to us |
| **StockTwits** | API `max` cursor can page back | Official dev registration status unclear in 2026. The public endpoint answers keyless | `$SYMBOL` stream ✅, user-labelled Bullish/Bearish | `created_at` ✅ | **Scrape** (no authorized access) | Terms rev. 2026-07-10 ban "managed, automated, or scraping access" without written authorization, so **excluded** |
| **X / Twitter API** | Recent search 7 days. Full archive needs an access upgrade or Enterprise | Pay-per-use ≈ $0.005/post read (secondary sources). Enterprise reported ≈ $42k/mo | `$cashtag` operator ✅ | `created_at` ✅ | API (paid account) | Licensed but costly. The cashtag full-archive search we would need isn't on the default plan. **Out of budget** |
| **Bluesky (AppView search)** | Network history since 2023 | Keyless `api.bsky.app` worked. No published quota (be polite) | Full-text `q` (cashtags noisy), `since`/`until`, `lang` | `indexedAt` ✅ (server). `createdAt` ⚠️ (client-set, can be back-dated) | API | Public data. Follow Bluesky developer guidelines and respect deletions. Finance volume is low |
| **Bluesky Jetstream / firehose** | Live tail free. Replay window bounded (hours to days). Jetstream v2 "Network Replay" archive needs an **API token** (2026-08) | Token issuance and pricing unpublished | None (client-side filter) | `time_us` ✅ | API (token = sign-up) | Live-only for free, so it **cannot backfill 2026 dates**. Use only for forward collection |

---

## 3. Open-source tools (GitHub, checked 2026-11-25)

Stars, last commit and issue counts come from the GitHub API (`type:issue`, so PRs are excluded). "Recent maintainer
activity" is the author association on the most recently closed issues/PRs.
Threshold: ≥ 500 stars, a commit in the last ~6 months (since 2026-05), and an active tracker.

| Tool | Purpose | ★ | Last commit | Issues open / closed | Recent closed issues/PRs (author role) | Verdict |
|---|---|---|---|---|---|---|
| [adbar/trafilatura](https://github.com/adbar/trafilatura) | Article text + metadata extraction (incl. publish date) | 7,174 | 2026-11-23 | 46 / 487 | 5 closed 2026-11-22…23 (OWNER + contributors) | ✅ **Recommended** for optional body/date extraction |
| [dgunning/edgartools](https://github.com/dgunning/edgartools) | SEC EDGAR filings (8-K, exhibits) | 2,881 | 2026-11-25 | 23 / 1,050 | OWNER PRs merged 2026-11-24…25 | ✅ **Recommended** for 8-K, or use raw `data.sec.gov` JSON |
| [praw-dev/praw](https://github.com/praw-dev/praw) | Official Reddit API wrapper | 4,307 | 2026-11-25 | 0 / 772 | closed 2026-11-23…25 | ✅ Healthy, but Reddit's API has **no historical search**, so it's only for forward collection (needs an approved app) |
| [ArthurHeitmann/arctic_shift](https://github.com/ArthurHeitmann/arctic_shift) | Reddit archive: API, web UI, monthly dumps | 1,924 | 2026-11-14 | 11 / 68 | issues closed 2026-10-29, 11-02, 11-17 | ✅ **Recommended** (service + docs). No licence file in repo |
| [Watchful1/PushshiftDumps](https://github.com/Watchful1/PushshiftDumps) | Scripts to stream-filter Reddit `.zst` dumps | 511 | 2026-11-14 | 5 / 20 | closed 2026-01…09 | ✅ Borderline on stars, but the de-facto tool for dumps |
| [MarshalX/atproto](https://github.com/MarshalX/atproto) | Python AT Protocol / Bluesky SDK | 662 | 2026-11-21 | 4 / 157 | OWNER PRs 2026-11-14…21 | ✅ Recommended Bluesky client (plain HTTP also works) |
| [AndyTheFactory/newspaper4k](https://github.com/AndyTheFactory/newspaper4k) | Article extraction (newspaper3k fork) | 1,170 | 2026-11-01 | 129 / 517 | OWNER PRs 2026-11-01 | ✅ OK as a second choice to trafilatura |
| [kurtmckee/feedparser](https://github.com/kurtmckee/feedparser) | RSS/Atom parsing | 2,458 | 2026-07-30 | 90 / 197 | contributor PR merged 2026-05. Activity mostly external | ⚠️ Passes on age but slow. Only needed for forward RSS capture |
| [codelucas/newspaper](https://github.com/codelucas/newspaper) (newspaper3k) | Article extraction | 15,190 | 2026-10-26 | 415 / 271 | recent closes are drive-by PRs. No maintainer triage visible | ⚠️ Effectively unmaintained (open > closed). Use newspaper4k |
| [fhamborg/news-please](https://github.com/fhamborg/news-please) | News crawler + CC-NEWS extractor | 2,491 | 2026-04-14 | 5 / 177 | **Repository archived** (2026-04) | ❌ Archived. Use trafilatura over CC-NEWS WARCs if needed |
| [alex9smith/gdelt-doc-api](https://github.com/alex9smith/gdelt-doc-api) (`gdeltdoc`) | GDELT DOC 2.0 client | 234 | 2025-04-22 | 1 / 27 | last activity 2025-04 | ❌ Below threshold and stale. Call the HTTP API directly (≈30 lines) |
| [vladkens/twscrape](https://github.com/vladkens/twscrape) | X/Twitter scraper | 3,000 | 2026-11-23 | 12 / 260 | OWNER active 2026-11-23 | ⚠️ **Risky:** active, but uses X's private GraphQL API with logged-in accounts, against X terms. Excluded |
| [JustAnotherArchivist/snscrape](https://github.com/JustAnotherArchivist/snscrape) | Social scraper | 5,472 | 2023-06-22 | 61 / 921 | none since 2023 | ❌ Dead (and scraping) |
| [lit26/finvizfinance](https://github.com/lit26/finvizfinance) | Finviz screener/news | 1,791 | 2026-11-18 | 0 / 82 | OWNER PRs 2026-11-16…18 | ⚠️ **Risky:** maintained, but scrapes finviz.com HTML. News is current only, so it's no use for history |
| [bluesky-social/jetstream](https://github.com/bluesky-social/jetstream) | Official Bluesky Jetstream server | 51 | 2026-10-27 | 12 / 209 | MEMBER/contributor PRs 2026-10-20…27 | ℹ️ Below star threshold, but official and org-maintained. Live-only for free, so forward collection only |
| [ranahaani/GNews](https://github.com/ranahaani/GNews) | Google News RSS wrapper | 1,017 | 2026-10-24 | 0 / 73 | OWNER PRs 2026-10 | ⚠️ **Risky:** maintained, but wraps Google News RSS (ToS, date-only historical times) |
| [cocrawler/cdx_toolkit](https://github.com/cocrawler/cdx_toolkit) | CDX client for Common Crawl + Wayback | 227 | 2026-09-07 | n/a (search API error) | COLLABORATOR PR 2026-10-16 | ℹ️ Below threshold. Raw CDX HTTP is enough |
| [akamhy/waybackpy](https://github.com/akamhy/waybackpy) | Wayback Machine client | 618 | 2022-11-17 | 21 / 69 | no maintainer activity since 2022 | ❌ Stale. Raw CDX HTTP is enough |

**No StockTwits client qualifies.** The top GitHub search hits are fintwit-bot (168★) and hamx0r/stocktwits (59★, last
push 2016). The access problem is in the terms anyway, not the tooling.

**Implication:** GDELT and SEC are plain JSON over HTTP, and the repo already uses `requests`/`httpx`. A thin in-repo
fetcher is safer than depending on `gdelt-doc-api` (below threshold). For Reddit dumps, `PushshiftDumps` scripts (zst
streaming filter by subreddit/keyword) are the practical tool. For article bodies (optional), **trafilatura** is the
clear pick. newspaper4k is second.

---

## 4. Fit for the frozen-store backtest

### 4a. Timestamp credibility (best → worst)

1. **SEC `acceptanceDateTime`**: the regulator's receipt time, to the second. Gold standard.
2. **Archive/crawl capture times**: GDELT `seendate`, Arctic Shift `retrieved_on`, Bluesky `indexedAt`, CC-NEWS
   WARC-Date, Wayback capture. These are recorded by a third party when it saw the item, so they are an **upper bound**
   on when it was public. That makes them safe for no-lookahead, at the cost of a lag of minutes up to ~15 min.
3. **Platform server times**: Reddit `created_utc`, X `created_at`, StockTwits `created_at`. Trustworthy for "posted at".
4. **Vendor-reported publish times**: AV `time_published`, Massive `published_utc`, Finnhub `datetime`. Usually right,
   but sometimes reflect later updates or re-syndication. Trust them only together with a capture time.
5. **Client-set or coarse**: Bluesky `createdAt` (user-controlled) and Google News historical `pubDate` (date only). Never use them alone.

### 4b. Point-in-time rule

For every frozen item store `published_at` (as reported), `first_seen_at` (system or capture time), and `source`.

```
known_at  = first_seen_at                      if available
          = published_at                       if source in {SEC, Reddit created_utc, X, StockTwits}
          = end_of_day(published_at date, ET)  if only a date is known   # pessimistic
decision_ts = <date> 18:30 America/New_York     # DST-aware: 22:30Z in EDT, 23:30Z in EST
include item  iff  known_at <= decision_ts
```

* Use the **later** of `published_at` and `first_seen_at` when both exist (`max()`), so a back-dated item is never visible early.
* **Mutable fields** (Reddit score/num_comments, Bluesky likes, vendor sentiment) are *not* point-in-time. Either drop
  them, or keep only values captured with `retrieved_on ≤ decision_ts`. Arctic Shift's probe shows `retrieved_on` ≈
  `created_utc + 22 s`, so captured scores are near zero and say nothing about later engagement.
* **Our own sentiment** (LLM/FinBERT over frozen headlines) is computed after the fact but only from inputs that were
  visible as of `known_at`. That's acceptable, and it's deterministic if we cache the scores with the model id.
* Anything outside the frozen store's coverage window is reported to agents as `unavailable`, never silently empty.

### 4c. How each source plugs into a frozen store

Proposed layout (mirrors the backtest module's one-time download): `store/news/<source>/<ticker>.parquet` and
`store/social/<source>/<ticker>.parquet`, with common columns
`item_id, ticker, source, url, title, text_snippet, published_at_utc, first_seen_at_utc, known_at_utc, raw_json`.

| Source | Fetch step (run once) | Volume for 8 tickers × 4 dates | PIT field → `known_at` |
|---|---|---|---|
| GDELT DOC artlist | For each ticker query (`"Micron Technology" OR "Micron" sourcelang:english`, plus domain allow-list of finance outlets), for each decision date pull `[date-7d, date+1d]` in 1-day slices, `maxrecords=250`, sleep ≥ 5 s | ≈ 8 × 4 × 8 ≈ 256 calls ≈ 25 min. A few MB | `seendate` |
| GDELT DOC timelinetone | 1 call per ticker per date window | 32 calls | hourly bucket **end** time |
| SEC 8-K | `submissions/CIK##########.json` per ticker, then filter `form in {8-K,8-K/A}`. Optionally fetch the EX-99.1 doc for the headline | 8 calls + ≤ ~40 docs | `acceptanceDateTime` |
| Arctic Shift API | Per ticker, per date window: posts and comments in `wallstreetbets, stocks, investing, StockMarket, options` + ticker-specific subs, `title=`/`body=` company name or `$TICKER`, `limit=100`, paginate by `after` | Low hundreds of calls. Respect 429/422 and keep queries narrow | `max(created_utc, retrieved_on)` |
| Arctic Shift dumps (bulk alternative) | Download only the per-month **submissions** torrent for months 2026-0x needed, then stream-filter with PushshiftDumps scripts (subreddit + regex). Delete the raw files | Tens of GB per month (comments are larger). Do it only if the API proves too thin | same |
| Bluesky search | `searchPosts?q=<company name>&since&until&lang=en&limit=100`, paginate the cursor. Post-filter with ticker/name NER to cut noise | ~100 calls | `indexedAt` |
| Massive / AV (if a key's history covers 2026) | `ticker=` + `published_utc.gte/lte` | ≤ 25/day on AV. 5/min on Massive | `published_utc` (cross-check with GDELT `seendate` when the URL matches) |

Agents would get a `news_known_as_of(ticker, decision_ts)` bundle sorted by `known_at`, and a
`social_known_as_of(...)` bundle with counts and samples. Missing sources would be flagged `unavailable` (StockTwits, X).

---

## 5. Risks and terms

* **Scraping / unofficial APIs (avoid):** StockTwits (terms forbid it), Google News RSS bulk querying, twscrape (X
  private GraphQL API with logged-in accounts, which breaks X terms and needs accounts we can't create), snscrape (dead
  since 2023 and was scraping). Also yfinance's news (Yahoo private endpoints, current only).
* **GDELT** is free and open, but rate-limited (429 at > 1 req / 5 s). Its keyword matching produces false positives
  for ambiguous names (WMT/"Walmart" is fine; "Micron" also matches the unit of length; "SanDisk"/SNDK needs care
  after the 2025 spin-off). Coverage is skewed to outlets GDELT crawls, and some paywalled wires (Reuters, Bloomberg)
  are thin. We store only metadata. Article bodies remain publisher copyright.
* **SEC fair access:** ≤ 10 req/s, and the SEC asks for a User-Agent that **names an organisation and a contact
  email**. No registration or key is needed. **Decided (2026-11-25):** SEC fetchers read the header from the
  `SEC_USER_AGENT` env var in the main `.env` (a project alias plus contact email). Never hard-code or log it. The
  research probe used a placeholder.
* **Reddit / Arctic Shift:** this is a community-run, free service (a single maintainer, with no SLA or uptime
  guarantee). Content rights sit with Reddit and its users. Keep it internal, don't redistribute raw text in the public
  repo or demo, and honour deletions. The Reddit Data API terms also bar using content to train models.
* **Bluesky:** `createdAt` is user-controlled, so always gate on `indexedAt`. Replay/archive access now needs a token
  (that's a sign-up, so it's out of scope here).
* **Vendor sentiment drift:** AV/Massive scores can be recomputed by the vendor. Freeze them with the fetch date, or
  compute our own.
* **Unverified items** (check before relying on them): free-tier history depth for Alpha Vantage, Finnhub, Massive and
  Marketaux news. X pay-per-use full-archive pricing. Exact Jetstream replay window. Reddit's reported 2026-10-31
  cut-off for new API access requests.

---

## 6. Implementation status (2026-11-26)

These sources are now live dataflow vendors. They are routed by `verumtrade/dataflows/interface.py` and apply the
point-in-time rule above, with the cutoff set by `point_in_time_cutoff_et`, default `18:30`:

| Vendor key | Methods | Module | Known-at field |
|---|---|---|---|
| `gdelt` | `get_news`, `get_global_news`, `get_news_sentiment` (tone) | `vendors/gdelt/gdelt_vendor.py` | `seendate`. A tone bucket counts once it has closed |
| `sec_edgar` | `get_news` (8-K as company-issued news). Existing `get_recent_sec_filings` | `vendors/sec_edgar/sec_edgar_vendor.py` | `acceptanceDateTime` |
| `arctic_shift` | `get_social_posts` (new `social_data` category) | `vendors/arctic_shift/arctic_shift_vendor.py` | `created_utc`. Score is shown only if `retrieved_on` ≤ cutoff |
| `bluesky` | `get_social_posts` | `vendors/bluesky/bluesky_vendor.py` | max(`createdAt`, `indexedAt`). Likes are dropped |

* **Defaults:**
  * `tool_vendors.get_news` is `"gdelt,sec_edgar"` and `tool_vendors.get_global_news` is `"gdelt"`. These are set per
    tool because `news_data` (still `alpha_vantage`) also drives the insider tools.
  * `data_vendors.social_data` is `"arctic_shift,bluesky"`.
  * In a comma list, every listed vendor is collected. Fallback vendors (Alpha Vantage, Finnhub, OpenAI synthesis, …)
    run only when **all** listed vendors fail or come back empty. Before this change, the router also ran and merged
    every fallback vendor whenever the config listed more than one vendor.
  * GDELT market-wide news raises on an empty result so the router falls back.
* The sentiment bundle now includes a `social_posts` section. The social analyst gets `get_social_posts`.
* SEC requests use `SEC_USER_AGENT` from `.env` (or `VERUMTRADE_SEC_USER_AGENT`).
* **Arctic Shift change from §4c:** its server-side title search timed out on every query on 2026-11-26. The vendor
  instead lists each subreddit's posts newest-first and matches titles locally (short name, `$TICKER`, or the
  upper-case ticker). Busy subreddits can exhaust the page budget (`social_max_pages_per_subreddit`, default 6), so
  the output reports the share of posts that mention the ticker and how far back each subreddit was scanned.
* GDELT throttles by IP. Repeated probing kept this machine throttled for long stretches. The client spaces calls
  6 s apart and retries once after 12 s.
* Live smoke test (MU, 2026-03-25):
  * GDELT company news ✅: headlines seen 17:30–18:15 ET, all before the cutoff. Some body-text matches are noisy.
  * GDELT tone ✅: 167 hourly buckets, 94 of them with coverage.
  * SEC 8-K ✅: the earnings 8-K was accepted 2026-03-18 16:02 ET.
  * Arctic Shift ✅: 9 posts, partial coverage of r/wallstreetbets.
  * GDELT **global** news ⚠️: returned empty once, and the follow-up check was throttled, so this is unverified.
  * Bluesky ⚠️: intermittent HTTP 403 ("forbidden by administrative rules") on keyless search. Single calls succeed.

## 6b. Live-run fixes (2026-11-30)

A live check (MU as of 2026-11-27, no LLM) returned empty company news. Measured causes and fixes:

* **GDELT** answered HTTP 429 to 10 of 11 requests over 15 minutes, including after 2 and 5 minutes with no requests
  from this machine and for the market-wide query. The machine sends traffic through a VPN proxy (fake-IP DNS), so
  the throttle follows the shared exit IP, not our request pattern. A 429 takes 10–20 s to arrive. The client now
  makes one attempt (no retry), then fails fast for 10 minutes. The cooldown is stored under
  `<data_cache_dir>/polite_http/gdelt/`, so later runs skip GDELT too. Replies are cached on disk for 6 hours.
  GDELT is an extra source, not a default primary.
* **Alpha Vantage `NEWS_SENTIMENT` is a premium endpoint** for this free key, even with only `tickers=MU`.
  The old code passed its notice text on as news. Notices now raise and an empty feed returns `""`.
* **Finnhub `news-sentiment` is premium** (HTTP 403). It now raises instead of returning an error dict.
* **Router:** `None`, blank strings, empty containers and dicts with an `error` key count as empty, so the next
  vendor runs. SEC 8-K is *supplementary* for `get_news`: if only SEC answers, one fallback still supplies
  headlines. Model-synthesis vendors (`openai`, paid) are never implicit fallbacks. `none`/`off` disables a tool.
* **Defaults:** `get_news` = `finnhub,sec_edgar,gdelt`; `get_global_news` = `finnhub` (GDELT is the fallback);
  `get_news_sentiment` = `gdelt` (Alpha Vantage, Finnhub fallbacks for paid keys). With free keys on this network,
  sentiment has no working source. The tool says "unknown, not neutral" instead of raising.
* **Bluesky:** unauthenticated `api.bsky.app` serves the first search page but answers cursor pagination with
  HTTP 403 "Request forbidden by administrative rules". `public.api.bsky.app` refuses search. The PDS
  (`bsky.social`) answers `AuthMissing` without a token. The vendor now reads one page per query and labels the
  output partial. Optional login (`BLUESKY_HANDLE` + `BLUESKY_APP_PASSWORD`, an app password) uses the PDS and
  allows 3 pages. Login is untested live because no account is configured.
* **Arctic Shift:** subreddits are scanned in parallel, with 2 requests open at most (4 drew HTTP 422 "slow down")
  and starts spaced 1 s apart. `X-RateLimit-Reset` (the rate window's reset, up to 60 s) is no longer used as a
  retry wait. There is a 20 s budget per scan (`social_time_budget_seconds`), and unfinished subreddits are
  labelled partial. MU went from 69 s to about 21 s.
* **Backtest:** `plan.DATA_VENDORS["social_data"] = "none"`, and replay marks the GDELT, Arctic Shift and Bluesky
  hosts `unavailable`. A fallback to them is recorded and refused without network access. This changes the
  harness hash, so existing run sets must be resumed from their pinned code.

## 7. Suggested next steps (not done here)

1. Build a GDELT DOC + SEC 8-K fetcher into the backtest's one-time download, using the PIT columns above.
2. Run an Arctic Shift API pull for the 32 (ticker, date) pairs and judge whether volume is enough before considering dumps.
3. Read `SEC_USER_AGENT` from `.env` in the SEC fetcher (the value is already set).
4. Optionally test whether the repo's existing Massive/AV keys return 2026-03 news (a 1–2 call check, run locally without printing keys).

## Sources

* GDELT DOC 2.0: https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/ and https://blog.gdeltproject.org/doc-2-0-updates-1-5-year-searching-and-updated-mobile-interface/. About/terms: https://www.gdeltproject.org/about.html
* SEC EDGAR access & fair-access: https://www.sec.gov/os/accessing-edgar-data and https://www.sec.gov/developer
* Alpha Vantage docs: https://www.alphavantage.co/documentation/
* Tiingo News pricing: https://api.tiingo.com/products/news-api
* Marketaux pricing: https://marketaux.com/pricing
* Massive (Polygon) news API: https://massive.com/blog/new-and-improved-financial-news-api and changelog https://massive.com/changelog
* Common Crawl CC-NEWS: https://commoncrawl.org/blog/news-dataset-available
* Arctic Shift: https://github.com/ArthurHeitmann/arctic_shift (API README, download_links.md)
* Pushshift status: https://api.pushshift.io/guide
* Reddit API pricing/approval (secondary): https://data365.co/blog/reddit-api-pricing and https://apiserpent.com/blog/free-reddit-api
* StockTwits terms: https://stocktwits.com/terms
* X API pricing: https://docs.x.com/x-api/getting-started/pricing and https://techcrunch.com/2025/10/21/x-is-testing-a-pay-per-use-pricing-model-for-its-api/
* Bluesky Jetstream / Protocol Services: https://atproto.com/blog/introducing-bluesky-protocol-services and https://bsky.network/docs/jetstream-replay
