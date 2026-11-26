import json

import pytest

from verumtrade.backtest import fetch, plan
from verumtrade.backtest.store import FrozenStore, OverwriteRefused, RateLimiter, SecretLeak, StoreError, default_root


def put(store, content=b"one", **kw):
    return store.put("v", "e", {"a": 1}, content, pit_rule="t", **kw)


def test_overwrite_is_refused_and_supersede_keeps_the_old_blob(tmp_path):
    store = FrozenStore(tmp_path)
    first = put(store)
    assert put(store) == first  # same content is a no-op
    with pytest.raises(OverwriteRefused):
        put(store, b"two")
    second = put(store, b"two", supersede_reason="vendor correction")
    assert second["version"] == 2 and second["supersedes"] == first["sha256"]
    assert store.read(first) == b"one"
    assert FrozenStore(tmp_path).get("v", "e", {"a": 1}) == b"two"


def test_torn_manifest_line_and_tampering(tmp_path):
    store = FrozenStore(tmp_path)
    rec = put(store)
    with open(store.manifest_path, "a", encoding="utf-8") as handle:
        handle.write('{"key": "v/e/bro')
    reopened = FrozenStore(tmp_path)
    assert len(reopened.records()) == 1 and reopened.verify() == []
    (tmp_path / rec["path"]).write_bytes(__import__("gzip").compress(b"tampered"))
    assert "hash mismatch" in reopened.verify()[0]


def test_corrupt_blob_can_be_dropped_and_refetched_with_a_trace(tmp_path):
    store = FrozenStore(tmp_path)
    rec = put(store)
    (tmp_path / rec["path"]).write_bytes(b"not gzip" * 40)
    assert store.drop_unreadable() == [rec["key"]] and not store.has("v", "e", {"a": 1})
    reopened = FrozenStore(tmp_path)
    assert not reopened.has("v", "e", {"a": 1})
    put(reopened, b"again")
    assert FrozenStore(tmp_path).get("v", "e", {"a": 1}) == b"again"
    assert "tombstone" in store.manifest_path.read_text(encoding="utf-8")


def test_secrets_never_enter_the_store(tmp_path):
    store = FrozenStore(tmp_path, secrets=["supersecret123"])
    with pytest.raises(SecretLeak):
        put(store, b"url?apikey=supersecret123")
    store.put("v", "e", {"a": 1, "apikey": "supersecret123"}, b"ok", pit_rule="t")
    assert b"supersecret123" not in store.manifest_path.read_bytes()
    assert store.has("v", "e", {"a": 1})  # credentials are not part of identity either


def test_read_only_store_rejects_writes(tmp_path):
    put(FrozenStore(tmp_path))
    with pytest.raises(StoreError):
        put(FrozenStore(tmp_path, read_only=True), b"x")


def test_default_root_is_outside_worktrees(monkeypatch):
    monkeypatch.delenv("VERUMTRADE_BACKTEST_DIR", raising=False)
    assert ".claude" not in default_root().parts and default_root().parts[-2:] == ("eval_data", "backtest")


def test_rate_limiter_spaces_calls_and_stops_at_budget():
    now, slept = [0.0], []

    def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds

    limiter = RateLimiter(60, max_calls=3, sleep=sleep, clock=lambda: now[0])
    for _ in range(3):
        limiter.wait()
    assert slept == [1.0, 1.0]
    with pytest.raises(StoreError):
        limiter.wait()


def make_fetcher(tmp_path, http):
    free = {v: RateLimiter(1e9) for v in ("yfinance", "twelve_data", "finnhub", "sec", "finra", "dolthub", "alpaca")}
    return fetch.Fetcher(FrozenStore(tmp_path), {"FINNHUB_API_KEY": "k" * 20}, http=http, limiters=free, log=lambda m: None)


def test_news_fetch_bisects_full_responses_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(plan, "NEWS_START", "2026-01-01")
    monkeypatch.setattr(plan, "NEWS_END", "2026-01-08")
    calls, fail = [], {"on": True}

    def http(url, *, params=None, headers=None):
        calls.append((params["from"], params["to"]))
        if params["from"] == "2026-01-05" and fail["on"]:
            return 500, b""
        size = 250 if params["from"] == "2026-01-01" and params["to"] != "2026-01-01" else 3
        return 200, json.dumps([{"id": i, "datetime": 1767225600 + i} for i in range(size)]).encode()

    fetcher = make_fetcher(tmp_path, http)
    fetcher.news(["MU"])
    assert len(fetcher.errors) == 1 and "http" not in fetcher.errors[0].lower().replace("http 500", "")
    assert ("2026-01-01", "2026-01-01") in calls and ("2026-01-04", "2026-01-04") in calls
    fail["on"], before = False, len(calls)
    again = make_fetcher(tmp_path, http)
    again.news(["MU"])
    assert calls[before:] == [("2026-01-05", "2026-01-08")] and again.errors == []


def test_fetch_errors_do_not_expose_urls(tmp_path):
    def http(url, *, params=None, headers=None):
        raise ValueError(f"failed {url}?apikey=SECRET")

    fetcher = make_fetcher(tmp_path, http)
    fetcher.env["TWELVE_DATA_API_KEY"] = "SECRET"
    fetcher.twelve_data(["MU"])
    assert fetcher.errors and "SECRET" not in " ".join(fetcher.errors)


def test_dolthub_fetch_splits_batches_keeps_empty_answers_and_rejects_partial_ones(tmp_path):
    status = {"value": "RowLimit"}

    def http(url, *, params=None, headers=None):
        return 200, json.dumps({"query_execution_status": status["value"], "rows": [{"act_symbol": "MU", "consensus": "1"}]}).encode()

    fetcher = make_fetcher(tmp_path, http)
    fetcher._dolt("earnings", "eps_estimate", ["MU", "WMT"], "2026-03-22")
    assert fetcher.errors and not fetcher.store.records("dolthub")
    status["value"] = "Success"
    fetcher._dolt("earnings", "eps_estimate", ["MU", "WMT"], "2026-03-22")
    assert {r["params"]["symbol"]: r["meta"]["rows"] for r in fetcher.store.records("dolthub")} == {"MU": 1, "WMT": 0}


def test_finra_api_posts_filters_and_refuses_truncated_answers(tmp_path, monkeypatch):
    seen = []

    def http(url, *, params=None, headers=None, body=None):
        seen.append(body)
        return 200, json.dumps([{"settlementDate": "2026-03-13", "weekStartDate": "2026-03-02"}] * 2).encode()

    fetcher = make_fetcher(tmp_path, http)
    fetcher.short_interest(["MU"])
    assert not fetcher.errors and len(fetcher.store.records("finra")) == 4
    assert seen[0]["compareFilters"][0]["fieldValue"] == "MU" and seen[0]["dateRangeFilters"][0]["endDate"] == plan.DATA_END
    monkeypatch.setattr(fetch, "FINRA_API_LIMIT", 2)
    again = make_fetcher(tmp_path / "other", http)
    again.short_interest(["MU"])
    assert len(again.errors) == 4 and not again.store.records("finra")


def test_alpaca_option_fetch_pages_batches_and_keeps_keys_out_of_the_store(tmp_path, monkeypatch):
    from .conftest import bars as price_bars, put_history, sessions

    monkeypatch.setattr(fetch, "OPTION_BAR_BATCH", 2)
    seen = []

    def http(url, *, params=None, headers=None):
        seen.append((url, dict(params), dict(headers)))
        if "contracts" in url:
            if params["status"] == "active":
                return 200, json.dumps({"option_contracts": []}).encode()
            page = [{"symbol": f"C{i}", "type": "call"} for i in range(3)] if "page_token" not in params else [{"symbol": "C3", "type": "put"}]
            return 200, json.dumps({"option_contracts": page, "next_page_token": None if "page_token" in params else "t"}).encode()
        names = params["symbols"].split(",")
        return 200, json.dumps({"bars": {n: [{"t": "2026-03-25T04:00:00Z", "v": 1}] for n in names}}).encode()

    store = FrozenStore(tmp_path)
    put_history(store, "MU", price_bars(sessions("2026-01-02", "2026-04-30")))
    fetcher = fetch.Fetcher(store, {"ALPACA_API_KEY": "id-123456", "ALPACA_SECRET_KEY": "sec-7890"}, http=http,
                            limiters={"alpaca": RateLimiter(1e9)}, log=lambda m: None)
    fetcher._alpaca_options("MU", "2026-03-25", {"symbol": "MU", "as_of": "2026-03-25"}, {"APCA-API-KEY-ID": "id-123456", "APCA-API-SECRET-KEY": "sec-7890"})
    bars_calls = [p["symbols"] for u, p, h in seen if "bars" in u]
    assert bars_calls == ["C0,C1", "C2,C3"] and all(h["APCA-API-KEY-ID"] == "id-123456" for _, _, h in seen)
    stored = {r["endpoint"]: json.loads(store.read(r)) for r in store.records("alpaca")}
    assert len(stored["option_contracts"]["option_contracts"]) == 4 and sorted(stored["option_bars"]["bars"]) == ["C0", "C1", "C2", "C3"]
    assert all(b"sec-7890" not in store.read(r) and b"id-123456" not in store.read(r) for r in store.records())
    assert {p["expiration_date_gte"] for u, p, h in seen if "contracts" in u} == {"2026-02-23"}  # 30 days before as-of


def test_estimate_snapshot_days_are_strictly_earlier_sundays():
    assert fetch.estimate_snapshot_days("2026-03-25") == ["2026-03-15", "2026-03-22"]
    assert fetch.estimate_snapshot_days("2026-03-22")[-1] == "2026-03-15"


def test_plan_is_internally_consistent():
    assert set(plan.PILOT_TICKERS) <= {t.ticker for t in plan.TICKERS}
    assert set(plan.PILOT_DATES) <= {d.date for d in plan.DATES}
    assert plan.leakage_label("2026-03-25") == "may_leak"
    assert plan.leakage_label("2026-10-21") == "clean_after_model_build"
    assert plan.leakage_label("2026-10-21", "some-other-model") == "unknown_model_cutoff"
    specs = plan.expand(["a", "b"], ["T1", "T2"], ["d1"], 2)
    assert len(specs) == 8 and [s.arm for s in specs[:2]] == ["a", "b"]  # paired from the start
