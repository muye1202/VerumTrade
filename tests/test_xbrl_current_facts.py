"""SEC facts must come from the tag an issuer uses now, not one it abandoned."""

from verumtrade.research.sec_research import financial_facts_packet
from verumtrade.research.xbrl import facts_as_of

AS_OF = "2026-12-21"


def _instant(end, val, filed, form="10-Q"):
    return {"end": end, "val": val, "filed": filed, "form": form, "accn": f"a-{filed}", "fy": int(end[:4]), "fp": "Q1"}


def _span(start, end, val, filed, form="10-Q"):
    return {**_instant(end, val, filed, form), "start": start}


def _company(**concepts):
    return {"facts": {"us-gaap": {k: {"label": k, "units": {"USD": v}} for k, v in concepts.items()}}}


def test_abandoned_debt_tag_loses_to_the_current_one():
    facts = facts_as_of(
        _company(
            LongTermDebtNoncurrent=[_instant("2013-05-30", 3267e6, "2013-07-08")],
            LongTermDebtAndCapitalLeaseObligations=[_instant("2026-12-03", 4388e6, "2026-12-18")],
            LongTermDebt=[_instant("2026-09-03", 2792e6, "2026-10-09", "10-K")],
        ),
        AS_OF,
        metrics=["long_term_debt"],
    )
    assert [(f["concept"], f["value"]) for f in facts] == [("LongTermDebtAndCapitalLeaseObligations", 4388e6)]


def test_preferred_tag_wins_when_both_are_current():
    entry = [_instant("2026-09-26", 1e9, "2026-10-30")]
    facts = facts_as_of(
        _company(LongTermDebt=entry, LongTermDebtNoncurrent=entry), AS_OF, metrics=["long_term_debt"]
    )
    assert {f["concept"] for f in facts} == {"LongTermDebtNoncurrent"}


def test_later_filed_tag_does_not_change_a_past_run():
    company = _company(
        LongTermDebtNoncurrent=[_instant("2026-08-31", 1e9, "2026-10-01")],
        LongTermDebt=[_instant("2026-11-30", 2e9, "2027-01-05")],
    )
    facts = facts_as_of(company, AS_OF, metrics=["long_term_debt"])
    assert [f["value"] for f in facts] == [1e9]


def test_old_quarters_are_dropped_while_the_current_annual_value_stays():
    facts = facts_as_of(
        _company(
            Revenues=[
                _span("2014-10-01", "2014-12-31", 23e9, "2015-02-20"),
                _span("2025-01-01", "2025-12-31", 182e9, "2026-02-13", "10-K"),
            ]
        ),
        AS_OF,
        metrics=["revenue"],
    )
    assert [(f["period_type"], f["period_end"]) for f in facts] == [("annual", "2025-12-31")]


class _Client:
    def resolve_cik(self, ticker):
        return {"cik": "0000000001", "name": "Test Co"}

    def company_facts(self, cik):
        return _company(LongTermDebtNoncurrent=[_instant("2013-05-30", 3267e6, "2013-07-08")])


def test_metric_with_only_outdated_facts_is_reported_missing():
    packet = financial_facts_packet("TEST", AS_OF, client=_Client(), metrics=["long_term_debt"])
    assert packet["facts"] == []
    assert packet["missing_data"][0]["section"] == "long_term_debt"
