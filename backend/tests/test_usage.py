"""The usage ledger and the cost arithmetic.

Cost reporting is the one metric with no natural check: a wrong number looks
exactly like a right one. So these tests pin the arithmetic against prices
worked out by hand, and - more importantly - pin the two honesty rules:

  * a stub figure is always marked estimated, so a guess can never be quoted
    as a bill;
  * an unpriced model makes the total None, not a quietly short sum.
"""

from __future__ import annotations

import pytest

from app import llm
from app.schemas import Intent, OrchestratorDecision


@pytest.fixture(autouse=True)
def clean_ledger():
    llm.reset_usage()
    yield
    llm.reset_usage()


# ===========================================================================
# The arithmetic
# ===========================================================================


class TestCost:
    def test_a_million_tokens_costs_the_list_price(self):
        """Sonnet 5.5 is $2 in / $10 out per million."""
        record = llm.UsageRecord(
            call_site="t", model="claude-sonnet-5-5",
            input_tokens=1_000_000, output_tokens=1_000_000,
        )
        assert record.usd == pytest.approx(12.00)

    def test_haiku_is_twenty_times_cheaper_on_input(self):
        """The whole point of the tier split - if this ratio ever breaks,
        the reason for `tier="fast"` has gone with it."""
        shape = {"call_site": "t", "input_tokens": 1_000_000, "output_tokens": 0}
        main = llm.UsageRecord(model="claude-sonnet-5-5", **shape).usd
        fast = llm.UsageRecord(model="claude-haiku-5-5", **shape).usd
        assert main / fast == pytest.approx(20.0)

    def test_an_unknown_model_is_unpriced_not_free(self):
        record = llm.UsageRecord(
            call_site="t", model="some-future-model",
            input_tokens=5000, output_tokens=5000,
        )
        assert record.usd is None, "an unpriced model must not read as free"

    def test_one_unpriced_call_makes_the_total_none(self):
        """A total that silently drops a call would understate the bill."""
        llm._ledger.add(llm.UsageRecord(
            call_site="a", model="claude-haiku-5-5",
            input_tokens=1000, output_tokens=100,
        ))
        llm._ledger.add(llm.UsageRecord(
            call_site="b", model="unknown-model",
            input_tokens=1000, output_tokens=100,
        ))
        assert llm.usage_report()["usd"] is None


# ===========================================================================
# Recording
# ===========================================================================


class TestRecording:
    def test_a_plain_call_is_recorded(self):
        llm.get_llm("fast", call_site="unit_plain").invoke("hello")
        report = llm.usage_report()
        assert report["calls"] == 1
        assert "unit_plain" in report["by_call_site"]

    def test_a_structured_call_is_recorded_too(self):
        """The stub's structured path never reaches _generate - it builds the
        object directly - so a callback alone recorded nothing for most of the
        project's traffic. It reports through the sink instead."""
        llm.structured(
            OrchestratorDecision, tier="fast", call_site="unit_structured"
        ).invoke("<shopper_message>a jacket</shopper_message>")
        assert llm.usage_report()["by_call_site"]["unit_structured"]["calls"] == 1

    def test_each_call_site_is_counted_separately(self):
        llm.structured(Intent, tier="fast", call_site="site_a").invoke("a jacket")
        llm.structured(Intent, tier="fast", call_site="site_b").invoke("some boots")
        llm.structured(Intent, tier="fast", call_site="site_b").invoke("a tent")
        sites = llm.usage_report()["by_call_site"]
        assert sites["site_a"]["calls"] == 1
        assert sites["site_b"]["calls"] == 2

    def test_the_tier_decides_which_model_is_priced(self):
        llm.structured(Intent, tier="fast", call_site="cheap").invoke("a jacket")
        llm.structured(Intent, tier="main", call_site="dear").invoke("a jacket")
        models = {r.call_site: r.model for r in llm.usage_records()}
        assert models["cheap"] == llm.model_id_for("fast")
        assert models["dear"] == llm.model_id_for("main")

    def test_reset_clears_the_ledger(self):
        llm.get_llm("fast", call_site="unit_reset").invoke("hello")
        llm.reset_usage()
        assert llm.usage_report()["calls"] == 0


# ===========================================================================
# Honesty
# ===========================================================================


class TestEveryStubFigureSaysSo:
    def test_stub_usage_is_flagged_estimated(self):
        llm.get_llm("fast", call_site="unit_estimate").invoke("hello")
        assert llm.usage_report()["estimated"] is True
        assert all(r.estimated for r in llm.usage_records())

    def test_the_stub_does_not_claim_to_be_a_real_model(self):
        """The record is priced as the model it stands in for, but the trace
        must still say `stub` - no transcript should imply a call that never
        left the machine."""
        response = llm.get_llm("fast", call_site="unit_name").invoke("hello")
        assert response.response_metadata["model_name"] == "stub"

    def test_tokens_are_estimated_from_the_prompt_not_invented(self):
        """Four characters a token: a longer prompt must cost more."""
        llm.get_llm("fast", call_site="short").invoke("hi")
        llm.get_llm("fast", call_site="long").invoke("hello " * 200)
        sites = llm.usage_report()["by_call_site"]
        assert sites["long"]["input_tokens"] > sites["short"]["input_tokens"]
