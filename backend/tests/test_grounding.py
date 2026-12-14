"""Grounding, and the prompts that have to satisfy it.

Two halves:

* **The checker.** Every violation it can raise, the retry, and the fallback.
  These paths only execute when a model gets something wrong, so without
  tests they ship unexercised and run for the first time in front of someone.

* **The prompts.** Two consistency checks that catch failures which otherwise
  present as "the assistant just doesn't work sometimes":

  - the orchestrator's vocabulary must match the catalogue exactly, or the
    model emits filter values that match nothing and searches return empty
  - every example answer in a prompt must itself pass the grounding checker,
    because a few-shot example the system would reject is actively teaching
    the model to fail
"""

from __future__ import annotations

import re

import pytest

from app.prompts import load_prompt
from app.rag import embeddings as emb
from app.rag import grounding as G
from app.schemas import (Intent, OrchestratorDecision, RetrievedPolicy,
                         RetrievedProduct, Route)
from app.services import catalog
from app.services.catalog import ProductFilters

# The three jackets a real search returns, with their real documents.
RETRIEVED_IDS = ["P-001", "P-002", "P-003"]
FILTERS = ProductFilters.from_intent(
    Intent(category="jackets", max_price=100.0, must_have=["waterproof"],
           season="winter", activity="hiking")
)


@pytest.fixture(scope="module")
def retrieved_products():
    return [
        RetrievedProduct(
            product_id=pid, score=0.6,
            source_text=emb.product_document(catalog.get_product(pid)),
        )
        for pid in RETRIEVED_IDS
    ]


@pytest.fixture(scope="module")
def retrieved_policies():
    return [
        RetrievedPolicy(
            policy_id=pid, score=0.5,
            source_text=emb.policy_document(catalog.get_policy(pid)),
        )
        for pid in ("POL-01", "POL-04", "POL-05")
    ]


# ===========================================================================
# Citations
# ===========================================================================


class TestCitations:
    def test_valid_citations_pass(self, retrieved_products, retrieved_policies):
        result = G.validate(
            "[P-002] at {{price:P-002}} suits it, returns under [POL-01].",
            products=retrieved_products, policies=retrieved_policies,
        )
        assert result.ok, result.violations
        assert result.product_ids == ["P-002"]
        assert result.policy_ids == ["POL-01"]

    def test_invented_product_rejected(self, retrieved_products):
        result = G.validate("Try [P-999].", products=retrieved_products)
        assert not result.ok
        assert any(v.kind == "invented_product" for v in result.violations)
        assert "P-999" not in result.product_ids

    def test_real_product_never_shown_is_rejected(self, retrieved_products):
        """A hallucination that happens to be about a real item.

        P-004 exists, but the model was not given it, so it cannot be
        reporting what it read.
        """
        assert catalog.product_exists("P-004")
        result = G.validate("[P-004] is excellent.", products=retrieved_products)
        assert not result.ok
        assert any(v.kind == "uncited_product" for v in result.violations)

    def test_invented_policy_rejected(self, retrieved_policies):
        result = G.validate("See [POL-99].", policies=retrieved_policies)
        assert not result.ok
        assert any(v.kind == "invented_policy" for v in result.violations)

    def test_uncited_ids_never_reach_the_sources(self, retrieved_products):
        result = G.validate("[P-999] and [P-004].", products=retrieved_products)
        assert result.sources == []


# ===========================================================================
# Prices
# ===========================================================================


class TestPrices:
    def test_placeholder_filled_from_catalogue(self, retrieved_products):
        result = G.validate("[P-002] at {{price:P-002}}.", products=retrieved_products)
        assert result.ok
        assert catalog.get_product("P-002").price_display in result.text
        assert "{{price" not in result.text

    @pytest.mark.parametrize(
        "text, reason",
        [
            ("[P-002] costs £89.99.", "its own price written out"),
            ("[P-002] is 89.99 GBP.", "same, GBP form"),
            ("[P-002] at {{price:P-002}}, like the £102.00 one.", "another product's price"),
        ],
    )
    def test_catalogue_price_written_out_is_rejected(
        self, retrieved_products, text, reason
    ):
        """A catalogue price is never grounded, wherever it appears.

        Without this the rule can be undermined by its own context: a
        findings line mentioning a price would make the model free to write
        that number in prose, which is exactly what the placeholder prevents.
        """
        result = G.validate(text, products=retrieved_products)
        assert not result.ok, reason
        assert any(v.kind == "literal_price" for v in result.violations)

    def test_competitor_price_colliding_with_a_catalogue_price_is_allowed(
        self, retrieved_products
    ):
        """A rival sells the Fellside at £89.99, which is also the Ridgeline's
        own price. Quoting P-001's market range is correct, and an earlier
        blanket "no catalogue price anywhere" rule rejected it as invented.

        Three such collisions exist across 120 market entries, so this is not
        a hypothetical.
        """
        from app.services import price_tool

        collisions = {
            str(p.price_pence) for p in catalog.all_products()
        } & {
            str(m.price_pence)
            for entries in price_tool.load_market_prices().values()
            for m in entries
        }
        assert collisions, "the fixture no longer exercises this case"

        findings = (
            "<findings>\n"
            + price_tool.describe(price_tool.check_market_price("P-001"))
            + "\n</findings>"
        )
        result = G.validate(
            "The Fellside [P-001] at {{price:P-001}} sits inside a "
            "£89.99 to £102.50 range.",
            products=retrieved_products, context_texts=[findings],
        )
        assert result.ok, result.violations

    def test_cited_products_own_price_is_still_protected(self, retrieved_products):
        """The narrowing must not weaken the rule where it matters."""
        findings = "<findings>\nmarket range £89.99 to £99.00\n</findings>"
        result = G.validate(
            "[P-002] costs £89.99.", products=retrieved_products,
            context_texts=[findings],
        )
        assert not result.ok
        assert any("you recommended" in v.detail for v in result.violations)

    def test_policy_figure_is_grounded(self, retrieved_products, retrieved_policies):
        """Quoting 4.99 GBP out of POL-05 is reading, not inventing."""
        assert "4.99 GBP" in catalog.get_policy("POL-05").body
        result = G.validate(
            "[P-002] at {{price:P-002}}. Express is 4.99 GBP [POL-05].",
            products=retrieved_products, policies=retrieved_policies,
        )
        assert result.ok, result.violations

    def test_shopper_budget_from_context_is_grounded(self, retrieved_products):
        """"over the £100 you set" echoes the shopper, and must be allowed."""
        findings = "<findings>\nshopper_budget: £100.00\n</findings>"
        result = G.validate(
            "[P-002] at {{price:P-002}} is within the £100 you set.",
            products=retrieved_products, context_texts=[findings],
        )
        assert result.ok, result.violations

    def test_figures_compare_by_value_not_spelling(self, retrieved_products):
        """'£100' and '£100.00' are the same amount written two ways."""
        findings = "<findings>\nshopper_budget: £100.00\n</findings>"
        for spelling in ("£100", "£100.00", "100.00 GBP"):
            result = G.validate(
                f"Within the {spelling} you set.",
                products=retrieved_products, context_texts=[findings],
            )
            assert result.ok, f"{spelling}: {result.violations}"

    def test_invented_figure_still_rejected(self, retrieved_products):
        findings = "<findings>\nshopper_budget: £100.00\n</findings>"
        result = G.validate(
            "[P-002] at {{price:P-002}}, down from £150.00.",
            products=retrieved_products, context_texts=[findings],
        )
        assert not result.ok
        assert any(v.kind == "literal_price" for v in result.violations)

    def test_placeholder_for_unknown_product(self, retrieved_products):
        result = G.validate("[P-002] at {{price:P-888}}.", products=retrieved_products)
        assert not result.ok
        assert any(v.kind == "unknown_price_placeholder" for v in result.violations)

    def test_unresolved_placeholder_is_caught(self, retrieved_products):
        result = G.validate("[P-002] at {{total}}.", products=retrieved_products)
        assert not result.ok
        assert any(v.kind == "unresolved_placeholder" for v in result.violations)


# ===========================================================================
# Constraints
# ===========================================================================


class TestConstraints:
    def test_over_budget_recommendation_rejected(self, retrieved_products):
        """Retrieval already filtered, so this should never fire.

        Which is exactly why it is here: it catches a model recommending
        something it saw mentioned in passing rather than in the results.
        """
        shown = retrieved_products + [
            RetrievedProduct(product_id="P-004", score=0.5,
                             source_text=emb.product_document(catalog.get_product("P-004")))
        ]
        result = G.validate(
            "[P-004] at {{price:P-004}} is the best.", products=shown, filters=FILTERS
        )
        assert not result.ok
        assert any(v.kind == "constraint_violation" for v in result.violations)
        assert "over budget by £2.00" in str(result.violations)

    def test_no_filters_means_no_constraint_violations(self, retrieved_products):
        shown = retrieved_products + [
            RetrievedProduct(product_id="P-004", score=0.5,
                             source_text=emb.product_document(catalog.get_product("P-004")))
        ]
        result = G.validate("[P-004] at {{price:P-004}}.", products=shown, filters=None)
        assert result.ok, result.violations


# ===========================================================================
# Retry and fallback
# ===========================================================================


class TestRetryAndFallback:
    def test_bad_then_good_succeeds_on_the_retry(self, retrieved_products):
        seen: list[str | None] = []

        def generate(correction: str | None) -> str:
            seen.append(correction)
            return "Try [P-999]." if correction is None else "[P-002] at {{price:P-002}}."

        result = G.ground(generate, products=retrieved_products, filters=FILTERS)
        assert result.ok
        assert result.attempts == 2
        assert seen[0] is None
        assert "P-999" in seen[1]

    def test_correction_names_the_specific_problem(self, retrieved_products):
        """"Your answer was invalid" gives a model nothing to act on."""
        seen: list[str | None] = []

        def generate(correction: str | None) -> str:
            seen.append(correction)
            return "Try [P-999] for £49.99."

        G.ground(generate, products=retrieved_products, filters=FILTERS)
        note = seen[1]
        assert "[P-999] is not a real product" in note
        assert "{{price:P-xxx}}" in note

    def test_retry_is_bounded_at_one(self, retrieved_products):
        calls = []

        def generate(correction: str | None) -> str:
            calls.append(correction)
            return "Buy [P-999]."

        result = G.ground(generate, products=retrieved_products)
        assert len(calls) == 2, "unbounded retry burns tokens silently"
        assert result.fallback_used
        assert result.text == G.DEFAULT_FALLBACK

    def test_fallback_carries_no_sources(self, retrieved_products):
        """Nothing was validated, so there is nothing to show as a chip."""
        result = G.ground(lambda _: "Buy [P-999].", products=retrieved_products)
        assert result.fallback_used
        assert result.sources == []
        assert result.product_ids == []

    def test_custom_fallback_is_used(self, retrieved_products):
        result = G.ground(
            lambda _: "[P-999]", products=retrieved_products, fallback="nope"
        )
        assert result.text == "nope"


# ===========================================================================
# Sources
# ===========================================================================


class TestSources:
    def test_chips_describe_what_they_cite(self, retrieved_products, retrieved_policies):
        result = G.validate(
            "[P-002] at {{price:P-002}}, see [POL-01].",
            products=retrieved_products, policies=retrieved_policies,
        )
        product_chip = next(s for s in result.sources if s.kind == "product")
        policy_chip = next(s for s in result.sources if s.kind == "policy")
        assert product_chip.title == catalog.get_product("P-002").name
        assert catalog.get_product("P-002").price_display in product_chip.snippet
        assert policy_chip.title == catalog.get_policy("POL-01").title
        assert policy_chip.snippet

    def test_sources_block_tags_both_kinds(self, retrieved_products, retrieved_policies):
        block = G.format_sources(retrieved_products[:1], retrieved_policies[:1])
        assert '<product id="P-001">' in block
        assert '<policy id="POL-01">' in block
        assert G.format_sources() == "<sources>\n</sources>"


# ===========================================================================
# Prompt consistency
# ===========================================================================


def _prompt_examples(prompt_name: str) -> list[str]:
    """Pull the example answers out of a prompt's <examples> section."""
    text = load_prompt(prompt_name)
    body = text.split("<examples>")[1]
    examples: list[str] = []
    current: str | None = None
    for line in body.splitlines():
        if line.strip().startswith("->"):
            if current:
                examples.append(current)
            current = line.strip()[2:].strip()
        elif current is not None and line.startswith("   ") and line.strip():
            current += " " + line.strip()
        elif current is not None:
            examples.append(current)
            current = None
    if current:
        examples.append(current)
    return examples


class TestOrchestratorPromptMatchesTheCatalogue:
    """A term the prompt offers that no product carries produces a filter
    that silently matches nothing, and a search that returns empty for no
    visible reason."""

    def test_feature_vocabulary_matches_exactly(self):
        text = load_prompt("orchestrator")
        after = text.split("will silently return nothing:")[1]
        lines = []
        for line in after.splitlines()[1:]:
            if not line.strip() or not line.startswith("    "):
                break
            lines.append(line.strip())
        in_prompt = {t.strip() for t in " ".join(lines).split(",") if t.strip()}
        in_data = {f for p in catalog.all_products() for f in p.features}
        assert in_prompt == in_data, (
            f"only in prompt: {sorted(in_prompt - in_data)}; "
            f"only in catalogue: {sorted(in_data - in_prompt)}"
        )

    def test_categories_match(self):
        text = load_prompt("orchestrator")
        listed = re.search(r"Exactly one of: (.*?)\.", text, re.S).group(1)
        assert {c.strip() for c in listed.split(",")} == set(catalog.categories())

    @pytest.mark.parametrize(
        "pattern, attribute",
        [(r"One of: (spring.*?)\.", "season"), (r"One of: (hiking.*?)\.", "activity")],
    )
    def test_tag_vocabularies_match(self, pattern, attribute):
        listed = re.search(pattern, load_prompt("orchestrator")).group(1)
        in_prompt = {x.strip() for x in listed.split(",")}
        in_data = {v for p in catalog.all_products() for v in getattr(p, attribute)}
        assert in_prompt == in_data

    def test_every_route_is_documented(self):
        text = load_prompt("orchestrator")
        assert [r.value for r in Route if f"**{r.value}**" not in text] == []

    def test_every_output_field_is_described(self):
        text = load_prompt("orchestrator")
        assert [f for f in OrchestratorDecision.model_fields if f not in text] == []


class TestPolicyPrompt:
    def test_cites_only_real_policies(self):
        mentioned = set(re.findall(r"POL-\d{2}", load_prompt("policy")))
        assert mentioned <= {p.id for p in catalog.all_policies()}

    @pytest.mark.parametrize(
        "claim, policy_id",
        [
            ("30 days", "POL-01"),
            ("4.99 GBP", "POL-05"),
            ("3 to 5 working days", "POL-04"),
            ("2 year", "POL-06"),
            ("Northern Ireland", "POL-04"),
        ],
    )
    def test_example_claims_appear_in_the_policy_they_cite(self, claim, policy_id):
        """An example containing a plausible but wrong figure teaches the
        model to produce plausible but wrong figures."""
        assert claim in load_prompt("policy")
        assert claim.lower() in catalog.get_policy(policy_id).body.lower()


class TestComparisonPrompt:
    """Its examples quote specifications. A wrong figure in a worked example
    teaches the model that inventing plausible specifications is acceptable."""

    @pytest.mark.parametrize(
        "product_id, spec_key, expected",
        [
            ("P-001", "waterproof_rating_mm", 20000),
            ("P-002", "waterproof_rating_mm", 20000),
            ("P-003", "waterproof_rating_mm", 10000),
            ("P-001", "weight_g", 445),
            ("P-002", "weight_g", 420),
            ("P-003", "weight_g", 280),
            ("P-011", "weight_g", 1180),
            ("P-013", "weight_g", 940),
        ],
    )
    def test_quoted_specifications_are_real(self, product_id, spec_key, expected):
        assert catalog.get_product(product_id).specs[spec_key] == expected

    @pytest.mark.parametrize(
        "product_id, feature, present",
        [
            ("P-001", "pit zips", True),
            ("P-002", "pit zips", False),
            ("P-003", "packable", True),
        ],
    )
    def test_quoted_features_are_real(self, product_id, feature, present):
        assert (feature in catalog.get_product(product_id).features) is present

    @pytest.mark.parametrize(
        "product_id, phrase",
        [
            ("P-011", "stiff midsole"),
            ("P-013", "Less stiff"),
            ("P-013", "quicker to break in"),
        ],
    )
    def test_quoted_prose_claims_are_real(self, product_id, phrase):
        assert phrase in catalog.get_product(product_id).description

    def test_market_claim_matches_the_price_tool(self):
        from app.services import price_tool

        assert "P-003 sits above a sample range" in load_prompt("comparison")
        assert price_tool.check_market_price("P-003").position == "above"

    def test_examples_contain_no_prices(self):
        """Comparison owns fit and trade-offs; assemble owns prices.

        Two places that can state a price is two places a literal can leak.
        """
        body = load_prompt("comparison").split("<examples>")[1]
        assert G.LITERAL_PRICE.findall(body) == []

    def test_every_example_item_has_a_trade_off(self):
        """A comparison where everything is excellent is not a comparison."""
        body = load_prompt("comparison").split("<examples>")[1]
        strengths = body.count("strengths:")
        trade_offs = body.count("trade_offs:")
        assert strengths == trade_offs, "every item needs both"
        assert trade_offs >= 5


class TestAssemblePromptExamples:
    """Every worked example must survive the checker that judges its output.

    Four of seven failed when this was first written - and the checker was
    wrong both times, rejecting the shopper's own budget and the market
    range. Finding that here beat finding it at the cutover as "the model
    keeps failing validation".
    """

    @pytest.fixture(scope="class")
    @classmethod
    def everything(cls):
        products = [
            RetrievedProduct(product_id=p.id, score=0.5,
                             source_text=emb.product_document(p))
            for p in catalog.all_products()
        ]
        policies = [
            RetrievedPolicy(policy_id=p.id, score=0.5,
                            source_text=emb.policy_document(p))
            for p in catalog.all_policies()
        ]
        findings = (
            "<findings>\nshopper_budget: £100.00 and £70.00 and £20.00\n"
            "near_miss: P-004 - over budget by £2.00\n"
            "market_check: sample range £94.99 to £99.00\n</findings>"
        )
        return products, policies, findings

    def test_examples_exist(self):
        assert len(_prompt_examples("assemble")) >= 6

    def test_every_example_is_grounded(self, everything):
        products, policies, findings = everything
        failures = []
        for i, example in enumerate(_prompt_examples("assemble"), 1):
            result = G.validate(
                example, products=products, policies=policies,
                context_texts=[findings],
            )
            if not result.ok:
                failures.append(f"example {i}: {[str(v) for v in result.violations]}")
        assert failures == [], "\n".join(failures)

    def test_no_example_writes_a_catalogue_price(self):
        catalogue = {str(p.price_pence) for p in catalog.all_products()}
        for i, example in enumerate(_prompt_examples("assemble"), 1):
            for figure in G.LITERAL_PRICE.findall(example):
                assert G._normalise_figure(figure) not in catalogue, (
                    f"example {i} writes {figure} directly; use a placeholder"
                )
