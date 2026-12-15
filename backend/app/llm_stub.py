"""A fake chat model: no network, no cost, no variance.

This is what makes steps 8-57 buildable offline, and it stays the test and CI
default forever after the cutover - because on Claude 5.5 you cannot set
``temperature=0``, so the stub is the *only* way a test suite is repeatable.

----------------------------------------------------------------------------
The design rule that makes it worth anything
----------------------------------------------------------------------------
**It templates on its input; it does not return canned blobs.**

The assemble stub reads the ``<sources>`` block it was handed and cites IDs
*from it*. The Intent stub actually parses the shopper's sentence. So
retrieval, filtering, citation validation, placeholder substitution and cart
maths all stay genuinely under test - only the prose is fake.

A stub returning a fixed string would make every test pass while proving
nothing, which is worse than no test at all.

----------------------------------------------------------------------------
It must also misbehave on demand
----------------------------------------------------------------------------
The grounding checker's retry path, its safe fallback, and the structured
output retry only ever execute when the model gets something wrong. With a
stub that is always correct, those paths ship untested and first run during
the demo.

So::

    with behaving_as(StubBehaviour.INVENT_PRODUCT):
        ...                      # the model now cites [P-999], which was
                                 # never retrieved. The checker must catch it.
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from enum import StrEnum
from typing import Any, Iterator, get_args, get_origin

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel

from app.schemas import (Comparison, ComparisonItem, Intent,
                         OrchestratorDecision, Route)

# ===========================================================================
# Misbehaviour switch
# ===========================================================================


class StubBehaviour(StrEnum):
    """Ways the stub can be wrong, so error paths can be tested."""

    NORMAL = "normal"
    #: Cite a product ID that was never retrieved. The grounding checker
    #: must reject it, retry once, then fall back.
    INVENT_PRODUCT = "invent_product"
    #: Same for a policy ID.
    INVENT_POLICY = "invent_policy"
    #: Write a price in prose instead of using the {{price:P-xxx}}
    #: placeholder. Violates the grounding contract; must be caught.
    LITERAL_PRICE = "literal_price"
    #: Produce structured output that fails schema validation, exercising
    #: the "retry once with the error attached" path.
    MALFORMED_STRUCTURED = "malformed_structured"
    #: Claim nothing matched, for testing the no-results answer.
    NO_MATCH = "no_match"


_behaviour: StubBehaviour = StubBehaviour.NORMAL


@contextmanager
def behaving_as(behaviour: StubBehaviour) -> Iterator[None]:
    """Temporarily make the stub misbehave in a specific way."""
    global _behaviour
    previous = _behaviour
    _behaviour = behaviour
    try:
        yield
    finally:
        _behaviour = previous


def current_behaviour() -> StubBehaviour:
    return _behaviour


# ===========================================================================
# Reading the prompt
# ===========================================================================

_PRODUCT_ID = re.compile(r"\bP-\d{3}\b")
_POLICY_ID = re.compile(r"\bPOL-\d{2}\b")

#: Feature words the catalogue uses. Matching these is what lets the stub
#: produce an Intent that actually drives retrieval.
_FEATURES = (
    "waterproof", "water-resistant", "breathable", "insulated", "windproof",
    "lightweight", "packable", "taped seams", "merino",
)
_ITEM_TYPES = {
    "jacket": "jackets", "coat": "jackets", "shell": "jackets", "fleece": "midlayers",
    "boots": "footwear", "shoes": "footwear", "trainers": "footwear",
    "socks": "accessories", "gloves": "accessories", "hat": "accessories",
    "gaiters": "accessories", "trousers": "trousers", "overtrousers": "trousers",
    "daypack": "bags", "backpack": "bags", "rucksack": "bags",
    "poles": "bags", "flask": "bags", "base layer": "midlayers", "thermal": "midlayers",
}
_SEASONS = ("winter", "summer", "autumn", "spring")
_ACTIVITIES = ("hiking", "walking", "running", "climbing", "camping")
_COLOURS = ("black", "blue", "red", "green", "grey", "navy", "orange")

_BUDGET = re.compile(
    r"(?:under|below|less than|cheaper than|max(?:imum)?|up to|within)\s*"
    r"[£$]?\s*(\d+(?:\.\d{1,2})?)",
    re.I,
)
_BARE_PRICE = re.compile(r"[£$]\s*(\d+(?:\.\d{1,2})?)")
_SIZE = re.compile(r"\bsize\s+(XS|S|M|L|XL|XXL)\b|\b(XS|S|M|L|XL|XXL)\b")
_QTY = re.compile(r"\b(\d+)\s*(?:x|of them|pairs?)\b|\b(two|three|four|five)\b", re.I)
_WORD_NUMBERS = {"two": 2, "three": 3, "four": 4, "five": 5}


def _prompt_text(messages: list[BaseMessage]) -> str:
    parts: list[str] = []
    for m in messages:
        c = m.content
        parts.append(c if isinstance(c, str) else " ".join(map(str, c)))
    return "\n".join(parts)


def _sources_block(text: str) -> str:
    """Return the <sources>...</sources> section, if present.

    Takes the LAST match, not the first. System prompts in this project
    document the sources format by showing an example block - complete with
    plausible policy ids - and taking the first match meant the stub read
    that illustration instead of the real sources, then cited policies that
    were never retrieved.

    Callers pass only the human message for the same reason.
    """
    matches = re.findall(r"<sources>(.*?)</sources>", text, re.S | re.I)
    return matches[-1] if matches else text


def _human_payload(messages: list[BaseMessage]) -> str:
    """The last human message, raw.

    Sources and context live here; the system prompt is instructions. Mixing
    them is how the stub ends up reading its own scaffolding.
    """
    for m in reversed(messages):
        if m.type == "human":
            c = m.content
            return c if isinstance(c, str) else " ".join(map(str, c))
    return _prompt_text(messages)


#: Ids come from the tag attributes - the records actually supplied - not
#: from the prose inside them.
_SUPPLIED_PRODUCT = re.compile(r'<product\s+id="(P-\d{3})"', re.I)
_SUPPLIED_POLICY = re.compile(r'<policy\s+id="(POL-\d{2})"', re.I)


def _retrieved_ids(text: str) -> tuple[list[str], list[str]]:
    """Which records were supplied, read from the tags that supplied them.

    Scanning the block's free text instead picks up cross-references written
    inside the records. POL-02's body says "handled as a return under POL-01"
    and "for hygiene reasons under POL-03", so a block containing three
    policies yielded five ids - and the stub then cited POL-01, which it had
    never been shown, and grounding correctly rejected the whole answer.

    Product descriptions can reference other products the same way.
    """
    block = _sources_block(text)
    products = list(dict.fromkeys(_SUPPLIED_PRODUCT.findall(block)))
    policies = list(dict.fromkeys(_SUPPLIED_POLICY.findall(block)))
    if products or policies:
        return products, policies
    # No tagged sources at all (a bare prompt in a test): fall back to a
    # free-text scan rather than returning nothing.
    return (
        list(dict.fromkeys(_PRODUCT_ID.findall(block))),
        list(dict.fromkeys(_POLICY_ID.findall(block))),
    )


# ===========================================================================
# Building an Intent from the shopper's own words
# ===========================================================================


def _user_text(messages: list[BaseMessage]) -> str:
    """What the shopper actually said - not the scaffolding around it.

    Nodes build a human message containing a <context> block (cart state,
    previous results, previous intent) followed by the shopper's own words in
    a <shopper_message> block. Treating all of that as "what the user said"
    makes the stub read its own scaffolding: it scraped product ids out of
    the context's last_results line and reported them as references, and
    matched the word "cart" in "cart: empty" as a request to add to the cart.

    So when the tagged block is present, that is the shopper's message.
    """
    raw = ""
    for m in reversed(messages):
        if m.type == "human":
            c = m.content
            raw = c if isinstance(c, str) else " ".join(map(str, c))
            break
    else:
        raw = _prompt_text(messages)

    match = re.search(r"<shopper_message>(.*?)</shopper_message>", raw, re.S | re.I)
    return match.group(1).strip() if match else raw


def _build_intent(messages: list[BaseMessage]) -> Intent:
    """Parse a goal heuristically.

    Not clever, and not meant to be. It only has to be good enough that the
    demo query produces a correct Intent, so everything downstream of the
    orchestrator is exercised with realistic input.
    """
    text = _user_text(messages)
    low = text.lower()

    budget: float | None = None
    if m := _BUDGET.search(text):
        budget = float(m.group(1))
    elif m := _BARE_PRICE.search(text):
        budget = float(m.group(1))

    item_type = next((k for k in _ITEM_TYPES if k in low), None)
    category = _ITEM_TYPES.get(item_type) if item_type else None

    must_have = [f for f in _FEATURES if f in low]
    # "waterproof" also matches inside "water-resistant"; prefer the explicit one
    if "water-resistant" in must_have and "waterproof" in must_have:
        must_have.remove("waterproof")

    size: str | None = None
    if m := _SIZE.search(text):
        size = (m.group(1) or m.group(2) or "").upper() or None

    qty = 1
    if m := _QTY.search(text):
        qty = int(m.group(1)) if m.group(1) else _WORD_NUMBERS.get((m.group(2) or "").lower(), 1)

    return Intent(
        item_type=item_type,
        category=category,
        max_price=budget,
        must_have=must_have,
        season=next((s for s in _SEASONS if s in low), None),
        activity=next((a for a in _ACTIVITIES if a in low), None),
        size=size,
        colour=next((c for c in _COLOURS if c in low), None),
        quantity=qty,
    )


#: Words that give a route away. Checked in order - the first match wins, so
#: more specific signals come first.
_ROUTE_SIGNALS: tuple[tuple[Route, tuple[str, ...]], ...] = (
    (Route.OUT_OF_SCOPE, ("poem", "joke", "capital of", "write me", "sing", "weather in")),
    # Checkout is matched before the policy topics on purpose. "Check out with
    # express delivery" is an instruction, not a question about delivery, and
    # with the topic words first the word "deliver" sent it to the policy agent
    # - the shopper asked to buy and got the returns policy instead. An explicit
    # action phrase is a stronger signal than a topic keyword; nobody asking
    # what the returns policy is writes "check out".
    (Route.CHECKOUT, ("check out", "checkout", "place the order", "place order",
                      "place my order", "complete the order", "confirm the order",
                      "confirm my order", "pay now")),
    (Route.POLICY_QUESTION, ("return", "refund", "exchange", "swap", "deliver",
                             "warranty", "guarantee", "price match", "postage")),
    (Route.CART_ACTION, ("add ", "put ", "basket", "cart", "buy it", "buy them",
                         "i'll take", "remove ")),
    (Route.REFINE, ("cheaper", "warmer", "lighter", "instead", "something else",
                    "in blue", "in black", "i meant", "what about")),
)


def _build_orchestrator_decision(messages: list[BaseMessage]) -> OrchestratorDecision:
    """Route a turn by reading the context block the node supplied.

    Reads the same <context> block the real model is given - cart state and
    whether a previous search exists - so the stub reaches the same route for
    the same reasons, and the whole graph is demoable offline.
    """
    text = _user_text(messages)
    prompt = _prompt_text(messages)
    low = text.lower()

    cart_empty = "cart: empty" in prompt
    has_previous = "previous_intent: none" not in prompt

    route = Route.FIND_AND_RECOMMEND
    for candidate, signals in _ROUTE_SIGNALS:
        if any(s in low for s in signals):
            route = candidate
            break

    # Two context-dependent corrections, matching the prompt's rules.
    if route is Route.REFINE and not has_previous:
        # "Something cheaper" with nothing to refine is a fresh search.
        route = Route.FIND_AND_RECOMMEND
    if route is Route.CART_ACTION and not cart_empty and (
        "buy" in low or "check" in low
    ):
        route = Route.CHECKOUT
    if route is Route.CHECKOUT and cart_empty:
        # Nothing to check out yet, so the items must be proposed first.
        route = Route.CART_ACTION

    ids = [pid for pid in _PRODUCT_ID.findall(text)]
    if ids and route is Route.FIND_AND_RECOMMEND:
        route = Route.PRODUCT_QUESTION

    return OrchestratorDecision(
        route=route,
        intent=_build_intent(messages),
        reasoning=f"stub routed to {route.value}",
        referenced_product_ids=ids,
    )


_SPEC_IN_SOURCE = re.compile(
    r'<product id="(P-\d{3})">(.*?)</product>', re.S | re.I
)
_RATING = re.compile(r"waterproof rating (\d+)")
_WEIGHT = re.compile(r"weight (\d+) g")


def _build_comparison(prompt: str) -> Comparison:
    """Rank the retrieved products, with trade-offs read from their documents.

    The generic version said "see specifications", which is precisely the
    empty disclaimer the comparison prompt forbids - so the stub could not
    satisfy the contract it exists to exercise. These trade-offs are weak
    prose, but they are *derived from the source text* and comparative, which
    is what the rule actually asks for.
    """
    block = _sources_block(prompt)
    found = _SPEC_IN_SOURCE.findall(block)
    if not found:
        products, _ = _retrieved_ids(prompt)
        found = [(pid, "") for pid in products]
    found = found[:3]

    ratings = {pid: int(m.group(1)) for pid, body in found if (m := _RATING.search(body))}
    weights = {pid: int(m.group(1)) for pid, body in found if (m := _WEIGHT.search(body))}
    heaviest = max(weights, key=weights.get) if weights else None
    least_waterproof = min(ratings, key=ratings.get) if ratings else None

    items: list[ComparisonItem] = []
    for rank, (pid, body) in enumerate(found, 1):
        strengths: list[str] = []
        if pid in ratings:
            strengths.append(f"rated {ratings[pid]}mm waterproof")
        if pid in weights and pid != heaviest:
            strengths.append(f"lighter than the alternatives at {weights[pid]}g")
        if not strengths:
            strengths.append("matches the stated requirements")

        trade_offs: list[str] = []
        if pid == least_waterproof and len(ratings) > 1:
            trade_offs.append(
                f"the lowest waterproof rating here at {ratings[pid]}mm"
            )
        if pid == heaviest and len(weights) > 1:
            trade_offs.append(f"the heaviest of these at {weights[pid]}g")
        if not trade_offs:
            trade_offs.append("fewer features than the higher-specified options")

        items.append(
            ComparisonItem(
                product_id=pid, rank=rank, strengths=strengths, trade_offs=trade_offs
            )
        )

    cited = " ".join(f"[{item.product_id}]" for item in items) or "no candidates"
    lead = items[0].product_id if items else None
    summary = (
        f"[{lead}] is the closest fit of the {len(items)} compared."
        if lead
        else f"Compared {cited}."
    )
    return Comparison(items=items, summary=summary)


# ===========================================================================
# Generic fallback for schemas added in later steps
# ===========================================================================


def _dummy_for(annotation: Any) -> Any:
    """A minimal value satisfying a type annotation."""
    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin is None:
        if annotation is str:
            return "stub"
        if annotation is bool:
            return False
        if annotation is int:
            return 1
        if annotation is float:
            return 1.0
        if isinstance(annotation, type) and issubclass(annotation, StrEnum):
            return list(annotation)[0]
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            return _auto_instance(annotation)
        return "stub"

    if origin is list:
        return []
    if origin is dict:
        return {}
    # Optional[X] / X | None / Literal[...]
    if type(None) in args:
        return None
    if all(not isinstance(a, type) for a in args):  # Literal["a","b"]
        return args[0]
    return _dummy_for(args[0])


def _auto_instance(schema: type[BaseModel]) -> BaseModel:
    """Construct *some* valid instance of a schema we have no builder for.

    Keeps the stub working as schemas are added in later steps, instead of
    needing an edit here every time.
    """
    try:
        return schema()
    except Exception:
        pass
    kwargs = {
        name: _dummy_for(field.annotation)
        for name, field in schema.model_fields.items()
        if field.is_required()
    }
    return schema(**kwargs)


# ===========================================================================
# Prose generation
# ===========================================================================


def _compose_policy_answer(prompt: str) -> str:
    """A policy-shaped answer, citing the policies actually supplied.

    Separate from the product path because the shapes differ: a policy answer
    names the governing rule and its condition, and never mentions a price.
    Falling through to the product path here produced "I could not find
    anything in the catalogue" as the answer to "can I return the socks?".
    """
    _, policies = _retrieved_ids(prompt)
    behaviour = current_behaviour()

    if not policies:
        return (
            "I do not have a policy covering that. Customer service will be "
            "able to tell you for certain."
        )

    governing = policies[0]
    answer = (
        f"That is covered by [{governing}], which applies to this item. "
        "The conditions in that policy are what decide it."
    )
    if len(policies) > 1:
        answer += f" The general rule in [{policies[1]}] also applies where it does not conflict."

    if behaviour is StubBehaviour.INVENT_POLICY:
        answer += " This is also covered by [POL-99]."
    return answer


def _compose_answer(prompt: str, call_site: str = "") -> str:
    """Write an answer citing only what the prompt actually supplied.

    Prices are written as ``{{price:P-xxx}}`` placeholders, never as numbers -
    exactly as the grounding contract demands of the real model. That means
    the server-side substitution step is exercised on every stub run.
    """
    products, policies = _retrieved_ids(prompt)
    behaviour = current_behaviour()

    # The assemble node states the route in its findings block. Two of them
    # have no sources at all, and answering those with the product path says
    # "nothing in the catalogue matched" to someone who asked for a poem.
    if "route: out_of_scope" in prompt:
        if "clarification_needed:" in prompt:
            return (
                "I did not quite follow that. What are you looking for, and "
                "is there a budget I should work to?"
            )
        return (
            "That is outside what I can help with - I'm here for the outdoor "
            "kit. Anything you are shopping for?"
        )

    # The shopper asked for something the shop does not stock. Offering the
    # nearest policy - or the nearest product - reads as not having listened.
    if "not_stocked:" in prompt:
        return (
            "We don't stock anything like that, I'm afraid - the range here "
            "is outdoor clothing, footwear and walking gear."
        )

    # A policy question supplies policies and no products. Answering it with
    # the product path would say "nothing in the catalogue matched".
    if call_site == "policy_answer" or (policies and not products):
        return _compose_policy_answer(prompt)

    if behaviour is StubBehaviour.NO_MATCH or not products:
        base = (
            "I could not find anything in the catalogue that meets all of those "
            "requirements. Relaxing the season or activity constraint would widen "
            "the search."
        )
        if policies:
            base += f" The relevant policy is [{policies[0]}]."
        return base

    top = products[0]
    lines = [
        f"Based on what is in the catalogue, [{top}] is the closest match at "
        f"{{{{price:{top}}}}}."
    ]
    if len(products) > 1:
        others = ", ".join(f"[{p}] at {{{{price:{p}}}}}" for p in products[1:3])
        lines.append(f"Also worth considering: {others}.")
    if policies:
        cited = " and ".join(f"[{p}]" for p in policies[:2])
        lines.append(f"Returns and delivery for this item are covered by {cited}.")

    answer = " ".join(lines)

    if behaviour is StubBehaviour.INVENT_PRODUCT:
        answer += " You might also like [P-999], which is excellent."
    elif behaviour is StubBehaviour.INVENT_POLICY:
        answer += " This is also covered by [POL-99]."
    elif behaviour is StubBehaviour.LITERAL_PRICE:
        answer = answer.replace(f"{{{{price:{top}}}}}", "£89.99")

    return answer


# ===========================================================================
# The model
# ===========================================================================


class StubChatModel(BaseChatModel):
    """A BaseChatModel that answers from its own input. Never calls out."""

    call_site: str = ""
    tier: str = "main"
    max_tokens: int = 1024
    #: Set by the provider seam to ``llm.record_estimated_usage``. Both the
    #: plain and the structured path report through it, because the
    #: structured path never reaches ``_generate`` - it synthesises the
    #: object directly - so a callback alone would miss most of the traffic.
    #: Typed Any to keep it out of the pydantic schema.
    usage_sink: Any = None

    def _report(self, prompt_chars: int, output_chars: int) -> None:
        if self.usage_sink is not None:
            self.usage_sink(self.call_site, self.tier, prompt_chars, output_chars)

    @property
    def _llm_type(self) -> str:
        return "stub"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"call_site": self.call_site, "tier": self.tier}

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        payload = _human_payload(messages)

        if self.call_site == "ping" or "pong" in payload.lower():
            text = "pong"
        else:
            text = _compose_answer(payload, call_site=self.call_site)

        # Token counts estimated at four characters each, the usual rough
        # figure for English. They exist so the usage ledger and the cost
        # arithmetic are exercised offline rather than first meeting real
        # numbers at the cutover; every one is tagged "estimated" and the
        # reports say so. model_name stays "stub" - a trace must never claim
        # a call that did not happen.
        prompt_chars = sum(len(str(m.content)) for m in messages)
        self._report(prompt_chars, len(text))
        message = AIMessage(
            content=text,
            response_metadata={"model_name": "stub", "call_site": self.call_site},
            usage_metadata={
                "input_tokens": prompt_chars // 4,
                "output_tokens": len(text) // 4,
                "total_tokens": (prompt_chars + len(text)) // 4,
            },
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    # ----------------------------------------------------------------------
    # Structured output
    # ----------------------------------------------------------------------

    def with_structured_output(
        self,
        schema: Any,
        *,
        include_raw: bool = False,
        method: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Return a runnable producing a validated instance of ``schema``.

        Overridden rather than going through ``bind_tools``: the stub has no
        wire format to emulate, and node code cannot tell the difference -
        it calls ``structured(...).invoke(...)`` either way.
        """

        def _invoke(messages: Any) -> Any:
            msgs = _coerce_messages(messages)
            # Charged before the behaviour check: a real malformed response
            # costs tokens too.
            self._report(
                sum(len(str(m.content)) for m in msgs),
                len(getattr(schema, "__name__", "")) + 120,
            )

            if current_behaviour() is StubBehaviour.MALFORMED_STRUCTURED:
                # Raises ValidationError, exactly as a bad real response would,
                # so the "retry once with the error attached" path runs.
                return schema(**{"__stub_invalid__": "forced failure"})

            name = getattr(schema, "__name__", "")
            if name == "Intent":
                return _build_intent(msgs)
            if name == "OrchestratorDecision":
                return _build_orchestrator_decision(msgs)
            if name == "Comparison":
                return _build_comparison(_human_payload(msgs))
            return _auto_instance(schema)

        runnable = RunnableLambda(_invoke)
        if include_raw:
            return RunnableLambda(
                lambda m: {
                    "raw": self.invoke(m),
                    "parsed": _invoke(m),
                    "parsing_error": None,
                }
            )
        return runnable


def _coerce_messages(value: Any) -> list[BaseMessage]:
    """Accept the same inputs a real chat model does.

    Node code may pass a string, a list of (role, text) tuples, or real
    message objects. The stub should not care which.
    """
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_core.prompt_values import PromptValue

    if isinstance(value, PromptValue):
        return list(value.to_messages())
    if isinstance(value, str):
        return [HumanMessage(content=value)]
    if isinstance(value, BaseMessage):
        return [value]

    out: list[BaseMessage] = []
    for item in value:
        if isinstance(item, BaseMessage):
            out.append(item)
        elif isinstance(item, tuple) and len(item) == 2:
            role, text = item
            out.append(
                SystemMessage(content=text) if role == "system" else HumanMessage(content=text)
            )
        else:
            out.append(HumanMessage(content=str(item)))
    return out
