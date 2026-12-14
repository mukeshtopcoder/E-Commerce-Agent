"""The orchestrator: decides the route, parses the goal.

Runs first on every turn. Produces one ``OrchestratorDecision`` - route and
intent together, because they are not independent: "something cheaper" is only
a refine because of what the previous intent carried.

----------------------------------------------------------------------------
Where context goes, and why it matters
----------------------------------------------------------------------------
The static prompt stays in the system message and never varies. Per-turn
context - the previous intent, what is in the cart, what the last search
returned - goes in the human message.

This is not tidiness. A system prompt that changes every turn cannot be
prompt-cached, and the stable prefix is the part worth caching once a real
model is in play.

----------------------------------------------------------------------------
Failing safely
----------------------------------------------------------------------------
Structured output can come back invalid. The handling is: retry once with the
validation error attached, then fall back.

The fallback routes to a **clarification**, not an action. If we cannot tell
what the shopper meant, asking is never wrong, whereas guessing and searching
produces a confident answer to a question nobody asked. ``error`` is set in
state so the assemble node knows to ask rather than refuse - the same route
with ``error`` unset is a genuine out-of-scope refusal.
"""

from __future__ import annotations

import re
import time

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import ValidationError

from app.graph.state import ShopState, trace_done, trace_error, trace_start, turn_reset
from app.llm import structured
from app.prompts import load_prompt
from app.schemas import Intent, OrchestratorDecision, Route
from app.services import catalog

AGENT = "orchestrator"
CALL_SITE = "orchestrator_intent"
MAX_TOKENS = 512

#: Words a shopper uses to point at a previous result by position.
#:
#: Ordinals only. Cardinals are deliberately excluded: "one" is a filler word
#: ("which one", "the seventh one") and matching it meant "add the seventh
#: one" silently resolved to the first result. "two" and "three" mean
#: quantity, not position.
_ORDINALS: dict[str, int] = {
    "first": 0, "1st": 0,
    "second": 1, "2nd": 1,
    "third": 2, "3rd": 2,
    "fourth": 3, "4th": 3,
    "fifth": 4, "5th": 4,
    "last": -1,
}
_ORDINAL_RE = re.compile(
    r"\b(" + "|".join(_ORDINALS) + r")\b(?:\s+(?:one|option|jacket|item|product))?",
    re.I,
)
_EXPLICIT_ID_RE = re.compile(r"\bP-\d{3}\b")


# ===========================================================================
# Context
# ===========================================================================


def _last_human_text(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if message.type == "human":
            content = message.content
            return content if isinstance(content, str) else " ".join(map(str, content))
    return ""


def _context_block(state: ShopState) -> str:
    """What the model needs to know beyond the shopper's words.

    Kept short: every line here is tokens on every turn, and the routing
    decisions that depend on context are few - refine needs a previous
    intent, cart_action versus checkout needs the cart count.
    """
    lines: list[str] = []

    previous = state.get("intent")
    if previous is not None and previous.model_dump(exclude_defaults=True):
        lines.append(f"previous_intent: {previous.model_dump_json(exclude_none=True)}")
    else:
        lines.append("previous_intent: none (no search has run yet)")

    cart = state.get("cart")
    if cart is not None and not cart.is_empty:
        items = ", ".join(f"{line.product_id} x{line.qty}" for line in cart.lines)
        lines.append(f"cart: {len(cart.lines)} line(s) - {items}")
    else:
        lines.append("cart: empty")

    candidates = state.get("candidates") or []
    if candidates:
        listed = ", ".join(
            f"{i}. {c.product_id} {catalog.get_product(c.product_id).name}"
            for i, c in enumerate(candidates[:5], 1)
            if catalog.product_exists(c.product_id)
        )
        lines.append(f"last_results: {listed}")
    else:
        lines.append("last_results: none")

    return "<context>\n" + "\n".join(lines) + "\n</context>"


def _resolve_references(
    user_text: str,
    model_ids: list[str],
    previous_candidates: list[str],
) -> list[str]:
    """Turn "the second one" into a real product id.

    Positional references are resolved here, in code, against the actual
    previous results. The model is told not to guess ids precisely because it
    cannot see which product was second.
    """
    # 1. An id the shopper typed themselves wins outright - if it is real.
    explicit = [
        pid for pid in _EXPLICIT_ID_RE.findall(user_text) if catalog.product_exists(pid)
    ]
    if explicit:
        return list(dict.fromkeys(explicit))

    # 2. A position the shopper used, resolved against the actual previous
    #    results. Checked before anything the model reported: "the second one"
    #    is unambiguous evidence of what they meant, and the model cannot see
    #    which product was second.
    if previous_candidates:
        for match in _ORDINAL_RE.finditer(user_text):
            position = _ORDINALS[match.group(1).lower()]
            try:
                return [previous_candidates[position]]
            except IndexError:
                # "the seventh one" out of three results. Fall through rather
                # than silently returning the wrong product.
                continue

    # 3. Ids the model reported, kept only if they exist in the catalogue.
    from_model = [pid for pid in model_ids if catalog.product_exists(pid)]
    return list(dict.fromkeys(from_model))


def _merge_refine(previous: Intent | None, fresh: Intent, route: Route) -> Intent:
    """On a refine, carry the previous intent forward under the new one.

    The prompt tells the model to return the previous intent with the change
    applied. Relying on that is fragile: restating eight fields correctly
    every turn is exactly the kind of thing a model drops one of, and the
    failure is silent. Observed with the stub, "something cheaper, in blue"
    returned only ``colour=blue`` - so the jacket, the budget, waterproof,
    winter and hiking all vanished and the search returned a neck gaiter.

    Merging in code makes it deterministic: fields the shopper actually
    changed this turn win, and everything else is inherited.

    One asymmetry, from the prompt: a refine never raises the budget. Saying
    "something cheaper" and getting more expensive results is the opposite of
    what was asked.
    """
    if route != Route.REFINE or previous is None:
        return fresh

    merged = previous.model_dump()
    for field_name, value in fresh.model_dump(exclude_defaults=True).items():
        if value in (None, [], ""):
            continue
        merged[field_name] = value

    if fresh.max_price is not None and previous.max_price is not None:
        merged["max_price"] = min(fresh.max_price, previous.max_price)

    return Intent(**merged)


# ===========================================================================
# The model call
# ===========================================================================


def _decide(messages: list[tuple[str, str]]) -> OrchestratorDecision:
    runnable = structured(
        OrchestratorDecision, tier="fast", max_tokens=MAX_TOKENS, call_site=CALL_SITE
    )
    return runnable.invoke(messages)


def _decide_with_retry(system: str, human: str) -> tuple[OrchestratorDecision | None, str | None]:
    """One attempt, one retry with the error attached, then give up.

    Bounded deliberately. An unbounded retry on a prompt the model cannot
    satisfy burns tokens silently, and on the stub it spins forever.
    """
    try:
        return _decide([("system", system), ("human", human)]), None
    except ValidationError as first_error:
        correction = (
            f"{human}\n\n<correction>\nYour previous reply did not validate:\n"
            f"{first_error}\nReturn a valid OrchestratorDecision. Use an empty "
            "Intent rather than inventing values.\n</correction>"
        )
        try:
            return _decide([("system", system), ("human", correction)]), None
        except ValidationError as second_error:
            return None, str(second_error)
    except Exception as exc:  # network, auth, anything else
        return None, f"{type(exc).__name__}: {exc}"


# ===========================================================================
# The node
# ===========================================================================


def orchestrator_node(state: ShopState) -> dict:
    """Route the turn and parse the goal.

    Returns a partial state update. Also performs the per-turn reset, since
    this node runs first: retrieval results belong to one turn, and carrying
    them forward would let a later answer cite sources retrieved for an
    earlier question.
    """
    started = time.perf_counter()
    messages = state.get("messages") or []
    user_text = _last_human_text(messages)
    previous_candidates = [c.product_id for c in (state.get("candidates") or [])]

    system = load_prompt("orchestrator")
    human = f"{_context_block(state)}\n\n<shopper_message>\n{user_text}\n</shopper_message>"

    decision, error = _decide_with_retry(system, human)
    elapsed_ms = int((time.perf_counter() - started) * 1000)

    if decision is None:
        # Ask rather than act. See module docstring.
        return {
            **turn_reset(),
            "route": Route.OUT_OF_SCOPE,
            "intent": Intent(),
            "referenced_product_ids": [],
            "error": (
                "I could not work out what you were asking for. Could you say "
                "it another way?"
            ),
            "trace": [
                trace_start(AGENT, "parse intent"),
                trace_error(AGENT, "parse intent", error or "unknown failure"),
            ],
        }

    referenced = _resolve_references(
        user_text, decision.referenced_product_ids, previous_candidates
    )
    intent = _merge_refine(state.get("intent"), decision.intent, decision.route)

    detail = decision.reasoning or f"route={decision.route.value}"
    return {
        **turn_reset(),
        "route": decision.route,
        "intent": intent,
        "referenced_product_ids": referenced,
        "trace": [
            trace_start(AGENT, "parse intent"),
            trace_done(AGENT, f"route: {decision.route.value}", detail, elapsed_ms),
        ],
    }


def route_from_state(state: ShopState) -> str:
    """Conditional-edge function: which node runs next.

    Lives here rather than in build.py so the routing table sits next to the
    thing that produces the route.
    """
    route = state.get("route")
    if route is None:
        return Route.OUT_OF_SCOPE.value
    return route.value if isinstance(route, Route) else str(route)
