"""The Policy agent: answers returns, delivery, warranty and payment questions.

Produces text a customer reads and acts on, so the bar is different from the
other nodes. A wrong product recommendation wastes someone's time; a wrong
returns answer costs them money.

----------------------------------------------------------------------------
Scope resolution
----------------------------------------------------------------------------
``search_policies`` is far more accurate when it knows which product the
question is about - that is what sends the socks question to POL-03 and keeps
the gloves question away from it. But shoppers rarely say "P-029".

So the node works down a ladder of decreasing precision:

1. a product the shopper named or pointed at this turn
2. a product already in their cart
3. the product just recommended
4. the category from the parsed intent
5. nothing - a general question, scored on text alone

Steps 1 to 3 give item-level ``policy_tags`` scoping. Step 4 gives
category-level scoping, which is coarser and known to be imperfect. Step 5 is
raw semantic search.
"""

from __future__ import annotations


import time

from app.graph.state import ShopState, trace_done, trace_start, trace_tool
from app.llm import get_llm
from app.prompts import load_prompt
from app.rag import grounding, retrieve
from app.schemas import PolicyAnswer
from app.services import catalog

AGENT = "policy"
CALL_SITE = "policy_answer"
MAX_TOKENS = 512

#: Shown when grounding cannot validate an answer after a retry. Deliberately
#: unhelpful about the policy itself: a wrong returns answer costs the
#: customer money, so saying nothing is the correct failure.
POLICY_FALLBACK = (
    "I can't confirm the policy on that reliably. Customer service will be "
    "able to give you a definite answer."
)


# ===========================================================================
# Scope
# ===========================================================================


def resolve_scope(state: ShopState) -> tuple[str | None, str | None, str]:
    """Decide which product or category the question is about.

    Returns ``(product_id, category, how)`` where ``how`` is a short phrase
    for the trace, so the panel can show why a given policy was considered.
    """
    referenced = state.get("referenced_product_ids") or []
    for pid in referenced:
        if catalog.product_exists(pid):
            return pid, None, f"product named this turn ({pid})"

    cart = state.get("cart")
    if cart is not None and cart.lines:
        pid = cart.lines[0].product_id
        if catalog.product_exists(pid):
            return pid, None, f"product in the cart ({pid})"

    candidates = state.get("candidates") or []
    for candidate in candidates:
        if catalog.product_exists(candidate.product_id):
            return (
                candidate.product_id,
                None,
                f"product just recommended ({candidate.product_id})",
            )

    intent = state.get("intent")
    if intent is not None and intent.category:
        return None, intent.category, f"category from the question ({intent.category})"

    return None, None, "no product context - general question"


def _question(state: ShopState) -> str:
    for message in reversed(state.get("messages") or []):
        if message.type == "human":
            content = message.content
            return content if isinstance(content, str) else " ".join(map(str, content))
    return ""


# ===========================================================================
# The node
# ===========================================================================


def policy_node(state: ShopState) -> dict:
    """Answer the policy question, grounded in retrieved policy text."""
    started = time.perf_counter()
    question = _question(state)
    product_id, category, how = resolve_scope(state)

    policies = retrieve.search_policies(
        question, category=category, product_id=product_id
    )

    trace = [
        trace_start(AGENT, "check policies"),
        trace_tool(
            AGENT,
            "search_policies",
            f"{how} -> {', '.join(p.policy_id for p in policies) or 'nothing applies'}",
        ),
    ]

    if not policies:
        elapsed = int((time.perf_counter() - started) * 1000)
        answer = PolicyAnswer(
            question=question,
            answer=(
                "I do not have a policy that covers that. Customer service "
                "will be able to tell you for certain."
            ),
            policy_ids=[],
        )
        trace.append(trace_done(AGENT, "check policies", "no applicable policy", elapsed))
        return {"policy_answers": [answer], "retrieved_policies": [], "trace": trace}

    system = load_prompt("policy")
    base_human = (
        f"{grounding.format_sources(policies=policies)}\n\n"
        f"<question>\n{question}\n</question>"
    )
    llm = get_llm("fast", max_tokens=MAX_TOKENS, call_site=CALL_SITE)
    failure: Exception | None = None

    def generate(correction: str | None) -> str:
        """One model call. ``ground`` calls this once, then again with a note."""
        nonlocal failure
        human = base_human if correction is None else f"{base_human}\n\n{correction}"
        try:
            reply = llm.invoke([("system", system), ("human", human)])
            return str(reply.content).strip()
        except Exception as exc:
            failure = exc
            # Return something that fails validation, so ground() takes the
            # fallback path rather than this becoming an unhandled crash
            # inside the graph.
            return ""

    result = grounding.ground(
        generate,
        policies=policies,
        fallback=POLICY_FALLBACK,
    )

    elapsed = int((time.perf_counter() - started) * 1000)

    if failure is not None:
        trace.append(
            trace_done(
                AGENT, "check policies", f"model call failed: {type(failure).__name__}", elapsed
            )
        )
        return {
            "policy_answers": [
                PolicyAnswer(question=question, answer=POLICY_FALLBACK, policy_ids=[])
            ],
            "retrieved_policies": policies,
            "error": f"policy agent: {type(failure).__name__}",
            "trace": trace,
        }

    detail = f"cited {', '.join(result.policy_ids) or 'nothing'}"
    if result.attempts > 1:
        detail += f" (after {result.attempts} attempts)"
    if result.fallback_used:
        detail = "grounding failed; used the safe fallback"
    for violation in result.violations:
        trace.append(trace_tool(AGENT, "grounding", str(violation)))
    trace.append(trace_done(AGENT, "check policies", detail, elapsed))

    return {
        "policy_answers": [
            PolicyAnswer(
                question=question, answer=result.text, policy_ids=result.policy_ids
            )
        ],
        "retrieved_policies": policies,
        "trace": trace,
    }
