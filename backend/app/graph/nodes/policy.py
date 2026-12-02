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

import re
import time

from app.graph.state import ShopState, trace_done, trace_start, trace_tool
from app.llm import get_llm
from app.prompts import load_prompt
from app.rag import retrieve
from app.schemas import PolicyAnswer, RetrievedPolicy
from app.services import catalog

AGENT = "policy"
CALL_SITE = "policy_answer"
MAX_TOKENS = 512

_POLICY_CITATION = re.compile(r"\[(POL-\d{2})\]")


# ===========================================================================
# Sources
# ===========================================================================


def format_policy_sources(policies: list[RetrievedPolicy]) -> str:
    """Wrap retrieved policies in the tagged block the prompt expects.

    The tags are not decoration. They mark a boundary: everything inside is
    reference material the model may read and cite, and nothing inside is an
    instruction it may follow. A product description or policy body is
    attacker-controlled in a real system, and this is the structural half of
    not treating it as a command - the prompt states the other half.

    NOTE: this moves to rag/grounding.py at step 22, which owns the grounding
    contract and needs the same formatting for product sources.
    """
    if not policies:
        return "<sources>\n</sources>"
    blocks = "\n".join(
        f'  <policy id="{p.policy_id}">{p.source_text}</policy>' for p in policies
    )
    return f"<sources>\n{blocks}\n</sources>"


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
    human = (
        f"{format_policy_sources(policies)}\n\n"
        f"<question>\n{question}\n</question>"
    )

    llm = get_llm("fast", max_tokens=MAX_TOKENS, call_site=CALL_SITE)
    try:
        reply = llm.invoke([("system", system), ("human", human)])
        text = str(reply.content).strip()
    except Exception as exc:
        elapsed = int((time.perf_counter() - started) * 1000)
        trace.append(
            trace_done(AGENT, "check policies", f"model call failed: {exc}", elapsed)
        )
        return {
            "policy_answers": [
                PolicyAnswer(
                    question=question,
                    answer=(
                        "I could not check the policy just now. Please try "
                        "again, or contact customer service."
                    ),
                    policy_ids=[],
                )
            ],
            "retrieved_policies": policies,
            "error": f"policy agent: {type(exc).__name__}",
            "trace": trace,
        }

    # What the model actually cited, in order of first appearance. Validation
    # against the retrieved set is grounding.py's job (step 22) - recording
    # the truth here and judging it there keeps the two separable.
    cited = list(dict.fromkeys(_POLICY_CITATION.findall(text)))
    retrieved_ids = {p.policy_id for p in policies}
    invented = [c for c in cited if c not in retrieved_ids]

    elapsed = int((time.perf_counter() - started) * 1000)
    detail = f"cited {', '.join(cited) or 'nothing'}"
    if invented:
        detail += f"; {', '.join(invented)} was not retrieved"
    trace.append(trace_done(AGENT, "check policies", detail, elapsed))

    return {
        "policy_answers": [
            PolicyAnswer(question=question, answer=text, policy_ids=cited)
        ],
        "retrieved_policies": policies,
        "trace": trace,
    }
