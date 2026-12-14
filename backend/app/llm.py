"""The provider seam - the only module that knows a model vendor exists.

Every agent node calls ``get_llm()`` or ``structured()``. Nothing else imports
``langchain_anthropic`` or ``anthropic``. That is what makes switching
providers an ``.env`` change instead of an edit across every node.

----------------------------------------------------------------------------
Why there is no `temperature` argument
----------------------------------------------------------------------------
Claude 5.5 models reject a non-default ``temperature`` with a 400, and 0 is
not the default. The original design specified 0 / 0.2 / 0.3 per call, which
would have failed every request.

Rather than document that and hope, the parameter simply does not exist in
this API. A mistake you cannot express is better than one you must remember
not to make. Determinism for tests comes from ``LLM_PROVIDER=stub``.

----------------------------------------------------------------------------
Why `tier` instead
----------------------------------------------------------------------------
``tier="main"`` is Sonnet (reasoning: orchestration, comparison, assembly).
``tier="fast"`` is Haiku (parsing, query rewrite, policy answers, judging).

Haiku is roughly 20x cheaper on input, so the split is worth real money - and
putting it in the call signature means each node states which it needs, in
the open, rather than inheriting a default nobody re-examines.

----------------------------------------------------------------------------
On structured output and forced tool choice
----------------------------------------------------------------------------
Claude Sonnet 5.5 and Opus 5.5 reject a forced ``tool_choice``, which is how
LangChain implements ``with_structured_output(method="function_calling")``.

The pinned langchain-anthropic (1.7.13) does not crash on this - it omits the
forced choice - but it then warns that the call "will raise an
OutputParserException if tool calls are not generated". In other words it
degrades from *guaranteed* structured output to *hoping* the model volunteers
the tool call. For an orchestrator whose every turn depends on parsing an
Intent, that is not good enough.

So ``structured()`` picks the method per model:

  * models without forced tool choice (Sonnet 5.5, Opus 5.5) -> ``json_schema``
  * models with it (Haiku 5.5)                               -> ``function_calling``

Call sites never specify a method. The seam knows, because the seam is the
only thing that knows which model is in play.
"""

from __future__ import annotations

from typing import Any, Literal, TypeVar

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from app.config import settings

Tier = Literal["main", "fast"]
StructuredMethod = Literal["function_calling", "json_schema"]
SchemaT = TypeVar("SchemaT", bound=BaseModel)

# Per the plan: 30-second timeout, 2 retries with backoff on 429 and 5xx.
# The SDK handles the backoff itself.
_REQUEST_TIMEOUT_S = 30.0
_MAX_RETRIES = 2

# Constructed chat models, keyed by (model_id, max_tokens). Building a
# ChatAnthropic opens an HTTP client, so there is no reason to do it per call.
# The stub is never cached - it needs the per-call `call_site` to choose a
# fixture.
_client_cache: dict[tuple[str, int], BaseChatModel] = {}


def model_id_for(tier: Tier) -> str:
    """Resolve a tier to a concrete model ID from configuration."""
    return settings.CLAUDE_MODEL_MAIN if tier == "main" else settings.CLAUDE_MODEL_FAST


def get_llm(
    tier: Tier = "main",
    *,
    max_tokens: int = 1024,
    call_site: str = "",
) -> BaseChatModel:
    """Return a chat model for this call.

    Args:
        tier: ``"main"`` for reasoning (Sonnet), ``"fast"`` for cheap,
            high-volume calls (Haiku).
        max_tokens: Ceiling for this call. Roughly 512 for parsing, 1500 for
            final assembly. Keep it tight - an overrun truncates mid-sentence.
        call_site: A stable name for this call, e.g. ``"orchestrator_intent"``.
            The stub keys its fixtures on it, and token logging will group by
            it. Pass it everywhere: adding it later means touching every node.

    Note there is deliberately no ``temperature`` parameter. See module docs.
    """
    if settings.LLM_PROVIDER == "stub":
        return _get_stub(call_site=call_site, tier=tier, max_tokens=max_tokens)

    if settings.LLM_PROVIDER == "anthropic":
        return _get_anthropic(tier=tier, max_tokens=max_tokens)

    # Unreachable: config.py constrains LLM_PROVIDER to a Literal, so an
    # unknown value fails at startup. Kept so a future provider cannot be
    # half-added without this raising.
    raise ValueError(f"Unknown LLM_PROVIDER: {settings.LLM_PROVIDER!r}")


def _structured_method(model: str) -> StructuredMethod:
    """Choose how to constrain output for this model.

    Models that reject a forced ``tool_choice`` cannot be *made* to call the
    output tool, so function calling becomes best-effort on them. Structured
    outputs (``json_schema``) constrain the response directly and have no such
    dependency, so they are the right choice there.

    The detection helper is private to langchain-anthropic. If a future
    version moves it, fall back to ``json_schema``: it is the stricter of the
    two, so an unnecessary use of it costs nothing but reliability.
    """
    try:
        from langchain_anthropic.chat_models import _supports_forced_tool_choice

        return "function_calling" if _supports_forced_tool_choice(model) else "json_schema"
    except Exception:  # pragma: no cover - only if the library reorganises
        return "json_schema"


def structured(
    schema: type[SchemaT],
    tier: Tier = "fast",
    *,
    max_tokens: int = 1024,
    call_site: str = "",
    method: StructuredMethod | None = None,
) -> Any:
    """Return a runnable that produces a validated instance of ``schema``.

    Defaults to ``tier="fast"`` on purpose: most structured calls in this
    project are parsing and classification, which Haiku handles well at a
    twentieth of the cost. Comparison is the one that asks for ``"main"``.

    Args:
        method: Leave as ``None``. The correct method depends on the model
            (see module docs) and is chosen here so that no call site has to
            know. Pass a value only to override deliberately in a test.
    """
    llm = get_llm(tier, max_tokens=max_tokens, call_site=call_site)
    chosen = method or _structured_method(model_id_for(tier))
    return llm.with_structured_output(schema, method=chosen)


# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------


def _get_anthropic(tier: Tier, max_tokens: int) -> BaseChatModel:
    """Build (or reuse) a real ChatAnthropic client."""
    # Imported inside the function, not at module top, so that `import
    # app.llm` works in a stub-only environment where langchain-anthropic
    # is not installed at all. Tests and CI never touch this branch.
    from langchain_anthropic import ChatAnthropic

    model = model_id_for(tier)
    key = (model, max_tokens)
    if key not in _client_cache:
        _client_cache[key] = ChatAnthropic(
            model=model,
            max_tokens=max_tokens,
            timeout=_REQUEST_TIMEOUT_S,
            max_retries=_MAX_RETRIES,
            api_key=settings.ANTHROPIC_API_KEY.get_secret_value(),
            # No temperature. No top_p. No top_k. See module docstring.
        )
    return _client_cache[key]


def _get_stub(call_site: str, tier: Tier, max_tokens: int) -> BaseChatModel:
    """Build a stub chat model that never leaves this machine."""
    try:
        from app.llm_stub import StubChatModel
    except ImportError as exc:  # pragma: no cover - only before step 7
        raise RuntimeError(
            "LLM_PROVIDER=stub but app/llm_stub.py does not exist yet.\n"
            "  It is step 7 of the build sequence. Until then, set "
            "LLM_PROVIDER=anthropic with a key in backend/.env."
        ) from exc
    return StubChatModel(call_site=call_site, tier=tier, max_tokens=max_tokens)


# ---------------------------------------------------------------------------
# Introspection - used by /api/health and the --ping check
# ---------------------------------------------------------------------------


def describe() -> dict[str, Any]:
    """Describe the active model configuration. Safe to log or serve.

    Never includes the API key itself - only whether one is present
    (design rule 7).
    """
    return {
        "provider": settings.LLM_PROVIDER,
        "model_main": settings.CLAUDE_MODEL_MAIN,
        "model_fast": settings.CLAUDE_MODEL_FAST,
        "key": settings.masked_key,
        "calls_leave_machine": not settings.is_stub,
    }


def warm_llm() -> float:
    """Pay the one-off cost of building a structured-output runnable.

    Measured at ~3 seconds on first call and ~0.1ms thereafter: LangChain and
    Pydantic building their machinery, not anything to do with a model. Left
    unwarmed, that 3 seconds lands on the shopper's first question, where the
    plan budgets under a second to the first trace event.

    Called from the CLI boot and the FastAPI startup hook, where a wait is
    already expected and visible.

    Returns the seconds spent, for the startup log.
    """
    import time as _time

    from app.schemas import OrchestratorDecision

    started = _time.perf_counter()
    structured(OrchestratorDecision, tier="fast", call_site="warmup")
    return _time.perf_counter() - started


def ping(tier: Tier = "fast") -> str:
    """Send one trivial message and return the reply.

    The cheapest possible proof that credentials, model ID and network all
    work - run it before trusting anything else.
    """
    llm = get_llm(tier, max_tokens=64, call_site="ping")
    reply = llm.invoke("Reply with exactly: pong")
    return str(reply.content).strip()


if __name__ == "__main__":  # pragma: no cover
    import json
    import sys

    info = describe()
    print(json.dumps(info, indent=2))

    if "--ping" in sys.argv:
        tier: Tier = "main" if "--main" in sys.argv else "fast"
        print(f"\npinging {model_id_for(tier)} ({tier}) ...")
        try:
            print(f"reply: {ping(tier)!r}")
        except Exception as exc:
            print(f"FAILED: {type(exc).__name__}: {exc}")
            sys.exit(1)
