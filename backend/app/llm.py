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

import threading
from dataclasses import dataclass, field
from typing import Any, Literal, TypeVar
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.outputs import LLMResult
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
_client_cache: dict[tuple[str, int, str], BaseChatModel] = {}



# ===========================================================================
# What the calls cost
# ===========================================================================
#
# The eval harness reports cost per case, which needs two things nothing else
# in the project had: a record of every call, and a price list.
#
# Prices are USD per million tokens, (input, output), as published for the
# first-party API. They are a cached constant, deliberately: a number that
# decides what a demo is reported to cost should be reviewable in a diff, not
# fetched at runtime. Re-check it when the models change.
#
# The Haiku figures are the rate for prompts up to 100K tokens. Every prompt
# in this project is a few thousand tokens at most, so the higher long-prompt
# rate never applies - stated here so the next reader does not have to work
# out whether it was overlooked.

_PRICE_USD_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


@dataclass(frozen=True)
class UsageRecord:
    """One model call, after the fact."""

    call_site: str
    model: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    #: True when the token counts are the stub's estimate from character
    #: counts rather than a real provider report. Never silently dropped -
    #: a cost figure that mixes the two would be a fiction.
    estimated: bool = False

    @property
    def usd(self) -> float | None:
        """None for a model with no published price here, not zero.

        Zero would quietly understate a total; None makes the gap visible.
        """
        price = _PRICE_USD_PER_MTOK.get(self.model)
        if price is None:
            return None
        per_in, per_out = price
        # Cache reads are an order of magnitude cheaper and cache writes are
        # dearer than plain input, but this project sends no cache_control at
        # all, so both are always zero and are counted at the input rate
        # rather than modelled. If caching is ever added, this is the line to
        # revisit.
        billed_in = self.input_tokens + self.cache_read_tokens + self.cache_write_tokens
        return (billed_in * per_in + self.output_tokens * per_out) / 1_000_000


@dataclass
class _Ledger:
    """Thread-safe, because FastAPI serves turns on a thread pool."""

    records: list[UsageRecord] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, record: UsageRecord) -> None:
        with self.lock:
            self.records.append(record)

    def drain(self) -> list[UsageRecord]:
        with self.lock:
            taken, self.records = self.records, []
        return taken

    def snapshot(self) -> list[UsageRecord]:
        with self.lock:
            return list(self.records)


_ledger = _Ledger()


class _UsageRecorder(BaseCallbackHandler):
    """Reads usage off every finished call.

    Attached at construction rather than passed per call, so no call site has
    to remember it. The call site arrives as a tag because the real clients
    are cached and shared; ``on_llm_start`` is not overridden because
    ``on_llm_end`` already receives the tags.
    """

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        call_site, model, estimated = _read_tags(tags)
        for generation_list in response.generations:
            for generation in generation_list:
                message = getattr(generation, "message", None)
                usage = getattr(message, "usage_metadata", None)
                if not usage:
                    continue
                details = usage.get("input_token_details") or {}
                _ledger.add(
                    UsageRecord(
                        call_site=call_site,
                        # A real response knows which model served it, and
                        # that beats the tag. The stub reports "stub" on
                        # purpose, so for an estimated call the tag - the
                        # model it stands in for - is what prices it.
                        model=model if estimated else (
                            (getattr(message, "response_metadata", {}) or {}).get(
                                "model_name"
                            ) or model
                        ),
                        input_tokens=int(usage.get("input_tokens") or 0),
                        output_tokens=int(usage.get("output_tokens") or 0),
                        cache_read_tokens=int(details.get("cache_read") or 0),
                        cache_write_tokens=int(details.get("cache_creation") or 0),
                        estimated=estimated,
                    )
                )


def _read_tags(tags: list[str] | None) -> tuple[str, str, bool]:
    call_site, model, estimated = "", "unknown", False
    for tag in tags or []:
        if tag.startswith("call_site:"):
            call_site = tag.removeprefix("call_site:")
        elif tag.startswith("model:"):
            model = tag.removeprefix("model:")
        elif tag == "estimated":
            estimated = True
    return call_site, model, estimated


_recorder = _UsageRecorder()



def record_estimated_usage(
    call_site: str, tier: str, prompt_chars: int, output_chars: int
) -> None:
    """Record a stub call, estimating tokens at four characters each.

    The stub's structured path synthesises its result without ever reaching
    ``_generate``, so the callback that covers real calls would miss it. This
    is the seam's half of that: the stub reports, the seam prices it as the
    model it stands in for, and the record carries ``estimated=True`` so no
    report can pass a guess off as a bill.
    """
    _ledger.add(
        UsageRecord(
            call_site=call_site,
            model=model_id_for("fast" if tier == "fast" else "main"),
            input_tokens=prompt_chars // 4,
            output_tokens=output_chars // 4,
            estimated=True,
        )
    )


def reset_usage() -> None:
    """Forget every recorded call. Used between eval cases."""
    _ledger.drain()


def usage_records() -> list[UsageRecord]:
    return _ledger.snapshot()


def usage_report() -> dict[str, Any]:
    """Totals, by call site and in money.

    ``usd`` is None when any call had no published price, rather than a total
    that silently excludes it.
    """
    records = _ledger.snapshot()
    by_site: dict[str, dict[str, Any]] = {}
    for record in records:
        bucket = by_site.setdefault(
            record.call_site or "(unnamed)",
            {"calls": 0, "input_tokens": 0, "output_tokens": 0, "usd": 0.0},
        )
        bucket["calls"] += 1
        bucket["input_tokens"] += record.input_tokens
        bucket["output_tokens"] += record.output_tokens
        if bucket["usd"] is not None:
            cost = record.usd
            bucket["usd"] = None if cost is None else bucket["usd"] + cost

    priced = [r.usd for r in records]
    total_usd = None if any(c is None for c in priced) else sum(priced)
    return {
        "calls": len(records),
        "input_tokens": sum(r.input_tokens for r in records),
        "output_tokens": sum(r.output_tokens for r in records),
        "usd": total_usd,
        "estimated": any(r.estimated for r in records),
        "by_call_site": by_site,
    }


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
        return _get_anthropic(tier=tier, max_tokens=max_tokens, call_site=call_site)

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


def _get_anthropic(tier: Tier, max_tokens: int, call_site: str) -> BaseChatModel:
    """Build (or reuse) a real ChatAnthropic client."""
    # Imported inside the function, not at module top, so that `import
    # app.llm` works in a stub-only environment where langchain-anthropic
    # is not installed at all. Tests and CI never touch this branch.
    from langchain_anthropic import ChatAnthropic

    model = model_id_for(tier)
    # The call site is part of the key because it is baked in as a tag, which
    # is how the usage recorder knows which agent spent the money. A handful
    # of extra client objects is a cheap price for per-agent cost reporting.
    key = (model, max_tokens, call_site)
    if key not in _client_cache:
        _client_cache[key] = ChatAnthropic(
            model=model,
            max_tokens=max_tokens,
            timeout=_REQUEST_TIMEOUT_S,
            max_retries=_MAX_RETRIES,
            api_key=settings.ANTHROPIC_API_KEY.get_secret_value(),
            callbacks=[_recorder],
            tags=[f"call_site:{call_site}", f"model:{model}"],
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
    # Tagged "estimated" because the stub counts characters, not tokens. The
    # plumbing is exercised offline and every figure it produces is labelled
    # as a guess, so a stub run can never be mistaken for a billing total.
    return StubChatModel(
        call_site=call_site,
        tier=tier,
        max_tokens=max_tokens,
        usage_sink=record_estimated_usage,
    )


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
