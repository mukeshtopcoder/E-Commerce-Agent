"""Terminal chat with the assistant.

    python -m app.cli                 interactive
    python -m app.cli "a question"    one shot, then exit
    python -m app.cli --trace         start with the agent trace visible

Exists so the graph can be driven by hand, long before there is a UI. The
approval gates arrive at step 33, and reasoning about interrupt-and-resume in
a terminal is considerably easier than through a React approval card.

Nothing depends on this module. It is a tool for the person building the
thing, not part of the thing.
"""

from __future__ import annotations

import os
import sys
import time
import uuid

from app.config import settings
from app.graph.build import build_graph, describe_graph, thread_config
from app.graph.state import ShopState, initial_state
from app.llm import describe, warm_llm
from app.rag import embeddings, index
from app.schemas import format_pence
from app.services import catalog

# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

_USE_COLOUR = (
    sys.stdout.isatty()
    and os.environ.get("NO_COLOR") is None
    and os.environ.get("TERM") != "dumb"
)


def _c(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _USE_COLOUR else text


def dim(t: str) -> str:
    return _c(t, "2")


def bold(t: str) -> str:
    return _c(t, "1")


def cyan(t: str) -> str:
    return _c(t, "36")


def yellow(t: str) -> str:
    return _c(t, "33")


def wrap(text: str, width: int = 76, indent: str = "  ") -> str:
    """Wrap prose for a terminal without breaking [P-xxx] citations."""
    words, lines, current = text.split(), [], ""
    for word in words:
        if len(current) + len(word) + 1 > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return "\n".join(indent + line for line in lines)


HELP = """
  /trace          show or hide the agent trace
  /state          dump the current graph state
  /cart           show the cart
  /sources        show the last answer's sources in full
  /new            start a fresh conversation
  /help           this
  /quit           exit (or Ctrl-D)
"""


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def render_trace(events: list, since: int = 0) -> None:
    for event in events[since:]:
        tool = f"{event.tool} " if event.tool else ""
        duration = f"  {event.duration_ms}ms" if event.duration_ms else ""
        marker = {"running": "..", "done": "ok", "error": "!!"}.get(event.status, "..")
        detail = (event.detail or event.step)[:68]
        print(dim(f"   {marker} {event.agent:<12} {tool}{detail}{duration}"))


def render_answer(state: ShopState) -> None:
    recommendation = state.get("recommendation")
    if recommendation is None:
        print(yellow("   (no answer produced)"))
        return

    print()
    print(wrap(recommendation.text))

    if recommendation.fallback_used:
        print()
        print(yellow("   [grounding rejected the drafted answer; this is the fallback]"))

    if recommendation.sources:
        print()
        for source in recommendation.sources:
            label = cyan(f"{source.id:<8}")
            print(dim(f"   {label} {source.title}"))

    relaxation = state.get("relaxation")
    if relaxation is not None and relaxation.dropped:
        print()
        print(dim(f"   relaxed: {', '.join(relaxation.dropped)} (budget unchanged)"))


def render_cart(state: ShopState) -> None:
    cart = state.get("cart")
    if cart is None or cart.is_empty:
        print(dim("   cart is empty"))
        return
    for line in cart.lines:
        product = catalog.get_product(line.product_id)
        print(
            f"   {line.product_id}  {product.name[:34]:<34} "
            f"{line.size:<4} {line.colour:<7} x{line.qty}  "
            f"{format_pence(line.line_total_pence):>9}  {dim(line.source)}"
        )
    print(dim(f"   {'subtotal':>52} {format_pence(cart.subtotal_pence):>9}"))
    print(
        dim(
            f"   {'delivery (' + cart.delivery.option + ')':>52} "
            f"{format_pence(cart.delivery.fee_pence):>9}"
        )
    )
    print(bold(f"   {'TOTAL':>52} {format_pence(cart.total_pence):>9}"))


def render_state(state: ShopState) -> None:
    intent = state.get("intent")
    print(dim(f"   route       {state.get('route')}"))
    print(dim(f"   intent      {intent.model_dump(exclude_defaults=True) if intent else None}"))
    print(dim(f"   candidates  {[c.product_id for c in state.get('candidates') or []]}"))
    print(dim(f"   policies    {[p.policy_id for p in state.get('retrieved_policies') or []]}"))
    print(dim(f"   messages    {len(state.get('messages') or [])}"))
    print(dim(f"   trace       {len(state.get('trace') or [])} events"))
    print(dim(f"   approvals   {sorted((state.get('approvals') or {}))}"))


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------


def boot() -> tuple:
    """Load everything, loudly, so the one-off costs are visible."""
    print(bold("\n  Agentic E-commerce Assistant") + dim("  -  terminal"))
    print()

    started = time.perf_counter()
    products, policies = catalog.load_catalogue()
    print(dim(f"   catalogue   {products} products, {policies} policies"))

    model_started = time.perf_counter()
    embeddings.warm()
    print(dim(f"   embeddings  {settings.EMBEDDING_MODEL.split('/')[-1]} "
              f"({time.perf_counter() - model_started:.1f}s)"))

    index_started = time.perf_counter()
    sizes = index.build_indexes()
    print(dim(f"   indexes     {sizes['products']} + {sizes['policies']} vectors "
              f"({time.perf_counter() - index_started:.1f}s)"))

    llm_started = warm_llm()
    info = describe()
    provider = info["provider"]
    note = "nothing leaves this machine" if provider == "stub" else info["model_main"]
    print(dim(f"   model       {provider}  -  {note}  ({llm_started:.1f}s warm-up)"))

    graph = build_graph()
    pending = ", ".join(describe_graph()["pending_nodes"])
    print(dim(f"   graph       {' -> '.join(describe_graph()['nodes'])}"))
    print(dim(f"   not yet     {pending}"))
    print(dim(f"\n   ready in {time.perf_counter() - started:.1f}s. /help for commands.\n"))
    return graph


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------


def ask(graph, state_or_message, config) -> ShopState:
    """One turn. Returns the state after it."""
    started = time.perf_counter()
    result = graph.invoke(state_or_message, config)
    result["_elapsed_ms"] = int((time.perf_counter() - started) * 1000)
    return result


def _ping() -> int:
    """Print the active provider and prove it answers.

    The plan names one demo-day risk this guards: the cutover is a one-line
    .env change, so it is entirely possible to present canned stub answers
    while believing a real model is behind them. Nothing in the UI would look
    different. Run this before a demo - it says which provider is live, and
    makes one real call to prove the credentials work.
    """
    from app import llm

    config = llm.describe()
    print(f"  provider   {config['provider']}")
    print(f"  main       {config['model_main']}")
    print(f"  fast       {config['model_fast']}")
    print(f"  key        {config['key']}")
    print(f"  network    {'yes - calls leave this machine' if config['calls_leave_machine'] else 'no - nothing leaves this machine'}")

    started = time.perf_counter()
    try:
        reply = llm.ping()
    except Exception as exc:
        print(f"\n  FAILED: {type(exc).__name__}: {exc}")
        return 1
    elapsed = int((time.perf_counter() - started) * 1000)
    print(f"  reply      {reply!r} in {elapsed}ms")

    if config["provider"] == "stub":
        print("\n  This is the STUB. Answers are built from the input, not"
              " generated.\n  Set LLM_PROVIDER=anthropic in backend/.env for"
              " a real model.")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--ping" in argv:
        return _ping()
    show_trace = "--trace" in argv
    argv = [a for a in argv if not a.startswith("--")]
    one_shot = " ".join(argv).strip() or None

    graph = boot()
    thread_id = f"cli-{uuid.uuid4().hex[:8]}"
    config = thread_config(thread_id)
    session_id = f"s_{uuid.uuid4().hex[:8]}"
    state: ShopState | None = None
    first_turn = True

    def turn(text: str) -> None:
        nonlocal state, first_turn
        trace_before = len(state.get("trace") or []) if state else 0
        payload = (
            initial_state(session_id, text)
            if first_turn
            else {"messages": [("human", text)]}
        )
        first_turn = False
        try:
            state = ask(graph, payload, config)
        except Exception as exc:
            print(yellow(f"\n   the turn failed: {type(exc).__name__}: {exc}\n"))
            return
        if show_trace:
            print()
            render_trace(state.get("trace") or [], since=trace_before)
        render_answer(state)
        print(dim(f"\n   {state['_elapsed_ms']}ms\n"))

    if one_shot:
        print(bold(f"  you> ") + one_shot)
        turn(one_shot)
        return 0

    while True:
        try:
            text = input(bold("  you> ")).strip()
        except (EOFError, KeyboardInterrupt):
            print(dim("\n  bye\n"))
            return 0

        if not text:
            continue

        if text.startswith("/"):
            command = text[1:].split()[0].lower()
            if command in ("quit", "exit", "q"):
                print(dim("  bye\n"))
                return 0
            if command == "help":
                print(dim(HELP))
            elif command == "trace":
                show_trace = not show_trace
                print(dim(f"   trace {'on' if show_trace else 'off'}\n"))
            elif command == "state":
                render_state(state or {}) if state else print(dim("   nothing yet\n"))
                print()
            elif command == "cart":
                render_cart(state or {}) if state else print(dim("   cart is empty"))
                print()
            elif command == "sources":
                recommendation = (state or {}).get("recommendation")
                if recommendation is None or not recommendation.sources:
                    print(dim("   no sources\n"))
                else:
                    for source in recommendation.sources:
                        print(cyan(f"   {source.id}") + f"  {source.title}")
                        print(dim(f"      {source.snippet}"))
                    print()
            elif command == "new":
                thread_id = f"cli-{uuid.uuid4().hex[:8]}"
                config = thread_config(thread_id)
                session_id = f"s_{uuid.uuid4().hex[:8]}"
                state, first_turn = None, True
                print(dim(f"   new conversation ({thread_id})\n"))
            else:
                print(dim(f"   unknown command {text!r}. /help\n"))
            continue

        turn(text)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
