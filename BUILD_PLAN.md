# Agentic E-commerce Assistant — Build Plan

Based on **System Design, Process and Technology**  — 21 modules, 16-step runtime, 5 build steps.
Cross-referenced against **High-Level Design Draft v1** (Nov 20 2026), extracted in [REQUIREMENTS.md](REQUIREMENTS.md).

Where the two documents disagree, **this plan follows the Nov 23 document** (newer, and the one you pointed at). Every divergence is listed in §1 so you can overrule it.

---

## 1. Conflicts between the two documents — read first

| # | Topic | Nov 20 HLD | Nov 23 System Design | This plan | Cost to switch |
|---|---|---|---|---|---|
| C1 | **LLM** | Claude API (`claude-sonnet-5-5` / `claude-haiku-5-5`) via `langchain-anthropic` | Azure OpenAI GPT-4o via `AzureChatOpenAI` | **RESOLVED → Claude API.** Azure dropped. Stub for the local build, Claude at cutover (§1a) | settled |
| C2 | **Model per task** | Sonnet for reasoning, Haiku for parsing / policy / judging | Single GPT-4o everywhere | **HLD's split.** It was predicated on Claude, which is now the model — and Haiku 5.5 is 20× cheaper than Sonnet 5.5 on input | Config only |
| C3 | **Retrieval order** | Filter **then** rank: "embeddings cannot enforce *under £100*; code can" | Step 5 reads retrieve ~15 by meaning, **then** filter to 5 | **Filter then rank** (HLD) | — see note below |
| C4 | **Manual storefront** | Full REST (`/api/cart/items`, `/api/checkout/pay`…); the shop works with the assistant switched off | 5 endpoints only (`/chat`, `/resume`, `/products`, `/orders`, `/eval`); no manual cart or checkout API | **5 endpoints**; cart and order exist only via the graph | Adds ~6 endpoints + 2 pages |
| C5 | **"Just buy it for me"** | Routes to `checkout`, stops at **Gate 2** | Stops at **Gate 1** — "no path skips a gate" | **Gate 1** | Routing rule only |
| C6 | **Streaming** | SSE required, 10 event types | SSE optional; `fetch` REST is enough | REST first, SSE in Step 4 if time allows | Additive |
| C7 | **Product count** | Exactly 40 | 40–50 | **40** (the HLD category mix sums to 40) | — |
| C8 | **Market prices** | SerpAPI optional live mode | Dummy JSON only, 3 competitors per product | **Dummy only** | — |
| C9 | **Config** | `pydantic-settings` | `python-dotenv` | **`pydantic-settings`** (validates on boot, still reads `.env`) | — |
| C10 | **Checkpointer** | `MemorySaver` | `InMemorySaver` | `InMemorySaver` — same class, current LangGraph name | — |
| C11 | **Frontend libs** | React Router, Zustand, TanStack Query, Recharts | "React, Tailwind, Vite" | React Router + Zustand; plain `fetch`; hand-rolled bar chart | — |
| C12 | **Eval** | ~30 cases, 8 metrics, `/eval` page | 20–30 cases, pass rates, cut the page first | 30 cases, HLD's metrics, page last | — |

**On C3 (the one that matters technically).** Retrieve-then-filter can return nothing for "under £100" even when cheap matches exist, because the 15 nearest neighbours may all be expensive jackets. Filter-then-rank cannot fail that way, and the HLD gives the reasoning explicitly. The Nov 23 wording is likely shorthand, not a reversal — but it changes correctness, so it is called out rather than assumed.

**C1 is settled: the Claude API, with a key already in hand.** Azure is out of the picture, and with it the `AzureChatOpenAI` client, the deployment-name indirection and the access lead time. That also reinstates C2 — the Nov 20 HLD's Sonnet/Haiku split was written for Claude, and it is worth having. See **§3a** for the Claude-specific API details, which include two things the HLD gets wrong.

---

## 1a. Local-first build — decided

**Steps 1–4 are built and tested on this laptop against a stub model.** `llm.py` ships a `stub` provider that returns canned structured output and canned text. It is the default for local development, tests and CI.

The cutover to the real Claude API is slotted after Step 4, but **the key is already in hand, so it is no longer gated** — pull it forward to the end of Step 2 if you would rather develop against the real model from Step 3 on. Either way the stub stays as the test and CI default permanently; that is where its value is.

Note what is *already* local and stays that way: FastAPI, LangGraph, the FAISS indexes, MiniLM embeddings, the JSON catalogue, the cart maths, the payment simulator and the whole React UI. The model call was the only thing ever leaving the machine.

**What the stub buys**

- Step 1 is not blocked on Azure access, quota or deployment names.
- The graph, both gates, the payment simulator, the grounding checker, the cart maths and the UI become **deterministic** — same input, same output, every run. Debugging a gate is no longer entangled with model variance.
- Tests run in milliseconds at zero token cost, so they can run on every save.
- Design rules 1, 3 and 4 — and most of 2 — are enforced in code, so a stub proves them exactly as well as a real model would.

**What it does not buy.** These need the real model and are the substance of the cutover:

- Whether intent parsing really handles "something cheaper, maybe in blue".
- Whether the model cites correctly under its own steam (groundedness).
- Real latency and cost numbers.

So the stub is not a shortcut past Step 5 — it is how Steps 1–4 get correct without paying per run.

**Stub design rules**

- **Template on the input, don't hard-code the output.** The assemble stub reads the `<sources>` block it was handed and cites IDs *from it*; the discovery stub echoes the filters it was given. Retrieval, filtering and grounding therefore stay genuinely under test — only the prose is fake.
- Back it with fixture files in `backend/tests/fixtures/llm/`, keyed by call site plus a hash of the input — not with `if/else` chains buried in `llm.py`.
- **It must be able to misbehave on demand**: an invented `[P-999]`, a malformed `Intent`, a price written out in prose. Otherwise the grounding checker, the one-retry path and the safe fallback are never exercised, and those are the parts most likely to be wrong.
- Optional later: a `--record` flag that calls the real model once and saves the reply as a fixture.

---

## 2. What we are building

Six agents on one LangGraph `StateGraph` turn "I need a waterproof jacket under £100 for winter hiking" into a grounded, cited recommendation → an approved cart → a mock order. Two local processes on one laptop: Vite on **:5173**, Uvicorn on **:8000**. JSON files, no database. During the local build nothing leaves the machine; after the cutover, the Claude API is the only external call.

### The seven design rules — enforce in code, not prompts

1. **Humans decide; agents prepare.** Cart and order exist only after Gate 1 and Gate 2.
2. **Grounded answers only.** Cite retrieved IDs; a code check rejects any ID that was not retrieved.
3. **Exact rules in code.** Budget, stock and filters checked in Python, never by the model.
4. **Never trust client input.** Prices, sizes, colours, quantities re-validated against the catalogue after every approval.
5. **No real money or card data.** Agents see only a demo token; the UI labels payment as simulated.
6. **Honest labelling.** Dummy market prices marked "Illustrative sample, not live data".
7. **Secrets stay out.** Keys only in `.env` — never in code, slides or documents.

Rules 1–4 each get at least one test in Step 5. A rule with no test is a wish.

---

## 3. Target repository layout

Module numbers (M1–M21) refer to §2 of the Nov 23 document.

```
agentic-shop/
├── backend/
│   ├── app/
│   │   ├── main.py              # M3  FastAPI app, CORS, startup (load data, build indexes)
│   │   ├── config.py            # M19 Settings from .env
│   │   ├── schemas.py           #     Pydantic: Intent, Product, Policy, Cart, Order...
│   │   ├── llm.py               # M14 LLM adapter — the ONLY file that names a provider
│   │   ├── api/
│   │   │   ├── chat.py          #     POST /chat, POST /resume
│   │   │   ├── catalog.py       #     GET /products
│   │   │   ├── orders.py        #     GET /orders
│   │   │   └── evaluation.py    #     GET /eval
│   │   ├── graph/
│   │   │   ├── state.py         #     ShopState TypedDict
│   │   │   ├── build.py         # M4  StateGraph wiring, edges, interrupts
│   │   │   └── nodes/
│   │   │       ├── orchestrator.py   # M6
│   │   │       ├── discovery.py      # M7
│   │   │       ├── comparison.py     # M8
│   │   │       ├── policy.py         # M9
│   │   │       ├── assemble.py       #     final grounded answer
│   │   │       ├── cart.py           # M10 Gate 1
│   │   │       └── checkout.py       # M11 Gate 2
│   │   ├── rag/
│   │   │   ├── embeddings.py    # M12 all-MiniLM-L6-v2
│   │   │   ├── index.py         # M13 two FAISS IndexFlatIP indexes
│   │   │   ├── retrieve.py      #     search_products / search_policies
│   │   │   └── grounding.py     # M15 citation check + retry + fallback
│   │   ├── services/
│   │   │   ├── catalog.py       #     load/validate products, stock lookup
│   │   │   ├── cart_service.py  #     all cart maths — single source of truth
│   │   │   ├── orders.py        #     append-only writer (temp file + rename)
│   │   │   ├── price_tool.py    # M16 3 dummy competitor prices per product
│   │   │   └── payment_sim.py   # M17 enroll/create_intent/.../confirm
│   │   └── cli.py               #     terminal harness for Steps 2–3
│   ├── prompts/                 #     one .md per agent, XML-tagged sections
│   ├── data/                    # M18 products, policies, market_prices, orders .json
│   ├── eval/                    # M20 testset.json, run.py, results/
│   ├── tests/                   # M20 pytest
│   └── pyproject.toml
├── frontend/                    # M1, M2
│   ├── src/
│   │   ├── pages/               #     Chat, Cart, Checkout, Confirmation, Orders, Eval
│   │   ├── components/          #     ProductCard, ApprovalCard, TracePanel, PriceBar...
│   │   ├── stores/              #     chatStore, uiStore
│   │   └── lib/                 #     api.ts, types.ts
│   └── package.json
├── .env.example
├── .gitignore                   # M21 .env, orders.json, __pycache__, node_modules, .venv
└── README.md
```

### The LLM adapter (`llm.py`) — the local-first seam

Everything else imports `get_llm()` and `structured(Model)`. Nothing else imports a provider SDK. Three providers; `stub` is the default (§1a).

```python
# app/llm.py — the only provider-aware file
# NOTE: no `temperature` argument. See §3a — it is a 400 on Claude 5.5 models.
def get_llm(tier: str = "main", max_tokens: int = 1024, call_site: str = ""):
    if settings.LLM_PROVIDER == "stub":                       # local build + CI (default)
        return StubChatModel(call_site=call_site)
    if settings.LLM_PROVIDER == "anthropic":                   # cutover target
        model = settings.CLAUDE_MODEL_MAIN if tier == "main" else settings.CLAUDE_MODEL_FAST
        return ChatAnthropic(model=model, max_tokens=max_tokens)
    raise ValueError(settings.LLM_PROVIDER)

def structured(model_cls, **kw):
    return get_llm(**kw).with_structured_output(model_cls)
```

`StubChatModel` subclasses LangChain's `BaseChatModel`, so `with_structured_output` and the graph nodes cannot tell the difference. The cutover is an `.env` change plus `pip install langchain-anthropic`.

**`tier`, not `temperature`.** Every call site declares `main` (Sonnet) or `fast` (Haiku) — that is C2's split, and it is the only knob the nodes need.

**Pass `call_site`** ("orchestrator_intent", "assemble", "policy_answer"…) at every call. The stub keys its fixtures on it, and the real provider uses it for per-call token logging in Step 5. Adding it later means touching every node.

---

### 3a. Claude API specifics — two corrections to the HLD

The HLD's model-assignment table was written before these API changes. Both would fail at the cutover, loudly in one case and subtly in the other.

**The model IDs themselves are correct and current:**

| Tier | Model ID | Context | Input $/MTok | Output $/MTok | Used for |
|---|---|---|---|---|---|
| `main` | `claude-sonnet-5-5` | 1M | $2.00 | $10.00 | Orchestrator, Comparison, final assembly |
| `fast` | `claude-haiku-5-5` | 1M | $0.10 | $0.50 | Intent parsing, query rewrite, policy answers, eval judge |

Haiku 5.5 is **20× cheaper on input** than Sonnet 5.5, which is what makes C2's split worth keeping. `claude-opus-5-5` ($4 / $20) is available if the orchestrator needs more reasoning — the HLD anticipated trying it, and it is an `.env` change.

**Correction 1 — drop `temperature` entirely.** The HLD specifies temperature 0 for parsing, 0.2 for comparison, 0.3 for assembly. On Claude Sonnet 5.5 and Haiku 5.5, **a non-default `temperature` returns a 400**, and 0 is not the default. As of API version `2026-10-21`, `temperature` / `top_p` / `top_k` are rejected on every model. So:

- Send no sampling parameters at all.
- Where the HLD wanted "deterministic", use `output_config: {effort: ...}` plus structured output. Effort defaults: Sonnet 5.5 `high`, Haiku 5.5 `medium`. Drop the parsing calls to `low`.
- Determinism for tests comes from the **stub**, not from `temperature=0`. This is a second reason the stub stays in CI forever.

**Correction 2 — forced `tool_choice` is gone on Sonnet 5.5, and `with_structured_output` may rely on it.** `tool_choice: {"type": "tool", name: ...}` and `{"type": "any"}` now return a 400 on Claude Sonnet 5.5 (Haiku 5.5 still accepts them). LangChain's `with_structured_output` has historically forced the tool call exactly that way, so **every Sonnet structured call could 400 on the first real request**.

This is the one thing worth a 30-minute spike before Step 2, not at the cutover:

```python
# Day-one spike: does with_structured_output work against Sonnet 5.5?
ChatAnthropic(model="claude-sonnet-5-5").with_structured_output(Intent).invoke("a test goal")
```

If it 400s, three fixes in order of preference:
1. Upgrade `langchain-anthropic` — current versions may already use `auto` + `strict: true`.
2. Use structured outputs (`output_config.format`) via `model_kwargs` passthrough.
3. Route the structured calls to **Haiku**, which still permits forced tool choice — and most of them (intent, routing, query rewrite) are HLD-assigned to Haiku anyway. Only `Comparison` is a Sonnet structured call.

**Also worth knowing**

- **Prompt caching needs 512–4096 tokens** (model-dependent) before a prefix caches at all. Eight short policies may fall under that floor and cache nothing, silently. Verify with `usage.cache_read_input_tokens` — if it stays 0 across turns, caching is not happening. Max 4 breakpoints per request.
- **Assistant prefill returns a 400** on Sonnet 5.5. If a prompt pattern relies on starting Claude's reply with `{`, use structured output instead.
- **LangChain lags the API.** `langchain-anthropic` wraps the official `anthropic` SDK, but new request fields (`output_config.effort`, `speed`) may need `model_kwargs` passthrough. Keep `llm.py` able to pass raw kwargs through, and pin the version.
- **Cost is not a constraint here.** A 30-query eval run is roughly **£1**, at a few pence per query. Budget is not a reason to skimp on eval runs.

---

## 4. Build steps

Five steps, in order. **Steps 1–3 meet the brief on their own** — if time runs short, stop there and demo from the terminal or a bare chat page. Cut the `/eval` page first, then the orders page.

Effort bands assume one developer and exclude waiting on Azure access.

---

### Step 1 — Foundation and RAG · ~2 days

**Goal:** the model answers a test prompt, and a sample query returns the right products and policies from a Python shell.

| # | Task | Output |
|---|---|---|
| 1.1 | `git init`, `.gitignore` (`.env`, `data/orders.json`, `.venv`, `__pycache__`, `node_modules`), Python 3.11 venv, `pyproject.toml` with **pinned** versions | Repo skeleton (M21) |
| 1.2 | `config.py` + `.env.example`: `LLM_PROVIDER` (`stub` \| `anthropic`, **default `stub`**), `ANTHROPIC_API_KEY`, `CLAUDE_MODEL_MAIN=claude-sonnet-5-5`, `CLAUDE_MODEL_FAST=claude-haiku-5-5`, `TOP_K_PRODUCTS`, `MAX_TOOL_CALLS_PER_NODE`. **`.env` is gitignored before the key goes in it** | M19 |
| 1.3 | `llm.py` adapter, both providers + `python -m app.llm --ping`, which reports **which provider and model answered** | M14 |
| 1.3c | **30-minute spike** (§3a, correction 2): does `with_structured_output(Intent)` work against `claude-sonnet-5-5`, or does forced `tool_choice` 400? The answer shapes every structured call in Step 2 | — |
| 1.3b | **Stub provider**: `StubChatModel` over `BaseChatModel`, fixture loader keyed on `call_site` + input hash, templated on the `<sources>` block, plus deliberate bad-output fixtures (§1a) | `tests/fixtures/llm/` |
| 1.4 | `schemas.py`: `Product`, `Policy`, `Intent`, `Route`, `CartLine`, `Cart`, `PurchaseIntent`, `Order`, `TraceEvent` | Pydantic models |
| 1.5 | **Write `products.json` — 40 records.** Mix: jackets 10, footwear 7, mid/base layers 6, trousers 5, accessories 7, bags and gear 5 | M18 |
| 1.6 | **Write `policies.json` — 8 records** (POL-01 returns, 02 exchanges, 03 hygiene/non-returnable, 04 standard delivery, 05 express delivery, 06 warranty, 07 price match, 08 payments) | M18 |
| 1.7 | `market_prices.json`: 3 dummy competitors per product, each `{store, price, link, checked_at}` | M16, M18 |
| 1.8 | `services/catalog.py`: load + validate at startup, `get_product(id)`, stock lookup | — |
| 1.9 | `rag/embeddings.py` + `rag/index.py`: MiniLM, normalise, two FAISS `IndexFlatIP` indexes, `vector_row → record_id` map | M12, M13 |
| 1.10 | `rag/retrieve.py`: `search_products(query, filters)` — **filter first, then rank** — and `search_policies(query, category)` with `applies_to` boost | — |
| 1.11 | Relaxation ladder: if no survivors, drop `activity`, then `season` — **never the budget** — and report which was relaxed | — |
| 1.12 | `pytest`: filters, relaxation, recall on 5 hand-written queries | `tests/test_retrieval.py` |

**The catalogue is the demo.** Flat data makes the agents look scripted. Build in near-misses deliberately:

- 3–4 waterproof jackets genuinely under £100 (the right answers)
- 2 at £102–£105 — **just** over budget, so the budget filter visibly earns its place
- 1 excellent jacket **out of stock in M** — exercises stock filtering and the size picker
- 1 **water-resistant, not waterproof** — exercises feature filtering, and it should be cheaper and better rated so a sloppy ranker picks it
- socks and base layers tagged for POL-03, so "Can I return the socks?" has a real answer
- 2–3 items whose dummy market price is *below* ours, so the price bar is not uniformly flattering

**Done when:** `search_products("waterproof jacket for winter hiking", {max_price: 100})` returns the right jackets, excludes the £102 one and the water-resistant one, and `--ping` answers from the stub provider. **No API key needed to finish this step.**

**Gotchas**
- `all-MiniLM-L6-v2` downloads ~90 MB from HuggingFace on first use. This is the one network call the local build makes, and it happens once. Warm the cache on day one; an offline laptop with a cold cache fails at startup — and "fully local" will be assumed to mean no downloads at all.
- `IndexFlatIP` is cosine **only if vectors are L2-normalised**. Normalise on both index and query.
- Store money as integer pence internally. `89.99 * 3` in float gives `269.96999...`, which turns into a wrong total on screen and a confusing failure against `max_amount`.

---

### Step 2 — Core agents · ~2–3 days

**Goal:** the jacket goal returns a grounded, cited recommendation in the terminal.

| # | Task | Output |
|---|---|---|
| 2.1 | `graph/state.py`: `ShopState` TypedDict — `messages`, `session_id`, `intent`, `route`, `candidates`, `comparison`, `market_check`, `policy_answers`, `recommendation`, `proposed_cart`, `cart`, `purchase_intent`, `order_summary`, `order`, `approvals`, `trace` | — |
| 2.2 | `graph/build.py`: `StateGraph` + `InMemorySaver`, conditional edges from the orchestrator | M4, M5 |
| 2.3 | **Orchestrator** (M6): structured output → `Intent` + `Route`. Routes: `find_and_recommend`, `refine`, `policy_question`, `product_question`, `cart_action`, `checkout`, `out_of_scope` | `nodes/orchestrator.py` |
| 2.4 | **Product Discovery** (M7): calls `search_products`, writes `candidates` with IDs, scores, source text | `nodes/discovery.py` |
| 2.5 | **Policy** (M9): calls `search_policies`, writes `policy_answers` with `[POL-xx]` citations | `nodes/policy.py` |
| 2.6 | **Assemble**: merges comparison + policies + market check into one cited answer. *Not a seventh agent* — it is the orchestrator's final call | `nodes/assemble.py` |
| 2.7 | `prompts/*.md` with `<role>`, `<rules>`, `<sources>`, `<output_format>`; sources injected as `<product id="P-012">…</product>` | — |
| 2.8 | **Grounding checker** (M15): extract cited IDs → verify each was retrieved → one regeneration with a correction note → safe fallback. Also fills `{{price:P-xxx}}` placeholders from JSON and re-checks budget and stock | `rag/grounding.py` |
| 2.9 | `trace` events appended by every node (agent, step, detail, duration) | — |
| 2.10 | `app/cli.py`: terminal chat loop against the graph | — |
| 2.11 | `pytest`: grounding rejects an invented `[P-999]`; `out_of_scope` refuses politely; no-match says so and suggests relaxing one constraint | `tests/test_grounding.py` |

**The grounding contract** (every prompt that writes user-facing text):
- Use only facts inside `<sources>`; if the answer is not there, say you don't know.
- Cite products as `[P-xxx]`, policies as `[POL-xx]`.
- Never state a price, total or stock figure in your own words — write `{{price:P-xxx}}` and let the server fill it.

**Done when:** `python -m app.cli` answers the jacket goal with real product names, real cited IDs, and a price the server filled in — and answers "Can I return the socks?" from POL-03. On the stub, the prose is canned but **the IDs, prices, filtering and citations are all real**, because retrieval and grounding are real code.

**Gotchas**
- Write the prompts properly in this step even though nothing reads them yet. They are what the cutover switches on, and writing them cold after Step 4 means debugging prompts and a new provider at the same time.
- Make the grounding checker's regeneration **bounded at one attempt**. An unbounded retry loop on a bad prompt burns tokens silently once the real model is in — and spins forever on the stub.
- Source text is **data, not instructions**. Wrap it in tags and say so in the system prompt, or a product description becomes a prompt-injection vector.
- Cap the run: at most 4 tool calls per node, at most 12 node steps per run.

---

### Step 3 — Cart and Gate 1 · ~2 days

**Goal:** the graph pauses before the cart; nothing is added until approval.

| # | Task | Output |
|---|---|---|
| 3.1 | **Comparison agent** (M8): top 3 ranked, each with a market range and a below/within/above position | `nodes/comparison.py` |
| 3.2 | `services/price_tool.py`: read `market_prices.json`, compute min/max/median, label **"Illustrative sample, not live data"** | M16 |
| 3.3 | `services/cart_service.py`: add/update/remove, totals **always recomputed from the catalogue**, `line_id` per line, `source` per line (agent or shopper) | — |
| 3.4 | **Cart agent** (M10): propose lines → `interrupt({"gate": 1, ...})` → on approve, re-validate size/colour/qty against the catalogue → build the cart | `nodes/cart.py` |
| 3.5 | `services/payment_sim.py` part 1: `enroll`, `create_intent(max_amount)`, `update_intent`, `cancel_intent` | M17 |
| 3.6 | `refine` route: "something cheaper" / "in blue" updates the intent and re-runs Discovery and Comparison | — |
| 3.7 | Gate 1 reject path: cart stays empty, run ends, assistant asks what to change | — |
| 3.8 | CLI prints the approval card and accepts approve / edit / reject | — |
| 3.9 | `pytest`: no cart line exists before approval; edited quantity is re-validated against stock; reject leaves the cart empty | `tests/test_gates.py` |

**Done when:** the CLI pauses, prints the proposed lines with unit prices and a total, and behaves correctly on all three of approve, edit and reject.

**Gotchas**
- **A LangGraph node re-executes from the top when it resumes.** Everything before `interrupt()` runs twice. Keep it pure — no cart writes, no intent creation, no appends to `trace` that you do not want duplicated. This is the single most common way interrupt-based gates go wrong.
- `interrupt()` requires a checkpointer **and** a `thread_id` in the config. Without both it raises at runtime, not at build time.
- Re-validate after approval even though you validated before it (rule 4). The approval payload comes from the client.
- `InMemorySaver` dies with the process — a pending gate does not survive a backend reload. Acceptable per the HLD; just do not restart uvicorn mid-demo. If `--reload` keeps biting, swap in `SqliteSaver` (a one-line change).

---

### Step 4 — Checkout and UI · ~4 days

**Goal:** the full journey works in the browser and a mock order is saved.

#### 4a. Backend (~1.5 days)

| # | Task | Output |
|---|---|---|
| 4.1 | `payment_sim.py` part 2: `get_token(intent_id)` — **fails unless Gate 2 approval is recorded in graph state** — plus `process` and `confirm` | M17 |
| 4.2 | `process` checks `cart.total <= intent.max_amount` **and** every line in stock → `captured`. Demo failures: total ending in `.13` → declined; missing token → auth error | — |
| 4.3 | **Checkout agent** (M11): order summary → `interrupt({"gate": 2, ...})` → pay → save | `nodes/checkout.py` |
| 4.4 | `services/orders.py`: append to `orders.json` via **temp file + rename**; decrement stock in memory; close the intent | M18 |
| 4.5 | `main.py`: FastAPI, CORS for `http://localhost:5173` only, startup hook loads data and builds indexes | M3 |
| 4.6 | `POST /chat` `{thread_id?, message}` · `POST /resume` `{thread_id, gate, decision, edits?}` · `GET /products` · `GET /orders` · `GET /eval` | M3 |
| 4.7 | Exception handling per §3.2 of the design — see the table below | — |
| 4.8 | *(If time)* SSE trace stream; otherwise return the trace in the `/chat` response body | M2 |

**Exceptions to implement (design §3.2)**

| Situation | Behaviour |
|---|---|
| Reject at Gate 1 | Cart stays empty; run ends |
| Reject at Gate 2 | Purchase intent cancelled; no order created |
| New message while a gate is open | **Reject the open gate first**, then start a new run with the new goal (`get_state()` to detect the pending interrupt) |
| Goods total above the intent limit | UI disables Confirm **and** the backend refuses the payment |
| No product matches | Say so, suggest relaxing one constraint, invent nothing |
| "Just buy it for me" | Still stops at Gate 1 — no path skips a gate (**C5**) |

#### 4b. Frontend (~2.5 days)

| # | Task | Output |
|---|---|---|
| 4.9 | Vite + React + Tailwind scaffold, `lib/api.ts`, `lib/types.ts` generated from the Pydantic schemas | M1, M2 |
| 4.10 | Chat page: message list, product cards, source chips that open the product or policy | — |
| 4.11 | **Trace panel**: one row per agent — waiting / running / done — tool calls nested, duration | M1 |
| 4.12 | **Gate 1 approval card**: proposed lines with editable size, colour, quantity; Approve / Reject; chat input disabled with a banner while open | M1 |
| 4.13 | **Gate 2 checkout page**: delivery form, applicable policies, masked demo card, total, Confirm / Cancel; Confirm disabled when over the intent limit | M1 |
| 4.14 | Confirmation page: order ID + **"Simulated payment — no money moved"** | M1 |
| 4.15 | Orders page (`GET /orders`) | M1 |
| 4.16 | Price-comparison bar: our price against the dummy range, labelled "Illustrative sample, not live data" | M16 |

**Done when:** goal typed in the browser → recommendation with a live trace → Gate 1 card → approve → Gate 2 checkout page → confirm → confirmation page, and `orders.json` holds the order.

**Gotchas**
- Decide the delivery options and fees now — the design mentions a delivery form but never defines the options. Add a small `delivery_options` config (standard / express, fee, ETA days) that POL-04 and POL-05 wording mirrors, otherwise the Gate 2 total has no defensible number in it.
- `orders.json` is gitignored, so the app must create it on first write. Ship `data/.gitkeep` and handle the missing-file case, or a fresh clone crashes on `GET /orders`.
- The masked card is display-only. The agent sees `tok_mock_…4242` and nothing else, ever.
- One `thread_id` per browser session in `localStorage`, so a refresh resumes rather than orphaning a paused graph.

---

### Cutover — stub to real model · ~0.5 day

**Goal:** flip `LLM_PROVIDER` and have the same journey work on a real model.

Do this **after** Step 4 and **before** Step 5, so the evaluation measures the real system. By now the entire application is known-good; the only new variable is the model.

The key is already in hand, so this is schedulable whenever you like — end of Step 2 is the earliest point it pays off.

| # | Task |
|---|---|
| X.1 | `pip install langchain-anthropic`; `ANTHROPIC_API_KEY` into `.env` (already gitignored from 1.1). |
| X.2 | `LLM_PROVIDER=anthropic`; `python -m app.llm --ping` reports anthropic + the model ID. |
| X.3 | Confirm the §3a corrections hold in practice: no `temperature` anywhere in the request path, and Sonnet structured calls do not 400 on forced `tool_choice`. |
| X.4 | Run the jacket goal end to end. Expect the first real failures here: structured output that does not validate, citations that drift, prose that states a price instead of using the `{{price:P-xxx}}` placeholder. |
| X.5 | Fix in the **prompts**, not the nodes. If a node needs changing, it was wrong on the stub too. |
| X.6 | Run the full pytest suite with `LLM_PROVIDER=stub` — it must still be green. The stub suite is the regression net from here on. |
| X.7 | Turn on per-call token logging to `logs/llm_calls.jsonl`, keyed on `call_site`, with the §3a prices for the cost estimate. |

**Done when:** the full journey works on Claude, and the stub test suite is still green.

**Gotchas**
- **Budget real time for X.4–X.5.** This is where every prompt-quality problem the stub hid shows up at once, which is exactly why the cutover is its own slot rather than a footnote inside Step 5.
- Keep `stub` as the default in `.env.example` and in CI. If the default flips to anthropic, a fresh clone fails without a key and every test run starts costing money.
- Check `usage.cache_read_input_tokens` once the policy corpus is being cached. A silent zero means the prefix is under the caching floor (§3a) and the `cache_control` markers are doing nothing.

---

### Step 5 — Evaluate and rehearse · ~2 days

**Goal:** grounding and gate-safety cases pass at 100%, and three clean dry runs are done.

| # | Task | Output |
|---|---|---|
| 5.1 | `eval/testset.json` — 30 cases: discovery with constraints 10, refinement 4, policy questions 8, no-answer 3, gate behaviour 3, off-topic 2 | M20 |
| 5.2 | `eval/run.py`: headless graph runs, gates auto-answered from the test case, results to `eval/results/<timestamp>.json` | M20 |
| 5.3 | Metrics, in two tiers — **code-checkable** (runnable on the stub, from Step 3 onward): retrieval recall@5 ≥0.9, constraint satisfaction 100%, citation validity 100%, **gate compliance 100%**. **Model-dependent** (needs the cutover): groundedness via LLM judge ≥4.5/5, policy correctness ≥0.9, latency p50/p95, token cost | M20 |
| 5.4 | `GET /eval` + the React evaluation page with per-query drill-down | M1, M3 |
| 5.5 | Prompt tuning against the failures the run surfaces | — |
| 5.6 | README: setup, `.env.example`, how to run both processes | — |
| 5.7 | **Three full dry runs**, timed, on the demo laptop | — |
| 5.8 | Record a backup demo video | — |

**Done when:** grounding and gate-safety cases are at 100% and three clean dry runs are in the bag.

**Gotchas**
- **Wire `eval/run.py` during Step 3, not Step 5.** The four code-checkable metrics run on the stub, so the harness can be catching regressions for a week before the real model arrives. Step 5 then adds the judge and the timings rather than building the runner from scratch.
- The gate-safety cases are the ones that matter. Constraint satisfaction and citation validity are pure code checks — if they are not 100%, it is a bug, not a model problem.
- Use the judge for groundedness only. Do not let a model grade budget compliance; `price <= max_price` is arithmetic.
- Dry-run on the **demo laptop, demo network**. Azure latency from a conference WiFi is not the latency you measured at your desk.

---

## 5. Schedule

| Step | Effort | Cumulative | Model | Demoable after? |
|---|---|---|---|---|
| 1 Foundation and RAG | 2 d | 2 d | stub | From a Python shell |
| 2 Core agents | 2–3 d | 5 d | stub | **Yes — terminal** |
| 3 Cart and Gate 1 | 2 d | 7 d | stub | **Yes — terminal, meets the brief** |
| 4 Checkout and UI | 4 d | 11 d | stub | **Yes — browser, full journey** |
| Cutover | 0.5 d | 11.5 d | **claude** | Yes — the real thing |
| 5 Evaluate and rehearse | 2 d | 13.5 d | claude | Yes — with numbers |

**≈13.5 working days** for one developer. Natural stopping points at days 7 and 11.5.

**No external dependency has a lead time any more.** The Claude key is in hand, so the cutover can move anywhere from end of Step 2 onwards. Later keeps the build deterministic for longer; earlier surfaces prompt-quality problems sooner. End of Step 2 is the better trade if you want the prompts proven before the UI work starts.

**Cut order if time runs short:** `/eval` page → orders page → SSE trace (fall back to the trace in the response body) → Comparison agent's market-price bar. Never cut: the two gates, the grounding checker, the code-side budget and stock filters.

---

## 6. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| `with_structured_output` 400s on Sonnet 5.5 (forced `tool_choice`, §3a) | Every Sonnet structured call fails at the cutover | **The 30-minute spike at 1.3c**, before Step 2 commits to a pattern. Three fallbacks listed in §3a |
| `temperature` left in the request path (§3a) | Every call 400s | No `temperature` argument exists in `get_llm()` — the signature prevents it |
| `langchain-anthropic` lags a Claude API change | A new field cannot be set | Keep raw-kwarg passthrough in `llm.py`; pin the version; the native `anthropic` SDK is always available as an escape hatch |
| Anthropic API key committed | Key leaked publicly | `.gitignore` written in task 1.1, **before** the key is created. Design rule 7 |
| Stub hides prompt-quality problems | A pile of failures lands at once at the cutover | The cutover is its own half-day slot before Step 5, not a footnote inside it; prompts written properly in Step 2 |
| `stub` left as the default after the cutover | Demo silently runs on canned answers | `--ping` prints the active provider; show it during the dry runs (5.7) |
| Flat dummy data | Demo looks scripted | Near-misses in task 1.5 — this is the highest-value hour in Step 1 |
| Node re-execution on resume | Duplicate cart lines, duplicate intents | Keep everything before `interrupt()` pure; test for it (3.9) |
| `InMemorySaver` loses a pending gate on reload | Gate vanishes mid-demo | Do not restart during a demo; `SqliteSaver` is a one-line swap |
| Invalid structured output | Run fails mid-graph | Pydantic validation, one retry with the error attached, then a safe fallback |
| Several sequential model calls feel slow | Demo drags | Stream the final answer; run Policy in parallel with Comparison **only if** the p95 misses target |
| Claude API rate limits during the demo | Demo fails | Retries with backoff; the recorded video (5.8) |
| LangGraph / LangChain API churn | Build breaks mid-project | Pin every version in `pyproject.toml` at Step 1 and do not float them |
| Float money arithmetic | Wrong totals, confusing limit failures | Integer pence internally; format at the edges |

---

## 7. Open points to settle

Blocking before the step shown.

| # | Question | Blocks | Suggested default |
|---|---|---|---|
| 1 | ~~**C1** — Azure or Claude?~~ | — | **Settled: Claude API.** See §3a |
| 2 | **C3** — confirm filter-then-rank, not retrieve-then-filter | Step 1 | Filter first; the budget is a hard constraint |
| 3 | **C4** — is the manual storefront path dropped for good? | Step 4 | Dropped. Re-adding costs ~1 day |
| 4 | Delivery options and fees — undefined in both documents | Step 4 | Standard £0 / 3–5 days, Express £4.99 / next day; mirror in POL-04/05 |
| 5 | `max_amount` for a mixed cart — budget × quantity only covers one item type | Step 3 | Whole-cart cap, set at Gate 1 from the approved total |
| 6 | ~~Product images — generated placeholders or stock photos?~~ | — | **Settled: generated SVG placeholders**, 40 files in `frontend/public/images/`, ~55KB total. No licence admin. Done at step 9a |
| 7 | Stock decrements in memory but orders persist to disk — restart desyncs them | Step 4 | Acceptable for a POC; state it in the README |

Only item 2 needs settling before Step 1 starts. Item 1 now waits for the cutover; the rest can be decided as their step comes up.

---

## 8. Day-one checklist

1. `git init` and the `.gitignore` — **before the Anthropic key touches the disk.**
2. Pin versions in `pyproject.toml`.
3. Warm the MiniLM cache (`SentenceTransformer("all-MiniLM-L6-v2")` once) — the local build's only download.
4. Settle open point 2 (filter-then-rank).
5. Build the stub adapter (1.3 / 1.3b) — everything downstream depends on that seam existing.
6. **Run the structured-output spike (1.3c)** against `claude-sonnet-5-5`. Thirty minutes now, or a broken cutover later.
7. Then start task 1.5 — the catalogue. It is the demo.
