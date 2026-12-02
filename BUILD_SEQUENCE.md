# Build Sequence — 63 steps, one file at a time

The execution order for [BUILD_PLAN.md](BUILD_PLAN.md). **One file per step.** Each gets an explanation of why it exists, where it sits, and an honest verdict on whether it is genuinely needed.

**Importance is rated honestly:**

- **Critical** — the system does not work without it, or a design rule depends on it.
- **Supporting** — real value, but the demo would survive without it.
- **Optional** — cut first if time runs short. Flagged so you can skip it deliberately rather than build it by habit.

Dependencies run downward: every step only needs files from earlier steps. Nothing is scaffolded empty.

| Phase | Steps | Count | Model |
|---|---|---|---|
| 1 Foundation and RAG | 1–15, plus 9a | 16 | stub |
| 2 Core agents | 16–27 | 12 | stub |
| 3 Comparison, cart, Gate 1 | 28–36 | 9 | stub |
| 4 Checkout, API and UI | 37–57 | 21 | stub |
| Cutover to Claude | 58 | 1 | **claude** |
| 5 Evaluation and polish | 59–62 | 4 | claude |

**63 steps.** Roughly 5 per working day at the plan's ~13.5 day estimate — but the count is uneven: step 8 (the catalogue) is half a day on its own, while step 1 is two minutes.

---

## Phase 1 — Foundation and RAG · steps 1–15

Nothing here calls a model. By the end, retrieval works from a Python shell.

| # | File | Why it exists | Important? |
|---|---|---|---|
| 1 | `.gitignore` | Keeps `.env` and `data/orders.json` out of git. Goes in **before** the Anthropic key is ever written to disk — once a key is committed it is burned. | **Critical** |
| 2 | `backend/pyproject.toml` | Declares and **pins** every dependency. LangGraph and langchain-anthropic churn; an unpinned build breaks mid-project for no reason you caused. | **Critical** |
| 3 | `.env.example` | The config contract, with placeholders only. Tells a fresh clone what to set without leaking anything. | **Supporting** |
| 4 | `backend/app/config.py` | `pydantic-settings` object read once at boot. Validates config on startup instead of failing at the first model call. One import for the whole app. | **Critical** |
| 5 | `backend/app/schemas.py` | Every Pydantic model: `Product`, `Policy`, `Intent`, `Route`, `CartLine`, `Cart`, `PurchaseIntent`, `Order`, `TraceEvent`. **The spine of the project** — the agents' structured output, the API contract and the data validation are all the same objects. Written early because everything downstream imports it. | **Critical** |
| 6 | `backend/app/llm.py` | The provider seam. One file names a model; nothing else does. Takes `tier` (`main`/`fast`) — deliberately **no `temperature` argument**, since that 400s on Claude 5.5. | **Critical** |
| 7 | `backend/app/llm_stub.py` | `StubChatModel` over LangChain's `BaseChatModel`, templated on the `<sources>` block it receives. Makes Steps 1–4 deterministic and free, and stays the CI default forever. | **Critical** |
| 8 | `backend/data/products.json` | 40 products. **The single highest-value file in the project** — the deliberate near-misses (£102 over budget, out of stock in M, water-*resistant* not waterproof) are what make the filters visibly earn their place. Flat data makes the whole demo look scripted. | **Critical** |
| 9 | `backend/data/policies.json` | 8 policies, POL-01 to POL-08. Half the grounding story: "Can I return the socks?" needs POL-03 to actually exist and say something specific. | **Critical** |
| 9a | `frontend/public/images/*.svg` | 40 schematic SVG placeholders, one per product, category-tinted. Added because `products.json` referenced `/images/P-0XX.jpg` and nothing existed — a forward reference that would have surfaced as broken images at step 51. Resolves open point 6. Vite serves `public/` from the site root, so no backend static mount is needed. | **Supporting** |
| 10 | `backend/data/market_prices.json` | 3 dummy competitor prices per product. Feeds the Comparison agent's price bar. **Supporting** — the recommendation works without it; the price comparison is a nice second dimension, and design rule 6 requires labelling it as illustrative. | **Supporting** |
| 11 | `backend/app/services/catalog.py` | Loads and validates the JSON at startup, serves `get_product(id)` and stock lookups. **Design rule 3 lives here**: prices and stock come from this file, never from model text. | **Critical** |
| 12 | `backend/app/rag/embeddings.py` | Wraps MiniLM. Small, but isolating it means the embedding model is swappable (Voyage, a different MiniLM) without touching the index. | **Supporting** |
| 13 | `backend/app/rag/index.py` | Builds the two FAISS `IndexFlatIP` indexes at startup and keeps the `vector_row → record_id` map. Normalises vectors — without that, `IndexFlatIP` is not cosine and ranking is quietly wrong. | **Critical** |
| 14 | `backend/app/rag/retrieve.py` | `search_products` (**filter first, then rank** — decision C3) and `search_policies`, plus the relaxation ladder that drops season and activity but never the budget. The heart of the RAG system. | **Critical** |
| 15 | `backend/tests/test_retrieval.py` | Proves the £102 jacket is excluded and the water-resistant one does not rank first. **Written now, not later** — every later step changes retrieval's inputs, and this is the test that catches it. | **Critical** |

**Gate:** `search_products("waterproof jacket for winter hiking", {max_price: 100})` returns the right jackets from a Python shell.

---

## Phase 2 — Core agents · steps 16–27

The graph takes shape. Grounded, cited answers in the terminal.

| # | File | Why it exists | Important? |
|---|---|---|---|
| 16 | `backend/app/graph/state.py` | `ShopState` TypedDict. **The only way agents share data** — design rule says they never call each other. Getting this shape right now avoids rewriting every node later. | **Critical** |
| 17 | `backend/prompts/orchestrator.md` | Intent-parsing and routing prompt, XML-tagged. A file, not a string literal, so prompts are diffable and tunable without touching Python. | **Critical** |
| 18 | `backend/app/graph/nodes/orchestrator.py` | Turns the goal into a typed `Intent` + `Route`. The first structured-output call — and where the Sonnet forced-`tool_choice` question gets settled in practice. | **Critical** |
| 19 | `backend/app/graph/nodes/discovery.py` | Calls `search_products`, writes `candidates`. Thin by design: the real work is in `retrieve.py`, the model only rewrites the query. | **Critical** |
| 20 | `backend/prompts/policy.md` | Policy-answering prompt with the `[POL-xx]` citation rule. | **Supporting** |
| 21 | `backend/app/graph/nodes/policy.py` | Answers returns/delivery/warranty questions from retrieved policy text. Runs on Haiku. | **Critical** |
| 22 | `backend/app/rag/grounding.py` | **Design rule 2 in code.** Extracts cited IDs, rejects any that were not retrieved, fills `{{price:P-xxx}}` from JSON, re-checks budget and stock, one bounded retry, then a safe fallback. The file that makes "grounded answers only" true rather than aspirational. | **Critical** |
| 23 | `backend/prompts/assemble.md` | The final-answer prompt carrying the full grounding contract. | **Critical** |
| 24 | `backend/app/graph/nodes/assemble.py` | Merges comparison + policies + market check into one cited answer. **Not a seventh agent** — the orchestrator's final call. | **Critical** |
| 25 | `backend/app/graph/build.py` | Wires the `StateGraph`, conditional edges and `InMemorySaver`. Small file, high leverage: the routing table lives here. | **Critical** |
| 26 | `backend/app/cli.py` | Terminal chat loop. **Supporting but worth it** — it gives a working demo nine days before the UI exists, and it is where the gates get debugged without a browser in the way. | **Supporting** |
| 27 | `backend/tests/test_grounding.py` | Feeds the stub a deliberate `[P-999]` and asserts the checker catches it. Without this the retry and fallback paths are never executed before the demo. | **Critical** |

**Gate:** `python -m app.cli` answers the jacket goal and the socks question, with real IDs and server-filled prices.

---

## Phase 3 — Comparison, cart and Gate 1 · steps 28–36

The first human approval gate. This is where the brief is actually met.

| # | File | Why it exists | Important? |
|---|---|---|---|
| 28 | `backend/app/services/price_tool.py` | Reads `market_prices.json`, computes the range, labels it "Illustrative sample, not live data" (**design rule 6**). | **Supporting** |
| 29 | `backend/prompts/comparison.md` | Trade-off prompt for the top 3. | **Supporting** |
| 30 | `backend/app/graph/nodes/comparison.py` | Ranks the top 3 and explains trade-offs. The one Sonnet structured call — relevant to the §3a tool_choice question. | **Supporting** |
| 31 | `backend/app/services/cart_service.py` | **All cart maths, in one place.** Totals always recomputed from the catalogue, integer pence internally, `line_id` per line. Both the agent and (if C4 reverses) the manual path use it. | **Critical** |
| 32 | `backend/app/services/payment_sim.py` | First half: `enroll`, `create_intent`, `update_intent`, `cancel_intent`. The purchase intent and its `max_amount` ceiling. | **Critical** |
| 33 | `backend/app/graph/nodes/cart.py` | **Gate 1.** `interrupt()`, then re-validate on approve. Everything before the interrupt must be pure — the node re-executes from the top on resume, and this is where that bites hardest. | **Critical** |
| 34 | `backend/tests/test_gates.py` | Asserts no cart line exists before approval, and that an edited quantity is re-validated. **Design rules 1 and 4 proved in code.** The most important test file in the project. | **Critical** |
| 35 | `backend/eval/testset.json` | 30 cases with expected IDs. Written now rather than in Phase 5 so the code-checkable metrics start catching regressions a week early. | **Supporting** |
| 36 | `backend/eval/run.py` | Headless runner, gates auto-answered. Runs on the stub, so the four code-checkable metrics work immediately. | **Supporting** |

**Gate:** the CLI pauses before the cart and behaves correctly on approve, edit and reject. **The brief is met here** — everything after is making it demoable.

---

## Phase 4 — Checkout, API and UI · steps 37–57

The longest phase. Backend first, then the browser.

| # | File | Why it exists | Important? |
|---|---|---|---|
| 37 | `payment_sim.py` *(extend)* | Second half: `get_token` — which **fails unless Gate 2 approval is in state** — plus `process` and `confirm`. The `.13`-declined magic value for demoing failure. | **Critical** |
| 38 | `backend/app/services/orders.py` | Append-only writer, temp file + rename so a crash cannot corrupt `orders.json`. Must create the file on first write, since it is gitignored. | **Critical** |
| 39 | `backend/app/graph/nodes/checkout.py` | **Gate 2.** Order summary → interrupt → pay → save. | **Critical** |
| 40 | `backend/tests/test_payment.py` | Asserts `get_token` refuses without the approval flag, and that an over-limit total is declined. **Design rule 1 at the payment boundary.** | **Critical** |
| 41 | `backend/app/api/chat.py` | `POST /chat` and `POST /resume`. Includes the awkward case: a new message while a gate is open rejects the open gate first. | **Critical** |
| 42 | `backend/app/api/catalog.py` | `GET /products`. | **Supporting** |
| 43 | `backend/app/api/orders.py` | `GET /orders`. | **Optional** — cut before the eval page if time is short. |
| 44 | `backend/app/api/evaluation.py` | `GET /eval`. | **Optional** |
| 45 | `backend/app/main.py` | FastAPI app, CORS locked to `:5173`, startup hook that loads data and builds indexes. The composition root — written late because it wires together things that must already exist. | **Critical** |
| 46 | `frontend/` scaffold | `package.json`, `vite.config.ts`, `tailwind.config.js`, `index.html`. One step, four small files that have no individual story. | **Critical** |
| 47 | `frontend/src/lib/types.ts` | TypeScript mirror of `schemas.py`. Worth generating rather than hand-writing — hand-written drift is a classic source of silent UI bugs. | **Supporting** |
| 48 | `frontend/src/lib/api.ts` | One fetch wrapper. Keeps URLs and error handling out of components. | **Supporting** |
| 49 | `frontend/src/stores/` | `chatStore` (thread_id, messages, trace, pending gate) and `uiStore`. `thread_id` in `localStorage` so a refresh resumes rather than orphaning a paused graph. | **Supporting** |
| 50 | `frontend/src/App.tsx` | Routing shell. | **Critical** |
| 51 | `frontend/src/pages/ChatPage.tsx` | The main surface: messages, product cards, source chips. | **Critical** |
| 52 | `frontend/src/components/TracePanel.tsx` | The live agent trace. **Supporting for function, critical for the demo** — it is the only thing that makes six agents visible rather than a black box. | **Supporting** |
| 53 | `frontend/src/components/ApprovalCard.tsx` | Gate 1 card with editable size/colour/quantity, and the banner that disables chat while a gate is open. | **Critical** |
| 54 | `frontend/src/pages/CheckoutPage.tsx` | Gate 2: delivery, policies, masked demo card, total. Confirm disabled when over the intent limit. | **Critical** |
| 55 | `frontend/src/pages/ConfirmationPage.tsx` | Order ID plus **"Simulated payment — no money moved"** (design rule 5). | **Critical** |
| 56 | `frontend/src/pages/OrdersPage.tsx` | Order history. | **Optional** |
| 57 | `frontend/src/components/ProductCard.tsx` + `PriceBar.tsx` | Product display and the market-price bar. | **Supporting** |

**Gate:** the full journey works in the browser and an order lands in `orders.json`.

---

## Cutover · step 58

| # | What | Why | Important? |
|---|---|---|---|
| 58 | `.env` → `LLM_PROVIDER=anthropic` | Flip to the real Claude API. No new file — a config change plus a round of prompt fixes. **Budget half a day**: this is where every prompt-quality problem the stub concealed arrives at once. | **Critical** |

Can be pulled forward to after step 27 if you would rather develop against the real model. The stub stays the CI default either way.

---

## Phase 5 — Evaluation and polish · steps 59–62

| # | File | Why it exists | Important? |
|---|---|---|---|
| 59 | `eval/run.py` *(extend)* | Add the Haiku groundedness judge, latency and token cost. The four code-checkable metrics have been running since step 36. | **Supporting** |
| 60 | `frontend/src/pages/EvalPage.tsx` | Metrics dashboard with per-query drill-down. **The first thing to cut** — a printed results table proves the same numbers. | **Optional** |
| 61 | `README.md` | Setup, `.env` contract, how to run both processes. Matters more than it looks: it is what makes the project reproducible by anyone else. | **Supporting** |
| 62 | Three timed dry runs + backup video | Not a file. Demo day fails on environment and nerves, not on code. | **Supporting** |

---

## Cut order if time runs short

60 (`EvalPage`) → 56 (`OrdersPage`) → 44 + 43 (eval and orders endpoints) → 57 (`PriceBar`) → 28–30 (Comparison and market prices).

**Never cut:** 8 (the catalogue), 14 (retrieval), 22 (grounding), 33 (Gate 1), 37/39 (Gate 2 and the token check), 34 and 40 (the tests that prove the gates).

---

## Working agreement

One file per step. For each: **why it exists · where it goes · is it really important.** Then it gets written, and we stop so you can react before the next one.

Where a file is Optional or could be folded into another, that gets said plainly rather than dressed up as essential.
