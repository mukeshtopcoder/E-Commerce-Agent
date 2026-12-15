# Agentic E-commerce Assistant

A proof of concept: one plain-English shopping goal — *"I need a waterproof
jacket under £100 for winter hiking"* — becomes a grounded recommendation, an
approved cart and a simulated order, with a human approval required twice
along the way.

Everything runs locally against dummy JSON data. No payment is ever taken.

---

## What it does

Six agents on a [LangGraph](https://langchain-ai.github.io/langgraph/)
orchestration layer:

| Agent | Job |
|---|---|
| **Orchestrator** | Reads the turn, parses an intent, picks one of seven routes |
| **Discovery** | Hard-filters the catalogue, then ranks what survives by vector similarity |
| **Comparison** | Ranks the top candidates with trade-off reasoning |
| **Policy** | Finds the returns, delivery and warranty terms that actually apply |
| **Assemble** | Writes the answer, then checks it against its own sources |
| **Cart / Checkout** | The two approval gates |

A turn ends at an answer, or it stops at a gate and waits for a person.

### The two gates

**Gate 1 — approve the cart.** The agent proposes lines; nothing is in the
cart until someone says so. Size, colour and quantity can be changed, and
changing one turns "Add to cart" into "Approve with changes" — a shopper who
edited a field and then pressed a plain approve would otherwise have got the
agent's original choice.

**Gate 2 — confirm the order.** The whole order on one page: every line, the
delivery fee, the policies that will apply, the masked demo card, the total.
The confirm button obeys the server, not the page's own arithmetic.

Neither gate fails open. Only an explicit `approve` or `edit` proceeds;
anything else — including silence, an unrecognised answer, or "maybe later" —
is a rejection.

### What keeps the answers honest

- **Hard filters run in code, not in embeddings.** "Under £100" is enforced by
  Python. Vector similarity only ranks what already passed.
- **Every answer is checked against the documents it was given**, before it is
  shown. An answer citing a product that was not retrieved, or quoting a price
  the catalogue does not hold, is retried once and then replaced by a plain
  fallback summary.
- **Prices are never written by a model.** The model emits a placeholder; code
  substitutes the figure from the catalogue.
- **Money is integer pence everywhere internally**, formatted in exactly one
  function.
- **There is no field anywhere in this system for a card number.** Not masked,
  not encrypted — absent.

---

## Running it

### Requirements

Python 3.13 and Node 20+.

### Backend

```bash
cd backend
python -m venv ../.venv --system-site-packages
../.venv/Scripts/python.exe -m pip install -e .   # Windows
# source ../.venv/bin/activate && pip install -e . # macOS / Linux

cp .env.example .env
```

`.env` is gitignored. It works as copied — `LLM_PROVIDER=stub` needs no
credentials and makes no network call.

```bash
../.venv/Scripts/python.exe -m uvicorn app.main:app --port 8000
```

Startup takes roughly 20 seconds: it loads the embedding model, builds both
vector indexes, and pays the one-off cost of the first structured-output
runnable so that the first real turn does not.

There is also a terminal REPL, useful for driving the graph without a browser:

```bash
../.venv/Scripts/python.exe -m app.cli
```

`/trace`, `/state`, `/cart`, `/sources`, `/new`, `/help`, `/quit`.

### Frontend

```bash
cd frontend
npm install
npm run dev          # http://localhost:5173
```

Vite proxies `/api` to port 8000, so the panel and the API are same-origin in
development.

### Tests and evaluation

```bash
cd backend
../.venv/Scripts/python.exe -m pytest              # 358 tests, ~35s
../.venv/Scripts/python.exe -m pytest -m "not slow" # the fast subset, ~1.5s
../.venv/Scripts/python.exe -m eval.run            # the 30-case test set
```

The evaluation runs headless against a fixed test set whose expectations are
derived from the catalogue, not from a previous run — so a regression shows up
as a failure rather than as a changed baseline someone accepts. Results are
written to `eval/results/` and rendered at `/eval` in the panel.

On the stub, 26 of 30 cases pass. The other four are marked `[stub]`: they
depend on judgement the stub's keyword routing cannot make, and are expected
to pass once a real model is configured. They are reported separately from
failures and never counted as passes.

### Before a demo

```bash
cd backend
../.venv/Scripts/python.exe -m app.cli --ping      # which provider is live
../.venv/Scripts/python.exe -m eval.dryrun         # three timed runs, end to end
```

`--ping` exists because the cutover is a one-line `.env` change, so it is
entirely possible to present canned stub answers while believing a real model
is behind them — nothing in the UI would look different. It prints the active
provider and makes one real call to prove the credentials work.

`eval.dryrun` drives the published API the way the browser does — search,
Gate 1, approve, check out, Gate 2, confirm, then read the order back — three
times, timing every step against a budget and stopping the moment the script
does not reach the end. It catches what the test suite cannot, because the
suite calls the graph in-process: a backend that is not running, a proxy that
is not forwarding, or a gate that opens in a different order than the script
expects.

Two things it taught us, both now recorded in the file:

- Use `127.0.0.1`, not `localhost`, from a local Python client. Uvicorn binds
  IPv4 and refuses `::1`; Python's resolver offers `::1` first, so every
  request waited about two seconds for that to time out before falling back.
  Browsers, curl and the Vite proxy are unaffected. (Vite binds the opposite
  family, so the proxy base is `http://localhost:5173/api`.)
- Each clean run buys a unit, and stock is in memory. Three rehearsals took
  the demo jacket from four available sizes to two. **Restart the backend
  before the real demo**, which resets stock — the one time OQ-10 below is
  convenient. Delete `backend/data/orders.json` too if you would rather the
  order history started empty.

### Using a real model

Put an Anthropic API key in `backend/.env`:

```
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
```

The key is read as a `SecretStr`, so it cannot leak through a validation
traceback, and `.env` is gitignored before anything is written to it. Nothing
else changes: the provider seam (`app/llm.py`) is the only module that knows a
vendor exists.

---

## Known limitations

These are deliberate, and listed because a proof of concept that hides its
edges is worse than one that names them.

### Stock is in memory; orders are on disk

**This is the one worth knowing about.** `products.json` is the source of
truth for stock, and a purchase decrements it *in memory only*. Restart the
server and stock is back where it started — but `orders.json` still holds
every order that was placed.

So after a restart the two disagree: three orders exist for a product whose
stock never moved. For a demo this is a feature (the catalogue resets between
runs), but nothing reconciles them, and anything built on top of this would
need to either write stock back or treat the order file as the ledger and
derive stock from it. (Open question OQ-10.)

### The rest

- **Payments are simulated end to end.** `payment_sim` issues an intent,
  authorises it, and captures it, writing a token reference that refers to
  nothing. No card number exists to charge.
- **Market prices are illustrative sample data with fictional retailers.**
  Every link goes to `example.com`. Inventing prices and attributing them to
  real shops would be fabricated competitive data, so the retailers are made
  up and the sample is labelled as such wherever it is shown.
- **Cost figures from a stub run are estimates** from character counts, not
  token counts, and every report says so. Only a run against a real model
  produces a figure worth quoting.
- **One cart per session**, and several conversation threads may share it.
- **The `.13` payment decline is unreachable** with the shipped data: every
  catalogue price ends in .00, .50, .95 or .99 and every delivery fee in .00
  or .99, so no total ever ends in .13. Use `PAYMENT_SIM_FORCE=decline` to
  demonstrate a declined payment. A test asserts the unreachability so the
  next person does not spend an afternoon on it.
- **Every product is covered by the market sample**, so the "no price data"
  branch of the market endpoint is currently dead code. A test states this.
- **Policy is run sequentially**, after retrieval rather than beside it
  (OQ-11). Latency has not needed the parallel version.

---

## Layout

```
backend/
  app/
    config.py        settings; paths resolved from __file__, not the cwd
    schemas.py       every data shape in the system
    llm.py           the provider seam - the only module that imports a vendor
    llm_stub.py      a chat model that answers from its own input
    prompts.py       prompt loading
    cli.py           terminal REPL
    main.py          FastAPI app, warm-up, CORS
    api/             chat, catalogue, orders, evaluation
    graph/           state, nodes, edges, checkpointer
    rag/             embeddings, FAISS indexes, retrieval, grounding
    services/        catalogue, cart, payment simulation, price tool, orders
  data/              products.json, policies.json, market_prices.json
  prompts/           one markdown file per agent
  eval/              testset.json, run.py, results/
  tests/             358 tests
frontend/
  src/
    lib/             API client and the shapes it returns
    stores/          assistant conversation, UI state
    components/      trace panel, approval card, product card, price bar
    pages/           chat, checkout, confirmation, orders, evaluation
```

Three planning documents sit at the root and are kept current:
[REQUIREMENTS.md](REQUIREMENTS.md) (what was asked for, with stable IDs),
[BUILD_PLAN.md](BUILD_PLAN.md) (how it was approached, including the twelve
conflicts between the two design documents and how each was resolved), and
[BUILD_SEQUENCE.md](BUILD_SEQUENCE.md) (the file-by-file order, with why each
file exists).

---

## A note on the data

The catalogue, the policies and the market prices are invented for this
project. The retailers do not exist, the brands do not exist, and the prices
are not anybody's. No real company is named anywhere in the data.
