"""The FastAPI application.

    uvicorn app.main:app --reload --port 8000

The composition root: it wires routers together and pays the startup costs
once, and it holds no business rules of its own. Written late on purpose -
everything it assembles had to exist first.

----------------------------------------------------------------------------
Startup does the waiting so the first shopper does not
----------------------------------------------------------------------------
Three costs are paid before the server accepts a request: loading and
validating the catalogue, loading the embedding model and building the
indexes, and constructing the first structured-output runnable.

That last one is easy to miss. It costs about three seconds the first time
and a tenth of a millisecond thereafter, and left unwarmed it lands on the
shopper's first question - where the plan budgets under a second to the
first trace event.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.graph.build import describe_graph, get_graph
from app.llm import describe as describe_llm
from app.llm import warm_llm
from app.prompts import available_prompts
from app.rag import embeddings, index
from app.services import catalog, orders, price_tool

log = logging.getLogger("agentic-shop")

#: Filled in at startup and served by /api/health.
_boot: dict[str, Any] = {"ready": False}


@asynccontextmanager
async def lifespan(_: FastAPI):
    started = time.perf_counter()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    products, policies = catalog.load_catalogue()
    log.info("catalogue: %d products, %d policies", products, policies)

    embeddings.warm()
    sizes = index.build_indexes()
    log.info("indexes: %d product and %d policy vectors",
             sizes["products"], sizes["policies"])

    llm_seconds = warm_llm()
    log.info("model layer warmed in %.1fs (%s)", llm_seconds, settings.LLM_PROVIDER)

    get_graph()  # compile once, so the first request does not

    _boot.update(
        ready=True,
        boot_seconds=round(time.perf_counter() - started, 1),
        products=products,
        policies=policies,
        vectors=sizes,
    )
    log.info("ready in %.1fs on %s", _boot["boot_seconds"], settings.CORS_ORIGIN)
    yield
    log.info("shutting down")


app = FastAPI(
    title="Agentic E-commerce Assistant",
    version="0.1.0",
    description=(
        "Six Claude-powered agents, hybrid RAG over local JSON, and two human "
        "approval gates. No real payment, no real card data."
    ),
    lifespan=lifespan,
)

# One origin, not a wildcard. The Vite dev server is the only thing that
# should be calling this, and a permissive CORS policy in a demo is the kind
# of thing that gets copied into something that is not a demo.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.CORS_ORIGIN],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Content-Type"],
)

from app.api import catalog as catalog_routes  # noqa: E402
from app.api import chat as chat_routes  # noqa: E402
from app.api import evaluation as eval_routes  # noqa: E402
from app.api import orders as order_routes  # noqa: E402

for router in (chat_routes.router, catalog_routes.router,
               order_routes.router, eval_routes.router):
    app.include_router(router, prefix="/api")


@app.get("/api/health", tags=["meta"])
def health() -> dict[str, Any]:
    """Liveness, plus whether the parts that take time are actually loaded.

    "The server responded" is not the same as "the indexes are built", and
    a health check that cannot tell them apart is not much of a check.
    """
    return {
        "status": "ok" if _boot.get("ready") else "starting",
        **_boot,
        "llm": describe_llm(),
        "embeddings": embeddings.model_info(),
        "index": index.index_info(),
        "graph": describe_graph(),
        "prompts": available_prompts(),
        "market_prices": price_tool.coverage()["products_with_data"],
        "orders": orders.count(),
    }


@app.get("/", include_in_schema=False)
def root() -> dict[str, str]:
    return {
        "name": "Agentic E-commerce Assistant",
        "docs": "/docs",
        "health": "/api/health",
        "ui": settings.CORS_ORIGIN,
    }
