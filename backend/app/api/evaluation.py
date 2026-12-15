"""Evaluation results.

    GET /api/eval          the most recent run
    GET /api/eval/runs     what runs exist

Reads what ``python -m eval.run`` wrote. It does not run the evaluation: a
web request that spawns a full test-set run is a way to make a server
unresponsive by refreshing a page.
"""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, HTTPException

from app.config import BACKEND_DIR

router = APIRouter(tags=["evaluation"])

RESULTS_DIR = BACKEND_DIR / "eval" / "results"


def _runs() -> list[str]:
    if not RESULTS_DIR.exists():
        return []
    return sorted((p.name for p in RESULTS_DIR.glob("*.json")), reverse=True)


@router.get("/eval/runs", response_model=list[str])
def list_runs() -> list[str]:
    return _runs()


@router.get("/eval")
def latest_run(run: str | None = None) -> dict[str, Any]:
    runs = _runs()
    if not runs:
        raise HTTPException(
            status_code=404,
            detail="No evaluation has been run yet. Try: python -m eval.run",
        )
    name = run or runs[0]
    if name not in runs:
        raise HTTPException(status_code=404, detail=f"No evaluation run {name}.")
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))
