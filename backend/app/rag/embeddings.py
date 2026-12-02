"""Text documents and vectors.

Two jobs, deliberately kept together because they are two halves of one
decision: *what text represents a record*, and *how that text becomes a
vector*. Changing either changes retrieval quality, and they are easier to
reason about side by side than split across modules.

----------------------------------------------------------------------------
Why every vector is L2-normalised
----------------------------------------------------------------------------
The index is a FAISS ``IndexFlatIP``, which computes an inner product. On
normalised vectors the inner product *is* cosine similarity. On un-normalised
vectors it silently rewards longer documents.

Nothing errors if you skip it. Results are merely, quietly, wrong - the
product with the wordiest description drifts upward. So normalisation happens
here, once, at the only place vectors are produced.

----------------------------------------------------------------------------
Why price is not in the embedded text
----------------------------------------------------------------------------
Budget is a hard constraint enforced in integer pence by the catalogue
service. Putting "89.99" into the vector would add noise to semantic matching
and invite the system to let *similarity* influence an affordability
decision - the exact inversion the filter-then-rank design exists to prevent.

Stock is omitted for the same reason, plus a practical one: it changes, and
the index is built once at startup.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Sequence

import numpy as np

from app.config import settings
from app.schemas import Policy, Product

#: all-MiniLM-L6-v2 produces 384-dimensional vectors. Asserted after load so a
#: swapped model cannot silently mismatch an index built at a different width.
EXPECTED_DIM = 384

#: Spec keys worth putting into the document, with a human rendering. Anything
#: not listed is skipped - raw keys like "drop_mm" add tokens without adding
#: meaning a shopper would ever search for.
_SPEC_LABELS: dict[str, tuple[str, str]] = {
    "waterproof_rating_mm": ("waterproof rating", "mm"),
    "breathability_ret": ("breathability RET", ""),
    "weight_g": ("weight", "g"),
    "layers": ("construction layers", ""),
    "fill_power": ("down fill power", ""),
    "capacity_l": ("capacity", "litres"),
    "fabric": ("fabric", ""),
    "gsm": ("fabric weight", "gsm"),
    "lining": ("lining", ""),
    "material": ("material", ""),
    "sole": ("sole", ""),
    "cut": ("cut", ""),
    "crampon_rating": ("crampon rating", ""),
    "back_system": ("back system", ""),
    "closure": ("closure", ""),
    "hours_hot": ("keeps drinks hot for", "hours"),
    "pack_size": ("items per pack", ""),
    "sections": ("sections", ""),
    "grip": ("grip", ""),
}


class EmbeddingError(RuntimeError):
    """The embedding model could not be loaded or used."""


# ===========================================================================
# Document construction
# ===========================================================================


def _format_specs(specs: dict[str, Any]) -> str:
    parts: list[str] = []
    for key, value in specs.items():
        if key not in _SPEC_LABELS:
            continue
        if isinstance(value, bool):
            # "insulated: false" embeds as the word "insulated", which is
            # actively misleading. Booleans are expressed as features instead.
            continue
        label, unit = _SPEC_LABELS[key]
        parts.append(f"{label} {value} {unit}".strip())
    return "; ".join(parts)


def product_document(product: Product) -> str:
    """The text that represents a product in the vector index.

    Includes name, brand, category, description, features, meaningful specs
    and season/activity tags. Excludes price and stock - see module docstring.
    """
    lines = [
        f"{product.name} by {product.brand}.",
        f"Category: {product.category}.",
        product.description,
    ]
    if product.features:
        lines.append(f"Features: {', '.join(product.features)}.")
    if specs := _format_specs(product.specs):
        lines.append(f"Specifications: {specs}.")
    if product.season:
        lines.append(f"Suitable for: {', '.join(product.season)}.")
    if product.activity:
        lines.append(f"Activities: {', '.join(product.activity)}.")
    if product.colours:
        lines.append(f"Available in {', '.join(product.colours)}.")
    if product.sizes:
        lines.append(f"Sizes: {', '.join(product.sizes)}.")
    return "\n".join(lines)


def policy_document(policy: Policy) -> str:
    """The text that represents a policy.

    Title plus body. The design allows splitting policies over ~400 words into
    sections; the longest here is 175, so every policy is a single document
    and a cited [POL-xx] always maps to exactly one record.
    """
    scope = "all products" if "all" in policy.applies_to else ", ".join(policy.applies_to)
    return f"{policy.title} (applies to: {scope}).\n{policy.body}"


# ===========================================================================
# The model
# ===========================================================================


@lru_cache(maxsize=1)
def _model() -> Any:
    """Load MiniLM once, lazily.

    Lazy because importing this module must stay cheap: most tests never embed
    anything, and loading the model costs seconds plus several hundred MB of
    resident memory.

    The first ever call downloads ~90MB from HuggingFace. That is the only
    network call a stub-mode build makes, and it is cached afterwards.
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:  # pragma: no cover
        raise EmbeddingError(
            "sentence-transformers is not installed. "
            "Run: pip install -e '.[dev]' from backend/"
        ) from exc

    try:
        model = SentenceTransformer(settings.EMBEDDING_MODEL)
    except Exception as exc:
        raise EmbeddingError(
            f"Could not load embedding model {settings.EMBEDDING_MODEL!r}.\n"
            f"  {type(exc).__name__}: {exc}\n"
            "  The first run downloads ~90MB from HuggingFace and needs network "
            "access. Once cached it works offline."
        ) from exc

    # Renamed in sentence-transformers 6.x; the old name still works but warns.
    # Prefer the new one, fall back so a pinned older version keeps working.
    getter = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
    dim = getter()
    if dim != EXPECTED_DIM:
        raise EmbeddingError(
            f"{settings.EMBEDDING_MODEL} produces {dim}-dim vectors, expected "
            f"{EXPECTED_DIM}. Update EXPECTED_DIM and rebuild the indexes - a "
            "width mismatch would corrupt search results rather than error."
        )
    return model


def dimension() -> int:
    """Vector width. The FAISS index is built to match."""
    return EXPECTED_DIM


def warm() -> None:
    """Trigger the model download/load ahead of time.

    Worth calling before a demo: a cold cache turns the first query into a
    90MB download, and an offline laptop fails outright.
    """
    _model()


def model_info() -> dict[str, Any]:
    """For /api/health. Does not load the model if it is not loaded already."""
    return {
        "embedding_model": settings.EMBEDDING_MODEL,
        "dimension": EXPECTED_DIM,
        "loaded": _model.cache_info().currsize > 0,
    }


# ===========================================================================
# Encoding
# ===========================================================================


def embed_texts(texts: Sequence[str]) -> np.ndarray:
    """Encode documents into a normalised float32 matrix of shape (n, 384).

    float32 because FAISS requires it; normalised because the index measures
    inner product and we want cosine.
    """
    if not texts:
        return np.zeros((0, EXPECTED_DIM), dtype=np.float32)

    vectors = _model().encode(
        list(texts),
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=32,
    )
    return np.ascontiguousarray(vectors, dtype=np.float32)


def embed_query(text: str) -> np.ndarray:
    """Encode one query into a normalised (1, 384) matrix.

    Shaped (1, dim) rather than (dim,) because that is what FAISS ``search``
    expects, and reshaping at each call site is how a silent bug gets in.
    """
    return embed_texts([text])


def is_normalised(vectors: np.ndarray, tolerance: float = 1e-4) -> bool:
    """True if every row has unit length.

    Used by the index build as an assertion. If this is ever False, cosine
    similarity has quietly become something else.
    """
    if vectors.size == 0:
        return True
    norms = np.linalg.norm(vectors, axis=1)
    return bool(np.all(np.abs(norms - 1.0) < tolerance))
