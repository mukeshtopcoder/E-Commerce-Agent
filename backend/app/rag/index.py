"""FAISS vector indexes for products and policies.

Two separate indexes, built at startup from the validated catalogue. A policy
question must never retrieve a jacket, and keeping the corpora apart makes
that structural rather than something a filter has to undo.

----------------------------------------------------------------------------
The bug this module exists to prevent
----------------------------------------------------------------------------
FAISS returns **row numbers**, not identifiers. Row 7 means "the eighth vector
you added", and it is on us to remember which record that was.

If the vectors and the id list are ever built from different orderings -
different sort, a filtered list in one place and an unfiltered one in the
other - then every search returns the wrong record. Nothing raises. Scores
look plausible. You simply get socks when you asked about jackets.

So: both are built in a single pass from one sequence, and the constructor
asserts they are the same length with unique ids. Cheap insurance against an
expensive afternoon.

----------------------------------------------------------------------------
Why the raw matrix is kept alongside the index
----------------------------------------------------------------------------
Filter-then-rank (decision C3) needs to rank *only the products that passed
the hard filters*. Searching the whole index and discarding the rest is
fragile: pick k too small and a perfectly valid product never surfaces at all.

Keeping the normalised matrix means ranking a subset is one exact dot product
over just those rows. Identical maths to FAISS - IndexFlatIP is exhaustive -
with no dependence on k.

----------------------------------------------------------------------------
An honest note on FAISS at this size
----------------------------------------------------------------------------
With 40 products and 8 policies, FAISS earns nothing. Exhaustive numpy would
give identical results, faster, with one less dependency. It is here because
the design specifies it and because it is the right structure at ten thousand
products. At forty it is scaffolding, not load-bearing.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Iterable, Sequence

import numpy as np

from app.rag import embeddings as emb
from app.services import catalog


class IndexError_(RuntimeError):
    """The index could not be built, or is internally inconsistent."""


@dataclass(frozen=True, slots=True)
class Hit:
    """One search result: which record, and how similar.

    ``score`` is cosine similarity in [-1, 1] because every vector is
    normalised and the index measures inner product.
    """

    record_id: str
    score: float


class VectorIndex:
    """A FAISS IndexFlatIP plus the mapping back to record ids."""

    def __init__(
        self,
        name: str,
        ids: Sequence[str],
        vectors: np.ndarray,
        documents: Sequence[str],
    ) -> None:
        import faiss

        # --- the guards that make row->id mapping trustworthy --------------
        if not (len(ids) == vectors.shape[0] == len(documents)):
            raise IndexError_(
                f"{name}: {len(ids)} ids, {vectors.shape[0]} vectors, "
                f"{len(documents)} documents - these must match exactly, or "
                "row numbers map to the wrong records."
            )
        if len(set(ids)) != len(ids):
            dupes = sorted({i for i in ids if list(ids).count(i) > 1})
            raise IndexError_(f"{name}: duplicate ids {dupes}")
        if vectors.shape[1] != emb.dimension():
            raise IndexError_(
                f"{name}: vectors are {vectors.shape[1]}-dim, expected "
                f"{emb.dimension()}"
            )
        if not emb.is_normalised(vectors):
            raise IndexError_(
                f"{name}: vectors are not L2-normalised. IndexFlatIP would "
                "measure inner product rather than cosine similarity, and "
                "longer documents would silently rank higher."
            )

        self.name = name
        self._ids: tuple[str, ...] = tuple(ids)
        self._row_of: dict[str, int] = {rid: i for i, rid in enumerate(ids)}
        self._documents: dict[str, str] = dict(zip(ids, documents))
        #: Kept for exact subset ranking - see module docstring.
        self._matrix = np.ascontiguousarray(vectors, dtype=np.float32)

        self._index = faiss.IndexFlatIP(emb.dimension())
        self._index.add(self._matrix)

        if self._index.ntotal != len(ids):
            raise IndexError_(
                f"{name}: FAISS holds {self._index.ntotal} vectors but we have "
                f"{len(ids)} ids"
            )

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._ids)

    @property
    def ids(self) -> tuple[str, ...]:
        return self._ids

    def contains(self, record_id: str) -> bool:
        return record_id in self._row_of

    def document(self, record_id: str) -> str:
        """The exact text that was embedded for this record.

        This is what goes into the prompt's <sources> block, so the model
        cites from the same text the retriever matched on.
        """
        try:
            return self._documents[record_id]
        except KeyError:
            raise IndexError_(f"{self.name}: no record {record_id!r} in the index") from None

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(self, query: np.ndarray, k: int = 8) -> list[Hit]:
        """Top-k across the whole index, most similar first."""
        if len(self._ids) == 0 or k <= 0:
            return []
        k = min(k, len(self._ids))
        scores, rows = self._index.search(np.ascontiguousarray(query, dtype=np.float32), k)

        hits: list[Hit] = []
        for score, row in zip(scores[0], rows[0]):
            # FAISS pads with -1 when fewer than k results exist.
            if row < 0:
                continue
            hits.append(Hit(record_id=self._ids[int(row)], score=float(score)))
        return hits

    def search_within(
        self,
        query: np.ndarray,
        allowed_ids: Iterable[str],
        k: int = 8,
    ) -> list[Hit]:
        """Rank only the given records. The ranking half of filter-then-rank.

        Exact: it scores every allowed record, so unlike a top-k-then-discard
        approach there is no k at which a valid product silently disappears.
        """
        rows: list[int] = []
        ids: list[str] = []
        for rid in allowed_ids:
            row = self._row_of.get(rid)
            if row is None:
                # A filter returned something that is not in the index. That
                # means the index is stale relative to the catalogue.
                raise IndexError_(
                    f"{self.name}: {rid!r} passed filtering but is not indexed. "
                    "The index is out of date - rebuild it."
                )
            rows.append(row)
            ids.append(rid)

        if not rows:
            return []

        q = np.ascontiguousarray(query, dtype=np.float32).reshape(-1)
        scores = self._matrix[rows] @ q
        order = np.argsort(-scores)[: max(k, 0)]
        return [Hit(record_id=ids[int(i)], score=float(scores[int(i)])) for i in order]


# ===========================================================================
# Building
# ===========================================================================


def _build(name: str, records: Sequence[Any], to_document) -> VectorIndex:
    """Build one index from one sequence, in one pass.

    ids, documents and vectors all derive from the same ``records`` iteration.
    That single-source property is what makes the row->id mapping correct by
    construction rather than by review.
    """
    ids = [r.id for r in records]
    documents = [to_document(r) for r in records]
    vectors = emb.embed_texts(documents)
    return VectorIndex(name=name, ids=ids, vectors=vectors, documents=documents)


@lru_cache(maxsize=1)
def product_index() -> VectorIndex:
    return _build("products", catalog.all_products(), emb.product_document)


@lru_cache(maxsize=1)
def policy_index() -> VectorIndex:
    return _build("policies", catalog.all_policies(), emb.policy_document)


def build_indexes() -> dict[str, int]:
    """Build both indexes. Call from the FastAPI startup hook.

    The design rebuilds on every start rather than persisting: 48 documents
    index in about a second once the model is warm, and nothing to persist
    means nothing to invalidate.
    """
    return {"products": len(product_index()), "policies": len(policy_index())}


def reset_cache() -> None:
    """Drop both indexes. For tests using a fixture catalogue."""
    product_index.cache_clear()
    policy_index.cache_clear()


def index_info() -> dict[str, Any]:
    """For /api/health. Reports state without forcing a build."""
    return {
        "products_indexed": product_index.cache_info().currsize > 0,
        "policies_indexed": policy_index.cache_info().currsize > 0,
        "dimension": emb.dimension(),
        "metric": "cosine (inner product on normalised vectors)",
    }
