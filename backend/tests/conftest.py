"""Shared fixtures.

The embedding model costs roughly 20 seconds to load. Tests that only
exercise filters, the catalogue or schema validation must not pay that - so
the model lives behind a session-scoped fixture that only vector tests
request, and the fast tests stay fast enough to run on every save.
"""

from __future__ import annotations

import pytest

from app.rag import embeddings, index
from app.services import catalog


@pytest.fixture(scope="session")
def vector_indexes():
    """Load the model and build both FAISS indexes, once per test session."""
    embeddings.warm()
    index.build_indexes()
    return index.product_index(), index.policy_index()


@pytest.fixture(scope="session")
def product_index(vector_indexes):
    return vector_indexes[0]


@pytest.fixture(scope="session")
def policy_index(vector_indexes):
    return vector_indexes[1]


@pytest.fixture(scope="session")
def products():
    return catalog.all_products()


@pytest.fixture(scope="session")
def policies():
    return catalog.all_policies()
