"""Tests for the MemPalace memory provider plugin.

Covers availability checks, initialization, prefetch, sync_turn,
and graceful degradation when mempalace is not installed.
"""

import sys
import time
from unittest.mock import MagicMock, patch

import pytest


# Mock MemoryProvider base class before importing plugin
class MockMemoryProvider:
    pass

sys.modules['agent'] = MagicMock()
sys.modules['agent.memory_provider'] = MagicMock()
sys.modules['agent.memory_provider'].MemoryProvider = MockMemoryProvider

from hermes_mempalace_plugin import MemPalaceProvider, register


class FakeCollection:
    """Mock ChromaDB collection."""

    def __init__(self, docs=None):
        self._docs = docs or []
        self.queries = []
        self.upserts = []
        self.closed = False

    def count(self):
        return len(self._docs)

    def query(self, query_texts, n_results=5):
        self.queries.append({"texts": query_texts, "n": n_results})
        docs = [[f"Result for: {t}"] for t in query_texts]
        result = MagicMock()
        result.documents = docs
        return result

    def upsert(self, documents, ids, metadatas=None):
        self.upserts.append({
            "documents": documents,
            "ids": ids,
            "metadatas": metadatas,
        })

    def close(self):
        self.closed = True


class FakePalace:
    """Mock mempalace.palace module."""

    def __init__(self, collection=None):
        self._collection = collection or FakeCollection()

    def get_collection(self, palace_path, collection_name=None, create=True):
        return self._collection


def test_is_available_when_mempalace_installed():
    """Provider is available when mempalace is installed."""
    with patch.dict('sys.modules', {'mempalace.palace': MagicMock()}):
        provider = MemPalaceProvider()
        assert provider.is_available() is True


def test_is_available_when_mempalace_missing():
    """Provider is not available when mempalace is not installed."""
    # Remove mempalace modules if present
    for key in list(sys.modules.keys()):
        if key.startswith('mempalace'):
            del sys.modules[key]

    provider = MemPalaceProvider()
    assert provider.is_available() is False


def test_initialize_creates_collection():
    """initialize() creates a collection and stores session info."""
    fake_collection = FakeCollection()
    fake_palace = FakePalace(fake_collection)

    with patch.dict('sys.modules', {'mempalace.palace': fake_palace}):
        provider = MemPalaceProvider()
        provider.initialize("session-123", palace_path="/tmp/test-palace")

        assert provider.session_id == "session-123"
        assert provider.palace_path == "/tmp/test-palace"
        assert provider.collection is fake_collection


def test_prefetch_returns_formatted_results():
    """prefetch() returns formatted document strings."""
    fake_collection = FakeCollection()
    fake_palace = FakePalace(fake_collection)

    with patch.dict('sys.modules', {'mempalace.palace': fake_palace}):
        provider = MemPalaceProvider()
        provider.initialize("session-123")

        result = provider.prefetch("test query")
        assert "Result for: test query" in result
        assert "---" in result
        assert len(fake_collection.queries) == 1


def test_prefetch_empty_results():
    """prefetch() returns empty string when no results."""
    fake_collection = FakeCollection()
    fake_collection.query = lambda **kwargs: MagicMock(documents=[[]])
    fake_palace = FakePalace(fake_collection)

    with patch.dict('sys.modules', {'mempalace.palace': fake_palace}):
        provider = MemPalaceProvider()
        provider.initialize("session-123")

        result = provider.prefetch("test query")
        assert result == ""


def test_sync_turn_upserts_document():
    """sync_turn() stores user/assistant turn in background."""
    fake_collection = FakeCollection()
    fake_palace = FakePalace(fake_collection)

    with patch.dict('sys.modules', {'mempalace.palace': fake_palace}):
        provider = MemPalaceProvider()
        provider.initialize("session-123")

        provider.sync_turn("Hello", "Hi there!")

        # Wait for background thread
        time.sleep(0.1)

        assert len(fake_collection.upserts) == 1
        upsert = fake_collection.upserts[0]
        assert "User: Hello" in upsert["documents"][0]
        assert "Assistant: Hi there!" in upsert["documents"][0]
        assert upsert["metadatas"][0]["source"] == "hermes_sync_turn"


def test_sync_turn_without_collection():
    """sync_turn() is a no-op when collection is not initialized."""
    provider = MemPalaceProvider()
    # Don't initialize — no collection
    provider.sync_turn("Hello", "Hi there!")
    # Should not raise


def test_get_config_schema():
    """Config schema includes palace_path."""
    provider = MemPalaceProvider()
    schema = provider.get_config_schema()

    assert len(schema) == 1
    assert schema[0]["key"] == "palace_path"
    assert "mempalace" in schema[0]["default"]


def test_shutdown_closes_collection():
    """shutdown() closes the ChromaDB collection."""
    fake_collection = FakeCollection()
    fake_palace = FakePalace(fake_collection)

    with patch.dict('sys.modules', {'mempalace.palace': fake_palace}):
        provider = MemPalaceProvider()
        provider.initialize("session-123")
        provider.shutdown()

        assert fake_collection.closed is True


def test_register_adds_provider():
    """register() adds MemPalaceProvider to the context."""
    ctx = MagicMock()
    register(ctx)
    ctx.register_memory_provider.assert_called_once()
    args = ctx.register_memory_provider.call_args[0]
    assert isinstance(args[0], MemPalaceProvider)
