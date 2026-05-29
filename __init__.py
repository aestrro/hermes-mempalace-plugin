"""MemPalace memory provider plugin for Hermes Agent.

Wraps the MemPalace Python package (mempalace) as a Hermes MemoryProvider.
Uses mempalace.palace.get_collection() for ChromaDB-backed memory storage.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from typing import Any, Dict, List

from agent.memory_provider import MemoryProvider

logger = logging.getLogger(__name__)

# Default palace path — matches mempalace CLI default
_DEFAULT_PALACE_PATH = os.path.expanduser("~/.mempalace/palace")


class MemPalaceProvider(MemoryProvider):
    @property
    def name(self) -> str:
        return "mempalace"

    def is_available(self) -> bool:
        try:
            import mempalace.palace
            logger.info("[MEMPALACE] is_available = True")
            return True
        except ImportError:
            logger.warning("[MEMPALACE] is_available = False (mempalace.palace not importable)")
            return False

    def initialize(self, session_id: str, **kwargs) -> None:
        import mempalace.palace as palace
        self.palace = palace
        self.palace_path = kwargs.get("palace_path", _DEFAULT_PALACE_PATH)
        self.session_id = session_id
        # Get the default collection (uses get_configured_collection_name() internally)
        self.collection = palace.get_collection(self.palace_path)
        logger.info("[MEMPALACE] INITIALIZED session=%s palace=%s docs=%d", session_id, self.palace_path, self.collection.count())

    def get_config_schema(self):
        return [
            {
                "key": "palace_path",
                "label": "Palace path",
                "type": "string",
                "default": _DEFAULT_PALACE_PATH,
                "required": False,
            }
        ]

    def save_config(self, values: dict, hermes_home: str) -> None:
        pass

    def system_prompt_block(self) -> str:
        return ""

    def _build_document(self, query: str) -> str:
        """Build a document string for storage/search."""
        return query

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        logger.info("[MEMPALACE] PREFETCH called session=%s query=%s", session_id or self.session_id, query[:50])
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=5,
            )
            docs = []
            if results.documents:
                for doc_list in results.documents:
                    for doc in doc_list:
                        if doc:
                            docs.append(str(doc))
            if docs:
                logger.info("[MEMPALACE] PREFETCH SUCCESS docs=%d", len(docs))
                return "\n\n---\n\n".join(docs)
            logger.info("[MEMPALACE] PREFETCH no results")
        except Exception as e:
            logger.warning("[MEMPALACE] PREFETCH FAILED: %s", e)
        return ""

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        pass

    def sync_turn(self, user_content: str, assistant_content: str, *, session_id: str = "") -> None:
        logger.info("[MEMPALACE] SYNC_TURN called session=%s user_len=%d asst_len=%d", session_id or self.session_id, len(user_content), len(assistant_content))
        def _sync():
            try:
                document = f"User: {user_content}\nAssistant: {assistant_content}"
                # Generate a deterministic ID based on session + content hash
                import hashlib
                doc_id = f"turn_{session_id or self.session_id}_{hashlib.sha256(document.encode()).hexdigest()[:16]}"
                self.collection.upsert(
                    documents=[document],
                    ids=[doc_id],
                    metadatas=[{"session_id": session_id or self.session_id, "source": "hermes_sync_turn"}],
                )
                logger.info("[MEMPALACE] SYNC_TURN SUCCESS doc_id=%s", doc_id)
            except Exception as e:
                logger.warning("[MEMPALACE] SYNC_TURN FAILED: %s", e)

        t = threading.Thread(target=_sync, daemon=True)
        t.start()

    def get_tool_schemas(self) -> List[dict]:
        return []

    def handle_tool_call(self, name: str, args: dict, **kwargs) -> Any:
        return None

    def on_session_end(self, messages: List[dict]) -> None:
        pass

    def shutdown(self) -> None:
        pass


def register(ctx) -> None:
    ctx.register_memory_provider(MemPalaceProvider())
