"""MemPalace memory provider plugin for Hermes Agent.

Wraps the MemPalace Python package (mempalace) as a Hermes MemoryProvider.
Uses mempalace.palace.get_collection() for ChromaDB-backed memory storage.

Install:
    uv pip install mempalace
    # or
    pip install mempalace

Then activate via `hermes memory setup` or set in config.yaml:
    memory:
      provider: mempalace
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
from typing import Any, Dict, List, Optional

from agent.memory_provider import MemoryProvider

logger = logging.getLogger(__name__)

# Default palace path — matches mempalace CLI default
_DEFAULT_PALACE_PATH = os.path.expanduser("~/.mempalace/palace")


class MemPalaceProvider(MemoryProvider):
    """MemPalace memory provider for Hermes Agent.

    Stores conversation turns in ChromaDB via MemPalace and retrieves
    relevant context via semantic search.
    """

    @property
    def name(self) -> str:
        return "mempalace"

    def is_available(self) -> bool:
        """Check if mempalace is installed and importable."""
        try:
            import mempalace.palace  # noqa: F401
            return True
        except ImportError:
            logger.debug("mempalace not installed — run: uv pip install mempalace")
            return False

    def initialize(self, session_id: str, **kwargs) -> None:
        """Initialize the provider for a session.

        kwargs:
            - palace_path: Path to the MemPalace ChromaDB directory.
                           Defaults to ~/.mempalace/palace
            - hermes_home: The active HERMES_HOME directory path.
            - platform: "cli", "telegram", "discord", etc.
        """
        import mempalace.palace as palace

        self.palace = palace
        self.palace_path = kwargs.get("palace_path", _DEFAULT_PALACE_PATH)
        self.session_id = session_id

        # Get or create the default collection
        try:
            self.collection = palace.get_collection(self.palace_path)
            doc_count = self.collection.count()
            logger.info(
                "[mempalace] initialized session=%s palace=%s docs=%d",
                session_id, self.palace_path, doc_count,
            )
        except Exception as e:
            logger.error("[mempalace] failed to initialize collection: %s", e)
            raise

    def get_config_schema(self) -> List[Dict[str, Any]]:
        """Return config fields for `hermes memory setup`."""
        return [
            {
                "key": "palace_path",
                "label": "Palace path",
                "description": "Directory where MemPalace stores ChromaDB data",
                "type": "string",
                "default": _DEFAULT_PALACE_PATH,
                "required": False,
            }
        ]

    def save_config(self, values: Dict[str, Any], hermes_home: str) -> None:
        """No native config file — palace_path is stored in config.yaml."""
        pass

    def system_prompt_block(self) -> str:
        """No static system prompt block."""
        return ""

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        """Recall relevant context for the upcoming turn.

        Returns formatted text to inject as context, or empty string
        if nothing relevant.
        """
        if not hasattr(self, "collection") or self.collection is None:
            return ""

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
                logger.debug(
                    "[mempalace] prefetch session=%s query=%.30s... docs=%d",
                    session_id or self.session_id, query, len(docs),
                )
                return "\n\n---\n\n".join(docs)
        except Exception as e:
            logger.warning("[mempalace] prefetch failed: %s", e)
        return ""

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        """No background prefetch queueing."""
        pass

    def sync_turn(
        self,
        user_content: str,
        assistant_content: str,
        *,
        session_id: str = "",
    ) -> None:
        """Persist a completed turn to MemPalace.

        Runs in a background thread to avoid blocking.
        """
        if not hasattr(self, "collection") or self.collection is None:
            return

        def _sync() -> None:
            try:
                document = f"User: {user_content}\nAssistant: {assistant_content}"
                # Deterministic ID based on session + content hash
                content_hash = hashlib.sha256(document.encode()).hexdigest()[:16]
                doc_id = f"turn_{session_id or self.session_id}_{content_hash}"

                self.collection.upsert(
                    documents=[document],
                    ids=[doc_id],
                    metadatas=[{
                        "session_id": session_id or self.session_id,
                        "source": "hermes_sync_turn",
                    }],
                )
                logger.debug("[mempalace] sync_turn doc_id=%s", doc_id)
            except Exception as e:
                logger.warning("[mempalace] sync_turn failed: %s", e)

        t = threading.Thread(target=_sync, daemon=True)
        t.start()

    def get_tool_schemas(self) -> List[dict]:
        """No tools exposed."""
        return []

    def handle_tool_call(self, name: str, args: dict, **kwargs) -> Any:
        """No tools to handle."""
        return None

    def on_session_end(self, messages: List[dict]) -> None:
        """No session-end cleanup."""
        pass

    def shutdown(self) -> None:
        """Close the ChromaDB connection if open."""
        if hasattr(self, "collection") and self.collection is not None:
            try:
                self.collection.close()
            except Exception:
                pass


def register(ctx) -> None:
    """Plugin entry point — called by Hermes during plugin discovery."""
    ctx.register_memory_provider(MemPalaceProvider())
