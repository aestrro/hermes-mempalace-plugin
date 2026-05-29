# Hermes MemPalace Plugin

MemPalace memory provider for [Hermes Agent](https://github.com/nousresearch/hermes-agent).

Stores conversation turns in ChromaDB via [MemPalace](https://github.com/nousresearch/mempalace) and retrieves relevant context via semantic search.

## Install

### 1. Install dependencies

```bash
uv pip install mempalace
# or
pip install mempalace
```

### 2. Install the plugin

```bash
# Clone into your Hermes plugins directory
git clone https://github.com/aestrro/hermes-mempalace-plugin.git ~/.hermes/plugins/mempalace
```

### 3. Activate

```bash
hermes memory setup
# Select "mempalace" from the list
```

Or manually edit `~/.hermes/config.yaml`:

```yaml
memory:
  provider: mempalace
  mempalace:
    palace_path: ~/.mempalace/palace
```

## How it works

- **sync_turn** — After each user/assistant turn, the conversation is stored in ChromaDB with a deterministic ID
- **prefetch** — Before each turn, relevant past context is retrieved via semantic similarity search
- **session scoping** — All documents are tagged with the session ID for potential future filtering

## Development

```bash
# Install dev dependencies
uv pip install -e ".[dev]"

# Run tests
pytest
```

## Files

- `__init__.py` — `MemPalaceProvider` implementation
- `plugin.yaml` — Plugin manifest (used by Hermes for discovery and dependency install)
- `tests/` — Test suite

## License

MIT
