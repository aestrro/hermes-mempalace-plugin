# Hermes MemPalace Plugin

Hermes Agent memory provider plugin for [MemPalace](https://github.com/nousresearch/mempalace) integration.

## What it does

- **Syncs turns** — Stores user/assistant conversation turns into ChromaDB via MemPalace
- **Prefetch** — Retrieves relevant past context based on semantic similarity

## Files

- `plugin.yaml` — Plugin manifest
- `__init__.py` — `MemPalaceProvider` implementation

## Install

Copy this directory into your Hermes Agent `plugins/` folder:

```bash
cp -r hermes-mempalace-plugin ~/.hermes/plugins/mempalace
```

## Requirements

- `mempalace` Python package installed in the same environment as Hermes Agent
- ChromaDB (handled by MemPalace)
