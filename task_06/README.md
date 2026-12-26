# Task 06 · DACA Chatbot API

This FastAPI exercise uses the Agents SDK with Gemini. The chat endpoint is a local teaching example. Keep it off the public internet until authentication and usage limits are in place.

## Local configuration

Set `GEMINI_API_KEY` in the server environment. For development, copy
`task_06/.env.example` to `task_06/.env` from the repository root and fill in the local
copy only. A process environment variable takes precedence. Keep the tracked
template empty and use a separate key for each deployment.

## Offline checks

Run these commands at the repository root in a fresh Python 3.12 environment on Linux.
The dependency install uses the package index. Tests use fake provider responses
and require no API key.

```bash
python scripts/check_hygiene.py
python -m pip install --require-hashes --only-binary=:all: -r requirements-dev.txt
python -m ruff check task_06/main.py scripts tests
python -m pytest -q --disable-socket --allow-unix-socket
```

The hygiene check reads the Git index. Stage the intended files before running it.
If a key has ever been public, revoke it at the provider and review its usage.
