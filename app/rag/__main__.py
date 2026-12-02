"""Module entrypoint for `python -m app.rag`."""

from __future__ import annotations

from app.rag.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
