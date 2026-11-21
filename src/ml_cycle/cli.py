"""Entry point for `python -m ml_cycle.cli` (ADR-004): a thin shim over the CLI adapter."""

from ml_cycle.adapters.inbound.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
