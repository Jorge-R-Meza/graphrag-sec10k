"""GraphRAG CLI wrapper that loads my-project/.env and the OS trust store.

Run from the repo root as:
    uv run python my-project/run_graphrag.py index --root my-project
    uv run python my-project/run_graphrag.py query --root my-project --method global \\
        --query "..."
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Inject the OS trust store into Python's SSL globally. Required on corporate
# networks that MITM TLS: certifi's bundle doesn't include the corp CA.
try:
    import truststore  # type: ignore[import]

    truststore.inject_into_ssl()
except ImportError:
    pass

# Load my-project/.env BEFORE the config loader sees any ${VAR} references.
try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env", override=True)
except ImportError:
    pass

from graphrag.cli.main import app  # noqa: E402


if __name__ == "__main__":
    app(prog_name="graphrag")
