"""Shortcut for the bundled knowledge base."""

from app.core.config import get_settings
from scripts.ingest import main

if __name__ == "__main__":
    main(["--path", get_settings().sample_kb_dir])
