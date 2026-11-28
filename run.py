from app.services.ingestion import chunk_documents, load_file
from pathlib import Path
from app.rag.vectorstore import add_documents


docs = load_file(Path("data/sample_kb/company_handbook.md"))
docs = chunk_documents(docs)
add_documents(docs)
