from pathlib import Path
from app.core.config import get_settings
from app.services.ingestion import chunk_documents, load_file
from app.rag.vectorstore import add_documents

settings = get_settings()

folder = Path(settings.sample_kb_dir)
files = [p for p in folder.iterdir() if p.is_file()]

all_docs=[]

for path in files :
    all_docs.extend(load_file(path))
chunks = chunk_documents(all_docs)
ids = add_documents(chunks) #isse pinecone me add hoga aur ids return honge jo ki chunks ke corresponding honge
print(f"Indexed {len(files)} files-> {len(chunks)} chunks with ids: {ids}")
