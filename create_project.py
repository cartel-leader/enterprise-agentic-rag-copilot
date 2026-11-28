from pathlib import Path

root = Path(".")

#folders to create

folders = [
    "app/api",
    "app/core", 
    "app/rag",
    "app/services",
    "data",
    "templates",
    "static",
    "uploads",
    "tests"
]

files = [
    "app/main.py",
    "ingest_sample_kb.py",
    "run.py"
]
#create folder 
for folder in folders:
     (root / folder).mkdir(parents=True, exist_ok=True)

#creating files 
for file in files:
     (root / file).touch(exist_ok=True)     

