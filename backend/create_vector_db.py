# backend/create_vector_db.py
import os
from glob import glob
import docx
import pandas as pd
import pdfplumber
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings

# Initialisation ChromaDB
client = chromadb.Client(Settings(chroma_db_impl="duckdb+parquet", persist_directory="vector_db"))
collection_name = "company_docs"

# Supprimer ancienne collection si existante
if collection_name in [c.name for c in client.list_collections()]:
    client.delete_collection(collection_name)

collection = client.create_collection(name=collection_name)

# Modèle embeddings
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def read_docx(file_path):
    doc = docx.Document(file_path)
    return "\n".join([p.text for p in doc.paragraphs])

def read_pdf(file_path):
    text = ""
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            text += page.extract_text() + "\n"
    return text

def read_txt(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()

def read_excel(file_path):
    df = pd.read_excel(file_path)
    return df.astype(str).apply(lambda x: " ".join(x), axis=1).str.cat(sep="\n")

# Parcours fichiers
data_dir = "../chatbot_docs"
file_readers = {
    ".pdf": read_pdf,
    ".docx": read_docx,
    ".txt": read_txt,
    ".xlsx": read_excel,
}

print("📄 Création de la base vectorielle...")
for ext, reader in file_readers.items():
    for file in glob(f"{data_dir}/**/*{ext}", recursive=True):
        try:
            text = reader(file)
            if text.strip():
                collection.add(
                    documents=[text],
                    ids=[os.path.basename(file)],
                    embeddings=model.encode([text]).tolist()
                )
                print(f"Processed: {os.path.basename(file)}")
        except Exception as e:
            print(f"Erreur {file}: {e}")

# Persist
client.persist()
print("✅ Base vectorielle créée automatiquement !")