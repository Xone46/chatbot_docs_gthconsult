# backend/main.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import openai
import chromadb
from sentence_transformers import SentenceTransformer
from chromadb.config import Settings

openai.api_key = "VOTRE_CLE_OPENAI_ICI"  # 🔑

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Base vectorielle
client = chromadb.Client(Settings(chroma_db_impl="duckdb+parquet", persist_directory="./vector_db"))
collection = client.get_collection("company_docs")

# Modèle embeddings
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

class Question(BaseModel):
    question: str

@app.post("/chat")
async def chat(q: Question):
    query_embedding = model.encode([q.question]).tolist()[0]
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )
    context_text = " ".join([doc for doc in results['documents'][0]])

    try:
        response = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "Tu es un assistant expert GTHConsult. Réponds uniquement à partir du contexte fourni."},
                {"role": "user", "content": f"Voici le contexte : {context_text}\nQuestion : {q.question}"}
            ],
            max_tokens=500,
            temperature=0
        )
        answer = response.choices[0].message.content.strip()
    except Exception as e:
        answer = f"Erreur lors de l'appel à OpenAI : {e}"

    return {"answer": answer}