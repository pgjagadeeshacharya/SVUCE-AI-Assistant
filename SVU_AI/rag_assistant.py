import os
from dotenv import load_dotenv
from typing import List, Tuple

from flask import Flask, render_template, request, jsonify
from google import genai
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# ==============================
# CONFIG
# ==============================
DATA_PATH = "college_data.txt"
LEGACY_DATA_PATH = "data/college_data.txt"
PERSIST_DIR = "chroma_db"
TOP_K = 5

load_dotenv()

app = Flask(__name__, static_folder="static", template_folder="templates")

# Global variables to avoid reloading data for every request
db = None
client = None


# ==============================
# LOAD & SPLIT DATA
# ==============================
def load_and_split_documents(file_path: str):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"{file_path} not found")

    loader = TextLoader(file_path)
    documents = loader.load()

    if not documents:
        raise ValueError(f"No documents loaded from {file_path}")

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError(f"No chunks generated from {file_path}")

    for chunk in chunks:
        chunk.metadata["source"] = file_path

    print(f"Loaded {len(documents)} document(s), split into {len(chunks)} chunk(s)")
    return chunks


# ==============================
# VECTOR DB
# ==============================
def get_vector_db(docs):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

    if os.path.exists(PERSIST_DIR):
        print("Loading existing DB...")
        return Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)

    print("Creating new DB...")
    db_ = Chroma.from_documents(docs, embedding_function=embeddings, persist_directory=PERSIST_DIR)
    db_.persist()
    return db_


# ==============================
# RETRIEVAL
# ==============================
def retrieve_documents(db_, query: str) -> List[Tuple[str, float]]:
    results = db_.similarity_search_with_score(query, k=TOP_K)
    if not results:
        return []
    return [(doc.page_content, score) for doc, score in results]


# ==============================
# SIMPLE RERANK (manual scoring)
# ==============================
def rerank(query: str, docs: List[Tuple[str, float]]) -> List[str]:
    sorted_docs = sorted(docs, key=lambda x: x[1])
    return [doc for doc, _ in sorted_docs[:3]]


# ==============================
# GENERATION
# ==============================
def generate_answer(client_, context: str, question: str):
    prompt = f"""
You are an AI assistant for SVU College.

RULES:
- Answer ONLY from context
- Be concise and clear
- If unsure, say: \"I don't have enough information\"

Context:
{context}

Question:
{question}

Answer:
"""

    response = client_.models.generate_content(model="gemini-2.5-flash", contents=prompt)
    return getattr(response, "text", str(response))


# ==============================
# APP SETUP
# ==============================

def init_app():
    global db, client

    if db is not None and client is not None:
        return

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY missing in .env")

    dataset_file = DATA_PATH if os.path.exists(DATA_PATH) else LEGACY_DATA_PATH
    if not os.path.exists(dataset_file):
        raise FileNotFoundError(f"Neither {DATA_PATH} nor {LEGACY_DATA_PATH} found. Put data in one path.")

    docs = load_and_split_documents(dataset_file)
    db = get_vector_db(docs)
    client = genai.Client(api_key=api_key)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.get_json(force=True)
    query = data.get("query", "").strip()

    if not query:
        return jsonify({"error": "Empty query"}), 400

    try:
        init_app()
        retrieved = retrieve_documents(db, query)
        if not retrieved:
            answer = "I don't have enough information about that topic in SVU data."
        else:
            top_docs = rerank(query, retrieved)
            context = "\n\n".join(top_docs)
            answer = generate_answer(client, context, query)

        return jsonify({"query": query, "answer": answer})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    try:
        init_app()
        print("✅ SVU RAG server starting at http://127.0.0.1:8000")
        app.run(host="127.0.0.1", port=8000, debug=False)
    except Exception as e:
        print(f"Startup error: {e}")
