# ─────────────────────────────────────────────
#  Personal Study Assistant — Simple Flask App
#  No API key needed. Uses Ollama + FAISS.
# ─────────────────────────────────────────────

from flask import Flask, request, jsonify, send_from_directory
import fitz                          # PyMuPDF  — read PDFs
import faiss                         # FAISS    — vector search
import numpy as np
import requests, os
from sentence_transformers import SentenceTransformer
from werkzeug.utils import secure_filename

app = Flask(__name__, static_folder="static")

# ── Load embedding model once at startup ──
print("Loading embedding model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
print("Ready.\n")

# ── Global state ──
index  = None   # FAISS index
chunks = []     # list of text chunks
doc    = ""     # document name

# ─────────────────────────────────────────────
#  STEP 1 — Extract text from PDF
# ─────────────────────────────────────────────
def read_pdf(path):
    pdf = fitz.open(path)
    text = ""
    for page in pdf:
        text += page.get_text()
    return text

# ─────────────────────────────────────────────
#  STEP 2 — Split into chunks
# ─────────────────────────────────────────────
def make_chunks(text, size=300, overlap=40):
    words = text.split()
    result = []
    i = 0
    while i < len(words):
        result.append(" ".join(words[i : i + size]))
        i += size - overlap
    return result

# ─────────────────────────────────────────────
#  STEP 3 — Build FAISS index  (Exp 3.1)
# ─────────────────────────────────────────────
def build_index(chunk_list):
    vecs = embedder.encode(chunk_list, convert_to_numpy=True)
    idx  = faiss.IndexFlatL2(vecs.shape[1])
    idx.add(vecs)
    return idx

# ─────────────────────────────────────────────
#  STEP 4 — Find relevant chunks for a query
# ─────────────────────────────────────────────
def search(query, top_k=3):
    q = embedder.encode([query], convert_to_numpy=True)
    _, ids = index.search(q, top_k)
    return " ".join(chunks[i] for i in ids[0])

# ─────────────────────────────────────────────
#  STEP 5 — Ask Ollama (Exp 1 replacement)
# ─────────────────────────────────────────────
def ask_ollama(prompt):
    try:
        r = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": "tinyllama", "prompt": prompt, "stream": False},
            timeout=60
        )
        return r.json().get("response", "").strip()
    except Exception as e:
        return f"Ollama error: {e}"

# ──────────────────────────────────────────────
#  ROUTES
# ──────────────────────────────────────────────
@app.route("/")
def home():
    return send_from_directory("static", "index.html")

# Upload PDF → extract → chunk → index
@app.route("/upload", methods=["POST"])
def upload():
    global index, chunks, doc
    f = request.files.get("file")
    if not f or not f.filename.endswith(".pdf"):
        return jsonify({"error": "Please upload a PDF file"}), 400

    path = os.path.join("uploads", secure_filename(f.filename))
    f.save(path)

    text   = read_pdf(path)
    chunks = make_chunks(text)
    index  = build_index(chunks)
    doc    = f.filename

    return jsonify({
        "ok":     True,
        "name":   doc,
        "words":  len(text.split()),
        "chunks": len(chunks)
    })

# Summarize the document
@app.route("/summarize", methods=["POST"])
def summarize():
    if index is None:
        return jsonify({"error": "Upload a PDF first"}), 400
    snippet = " ".join(chunks[:4])           # use first 4 chunks
    prompt  = f"Summarize this in 4 sentences:\n\n{snippet}"
    return jsonify({"answer": ask_ollama(prompt)})

# Answer a question using RAG
@app.route("/ask", methods=["POST"])
def ask():
    if index is None:
        return jsonify({"error": "Upload a PDF first"}), 400
    q       = request.json.get("q", "").strip()
    context = search(q)
    prompt  = f"Answer briefly using only this context:\n\n{context}\n\nQuestion: {q}"
    return jsonify({"answer": ask_ollama(prompt)})

# Check if Ollama is alive
@app.route("/status")
def status():
    try:
        requests.get("http://localhost:11434", timeout=2)
        ollama = True
    except:
        ollama = False
    return jsonify({"ollama": ollama, "doc": doc, "ready": index is not None})

if __name__ == "__main__":
    os.makedirs("uploads", exist_ok=True)
    print("Open http://localhost:5000 in your browser")
    app.run(port=5000)
