import os
import fitz
import faiss
import numpy as np
import requests
import json
from flask import Flask, request, jsonify, send_from_directory
from sentence_transformers import SentenceTransformer
from werkzeug.utils import secure_filename
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__, static_folder='static')
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Global state
embed_model = SentenceTransformer('all-MiniLM-L6-v2')
faiss_index = None
chunks = []
doc_name = ""

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "tinyllama"

def load_pdf(path):
    doc = fitz.open(path)
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()
    return text

def chunk_text(text, chunk_size=400, overlap=50):
    words = text.split()
    result = []
    start = 0
    while start < len(words):
        result.append(" ".join(words[start:start+chunk_size]))
        start += chunk_size - overlap
    return result

def build_index(chunk_list):
    embeddings = embed_model.encode(chunk_list, convert_to_numpy=True)
    dim = embeddings.shape[1]
    idx = faiss.IndexFlatL2(dim)
    idx.add(embeddings)
    return idx

def semantic_search(query, top_k=3):
    q_vec = embed_model.encode([query], convert_to_numpy=True)
    distances, indices = faiss_index.search(q_vec, top_k)
    return [chunks[i] for i in indices[0]]

def ask_ollama(prompt):
    try:
        r = requests.post(OLLAMA_URL,
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
            timeout=60)
        return r.json().get("response", "").strip()
    except Exception as e:
        return f"Error contacting Ollama: {e}"

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/upload', methods=['POST'])
def upload():
    global faiss_index, chunks, doc_name
    if 'file' not in request.files:
        return jsonify({'error': 'No file'}), 400
    f = request.files['file']
    if not f.filename.endswith('.pdf'):
        return jsonify({'error': 'Only PDF files allowed'}), 400
    fname = secure_filename(f.filename)
    path = os.path.join(UPLOAD_FOLDER, fname)
    f.save(path)
    text = load_pdf(path)
    chunks = chunk_text(text)
    faiss_index = build_index(chunks)
    doc_name = fname
    word_count = len(text.split())
    return jsonify({'success': True, 'filename': fname,
                    'chunks': len(chunks), 'words': word_count})

@app.route('/summarize', methods=['POST'])
def summarize():
    if faiss_index is None:
        return jsonify({'error': 'No document loaded'}), 400
    text_for_summary = " ".join(chunks[:5])
    prompt = f"Summarize the following text in 4-5 sentences:\n\n{text_for_summary}"
    summary = ask_ollama(prompt)
    return jsonify({'summary': summary})

@app.route('/ask', methods=['POST'])
def ask():
    if faiss_index is None:
        return jsonify({'error': 'No document loaded'}), 400
    data = request.json
    question = data.get('question', '').strip()
    if not question:
        return jsonify({'error': 'Empty question'}), 400
    top_chunks = semantic_search(question, top_k=2)
    context = " ".join(top_chunks)
    prompt = f"Using only the context below, answer the question briefly.\n\nContext: {context}\n\nQuestion: {question}\nAnswer:"
    answer = ask_ollama(prompt)
    return jsonify({'answer': answer, 'context': context[:300] + '...'})

@app.route('/status', methods=['GET'])
def status():
    try:
        requests.get("http://localhost:11434", timeout=2)
        ollama_ok = True
    except:
        ollama_ok = False
    return jsonify({
        'ollama': ollama_ok,
        'doc_loaded': faiss_index is not None,
        'doc_name': doc_name,
        'chunks': len(chunks)
    })

if __name__ == '__main__':
    print("Starting Study Assistant UI at http://localhost:5000")
    app.run(debug=False, port=5000)
