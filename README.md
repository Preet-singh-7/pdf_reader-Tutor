# Study Assistant — Web UI

A local web app with drag-and-drop PDF upload, semantic search, and Q&A powered by Ollama.

## Setup

### 1. Install Python dependencies
```bash
pip3 install flask pymupdf faiss-cpu sentence-transformers transformers torch werkzeug requests
```

### 2. Make sure Ollama is running
```bash
# In one terminal:
ollama serve

# Pull the model (first time only):
ollama pull tinyllama
```

### 3. Run the app
```bash
python3 app.py
```

### 4. Open in browser
Go to: http://localhost:5000

## Features
- Drag & drop PDF upload
- Auto-indexing with FAISS (Exp 3.1)
- Document summarization with Ollama (local, no API key)
- Chat-style Q&A — ask anything about your PDF
- Live status indicators (Ollama + document loaded)
- All processing is 100% local — no internet needed after setup

## File structure
```
study_assistant_ui/
├── app.py              ← Flask backend
├── requirements.txt    ← Python dependencies
├── README.md
├── static/
│   └── index.html      ← Full UI (single file)
└── uploads/            ← PDFs saved here (auto-created)
```
