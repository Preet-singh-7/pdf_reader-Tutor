# Study Assistant — Web UI

## Quick Start (3 steps)

### 1. Install packages
```
pip install flask pymupdf faiss-cpu sentence-transformers werkzeug requests
```

### 2. Start Ollama (in a separate terminal)
```
ollama serve
```
First time only — pull the model:
```
ollama pull tinyllama
```

### 3. Run the app
```
python app.py
```
Then open → http://localhost:5000

## How to use
1. Drag & drop any lecture PDF onto the upload area
2. Click "Summarize document" for a quick overview
3. Type any question in the chat box and press Enter

## Files
```
study_assistant_ui/
├── app.py           ← backend (Flask + FAISS + Ollama)
├── requirements.txt
├── README.md
└── static/
    └── index.html   ← full UI
```
