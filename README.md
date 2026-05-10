# 💬 WhatsApp Memory RAG

> My first GenAI project! I'm learning about Retrieval-Augmented Generation (RAG) and built this to ask questions about my own WhatsApp conversations using a local LLM.

RAG is a technique where you give an AI access to your own documents (in this case, chat exports) so it can answer questions based on real information instead of just guessing.

---

## What it does

1. You export your WhatsApp chats as `.txt` files
2. The app reads them, cleans up the timestamps, and splits them into small chunks
3. Each chunk is converted into a "vector" (a list of numbers that represent meaning) and stored in a local database
4. When you ask a question, the app finds the most relevant chat messages and sends them to the LLM along with your question
5. The LLM reads those messages and gives you an answer

This all runs **100% on your own computer** — no API keys, no data sent to the cloud.

---

## Tech Stack

| Tool | What it does |
|---|---|
| [Ollama](https://ollama.com/) | Runs LLMs locally on your machine |
| `qwen2.5:7b` | The LLM that reads context and generates answers |
| `nomic-embed-text` | Converts text into vectors for similarity search |
| [ChromaDB](https://www.trychroma.com/) | Stores and searches through the vectors |
| [LangChain](https://python.langchain.com/) | Connects all the pieces together |
| [Streamlit](https://streamlit.io/) | The chat UI in your browser |

---

## Setup

### 1. Install Ollama

Download and install from [ollama.com](https://ollama.com/), then pull the models:

```bash
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

### 2. Install Python dependencies

```bash
# Using uv (recommended — fast package manager)
uv sync

# Or using pip
pip install -r requirments.txt
```

### 3. Export your WhatsApp chats

In WhatsApp:
- Open a chat → three dots → **More** → **Export chat** → **Without media**
- Save the `.txt` file into the `data/` folder

### 4. Run the ingest step (one time only)

This reads your chats, cleans them, and builds the vector database:

```bash
python src/ingest.py
```

You'll see progress printed step by step. This may take a minute depending on how many messages you have.

### 5. Launch the app

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501` and start asking questions!

---

## Project Structure

```
WhatsApp Memory RAG/
│
├── data/                   ← Put your WhatsApp .txt exports here
│
├── src/
│   ├── ingest.py           ← Step 1: Load, clean, chunk, and embed chats
│   └── rag.py              ← Step 2: RAG chain (retriever + LLM + prompt)
│
├── chroma_db/              ← Vector database (auto-created by ingest.py)
├── app.py                  ← Streamlit chat UI — run this
├── pyproject.toml          ← Project config
└── requirments.txt         ← Python dependencies
```

---

## How RAG works (simplified)

```
Your question
     ↓
Search ChromaDB for similar chat messages
     ↓
Take the top 3 most relevant messages
     ↓
Send them + your question to qwen2.5:7b
     ↓
LLM reads the messages and answers your question
```

The key insight: the LLM doesn't memorize your chats — it reads the relevant ones fresh every time you ask a question. That's what makes it accurate instead of hallucinating.

---

## Example questions you can ask

- *"What did we plan for the Goa trip?"*
- *"Did anyone share a recipe recently?"*
- *"What was the homework assignment mentioned last week?"*

---

## Notes

- The `data/` folder and `chroma_db/` are in `.gitignore` — your private chats will never be accidentally pushed to GitHub
- Re-run `python src/ingest.py` whenever you add new chat files
- The LLM runs locally so responses may take a few seconds depending on your hardware

---

*Learning GenAI one project at a time 🚀*
