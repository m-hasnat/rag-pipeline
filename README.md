# vector-store-chroma

A Retrieval-Augmented Generation (RAG) pipeline that answers questions about an AI course document using ChromaDB and GPT-4.

---

## What It Does

Loads a markdown document, splits it into chunks, embeds and stores them in a local ChromaDB vector store, then retrieves the most relevant chunks to answer a question using GPT-4. The model only uses the retrieved context to answer and cites the source lesson at the end of every response.

---

## How to Run

**1. Clone and set up the environment**

```bash
git clone <repo-url>
cd vector-store-chroma

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**2. Set your OpenAI API key**

```bash
export OPENAI_API_KEY="your-api-key-here"
```

**3. Run**

```bash
python main.py
```

On the first run, chunks are embedded and saved to `./ai-lessons-vectorstore`. Subsequent runs load the existing store, skipping re-embedding.

---

## RAG Pipeline

```
document.txt
     │
     ▼
┌─────────────┐
│ TextLoader  │  Load raw text
└─────────────┘
     │
     ▼
┌──────────────────────────┐
│ MarkdownHeaderSplitter   │  Split by ### headers → lesson sections
└──────────────────────────┘
     │
     ▼
┌──────────────────────────┐
│ CharacterTextSplitter    │  Split into 500-char chunks (50 overlap)
└──────────────────────────┘
     │
     ▼
┌──────────────────────────┐
│ OpenAI Embeddings        │  text-embedding-ada-002
└──────────────────────────┘
     │
     ▼
┌──────────────────────────┐
│ ChromaDB (disk)          │  Persist vector store locally
└──────────────────────────┘
     │
  question
     │
     ▼
┌──────────────────────────┐
│ Retriever (top-2)        │  Similarity search
└──────────────────────────┘
     │
     ▼
┌──────────────────────────┐
│ PromptTemplate           │  Inject question + context
└──────────────────────────┘
     │
     ▼
┌──────────────────────────┐
│ GPT-4                    │  Generate answer
└──────────────────────────┘
     │
     ▼
  answer + source lesson
```

---

## Project Structure

```
main.py              ← entry point
rag/
  loader.py          ← document loading and splitting
  vectorstore.py     ← ChromaDB storage and retrieval
  chain.py           ← prompt, chat model, and chain setup
document.txt         ← source document
requirements.txt
```
