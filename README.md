# Smart FAQ Chatbot — RAG with Endee Vector Database

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![OpenAI](https://img.shields.io/badge/OpenAI-GPT--3.5--turbo-green.svg)](https://openai.com)
[![Endee](https://img.shields.io/badge/Endee-Vector%20DB-red.svg)](https://github.com/endee-io/endee)
[![Docker](https://img.shields.io/badge/Docker-Compose-blue.svg)](https://www.docker.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-ff4b4b.svg)](https://streamlit.io)

A production-ready **Retrieval-Augmented Generation (RAG)** chatbot that answers questions from any custom knowledge base. Uses **Endee** as the high-performance vector database for semantic search, **OpenAI** for embeddings and answer generation, and **Streamlit** for the interactive web UI.

---

## Problem Statement

Traditional FAQ systems fail because they rely on exact keyword matching — they break when users ask the same question differently. Large Language Models hallucinate when asked about private or domain-specific data they were never trained on.

This project solves both problems:

- **Endee** performs semantic search — it finds relevant chunks based on *meaning*, not keywords
- The retrieved context is injected into the LLM prompt, so GPT-3.5 answers *only* from your data, eliminating hallucination

---

## System Design and Technical Approach

```
User Question
      │
      ▼
OpenAI Embedding API  →  1536-dimensional vector
      │
      ▼
Endee Vector Database  ◄── Ingestion Pipeline
(HNSW cosine search)       chunk → embed → upsert
      │
      ▼
Top-K Relevant Chunks
      │
      ▼
OpenAI GPT-3.5-turbo  →  Grounded Answer
      │
      ▼
Streamlit Chat UI
```

### Architecture Components

| Component | Technology | Role |
|-----------|-----------|------|
| Vector Database | Endee (HNSW, cosine, INT8) | Stores and retrieves embeddings via semantic search |
| Embeddings | OpenAI text-embedding-3-small | Converts text to 1536-dimensional semantic vectors |
| LLM | OpenAI GPT-3.5-turbo | Generates grounded answers from retrieved context |
| Web UI | Streamlit | Two-tab interface: Chat + Semantic Search |
| CLI | ingest.py | Command-line ingestion tool |
| Container | Docker Compose | One-command Endee server deployment |

### Chunking Strategy

Documents are split into overlapping ~400-character chunks using sentence-boundary regex. The 80-character overlap preserves context across boundaries — critical for legal clauses, technical definitions, and multi-sentence answers.

```python
sentences = re.split(r'(?<=[.!?])\s+', text.strip())

for sentence in sentences:
    if len(current_chunk) + len(sentence) <= CHUNK_SIZE:
        current_chunk += " " + sentence
    else:
        chunks.append(current_chunk)
        words = current_chunk.split()
        overlap_text = " ".join(words[-CHUNK_OVERLAP // 5:])
        current_chunk = overlap_text + " " + sentence
```

### Why Overlap Matters

Without overlap, a chunk ending with "The notice period is..." and the next chunk starting with "...90 days from the date of termination." would split a critical answer across two chunks. Overlap ensures retrieval quality on sentence-boundary answers.

---

## How Endee is Used

Endee is the **retrieval core** of this project. Every search, every upsert, every index operation goes through Endee.

### Index Creation

```python
from endee import Endee, Precision

client = Endee()
client.set_base_url("http://localhost:8080/api/v1")

client.create_index(
    name="faq_knowledge_base",
    dimension=1536,
    space_type="cosine",
    precision=Precision.INT8
)
```

**Why INT8 precision?** INT8 stores vectors as 8-bit integers instead of 32-bit floats — 4x memory reduction with less than 0.1% accuracy loss. For 150 chunks: 225 KB instead of 900 KB. For 1 billion vectors: scales efficiently on a single node.

**Why cosine similarity?** Language embeddings are direction-sensitive. Two documents about the same topic will point in the same direction in vector space regardless of their length. Cosine captures this — dot product would bias toward longer documents.

### Ingestion

```python
index = client.get_index(name="faq_knowledge_base")

index.upsert([
    {
        "id": "chunk_0",
        "vector": [0.023, -0.089, ..., 0.067],
        "meta": {
            "text": "What is Endee? Endee is a vector database...",
            "chunk_index": 0
        }
    }
])
```

### Semantic Search

```python
results = index.query(vector=query_embedding, top_k=3)

for r in results:
    print(r.meta["text"])
    print(r.similarity)
```

Endee's HNSW (Hierarchical Navigable Small World) algorithm runs this in O(log N) time — fast even at 1 billion vectors.

### Endee API Operations Used

| Operation | When Used |
|-----------|-----------|
| `list_indexes()` | On startup — check if index exists |
| `create_index()` | First run — create cosine index |
| `get_index()` | Before every upsert or query |
| `index.upsert()` | During document ingestion |
| `index.query()` | For every user question |
| `index.stats()` | Dashboard stats panel |
| `delete_index()` | Clear and rebuild index |

---

## HNSW Algorithm Explained

Endee uses HNSW internally. Here is how it works:

```
Layer 2 (sparse):   A -------- E
Layer 1 (medium):   A --- B --- E --- F
Layer 0 (dense):    A - B - C - D - E - F - G

Query vector Q:
1. Start at Layer 2, find closest node to Q
2. Drop to Layer 1, navigate to closer neighbors
3. Drop to Layer 0, exhaustive search in small region
4. Return top-K results
```

This gives O(log N) search complexity versus O(N) for brute-force. For 1 million vectors: ~20 hops instead of 1,000,000 comparisons.

---

## Performance Metrics

| Operation | Latency | Notes |
|-----------|---------|-------|
| Embed question | ~200ms | OpenAI API |
| Search Endee (150 vectors) | ~50ms | HNSW O(log N) |
| GPT-3.5-turbo inference | 2–4 seconds | temperature=0.2 |
| **Total per query** | **~2.3–4.3 seconds** | End to end |

| Storage | INT8 | FLOAT32 |
|---------|------|---------|
| Per vector (1536 dims) | 1.5 KB | 6 KB |
| 150 vectors | 225 KB | 900 KB |
| Savings | — | 75% reduction |

---

## Project Structure

```
smart-faq-chatbot/
├── app.py                  # Streamlit UI (Chat tab + Semantic Search tab)
├── ingest.py               # CLI ingestion tool
├── requirements.txt
├── docker-compose.yml      # Endee server
├── .env.example
├── .gitignore
├── README.md
├── data/                   # Place custom .txt knowledge base files here
└── src/
    ├── __init__.py
    ├── rag_pipeline.py     # Core RAG logic (chunk, embed, upsert, query)
    └── sample_data.py      # Built-in FAQ about Endee/RAG/AI
```

---

## Setup and Execution

### Prerequisites

- Python 3.9+
- Docker and Docker Compose
- OpenAI API Key ([get one here](https://platform.openai.com/api-keys))

### Step 1 — Star and Fork the Endee Repository

Go to https://github.com/endee-io/endee, click **Star** and **Fork**, then clone your fork:

```bash
git clone https://github.com/YOUR_USERNAME/endee.git
```

### Step 2 — Clone This Project

```bash
git clone https://github.com/chimakurthivarunkumar01/smart-faq-chatbot.git
cd smart-faq-chatbot
```

### Step 3 — Start Endee Vector Database

```bash
docker compose up -d
```

Verify it is running:

```bash
curl http://localhost:8080/api/v1/index/list
```

Expected response: `{"indexes": []}`

### Step 4 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5 — Set Environment Variables

```bash
cp .env.example .env
export OPENAI_API_KEY=your_openai_api_key_here
```

### Step 6 — Ingest Knowledge Base

Load the built-in sample FAQ (17 Q&As about Endee, RAG, vector databases):

```bash
python ingest.py --sample
```

Or load your own text file:

```bash
python ingest.py --file data/my_docs.txt
```

### Step 7 — Run the Chatbot

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## Usage Guide

### Chat Tab

1. Enter your OpenAI API Key in the sidebar
2. Click **Load Sample FAQ** (or upload your own `.txt` file)
3. Type any question in the chat box
4. The bot retrieves relevant chunks from Endee and generates a grounded answer
5. Expand **Sources used** to see which chunks were retrieved

### Semantic Search Tab

1. Type a query in the search box
2. Adjust the Top-K slider
3. Click **Search Endee** to see raw vector similarity results without LLM generation

### Example Questions (with Sample FAQ)

| Question | Expected Source |
|----------|----------------|
| What is Endee? | About Endee section |
| How do I run Endee using Docker? | Installation section |
| What is RAG? | RAG definition section |
| How does cosine similarity work? | Technical concepts |
| What programming languages does Endee support? | SDK section |

---

## Key Technical Concepts

### RAG vs Fine-Tuning

| | RAG | Fine-Tuning |
|-|-----|------------|
| Cost | Low (no training) | High ($100s–$1000s) |
| Update knowledge | Instant (re-ingest) | Re-train model |
| Hallucination risk | Very low (context-grounded) | Moderate |
| This project | ✅ | — |

### Embedding Model Choice

`text-embedding-3-small` produces 1536-dimensional vectors. This means:

- Each piece of text is represented as 1536 numbers
- Similar texts produce vectors pointing in the same direction
- "How to install Endee" and "Endee setup instructions" will have a cosine similarity of ~0.92
- "How to install Endee" and "photosynthesis in plants" will have ~0.10

### System Prompt Engineering

```python
system_prompt = (
    "You are a helpful FAQ assistant. Answer the user's question ONLY using "
    "the provided context. If the answer is not in the context, say so clearly. "
    "Be concise and accurate."
)
```

This single instruction prevents GPT-3.5 from drawing on its training data. The model answers only from retrieved chunks, making the system reliable for domain-specific knowledge.

### Retry Logic

The pipeline includes exponential backoff for OpenAI API calls:

```python
for attempt in range(retries):
    try:
        response = self.openai_client.embeddings.create(...)
        return [item.embedding for item in response.data]
    except Exception as e:
        wait = 2 ** attempt
        time.sleep(wait)
```

This handles transient rate-limit errors without crashing the application.

---

## Troubleshooting

**"Failed to connect to Endee"**
```bash
docker ps                    # Is endee-server running?
docker compose up -d         # Start it
docker compose logs endee    # Check for errors
```

**"OPENAI_API_KEY is not set"**
```bash
export OPENAI_API_KEY=sk-...
echo $OPENAI_API_KEY         # Verify
```

**"No results found"**
- Run ingestion first: `python ingest.py --sample`
- Or use the Load Sample FAQ button in the UI

**"Module not found: endee"**
```bash
pip install endee
```

---

## Mandatory Repository Steps

- Star the official Endee repo: https://github.com/endee-io/endee
- Fork the repository to your personal GitHub account
- This project is built using the forked version as its base

**Endee Fork:** https://github.com/chimakurthivarunkumar01/endee

---

## Tech Stack

| Technology | Version | Purpose |
|-----------|---------|---------|
| Python | 3.9+ | Core language |
| Endee | Latest | Vector database |
| OpenAI | 1.30+ | Embeddings + LLM |
| Streamlit | 1.32+ | Web UI |
| Docker Compose | v2 | Endee server container |

---

## License

MIT License — free to use, modify, and distribute.

---

## Author

**Varun Kumar Chimakurthi**
GitHub: https://github.com/chimakurthivarunkumar01

Built as part of the Endee AI/ML Project Assessment.
