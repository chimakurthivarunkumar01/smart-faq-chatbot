import re
import time
import logging
from typing import List, Tuple
from openai import OpenAI
from endee import Endee, Precision

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

INDEX_NAME = "faq_knowledge_base"
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536
CHUNK_SIZE = 400
CHUNK_OVERLAP = 80
BATCH_SIZE = 100


class RAGPipeline:

    def __init__(self, endee_url: str = "http://localhost:8080", openai_api_key: str = ""):
        self.openai_client = OpenAI(api_key=openai_api_key)
        self.endee_client = Endee()
        self.endee_client.set_base_url(f"{endee_url.rstrip('/')}/api/v1")
        self._ensure_index()
        logger.info("RAGPipeline initialized. Endee URL: %s", endee_url)

    def _ensure_index(self):
        try:
            existing = self.endee_client.list_indexes()
            names = [idx.get("name") if isinstance(idx, dict) else idx for idx in existing]
            if INDEX_NAME not in names:
                self.endee_client.create_index(
                    name=INDEX_NAME,
                    dimension=EMBEDDING_DIM,
                    space_type="cosine",
                    precision=Precision.INT8
                )
                logger.info("Created new Endee index: %s", INDEX_NAME)
            else:
                logger.info("Endee index already exists: %s", INDEX_NAME)
        except Exception as e:
            raise RuntimeError(f"Failed to connect to Endee: {e}")

    def _chunk_text(self, text: str) -> List[str]:
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        chunks = []
        current_chunk = ""

        for sentence in sentences:
            if len(current_chunk) + len(sentence) <= CHUNK_SIZE:
                current_chunk += " " + sentence if current_chunk else sentence
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                words = current_chunk.split()
                overlap_text = " ".join(words[-CHUNK_OVERLAP // 5:]) if words else ""
                current_chunk = overlap_text + " " + sentence if overlap_text else sentence

        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        return [c for c in chunks if len(c) > 20]

    def _embed(self, texts: List[str], retries: int = 3) -> List[List[float]]:
        for attempt in range(retries):
            try:
                response = self.openai_client.embeddings.create(
                    model=EMBEDDING_MODEL,
                    input=texts
                )
                return [item.embedding for item in response.data]
            except Exception as e:
                if attempt < retries - 1:
                    wait = 2 ** attempt
                    logger.warning("Embedding attempt %d failed. Retrying in %ds. Error: %s", attempt + 1, wait, e)
                    time.sleep(wait)
                else:
                    raise RuntimeError(f"Embedding failed after {retries} attempts: {e}")

    def ingest_text(self, text: str) -> int:
        chunks = self._chunk_text(text)
        if not chunks:
            logger.warning("No chunks produced from input text.")
            return 0

        index = self.endee_client.get_index(name=INDEX_NAME)
        total = 0

        for i in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[i:i + BATCH_SIZE]
            embeddings = self._embed(batch)

            vectors = [
                {
                    "id": f"chunk_{i + j}",
                    "vector": embeddings[j],
                    "meta": {
                        "text": batch[j],
                        "chunk_index": i + j
                    }
                }
                for j in range(len(batch))
            ]

            index.upsert(vectors)
            total += len(vectors)
            logger.info("Upserted batch %d: %d vectors (total so far: %d)", i // BATCH_SIZE + 1, len(vectors), total)

        logger.info("Ingestion complete. Total chunks stored: %d", total)
        return total

    def query(self, question: str, top_k: int = 3) -> Tuple[str, List[str]]:
        if not question.strip():
            return "Please enter a valid question.", []

        q_embedding = self._embed([question])[0]

        index = self.endee_client.get_index(name=INDEX_NAME)
        results = index.query(vector=q_embedding, top_k=top_k)

        if not results:
            return "I couldn't find relevant information in the knowledge base.", []

        sources = []
        context_parts = []
        for r in results:
            meta = r.meta if hasattr(r, "meta") else r.get("meta", {})
            text = meta.get("text", "")
            if text:
                context_parts.append(text)
                sources.append(text[:120] + "..." if len(text) > 120 else text)

        context = "\n\n".join(context_parts)

        system_prompt = (
            "You are a helpful FAQ assistant. Answer the user's question ONLY using "
            "the provided context. If the answer is not in the context, say so clearly. "
            "Be concise and accurate."
        )
        user_prompt = f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"

        response = self.openai_client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.2,
            max_tokens=512
        )

        answer = response.choices[0].message.content.strip()
        logger.info("Query answered. Sources used: %d", len(sources))
        return answer, sources

    def clear_index(self):
        try:
            self.endee_client.delete_index(name=INDEX_NAME)
            logger.info("Index deleted: %s", INDEX_NAME)
        except Exception:
            pass
        self._ensure_index()

    def get_stats(self) -> dict:
        try:
            index = self.endee_client.get_index(name=INDEX_NAME)
            return index.stats()
        except Exception as e:
            return {"error": str(e)}
