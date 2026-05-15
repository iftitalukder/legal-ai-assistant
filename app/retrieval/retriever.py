import chromadb
from sentence_transformers import SentenceTransformer
from pathlib import Path
import json
import re

class DocumentRetriever:
    def __init__(self, db_path="data/vectordb"):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_or_create_collection(
            name="legal_docs",
            metadata={"hnsw:space": "cosine"}
        )

    def index_document(self, extracted: dict):
        """
        Takes the output from DocumentProcessor and indexes it
        into ChromaDB as chunks.
        """
        filename = extracted["filename"]
        full_text = extracted["full_text"]
        chunks = self._chunk_text(full_text)

        if not chunks:
            print("No chunks to index.")
            return

        embeddings = self.model.encode(chunks).tolist()

        ids = [f"{filename}_chunk_{i}" for i in range(len(chunks))]
        metadatas = [
            {
                "filename": filename,
                "chunk_index": i,
                "source": filename
            }
            for i in range(len(chunks))
        ]

        # Avoid duplicate indexing
        existing = self.collection.get(ids=ids)
        existing_ids = set(existing["ids"])
        new_indices = [i for i, id_ in enumerate(ids) if id_ not in existing_ids]

        if not new_indices:
            print(f"Document already indexed: {filename}")
            return

        self.collection.add(
            ids=[ids[i] for i in new_indices],
            embeddings=[embeddings[i] for i in new_indices],
            documents=[chunks[i] for i in new_indices],
            metadatas=[metadatas[i] for i in new_indices]
        )

        print(f"Indexed {len(new_indices)} chunks from {filename}")

    def retrieve(self, query: str, top_k: int = 5) -> list:
        """
        Retrieve most relevant chunks for a given query.
        Returns list of dicts with text + metadata.
        """
        query_embedding = self.model.encode([query]).tolist()

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=min(top_k, self.collection.count())
        )

        retrieved = []
        for i in range(len(results["documents"][0])):
            retrieved.append({
                "text": results["documents"][0][i],
                "source": results["metadatas"][0][i]["filename"],
                "chunk_index": results["metadatas"][0][i]["chunk_index"],
                "distance": results["distances"][0][i]
            })

        return retrieved

    def _chunk_text(self, text: str, chunk_size: int = 300, overlap: int = 50) -> list:
        """
        Split text into overlapping chunks for better retrieval.
        """
        words = text.split()
        chunks = []
        start = 0

        while start < len(words):
            end = start + chunk_size
            chunk = " ".join(words[start:end])
            if chunk.strip():
                chunks.append(chunk)
            start += chunk_size - overlap

        return chunks

    def index_from_json(self, json_path: str):
        """Load a processed JSON file and index it."""
        with open(json_path, "r") as f:
            extracted = json.load(f)
        self.index_document(extracted)