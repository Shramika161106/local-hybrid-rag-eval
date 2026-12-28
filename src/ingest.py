import json
import re
from pathlib import Path
import chromadb
import fitz
from sentence_transformers import SentenceTransformer

PDF_PATH = Path("data/CSE(AIML)_NEP_SEM V-VI.pdf")
CHROMA_DIR = Path(".chroma")
BM25_OUT = Path("data/bm25_chunks.jsonl")
COLLECTION_NAME = "rag_docs"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def chunk_pages(pdf_path: Path, chunk_size: int = 700, overlap: int = 120) -> list[dict]:
    doc = fitz.open(pdf_path)
    chunks: list[dict] = []

    for page_idx in range(len(doc)):
        page_num = page_idx + 1
        text = clean_text(doc[page_idx].get_text("text"))
        if not text:
            continue

        start = 0
        part = 0
        while start < len(text):
            end = start + chunk_size
            piece = text[start:end].strip()
            if len(piece) > 40:
                chunk_id = f"p{page_num}_c{part}"
                chunks.append(
                    {
                        "id": chunk_id,
                        "text": piece,
                        "metadata": {
                            "source": pdf_path.name,
                            "page": page_num,
                            "chunk_id": chunk_id,
                        },
                    }
                )
                part += 1
            if end >= len(text):
                break
            start = max(0, end - overlap)

    return chunks


def main() -> None:
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found at {PDF_PATH}. Put your PDF in data/ first.")

    chunks = chunk_pages(PDF_PATH)
    print(f"Extracted {len(chunks)} chunks from {PDF_PATH.name}")

    # 1. Save BM25 corpus
    BM25_OUT.parent.mkdir(parents=True, exist_ok=True)
    with BM25_OUT.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # 2. Build ChromaDB index
    embedder = SentenceTransformer(EMBED_MODEL)
    texts = [c["text"] for c in chunks]
    embeddings = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=True).tolist()

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(name=COLLECTION_NAME)
    batch_size = 256
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        collection.add(
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            embeddings=embeddings[i : i + batch_size],
            metadatas=[c["metadata"] for c in batch],
        )

    print(f"Saved {len(chunks)} chunks to {BM25_OUT} and ChromaDB at {CHROMA_DIR}")


if __name__ == "__main__":
    main()