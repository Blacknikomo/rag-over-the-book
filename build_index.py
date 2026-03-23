import argparse
import os
import re
import uuid

import chromadb
import requests
from pypdf import PdfReader

OLLAMA_EMBED_URL = "http://localhost:11434/api/embed"
EMBED_MODEL = "qwen3-embedding:0.6b"

CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "docs"
DATA_DIR = "./data"


def normalize_text(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def read_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return normalize_text(f.read())


def read_pdf_pages(path: str):
    reader = PdfReader(path)
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = normalize_text(page.extract_text() or "")
        if text:
            pages.append({
                "page_number": page_number,
                "text": text,
            })

    return pages


def load_documents(data_dir: str, source_path: str | None = None):
    documents = []

    if source_path:
        paths = [source_path]
    else:
        paths = [
            os.path.join(data_dir, filename)
            for filename in sorted(os.listdir(data_dir))
        ]

    for path in paths:
        filename = os.path.basename(path)
        lower_name = filename.lower()

        if lower_name.endswith((".txt", ".md", ".topic")):
            text = read_txt(path)
            if text:
                documents.append({
                    "source": filename,
                    "text": text,
                    "page_start": None,
                    "page_end": None,
                })
        elif lower_name.endswith(".pdf"):
            for page in read_pdf_pages(path):
                documents.append({
                    "source": filename,
                    "text": page["text"],
                    "page_start": page["page_number"],
                    "page_end": page["page_number"],
                })

    return documents


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200):
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if not paragraphs:
        return []

    chunks = []
    current_parts = []
    current_length = 0

    for paragraph in paragraphs:
        paragraph_length = len(paragraph)

        if paragraph_length > chunk_size:
            if current_parts:
                chunks.append("\n\n".join(current_parts))
                current_parts = []
                current_length = 0

            start = 0
            step = max(1, chunk_size - overlap)
            while start < paragraph_length:
                piece = paragraph[start:start + chunk_size].strip()
                if piece:
                    chunks.append(piece)
                start += step
            continue

        projected = current_length + paragraph_length + (2 if current_parts else 0)
        if projected > chunk_size and current_parts:
            chunks.append("\n\n".join(current_parts))

            overlap_parts = []
            overlap_length = 0
            for existing in reversed(current_parts):
                extra = len(existing) + (2 if overlap_parts else 0)
                if overlap_length + extra > overlap:
                    break
                overlap_parts.insert(0, existing)
                overlap_length += extra

            current_parts = overlap_parts
            current_length = sum(len(part) for part in current_parts)
            if len(current_parts) > 1:
                current_length += 2 * (len(current_parts) - 1)

        current_parts.append(paragraph)
        current_length += paragraph_length + (2 if len(current_parts) > 1 else 0)

    if current_parts:
        chunks.append("\n\n".join(current_parts))

    return chunks


def embed_texts(texts):
    response = requests.post(
        OLLAMA_EMBED_URL,
        json={
            "model": EMBED_MODEL,
            "input": texts,
        },
        timeout=120,
    )
    response.raise_for_status()
    data = response.json()
    return data["embeddings"]


def reset_collection(client, collection_name: str):
    existing = {collection.name for collection in client.list_collections()}
    if collection_name in existing:
        client.delete_collection(collection_name)
    return client.create_collection(collection_name)


def parse_args():
    parser = argparse.ArgumentParser(description="Build a Chroma index for local RAG.")
    parser.add_argument("--data-dir", default=DATA_DIR, help="Directory with source files.")
    parser.add_argument("--source", help="Optional path to a single file to index.")
    parser.add_argument("--chunk-size", type=int, default=1200, help="Chunk size in characters.")
    parser.add_argument("--overlap", type=int, default=200, help="Chunk overlap in characters.")
    parser.add_argument("--collection", default=COLLECTION_NAME, help="Chroma collection name.")
    return parser.parse_args()


def main():
    args = parse_args()

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = reset_collection(client, args.collection)
    docs = load_documents(args.data_dir, args.source)

    all_ids = []
    all_embeddings = []
    all_documents = []
    all_metadatas = []

    for doc in docs:
        chunks = chunk_text(doc["text"], chunk_size=args.chunk_size, overlap=args.overlap)
        if not chunks:
            continue

        embeddings = embed_texts(chunks)

        for chunk_index, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            chunk_key = f"{doc['source']}:{doc['page_start']}:{doc['page_end']}:{chunk_index}"
            all_ids.append(str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_key)))
            all_embeddings.append(emb)
            all_documents.append(chunk)
            all_metadatas.append({
                "source": doc["source"],
                "page_start": doc["page_start"],
                "page_end": doc["page_end"],
                "chunk_index": chunk_index,
            })

    if all_ids:
        collection.add(
            ids=all_ids,
            embeddings=all_embeddings,
            documents=all_documents,
            metadatas=all_metadatas,
        )
        print(f"Indexed {len(all_ids)} chunks into '{args.collection}'")
    else:
        print("No documents with extractable text found")


if __name__ == "__main__":
    main()
