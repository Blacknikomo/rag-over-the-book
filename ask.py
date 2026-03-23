import argparse

import chromadb
import requests

OLLAMA_EMBED_URL = "http://localhost:11434/api/embed"
OLLAMA_GENERATE_URL = "http://localhost:11434/api/chat"

EMBED_MODEL = "qwen3-embedding:0.6b"
GEN_MODEL = "qwen3.5"

CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "docs"


def embed_query(text: str):
    response = requests.post(
        OLLAMA_EMBED_URL,
        json={
            "model": EMBED_MODEL,
            "input": text,
        },
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["embeddings"][0]


def retrieve(question: str, collection_name: str, k: int = 4):
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_collection(collection_name)

    query_embedding = embed_query(question)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    return list(zip(documents, metadatas, distances))


def build_prompt(question: str, retrieved_chunks):
    context_blocks = []

    for chunk, meta, _distance in retrieved_chunks:
        source = meta.get("source", "unknown")
        idx = meta.get("chunk_index", -1)
        page_start = meta.get("page_start")
        page_end = meta.get("page_end")

        page_label = ""
        if page_start and page_end:
            if page_start == page_end:
                page_label = f", page {page_start}"
            else:
                page_label = f", pages {page_start}-{page_end}"

        context_blocks.append(
            f"[Source: {source}{page_label}, chunk {idx}]\n{chunk}"
        )

    context = "\n\n---\n\n".join(context_blocks)

    return f"""
You are a helpful assistant answering strictly from the provided context.
If the answer is not in the context, say that the context does not contain enough information.

Context:
{context}

Question:
{question}

Answer:
""".strip()


def generate_answer(prompt: str):
    response = requests.post(
        OLLAMA_GENERATE_URL,
        json={
            "model": GEN_MODEL,
            "messages": [
                {"role": "user", "content": prompt},
            ],
            "stream": False,
        },
        timeout=300,
    )
    response.raise_for_status()
    return response.json()["message"]["content"]


def parse_args():
    parser = argparse.ArgumentParser(description="Ask questions over the local RAG index.")
    parser.add_argument("--collection", default=COLLECTION_NAME, help="Chroma collection name.")
    parser.add_argument("--top-k", type=int, default=4, help="Number of chunks to retrieve.")
    return parser.parse_args()


def main():
    args = parse_args()
    question = input("Question: ").strip()

    retrieved = retrieve(question, collection_name=args.collection, k=args.top_k)
    prompt = build_prompt(question, retrieved)
    answer = generate_answer(prompt)

    print("\nRetrieved context:\n")
    for chunk, meta, distance in retrieved:
        print({**meta, "distance": distance})
        print(chunk[:500])
        print("\n" + "=" * 80 + "\n")

    print("\nAnswer:\n")
    print(answer)


if __name__ == "__main__":
    main()
