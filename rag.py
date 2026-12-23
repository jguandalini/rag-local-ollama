#!/usr/bin/env python3
"""
RAG local com Ollama + ChromaDB.

Uso:
  python rag.py ingest          # indexa os arquivos da pasta docs/
  python rag.py ask "pergunta"  # pergunta usando os documentos indexados
  python rag.py chat            # conversa interativa

Configuração por variáveis de ambiente:
  CHAT_MODEL   modelo de conversa do Ollama (veja com: ollama list)
  EMBED_MODEL  modelo de embeddings (padrão: bge-m3, bom em português)
  OLLAMA_URL   padrão: http://localhost:11434
"""
import hashlib
import os
import sys
from pathlib import Path

import chromadb
import requests

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
CHAT_MODEL = os.environ.get("CHAT_MODEL", "qwen3:8b")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "bge-m3")
DOCS_DIR = Path(__file__).parent / "docs"
DB_DIR = Path(__file__).parent / "chroma_db"

SYSTEM_PROMPT = """Você é a IA interna da Vetor Sul Logística.
Responda em português, de forma prática e direta.
Use SOMENTE as informações dos trechos fornecidos no contexto.
Se o contexto não tiver a resposta, diga claramente que não encontrou
isso nos documentos — nunca invente.
Ao final, cite as fontes usadas no formato [1], [2] etc."""


def embed(texts: list[str]) -> list[list[float]]:
    r = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": EMBED_MODEL, "input": texts},
        timeout=600,
    )
    r.raise_for_status()
    return r.json()["embeddings"]


def get_collection():
    client = chromadb.PersistentClient(path=str(DB_DIR))
    return client.get_or_create_collection(
        "documentos", metadata={"hnsw:space": "cosine"}
    )


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk(text: str, size: int = 1000, overlap: int = 150) -> list[str]:
    """Divide em trechos respeitando parágrafos, com sobreposição."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, current = [], ""
    for p in paragraphs:
        if len(current) + len(p) + 2 <= size:
            current = f"{current}\n\n{p}" if current else p
        else:
            if current:
                chunks.append(current)
            # parágrafo maior que o tamanho: corta na força, com overlap
            while len(p) > size:
                chunks.append(p[:size])
                p = p[size - overlap :]
            current = (chunks[-1][-overlap:] + "\n\n" + p) if chunks else p
    if current:
        chunks.append(current)
    return chunks


def ingest() -> None:
    files = [p for p in DOCS_DIR.rglob("*") if p.suffix.lower() in {".md", ".txt", ".pdf"}]
    if not files:
        print(f"Nenhum arquivo .md, .txt ou .pdf em {DOCS_DIR}")
        return
    collection = get_collection()
    total = 0
    for path in files:
        pieces = chunk(read_file(path))
        if not pieces:
            continue
        ids = [
            hashlib.sha256(f"{path.name}:{i}:{piece}".encode()).hexdigest()
            for i, piece in enumerate(pieces)
        ]
        collection.upsert(
            ids=ids,
            documents=pieces,
            embeddings=embed(pieces),
            metadatas=[{"source": path.name} for _ in pieces],
        )
        total += len(pieces)
        print(f"{path.name}: {len(pieces)} trechos indexados")
    print(f"\nTotal: {total} trechos de {len(files)} arquivo(s).")


def ask(question: str) -> str:
    collection = get_collection()
    result = collection.query(
        query_embeddings=embed([question]), n_results=5
    )
    docs = result["documents"][0]
    sources = [m["source"] for m in result["metadatas"][0]]
    if not docs:
        return "Nenhum documento indexado. Rode: python rag.py ingest"

    context = "\n\n".join(
        f"[{i + 1}] (fonte: {src})\n{doc}"
        for i, (doc, src) in enumerate(zip(docs, sources))
    )
    r = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": CHAT_MODEL,
            "stream": False,
            "think": False,  # desliga o raciocínio longo do qwen3 (essencial em CPU)
            "options": {"temperature": 0.2, "num_predict": 300, "num_ctx": 4096},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Contexto:\n{context}\n\nPergunta: {question}",
                },
            ],
        },
        timeout=600,
    )
    r.raise_for_status()
    answer = r.json()["message"]["content"]
    unique_sources = list(dict.fromkeys(sources))
    return answer + "\n\nFontes consultadas: " + ", ".join(unique_sources)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    cmd = sys.argv[1]
    if cmd == "ingest":
        ingest()
    elif cmd == "ask":
        print(ask(" ".join(sys.argv[2:])))
    elif cmd == "chat":
        print("Pergunte algo (Ctrl+C para sair).")
        while True:
            try:
                q = input("\nVocê: ").strip()
            except (KeyboardInterrupt, EOFError):
                break
            if q:
                print("\nIA:", ask(q))
    else:
        print(__doc__)
        sys.exit(1)
