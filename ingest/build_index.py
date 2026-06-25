"""OFFLINE one-time ingest: load judgments -> chunk -> embed -> insert into Neon.

Usage:
    python -m ingest.build_index                 # pull from HuggingFace (gated)
    python -m ingest.build_index --local PATH    # read newline/JSON file instead

Env: DATABASE_URL (required), HF_TOKEN (if pulling gated HF dataset).
"""
from __future__ import annotations

import argparse
import sys

from sentence_transformers import SentenceTransformer
from sqlalchemy import text

from app.db import SessionLocal, engine
from app.models import Chunk

MODEL_NAME = "BAAI/bge-small-en-v1.5"
DATASET_NAME = "opennyaiorg/InJudgements_dataset"
N_JUDGMENTS = 300
CHUNK_CHARS = 1000
OVERLAP = 200
EMBED_BATCH = 64

# Field names vary across dataset revisions; try these in order.
TEXT_FIELDS = ("Text", "text", "judgement", "judgment", "raw_text", "content")
NAME_FIELDS = ("Titles", "case_name", "case_title", "title", "name", "Case Name")


def _first_field(row: dict, candidates: tuple[str, ...], default: str) -> str:
    for f in candidates:
        if f in row and row[f]:
            return str(row[f])
    return default


def chunk_text(s: str, size: int = CHUNK_CHARS, overlap: int = OVERLAP) -> list[str]:
    """Fixed-width char chunks with overlap. Step = size - overlap."""
    s = " ".join(s.split())  # normalize whitespace
    if not s:
        return []
    step = size - overlap
    return [s[i : i + size] for i in range(0, len(s), step) if s[i : i + size].strip()]


def load_judgments(local_path: str | None) -> list[dict]:
    """Return list of {case_name, text} dicts (first N_JUDGMENTS)."""
    if local_path:
        import json

        rows: list[dict] = []
        with open(local_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        print(f"Loaded {len(rows)} rows from local file {local_path}")
        return rows[:N_JUDGMENTS]

    from datasets import load_dataset

    print(f"Loading {DATASET_NAME} (first {N_JUDGMENTS}) from HuggingFace...")
    ds = load_dataset(DATASET_NAME, split=f"train[:{N_JUDGMENTS}]")
    return [dict(r) for r in ds]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", help="path to local JSONL file of judgments")
    ap.add_argument("--wipe", action="store_true", help="TRUNCATE chunks before insert")
    args = ap.parse_args()

    rows = load_judgments(args.local)
    if not rows:
        print("No rows loaded — abort.")
        sys.exit(1)

    print(f"Loading embedding model {MODEL_NAME} ...")
    model = SentenceTransformer(MODEL_NAME)

    # Build chunk records (no embeddings yet).
    pending: list[dict] = []
    for row in rows:
        case_name = _first_field(row, NAME_FIELDS, "Unknown Case")
        body = _first_field(row, TEXT_FIELDS, "")
        for idx, ch in enumerate(chunk_text(body)):
            pending.append({"case_name": case_name, "chunk_index": idx, "content": ch})

    if not pending:
        print("No chunks produced — check dataset field names. Abort.")
        sys.exit(1)
    print(f"Produced {len(pending)} chunks from {len(rows)} judgments. Embedding...")

    # Embed in batches. bge prefers normalized embeddings for cosine.
    contents = [p["content"] for p in pending]
    embeddings = model.encode(
        contents,
        batch_size=EMBED_BATCH,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    for p, emb in zip(pending, embeddings):
        p["embedding"] = emb.tolist()

    db = SessionLocal()
    try:
        if args.wipe:
            db.execute(text("TRUNCATE TABLE chunks;"))
            db.commit()
            print("Wiped existing chunks.")

        db.bulk_insert_mappings(Chunk, pending)
        db.commit()

        total = db.execute(text("SELECT count(*) FROM chunks")).scalar_one()
        sample = db.execute(
            text("SELECT case_name, chunk_index, left(content, 120) AS preview "
                 "FROM chunks ORDER BY random() LIMIT 3")
        ).all()
    finally:
        db.close()
        engine.dispose()

    print(f"\nInserted {len(pending)} chunks. Table now holds {total} rows.")
    print("Sample:")
    for s in sample:
        print(f"  [{s.case_name} #{s.chunk_index}] {s.preview!r}")


if __name__ == "__main__":
    main()
