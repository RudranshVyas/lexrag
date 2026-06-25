"""init: vector extension, chunks table, HNSW + GIN indexes

Revision ID: 0001_init
Revises:
Create Date: 2026-06-25
"""
from typing import Sequence, Union

from alembic import op

revision: str = "0001_init"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # pgvector must exist before the vector column / HNSW index.
    op.execute("CREATE EXTENSION IF NOT EXISTS vector;")

    op.execute(
        """
        CREATE TABLE chunks (
            id           uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            case_name    text   NOT NULL,
            chunk_index  integer NOT NULL,
            content      text   NOT NULL,
            embedding    vector(384) NOT NULL,
            ts           tsvector GENERATED ALWAYS AS
                            (to_tsvector('english', content)) STORED
        );
        """
    )

    # Mandatory: HNSW on the embedding (cosine) — without it queries full-scan.
    op.execute(
        """
        CREATE INDEX chunks_embedding_hnsw
            ON chunks USING hnsw (embedding vector_cosine_ops);
        """
    )

    # GIN on the generated tsvector for full-text keyword retrieval.
    op.execute("CREATE INDEX chunks_ts_gin ON chunks USING gin (ts);")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS chunks;")
    # Leave the vector extension in place (other objects may depend on it).
