import hashlib
import re

import duckdb


class Store:
    def __init__(self, path, offline=False):
        self.model = None
        if not offline:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
        self.db = duckdb.connect(str(path))
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS documents (id VARCHAR PRIMARY KEY, filename VARCHAR)"
        )
        self.db.execute("""CREATE TABLE IF NOT EXISTS chunks
            (id VARCHAR PRIMARY KEY, doc VARCHAR, page INTEGER, section VARCHAR,
             body VARCHAR, vec FLOAT[384])""")

    def encode(self, texts, query=False):
        if self.model is not None:
            if query:
                prefix = "Represent this sentence for searching relevant passages: "
                texts = [prefix + x for x in texts]
            return self.model.encode(texts, normalize_embeddings=True).tolist()
        # Offline plumbing check only. Never substitute this for live BGE results.
        vectors = []
        for text in texts:
            vector = [0.0] * 384
            for term in re.findall(r"\w+", text.lower()):
                vector[int(hashlib.sha256(term.encode()).hexdigest(), 16) % 384] += 1
            vectors.append(vector)
        return vectors

    def search(self, query, top_k=4):
        rows = self.db.execute(
            """
            SELECT c.id, d.filename, page, section, body,
                   array_cosine_similarity(vec, ?::FLOAT[384]) AS score
            FROM chunks c JOIN documents d ON d.id=c.doc
            ORDER BY score DESC, c.id LIMIT ?
        """,
            [self.encode([query], True)[0], top_k],
        ).fetchall()
        cols = ("id", "filename", "page", "section", "text", "score")
        return [dict(zip(cols, row, strict=True)) for row in rows]
