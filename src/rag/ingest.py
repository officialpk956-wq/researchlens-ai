import hashlib
import re


def pages(path):
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        for n, page in enumerate(PdfReader(path).pages, 1):
            yield n, page.extract_text() or ""
    else:
        yield None, path.read_text(encoding="utf-8-sig")


def split(store, text):
    for block in re.split(r"(?m)(?=^#+ )", text):
        block = block.strip()
        if not block:
            continue
        section = block.splitlines()[0].strip("# ") if block.startswith("#") else ""
        if store.model is None:
            offsets = [m.span() for m in re.finditer(r"\S+", block)]
        else:
            offsets = store.model.tokenizer(
                block, add_special_tokens=False, return_offsets_mapping=True
            )["offset_mapping"]
        for start in range(0, len(offsets), 300):
            end = min(start + 350, len(offsets))
            yield section, block[offsets[start][0] : offsets[end - 1][1]]
            if end == len(offsets):
                break


def ingest(store, folder):
    db = store.db
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in {".md", ".txt", ".pdf"}:
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if db.execute("SELECT 1 FROM documents WHERE id=?", [digest]).fetchone():
            continue
        parts = [
            (page, section, chunk)
            for page, text in pages(path)
            for section, chunk in split(store, text)
        ]
        if not parts:
            print("Empty or scanned:", path.name)
            continue
        vectors = store.encode([p[2] for p in parts])
        db.begin()
        try:
            db.execute("INSERT INTO documents VALUES (?,?)", [digest, path.name])
            db.executemany(
                "INSERT INTO chunks VALUES (?,?,?,?,?,?)",
                [
                    (f"{digest}:{i}", digest, *part, vec)
                    for i, (part, vec) in enumerate(zip(parts, vectors, strict=True))
                ],
            )
            db.commit()
        except Exception:
            db.rollback()
            raise
