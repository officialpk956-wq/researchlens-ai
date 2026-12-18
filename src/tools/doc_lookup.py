from typing import Literal

from pydantic import BaseModel


class Lookup(BaseModel):
    operation: Literal["list", "count"]


class Inventory(BaseModel):
    count: int
    filenames: list[str]


def lookup(db, request: Lookup) -> Inventory:
    rows = db.execute("SELECT filename FROM documents ORDER BY filename").fetchall()
    names = [row[0] for row in rows]
    return Inventory(count=len(names), filenames=names if request.operation == "list" else [])
