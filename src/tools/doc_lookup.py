from typing import Literal
from pydantic import BaseModel


class Lookup(BaseModel):
    operation: Literal["list", "count"]


class Inventory(BaseModel):
    count: int
    filenames: list[str]


def lookup(db, request: Lookup) -> Inventory:
    names = [row[0] for row in db.execute("SELECT filename FROM documents ORDER BY filename").fetchall()]
    return Inventory(count=len(names), filenames=names if request.operation == "list" else [])
