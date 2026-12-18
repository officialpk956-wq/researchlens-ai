import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://openrouter.ai/api/v1"
MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/free")


def key():
    value = os.getenv("OPENROUTER_API_KEY")
    if not value:
        try:
            from google.colab import userdata
            value = userdata.get("OPENROUTER_API_KEY")
        except Exception:
            pass
    if not value:
        raise RuntimeError("Missing OPENROUTER_API_KEY in environment or Colab Secrets")
    return value
