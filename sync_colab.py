"""Build a single Colab exec payload. Never package the environment or local database."""

import base64
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parent
paths = [
    root / p
    for p in (
        "README.md",
        "requirements.txt",
        "colab_runner.py",
        "offline_test.py",
        "sync_colab.py",
        ".gitignore",
    )
]
for folder, allowed in [
    ("src", {".py"}),
    ("eval", {".json", ".py"}),
    ("data/sample_docs", {".md", ".txt", ".pdf"}),
]:
    paths.extend(
        p for p in (root / folder).rglob("*") if p.is_file() and p.suffix.lower() in allowed
    )
files = {}
for p in paths:
    if not p.resolve().is_relative_to(root) or p.is_symlink():
        raise ValueError("Refusing external path")
    data = p.read_bytes()
    if re.search(rb"sk-or-v1-[a-zA-Z0-9_-]{16,}", data):
        raise ValueError("Potential key in " + p.name)
    files[p.relative_to(root).as_posix()] = [
        hashlib.sha256(data).hexdigest(),
        base64.b64encode(data).decode(),
    ]

loader = """
import base64, hashlib
from pathlib import Path
for name, (digest, encoded) in files.items():
    dest = root / name
    if not dest.resolve().is_relative_to(root.resolve()) or dest.is_symlink():
        raise ValueError(name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = base64.b64decode(encoded, validate=True)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(name)
    dest.write_bytes(data)
    if hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
        raise IOError(name)
print("SYNC_OK", len(files), flush=True)
"""
runner = """
import os, sys, subprocess
import re
env = os.environ.copy()
if not env.get("OPENROUTER_API_KEY"):
    from google.colab import userdata
    env["OPENROUTER_API_KEY"] = userdata.get("OPENROUTER_API_KEY")
if not env.get("OPENROUTER_API_KEY"):
    raise RuntimeError("Missing OPENROUTER_API_KEY")
env.update(
    HF_HUB_DISABLE_PROGRESS_BARS="1",
    TRANSFORMERS_VERBOSITY="error",
    TF_CPP_MIN_LOG_LEVEL="3",
)
def run_visible(label, args):
    print("START", label, flush=True)
    with subprocess.Popen(
        [sys.executable, *args],
        cwd=root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    ) as child:
        for line in child.stdout:
            line = line.replace(env["OPENROUTER_API_KEY"], "[REDACTED]")
            print(re.sub("sk-or-[A-Za-z0-9_-]+", "[REDACTED]", line), end="",flush=True)
    print("EXIT", label, child.returncode, flush=True)
    if child.returncode:
        raise RuntimeError(label+" failed. See preceding output.")
run_visible("dependencies", ["-m","pip","install","-q","-r","requirements.txt"])
run_visible("evaluation", ["-u","colab_runner.py"])
print("VERIFIED_ALL_QUERIES")
"""
retrieval_runner = """
import os, sys, subprocess
env = os.environ.copy()
env.pop("OPENROUTER_API_KEY", None)
env.update(
    HF_HUB_DISABLE_PROGRESS_BARS="1",
    TRANSFORMERS_VERBOSITY="error",
    TF_CPP_MIN_LOG_LEVEL="3",
)
def run_visible(label, args):
    print("START", label, flush=True)
    with subprocess.Popen(
        [sys.executable, *args],
        cwd=root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    ) as child:
        for line in child.stdout:
            print(line, end="", flush=True)
    print("EXIT", label, child.returncode, flush=True)
    if child.returncode:
        raise RuntimeError(label + " failed. See preceding output.")
run_visible("dependencies", ["-m", "pip", "install", "-q", "-r", "requirements.txt"])
run_visible("retrieval_evaluation", ["-u", "-m", "eval.retrieval_eval", "--backend", "bge"])
"""
with tempfile.TemporaryDirectory() as tmp:
    test = "--check" in sys.argv
    retrieval_only = "--retrieval" in sys.argv
    dest = str(Path(tmp) / "check") if test else "/content"
    script = Path(tmp) / "payload.py"
    active_runner = "" if test else (retrieval_runner if retrieval_only else runner)
    script.write_text(
        "from pathlib import Path\nroot=Path("
        + repr(dest)
        + ")\nfiles="
        + json.dumps(files)
        + loader
        + active_runner,
        encoding="utf-8",
    )
    cmd = (
        [sys.executable, str(script)]
        if test
        else ["colab", "exec", "-s", "agno-rag", "--timeout", "900", "-f", str(script)]
    )
    marker = (
        "SYNC_OK" if test else ("RETRIEVAL_EVAL_OK" if retrieval_only else "VERIFIED_ALL_QUERIES")
    )
    seen = False
    with subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    ) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            seen |= line.strip() == marker or (test and line.startswith("SYNC_OK "))
    if proc.returncode or not seen:
        raise SystemExit("Verification incomplete. Check the first failure above.")
