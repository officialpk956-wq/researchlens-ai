# Phase 7A: retrieval comparison and verification

Date: 2026-12-19. Implementation baseline: `c90b460` (following `efd01da`
for DuckDB FTS and `d62da97` for scoped reciprocal rank fusion).

## Decision

Retain `RETRIEVAL_MODE=vector`, `CHUNK_SIZE=350`, `CHUNK_OVERLAP=50`,
`VECTOR_TOP_K=10`, and `FINAL_TOP_K=4`. BM25 and hybrid are implemented
alternatives, not new defaults. No reranker is enabled by this phase.

The preserved comparison reports show no Recall@4 improvement over the
baseline. Hybrid improves early ranking on some questions but loses recall;
BM25 also loses multi-document coverage. No default change is justified.

## Implementation

- `src/rag/store.py`: DuckDB's official FTS extension, parameterized BM25
  search, scoped filtering before top-k, deterministic ties, and exclusion of
  documents that are not retrieval-ready. Index metadata records readiness,
  tokenizer signature, and a chunk fingerprint. Ingestion batches index
  maintenance; replacements and deletions invalidate/rebuild it. Reopening,
  rollback, duplicates, and stale-index handling have regression coverage.
- `src/rag/retrieve.py`: vector, BM25, and hybrid modes. BM25 performs no query
  embedding. Hybrid combines one-based rankings using
  `sum(1 / (rrf_k + rank))`, with `rrf_k=60`; raw cosine and BM25 scores are
  retained for inspection, not added together. Duplicate chunks are handled
  deterministically. Empty/unresolved scope never broadens access.
- FTS failure is surfaced explicitly; the configured hybrid fallback can
  return vector results with a warning and separate requested/actual modes.
  Vector retrieval does not depend on FTS availability.
- Workflow retrieval uses the selected mode while retaining evidence
  validation and grounded-calculation contracts. Retrieval scores alone do
  not establish answer sufficiency.
- `eval/retrieval_comparison.py`: isolated temporary databases for each chunk
  size, embeddings reused across modes, anchor-based gold remapping, explicit
  unresolved anchors, per-query results, JSON/CSV reports, and environment,
  model revision, commit, dataset hash, and corpus hashes.

## Preserved benchmark evidence

Original files: `eval/results/retrieval_comparison.json` and
`eval/results/retrieval_comparison.csv`. They were already untracked when this
session began; neither was overwritten. Their metadata identifies `REAL_BGE`
and commit `c90b460`. Dataset and all four corpus hashes were independently
checked against the current files in this session.

| Original artifact | SHA-256 |
| --- | --- |
| JSON | `df38489dfae625abe0f6979d1a30a64041da1e5fcf102053a7818f44574360de` |
| CSV | `87c4c4b43a14737c90e8dec346e1624cd9470937b11d8904bc33dc2e6566650e` |

The benchmark has 25 questions: 23 answerable, two unsupported, and 27 gold
evidence units. Final k is 4; vector and keyword candidate limits are 10.
Each configuration warms up on the first three queries, then measures three
passes (75 observations). Query latency excludes model loading, ingestion,
document embedding, LLM generation, and workflow/evidence validation.

| Tokens | Mode | Recall@1 | Recall@4 | MRR@4 | MultiDocCov@4 | Median ms | p95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 250 | vector | 0.7391 | 0.9565 | 0.8804 | 1.0000 | 72.791 | 85.733 |
| 250 | bm25 | 0.7174 | 0.8913 | 0.8478 | 0.7500 | 40.471 | 50.209 |
| 250 | hybrid | 0.7826 | 0.9130 | 0.8913 | 1.0000 | 105.338 | 114.722 |
| 350 | vector | 0.7391 | 0.9565 | 0.8804 | 1.0000 | 82.445 | 100.616 |
| 350 | bm25 | 0.7174 | 0.8913 | 0.8478 | 0.7500 | 41.941 | 46.448 |
| 350 | hybrid | 0.7826 | 0.9130 | 0.8913 | 1.0000 | 114.803 | 130.258 |
| 450 | vector | 0.7391 | 0.9565 | 0.8804 | 1.0000 | 74.749 | 84.070 |
| 450 | bm25 | 0.7174 | 0.8913 | 0.8478 | 0.7500 | 35.196 | 44.896 |
| 450 | hybrid | 0.7826 | 0.9130 | 0.8913 | 1.0000 | 103.662 | 112.600 |

All configurations produced 24 chunks and zero unresolved anchors. The three
chunk sizes have identical quality results, so this corpus does not provide
evidence for a chunk-size change. Latency differences between equal-quality
configurations are descriptive measurements, not proof of a faster default.

Against 350/vector, BM25 improves R12 but regresses R05, R09, and R23; hybrid
improves R12 and regresses R09. These lists compare `(Recall@4, MRR@4)`
lexicographically per query. R13 (`MARGIN_M`) remains outside the final four
in every configuration: candidate-pool ranks are 10/vector, 6/BM25, and
5/hybrid. Increasing the cutoff would change the experiment, not fix the
reported top-four result.

Both unsupported questions (R24 and R25) still return four candidates in all
three modes. Retrieval `status=ok` does not mean the question is answerable;
the downstream evidence checks remain necessary.

### Measurement limitations

Recall@4 is the macro-average of per-query evidence recall over 23 questions.
The recorded selection rule's phrase “one whole gold evidence unit (1/27)”
is not an exact equivalence for that macro metric. Do not treat it as a
validated unit-based promotion gate; define a consistent macro threshold or
separate micro evidence recall before a future promotion. It cannot affect
this decision because every alternative has equal or lower macro Recall@4.

This is a small development set reused for selection and reporting, not a
held-out validation set. It does not establish generalization, statistical
significance, end-to-end LLM accuracy, or production throughput. The fixture
embedding backend tests contracts only and must not be labeled real BGE.

## Telemetry investigation before rerunning

Repository write/read/delete access was verified using a uniquely named
temporary probe, which was removed. Initial `git status --short` contained
only `?? eval/results/`; HEAD was `c90b460`.

Static inspection found explicit `telemetry=False` on ResearchLens Agno
agents/workflow and AgentOS. The project venv uses Python 3.11.9 and excludes
system site packages. Its only top-level `.pth` file is setuptools'
`distutils-precedence.pth`; no top-level `sitecustomize`/`usercustomize` was
found. Bare `python` and `pytest` resolve to different global installations,
so verification uses `.venv/Scripts/python.exe -m pytest`.

A source scan of installed Python files, `.pth` files, and package entry
points found no matching Visual Studio ingestion endpoint. The two broad
Visual Studio matches were compiler-component identifiers in setuptools and
PyTorch, not telemetry URLs. Registered third-party pytest plugins are AnyIO
(async test support) and Hugging Face Hub (token redaction in test reports).
Neither was disabled for verification. This source scan does not exclude
endpoints embedded in other native dependencies.

The tool's bundled PowerShell directory contains
`Microsoft.ApplicationInsights.dll`. Static string inspection found
`https://dc.services.visualstudio.com/` and
`https://rt.services.visualstudio.com/` endpoints in that DLL, and telemetry
symbols plus `POWERSHELL_TELEMETRY_OPTOUT` in
`System.Management.Automation.dll`. This identifies a plausible shell-level
source for the earlier Visual Studio telemetry, not proof of the process
responsible for the previous rejected request. No prior network event trace
was available for definitive attribution.

No telemetry settings, shell choice, approval policy, or monitoring controls
were changed to evade the earlier rejection. Verification uses the normal
managed execution path. Any new rejection must stop the affected run.
OpenRouter credentials are cleared for test commands; cached-model execution
uses `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. The FTS extension is
already present locally. `--local-files-only` governs model loading, not a
universal network sandbox: Store can install FTS if it is missing elsewhere.

## Reproduction

Run from the repository in the project virtual environment, subject to the
environment's approval controls. Use a fresh output directory to preserve
existing reports. These commands require cached BGE and an installed FTS
extension for a fully local comparison.

```powershell
$env:OPENROUTER_API_KEY = ''
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
& .venv/Scripts/python.exe -m pytest -q
& .venv/Scripts/python.exe -m eval.retrieval_comparison --compare-all --local-files-only --output-dir eval/results/verification_20261219
```

No live OpenRouter inference or GitHub push is part of Phase 7A verification.

## Verification performed in this session

Phase 7A documentation and local verification are complete. Application code
and retrieval defaults were not changed. Documentation and fresh reports are
left uncommitted; no GitHub push was performed.

- Full regression suite: `.venv/Scripts/python.exe -m pytest -q` with the
  environment above: **263 passed, 2 warnings, 306.58 seconds**, exit code 0.
  The warnings are the existing upstream Agno/FastAPI duplicate operation ID
  `get_config`, from `test_agentos_http.py` and `test_agno_poc.py`.
- This includes BM25 index lifecycle and scope tests, hand-calculated RRF,
  missing-FTS behavior, workflow integration across retrieval modes, comparison
  report contracts, real cached BGE, HTTP/CLI, evidence, and failure/security
  regression coverage. Provider tests use scripted models/mock transports;
  this is not a live OpenRouter validation.
- Independent PowerShell validation of the preserved JSON/CSV: nine unique
  size/mode rows, 23 scored and two unsupported questions per row, zero
  unresolved anchors, and recalculated macro recall/hit/MRR values agree with
  the JSON summaries and CSV. Dataset and corpus hash verification passed.
- The normal execution path accepted and completed the test run; no new
  automatic approval rejection occurred. This does not prove zero telemetry
  from the surrounding host, nor retrospectively attribute the earlier event.
- Fresh real-BGE comparison artifacts are in
  `eval/results/verification_20261219/retrieval_comparison.json` and `.csv`.
  All nine configurations exactly match the original aggregate quality
  metrics and complete answerable per-query result records. Each has 75
  timing observations, 24 chunks, and zero unresolved anchors. At 350 tokens,
  fresh median/p95 milliseconds are vector 86.407/92.646, BM25 39.020/44.136,
  and hybrid 121.427/129.938. Timings differ, as expected; the quality decision
  is unchanged. The command session became unavailable before final stdout
  and exit status could be retrieved; completion evidence is the parsed,
  validated JSON and CSV artifacts, not a claimed observed exit code.
- Original report hashes remain unchanged. `git diff --check` passed.
