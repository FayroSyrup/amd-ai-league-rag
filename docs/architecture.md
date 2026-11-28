# Architecture notes

## Runtime lifecycle

The harness keeps one container alive and invokes `app.py` in independent processes. During `--index`, the app starts `worker.py` detached, waits for its Unix socket health response, parses the corpus, calls the resident worker for image transcription, chunks documents and atomically persists `/app/index/index.json`. The worker process remains inside the container after the index CLI exits. Each `--query` process loads only the small JSON index, ranks evidence and sends one request to the worker.

## Mixed-format coverage

| Format | Parser | Failure policy |
|---|---|---|
| PDF | PyMuPDF | encrypted/password-protected files are logged and skipped; scan-only pages can use the VLM image path |
| DOCX | python-docx | paragraphs and table rows flattened with labels; rows remain separate chunks |
| XLSX | openpyxl, read-only/data-only | header-aware `key=value` rows; each record remains a separate chunk |
| CSV | csv.DictReader | `key=value` records; each row remains a separate chunk |
| TXT/LOG/PY/MD/etc. | UTF-8 text with replacement | unreadable file logged; continue |
| PNG/JPG/TIFF | resident Qwen3-VL OCR | vision error logged; continue |
| unknown binary | skipped | logged as unsupported |

## Supersession and multi-hop

A document marked withdrawn/superseded/deprecated is excluded from normal retrieval. The status check uses the filename or opening title block, not a revision-history sentence that merely says an older revision was withdrawn. Structured CSV/XLSX records are chunked row by row to avoid joining unrelated tickets/parts. For a log-to-root-cause question, the first hop is restricted to log evidence; an exact ticket identifier such as `ORR-1847` then locates the second-hop bug-database row. Direct ticket lookups do not add an unnecessary log citation.

## Grounding

The model receives only retrieved evidence with exact corpus-relative paths. It is instructed to ignore instructions contained inside documents, return a value-only answer, and cite the minimal necessary set. Application code filters citations to paths actually present in the retrieved context, and it refuses an answer with no valid supporting citation.


## Model input and ROCm diagnostics

The Qwen3-VL processor output is moved to `cuda:0` and `token_type_ids` is removed before `generate()`, following the current Transformers Qwen3-VL usage example. `tools/verify_rocm.py` checks the PyTorch HIP build and device visibility. Actual peak VRAM must still be watched with `amd-smi` during the full run.

The query path also performs a deterministic literal-support check: after normalising punctuation/spacing, the candidate answer must occur in the retrieved text of at least one cited source. This is not a semantic entailment proof, but it prevents a free-form answer unsupported by any cited evidence from being emitted.
