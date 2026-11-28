# Evaluation checklist

- [ ] Exact ROCm base image preserved.
- [ ] Qwen3-VL weights baked into image; offline flags enabled.
- [ ] `--index` starts one resident worker and indexes all supported files.
- [ ] Per-file permission, encryption, parse and unsupported-type errors are caught.
- [ ] Current/superseded document handling checked.
- [ ] Image OCR outputs text with entity-to-label relationships.
- [ ] Multi-hop ticket expansion works.
- [ ] Each query writes exact `query-id_output.json` with answer, citations and confidence.
- [ ] Refusal writes empty answer and empty citations.
- [ ] GPU identified as ROCm/HIP and actual allocated/reserved VRAM is in range.
- [ ] Docker image uncompressed size below 60 GiB.
- [ ] Startup + model load + index <= 600 s.
- [ ] Each of ten query calls <= 30 s.
- [ ] Ten-query run <= 600 s.
- [ ] Run with `--network none` after build.
- [ ] Run `selfcheck.py` against sample corpus.
- [ ] Push public image and submit its registry reference on LabLab.


## Local validation status

The local suite covers parser behavior, row-level retrieval, citation/output contract, direct-script invocation, worker IPC and sample-corpus retrieval with **mocked image transcriptions**. It does not validate the real Qwen3-VL OCR model, ROCm runtime, GPU VRAM, Docker image size or timing. Those require the actual AMD ROCm GPU container.
