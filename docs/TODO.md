# TODO: Wikibench Benchmark Infrastructure

## Core Development Tasks

### LLM Benchmark Harness
- [x] Create `wikibench_ollama_harness.py`
  - [x] Accept model name, start + target concepts, and optional `max_depth`
  - [x] Call into async BFS logic
  - [x] Let the LLM choose which link to follow next
  - [x] Log full reasoning path

- [x] Support multiple LLM backends
  - [x] Local (Ollama)
  - [x] API (OpenAI, Groq, etc. — via env vars if present)
  - [x] Let user choose which provider at runtime (if multiple detected)

- [x] Use env vars for configuration
  - [x] Target concept (e.g., `WIKIBENCH_TARGET`)
  - [x] Max depth (default: 6)
  - [x] API keys (`OPENAI_API_KEY`, `GROQ_API_KEY`, etc.)

## Benchmark Infrastructure

### Benchmark Setup
- [x] Accept CSV/YAML with `start,target` pairs
  - [x] Allow `start=RANDOM` for random concept selection
- [x] Precompute optimal paths via BFS and store hop counts
- [x] Run models against this and compare model hops vs optimal

### Result Handling
- [x] Output JSON per run: path, hops, time, model metadata
- [x] Write summary: success/failure, percent optimal, etc.

### Reproducibility
- [x] Support random seed override via CLI or env var
- [x] Log model name, version, timestamp, seed in results
- [x] Consider fixed seeds for official benchmark runs

## Deployment & Stretch Goals

### Docker & Platform Support
- [x] Add Dockerfile with all Python dependencies
- [x] Add CLI entrypoint (`CMD ["python", "wikibench_ollama_harness.py"]`)
- [ ] Test on Windows native, WSL, and Linux

### Optional Web UI (GitHub Pages + Local Backend)
- [ ] Build static frontend for config input (model, start/target, etc.)
- [ ] Make backend Python server that listens on localhost and executes benchmark
- [ ] Bridge GitHub Pages frontend to local backend via JS (fetch calls to `localhost:port`)

## Optional Polish

- [x] Replace hardcoded debug `"Adolf_Hitler"` with actual target variable
- [x] Add colored logging for debug/info/success paths
- [x] Add CLI help messages for all scripts
- [x] Create `requirements.txt` or `pyproject.toml`
- [x] Add usage examples to README
- [x] Consider a `--headless` flag to suppress visualization

_Last updated: 2026-12-29_
