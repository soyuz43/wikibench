# WikiBench

**WikiBench** is an experimental benchmarking framework designed to evaluate large language models on their ability to perform *semantic navigation* through the hyperlink structure of Wikipedia.

The benchmark measures how efficiently an LLM can traverse from a **random starting article** to a fixed **target endpoint** (e.g., `Adolf_Hitler`) by declaring intermediate links — simulating the “fewest clicks” challenge of the human *Wiki Game*.

WikiBench provides reproducible ground-truth paths, cached Wikipedia content, and automated graph traversal tools for model comparison.

---

## Core Components

### `wikibench_pathfinder_async.py`

Implements a **bidirectional asynchronous breadth-first search (BFS)** to determine the shortest valid hyperlink path between two Wikipedia entities.
Outputs include:

* Verified shortest path for benchmarking.
* Forward and backward traversal trees.
* Optional human-readable visualizations stored in `cache/viz/`.

This module defines the **objective baseline** for evaluating LLM reasoning efficiency.

---

### `extract_text_with_links.py`

Fetches and parses the HTML content of a Wikipedia article, extracting text and hyperlinks as structured, LLM-readable markup.

Example output:

```html
<div class="mw-content-ltr mw-parser-output" dir="ltr" lang="en">
UPS Airlines Flight 2976 was a scheduled domestic <link title="Air cargo">cargo flight</link> ...
</div>
```

This allows models to “see” the page’s contents and available link choices without direct web access, enabling simulation of reasoning under constrained observation.

---

### `wikibench_admin.py`

Administrative and developer CLI for managing the WikiBench cache and environment.

Capabilities:

* Clear cached Wikipedia data interactively (`clean` command).
* Optional prompt to remove visualization outputs.
* Display environment configuration (`env` command).
* Launch interactive maintenance shell (`shell` command).

---

### `wikibench_backends.py`

Unified LLM provider layer used by the harness and benchmark runner:

* **Ollama** (local, default when available)
* **OpenAI** (`$OPENAI_API_KEY`)
* **Groq** (`$GROQ_API_KEY`)
* **OpenRouter** (`$OPENROUTER_API_KEY`) — benchmark any OpenRouter model with your own key
* **Generic OpenAI-compatible** endpoints (`$WIKIBENCH_API_KEY`, `$WIKIBENCH_BASE_URL`)

Select with `--provider` or `$WIKIBENCH_PROVIDER`. Model names can also use
prefixes such as `openai:gpt-4o-mini`, `groq:llama-3.3-70b-versatile`, or
`openrouter:meta-llama/llama-3.3-70b-instruct`.

---

### `wikibench_scoring.py`

Computes multi-axis navigation scores (each 0–100):

| Axis | Meaning |
|---|---|
| **Completion** | Whether the target was reached |
| **HopEff** | `optimal_hops / model_hops` on successful runs |
| **Precision** | Fraction of visited nodes that lie on the optimal path |
| **Coverage** | Fraction of optimal intermediate nodes the model visited |
| **Progress** | Average per-hop progress toward the target along the optimal path |
| **Compliance** | Fraction of model attempts that produced a valid move (penalizes retries/hallucinations) |

`Overall` is a weighted average of the axes. Weights can be tuned with
`WIKIBENCH_SCORE_WEIGHTS="completion=0.3,hop_efficiency=0.25,..."`.
Legacy flat metrics (`efficiency`, `percent_optimal`, `excess_hops`, etc.) are
also retained.

### `wikibench_score.py`

Standalone scorecard CLI for scoring existing result files:

```bash
./wikibench_score.py                 # human-readable summary + machine-readable JSON
./wikibench_score.py --per-run       # plus per-run breakdown (e.g. took 4 hops vs optimal 3)
./wikibench_score.py --format human  # human-readable summary only
./wikibench_score.py --format json   # machine-readable JSON only
./wikibench_score.py --format table  # compact comparison table
./wikibench_score.py --format markdown > SCORECARD.md
```

The default human-readable output spells out what each axis means, for example:

```
Model: openrouter:openai/gpt-4o-mini
  Success: 1 of 1 runs reached the target (100%)
  Overall score: 82.4 / 100
  Hops: model averaged 4.0, optimal path is 3.0 (+1.0 extra on successes)
  Hop efficiency: 75.0% of optimal on successful runs
  On optimal path: 80.0% of the pages visited were on the optimal path
  Optimal path covered: 100.0% of required intermediate pages were visited
  Progress: 50.0% average progress toward target per hop
  Valid choices: 66.7% of attempts were valid moves

  Run: Wiki -> Hypertext
    Success: YES (status: success)
    Hops: took 4, optimal is 3 (+1 extra hop); efficiency 75.0%
    On optimal path: 4 of 5 visited pages were on the optimal path (80.0%)
    Optimal path covered: 2 of 2 required intermediate pages visited (100.0%)
    Valid choices: 4 of 6 attempts were valid moves (66.7%)
```

---

### `wikibench_visualize.py`

Renders the Wikipedia link “web” around a run: surrounding links in grey,
the optimal path in blue, the model's path in red, and shared pages in purple.
Outputs a self-contained interactive HTML file (pan/zoom/drag/hover, no
internet or external JS needed) plus an optional PNG.

### `wikibench_webui.py`

Small dependency-free local web UI for browsing runs in `results/` and opening
the interactive path visualizations.

### `wikibench_benchmark.py`

Batch runner and leaderboard aggregator. Accepts CSV/YAML/JSON task files with
`start,target` pairs (including `start=RANDOM`), precomputes/caches optimal
paths, runs each task, and writes per-run + aggregate results.

---

## Project Layout

```
wikibench/
├── cache/                         # Cached pages and visualizations
├── results/                       # Per-run, batch, and optimal-path results
├── tasks/                         # Example batch task files
├── prompts/prompt.yml             # LLM prompt template
├── extract_text_with_links.py     # Wikipedia text/link extraction CLI
├── wikibench_linkextractor.py     # Shared HTML parsing/extraction logic
├── wikibench_pathfinder_async.py  # Ground-truth pathfinding and visualization
├── wikibench_backends.py          # LLM provider abstraction
├── wikibench_scoring.py           # Path-deviation metrics
├── wikibench_benchmark.py         # Batch runner + leaderboard
├── wikibench_ollama_harness.py    # Single-episode navigation harness
└── wikibench_admin.py             # Administrative CLI
```

---

## Installation

### Requirements

* Python ≥ 3.9
* Dependencies: `aiohttp`, `beautifulsoup4`, `python-dotenv`

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt
```

### Setup

```bash
git clone https://github.com/<your-username>/wikibench.git
cd wikibench
mkdir -p cache
```

(Optional) Configure `.env`:

```bash
WIKIBENCH_DEBUG=1
```

---

## Usage

### 1. Generate a Ground Truth Path

Find the shortest hyperlink path between two Wikipedia pages:

```bash
./wikibench_pathfinder_async.py "Systemic_functional_linguistics" "Adolf_Hitler" 2
```

**Example output:**

```
Forward search (depth 0–2):
Systemic_functional_linguistics
 └─> Functional_linguistics
      └─> Soviet_Union

Backward search (depth 0–1):
Adolf_Hitler
 └─> Soviet_Union
```

Results are saved under:

```
cache/viz/<timestamp>.txt
```

---

### 2. Extract Wikipedia Page Links

Generate an LLM-readable version of a page for reasoning experiments:

```bash
./extract_text_with_links.py "UPS Airlines Flight 2976"
```

Outputs cleaned article HTML with embedded `<link title="...">` tags.

---

### 3. Manage Cache and Environment

**Clean cache:**

```bash
./wikibench_admin.py clean
```

Prompts to remove both cached data and visualization directories.

**Inspect environment:**

```bash
./wikibench_admin.py env
```

**Interactive shell:**

```bash
./wikibench_admin.py shell
```

---

### 4. Use a hosted provider

```bash
# OpenAI
OPENAI_API_KEY=sk-... ./wikibench_ollama_harness.py \
  --provider openai --model gpt-4o-mini --start Wiki --target Hypertext

# Groq
GROQ_API_KEY=gsk_... ./wikibench_ollama_harness.py \
  --provider groq --model llama-3.3-70b-versatile --start Wiki --target Hypertext

# OpenRouter (any model from https://openrouter.ai/models)
OPENROUTER_API_KEY=sk-or-... ./wikibench_ollama_harness.py \
  --provider openrouter --model meta-llama/llama-3.3-70b-instruct \
  --start Wiki --target Hypertext

# Discover available OpenRouter model IDs
OPENROUTER_API_KEY=sk-or-... ./wikibench_benchmark.py --list-openrouter-models

# Or use the provider prefix shorthand
./wikibench_ollama_harness.py --model openai:gpt-4o-mini --start Wiki --target Hypertext
./wikibench_ollama_harness.py --model openrouter:openai/gpt-4o-mini --start Wiki --target Hypertext
```

OpenRouter users only need their own `OPENROUTER_API_KEY`; optionally set
`OPENROUTER_SITE_URL` (sent as `HTTP-Referer`) and `OPENROUTER_APP_NAME`
(sent as `X-Title`).

---

### 5. Run a batch benchmark and build a leaderboard

```bash
# Run all tasks in tasks/example.yaml, caching optimal paths
./wikibench_benchmark.py --tasks tasks/example.yaml \
  --model llama3.2:3b --seed 42 --precompute-optimal

# Aggregate existing results into a leaderboard
./wikibench_benchmark.py --leaderboard --leaderboard-md LEADERBOARD.md

# Or print a multi-axis scorecard table
./wikibench_score.py --per-run
```

Task files may be CSV (`start,target`) or YAML/JSON (`tasks: [...]`). Use
`start=RANDOM` with `--seed` for reproducible random starts (from cached page
titles or `$WIKIBENCH_START_POOL`).

---

### 6. Visualize a run's path web

```bash
# Interactive HTML + PNG for a single-run result file
./wikibench_visualize.py results/<run>.json

# Visualize one run from a batch file
./wikibench_visualize.py --batch results/<batch>.json --run 0

# Open automatically, or customize depth / output
./wikibench_visualize.py results/<run>.json --depth 2 --open
./wikibench_visualize.py results/<run>.json --format png --out path.png
```

Colors: **blue** = optimal path, **red** = model path, **purple** = shared,
**grey** = surrounding links. Output goes to `results/viz/`.

### 7. Local web UI

```bash
./wikibench_webui.py --open        # http://127.0.0.1:8000
```

A local front end for the CLI:

- choose a provider and **searchable model dropdown** (OpenRouter catalogue, local Ollama models, etc.)
- auto-reads API keys from the environment or from `secrets.local` in the repo root
  (supports `export KEY=value` and `KEY=value` lines)
- **Random** start-article button; target article is pre-filled from `WIKIBENCH_TARGET` (defaults to `Adolf Hitler`) and can be edited to any title/Wikipedia URL
- configure max steps/retries, BFS depth, seed; the optimal path is computed automatically, Max steps defaults to 1.5× the optimal hop count, and cannot be set below the optimal hop count (enforced both in the UI and server-side)
- run an episode, view scores, and open the interactive path visualization
- browse recorded runs and the leaderboard

Example `secrets.local`:

```bash
export OPENROUTER_API_KEY=sk-or-...
```

### 8. Docker

```bash
docker build -t wikibench .
docker run --rm -it wikibench wikibench_ollama_harness.py --help
```

Ollama is not bundled in the image; point the container at the host with
`--add-host=host.docker.internal:host-gateway -e OLLAMA_HOST=http://host.docker.internal:11434`
and mount the Ollama binary if you want local models.

Preloaded utilities:

```python
clean_cache(confirm=False)
show_env()
info(), warn(), debug(), success(), error()
```

---

## Benchmark Concept

WikiBench evaluates **navigational reasoning** rather than static factual recall.
Each LLM episode consists of:

1. Starting from a random article.
2. Choosing a linked concept (`<link title="...">`) to move to next.
3. Repeating until it reaches the **target endpoint** or fails within a depth limit.

The system compares:

* **LLM traversal efficiency** (number of hops).
* **Semantic plausibility** of link selection.
* **Deviation** from the known optimal path (computed by `wikibench_pathfinder_async.py`).

This structure allows comparative scoring of models on **goal-directed reasoning**, **semantic compression**, and **graph navigation**.

---

## Design Principles

* **Determinism:** Ground-truth paths reproducible via BFS traversal.
* **LLM Interpretability:** Link extraction formatted for model consumption.
* **Asynchronous Efficiency:** Parallelized Wikipedia requests for rapid benchmarking.
* **Transparent Evaluation:** All intermediate states are cached and logged.

---

## Roadmap

* [x] Implement scoring functions for LLM path deviation metrics (`wikibench_scoring.py`).
* [x] Integrate evaluation API for model interaction episodes (provider layer + harness).
* [x] Add support for configurable endpoints and multiple benchmarks (`wikibench_benchmark.py`).
* [x] Introduce leaderboard visualization and run aggregation tools (`--leaderboard`).
* [ ] Optional web UI for configuring and launching runs.

---

## License

Released under the **MIT License**.
See `LICENSE` for details.
