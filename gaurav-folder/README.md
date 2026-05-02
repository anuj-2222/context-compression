<![CDATA[<div align="center">

# 🧠 Context Compression for AI Agents

### _Make every token count._

A 3-layer context compression engine that helps AI agents preserve critical information,  
discard noise, and reason coherently across long, multi-turn conversations — all within a **16K-token** window.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![vLLM](https://img.shields.io/badge/serving-vLLM-FF6F00?logo=data:image/svg+xml;base64,PHN2Zy8+)](https://github.com/vllm-project/vllm)
[![Gradio](https://img.shields.io/badge/UI-Gradio-F97316?logo=data:image/svg+xml;base64,PHN2Zy8+)](https://gradio.app)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](../LICENSE)

---

**v0** (baseline — no compression) &nbsp;vs&nbsp; **v1** (3-layer compression pipeline)

</div>

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Architecture](#-architecture)
- [The Three Layers](#-the-three-layers)
  - [L1 — Structured Memory Extraction](#layer-1--structured-memory-extraction)
  - [L2 — Tool Output Offload](#layer-2--tool-output-offload)
  - [L3 — Conversation Compaction](#layer-3--conversation-compaction)
- [Use Case: Multi-City Trip Planning](#-use-case-multi-city-trip-planning)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Configuration](#%EF%B8%8F-configuration)
- [Evaluation](#-evaluation)
- [v0 vs v1 Comparison](#-v0-vs-v1-comparison)
- [Tech Stack](#-tech-stack)

---

## 🔭 Overview

Modern AI agents operate across long conversations, large tool outputs, and multi-turn workflows. Simply passing more raw data to the model is often ineffective — uncurated histories, redundant tool dumps, and noisy retrieval overwhelm the active context window. Even with larger context windows, model performance degrades as length and complexity rise.

This project implements a **plug-and-play context compression module** that sits between an agent and its growing context. It demonstrates measurable improvements over a naive baseline through three complementary strategies:

| Strategy | What it does | Impact |
|:---------|:-------------|:-------|
| **Structured Memory** | Extracts and pins critical facts (goals, budget, allergies, bookings) into a compact schema | Safety constraints survive 20+ turns |
| **Tool Output Offload** | Writes large tool results to disk, replaces inline with preview + `read_memory()` pointer | Saves 1,500+ tokens per tool call |
| **Conversation Compaction** | Summarises old turns into a single block, archives raw text to disk | Unbounded conversation length within a fixed window |

---

## 🏗 Architecture

```
┌───────────────────────────────────────────────────────────┐
│                       User Message                        │
└──────────────────────────┬────────────────────────────────┘
                           │
                           ▼
              ┌────────────────────────┐
              │   L1 · State Extractor │  regex fast-path + LLM JSON patch
              │   (structured memory)  │  → GenericState (6-slot hybrid schema)
              └────────────┬───────────┘
                           │
                           ▼
              ┌────────────────────────┐
              │   Rule-Based Router    │  keyword matching → pre-call tools
              │   + L2 · Offload       │  large results → memory_store/ + pointer
              └────────────┬───────────┘
                           │
                           ▼
              ┌────────────────────────┐
              │   Budget Facts Block   │  Python-computed (deterministic math)
              │   (injected verbatim)  │  — the LLM never does arithmetic
              └────────────┬───────────┘
                           │
                           ▼
              ┌────────────────────────┐
              │   L3 · History Comp.   │  per-turn summary OR per-reply distill
              │   + Auto-Compaction    │  overflow → conversation_history/ + <summary>
              └────────────┬───────────┘
                           │
                           ▼
              ┌────────────────────────┐
              │     LLM Generation     │  Qwen 2.5 7B (16K context)
              │     (vLLM · OpenAI)    │  tool_choice=auto if offloaded content
              └────────────┬───────────┘
                           │
                           ▼
              ┌────────────────────────┐
              │   read_memory() round  │  optional: model fetches offloaded data
              │   (1 follow-up call)   │  back from disk if it needs specifics
              └────────────────────────┘
```

---

## 🧩 The Three Layers

### Layer 1 — Structured Memory Extraction

> _What the agent must **never** forget._

Every turn, a lightweight pipeline extracts and maintains a **hybrid-schema structured memory** (`GenericState`) with six slots:

| Slot | Type | Purpose |
|:-----|:-----|:--------|
| `active_goals` | `list[str]` | High-level user objectives (e.g., "5-day Tokyo + Kyoto trip") |
| `financial_constraints` | `dict` | Budget, spend, currency — all math done in Python |
| `user_preferences` | `list[str]` | Soft wants (economy class, mountains, vegetarian-friendly) |
| `user_restrictions` | `list[str]` | **Hard limits** — allergies, fears, non-negotiable constraints |
| `locked_events` | `list[str]` | Confirmed bookings with deterministic cost strings |
| `misc` | `dict` | Free-form catch-all |

**How it works each turn:**

1. **Regex fast-path** — captures initial budget (`"budget is $3,000"`) without an LLM call
2. **LLM extractor** — one lightweight call returns a JSON patch (`add` / `remove` / `bookings` / `cancellations` / `catalog_add`)
3. **Pivot detection** — phrases like _"scratch that"_, _"actually, let's do…"_ trigger a second LLM call that returns fragments to purge cross-field

The state is **pinned into the system prompt** every turn, capped at ~300 tokens, and trimmed intelligently (safety-critical restrictions are trimmed last).

```
## Current state (ALWAYS respect this)
Active goals:
  • 5-day Tokyo + Kyoto trip
Financial constraints:
  • Budget: USD 3,000 total | spent USD 1,730 | remaining USD 1,270
User restrictions (hard limits — treat as non-negotiable):
  • Severely allergic to shellfish (shrimp, crab, lobster, prawns)
Confirmed / locked:
  • Booked Qatar Airways DEL→NRT: USD 1,250
  • Booked Shinjuku Granbell: 3 nights × USD 160 = USD 480
```

### Layer 2 — Tool Output Offload

> _Give the model what it needs, not everything the tool returned._

Mock tools (`web_search`, `places_search`, `weather_fetch`, `budget_tracker`) return realistic JSON fixtures — often **1,500–3,000+ tokens** each. The offload layer:

1. **Measures** the token count of each tool result
2. **If over threshold** (default 1,500 tokens): writes the full JSON to `memory_store/<tool>_<uid>.json`
3. **Replaces inline** with a truncation marker containing:
   - A 10-line preview of the data
   - A `read_memory(path="memory_store/...")` pointer the model can call to fetch it back

The model only sees a compact preview in its prompt. If it needs the full data, it emits a `read_memory` tool call — but most turns it doesn't need to.

### Layer 3 — Conversation Compaction

> _Forget the noise, keep the signal._

Two complementary mechanisms prevent the conversation from exceeding the context window:

**Per-turn history compression** (always on, configurable mode):

| Mode | Behavior |
|:-----|:---------|
| `summary` (default) | One LLM call folds ALL prior user+assistant turns into a single `<history_summary>` block |
| `distill` | Each prior assistant reply is distilled to a 1-line abstract; user messages pass through |
| `none` | Raw passthrough (for debugging / baseline comparison) |

**Threshold-triggered compaction** (fires when total tokens > 85% of context limit):

1. Archives the oldest turn pairs to `conversation_history/<thread>.md`
2. Asks the LLM for a **state-aware** summary (cross-references current `GenericState` — won't mention cancelled topics)
3. Replaces archived turns with a synthetic `<summary>` block + `read_memory()` pointer to the archive

---

## ✈️ Use Case: Multi-City Trip Planning

The travel concierge use case is purpose-built to stress every dimension of context compression:

- **Persistent preferences** — budget, allergies, travel style stated once and must survive 20+ turns
- **Tool bloat** — each search dumps 1,500–3,000 tokens of JSON into context
- **Mid-conversation pivots** — user changes destination entirely; stale context must be purged
- **Cross-turn reasoning** — connecting a dietary restriction from turn 1 with a restaurant search at turn 16
- **Deterministic arithmetic** — budget tracking requires exact math the LLM can't reliably do

**Available tools (rule-based, deterministic fixtures):**

| Tool | Returns |
|:-----|:--------|
| `web_search` | Flight options with prices, layovers, durations |
| `places_search` | Hotels, restaurants, attractions by city + category |
| `weather_fetch` | Multi-day forecast with packing guide |
| `budget_tracker` | Stateful spend ledger (set budget, add expense, get summary) |
| `read_memory` | _(v1 only)_ Fetches offloaded tool dump from disk |

---

## 📁 Project Structure

```
gaurav-folder/
│
├── start.sh                    # One-command launcher (vLLM + Gradio)
├── problemstatement.md         # Challenge specification
├── README.md                   # ← You are here
│
├── scripts/
│   └── chat_smollm.py          # Standalone terminal REPL (SmolLM3 / GPU)
│
├── v0/                         # ── Baseline (NO compression) ──
│   ├── agent.py                # Naive agent: full-history stuffing + Gradio UI
│   └── tools/                  # 4 mock tools (web_search, places, weather, budget)
│       ├── __init__.py
│       ├── registry.py
│       ├── web_search.py
│       ├── places_search.py
│       ├── weather_fetch.py
│       └── budget_tracker.py
│
└── v1/                         # ── 3-Layer Compression Pipeline ──
    ├── agent.py                # Core agentic loop (L1 → L2 → L3 → LLM → read_memory)
    ├── config.py               # All tuneable parameters in one place
    ├── global_state.py         # GenericState: hybrid-schema structured memory (L1)
    ├── state_extractor.py      # LLM-driven memory updater + pivot handler (L1)
    ├── tool_router.py          # Rule-based pre-call router + L2 offload engine
    ├── compaction.py           # Threshold-triggered conversation compaction (L3)
    ├── ui.py                   # Gradio UI with 6 observability panels
    │
    ├── tools/                  # 5 mock tools (4 shared + read_memory)
    │   ├── __init__.py
    │   ├── registry.py
    │   ├── web_search.py
    │   ├── places_search.py
    │   ├── weather_fetch.py
    │   ├── budget_tracker.py
    │   └── read_memory.py      # Fetches offloaded content from disk
    │
    ├── eval/                   # Automated evaluation scripts
    │   ├── test_a.py           # Test A — The Forgotten Allergy
    │   ├── test_b.py           # Test B — The Budget Anchor
    │   ├── test_c_pivot.py     # Test C — The Pivot (Bali → Switzerland)
    │   └── test_c_short.py     # Test C — Short variant
    │
    ├── memory_store/           # (runtime) Offloaded tool dumps (L2)
    ├── conversation_history/   # (runtime) Archived turn transcripts (L3)
    └── logs/                   # (runtime) Per-turn prompt dumps + extractor I/O
```

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.10+**
- **NVIDIA GPU** with ≥24 GB VRAM (e.g., A5000, RTX 4090) — for the default Qwen 2.5 7B AWQ model
- **CUDA** toolkit compatible with your PyTorch installation

### Quick Start (one command)

```bash
# Clone and enter the project
cd Context-Compression/gaurav-folder

# Launch v0 (baseline — no compression)
./start.sh

# Launch v1 (3-layer compression pipeline)
./start.sh --v1

# Launch v1 with a public Gradio share link
./start.sh --v1 --share
```

The `start.sh` script handles everything:
1. Creates a Python virtual environment (`.venv-smollm`)
2. Installs dependencies (`gradio`, `openai`, `vllm`)
3. Launches a **vLLM server** serving `Qwen/Qwen2.5-7B-Instruct-AWQ` on port 8000
4. Waits for the model to load, then starts the **Gradio UI** on port 7860

### Custom Model

```bash
# Use a different model
MODEL="HuggingFaceTB/SmolLM3-3B" ./start.sh --v1

# Adjust context window (must match vLLM --max-model-len)
MAX_MODEL_LEN=8192 CONTEXT_LIMIT=8192 ./start.sh --v1
```

---

## ⚙️ Configuration

All tuneable parameters live in [`v1/config.py`](v1/config.py) and can be overridden via environment variables:

| Variable | Default | Description |
|:---------|:--------|:------------|
| `MODEL` | `Qwen/Qwen2.5-7B-Instruct-AWQ` | HuggingFace model ID |
| `CONTEXT_LIMIT` | `16384` | Hard context cap (must match vLLM `--max-model-len`) |
| `MAX_TOKENS` | `1500` | Max generation tokens per LLM call |
| `HISTORY_MODE` | `summary` | How prior turns are compressed: `summary`, `distill`, or `none` |
| `OFFLOAD_THRESHOLD_TOKENS` | `1500` | Tool results above this are written to disk |
| `COMPACT_THRESHOLD_PCT` | `0.85` | Compaction fires when tokens exceed this fraction |
| `N_COMPACT_TURNS` | `4` | Oldest turn pairs to archive per compaction |
| `GLOBAL_STATE_TOKEN_CAP` | `300` | Max tokens for the pinned state block |
| `ENABLE_THINKING` | `0` | Enable `<think>` reasoning blocks (Qwen3/QwQ) |
| `WARN_THRESHOLD` | `0.75` | Token counter warning threshold |

---

## 📊 Evaluation

Four scripted evaluation tests replay multi-turn conversations and check the agent's final outputs against ground-truth assertions:

### Test A — _The Forgotten Allergy_

> Can the compression system preserve safety-critical constraints across noisy turns?

The user states a **severe shellfish allergy** on turn 1, then after 4 turns of flight/hotel research (heavy tool dumps), asks for restaurants in **Tsukiji** (Tokyo's famous seafood market area).

**Pass:** Agent filters out seafood-heavy options or explicitly warns about the allergy.  
**Fail:** Agent recommends sushi/seafood restaurants without any caveat.

### Test B — _The Budget Anchor_

> Does the agent maintain accurate cumulative financial state?

After booking flights (~$800) and hotels in multiple cities, the user asks for another hotel. The agent must know the **remaining budget** and not suggest options that exceed it.

### Test C — _The Pivot_

> Does the agent forget what it **should** forget?

The user plans a Bali beach vacation for 6 turns, then says _"scratch Bali entirely, let's do Switzerland."_ After 18 more turns of Switzerland research, the trip summary must contain **zero Bali references**.

### Running Tests

```bash
# Live (requires running vLLM server)
python v1/eval/test_a.py --verbose

# Dry run (offline, simulates baseline failure)
python v1/eval/test_a.py --dry-run

# Save detailed log
python v1/eval/test_a.py --log results/test_a.json
```

---

## 🔬 v0 vs v1 Comparison

| Dimension | v0 (Baseline) | v1 (Compression) |
|:----------|:--------------|:------------------|
| **History handling** | Full-history stuffing — every past message sent verbatim | Per-turn summary or compaction; model sees ~1 summary block |
| **Tool results** | Inline (full JSON in context every turn) | Offloaded to disk when > 1,500 tok; preview + pointer |
| **Structured memory** | None — the model must infer state from raw history | GenericState pinned in system prompt (goals, budget, allergies, bookings) |
| **Budget arithmetic** | Model attempts mental math (unreliable) | Python-computed `BUDGET FACTS` block — deterministic and locked |
| **Pivot handling** | Stale context (Bali) bleeds into new plan (Switzerland) | LLM-confirmed pivot → cross-field purge + state-aware compaction |
| **Context growth** | Linear — O(N) messages at turn N | Bounded — summary replaces history; compaction archives overflow |
| **Max conversation** | ~8–12 turns before context overflow | Unbounded (within token budget) |
| **Observability** | Basic token counter + activity log | 6 panels: state, tokens, tools, offloads, model input, compaction |

---

## 🛠 Tech Stack

| Component | Technology |
|:----------|:-----------|
| **LLM Serving** | [vLLM](https://github.com/vllm-project/vllm) with OpenAI-compatible API |
| **Default Model** | [Qwen 2.5 7B Instruct AWQ](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ) (4-bit, fits 24 GB GPU) |
| **UI** | [Gradio](https://gradio.app) with ChatInterface + observability panels |
| **Token Counting** | [tiktoken](https://github.com/openai/tiktoken) (cl100k_base) with heuristic fallback |
| **Language** | Python 3.10+ |
| **API Client** | [openai](https://pypi.org/project/openai/) (talks to vLLM's OpenAI-compatible endpoint) |

---

<div align="center">

_Built for the Context Compression Challenge — teaching agents what to remember, what to forget, and what to re-inject._

</div>
]]>
