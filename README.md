# AI-AgriBench Evaluation Pipeline
### Groq Edition - Free, No Credit Card Required

A lightweight LLM evaluation pipeline built for the AI-AgriBench take-home assignment.
Evaluates two open-source models on 20 agricultural Q&A pairs using an LLM-as-a-Judge
approach, with checkpointing, cost tracking, contamination detection, and a visual dashboard.

---

## Table of Contents

1. [Project Structure](#project-structure)
2. [Quick Start](#quick-start)
3. [How It Works](#how-it-works)
4. [What Each File Does](#what-each-file-does)
5. [Metrics Explained](#metrics-explained)
6. [Output Files](#output-files)
7. [Resuming After a Crash](#resuming-after-a-crash)
8. [Design Decisions](#design-decisions)
9. [Results Summary](#results-summary)

---

## Project Structure

```
agribench/
│
├── pipeline.py               ← Main script - runs all 4 stages end to end
├── visualize.py              ← Reads report files and generates HTML dashboard
├── requirements.txt          ← Single dependency: groq
│
├── data/
│   └── questions.json        ← 20 Q&A pairs from AI-AgriBench dataset (input)
│
├── results/
│   ├── responses/
│   │   ├── llama8b.json      ← Generated answers from Llama 3.1 8B (auto-created)
│   │   └── llama70b.json     ← Generated answers from Llama 3.3 70B (auto-created)
│   └── scores/
│       ├── llama8b.json      ← Judge scores for 8B answers (auto-created)
│       └── llama70b.json     ← Judge scores for 70B answers (auto-created)
│
├── reports/
│   ├── summary_report.json       ← Full evaluation report (auto-created)
│   ├── cost_tracking.json        ← Token usage per stage (auto-created)
│   └── contamination_flags.json  ← Per-question contamination analysis (auto-created)
│
└── visualizations/
    └── dashboard.html        ← Interactive HTML dashboard (auto-created)
```

All files inside `results/`, `reports/`, and `visualizations/` are auto-generated
when you run the pipeline. Only `data/questions.json` is required as input.

---

## Quick Start

### Step 1 - Get a free Groq API key

1. Go to **https://console.groq.com**
2. Sign up (free, no credit card required)
3. Click **API Keys** in the left sidebar
4. Click **Create API Key**, name it anything, and copy it (starts with `gsk_...`)

### Step 2 - Install the dependency

```bash
pip install -r requirements.txt
```

This installs one package: `groq`

### Step 3 - Set your API key

**Mac / Linux:**
```bash
export GROQ_API_KEY=gsk_your_key_here
```

**Windows (Command Prompt):**
```cmd
set GROQ_API_KEY=gsk_your_key_here
```

**Windows (PowerShell):**
```powershell
$env:GROQ_API_KEY="gsk_your_key_here"
```

Alternatively pass it directly to the script:
```bash
python pipeline.py --api-key gsk_your_key_here
```

### Step 4 - Run the pipeline

```bash
python pipeline.py
```

Expected runtime: **3–6 minutes** for all 20 questions × 4 stages.
You will see live progress printed to the terminal as each question completes.

### Step 5 - Generate the dashboard

```bash
python visualize.py
open visualizations/dashboard.html    # Mac
# or just double-click the file in Finder / File Explorer
```

---

## How It Works

The pipeline runs four stages in sequence:

```
questions.json
      │
      ▼
┌─────────────────────────────────┐
│  Stage 1 - Generate Responses   │  Calls Llama 8B and 70B on all 20 questions
└─────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────┐
│  Stage 2 - Judge Responses      │  Scores each answer on 5 metrics (1–5)
└─────────────────────────────────┘  70B judges 8B; 8B judges 70B (swapped)
      │
      ▼
┌─────────────────────────────────┐
│  Stage 3 - Contamination Check  │  Flags questions the model may have memorized
└─────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────┐
│  Stage 4 - Build Report         │  Aggregates everything into JSON reports
└─────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────┐
│  visualize.py                   │  Reads reports → generates dashboard.html
└─────────────────────────────────┘
```

Every API response is saved to disk immediately after it is received (checkpointing).
If the run crashes or is interrupted at any point, re-running `python pipeline.py`
will skip already-completed items and resume from where it stopped.

---

## What Each File Does

### `pipeline.py`

The main script. Contains four functions corresponding to the four stages:

| Function | What it does |
|---|---|
| `generate_responses()` | Sends each question to the subject model, saves answer + token usage |
| `judge_responses()` | Sends question + gold answer + model answer to the judge model, saves scores + rationale |
| `detect_contamination()` | Asks the judge to assess whether the model answer shows signs of memorization |
| `build_report()` | Aggregates all scores into overall, per-category, and per-question breakdowns |

Also contains:
- `call_groq()` - API wrapper with exponential backoff retry on rate limit errors
- `compute_stats()` - computes mean scores per metric from a list of judge entries
- `print_summary()` - prints a readable summary to the terminal when done

### `visualize.py`

Reads the three JSON report files from `reports/` and generates a single
self-contained HTML file with embedded CSS and JavaScript. Does not make any
API calls - it only reads what `pipeline.py` already saved.

Contains:
- `build()` - constructs the full HTML string including all tables, cards, and chart data
- `model_card()` - renders the per-model score card with metric bar charts
- Chart.js radar chart (metric comparison) and horizontal bar chart (per-category)

### `data/questions.json`

The input dataset - 20 Q&A pairs from the AI-AgriBench benchmark. Each entry has:
- `qna_id` - unique identifier (e.g. `qna_000059`)
- `question` - the agricultural question
- `answer` - the expert-written gold answer
- `categories` - one or more topic tags (e.g. `Soils_and_Soil_Health`)

---

## Metrics Explained

Each model answer is scored 1–5 on five metrics by the judge model:

| Metric | Definition |
|---|---|
| **Accuracy** | Is the information factually correct relative to the gold answer? |
| **Relevance** | Does the answer address the question without going off-topic? |
| **Completeness** | Does it cover all the key points in the gold answer? |
| **Conciseness** | Is it appropriately brief? Penalizes padding and unnecessary verbosity. |
| **Actionability** *(bonus)* | Does it give farmers concrete, executable steps with rates, thresholds, and timing? |

**Why Actionability?** The existing four metrics don't capture whether advice is
actually usable in the field. A response can score 5/5 on accuracy, relevance,
completeness, and conciseness and still be useless to a farmer if it says
"ensure adequate nitrogen levels" instead of "apply 40 lbs N/acre when soil
test shows below 20 ppm before spring planting." Agricultural advisory content
is consumed by practitioners making real, time-sensitive decisions - vague
advice can cause actual crop loss or wasted inputs.

### Why LLM-as-a-Judge instead of ROUGE or BERTScore?

Lexical metrics like ROUGE-L penalize correct answers that are phrased differently
from the gold. For example, if the gold says "apply potassium sulfate" and the model
says "use K2SO4," ROUGE would score it low even though it's correct. Agricultural
answers require semantic understanding to evaluate properly - an LLM judge can assess
factual equivalence, not just surface overlap.

### Why swap judge models?

If a model is both the subject being evaluated and one of the judges scoring it,
it introduces self-serving bias - the model finds its own phrasing familiar and
tends to score it favorably. To prevent this:
- **70B judges 8B answers**
- **8B judges 70B answers**

This mirrors the rotating judge panel methodology used in the official AI-AgriBench
leaderboard.

---

## Output Files

| File | Description |
|---|---|
| `results/responses/llama8b.json` | All 20 answers from Llama 3.1 8B, keyed by `qna_id` |
| `results/responses/llama70b.json` | All 20 answers from Llama 3.3 70B, keyed by `qna_id` |
| `results/scores/llama8b.json` | Judge scores for 8B (5 metrics + rationale per question) |
| `results/scores/llama70b.json` | Judge scores for 70B (5 metrics + rationale per question) |
| `reports/summary_report.json` | Overall + per-category + per-question score breakdown |
| `reports/cost_tracking.json` | Token counts (input/output/total) per stage |
| `reports/contamination_flags.json` | Risk level + confidence + rationale per question |
| `visualizations/dashboard.html` | Self-contained interactive HTML dashboard |

---

## Resuming After a Crash

Every API response is checkpointed to disk immediately. If the pipeline stops
for any reason (rate limit, network error, keyboard interrupt), just re-run:

```bash
python pipeline.py
```

Already-completed questions are detected and skipped automatically. You will see
`[skip]` printed next to those question IDs.

You can also skip entire stages if needed:

```bash
# Skip generation, re-run judging on existing responses:
python pipeline.py --skip-generation

# Skip both generation and judging, just rebuild the report:
python pipeline.py --skip-generation --skip-judging

# Skip contamination check only:
python pipeline.py --skip-contamination
```

---

## Design Decisions

**Model choice - Llama 3.1 8B vs Llama 3.3 70B:**
These two models represent meaningfully different capability tiers - 8B is optimized
for speed and efficiency, 70B for reasoning depth. Both are free on Groq with generous
rate limits (30 req/min, 14,400 req/day). The size difference produces genuinely
different results that make the comparison interesting.

**Groq over Gemini or Anthropic:**
Groq provides truly free inference with no credit card required and no daily quota
exhaustion on first use. Gemini's free tier showed `limit: 0` quota errors.
Anthropic's API requires prepaid credits separate from a Claude Pro subscription.

**Temperature 0.2:**
Low temperature for both subject and judge models ensures consistent, deterministic
outputs. Higher temperature would introduce variance across runs, making it harder
to compare models fairly.

**Checkpointing strategy:**
Each response is written to disk immediately after the API call returns, not in
batches. This means a crash loses at most one in-progress API call, not an entire
stage.

**Contamination detection approach:**
An LLM judge reviews each model answer for signals of memorization: unusually
specific statistics, verbatim extension bulletin phrasing, confident regional
details without hedging. This is a heuristic - a rigorous approach would compare
embeddings against known pretraining corpora. Flagged questions should be
interpreted as "worth investigating" rather than "definitively contaminated."

---

## Results Summary

*(Generated from actual pipeline run - April 19, 2026)*

| Metric | Llama 3.1 8B | Llama 3.3 70B | Winner |
|---|---|---|---|
| Accuracy | 4.833 | 4.900 | 70B |
| Relevance | 4.944 | 5.000 | 70B |
| Completeness | 4.444 | 4.000 | 8B |
| Conciseness | 3.000 | 3.700 | 70B |
| Actionability | 3.944 | 4.550 | 70B |

**Key findings:**
- 70B outperforms 8B on 4 of 5 metrics
- Both models score high on accuracy and relevance (>4.8) - agronomic knowledge is well-represented in both
- Conciseness is lowest for both, consistent with the AI-AgriBench paper finding that models tend to over-explain vs. expert-written gold answers
- 70B scores notably higher on actionability (+0.6), suggesting it provides more concrete, executable guidance
- 2 questions flagged high contamination risk (`qna_000161`, `qna_000417`) - model answers show specific phrasing consistent with extension bulletin memorization
- 2 parse errors on 8B judging (qna_000067, qna_000041) - judge returned malformed JSON; those questions are excluded from 8B averages
