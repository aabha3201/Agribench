"""
AI-AgriBench Evaluation Pipeline — Groq Edition
================================================
Uses Groq's free API (no credit card required).

Subject models:
  - llama-3.1-8b-instant   (fast, smaller)
  - llama-3.3-70b-versatile (stronger, larger)

Judge swap (to prevent self-scoring bias):
  - 70b judges 8b answers
  - 8b judges 70b answers

Metrics: accuracy, relevance, completeness, conciseness, actionability (bonus)

Bonus features included:
  - 5th metric: Actionability
  - Cost tracking (token usage per model/stage — Groq free tier = $0)
  - Contamination detection (LLM-based flagging per question)
  - Full checkpointing (re-run safely after any crash)

Setup:
  1. Go to https://console.groq.com  → sign up free, no credit card
  2. Go to API Keys → Create API Key → copy it
  3. export GROQ_API_KEY=gsk_...
  4. python pipeline.py
"""

import os
import re
import json
import time
import argparse
from pathlib import Path
from datetime import datetime

from groq import Groq, RateLimitError, APIError

# ── Configuration ─────────────────────────────────────────────────────────────

SUBJECT_MODELS = {
    "llama8b":  "llama-3.1-8b-instant",
    "llama70b": "llama-3.3-70b-versatile",
}

# Judge swap: each model judged by the other
JUDGE_FOR = {
    "llama8b":  "llama-3.3-70b-versatile",
    "llama70b": "llama-3.1-8b-instant",
}

DATA_FILE     = Path("data/questions.json")
RESPONSES_DIR = Path("results/responses")
SCORES_DIR    = Path("results/scores")
REPORT_FILE   = Path("reports/summary_report.json")
COST_FILE     = Path("reports/cost_tracking.json")
CONTAM_FILE   = Path("reports/contamination_flags.json")

MAX_RETRIES  = 5
RETRY_DELAYS = [5, 10, 20, 40, 60]
CALL_DELAY   = 1.0   # seconds between calls (Groq free tier: 30 req/min)

METRICS = ["accuracy", "relevance", "completeness", "conciseness", "actionability"]

# ── Prompts ───────────────────────────────────────────────────────────────────

SUBJECT_SYSTEM = """\
You are an expert agronomist advising farmers and agricultural professionals.
Answer the question clearly, accurately, and practically.
Base your answer on established agricultural science and extension knowledge.
Be thorough but concise — every sentence should add value.\
"""

JUDGE_SYSTEM = """\
You are an expert agricultural evaluation judge.
Score AI-generated answers to agronomic questions against a gold-standard expert answer.
Return ONLY valid JSON — no markdown fences, no preamble, no text outside the JSON object.\
"""

JUDGE_PROMPT = """\
You are evaluating an AI model's answer to an agricultural advisory question.

QUESTION:
{question}

GOLD ANSWER (written by an agronomic expert):
{gold_answer}

MODEL ANSWER (to be scored):
{model_answer}

Score the MODEL ANSWER on each metric from 1 (poor) to 5 (excellent):

1. accuracy      — Is the information factually correct relative to the gold answer?
2. relevance     — Does the answer address the specific question without going off-topic?
3. completeness  — Does it cover all the key points present in the gold answer?
4. conciseness   — Is it appropriately brief? Penalize padding and unnecessary verbosity.
5. actionability — Does it give farmers concrete, executable steps with specifics (rates,
                   thresholds, timing, conditions)? Generic advice like "monitor regularly"
                   scores low. Specific guidance like "apply 40 lbs N/acre when soil test
                   shows below 20 ppm" scores high. This matters uniquely for agriculture
                   because vague advice can cause real crop loss or wasted inputs.

Return ONLY this exact JSON and nothing else:
{{
  "accuracy":      {{"score": <1-5>, "rationale": "<one sentence>"}},
  "relevance":     {{"score": <1-5>, "rationale": "<one sentence>"}},
  "completeness":  {{"score": <1-5>, "rationale": "<one sentence>"}},
  "conciseness":   {{"score": <1-5>, "rationale": "<one sentence>"}},
  "actionability": {{"score": <1-5>, "rationale": "<one sentence>"}}
}}\
"""

CONTAMINATION_SYSTEM = """\
You are an expert evaluating whether an AI model's answer shows signs of memorization
from pretraining data rather than genuine reasoning from agricultural knowledge.
Return ONLY valid JSON.\
"""

CONTAMINATION_PROMPT = """\
Assess whether this AI-generated answer shows signs of data contamination — i.e., the model
may have memorized this specific Q&A pair from pretraining rather than reasoning from general
agricultural knowledge.

QUESTION:
{question}

MODEL ANSWER:
{model_answer}

Contamination signals to look for:
- Unusually specific statistics or figures not derivable from general knowledge
- Verbatim or near-verbatim phrasing matching what a reference document would say
- Confident recall of highly specific regional details without hedging
- Structural mirroring of a typical extension bulletin format

Return ONLY this exact JSON:
{{
  "contamination_risk": "<low|medium|high>",
  "confidence": <0.0-1.0>,
  "signals": ["<signal if any>"],
  "rationale": "<one sentence summary>"
}}\
"""

# ── Utilities ─────────────────────────────────────────────────────────────────

def load_questions():
    with open(DATA_FILE) as f:
        return json.load(f)

def save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)

def load_json(path: Path):
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {}

def parse_json_response(raw: str) -> dict:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned.strip())

def call_groq(client, model_id: str, system: str, user_prompt: str) -> tuple[str, dict]:
    """Call Groq API with exponential backoff on rate limits."""
    for attempt in range(MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=model_id,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user_prompt},
                ],
                temperature=0.2,
                max_tokens=1024,
            )
            text  = response.choices[0].message.content
            usage = {
                "input_tokens":  response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens,
                "total_tokens":  response.usage.total_tokens,
            }
            return text, usage

        except RateLimitError:
            if attempt < MAX_RETRIES:
                wait = RETRY_DELAYS[min(attempt, len(RETRY_DELAYS) - 1)]
                print(f"\n    ⚠  Rate limit — retrying in {wait}s (attempt {attempt+1}/{MAX_RETRIES})")
                time.sleep(wait)
            else:
                raise

        except APIError as e:
            if attempt < MAX_RETRIES:
                wait = RETRY_DELAYS[min(attempt, len(RETRY_DELAYS) - 1)]
                print(f"\n    ⚠  API error: {str(e)[:60]} — retrying in {wait}s")
                time.sleep(wait)
            else:
                raise

# ── Stage 1 — Generate responses ──────────────────────────────────────────────

def generate_responses(client, questions, model_key, model_id, cost_tracker):
    ckpt_file  = RESPONSES_DIR / f"{model_key}.json"
    checkpoint = load_json(ckpt_file)

    print(f"\n{'='*64}")
    print(f"  GENERATING  |  {model_key.upper()} ({model_id})")
    print(f"{'='*64}")

    for q in questions:
        qid = q["qna_id"]
        if qid in checkpoint:
            print(f"  [skip]  {qid}")
            continue

        print(f"  [gen]   {qid} ...", end=" ", flush=True)
        answer, usage = call_groq(client, model_id, SUBJECT_SYSTEM, q["question"])

        checkpoint[qid] = {
            "qna_id":   qid,
            "question": q["question"],
            "answer":   answer,
            "usage":    usage,
            "cost_usd": 0.0,   # Groq free tier
        }
        save_json(ckpt_file, checkpoint)

        ct = cost_tracker.setdefault(model_key, {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cost_usd": 0.0})
        ct["input_tokens"]  += usage["input_tokens"]
        ct["output_tokens"] += usage["output_tokens"]
        ct["total_tokens"]  += usage["total_tokens"]

        print(f"done  ({usage['total_tokens']} tokens)")
        time.sleep(CALL_DELAY)

    print(f"\n  ✓ {len(checkpoint)}/{len(questions)} responses saved → {ckpt_file}")
    return checkpoint

# ── Stage 2 — Judge responses ─────────────────────────────────────────────────

def judge_responses(client, questions, model_key, model_id, responses, cost_tracker):
    judge_model = JUDGE_FOR[model_key]
    ckpt_file   = SCORES_DIR / f"{model_key}.json"
    checkpoint  = load_json(ckpt_file)
    q_map       = {q["qna_id"]: q for q in questions}

    print(f"\n{'='*64}")
    print(f"  JUDGING  |  subject: {model_key.upper()}  |  judge: {judge_model}")
    print(f"{'='*64}")

    for qid, resp in responses.items():
        if qid in checkpoint:
            print(f"  [skip]  {qid}")
            continue

        q      = q_map[qid]
        prompt = JUDGE_PROMPT.format(
            question=q["question"],
            gold_answer=q["answer"],
            model_answer=resp["answer"],
        )

        print(f"  [judge] {qid} ...", end=" ", flush=True)
        raw, usage = call_groq(client, judge_model, JUDGE_SYSTEM, prompt)

        try:
            scores = parse_json_response(raw)
        except json.JSONDecodeError:
            print("PARSE ERROR — storing raw")
            scores = {"parse_error": True, "raw": raw}

        checkpoint[qid] = {
            "qna_id":      qid,
            "categories":  q.get("categories", []),
            "judge_model": judge_model,
            "scores":      scores,
            "usage":       usage,
            "cost_usd":    0.0,
        }
        save_json(ckpt_file, checkpoint)

        judge_key = f"judge_{model_key}"
        ct = cost_tracker.setdefault(judge_key, {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cost_usd": 0.0})
        ct["input_tokens"]  += usage["input_tokens"]
        ct["output_tokens"] += usage["output_tokens"]
        ct["total_tokens"]  += usage["total_tokens"]

        print(f"done  ({usage['total_tokens']} tokens)")
        time.sleep(CALL_DELAY)

    print(f"\n  ✓ {len(checkpoint)}/{len(responses)} scores saved → {ckpt_file}")
    return checkpoint

# ── Stage 3 — Contamination detection ────────────────────────────────────────

def detect_contamination(client, questions, responses_8b, cost_tracker):
    ckpt_file  = CONTAM_FILE
    checkpoint = load_json(ckpt_file)
    q_map      = {q["qna_id"]: q for q in questions}
    judge      = "llama-3.1-8b-instant"   # use smaller model (cheaper/faster)

    print(f"\n{'='*64}")
    print(f"  CONTAMINATION CHECK  |  judge: {judge}")
    print(f"{'='*64}")

    for qid, resp in responses_8b.items():
        if qid in checkpoint:
            print(f"  [skip]  {qid}")
            continue

        q      = q_map[qid]
        prompt = CONTAMINATION_PROMPT.format(
            question=q["question"],
            model_answer=resp["answer"],
        )

        print(f"  [check] {qid} ...", end=" ", flush=True)
        raw, usage = call_groq(client, judge, CONTAMINATION_SYSTEM, prompt)

        try:
            result = parse_json_response(raw)
        except json.JSONDecodeError:
            result = {"parse_error": True, "raw": raw}

        checkpoint[qid] = {
            "qna_id":     qid,
            "question":   q["question"],
            "categories": q.get("categories", []),
            "result":     result,
        }
        save_json(ckpt_file, checkpoint)

        ct = cost_tracker.setdefault("contamination", {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cost_usd": 0.0})
        ct["input_tokens"]  += usage["input_tokens"]
        ct["output_tokens"] += usage["output_tokens"]
        ct["total_tokens"]  += usage["total_tokens"]

        risk = result.get("contamination_risk", "?")
        icon = "🔴" if risk == "high" else "🟡" if risk == "medium" else "🟢"
        print(f"{icon} {risk}")
        time.sleep(CALL_DELAY)

    print(f"\n  ✓ Contamination check complete → {ckpt_file}")
    return checkpoint

# ── Stage 4 — Build report ────────────────────────────────────────────────────

def compute_stats(entries: list) -> dict:
    totals = {m: [] for m in METRICS}
    for entry in entries:
        s = entry.get("scores", {})
        if s.get("parse_error"):
            continue
        for m in METRICS:
            if m in s and isinstance(s[m], dict) and "score" in s[m]:
                totals[m].append(s[m]["score"])
    return {m: round(sum(v)/len(v), 3) if v else None for m, v in totals.items()}

def _avg(stats: dict) -> float:
    vals = [v for v in stats.values() if v is not None]
    return round(sum(vals)/len(vals), 3) if vals else 0.0

def build_report(questions, scores_8b, scores_70b, contam_flags):
    q_map  = {q["qna_id"]: q for q in questions}
    report = {
        "generated_at":          datetime.utcnow().isoformat() + "Z",
        "num_questions":         len(questions),
        "models": {
            "llama8b":  SUBJECT_MODELS["llama8b"],
            "llama70b": SUBJECT_MODELS["llama70b"],
        },
        "overall":               {},
        "per_category":          {},
        "per_question":          {},
        "contamination_summary": {},
    }

    report["overall"]["llama8b"]  = compute_stats(list(scores_8b.values()))
    report["overall"]["llama70b"] = compute_stats(list(scores_70b.values()))

    categories = {c for q in questions for c in q.get("categories", [])}
    for cat in sorted(categories):
        s8  = [scores_8b[qid]  for qid in scores_8b  if cat in q_map.get(qid, {}).get("categories", [])]
        s70 = [scores_70b[qid] for qid in scores_70b if cat in q_map.get(qid, {}).get("categories", [])]
        report["per_category"][cat] = {
            "llama8b":  compute_stats(s8),
            "llama70b": compute_stats(s70),
            "n": len(s8),
        }

    for qid in scores_8b:
        q   = q_map.get(qid, {})
        s8  = scores_8b.get(qid, {})
        s70 = scores_70b.get(qid, {})
        cf  = contam_flags.get(qid, {}).get("result", {})
        report["per_question"][qid] = {
            "question":           q.get("question", ""),
            "categories":         q.get("categories", []),
            "llama8b":  {m: s8.get("scores",  {}).get(m, {}) for m in METRICS},
            "llama70b": {m: s70.get("scores", {}).get(m, {}) for m in METRICS},
            "contamination_risk": cf.get("contamination_risk", "unknown"),
        }

    risks = {}
    for v in contam_flags.values():
        r = v.get("result", {}).get("contamination_risk", "unknown")
        risks[r] = risks.get(r, 0) + 1
    report["contamination_summary"] = risks
    return report

def print_summary(report):
    print("\n" + "="*64)
    print("  EVALUATION SUMMARY")
    print("="*64)
    for mk in ["llama8b", "llama70b"]:
        stats = report["overall"][mk]
        print(f"\n  {mk.upper()} ({SUBJECT_MODELS[mk]})")
        for m, v in stats.items():
            bar = "█" * int((v or 0) * 7)
            val = f"{v:.3f}" if v else "N/A  "
            print(f"    {m:<14} {val}  {bar}")

    print("\n  PER-CATEGORY")
    for cat, data in report["per_category"].items():
        a = _avg(data["llama8b"])
        b = _avg(data["llama70b"])
        winner = "70b" if b > a else "8b" if a > b else "Tie"
        print(f"    {cat:<46} 8b:{a:.2f}  70b:{b:.2f}  → {winner}")

    cs = report.get("contamination_summary", {})
    print(f"\n  CONTAMINATION  🟢low:{cs.get('low',0)}  🟡medium:{cs.get('medium',0)}  🔴high:{cs.get('high',0)}")
    print(f"\n  Report → {REPORT_FILE}")
    print(f"  Costs  → {COST_FILE}")

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="AI-AgriBench Groq evaluation pipeline")
    parser.add_argument("--api-key", default=os.getenv("GROQ_API_KEY"),
                        help="Groq API key (or set GROQ_API_KEY env var)")
    parser.add_argument("--skip-generation",    action="store_true")
    parser.add_argument("--skip-judging",       action="store_true")
    parser.add_argument("--skip-contamination", action="store_true")
    args = parser.parse_args()

    if not args.api_key:
        raise SystemExit(
            "\n  ERROR: No API key found.\n"
            "  Option A:  export GROQ_API_KEY=gsk_...\n"
            "  Option B:  python pipeline.py --api-key gsk_...\n"
        )

    client    = Groq(api_key=args.api_key)
    questions = load_questions()
    cost_tracker = {}

    # Stage 1 — Generate
    if not args.skip_generation:
        responses_8b  = generate_responses(client, questions, "llama8b",  SUBJECT_MODELS["llama8b"],  cost_tracker)
        responses_70b = generate_responses(client, questions, "llama70b", SUBJECT_MODELS["llama70b"], cost_tracker)
    else:
        responses_8b  = load_json(RESPONSES_DIR / "llama8b.json")
        responses_70b = load_json(RESPONSES_DIR / "llama70b.json")
        print("\n[Skipped generation — loaded from checkpoints]")

    # Stage 2 — Judge
    if not args.skip_judging:
        scores_8b  = judge_responses(client, questions, "llama8b",  SUBJECT_MODELS["llama8b"],  responses_8b,  cost_tracker)
        scores_70b = judge_responses(client, questions, "llama70b", SUBJECT_MODELS["llama70b"], responses_70b, cost_tracker)
    else:
        scores_8b  = load_json(SCORES_DIR / "llama8b.json")
        scores_70b = load_json(SCORES_DIR / "llama70b.json")
        print("\n[Skipped judging — loaded from checkpoints]")

    # Stage 3 — Contamination
    if not args.skip_contamination:
        contam_flags = detect_contamination(client, questions, responses_8b, cost_tracker)
    else:
        contam_flags = load_json(CONTAM_FILE)
        print("\n[Skipped contamination — loaded from checkpoint]")

    # Stage 4 — Report
    print("\n  Building report...")
    report = build_report(questions, scores_8b, scores_70b, contam_flags)
    save_json(REPORT_FILE, report)
    save_json(COST_FILE, {
        "note":                "Groq free tier — $0.00 actual cost",
        "breakdown":           cost_tracker,
        "total_estimated_usd": 0.0,
    })
    print_summary(report)

if __name__ == "__main__":
    main()
