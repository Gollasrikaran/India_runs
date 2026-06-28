"""
ranker.py — Hybrid Semantic + Rule-Based Candidate Ranker
=========================================================
Usage:
    python ranker.py --input candidates.jsonl.gz --jd job_description.md --output submission.csv
    python ranker.py --input candidates.jsonl.gz --jd job_description.md --top_k 100 --debug

Pipeline
--------
1.  Load candidates (JSONL / JSONL.GZ)
2.  Build a text blob for each candidate (profile + career + skills)
3.  Encode JD and all candidate blobs with a sentence-transformer model
4.  Compute cosine similarity → semantic_score  (0-1)
5.  Run rule-based scorer from scorer.py → rule_score  (0-1)
6.  Blend:  final = 0.50 × semantic + 0.35 × rule + 0.15 × behavioral
7.  Sort, cap at top_k, write CSV
"""

import argparse
import gzip
import json
import time
import numpy as np
import pandas as pd
from pathlib import Path

from sentence_transformers import SentenceTransformer

from scorer import (
    collect_text, safe_dict, safe_list,
    compute_rule_score, behavioral_score, grade_from_score,
)

MODEL_NAME = "all-MiniLM-L6-v2"
BATCH_SIZE = 512
SEMANTIC_W = 0.50
RULE_W     = 0.35
BEHAV_W    = 0.15

# ── Data loading ──────────────────────────────────────────

def load_candidates(path: str) -> list:
    open_fn = gzip.open if path.endswith(".gz") else open
    records = []
    print(f"Loading {path} …")
    with open_fn(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"  [WARN] Skipping malformed line: {e}")
    print(f"Loaded {len(records):,} candidates.")
    return records

def load_jd(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()

# ── Candidate text blob ───────────────────────────────────

def candidate_text(record: dict) -> str:
    profile = safe_dict(record.get("profile", {}))
    career  = safe_list(record.get("career_history", []))
    skills  = safe_list(record.get("skills", []))
    base    = collect_text(profile, career, skills)
    extra   = " ".join([
        profile.get("headline", ""),
        profile.get("current_title", ""),
        profile.get("summary", ""),
    ])
    skill_str = " ".join(
        f"{s.get('name','')} {s.get('proficiency','')}" for s in skills
    )
    return (base + " " + extra + " " + skill_str).strip()

# ── Embedding helpers ─────────────────────────────────────

def encode_texts(model, texts: list, batch_size: int = BATCH_SIZE) -> np.ndarray:
    return model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype("float32")

def cosine_similarity_batch(jd_vec: np.ndarray, cand_vecs: np.ndarray) -> np.ndarray:
    return cand_vecs @ jd_vec

# ── Reasoning ─────────────────────────────────────────────

def build_reasoning(record: dict, breakdown: dict, semantic: float) -> str:
    profile = safe_dict(record.get("profile", {}))
    signals = safe_dict(record.get("redrob_signals", {}))
    title   = profile.get("current_title", "") or profile.get("headline", "") or "Candidate"
    try:
        yoe_str = f"{float(profile.get('years_of_experience', 0)):.1f} yrs"
    except (TypeError, ValueError):
        yoe_str = "? yrs"
    grade = grade_from_score(breakdown.get("final_score", 0))
    top = []
    for bucket in ["search_retrieval", "ranking_eval", "vector_infra"]:
        top.extend(breakdown.get("key_hits", {}).get(bucket, []))
    skills_str = ", ".join(list(dict.fromkeys(top))[:4]) or "general ML"
    try:
        rr_str = f"{float(signals.get('recruiter_response_rate', 0)):.2f}"
    except (TypeError, ValueError):
        rr_str = "?"
    s1 = (
        f"{title} | {yoe_str} | grade={grade} | "
        f"semantic={semantic:.2f}, rule={breakdown.get('rule_score',0):.2f}, "
        f"exact_fit={breakdown.get('exact_redrob_fit',0):.2f}."
    )
    s2 = (
        f"Key signals: {skills_str}; "
        f"response_rate={rr_str}; avail={breakdown.get('availability_gate',0):.2f}."
    )
    return f"{s1} {s2}"

# ── Main pipeline ─────────────────────────────────────────

def rank_candidates(
    records: list,
    jd_text: str,
    top_k: int = 100,
    include_debug: bool = False,
    progress_cb=None,
) -> pd.DataFrame:
    t0 = time.time()

    def _p(pct, msg):
        print(f"[{pct:3d}%] {msg}")
        if progress_cb:
            progress_cb(pct, msg)

    _p(0,  f"Loading embedding model ({MODEL_NAME}) …")
    model = SentenceTransformer(MODEL_NAME)

    _p(10, "Building candidate text blobs …")
    texts = [candidate_text(r) for r in records]

    _p(15, "Encoding job description …")
    jd_vec = model.encode([jd_text], normalize_embeddings=True, convert_to_numpy=True)[0].astype("float32")

    _p(20, f"Encoding {len(records):,} candidates (this takes ~2-5 min on CPU) …")
    cand_vecs = encode_texts(model, texts)

    _p(60, "Computing cosine similarities …")
    sims = (cand_vecs @ jd_vec)
    semantic_scores = (sims + 1.0) / 2.0   # shift [-1,1] → [0,1]

    _p(65, "Running rule-based scorer …")
    rows = []
    for i, record in enumerate(records):
        profile = safe_dict(record.get("profile", {}))
        career  = safe_list(record.get("career_history", []))
        skills  = safe_list(record.get("skills", []))
        signals = safe_dict(record.get("redrob_signals", {}))

        rule, bd = compute_rule_score(profile, career, skills, signals)
        beh = behavioral_score(profile, signals)
        sem = float(semantic_scores[i])

        final = SEMANTIC_W * sem + RULE_W * rule + BEHAV_W * beh
        if final > 0.95:
            final = 0.95 + (final - 0.95) * 0.35
        final = max(0.0, min(final, 0.985))

        bd["final_score"] = round(final, 6)
        bd["rule_score"]  = round(rule, 6)

        row = {
            "candidate_id":     record.get("candidate_id", f"CAND_{i}"),
            "score":            round(final, 6),
            "semantic_score":   round(sem, 4),
            "rule_score":       round(rule, 4),
            "behavioral_score": round(beh, 4),
            "reasoning":        build_reasoning(record, bd, sem),
        }

        if include_debug:
            row.update({
                "tech":                        bd.get("technical_score"),
                "exact_redrob_fit":            bd.get("exact_redrob_fit"),
                "golden_redrob_fit":           bd.get("golden_redrob_fit"),
                "current_role_fit":            bd.get("current_role_fit"),
                "availability_gate":           bd.get("availability_gate"),
                "logistics_gate":              bd.get("logistics_gate"),
                "seniority_gate":              bd.get("seniority_gate"),
                "experience_consistency_gate": bd.get("experience_consistency_gate"),
                "data_quality_gate":           bd.get("data_quality_gate"),
                "search_retrieval":            bd.get("search_retrieval"),
                "ranking_eval":                bd.get("ranking_eval"),
                "vector_infra":                bd.get("vector_infra"),
                "production_scale":            bd.get("production_scale"),
                "trap_penalty":                bd.get("trap_penalty"),
                "trap_hits":                   str(bd.get("trap_hits", [])),
            })

        rows.append(row)

    _p(95, "Sorting …")
    df = pd.DataFrame(rows)
    df = df.sort_values("score", ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)

    elapsed = time.time() - t0
    _p(100, f"Done — {len(records):,} candidates in {elapsed:.1f}s")

    return df.head(top_k) if top_k else df


# ── CLI ───────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Redrob Hybrid Candidate Ranker")
    parser.add_argument("--input",  default="candidates.jsonl.gz")
    parser.add_argument("--jd",     default="job_description.md")
    parser.add_argument("--output", default="submission.csv")
    parser.add_argument("--top_k",  type=int, default=100)
    parser.add_argument("--debug",  action="store_true")
    args = parser.parse_args()

    records = load_candidates(args.input)
    jd_text = load_jd(args.jd)
    df = rank_candidates(records, jd_text, top_k=args.top_k, include_debug=args.debug)

    submission = df[["candidate_id", "rank", "score", "reasoning"]]
    submission.to_csv(args.output, index=False)
    print(f"\nSubmission written → {args.output}  ({len(submission)} rows)")
    print("\nTop 10:")
    print(df[["rank","candidate_id","score","semantic_score","rule_score"]].head(10).to_string(index=False))
    print("\nScore distribution:")
    print(df["score"].describe().round(4))


if __name__ == "__main__":
    main()
