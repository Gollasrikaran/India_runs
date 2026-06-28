# Redrob — Intelligent Candidate Ranker

Hybrid semantic + rule-based candidate ranking system for the Redrob Hackathon.

## Architecture

```
candidates.jsonl.gz  +  job_description.md
         │                      │
         ▼                      ▼
  [Text blobs built]    [JD embedded]
         │                      │
         └──── SentenceTransformer (all-MiniLM-L6-v2) ────┘
                          │
                   Cosine similarity
                   semantic_score
                          │
              ┌───────────┴───────────┐
              │                       │
       Rule scorer               Behavioral
       (scorer.py)                 signals
       rule_score                  beh_score
              │                       │
              └───────────┬───────────┘
                          │
             0.50×sem + 0.35×rule + 0.15×beh
                          │
                     Final score
                          │
                   submission.csv
```

## Files

| File | Purpose |
|---|---|
| `scorer.py` | All rule-based scoring logic — dimensions, gates, penalties |
| `ranker.py` | Semantic embedding pipeline + hybrid blend + CLI entry point |
| `app.py` | Streamlit UI — upload, rank, visualise, export |
| `requirements.txt` | Python dependencies |

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### CLI (for submission)
```bash
python ranker.py \
  --input candidates.jsonl.gz \
  --jd job_description.md \
  --output submission.csv \
  --top_k 100
```

### Streamlit UI
```bash
streamlit run app.py
```
Then open http://localhost:8501, upload your files, and click **Run Ranking**.

## Score weights (configurable in UI)

| Component | Default weight | What it captures |
|---|---|---|
| Semantic score | 50% | Embedding cosine similarity between JD and candidate text |
| Rule-based score | 35% | Domain keyword depth, experience band, infra signals, behavioral gates |
| Behavioral score | 15% | Platform activity, response rate, notice period, availability |

## Trap handling

Computer-vision / ASR / robotics profiles receive an 80% penalty on their rule score unless they also show strong search/ranking signals. The final blended score naturally handles these since their semantic similarity to the JD is also low.
