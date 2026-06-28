"""
scorer.py — All candidate scoring logic for the Redrob Hackathon ranker.
Pure functions only; no IO, no UI.
"""

import re
from datetime import date, datetime

# ──────────────────────────────────────────────
# CONSTANTS
# ──────────────────────────────────────────────

PREFERRED_LOCATIONS = [
    "pune", "noida", "delhi", "ncr", "gurgaon", "gurugram",
    "mumbai", "hyderabad", "bangalore", "bengaluru",
]

CONSULTING_FIRMS = [
    "mckinsey", "deloitte", "accenture", "bcg", "pwc",
    "kpmg", "ey", "capgemini", "wipro", "infosys", "tcs",
    "cognizant", "bain", "booz", "roland berger", "oliver wyman",
]

TRAP_TERMS = [
    "computer vision", "opencv", "yolo", "object detection",
    "image classification", "speech recognition", "tts",
    "robotics", "diffusion models", "asr",
]

SEARCH_RETRIEVAL_TERMS = [
    "search", "retrieval", "semantic search", "dense retrieval",
    "hybrid retrieval", "hybrid search", "bm25", "faiss",
    "vector search", "candidate search", "candidate matching",
    "jd matching", "candidate-jd matching", "query expansion",
    "nearest-neighbor", "nearest neighbor", "hnsw",
    "sparse and dense", "dense vector", "vector recall",
]

RANKING_EVAL_TERMS = [
    "ranking", "ranker", "reranking", "re-ranking",
    "learning-to-rank", "learning to rank", "ltr",
    "xgboost", "lightgbm", "ndcg", "mrr", "map",
    "recall@k", "precision@k", "offline-online",
    "offline online", "a/b", "ab test", "a/b test",
    "relevance labeling", "human judgments",
    "engagement metrics", "recruiter feedback",
    "feedback loop", "behavioral signals",
    "click-through", "ctr", "dwell time", "conversion",
    "online metrics", "live engagement",
]

VECTOR_INFRA_TERMS = [
    "pinecone", "weaviate", "qdrant", "milvus",
    "opensearch", "elasticsearch", "faiss",
    "pgvector", "hnsw", "index versioning",
    "embedding versioning", "index refresh",
    "incremental index", "rollback", "vector database",
    "embedding drift",
]

PRODUCTION_SCALE_TERMS = [
    "production", "deployed", "served", "serving",
    "users", "queries", "million", "10m", "30m", "35m", "50m",
    "latency", "p95", "kubernetes", "bentoml",
    "pipeline", "monitoring", "drift", "retraining",
    "a/b test", "live", "launched", "rollout",
    "migration", "migrated", "queries per month",
    "candidate corpus",
]

PRODUCT_STARTUP_TERMS = [
    "built from scratch", "from scratch", "first",
    "owned", "led", "migrated", "v1", "v2",
    "0-1", "0→1", "small team", "startup",
    "pm", "product", "ship", "shipped", "shipping",
    "iterate", "iteration", "tradeoff", "tradeoffs",
    "working system", "6 weeks",
]

LLM_TERMS = [
    "llm", "llms", "rag", "lora", "qlora", "peft",
    "fine-tuning", "fine tuning", "fine-tuned", "fine tuned",
    "mistral", "llama", "openai embeddings", "bge", "e5",
    "sentence-transformers", "sentence transformers",
    "cross-encoder", "bi-encoder", "preference pairs",
]

PYTHON_ML_TERMS = [
    "python", "pytorch", "tensorflow", "scikit-learn",
    "sklearn", "mlflow", "kubeflow", "machine learning",
    "deep learning", "nlp", "transformers",
]

PROFICIENCY_WEIGHT = {
    "beginner": 0.25,
    "intermediate": 0.55,
    "advanced": 0.80,
    "expert": 1.00,
}

TECH_WEIGHTS = {
    "search_retrieval": 0.22,
    "ranking_eval": 0.22,
    "vector_infra": 0.16,
    "production_scale": 0.14,
    "product_startup": 0.08,
    "llm_finetune": 0.06,
    "python_ml": 0.06,
    "experience_band": 0.06,
}

# ──────────────────────────────────────────────
# UTILITIES
# ──────────────────────────────────────────────

def safe_list(x):
    return x if isinstance(x, list) else []

def safe_dict(x):
    return x if isinstance(x, dict) else {}

def normalize_text(text):
    if text is None:
        return ""
    text = str(text).lower()
    text = text.replace("&amp;", "&")
    text = re.sub(r"[^a-z0-9@+\-→/.\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def collect_text(profile, career, skills):
    profile = safe_dict(profile)
    career = safe_list(career)
    skills = safe_list(skills)
    parts = [
        profile.get("headline", ""),
        profile.get("summary", ""),
        profile.get("current_title", ""),
        profile.get("current_company", ""),
        profile.get("current_industry", ""),
        profile.get("location", ""),
        profile.get("country", ""),
    ]
    for job in career:
        parts += [
            job.get("company", ""),
            job.get("title", ""),
            job.get("industry", ""),
            job.get("description", ""),
        ]
    for skill in skills:
        parts.append(skill.get("name", ""))
    return normalize_text(" ".join(str(p) for p in parts))

def count_term_hits(text, terms):
    text = normalize_text(text)
    return list({t for t in terms if normalize_text(t) and normalize_text(t) in text})

def bounded_score(num_hits, full_score_hits):
    return min(num_hits / full_score_hits, 1.0) if full_score_hits > 0 else 0.0

# ──────────────────────────────────────────────
# SKILL SCORING
# ──────────────────────────────────────────────

def skill_term_score(skills, terms, full_score_hits=5):
    skills = safe_list(skills)
    norm_terms = [normalize_text(t) for t in terms]
    score, matched = 0.0, []
    for skill in skills:
        name = normalize_text(skill.get("name", ""))
        weight = PROFICIENCY_WEIGHT.get(
            normalize_text(skill.get("proficiency", "intermediate")), 0.55
        )
        for term in norm_terms:
            if term and name and (term in name or name in term) and term not in matched:
                matched.append(term)
                score += weight
    return min(score / full_score_hits, 1.0), matched

# ──────────────────────────────────────────────
# DIMENSION SCORERS
# ──────────────────────────────────────────────

def _career_text(career):
    return normalize_text(" ".join(job.get("description", "") for job in safe_list(career)))

def search_retrieval_score(profile, career, skills):
    text = collect_text(profile, career, skills)
    th = count_term_hits(text, SEARCH_RETRIEVAL_TERMS)
    ss, sh = skill_term_score(skills, SEARCH_RETRIEVAL_TERMS)
    score = 0.55 * bounded_score(len(th), 7) + 0.45 * ss
    ct = _career_text(career)
    if any(t in ct for t in [
        "hybrid retrieval", "hybrid search", "bm25", "faiss",
        "semantic search", "candidate matching", "candidate-jd",
        "candidate jd", "dense retrieval", "sparse and dense",
    ]):
        score += 0.12
    return min(score, 1.0), list(set(th + sh))

def ranking_eval_score(profile, career, skills):
    text = collect_text(profile, career, skills)
    th = count_term_hits(text, RANKING_EVAL_TERMS)
    ss, sh = skill_term_score(skills, RANKING_EVAL_TERMS)
    score = 0.60 * bounded_score(len(th), 8) + 0.40 * ss
    ct = _career_text(career)
    if any(t in ct for t in [
        "owned the ranking layer", "learning-to-rank", "learning to rank",
        "ranker", "ranking models", "ranking pipeline", "re-ranker", "reranker",
    ]):
        score += 0.15
    if any(t in ct for t in [
        "offline-online", "offline online", "a/b", "ab test",
        "ndcg", "mrr", "map", "engagement metrics", "recall@k", "online metrics",
    ]):
        score += 0.10
    return min(score, 1.0), list(set(th + sh))

def vector_infra_score(profile, career, skills):
    text = collect_text(profile, career, skills)
    th = count_term_hits(text, VECTOR_INFRA_TERMS)
    ss, sh = skill_term_score(skills, VECTOR_INFRA_TERMS)
    score = 0.45 * bounded_score(len(th), 6) + 0.55 * ss
    ct = _career_text(career)
    if any(t in ct for t in [
        "index versioning", "embedding versioning", "rollback",
        "index refresh", "incremental index", "embedding drift",
    ]):
        score += 0.15
    return min(score, 1.0), list(set(th + sh))

def production_scale_score(profile, career, skills):
    text = collect_text(profile, career, skills)
    hits = count_term_hits(text, PRODUCTION_SCALE_TERMS)
    score = bounded_score(len(hits), 8)
    ct = _career_text(career)
    if any(t in ct for t in ["50m", "50m+", "50 million"]):
        score += 0.20
    elif any(t in ct for t in ["30m", "30m+", "30 million", "35m", "35m+", "35 million"]):
        score += 0.15
    elif any(t in ct for t in ["10m", "10m+", "10 million", "million users"]):
        score += 0.10
    elif "500k" in ct or "500 k" in ct:
        score += 0.04
    if any(t in ct for t in ["p95", "latency", "kubernetes", "bentoml", "live a/b", "live ab"]):
        score += 0.08
    return min(score, 1.0), hits

def product_startup_score(profile, career, skills):
    text = collect_text(profile, career, skills)
    hits = count_term_hits(text, PRODUCT_STARTUP_TERMS)
    score = bounded_score(len(hits), 6)
    career_list = safe_list(career)
    companies = [normalize_text(j.get("company", "")) for j in career_list]
    if companies and all(
        any(f in c for f in CONSULTING_FIRMS) for c in companies
    ):
        score *= 0.45
    sizes = [normalize_text(j.get("company_size", "")) for j in career_list]
    if any(s in ["11-50", "51-200", "201-500"] for s in sizes):
        score += 0.08
    return min(score, 1.0), hits

def llm_finetune_score(profile, career, skills):
    text = collect_text(profile, career, skills)
    th = count_term_hits(text, LLM_TERMS)
    ss, sh = skill_term_score(skills, LLM_TERMS)
    score = 0.45 * bounded_score(len(th), 6) + 0.55 * ss
    ct = _career_text(career)
    if any(t in ct for t in [
        "fine-tuned", "fine tuned", "lora", "qlora", "preference pairs", "mistral", "llama",
    ]):
        score += 0.10
    return min(score, 1.0), list(set(th + sh))

def python_ml_score(profile, career, skills):
    text = collect_text(profile, career, skills)
    th = count_term_hits(text, PYTHON_ML_TERMS)
    ss, sh = skill_term_score(skills, PYTHON_ML_TERMS)
    score = 0.35 * bounded_score(len(th), 7) + 0.65 * ss
    return min(score, 1.0), list(set(th + sh))

def experience_band_score(profile):
    try:
        yoe = float(safe_dict(profile).get("years_of_experience", 0))
    except (TypeError, ValueError):
        return 0.40
    if 6 <= yoe <= 8.5:    return 1.00
    if 5 <= yoe < 6:       return 0.90
    if 8.5 < yoe <= 9.5:   return 0.88
    if 4 <= yoe < 5:       return 0.70
    if 9.5 < yoe <= 12:    return 0.68
    if 3 <= yoe < 4:       return 0.45
    return 0.35

# ──────────────────────────────────────────────
# PENALTIES
# ──────────────────────────────────────────────

def trap_penalty(profile, career, skills):
    text = collect_text(profile, career, skills)
    trap_hits = count_term_hits(text, TRAP_TERMS)
    if not trap_hits:
        return 1.0, trap_hits
    core = len(count_term_hits(text, SEARCH_RETRIEVAL_TERMS)) + \
           len(count_term_hits(text, RANKING_EVAL_TERMS))
    if core >= 7: return 0.97, trap_hits
    if core >= 4: return 0.92, trap_hits
    return 0.80, trap_hits

def basic_data_quality_penalty(profile, career, signals):
    penalty = 1.0
    career = safe_list(career)
    signals = safe_dict(signals)
    salary = safe_dict(signals.get("expected_salary_range_inr_lpa", {}))
    try:
        if float(salary.get("min", 0)) > float(salary.get("max", 0)):
            penalty *= 0.94
    except (TypeError, ValueError):
        pass
    descs = [normalize_text(j.get("description", "")) for j in career
             if normalize_text(j.get("description", ""))]
    if len(descs) >= 2 and len(set(descs)) < len(descs):
        penalty *= 0.94
    try:
        yoe = float(safe_dict(profile).get("years_of_experience", 0))
        months = sum(float(j.get("duration_months", 0)) for j in career)
        if yoe >= 5 and months < yoe * 7:
            penalty *= 0.96
    except (TypeError, ValueError):
        pass
    return penalty

# ──────────────────────────────────────────────
# BEHAVIORAL SCORE
# ──────────────────────────────────────────────

def behavioral_score(profile, signals):
    profile = safe_dict(profile)
    signals = safe_dict(signals)
    score = 0.70

    last_active = signals.get("last_active_date")
    if last_active:
        try:
            days = (date.today() - datetime.strptime(last_active, "%Y-%m-%d").date()).days
            if days <= 30:    score += 0.12
            elif days <= 90:  score += 0.07
            elif days <= 180: score -= 0.08
            else:             score -= 0.20
        except (ValueError, TypeError):
            pass

    if signals.get("open_to_work_flag", False): score += 0.08
    else:                                        score -= 0.04

    try:
        rr = float(signals.get("recruiter_response_rate", 0))
        if rr >= 0.75:   score += 0.08
        elif rr >= 0.55: score += 0.05
        elif rr < 0.20:  score -= 0.10
    except (TypeError, ValueError): pass

    try:
        ar = float(signals.get("avg_response_time_hours", 999))
        if ar <= 24:   score += 0.03
        elif ar > 120: score -= 0.07
        elif ar > 72:  score -= 0.04
    except (TypeError, ValueError): pass

    try:
        np_ = float(signals.get("notice_period_days", 0))
        if np_ <= 30:   score += 0.07
        elif np_ <= 60: score += 0.02
        elif np_ <= 90: score -= 0.05
        else:           score -= 0.12
    except (TypeError, ValueError): pass

    loc = normalize_text(profile.get("location", ""))
    if any(p in loc for p in PREFERRED_LOCATIONS): score += 0.05
    elif signals.get("willing_to_relocate", False): score += 0.03
    else:                                           score -= 0.02

    try:
        gh = float(signals.get("github_activity_score", -1))
        if gh >= 85:           score += 0.05
        elif gh >= 60:         score += 0.03
        elif 0 <= gh < 30:     score -= 0.03
    except (TypeError, ValueError): pass

    try:
        icr = float(signals.get("interview_completion_rate", 0))
        if icr >= 0.80:  score += 0.03
        elif icr < 0.50: score -= 0.04
    except (TypeError, ValueError): pass

    return max(0.0, min(score, 1.0))

# ──────────────────────────────────────────────
# TECHNICAL SCORE
# ──────────────────────────────────────────────

def technical_score(profile, career, skills, signals):
    sr, sr_h = search_retrieval_score(profile, career, skills)
    re_, re_h = ranking_eval_score(profile, career, skills)
    vi, vi_h = vector_infra_score(profile, career, skills)
    ps, ps_h = production_scale_score(profile, career, skills)
    pu, pu_h = product_startup_score(profile, career, skills)
    ll, ll_h = llm_finetune_score(profile, career, skills)
    py, py_h = python_ml_score(profile, career, skills)
    eb = experience_band_score(profile)

    raw = (
        TECH_WEIGHTS["search_retrieval"] * sr +
        TECH_WEIGHTS["ranking_eval"]     * re_ +
        TECH_WEIGHTS["vector_infra"]     * vi +
        TECH_WEIGHTS["production_scale"] * ps +
        TECH_WEIGHTS["product_startup"]  * pu +
        TECH_WEIGHTS["llm_finetune"]     * ll +
        TECH_WEIGHTS["python_ml"]        * py +
        TECH_WEIGHTS["experience_band"]  * eb
    )

    trap_m, trap_h = trap_penalty(profile, career, skills)
    dq_m = basic_data_quality_penalty(profile, career, signals)

    breakdown = {
        "search_retrieval": round(sr, 4), "ranking_eval": round(re_, 4),
        "vector_infra": round(vi, 4),     "production_scale": round(ps, 4),
        "product_startup": round(pu, 4),  "llm_finetune": round(ll, 4),
        "python_ml": round(py, 4),        "experience_band": round(eb, 4),
        "trap_penalty": round(trap_m, 4), "basic_data_quality_penalty": round(dq_m, 4),
        "trap_hits": trap_h,
        "key_hits": {
            "search_retrieval": sr_h[:8], "ranking_eval": re_h[:8],
            "vector_infra": vi_h[:8],     "production_scale": ps_h[:8],
            "product_startup": pu_h[:8],  "llm_finetune": ll_h[:8],
            "python_ml": py_h[:8],
        },
    }
    return max(0.0, min(raw * trap_m * dq_m, 1.0)), breakdown

# ──────────────────────────────────────────────
# EXACT / GOLDEN FIT
# ──────────────────────────────────────────────

def exact_redrob_fit_score(profile, career, skills):
    t = collect_text(profile, career, skills)
    score = 0.0

    def hits(terms): return sum(1 for x in terms if x in t)

    domain = hits(["recruiter", "candidate", "candidate-jd", "candidate jd",
                   "jd matching", "time-to-shortlist", "shortlist", "sourcing", "hiring", "talent"])
    score += 0.18 if domain >= 3 else (0.10 if domain >= 1 else 0)

    hybrid = hits(["bm25", "hybrid retrieval", "hybrid search", "sparse and dense",
                   "dense retrieval", "dense vector", "vector recall"])
    score += 0.18 if hybrid >= 3 else (0.10 if hybrid >= 1 else 0)

    vec = hits(["faiss", "hnsw", "pinecone", "weaviate", "qdrant",
                "milvus", "opensearch", "elasticsearch", "pgvector"])
    score += 0.14 if vec >= 4 else (0.10 if vec >= 2 else (0.06 if vec >= 1 else 0))

    rank = hits(["learning-to-rank", "learning to rank", "ltr", "xgboost", "lightgbm",
                 "rerank", "re-rank", "re-ranker", "ranker", "ranking layer",
                 "ranking pipeline", "behavioral re-ranking"])
    score += 0.16 if rank >= 3 else (0.09 if rank >= 1 else 0)

    ev = hits(["ndcg", "mrr", "map", "recall@k", "precision@k", "offline-online",
               "offline online", "a/b", "ab test", "engagement metrics",
               "relevance labeling", "human judgments", "feedback loop", "online metrics"])
    score += 0.18 if ev >= 5 else (0.12 if ev >= 3 else (0.06 if ev >= 1 else 0))

    scale = hits(["50m", "50m+", "50 million", "30m", "30m+", "30 million",
                  "35m", "35m+", "35 million", "queries per month", "p95", "latency",
                  "index versioning", "embedding versioning", "index refresh",
                  "incremental index", "embedding drift", "rollback", "migration"])
    score += 0.12 if scale >= 5 else (0.08 if scale >= 2 else (0.04 if scale >= 1 else 0))

    ship = hits(["from scratch", "built from scratch", "migrated", "migration",
                 "ship", "shipped", "6 weeks", "v2", "tradeoff", "tradeoffs"])
    score += 0.04 if ship >= 3 else (0.02 if ship >= 1 else 0)

    return min(score, 1.0)

def golden_redrob_match_score(profile, career, skills):
    t = collect_text(profile, career, skills)
    groups = {
        "domain":    ["recruiter", "candidate", "candidate-jd", "jd matching", "shortlist"],
        "hybrid":    ["bm25", "hybrid retrieval", "hybrid search", "dense retrieval", "sparse and dense"],
        "vector":    ["faiss", "hnsw", "pinecone", "weaviate", "qdrant", "milvus", "opensearch", "elasticsearch", "pgvector"],
        "ranking":   ["learning-to-rank", "learning to rank", "ltr", "reranker", "re-ranker", "ranker", "xgboost", "ranking pipeline"],
        "eval":      ["ndcg", "mrr", "recall@k", "map", "a/b", "offline-online", "engagement metrics", "feedback loop"],
        "scale_ops": ["50m", "30m", "35m", "queries per month", "index versioning",
                      "embedding versioning", "index refresh", "embedding drift", "rollback", "p95", "latency"],
    }
    return sum(1 for terms in groups.values() if any(x in t for x in terms)) / len(groups)

# ──────────────────────────────────────────────
# CURRENT ROLE FIT
# ──────────────────────────────────────────────

def current_role_alignment_score(profile, career):
    career = safe_list(career)
    current = [j for j in career if j.get("is_current", False)] or career[:1]
    if not current:
        return 0.40
    j = current[0]
    text = normalize_text(j.get("title", "") + " " + j.get("description", ""))
    score = 0.0
    if any(x in text for x in ["recruiter-facing search", "candidate search", "candidate-jd", "candidate jd", "jd matching"]): score += 0.30
    if any(x in text for x in ["bm25", "hybrid retrieval", "hybrid search", "dense retrieval", "faiss", "hnsw", "sparse and dense"]): score += 0.25
    if any(x in text for x in ["ranking pipeline", "ranking layer", "learning-to-rank", "learning to rank", "xgboost", "reranker", "ranker"]): score += 0.20
    if any(x in text for x in ["ndcg", "mrr", "recall@k", "a/b", "offline-online", "engagement metrics", "online metrics"]): score += 0.15
    if any(x in text for x in ["50m", "30m", "35m", "queries per month", "p95", "latency", "index refresh", "embedding drift"]): score += 0.10
    if any(x in text for x in ["candidate-jd matching", "preference pairs", "recruiter labels"]): score += 0.12
    if any(x in text for x in ["customer support chatbot", "ticketing system", "bleu", "rouge"]):
        if not any(x in text for x in ["search", "ranking", "retrieval", "ranker", "candidate"]):
            score *= 0.65
    return min(score, 1.0)

# ──────────────────────────────────────────────
# GATES
# ──────────────────────────────────────────────

def _extract_summary_yoe(profile):
    text = normalize_text(safe_dict(profile).get("summary", "") + " " + safe_dict(profile).get("headline", ""))
    m = re.search(r"(\d+(?:\.\d+)?)\s*\+?\s*years", text)
    try: return float(m.group(1)) if m else None
    except (TypeError, ValueError): return None

def experience_consistency_gate(profile):
    try: sy = float(safe_dict(profile).get("years_of_experience", 0))
    except (TypeError, ValueError): return 0.95
    ey = _extract_summary_yoe(profile)
    if ey is None: return 1.0
    d = abs(sy - ey)
    if d >= 8: return 0.84
    if d >= 4: return 0.90
    if d >= 2: return 0.95
    return 1.0

def seniority_gate(profile):
    try: yoe = float(safe_dict(profile).get("years_of_experience", 0))
    except (TypeError, ValueError): return 0.90
    if 5 <= yoe <= 9:   return 1.0
    if 4 <= yoe < 5:    return 0.90
    if 9 < yoe <= 12:   return 0.92
    if 12 < yoe <= 15:  return 0.84
    if yoe > 15:        return 0.76
    if 3 <= yoe < 4:    return 0.78
    return 0.65

def availability_gate(signals):
    signals = safe_dict(signals)
    gate = 1.0
    otw = signals.get("open_to_work_flag", False)
    try: rr = float(signals.get("recruiter_response_rate", 0))
    except (TypeError, ValueError): rr = 0.0
    try: ar = float(signals.get("avg_response_time_hours", 999))
    except (TypeError, ValueError): ar = 999.0

    inactive = None
    la = signals.get("last_active_date")
    if la:
        try: inactive = (date.today() - datetime.strptime(la, "%Y-%m-%d").date()).days
        except (ValueError, TypeError): pass

    if not otw:             gate *= 0.92
    if not otw and rr<0.20: gate *= 0.78
    if rr < 0.10:           gate *= 0.72
    elif rr < 0.20:         gate *= 0.84
    elif rr < 0.35:         gate *= 0.92
    if ar > 150:            gate *= 0.82
    elif ar > 100:          gate *= 0.88
    elif ar > 72:           gate *= 0.94
    if inactive is not None:
        if inactive > 180:  gate *= 0.78
        elif inactive > 120:gate *= 0.86
        elif inactive > 90: gate *= 0.92
    try:
        np_ = float(signals.get("notice_period_days", 0))
        if np_ > 90:    gate *= 0.82
        elif np_ >= 60: gate *= 0.94
    except (TypeError, ValueError): pass
    return max(0.45, min(gate, 1.0))

def logistics_gate(profile, signals):
    profile = safe_dict(profile)
    signals = safe_dict(signals)
    gate = 1.0
    country = normalize_text(profile.get("country", ""))
    location = normalize_text(profile.get("location", ""))
    willing = signals.get("willing_to_relocate", False)
    work_mode = normalize_text(signals.get("preferred_work_mode", ""))
    if country and country != "india":
        gate *= 0.88 if willing else 0.72
    if country == "india":
        gate *= 1.02 if any(p in location for p in PREFERRED_LOCATIONS) else (1.00 if willing else 0.96)
    if "remote" in work_mode and not willing:
        gate *= 0.96
    return max(0.60, min(gate, 1.03))

def data_quality_gate(profile, career, signals):
    gate = 1.0
    career = safe_list(career)
    descs = [normalize_text(j.get("description", "")) for j in career
             if normalize_text(j.get("description", ""))]
    if len(descs) >= 2 and len(set(descs)) < len(descs):
        gate *= 0.90
    salary = safe_dict(safe_dict(signals).get("expected_salary_range_inr_lpa", {}))
    try:
        if float(salary.get("min", 0)) > float(salary.get("max", 0)):
            gate *= 0.92
    except (TypeError, ValueError): pass
    return max(0.75, min(gate, 1.0))

# ──────────────────────────────────────────────
# ROLE CAP
# ──────────────────────────────────────────────

def role_specific_cap(profile, career, skills, base_score, exact_fit, current_fit, golden_fit):
    t = collect_text(profile, career, skills)
    has_domain   = any(x in t for x in ["recruiter", "candidate", "candidate-jd", "jd matching", "shortlist"])
    has_scale    = any(x in t for x in ["50m", "50m+", "30m", "30m+", "35m", "35m+", "queries per month", "candidate corpus"])
    has_hybrid   = any(x in t for x in ["bm25", "hybrid retrieval", "hybrid search", "sparse and dense", "dense retrieval"])
    has_eval     = any(x in t for x in ["ndcg", "mrr", "recall@k", "offline-online", "a/b", "engagement metrics"])
    has_500k     = any(x in t for x in ["500k documents", "500k document", "internal knowledge base"])
    has_ltr      = any(x in t for x in ["learning-to-rank", "learning to rank", "xgboost", "lightgbm", "ranking layer"])
    c = base_score
    if golden_fit >= 0.80 and current_fit >= 0.45: return c
    if golden_fit >= 0.80 and current_fit < 0.45:  c = min(c, 0.82)
    if exact_fit < 0.55:                            c = min(c, 0.78)
    if not has_domain and not has_scale:            c = min(c, 0.72)
    if has_500k and not has_domain and exact_fit < 0.70: c = min(c, 0.70)
    if has_ltr and not has_domain and not has_scale:     c = min(c, 0.72)
    if not has_hybrid and not has_scale:            c = min(c, 0.76)
    if not has_eval:                                c = min(c, 0.80)
    if current_fit < 0.30 and exact_fit < 0.70:    c = min(c, 0.78)
    return c

# ──────────────────────────────────────────────
# FINAL SCORE (rule-based only)
# ──────────────────────────────────────────────

def compute_rule_score(profile, career, skills, signals):
    """Returns (rule_score 0-1, breakdown_dict)."""
    tech, bd = technical_score(profile, career, skills, signals)
    beh = behavioral_score(profile, signals)
    exact = exact_redrob_fit_score(profile, career, skills)
    current = current_role_alignment_score(profile, career)
    golden = golden_redrob_match_score(profile, career, skills)

    base = 0.48 * tech + 0.30 * exact + 0.12 * current + 0.10 * beh

    ag = availability_gate(signals)
    lg = logistics_gate(profile, signals)
    yg = seniority_gate(profile)
    cg = experience_consistency_gate(profile)
    dg = data_quality_gate(profile, career, signals)

    if golden >= 0.85 and exact >= 0.80:
        yg = max(yg, 0.86)
        cg = max(cg, 0.90)

    gated = base * ag * lg * yg * cg * dg
    final = role_specific_cap(profile, career, skills, gated, exact, current, golden)

    if golden >= 0.85 and ag >= 0.80 and yg >= 0.86:
        final += 0.035 * golden + 0.020 * exact + 0.015 * current + 0.010 * ag
    elif golden >= 0.70 and exact >= 0.75 and ag >= 0.85:
        final += 0.020 * golden + 0.015 * exact + 0.008 * ag

    if final > 0.95:
        final = 0.95 + (final - 0.95) * 0.35
    final = max(0.0, min(final, 0.985))

    bd.update({
        "technical_score": round(tech, 4),
        "exact_redrob_fit": round(exact, 4),
        "golden_redrob_fit": round(golden, 4),
        "current_role_fit": round(current, 4),
        "behavioral_score": round(beh, 4),
        "availability_gate": round(ag, 4),
        "logistics_gate": round(lg, 4),
        "seniority_gate": round(yg, 4),
        "experience_consistency_gate": round(cg, 4),
        "data_quality_gate": round(dg, 4),
        "base_score_before_gates": round(base, 6),
        "gated_score_before_caps": round(gated, 6),
        "rule_score": round(final, 6),
    })
    return final, bd

def grade_from_score(score):
    if score >= 0.88: return "A"
    if score >= 0.78: return "B"
    if score >= 0.65: return "C"
    if score >= 0.52: return "D"
    return "E"
