import json
from pathlib import Path
import time

from src.rag import RagPipeline

SOURCE_NAME = "CSE(AIML)_NEP_SEM V-VI.pdf"
QUESTIONS_PATH = Path("eval/questions.jsonl")
REPORT_PATH = Path("eval/report.json")

DEFAULT_EVAL_SET = [
    {
        "id": "q1",
        "query": "Program structure and credits for Semester V and VI",
        "expected_keywords": ["program structure", "credits", "semester"],
        "expected_pages": [6, 8],
    },
    {
        "id": "q2",
        "query": "Core courses and elective courses overview",
        "expected_keywords": ["core", "elective", "course"],
        "expected_pages": [3, 4],
    },
    {
        "id": "q3",
        "query": "Evaluation scheme IA test practical and oral exam marks",
        "expected_keywords": ["marks", "practical", "oral"],
        "expected_pages": [],
    },
    {
        "id": "q4",
        "query": "Machine learning and optimization syllabus topics",
        "expected_keywords": ["machine learning", "optimization"],
        "expected_pages": [],
    },
]


def load_questions() -> list[dict]:
    if QUESTIONS_PATH.exists():
        rows = []
        with QUESTIONS_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        if rows:
            return rows
    return DEFAULT_EVAL_SET


def main(top_k: int = 4) -> None:
    questions = load_questions()
    rag = RagPipeline(source_filter=SOURCE_NAME)

    results = []
    recall_hits = 0
    mrr_sum = 0.0
    citation_ok = 0
    keyword_hits = 0

    for item in questions:
        t0 = time.perf_counter()
        out = rag.answer(item["query"], top_k=top_k)
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)

        citations = out.get("citations", [])
        answer_text = out.get("answer", "").lower()

        has_citations = len(citations) > 0
        if has_citations:
            citation_ok += 1

        expected_pages = set(item.get("expected_pages", []))
        retrieved_pages = [c.get("page") for c in citations]

        if expected_pages:
            page_hit = any(p in expected_pages for p in retrieved_pages)
            rr = 0.0
            for idx, p in enumerate(retrieved_pages, start=1):
                if p in expected_pages:
                    rr = 1.0 / idx
                    break
        else:
            # Fallback proxy if exact page labels aren't pinned yet
            page_hit = has_citations
            rr = 1.0 / len(citations) if has_citations else 0.0

        recall_hits += int(page_hit)
        mrr_sum += rr

        expected_kw = [k.lower() for k in item.get("expected_keywords", [])]
        kw_matched = sum(1 for k in expected_kw if k in answer_text)
        kw_ratio = (kw_matched / len(expected_kw)) if expected_kw else 1.0
        if kw_ratio >= 0.5:
            keyword_hits += 1

        results.append(
            {
                "id": item["id"],
                "query": item["query"],
                "backend": out.get("backend"),
                "latency_ms": latency_ms,
                "citation_count": len(citations),
                "retrieved_pages": retrieved_pages,
                "page_hit": page_hit,
                "rr": round(rr, 4),
                "keyword_coverage": round(kw_ratio, 2),
                "top_citation": citations[0] if citations else None,
            }
        )

    n = len(results)
    summary = {
        "source": SOURCE_NAME,
        "total_chunks": len(rag.retriever.chunks),
        "num_queries": n,
        "top_k": top_k,
        "recall_at_k": round(recall_hits / n, 3) if n else 0.0,
        "mrr_at_k": round(mrr_sum / n, 3) if n else 0.0,
        "citation_rate": round(citation_ok / n, 3) if n else 0.0,
        "keyword_pass_rate": round(keyword_hits / n, 3) if n else 0.0,
        "avg_latency_ms": round(sum(r["latency_ms"] for r in results) / n, 1) if n else 0.0,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps({"summary": summary, "results": results}, indent=2),
        encoding="utf-8",
    )

    print("EVAL SUMMARY:", json.dumps(summary, indent=2))
    print(f"Saved detailed report to {REPORT_PATH}")


if __name__ == "__main__":
    main(top_k=4)